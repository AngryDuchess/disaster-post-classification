"""Audit official HumAID splits and construct an explicitly limited control."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import pyarrow.parquet as pq

from common import (LABELS, ROOT, digest, file_digest, normalize_text,
                    write_json, write_jsonl)

EXPECTED = {'train': 53531, 'dev': 7793, 'test': 15160}


def text_key(row, normalized=True):
    return normalize_text(row['text']) if normalized else row['text']


def make_text_disjoint(splits):
    """Keep held-out rows first; remove conflicting groups everywhere.

    This is a declared exact/normalized-text control, NOT a leakage-free guarantee.
    Test gold is used only to identify ambiguous duplicate groups, not tune models.
    """
    group_labels = defaultdict(set)
    for rows in splits.values():
        for row in rows:
            group_labels[text_key(row)].add(row['label'])
    conflicting = {key for key, labels in group_labels.items() if len(labels) > 1}
    seen = set()
    filtered, removals = {}, {}
    for split in ('test', 'dev', 'train'):
        kept, removed = [], []
        for row in splits[split]:
            key = text_key(row)
            reason = ('conflicting_normalized_text_labels' if key in conflicting
                      else 'duplicate_normalized_text' if key in seen else None)
            if reason:
                removed.append({'row_id': row['row_id'], 'reason': reason,
                                'normalized_text_sha256': digest(key)})
            else:
                seen.add(key)
                kept.append(row)
        filtered[split], removals[split] = kept, removed
    return filtered, removals


def audit_splits(splits):
    summary = {}
    for split, rows in splits.items():
        raw_counts = Counter(text_key(r, False) for r in rows)
        norm_counts = Counter(text_key(r) for r in rows)
        summary[split] = {
            'rows': len(rows), 'class_counts': dict(sorted(Counter(r['label'] for r in rows).items())),
            'raw_duplicate_excess_rows': sum(n - 1 for n in raw_counts.values()),
            'normalized_duplicate_excess_rows': sum(n - 1 for n in norm_counts.values()),
            'rows_with_ambiguous_event_match': sum(len(r['events']) != 1 for r in rows),
            'rows_with_ambiguous_tweet_id_match': sum(len(r['tweet_ids']) != 1 for r in rows),
        }
    overlap = {}
    for left, right in combinations(splits, 2):
        entry = {}
        for normalized, name in [(False, 'raw'), (True, 'normalized')]:
            a = Counter(text_key(r, normalized) for r in splits[left])
            b = Counter(text_key(r, normalized) for r in splits[right])
            shared = a.keys() & b.keys()
            entry[name] = {'shared_groups': len(shared),
                           f'{left}_rows': sum(a[k] for k in shared),
                           f'{right}_rows': sum(b[k] for k in shared)}
        a_ids = {i for r in splits[left] for i in r['tweet_ids']}
        b_ids = {i for r in splits[right] for i in r['tweet_ids']}
        entry['candidate_tweet_ids_shared'] = len(a_ids & b_ids)
        overlap[f'{left}__{right}'] = entry
    return {'splits': summary, 'cross_split_overlap': overlap}


def main():
    raw = ROOT / 'data/raw'
    event_index = defaultdict(set)
    event_files = sorted((raw / 'events').glob('*/*.json'))
    if len(event_files) != 57:
        raise ValueError(f'Expected 57 event files; found {len(event_files)}.')
    for path in event_files:
        for row in json.loads(path.read_text()):
            event_index[(row['tweet_text'], row['class_label'])].add(
                (str(row['tweet_id']), path.parent.name))
    splits = {}
    for split, expected in EXPECTED.items():
        records = pq.read_table(raw / f'{split}.parquet').to_pylist()
        if len(records) != expected:
            raise ValueError(f'{split}: expected {expected} rows; got {len(records)}.')
        rows = []
        for i, record in enumerate(records):
            text, label = record['tweet_text'], record['class_label']
            if not isinstance(text, str) or not text.strip() or label not in LABELS:
                raise ValueError(f'Invalid record in {split} row {i}.')
            matches = event_index.get((text, label), set())
            if not matches:
                raise ValueError(f'No event-source match for {split} row {i}.')
            rows.append({
                'row_id': f'{split}:{i:06d}', 'text': text, 'label': label,
                'tweet_ids': sorted({m[0] for m in matches}),
                'events': sorted({m[1] for m in matches}),
                'text_sha256': digest(text),
                'normalized_text_sha256': digest(normalize_text(text)),
            })
        splits[split] = rows
    controlled, removals = make_text_disjoint(splits)
    for protocol, rows_by_split in [('official', splits), ('text_disjoint', controlled)]:
        for split, rows in rows_by_split.items():
            write_jsonl(ROOT / 'data/processed' / protocol / f'{split}.jsonl', rows)
    # Include only the actual preparation inputs. Optional source-check downloads
    # must not change the identity of otherwise identical prepared data.
    input_files = event_files + [raw / f'{split}.parquet' for split in EXPECTED]
    input_files += [raw / f'humaid_{name}_metadata.json' for name in ['all', 'events']]
    manifest = {
        'sources': {
            name: json.loads((raw / f'humaid_{name}_metadata.json').read_text())['sha']
            for name in ['all', 'events']
        },
        'files': {str(p.relative_to(ROOT)): {'sha256': file_digest(p), 'bytes': p.stat().st_size}
                  for p in sorted(input_files)},
        'label_space': LABELS,
    }
    result = {
        'official': audit_splits(splits), 'text_disjoint': audit_splits(controlled),
        'removals': removals,
        'limitations': [
            'Only exact and deterministically normalized text overlap is checked.',
            'No semantic near-duplicate or pretraining contamination audit yet.',
            'Official splits are within-event; this is not an unseen-event experiment.',
            'Event metadata joins retain all candidates rather than inventing unique matches.',
        ],
    }
    write_json(ROOT / 'data/manifest.json', manifest)
    write_json(ROOT / 'results/data_audit.json', result)
    for protocol in ('official', 'text_disjoint'):
        print(protocol, {s: result[protocol]['splits'][s]['rows'] for s in EXPECTED})
    print('Removed rows:', {s: len(v) for s, v in removals.items()})
    print('Saved data manifest, audit, and both processed protocols.')


if __name__ == '__main__':
    main()
