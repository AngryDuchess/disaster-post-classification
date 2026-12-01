"""Audit and analyse the one-time test scoring under the frozen evaluation protocol.

Reads only results/test/*_test.json / .predictions.jsonl, the processed test split and the
saved model files (for hash checks). Never scores or trains a model.

1. Independent audit: for each of the 24 frozen runs, check row order, gold labels and
   metadata against data/processed/official/test.jsonl; recompute every metric with
   scikit-learn (not the shared metric code used for scoring) and compare with the saved
   result; check protocol/data hashes, model identity hashes and, for classifiers, that
   the prediction equals the argmax of the saved probabilities.
2. Protocol analysis: per-model mean +- sample SD, primary and secondary seed-matched
   comparisons (paired row bootstrap, exact McNemar, event checks), and the decision
   categories, consistency labels and headline, computed on unrounded values.
Outputs: results/test_analysis/test_audit.json, results/test_analysis/test_comparison_official.json.
"""
import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from common import LABELS, PRIORITY_LABELS, ROOT, file_digest, read_jsonl, write_json
from compare_runs import event_bootstrap, event_clusters, mcnemar, paired_bootstrap
from score_saved_models import (ENCODER_RUNS, FROZEN_PROTOCOL_SHA256, INVALID, LLM_MODEL, LLM_RUNS,
                                TFIDF_RUNS)

TEST_DIR = ROOT / 'results/test'
OUT_DIR = ROOT / 'results/test_analysis'
TEST_FILE = ROOT / 'data/processed/official/test.jsonl'
EXPECTED_TEST_SHA256 = 'e5627929cae34c4d6679f3ec38b6b609455461ebe96e28f32396395555f357c0'
REFERENCE = 'xtremedistil_l6_h384'
TOL = 1e-12


def model_and_seed(run):
    if run in LLM_RUNS:
        mode = run.split('_')[0]
        model = {'zeroshot': 'llm_zeroshot_bf16', 'lora': 'llm_lora_r32', 'qlora': 'llm_qlora_r32'}[mode]
    else:
        model = run.split('_official')[0]
    seed = run.rsplit('seed', 1)[1] if '_seed' in run else None
    return model, seed


def recompute(gold, pred):
    """Independent metrics: sklearn over the 10 labels; an invalid output is a string outside
    the label list, so it is a false negative for its gold class and a positive for none."""
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    cm_labels = LABELS + [INVALID]
    return {'accuracy': accuracy_score(gold, pred),
            'macro_f1': f1_score(gold, pred, labels=LABELS, average='macro', zero_division=0),
            'weighted_f1': f1_score(gold, pred, labels=LABELS, average='weighted', zero_division=0),
            'invalid_outputs': sum(x not in LABELS for x in pred),
            'per_class': {l: {'precision': p[i], 'recall': r[i], 'f1-score': f[i], 'support': int(s[i])}
                          for i, l in enumerate(LABELS)},
            'confusion_matrix': confusion_matrix(gold, pred, labels=cm_labels)}


def audit_run(run, test_rows, problems):
    result = json.loads((TEST_DIR / f'{run}_test.json').read_text())
    preds = read_jsonl(TEST_DIR / f'{run}_test.predictions.jsonl')
    def check(cond, msg):
        if not cond:
            problems.append(f'{run}: {msg}')
        return bool(cond)
    checks = {
        'rows_15160': check(len(preds) == len(test_rows) == 15160, 'row count'),
        'row_ids_and_order': check([p['row_id'] for p in preds] == [t['row_id'] for t in test_rows], 'row order'),
        'gold_matches_test_file': check([p['gold'] for p in preds] == [t['label'] for t in test_rows], 'gold'),
        'event_and_tweet_metadata': check(
            all(p['events'] == t['events'] and p['tweet_ids'] == t['tweet_ids'] for p, t in zip(preds, test_rows)),
            'metadata'),
        'split_is_test': check(result['evaluation_split'] == 'test' and result['protocol'] == 'official', 'split'),
        'split_file_hash': check(result['split_file_sha256'] == EXPECTED_TEST_SHA256, 'split hash'),
        'protocol_hash_recorded_equals_frozen': check(
            result['protocol_file_sha256'] == result['protocol_sha256_at_freeze'] == FROZEN_PROTOCOL_SHA256,
            'protocol hash'),
    }
    gold = [p['gold'] for p in preds]
    pred = [p['prediction'] for p in preds]
    if run in LLM_RUNS:
        checks['llm_predictions_in_label_space_or_invalid'] = check(
            all(x in LABELS or x == INVALID for x in pred), 'LLM label space')
        checks['raw_output_present'] = check(all(isinstance(p.get('raw_output'), str) for p in preds), 'raw_output')
        precision, adapter = LLM_RUNS[run]
        if adapter:
            adir = ROOT / 'artifacts/llm' / f'{LLM_MODEL}_{adapter}' / 'adapter'
            local = file_digest(adir / 'adapter_model.safetensors')
            checks['adapter_hash_equals_mac_backup'] = check(
                result['model_identity']['adapter_sha256'] == local, 'adapter hash')
        checks['precision_matches_frozen'] = check(result['model_identity']['precision'] == precision, 'precision')
    else:
        checks['classifier_predictions_in_label_space'] = check(all(x in LABELS for x in pred), 'label space')
        checks['prediction_is_argmax_of_probabilities'] = check(
            all(max(p['probabilities'], key=p['probabilities'].get) == p['prediction'] for p in preds), 'argmax')
        checks['probabilities_sum_to_1'] = check(
            all(abs(sum(p['probabilities'].values()) - 1) < 1e-4 for p in preds), 'prob sum')
        if run in ENCODER_RUNS:
            w = ROOT / 'artifacts/encoders' / run / 'model.safetensors'
            checks['weights_hash_equals_saved_checkpoint'] = check(
                result['model_identity']['weights_sha256'] == file_digest(w), 'weights hash')
        else:
            checks['pipeline_hash_equals_saved_model'] = check(
                result['model_identity']['pipeline_sha256'] == file_digest(ROOT / 'artifacts' / f'{run}.joblib'),
                'pipeline hash')
    m = recompute(gold, pred)
    saved = result['metrics']
    diffs = [abs(m[k] - saved[k]) for k in ('accuracy', 'macro_f1', 'weighted_f1')]
    diffs += [abs(m['per_class'][l][k] - saved['per_class'][l][k])
              for l in LABELS for k in ('precision', 'recall', 'f1-score')]
    checks['metrics_recomputed_match'] = check(max(diffs) < TOL and m['invalid_outputs'] == saved['invalid_outputs'],
                                               f'metrics differ by {max(diffs)}')
    saved_cm = np.array(saved['confusion_matrix'])
    cm = m['confusion_matrix'] if saved_cm.shape[1] == len(LABELS) + 1 else m['confusion_matrix'][:len(LABELS), :len(LABELS)]
    checks['confusion_matrix_match'] = check(np.array_equal(cm[:len(LABELS)], saved_cm[:len(LABELS)]), 'confusion')
    return result, preds, m, checks, max(diffs)


def main():
    if file_digest(TEST_FILE) != EXPECTED_TEST_SHA256:
        raise SystemExit('Test split hash differs from the frozen value.')
    protocol_file = ROOT / 'notes/FINAL_PROTOCOL.md'  # not part of this repository
    if protocol_file.exists() and file_digest(protocol_file) != FROZEN_PROTOCOL_SHA256:
        print('NOTE: protocol file changed since freeze (allowed only in its Deviations section).')
    test_rows = read_jsonl(TEST_FILE)
    runs = TFIDF_RUNS + ENCODER_RUNS + list(LLM_RUNS)
    problems, audit, recomputed, encoded = [], {}, {}, {}
    index = {l: i for i, l in enumerate(LABELS)}
    for run in runs:
        result, preds, m, checks, maxdiff = audit_run(run, test_rows, problems)
        audit[run] = {'checks': checks, 'max_abs_metric_difference': maxdiff}
        recomputed[run] = m
        encoded[run] = np.array([index.get(p['prediction'], len(LABELS)) for p in preds])
    gold_labels = [t['label'] for t in test_rows]
    gold = np.array([index[l] for l in gold_labels])
    cluster, cluster_names = event_clusters(test_rows)
    write_json(OUT_DIR / 'test_audit.json', {
        'runs_audited': len(runs), 'all_checks_passed': not problems, 'problems': problems,
        'test_split_sha256': EXPECTED_TEST_SHA256, 'frozen_protocol_sha256': FROZEN_PROTOCOL_SHA256,
        'method': 'scikit-learn recomputation (independent of common.classification_metrics), '
                  f'tolerance {TOL}; row/gold/metadata equality with the processed test split; '
                  'hash checks against the local copies of checkpoints/adapters.',
        'runs': audit})
    if problems:
        raise SystemExit('Audit problems:\n' + '\n'.join(problems))

    # Per-model summaries (Section 4): mean +- sample SD over available seeds, no pooling.
    by_model = defaultdict(list)
    for run in runs:
        by_model[model_and_seed(run)[0]].append(run)
    def per_run(run):
        m = recomputed[run]
        out = {'macro_f1': m['macro_f1'], 'accuracy': m['accuracy'], 'invalid_outputs': m['invalid_outputs'],
               'per_class_f1': {l: m['per_class'][l]['f1-score'] for l in LABELS}}
        for l in PRIORITY_LABELS:
            i = index[l]
            out[f'{l}_recall'] = m['per_class'][l]['recall']
            out[f'{l}_false_negatives'] = int(((gold == i) & (encoded[run] != i)).sum())
        return out
    dev = json.loads((ROOT / 'results/comparison_official_dev.json').read_text())['models']
    dev_name = {'llm_zeroshot_bf16': 'llama31_8b_instruct_zeroshot_bf16',
                'llm_lora_r32': 'llama31_8b_instruct_lora_r32', 'llm_qlora_r32': 'llama31_8b_instruct_qlora_r32',
                'tfidf_logreg': 'tfidf_logreg'}
    models = {}
    for model, names in by_model.items():
        f1s = np.array([recomputed[r]['macro_f1'] for r in names])
        d = dev.get(dev_name.get(model, model), {})
        models[model] = {
            'runs': names, 'seeds': [model_and_seed(r)[1] for r in names],
            'macro_f1_mean': float(f1s.mean()),
            'macro_f1_sd': float(f1s.std(ddof=1)) if len(f1s) > 1 else None,
            'macro_f1_min_max': [float(f1s.min()), float(f1s.max())],
            'accuracy_mean': float(np.mean([recomputed[r]['accuracy'] for r in names])),
            'dev_macro_f1_mean': d.get('macro_f1_mean'),
            'per_run': {r: per_run(r) for r in names}}

    def paired(a, b):
        return {'run_a': a, 'run_b': b,
                'macro_f1_difference_row_bootstrap': paired_bootstrap(gold, encoded[a], encoded[b]),
                'event_checks': event_bootstrap(cluster, gold, encoded[a], encoded[b]),
                'mcnemar': mcnemar(gold, encoded[a], encoded[b])}
    llm = {'lora': 'lora_r32_official_seed{}', 'qlora': 'qlora_r32_official_seed{}'}
    ref = REFERENCE + '_official_seed{}'
    primary, decision = {}, {}
    for arm, pattern in (('QLoRA', llm['qlora']), ('LoRA', llm['lora'])):
        comps = {s: paired(pattern.format(s), ref.format(s)) for s in ('42', '43')}
        primary[arm] = comps
        diffs = [comps[s]['macro_f1_difference_row_bootstrap']['observed'] for s in comps]
        d = float(np.mean(diffs))
        cat = 'E' if d < 0 else 'A' if d <= 0.015 else 'B' if d <= 0.030 else 'C'
        cis = [comps[s]['macro_f1_difference_row_bootstrap']['ci95'] for s in comps]
        consistent = (all(lo > 0 for lo, hi in cis) if d > 0 else all(hi < 0 for lo, hi in cis) if d < 0 else False)
        decision[arm] = {'seed_differences': dict(zip(comps, diffs)), 'd': d, 'category': cat,
                         'row_ci95_by_seed': dict(zip(comps, cis)), 'consistent': consistent}
    d_max_arm = max(decision, key=lambda a: decision[a]['d'])
    headline = {'d_max': decision[d_max_arm]['d'], 'arm': d_max_arm,
                'category': decision[d_max_arm]['category']}

    secondary = {}
    for s in ('42', '43'):
        for arm, pattern in llm.items():
            secondary[f'{arm} - a2_tiny (seed{s})'] = paired(pattern.format(s), f'a2_tiny_official_seed{s}')
        secondary[f'qlora - lora (seed{s})'] = paired(llm['qlora'].format(s), llm['lora'].format(s))
        for arm, pattern in llm.items():
            secondary[f'zeroshot - {arm} (seed{s})'] = paired('zeroshot_bf16_official', pattern.format(s))
    vs_tfidf = {r: paired(r, TFIDF_RUNS[0]) for r in runs if r != TFIDF_RUNS[0]}
    mf = index['missing_or_found_people']
    missing_events = sorted({'+'.join(sorted(t['events'])) for t in test_rows if t['label'] == 'missing_or_found_people'})
    mf_by_event = defaultdict(int)
    for t in test_rows:
        if t['label'] == 'missing_or_found_people':
            mf_by_event['+'.join(sorted(t['events']))] += 1
    urgent_events = {'+'.join(sorted(t['events'])) for t in test_rows if t['label'] == 'requests_or_urgent_needs'}
    write_json(OUT_DIR / 'test_comparison_official.json', {
        'split': 'test', 'n': len(gold), 'protocol_sha256': FROZEN_PROTOCOL_SHA256,
        'reference_encoder': REFERENCE, 'models': models,
        'primary_comparisons': primary, 'decision_rules': {'arms': decision, 'headline': headline},
        'secondary_comparisons_descriptive': secondary, 'vs_tfidf': vs_tfidf,
        'event_caveat': {'missing_or_found_test_count': int((gold == mf).sum()),
                         'missing_or_found_events': len(missing_events),
                         'missing_or_found_by_event': dict(mf_by_event),
                         'urgent_test_count': int((gold == index['requests_or_urgent_needs']).sum()),
                         'urgent_events': len(urgent_events)},
        'event_clusters': {'n': len(cluster_names), 'names': cluster_names},
        'method': 'Paired IID row bootstrap (1,000, seed 42), exact McNemar, event checks as on '
                  'development; decision rules on unrounded seed-matched differences; no multiple-'
                  'comparison correction; secondary comparisons descriptive.'})
    for model, m in sorted(models.items(), key=lambda x: -x[1]['macro_f1_mean']):
        sd = f' ± {m["macro_f1_sd"]:.4f}' if m['macro_f1_sd'] is not None else ''
        print(f'{model:24s} n={len(m["runs"])} test {m["macro_f1_mean"]:.4f}{sd}  dev {m["dev_macro_f1_mean"]}')
    print(json.dumps({'decision_rules': decision, 'headline': headline}, indent=1))


if __name__ == '__main__':
    main()
