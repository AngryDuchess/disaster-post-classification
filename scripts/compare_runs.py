"""Paired comparisons of saved development predictions on identical rows."""
import argparse
from collections import defaultdict
import json
import re

import numpy as np

from common import LABELS, PRIORITY_LABELS, ROOT, read_jsonl, write_json

RUN_PATTERN = re.compile(r'^(?P<model>.+)_(?P<protocol>official|text_disjoint)'
                         r'(?:_seed(?P<seed>\d+))?_dev\.predictions\.jsonl$')


def load_runs(protocol):
    """Encoder/baseline runs from results/, generative LLM runs from results/llm/."""
    runs, llm = {}, set()
    for folder in ['results', 'results/llm']:
        for path in sorted((ROOT / folder).glob('*_dev.predictions.jsonl')):
            match = RUN_PATTERN.match(path.name)
            if match and match['protocol'] == protocol:
                name = match['model'] + (f'/seed{match["seed"]}' if match['seed'] else '')
                runs[name] = read_jsonl(path)
                if folder.endswith('llm'):
                    llm.add(name)
    return runs, llm


def llm_pairings(runs, llm_runs, reference):
    """Keep every LLM seed distinct and compare trained models at matching seeds.

    Seedless zero-shot runs use seed-42 classifiers as a declared reference, not
    as another training replicate. Classifiers missing a seed are not substituted.
    """
    classifiers, trained_llms = defaultdict(dict), defaultdict(dict)
    for name in sorted(runs):
        model, sep, seed = name.partition('/')
        if sep:
            target = trained_llms if name in llm_runs else classifiers
            target[seed][model] = name
    versus_classifiers, head_to_head = {}, {}
    for name in sorted(llm_runs):
        model, sep, seed = name.partition('/')
        seed = seed if sep else 'seed42'
        for classifier, other in sorted(classifiers.get(seed, {}).items()):
            versus_classifiers[f'{model} - {classifier} ({seed})'] = (name, other)
        if reference in runs:
            versus_classifiers[f'{name} - {reference}'] = (name, reference)
    for seed, members in sorted(trained_llms.items()):
        models = sorted(members)
        for i, a in enumerate(models):
            for b in models[:i]:
                head_to_head[f'{a} - {b} ({seed})'] = (members[a], members[b])
    return versus_classifiers, head_to_head


def per_class_f1(gold, pred):
    """gold/pred are integer arrays; pred == len(LABELS) marks an invalid output, which
    is a false negative for its gold class and a positive for no class."""
    k = len(LABELS)
    matrix = np.bincount(gold * (k + 1) + pred, minlength=k * (k + 1)).reshape(k, k + 1)
    tp = matrix[:, :k].diagonal()
    denom = matrix[:, :k].sum(axis=0) + matrix.sum(axis=1)
    return np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)


def event_clusters(rows):
    """One cluster per disaster event. Rows matched to several candidate events (identical
    texts across events) form their own cluster rather than being assigned arbitrarily."""
    keys = ['+'.join(sorted(r['events'])) for r in rows]
    names = sorted(set(keys))
    index = {name: i for i, name in enumerate(names)}
    return np.array([index[key] for key in keys]), names


def event_bootstrap(cluster, gold, pred_a, pred_b, repeats=1000, seed=42):
    """Paired cluster bootstrap: resample whole events with replacement, keep each event's
    rows together, and recompute macro-F1 and priority-class recall differences."""
    k, n_clusters = len(LABELS), int(cluster.max()) + 1

    def counts(pred):
        flat = (cluster * k + gold) * (k + 1) + pred
        return np.bincount(flat, minlength=n_clusters * k * (k + 1)).reshape(
            n_clusters, k, k + 1).astype(float)

    def scores(matrix):
        tp = np.diagonal(matrix[..., :k], axis1=-2, axis2=-1)
        denom = matrix[..., :k].sum(axis=-2) + matrix.sum(axis=-1)
        support = matrix.sum(axis=-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
            recall = np.where(support > 0, tp / support, np.nan)
        return f1.mean(axis=-1), recall

    count_a, count_b = counts(pred_a), counts(pred_b)
    weights = np.random.default_rng(seed).multinomial(
        n_clusters, np.full(n_clusters, 1 / n_clusters), size=repeats)
    macro_a, recall_a = scores(np.einsum('rc,ckl->rkl', weights, count_a))
    macro_b, recall_b = scores(np.einsum('rc,ckl->rkl', weights, count_b))
    observed_a, observed_recall_a = scores(count_a.sum(axis=0))
    observed_b, observed_recall_b = scores(count_b.sum(axis=0))
    diffs = macro_a - macro_b
    recall_diffs = {}
    for label in PRIORITY_LABELS:
        i = LABELS.index(label)
        d = recall_a[:, i] - recall_b[:, i]
        recall_diffs[label] = {
            'observed': float(observed_recall_a[i] - observed_recall_b[i]),
            'ci95': [float(x) for x in np.nanpercentile(d, [2.5, 97.5])],
            'replicates_without_class': int(np.isnan(d).sum())}
    # Deterministic event checks, easier to read than a 20-cluster bootstrap: the difference
    # with each single event removed, and per-event accuracy wins.
    loo = [scores(count_a.sum(axis=0) - count_a[c])[0] - scores(count_b.sum(axis=0) - count_b[c])[0]
           for c in range(n_clusters)]
    correct_a = np.trace(count_a[:, :, :k], axis1=1, axis2=2)
    correct_b = np.trace(count_b[:, :, :k], axis1=1, axis2=2)
    return {'observed': float(observed_a - observed_b),
            'ci95': [float(x) for x in np.percentile(diffs, [2.5, 97.5])],
            'bootstrap_mean': float(diffs.mean()),
            'share_of_replicates_a_better': float((diffs > 0).mean()),
            'clusters': n_clusters, 'priority_recall_difference': recall_diffs,
            'leave_one_event_out_range': [float(min(loo)), float(max(loo))],
            'events_where_a_more_accurate': int((correct_a > correct_b).sum()),
            'events_where_b_more_accurate': int((correct_a < correct_b).sum())}


def paired_bootstrap(gold, pred_a, pred_b, repeats=1000, seed=42):
    """Distribution of macro-F1(a) - macro-F1(b) under shared row resampling."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(repeats):
        rows = rng.integers(0, len(gold), size=len(gold))
        diffs.append(per_class_f1(gold[rows], pred_a[rows]).mean()
                     - per_class_f1(gold[rows], pred_b[rows]).mean())
    diffs = np.array(diffs)
    return {'observed': float(per_class_f1(gold, pred_a).mean()
                              - per_class_f1(gold, pred_b).mean()),
            'ci95': [float(x) for x in np.percentile(diffs, [2.5, 97.5])],
            'share_of_replicates_a_better': float((diffs > 0).mean())}


def mcnemar(gold, pred_a, pred_b):
    """Exact two-sided McNemar test on per-row correctness."""
    from scipy.stats import binomtest
    a_only = int(((pred_a == gold) & (pred_b != gold)).sum())
    b_only = int(((pred_a != gold) & (pred_b == gold)).sum())
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {'a_correct_b_wrong': a_only, 'b_correct_a_wrong': b_only, 'p_value': float(p)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=['official', 'text_disjoint'], default='official')
    parser.add_argument('--reference', default='tfidf_logreg')
    args = parser.parse_args()
    runs, llm_runs = load_runs(args.protocol)
    if args.reference not in runs:
        raise SystemExit(f'Reference run {args.reference!r} not found.')
    index = {label: i for i, label in enumerate(LABELS)}
    reference = runs[args.reference]
    row_ids = [r['row_id'] for r in reference]
    if len(set(row_ids)) != len(row_ids):
        raise SystemExit('Reference contains repeated row IDs.')
    gold_labels = [r['gold'] for r in reference]
    gold = np.array([index[label] for label in gold_labels])
    cluster, cluster_names = event_clusters(reference)
    invalid = len(LABELS)
    encoded = {}
    for name, rows in runs.items():
        if [r['row_id'] for r in rows] != row_ids:
            raise SystemExit(f'{name} was not scored on the same rows as the reference.')
        if [r['gold'] for r in rows] != gold_labels:
            raise SystemExit(f'{name} has different gold labels from the reference.')
        encoded[name] = np.array([index.get(r['prediction'], invalid) for r in rows])
        if name not in llm_runs and (encoded[name] == invalid).any():
            raise SystemExit(f'{name} is a classifier run with predictions outside the label space.')

    by_model = defaultdict(list)
    for name in encoded:
        by_model[name.split('/')[0]].append(name)
    models = {}
    for model, names in sorted(by_model.items()):
        f1 = np.array([per_class_f1(gold, encoded[n]) for n in names])
        recall = np.array([[((encoded[n] == i) & (gold == i)).sum() / (gold == i).sum()
                            for i in range(len(LABELS))] for n in names])
        models[model] = {
            'kind': 'generative_llm' if names[0] in llm_runs else 'classifier',
            'runs': names,
            'invalid_outputs': [int((encoded[n] == invalid).sum()) for n in names],
            'macro_f1_mean': float(f1.mean(axis=1).mean()),
            'macro_f1_sd': float(f1.mean(axis=1).std(ddof=1)) if len(names) > 1 else None,
            'macro_f1_min_max': [float(f1.mean(axis=1).min()), float(f1.mean(axis=1).max())],
            'accuracy_mean': float(np.mean([(encoded[n] == gold).mean() for n in names])),
            'per_class_f1_mean': dict(zip(LABELS, f1.mean(axis=0).tolist())),
            'per_class_recall_mean': dict(zip(LABELS, recall.mean(axis=0).tolist())),
            'per_class_recall_min_max': {l: [float(recall[:, i].min()), float(recall[:, i].max())]
                                         for i, l in enumerate(LABELS)},
        }
    def paired(a, b):
        return {'run_a': a, 'run_b': b,
                'macro_f1_difference': paired_bootstrap(gold, encoded[a], encoded[b]),
                'event_bootstrap': event_bootstrap(cluster, gold, encoded[a], encoded[b]),
                'mcnemar': mcnemar(gold, encoded[a], encoded[b])}

    comparisons = {}
    for name in encoded:
        if name != args.reference:
            p = paired(name, args.reference)
            comparisons[name] = {'macro_f1_difference_vs_reference': p['macro_f1_difference'],
                                 'event_bootstrap_vs_reference': p['event_bootstrap'],
                                 'mcnemar_vs_reference': p['mcnemar']}
    # Seed-matched model-vs-model comparisons among neural classifier runs.
    seeded = defaultdict(dict)
    for name in encoded:
        if '/' in name and name not in llm_runs:
            model, seed = name.split('/')
            seeded[seed][model] = name
    head_to_head = {}
    for seed, members in sorted(seeded.items()):
        names = sorted(members)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                head_to_head[f'{a} - {b} ({seed})'] = paired(members[a], members[b])
    llm_classifier_pairs, llm_pairs = llm_pairings(encoded, llm_runs, args.reference)
    llm_vs_classifiers = {name: paired(*members)
                          for name, members in llm_classifier_pairs.items()}
    llm_head_to_head = {name: paired(*members) for name, members in llm_pairs.items()}
    result = {'protocol': args.protocol, 'split': 'dev', 'n': len(gold),
              'reference': args.reference, 'priority_labels_analysis_only': PRIORITY_LABELS,
              'models': models, 'vs_reference': comparisons,
              'seed_matched_head_to_head': head_to_head,
              'llm_vs_classifiers': llm_vs_classifiers,
              'llm_seed_matched_head_to_head': llm_head_to_head,
              'event_clusters': {'n': len(cluster_names), 'names': cluster_names,
                                 'rows': np.bincount(cluster).tolist()},
              'method': ('Paired IID row bootstrap and paired event-cluster bootstrap (whole '
                         'disaster events resampled with replacement; 1,000 replicates, seed 42 '
                         'each), plus exact McNemar tests on identical development rows. With '
                         f'only {len(cluster_names)} event clusters the event-bootstrap '
                         'percentile intervals are skewed and biased (replicate macro-F1 is '
                         'lower than observed): treat them as a sensitivity check, alongside '
                         'the leave-one-event-out range and per-event accuracy wins. Missing/'
                         'found people occurs in only 4 development events. Invalid LLM '
                         'outputs count as errors. p-values are unadjusted for multiple '
                         'comparisons.')}
    write_json(ROOT / 'results' / f'comparison_{args.protocol}_dev.json', result)
    for model, m in models.items():
        sd = f' ± {m["macro_f1_sd"]:.4f}' if m['macro_f1_sd'] is not None else ''
        print(f'{model:24s} n_runs={len(m["runs"])} macro-F1 {m["macro_f1_mean"]:.4f}{sd}')


if __name__ == '__main__':
    main()
