"""Fixed TF-IDF/logistic-regression baseline; development evaluation by default."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
import resource
import time
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from common import (LABELS, ROOT, classification_metrics, file_digest,
                    read_jsonl, write_json, write_jsonl)


def bootstrap_intervals(gold, pred, repeats=1000, seed=42):
    """Sampling uncertainty of fixed predictions, not training-seed variation."""
    label_index = {label: i for i, label in enumerate(LABELS)}
    encoded = np.array([label_index[g] * len(LABELS) + label_index[p]
                        for g, p in zip(gold, pred)])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        sampled = encoded[rng.integers(0, len(encoded), size=len(encoded))]
        matrix = np.bincount(sampled, minlength=len(LABELS) ** 2).reshape(
            len(LABELS), len(LABELS))
        tp = matrix.diagonal()
        denom = matrix.sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2 * tp, denom, out=np.zeros(len(LABELS)), where=denom > 0)
        values.append([float(tp.sum() / len(encoded)), float(f1.mean())])
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    return {'accuracy': [float(low[0]), float(high[0])],
            'macro_f1': [float(low[1]), float(high[1])],
            'replicates': repeats, 'seed': seed,
            'method': 'IID row bootstrap of fixed development predictions; event dependence is not modeled.'}


def calibration(gold, probability, classes, bins=15):
    predicted = classes[probability.argmax(axis=1)]
    confidence = probability.max(axis=1)
    correct = np.array(gold) == predicted
    indices = np.minimum((confidence * bins).astype(int), bins - 1)
    details, ece = [], 0.0
    for i in range(bins):
        mask = indices == i
        n = int(mask.sum())
        if n:
            accuracy, mean_confidence = float(correct[mask].mean()), float(confidence[mask].mean())
            ece += n / len(gold) * abs(accuracy - mean_confidence)
            details.append({'bin': i, 'n': n, 'accuracy': accuracy,
                            'mean_confidence': mean_confidence})
    return {'ece': ece, 'n_equal_width_bins': bins, 'bins': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', choices=['official', 'text_disjoint'], required=True)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--evaluate-test', action='store_true',
                        help='Explicitly acknowledge running final-test evaluation.')
    args = parser.parse_args()
    if args.split == 'test' and not args.evaluate_test:
        parser.error('Test scoring requires --evaluate-test. Use development for exploratory work.')
    data = ROOT / 'data/processed' / args.protocol
    train, evaluation = read_jsonl(data / 'train.jsonl'), read_jsonl(data / f'{args.split}.jsonl')
    x_train, y_train = [r['text'] for r in train], [r['label'] for r in train]
    x_eval, y_eval = [r['text'] for r in evaluation], [r['label'] for r in evaluation]
    config = {'ngram_range': [1, 2], 'min_df': 2, 'max_features': 100000,
              'sublinear_tf': True, 'lowercase': True,
              'C': 1.0, 'class_weight': None, 'solver': 'lbfgs',
              'max_iter': 1000, 'random_state': 42, 'cpu_threads': 1}
    model = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000,
                                 sublinear_tf=True)),
        ('classifier', LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs',
                                          random_state=42)),
    ])
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        print(f'Fit complete: {args.protocol}, {fit_seconds:.2f}s', flush=True)
        started = time.perf_counter()
        predictions = model.predict(x_eval).tolist()
        bulk_seconds = time.perf_counter() - started
        probability = model.predict_proba(x_eval)
        # Fixed random subset to reduce ordering bias in exploratory timing.
        rng = np.random.default_rng(42)
        probe_ids = rng.choice(len(x_eval), size=min(300, len(x_eval)), replace=False)
        for i in probe_ids[:20]:
            model.predict([x_eval[int(i)]])
        latencies = []
        for i in probe_ids:
            started = time.perf_counter()
            model.predict([x_eval[int(i)]])
            latencies.append(time.perf_counter() - started)
    output = ROOT / 'results' / f'tfidf_logreg_{args.protocol}_{args.split}'
    artifact = ROOT / 'artifacts' / f'tfidf_logreg_{args.protocol}.joblib'
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact, compress=0)
    started = time.perf_counter()
    loaded_model = joblib.load(artifact)
    cached_load_seconds = time.perf_counter() - started
    if loaded_model.predict(x_eval[:10]).tolist() != predictions[:10]:
        raise RuntimeError('Saved model did not reproduce predictions.')
    majority = Counter(y_train).most_common(1)[0][0]
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': args.protocol, 'evaluation_split': args.split,
        'train_rows': len(train), 'config': config,
        'data_manifest_sha256': file_digest(ROOT / 'data/manifest.json'),
        'processed_data_sha256': {name: file_digest(data / f'{name}.jsonl')
                                  for name in ['train', args.split]},
        'metrics': classification_metrics(y_eval, predictions),
        'bootstrap_95pct_ci': bootstrap_intervals(y_eval, predictions),
        'calibration': calibration(y_eval, probability, model.named_steps['classifier'].classes_),
        'majority_baseline': {'label': majority,
                             'metrics': classification_metrics(y_eval, [majority] * len(y_eval))},
        'cost': {
            'fit_wall_seconds': fit_seconds,
            'whole_split_predict_seconds': bulk_seconds,
            'whole_split_throughput_posts_per_second': len(x_eval) / bulk_seconds,
            'single_post_warm_p50_ms': float(np.percentile(latencies, 50) * 1000),
            'single_post_warm_p95_ms': float(np.percentile(latencies, 95) * 1000),
            'single_post_timing_samples': len(latencies),
            'model_artifact_bytes': artifact.stat().st_size,
            'cached_model_load_seconds': cached_load_seconds,
            'process_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                                     * (1 if platform.system() == 'Darwin' else 1024),
            'rss_scope': 'Whole process high-water mark, including data loading and fitting; NOT inference-only memory.',
            'load_scope': 'Same-process reload with warm filesystem cache; NOT cold-start latency.',
            'timing_scope': 'TF-IDF transform plus classifier.predict; 1 CPU thread. Preliminary local timings.',
        },
        'convergence_warnings': [str(w.message) for w in observed],
        'optimizer_iterations': model.named_steps['classifier'].n_iter_.tolist(),
        'environment': {
            'python': platform.python_version(), 'platform': platform.platform(),
            'cpu': 'Apple M3', 'system_memory_bytes': 17179869184,
            'packages': {name: importlib.metadata.version(name)
                         for name in ['numpy', 'scipy', 'scikit-learn', 'pyarrow', 'joblib']},
        },
        'limitations': [
            'One fixed classical model configuration, not a neural-model or compression experiment.',
            'No hyperparameter search, independent training seeds, or unseen-event evaluation.',
            'Confidence intervals reflect row sampling only, not training or event variation.',
            'Priority categories have not been validated as operational safety outcomes.',
            'Text-disjoint protocol does not rule out semantic or pretraining contamination.',
        ],
    }
    write_json(output.with_suffix('.json'), result)
    # Retain row identity and probabilities so later paired analyses need no model rerun.
    classes = model.named_steps['classifier'].classes_.tolist()
    write_jsonl(output.with_suffix('.predictions.jsonl'), [
        {'row_id': row['row_id'], 'tweet_ids': row['tweet_ids'], 'events': row['events'],
         'gold': row['label'], 'prediction': pred,
         'probabilities': dict(zip(classes, map(float, probabilities)))}
        for row, pred, probabilities in zip(evaluation, predictions, probability)
    ])
    print(json.dumps({'protocol': args.protocol, 'split': args.split,
                      'accuracy': result['metrics']['accuracy'],
                      'macro_f1': result['metrics']['macro_f1'],
                      'bootstrap_95pct_ci': result['bootstrap_95pct_ci'],
                      'convergence_warnings': result['convergence_warnings']}, indent=2))


if __name__ == '__main__':
    main()
