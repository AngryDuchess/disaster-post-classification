"""Build a short research record from saved measurements, without manual transcription."""
import json

import numpy as np

from common import LABELS, PRIORITY_LABELS, ROOT


def main():
    lines = [
        '# Exploratory CPU baseline results', '',
        'Fixed word TF-IDF + logistic regression, evaluated on development data only.',
        'These runs validate the pipeline; they do not test the encoder-versus-LLM comparison.', '',
        '| Protocol | Train | Dev | Accuracy | Macro-F1 | Macro-F1 bootstrap 95% interval |',
        '|---|---:|---:|---:|---:|---|',
    ]
    results = {}
    for protocol in ['official', 'text_disjoint']:
        path = ROOT / 'results' / f'tfidf_logreg_{protocol}_dev.json'
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        results[protocol] = result
        m, ci = result['metrics'], result['bootstrap_95pct_ci']['macro_f1']
        lines.append(f'| {protocol} | {result["train_rows"]:,} | {m["n"]:,} | '
                     f'{m["accuracy"]:.4f} | {m["macro_f1"]:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |')
    lines += ['', 'Intervals resample fixed predictions by row; they exclude training-seed '
              'variation and event dependence. The two protocols have slightly different '
              'development sets, so their headline scores are not a paired experiment.', '']
    for protocol, result in results.items():
        lines += [f'## {protocol}: per-class development performance', '',
                  '| Label | Support | Precision | Recall | F1 | False negatives |',
                  '|---|---:|---:|---:|---:|---:|']
        for label in LABELS:
            m = result['metrics']['per_class'][label]
            lines.append(f'| {label} | {m["support"]} | {m["precision"]:.4f} | '
                         f'{m["recall"]:.4f} | {m["f1-score"]:.4f} | {m["false_negatives"]} |')
        c = result['cost']
        lines += ['', f'- Majority-class baseline macro-F1: '
                  f'{result["majority_baseline"]["metrics"]["macro_f1"]:.4f}.',
                  f'- Fit wall time: {c["fit_wall_seconds"]:.2f} seconds.',
                  f'- Warm single-post p50/p95: {c["single_post_warm_p50_ms"]:.3f}/'
                  f'{c["single_post_warm_p95_ms"]:.3f} ms; includes vectorization and prediction.',
                  f'- Serialized pipeline size: {c["model_artifact_bytes"] / 1e6:.2f} MB (decimal).',
                  f'- Whole-process peak RSS: {c["process_peak_rss_bytes"] / 2**20:.1f} MiB; '
                  'includes training and loading, not inference-only memory.',
                  f'- Top-label ECE (15 equal-width bins): {result["calibration"]["ece"]:.4f}.',
                  f'- Convergence warnings: {len(result["convergence_warnings"])}.', '']
    lines += ['## Interpretation limits', '',
              '- Criticality is an analysis assumption, not a validated operational safety outcome.',
              '- Development results must not be compared numerically with the test scores of '
              'Han et al. or with Lamsal et al.\'s scores on different tasks and hardware.',
              '- Development set only; test results are in `TEST_RESULTS.md`.', '']
    (ROOT / 'results/BASELINE_RESULTS.md').write_text('\n'.join(lines))
    print('Updated results/BASELINE_RESULTS.md')
    summarize_encoders()


def summarize_encoders(protocol='official'):
    comparison_path = ROOT / 'results' / f'comparison_{protocol}_dev.json'
    runs = sorted((ROOT / 'results').glob(f'*_{protocol}_seed*_dev.json'))
    if not runs or not comparison_path.exists():
        return
    comparison = json.loads(comparison_path.read_text())
    encoders = {m: s for m, s in comparison['models'].items()
                if s.get('kind') != 'generative_llm'}
    lines = [
        f'# Compact encoder development results ({protocol})', '',
        'One shared fixed recipe for every encoder (5 epochs, AdamW, learning rate 5e-5, '
        'batch 32, max 128 tokens, float32, final-epoch checkpoint). No per-model tuning '
        'and no development-based checkpoint selection. Development data only.', '',
        '## Per run', '',
        '| Run | Encoder params | Accuracy | Macro-F1 | Row-bootstrap 95% | Fit min | '
        'CPU 1-post p50/p95 ms | MPS posts/s | Weights MB | ECE |',
        '|---|---:|---:|---:|---|---:|---|---:|---:|---:|',
    ]
    exceptions = []
    for path in runs:
        r = json.loads(path.read_text())
        m, c, ci = r['metrics'], r['cost'], r['bootstrap_95pct_ci']['macro_f1']
        exception = r['config'].get('recipe_exception')
        if exception:
            exceptions.append(f'- {r["model"]} seed {r["config"]["seed"]}: learning rate '
                              f'{r["config"]["learning_rate"]:g} instead of '
                              f'{exception["shared_learning_rate"]:g}. {exception["reason"]}.')
        lines.append(
            f'| {r["model"]} seed {r["config"]["seed"]}{" ‡" if exception else ""} | '
            f'{r["parameters"]["encoder"] / 1e6:.2f}M | '
            f'{m["accuracy"]:.4f} | {m["macro_f1"]:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | '
            f'{c["fit_wall_seconds"] / 60:.1f} | {c["single_post_warm_p50_ms"]:.2f}/'
            f'{c["single_post_warm_p95_ms"]:.2f} | '
            f'{c["whole_split_throughput_posts_per_second"]:.0f} | '
            f'{c["model_artifact_bytes"] / 1e6:.1f} | {r["calibration"]["ece"]:.4f} |')
    if exceptions:
        lines += ['', '‡ Disclosed exception to the shared recipe:'] + exceptions
    lines += ['', '## Seed-averaged, with the TF-IDF reference', '',
              '| Model | Runs | Accuracy | Macro-F1 mean ± SD | ' +
              ' | '.join(f'{label} recall' for label in PRIORITY_LABELS) + ' |',
              '|---|---:|---:|---|' + '---:|' * len(PRIORITY_LABELS)]
    for model, s in encoders.items():
        sd = f' ± {s["macro_f1_sd"]:.4f}' if s['macro_f1_sd'] is not None else ''
        recalls = ' | '.join(
            f'{s["per_class_recall_mean"][label]:.3f} '
            f'[{s["per_class_recall_min_max"][label][0]:.3f}–'
            f'{s["per_class_recall_min_max"][label][1]:.3f}]'
            for label in PRIORITY_LABELS)
        lines.append(f'| {model} | {len(s["runs"])} | {s["accuracy_mean"]:.4f} | '
                     f'{s["macro_f1_mean"]:.4f}{sd} | {recalls} |')
    lines += ['', 'Recall brackets give the minimum and maximum across seeds.', '',
              '## Per-class F1, seed-averaged', '',
              '| Label | ' + ' | '.join(encoders) + ' |',
              '|---|' + '---:|' * len(encoders)]
    for label in LABELS:
        lines.append(f'| {label} | ' + ' | '.join(
            f'{s["per_class_f1_mean"][label]:.4f}' for s in encoders.values()) + ' |')
    lines += ['', '## Paired tests on identical development rows', ''] + PAIRED_HEADER
    paired = [(f'{name} - {comparison["reference"]}', v['macro_f1_difference_vs_reference'],
               v['event_bootstrap_vs_reference'], v['mcnemar_vs_reference'])
              for name, v in comparison['vs_reference'].items()
              if name.split('/')[0] in encoders]
    paired += [(name, v['macro_f1_difference'], v['event_bootstrap'], v['mcnemar'])
               for name, v in comparison['seed_matched_head_to_head'].items()]
    lines += [paired_row(*row) for row in paired]
    lines += ['', 'Event columns: the macro-F1 difference range when any single event is '
              'removed, and the number of events where the first/second model is more '
              'accurate. The skewed 20-cluster event bootstrap is stored in the comparison '
              'JSON as a sensitivity check only.']
    lines += ['', '## Interpretation limits', '',
              '- ' + comparison['method'],
              '- All encoders share one untuned recipe. A difference may reflect fit to that '
              'recipe rather than the checkpoint itself; Lamsal et al. fine-tuned up to 30 epochs at 1e-5.',
              '- The models differ in pretraining corpus, tokenizer, depth, width, and size; '
              'a gap is not a causal estimate of crisis-domain specialization.',
              '- MPS training is not bitwise deterministic. Seed spread shows training variation.',
              '- The CPU latency and MPS throughput columns were measured at the end of each '
              'training run on an Apple M3 (CPU: one thread, batch 1; MPS: batch 32), not in '
              'a controlled benchmark; the paper\'s cost figures come from `benchmark_inference_cost.py`.',
              '- Development set only; test results are in `TEST_RESULTS.md`.', '']
    out = ROOT / 'results/ENCODER_RESULTS.md'
    out.write_text('\n'.join(lines))
    print(f'Updated {out.relative_to(ROOT)}')
    summarize_llm(protocol)


PAIRED_HEADER = ['| Comparison | Macro-F1 difference | Row-bootstrap 95% | '
                 'Leave-one-event-out range | Events won (first–second) | '
                 'Only first correct | Only second correct | McNemar p |',
                 '|---|---:|---|---|---:|---:|---:|---:|']


def paired_row(name, d, e, t):
    loo = e['leave_one_event_out_range']
    return (f'| {name} | {d["observed"]:+.4f} | [{d["ci95"][0]:+.4f}, {d["ci95"][1]:+.4f}] | '
            f'[{loo[0]:+.4f}, {loo[1]:+.4f}] | {e["events_where_a_more_accurate"]}–'
            f'{e["events_where_b_more_accurate"]} | {t["a_correct_b_wrong"]} | '
            f'{t["b_correct_a_wrong"]} | {t["p_value"]:.2g} |')


def summarize_llm(protocol='official'):
    llm_results = sorted((ROOT / 'results/llm').glob(f'*_{protocol}*_dev.json'))
    llm_results = [p for p in llm_results if '_smoke' not in p.name]
    comparison_path = ROOT / 'results' / f'comparison_{protocol}_dev.json'
    if not llm_results or not comparison_path.exists():
        return
    comparison = json.loads(comparison_path.read_text())
    lines = [
        f'# Generative LLM development results ({protocol})', '',
        'Llama 3.1 8B-Instruct with Han et al.\'s recipe (LoRA r32/α64 on all seven projections, '
        'lr 2e-4 cosine, warm-up 0.03, batch 4×4, 3 epochs, max 512 tokens; QLoRA = NF4 + '
        'double quantization), single-task humanitarian prompt, greedy decoding. Every '
        'development row is scored; outputs that are not one valid JSON label are errors. '
        'The runs use answer-token-only loss and max_grad_norm=1.0; these settings '
        'are our choices, not stated by Han et al.', '',
        '## Per run', '',
        '| Run | Accuracy | Macro-F1 | Row-bootstrap 95% | Invalid (strict / lenient) | ' +
        ' | '.join(f'{label} recall' for label in PRIORITY_LABELS) + ' |',
        '|---|---:|---:|---|---:|' + '---:|' * len(PRIORITY_LABELS)]
    runs = sorted([json.loads(p.read_text()) for p in llm_results],
                  key=lambda r: (r['config']['mode'], r['config'].get('seed', -1)))
    def run_label(r):
        mode = r['config']['mode']
        return (f'{mode} seed {r["config"]["seed"]}'
                if not mode.startswith('zeroshot') else mode + ' (no training)')

    for r in runs:
        m, ci = r['metrics'], r['bootstrap_95pct_ci']['macro_f1']
        lines.append(f'| {run_label(r)} | {m["accuracy"]:.4f} | {m["macro_f1"]:.4f} | '
                     f'[{ci[0]:.4f}, {ci[1]:.4f}] | {m["invalid_outputs"]} / '
                     f'{r["lenient_parse_diagnostic"]["invalid_outputs"]} | ' + ' | '.join(
                         f'{m["per_class"][label]["recall"]:.3f}' for label in PRIORITY_LABELS) + ' |')

    lines += ['', '## Variation across training seeds', '',
              '| Configuration | Runs | Accuracy mean | Macro-F1 mean ± SD | Macro-F1 range | ' +
              ' | '.join(f'{label} recall mean' for label in PRIORITY_LABELS) + ' |',
              '|---|---:|---:|---|---|' + '---:|' * len(PRIORITY_LABELS)]
    for model, s in comparison['models'].items():
        if s.get('kind') != 'generative_llm':
            continue
        sd = f' ± {s["macro_f1_sd"]:.4f}' if s['macro_f1_sd'] is not None else ''
        low, high = s['macro_f1_min_max']
        lines.append(f'| {model} | {len(s["runs"])} | {s["accuracy_mean"]:.4f} | '
                     f'{s["macro_f1_mean"]:.4f}{sd} | [{low:.4f}, {high:.4f}] | ' +
                     ' | '.join(f'{s["per_class_recall_mean"][label]:.3f}'
                                for label in PRIORITY_LABELS) + ' |')
    lines += ['', 'SD is the sample standard deviation across available training seeds, '
              'not a confidence interval. Zero-shot is one deterministic evaluation, '
              'not a training replicate. Row-bootstrap intervals above describe each '
              'fixed prediction set and exclude training-seed variation.', '',
              '## LoRA versus QLoRA at matching seeds', '',
              'Differences are first model minus second model. Each row uses one matched '
              'training seed; these intervals do not establish an effect across seeds.', ''] + PAIRED_HEADER
    llm_pairs = comparison.get('llm_seed_matched_head_to_head', {})
    lines += [paired_row(name, v['macro_f1_difference'], v['event_bootstrap'], v['mcnemar'])
              for name, v in llm_pairs.items()]
    lines += ['', '## Paired comparisons with the classifiers (identical rows)', '',
              'Each trained LLM is compared with classifier runs having the same seed. '
              'A classifier without that seed is omitted; seedless zero-shot uses seed-42 '
              'classifiers as references. The fixed TF-IDF baseline is compared with each '
              'LLM run separately. No confidence intervals or p-values are averaged across seeds.',
              'Event columns show the macro-F1 difference range after omitting each event '
              'and the event accuracy wins (first–second).', ''] + PAIRED_HEADER
    pairs = comparison.get('llm_vs_classifiers', {})
    lines += [paired_row(name, v['macro_f1_difference'], v['event_bootstrap'], v['mcnemar'])
              for name, v in pairs.items()]
    lines += ['', '### Priority-class recall differences (LLM minus classifier)', '',
              '| Comparison | ' + ' | '.join(PRIORITY_LABELS) + ' |',
              '|---|' + '---|' * len(PRIORITY_LABELS)]
    for name, v in pairs.items():
        diffs = v['event_bootstrap']['priority_recall_difference']
        lines.append(f'| {name} | ' + ' | '.join(
            f'{diffs[label]["observed"]:+.3f}' for label in PRIORITY_LABELS) + ' |')

    lines += ['', 'Inference cost on one machine is summarised by `summarize_cost_benchmark.py` '
              '(`results/COST_RESULTS.md`).',
              '', '## Interpretation limits', '',
              '- ' + comparison['method'],
              '- The LLM prompt is Han et al.\'s template reduced to the single humanitarian task; '
              'this is not a replication of their dual-task setup or their test scores.',
              '- Training-seed counts and spread are shown above; a small number of seeds '
              'does not establish a general LoRA/QLoRA quality ranking. Encoder seed spread '
              'is in `ENCODER_RESULTS.md`.',
              '- Development set only; test results are in `TEST_RESULTS.md`.', '']
    out = ROOT / 'results/LLM_RESULTS.md'
    out.write_text('\n'.join(lines))
    print(f'Updated {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
