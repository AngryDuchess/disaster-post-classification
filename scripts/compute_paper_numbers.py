"""Derive the numbers quoted in the Results section of the paper from saved test files.

Reads results/test/*.predictions.jsonl, results/test_analysis/test_comparison_official.json
and the two cost-benchmark JSONs (ratios recomputed from them). Writes
results/test_analysis/paper_text_numbers.json. Reads only; scores nothing new.
"""
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / 'results/test'
URGENT, MISSING = 'requests_or_urgent_needs', 'missing_or_found_people'


def load(name):
    return [json.loads(line) for line in open(TEST / f'{name}.predictions.jsonl')]


def class_stats(rows, label):
    tp = sum(r['gold'] == label and r['prediction'] == label for r in rows)
    gold = sum(r['gold'] == label for r in rows)
    pred = sum(r['prediction'] == label for r in rows)
    return {'gold': gold, 'predicted': pred, 'tp': tp, 'recall': tp / gold,
            'precision': tp / pred if pred else None}


def mean(xs):
    return statistics.mean(xs)


out = {}
runs = {
    'reference_h384': [f'xtremedistil_l6_h384_official_seed{s}_test' for s in (42, 43, 44)],
    'reference_h384_seeds42_43': [f'xtremedistil_l6_h384_official_seed{s}_test' for s in (42, 43)],
    'lora': [f'lora_r32_official_seed{s}_test' for s in (42, 43)],
    'qlora': [f'qlora_r32_official_seed{s}_test' for s in (42, 43)],
    'zeroshot': ['zeroshot_bf16_official_test'],
    'tfidf': ['tfidf_logreg_official_test'],
}
loaded = {k: [load(n) for n in v] for k, v in runs.items()}

# Priority-class precision/recall (mean over seeds) for the reference and 8B arms.
out['priority_classes'] = {}
for arm in ('reference_h384', 'reference_h384_seeds42_43', 'lora', 'qlora', 'zeroshot', 'tfidf'):
    per = {}
    for label in (URGENT, MISSING):
        stats = [class_stats(rows, label) for rows in loaded[arm]]
        per[label] = {k: mean([s[k] for s in stats]) for k in ('gold', 'predicted', 'tp', 'recall', 'precision')}
    out['priority_classes'][arm] = per

# Zero-shot: predicted versus gold count per class, invalid outputs.
zs = loaded['zeroshot'][0]
gold = Counter(r['gold'] for r in zs)
pred = Counter(r['prediction'] for r in zs)
out['zeroshot_counts'] = {lab: {'gold': gold[lab], 'predicted': pred.get(lab, 0)} for lab in sorted(gold)}
out['zeroshot_invalid'] = sum(1 for r in zs if r['prediction'] not in gold)

# Every model versus TF-IDF: smallest difference and whether all row CIs exclude zero.
comp = json.load(open(ROOT / 'results/test_analysis/test_comparison_official.json'))
vs = {}
for k, v in comp['vs_tfidf'].items():
    b = v['macro_f1_difference_row_bootstrap']
    vs[k] = b
out['vs_tfidf_raw_keys'] = sorted(next(iter(vs.values())).keys())
out['vs_tfidf'] = vs

# Agreement between 8B arms and the reference at matched seeds (share of identical labels).
agree = {}
for arm in ('lora', 'qlora'):
    for i, s in enumerate((42, 43)):
        a, b = loaded[arm][i], loaded['reference_h384'][i]
        agree[f'{arm}_seed{s}'] = mean([x['prediction'] == y['prediction'] for x, y in zip(a, b)])
out['agreement_with_reference'] = agree

# Same-machine cost ratios, 8B configurations versus encoders.
GPU = json.loads((ROOT / 'results/cost_benchmark/inference_cost_gpu_dev.json').read_text())['models']
CPU = json.loads((ROOT / 'results/cost_benchmark/inference_cost_cpu_dev.json').read_text())['models']
ENC = ['bert_tiny', 'bert_mini', 'electra_small_disc', 'electra_small_gen', 'xtremedistil_l6_h256',
       'xtremedistil_l6_h384', 'albert_base', 'a2_tiny', 'a2_small', 'a2_medium']
LLM = ['llm_zeroshot_bf16', 'llm_lora_bf16', 'llm_lora_bf16_merged', 'llm_qlora_nf4']
b1 = lambda k: GPU[k]['gpu_batch1']['single_post_p50_ms_median_of_rounds']
b64 = lambda k: GPU[k]['gpu_batch64']['tweets_per_second_median_of_rounds']
m1 = lambda k: GPU[k]['gpu_batch1']['gpu_peak_allocated_bytes_max'] / 1e9
m64 = lambda k: GPU[k]['gpu_batch64']['gpu_peak_allocated_bytes_max'] / 1e9
cpu1 = lambda k: CPU[k]['cpu_batch1']['single_post_p50_ms_median_of_rounds']
ref = 'xtremedistil_l6_h384'
out['cost'] = {
 'encoder_gpu_b1_ms_range': [min(map(b1, ENC)), max(map(b1, ENC))],
 'encoder_gpu_b64_range': [min(map(b64, ENC)), max(map(b64, ENC))],
 'encoder_gpu_mem_b64_max_gb': max(map(m64, ENC)),
 'encoder_cpu_b1_ms_range': [min(map(cpu1, ENC)), max(map(cpu1, ENC))],
 'encoder_cpu_b1_ms_range_excl_albert': [min(cpu1(k) for k in ENC if k != 'albert_base'), max(cpu1(k) for k in ENC if k != 'albert_base')],
 'tfidf_cpu_b1_ms': cpu1('tfidf_logreg'),
 'reference': {'gpu_b1_ms': b1(ref), 'gpu_b64': b64(ref), 'mem_b1': m1(ref), 'mem_b64': m64(ref), 'cpu_b1_ms': cpu1(ref)},
 'llm': {k: {'gpu_b1_ms': b1(k), 'gpu_b64': b64(k), 'mem_b1': m1(k), 'mem_b64': m64(k)} for k in LLM},
}
out['cost']['ratios_vs_reference'] = {k: {'latency_b1_x': b1(k) / b1(ref), 'throughput_b64_x': b64(ref) / b64(k),
                                          'mem_b1_x': m1(k) / m1(ref), 'mem_b64_x': m64(k) / m64(ref)} for k in LLM}
out['cost']['merge_speedup'] = {'b1': b1('llm_lora_bf16') / b1('llm_lora_bf16_merged'),
                                'b64': b64('llm_lora_bf16_merged') / b64('llm_lora_bf16')}

dest = ROOT / 'results/test_analysis/paper_text_numbers.json'
dest.write_text(json.dumps(out, indent=1))
print(dest)
