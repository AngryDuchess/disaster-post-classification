"""Same-machine inference cost benchmark: compact encoders, TF-IDF and the 8B LLM.

Purpose: measure every model family on ONE machine so encoder-versus-LLM cost can be
compared without a hardware confound. Development data
only; no training, no test scoring.

Inputs, identical for every model:
  * batch condition: ten intact batch-64 groups of the official dev file
    (rng 42 choice of 10 of the len//64 groups; 640 tweets);
  * single-post condition: the first --single-posts of the 300 probe rows used by the
    training-run timings (rng 42 choice of 300 dev rows).
Conditions:
  * encoders: GPU batch 64, GPU batch 1, CPU batch 64 (--cpu-threads), CPU batch 1 (1 thread);
  * TF-IDF: CPU batch 64 and batch 1 (1 thread);
  * LLMs: GPU batch 64 and batch 1, Hugging Face generate, greedy, max 50 new tokens
    (as in the development runs). 8B CPU inference is not attempted.
Timed region: tokenization / chat templating, model call, and transfer of the predicted
labels (or generated tokens) back to the CPU. Loading, warm-up and validation are outside.
Order control: every round visits the models in a fresh random order, and batch groups
in a fresh random order; two warm-up groups and five warm-up posts precede measurement.
Validation: each prediction is compared with the saved development prediction for that
row; the agreement rate is recorded (GPU arithmetic and batch composition can flip
borderline rows, so this is recorded, not required to be 100%).
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[1] / 'artifacts/hf'))
import numpy as np
import torch

from common import ROOT, read_jsonl, write_json
from llm_common import (MODELS as LLM_MODELS, device_info, generate, load_model,
                        load_tokenizer, package_versions, parse_label, release_memory, sync)

ENCODERS = ['bert_tiny', 'bert_mini', 'electra_small_disc', 'electra_small_gen',
            'xtremedistil_l6_h256', 'xtremedistil_l6_h384', 'albert_base',
            'a2_tiny', 'a2_small', 'a2_medium']
LLM_VARIANTS = {
    # name: (base precision, adapter run name or None, merge adapter into weights)
    'llm_zeroshot_bf16': ('bf16', None, False),
    'llm_lora_bf16': ('bf16', 'lora_r32_official_seed42', False),
    'llm_lora_bf16_merged': ('bf16', 'lora_r32_official_seed42', True),
    'llm_qlora_nf4': ('nf4', 'qlora_r32_official_seed42', False),
}
MAX_LENGTH = 128
MAX_NEW_TOKENS = 50
INVALID = '__invalid_output__'


def cpu_snapshot():
    info = {'machine': platform.machine(), 'processor': platform.processor(),
            'logical_cpus': os.cpu_count()}
    try:
        info['load_average_1_5_15'] = list(os.getloadavg())
    except OSError:
        pass
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.exists():
        names = [line.split(':', 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                 if line.startswith('model name')]
        info['cpu_model'] = names[0] if names else None
    meminfo = Path('/proc/meminfo')
    if meminfo.exists():
        info['meminfo_kb'] = {line.split(':')[0]: int(line.split()[1])
                              for line in meminfo.read_text().splitlines()
                              if line.split(':')[0] in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree')}
    return info


def cpu_counters():
    """System-wide busy/total CPU seconds (Linux /proc/stat) and this process's CPU seconds.

    Used to estimate how much CPU other processes used while a condition was timed."""
    out = {'own_cpu_s': sum(os.times()[:2]), 'wall_s': time.perf_counter()}
    stat = Path('/proc/stat')
    if stat.exists():
        fields = [int(x) for x in stat.read_text().splitlines()[0].split()[1:]]
        hz = os.sysconf('SC_CLK_TCK')
        idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
        out['system_busy_s'] = (sum(fields[:8]) - idle) / hz
    return out


def other_cpu_share(before, after):
    """Fraction of all logical CPUs used by OTHER processes during the interval (approx.)."""
    if 'system_busy_s' not in before:
        return None
    wall = after['wall_s'] - before['wall_s']
    other = (after['system_busy_s'] - before['system_busy_s']) - (after['own_cpu_s'] - before['own_cpu_s'])
    return max(0.0, other) / (wall * os.cpu_count()) if wall > 0 else None


def gpu_snapshot(device):
    if device != 'cuda':
        return {}
    free, total = torch.cuda.mem_get_info()
    return {'gpu_free_bytes': free, 'gpu_total_bytes': total}


def resident_bytes(model):
    return int(sum(p.numel() * p.element_size() for p in model.parameters())
               + sum(b.numel() * b.element_size() for b in model.buffers()))


def hf_snapshot_bytes(spec):
    """Size of the pinned base checkpoint's weight files in the local HF cache."""
    root = Path(os.environ['HF_HOME']) / 'hub' / ('models--' + spec['hub_id'].replace('/', '--'))
    snapshot = root / 'snapshots' / spec['revision']
    files = list(snapshot.glob('*.safetensors')) if snapshot.exists() else []
    return int(sum(f.resolve().stat().st_size for f in files)) or None


class EncoderRunner:
    def __init__(self, name, gpu_device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.path = ROOT / 'artifacts/encoders' / f'{name}_official_seed42'
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).eval()
        self.labels = self.model.config.id2label
        self.gpu_device = gpu_device
        self.device = 'cpu'
        self.stored_bytes = (self.path / 'model.safetensors').stat().st_size
        self.resident_bytes = resident_bytes(self.model)
        self.parameters = sum(p.numel() for p in self.model.parameters())

    def to(self, device):
        self.model.to(device)
        self.device = device

    def predict(self, texts):
        with torch.no_grad():
            enc = self.tokenizer(texts, truncation=True, max_length=MAX_LENGTH, padding=True,
                                 return_tensors='pt').to(self.device)
            ids = self.model(**enc).logits.argmax(-1).cpu().tolist()
        return [self.labels[i] for i in ids]


class TfidfRunner:
    def __init__(self):
        import joblib
        self.path = ROOT / 'artifacts/tfidf_logreg_official.joblib'
        self.pipeline = joblib.load(self.path)
        self.stored_bytes = self.path.stat().st_size

    def predict(self, texts):
        return list(self.pipeline.predict(texts))


class LlmRunner:
    def __init__(self, llm_model, variant, device, adapter_root):
        precision, adapter, merge = LLM_VARIANTS[variant]
        spec = LLM_MODELS[llm_model]
        self.tokenizer = load_tokenizer(spec)
        model = load_model(spec, precision, device)
        self.adapter_bytes = None
        if adapter:
            from peft import PeftModel
            path = adapter_root / f'{llm_model}_{adapter}' / 'adapter'
            model = PeftModel.from_pretrained(model, path)
            self.adapter_bytes = (path / 'adapter_model.safetensors').stat().st_size
            if merge:
                model = model.merge_and_unload()
        self.model = model.eval()
        self.device = device
        self.base_checkpoint_bytes = hf_snapshot_bytes(spec)
        self.resident_bytes = resident_bytes(self.model)
        self.precision = precision

    def predict(self, texts):
        outputs = generate(self.model, self.tokenizer, texts, self.device, len(texts),
                           MAX_NEW_TOKENS)
        return [parse_label(o) or INVALID for o in outputs]


def reference_predictions(model_key, llm_model):
    if model_key == 'tfidf_logreg':
        path = ROOT / 'results/tfidf_logreg_official_dev.predictions.jsonl'
    elif model_key.startswith('llm_'):
        _, adapter, _ = LLM_VARIANTS[model_key]
        run = (f'{llm_model}_{adapter}' if adapter else f'{llm_model}_zeroshot_bf16_official')
        path = ROOT / 'results/llm' / f'{run}_dev.predictions.jsonl'
    else:
        path = ROOT / 'results' / f'{model_key}_official_seed42_dev.predictions.jsonl'
    if not path.exists():
        return None, str(path)
    return {r['row_id']: r['prediction'] for r in read_jsonl(path)}, str(path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', choices=['cuda', 'mps'], default='cuda',
                        help='GPU device (ROCm also appears as cuda). mps = quick code check only.')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--single-posts', type=int, default=100)
    parser.add_argument('--cpu-threads', type=int, default=8)
    parser.add_argument('--models', nargs='*',
                        help='Subset of model keys (default: all encoders, TF-IDF and LLM variants).')
    parser.add_argument('--llm-model', choices=sorted(LLM_MODELS), default='llama31_8b_instruct')
    parser.add_argument('--adapter-root', type=Path, default=ROOT / 'artifacts/llm')
    parser.add_argument('--groups', type=int, default=10, help='Batch-64 groups (code checks may use fewer).')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/cost_benchmark/inference_cost_gpu_dev.json')
    parser.add_argument('--label', default='AMD Radeon AI PRO R9700 host')
    parser.add_argument('--cpu-only', action='store_true',
                        help='Only CPU conditions (encoders + TF-IDF); used to re-measure CPU timings.')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('No CUDA/ROCm device visible to PyTorch.')
    if args.output.exists():
        parser.error(f'{args.output} exists; refusing to overwrite a benchmark result.')
    keys = args.models or (ENCODERS + ['tfidf_logreg'] + ([] if args.cpu_only else list(LLM_VARIANTS)))
    if args.cpu_only and any(k in LLM_VARIANTS for k in keys):
        parser.error('--cpu-only excludes the LLM variants (8B CPU inference is not attempted).')
    unknown = set(keys) - set(ENCODERS) - set(LLM_VARIANTS) - {'tfidf_logreg'}
    if unknown:
        parser.error(f'unknown models: {sorted(unknown)}')
    if args.device != 'cuda' and any(LLM_VARIANTS.get(k, ('',))[0] == 'nf4' for k in keys):
        parser.error('NF4 (QLoRA) needs a CUDA/ROCm GPU.')

    rows = read_jsonl(ROOT / 'data/processed/official/dev.jsonl')
    group_ids = list(map(int, np.random.default_rng(42).choice(len(rows) // 64, size=10,
                                                                replace=False)))[:args.groups]
    groups = {g: rows[g * 64:(g + 1) * 64] for g in group_ids}
    probe_ids = np.random.default_rng(42).choice(len(rows), size=300, replace=False)
    probes = [rows[int(i)] for i in probe_ids[:args.single_posts]]
    measurements = args.output.with_suffix('.measurements.jsonl')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_file = measurements.open('w')
    started_utc = datetime.now(timezone.utc).isoformat()
    system_before = {'cpu': cpu_snapshot(), 'gpu': gpu_snapshot(args.device)}
    print(json.dumps({'event': 'start', 'models': keys, 'groups': group_ids,
                      'single_posts': len(probes), 'system': system_before}), flush=True)

    references, static = {}, {}
    for key in keys:
        references[key] = reference_predictions(key, args.llm_model)

    def run_condition(key, runner, device, batch, threads, round_index):
        torch.set_num_threads(threads)
        if key == 'tfidf_logreg':
            from threadpoolctl import threadpool_limits
            limiter = threadpool_limits(limits=threads)
        else:
            limiter = None
        condition = f'{"gpu" if device != "cpu" else "cpu"}_batch{batch}'
        reference, _ = references[key]
        if batch == 64:
            order = list(map(int, np.random.default_rng(200 + round_index).permutation(group_ids)))
            calls = [[r for r in groups[g]] for g in group_ids[:2]] + [groups[g] for g in order]
            tags = [('warmup', g) for g in group_ids[:2]] + [('measured', g) for g in order]
        else:
            calls = [[r] for r in probes[:5]] + [[r] for r in probes]
            tags = [('warmup', r['row_id']) for r in probes[:5]] + [('measured', r['row_id']) for r in probes]
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        agree = total = 0
        load_before = list(os.getloadavg()) if hasattr(os, 'getloadavg') else None
        counters_before = cpu_counters()
        for (phase, ident), chunk in zip(tags, calls):
            texts = [r['text'] for r in chunk]
            sync(device)
            t0 = time.perf_counter_ns()
            predicted = runner.predict(texts)
            sync(device)
            elapsed = time.perf_counter_ns() - t0
            if phase == 'measured':
                matches = (sum(p == reference[r['row_id']] for p, r in zip(predicted, chunk))
                           if reference else None)
                if reference:
                    agree += matches
                    total += len(chunk)
                raw_file.write(json.dumps({
                    'model': key, 'condition': condition, 'round': round_index, 'unit': ident,
                    'tweets': len(chunk), 'ns': elapsed, 'threads': threads,
                    'invalid': sum(p == INVALID for p in predicted),
                    'agree_with_saved_dev_prediction': matches}) + '\n')
        counters_after = cpu_counters()
        raw_file.flush()
        if limiter is not None:
            limiter.restore_original_limits()
        peak = ({'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                 'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
                if device == 'cuda' else {})
        return condition, {'agreement': agree / total if total else None, **peak,
                           'load_average_1_5_15_before': load_before,
                           'other_processes_cpu_share': other_cpu_share(counters_before, counters_after)}

    per_round = []
    for round_index in range(args.rounds):
        order = list(np.random.default_rng(100 + round_index).permutation(keys))
        for key in order:
            t_load = time.perf_counter()
            if key in ENCODERS:
                runner = EncoderRunner(key, args.device)
                plan = [('cpu', 64, args.cpu_threads), ('cpu', 1, 1),
                        (args.device, 64, args.cpu_threads), (args.device, 1, args.cpu_threads)]
            elif key == 'tfidf_logreg':
                runner = TfidfRunner()
                plan = [('cpu', 64, 1), ('cpu', 1, 1)]
            else:
                if args.device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                runner = LlmRunner(args.llm_model, key, args.device, args.adapter_root)
                plan = [(args.device, 64, args.cpu_threads), (args.device, 1, args.cpu_threads)]
            load_seconds = time.perf_counter() - t_load
            if key not in static:
                static[key] = {k: getattr(runner, k) for k in (
                    'stored_bytes', 'resident_bytes', 'parameters', 'adapter_bytes',
                    'base_checkpoint_bytes', 'precision') if hasattr(runner, k)}
                static[key]['reference_predictions'] = references[key][1]
            if args.cpu_only:
                plan = [step for step in plan if step[0] == 'cpu']
            for device, batch, threads in plan:
                if key in ENCODERS and runner.device != device:
                    runner.to(device)
                condition, info = run_condition(key, runner, device, batch, threads, round_index)
                per_round.append({'model': key, 'round': round_index, 'condition': condition,
                                  'load_seconds': load_seconds, **info})
                print(json.dumps({'event': 'done', 'round': round_index, 'model': key,
                                  'condition': condition, **info}), flush=True)
            del runner
            release_memory()
    raw_file.close()

    raw = read_jsonl(measurements)
    summary = {}
    for key in keys:
        for condition in sorted({r['condition'] for r in raw if r['model'] == key}):
            entry = {}
            rates, p50s, p95s = [], [], []
            for round_index in range(args.rounds):
                calls = [r for r in raw if r['model'] == key and r['condition'] == condition
                         and r['round'] == round_index]
                if not calls:
                    continue
                if condition.endswith('batch64'):
                    rates.append(sum(c['tweets'] for c in calls) / (sum(c['ns'] for c in calls) / 1e9))
                else:
                    ms = np.array([c['ns'] for c in calls]) / 1e6
                    p50s.append(float(np.percentile(ms, 50)))
                    p95s.append(float(np.percentile(ms, 95)))
            if rates:
                entry.update({'tweets_per_second_median_of_rounds': float(np.median(rates)),
                              'tweets_per_second_rounds': rates})
            if p50s:
                entry.update({'single_post_p50_ms_median_of_rounds': float(np.median(p50s)),
                              'single_post_p95_ms_median_of_rounds': float(np.median(p95s)),
                              'single_post_p50_ms_rounds': p50s})
            infos = [r for r in per_round if r['model'] == key and r['condition'] == condition]
            agreements = [i['agreement'] for i in infos if i['agreement'] is not None]
            entry['agreement_with_saved_dev_predictions_min_over_rounds'] = (
                min(agreements) if agreements else None)
            entry['invalid_outputs'] = sum(r['invalid'] for r in raw if r['model'] == key
                                           and r['condition'] == condition)
            if any('peak_allocated_bytes' in i for i in infos):
                entry['gpu_peak_allocated_bytes_max'] = max(i.get('peak_allocated_bytes', 0) for i in infos)
                entry['gpu_peak_reserved_bytes_max'] = max(i.get('peak_reserved_bytes', 0) for i in infos)
            shares = [i['other_processes_cpu_share'] for i in infos
                      if i.get('other_processes_cpu_share') is not None]
            if shares:
                entry['other_processes_cpu_share_rounds'] = shares
            summary.setdefault(key, {'static': static.get(key, {}),
                                     'load_seconds_rounds': sorted({i['load_seconds'] for i in infos})})
            summary[key][condition] = entry

    write_json(args.output, {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'started_utc': started_utc,
        'label': args.label, 'device': device_info(args.device), 'packages': package_versions(),
        'system_before': system_before,
        'system_after': {'cpu': cpu_snapshot(), 'gpu': gpu_snapshot(args.device)},
        'settings': {'rounds': args.rounds, 'batch_groups': group_ids, 'batch_size': 64,
                     'single_posts': len(probes), 'cpu_threads_batch64': args.cpu_threads,
                     'cpu_threads_batch1': 1, 'encoder_max_length': MAX_LENGTH,
                     'llm_model': args.llm_model, 'llm_max_new_tokens': MAX_NEW_TOKENS,
                     'llm_decoding': 'greedy, HF generate, left padding, unmerged adapter unless *_merged',
                     'encoder_checkpoints': 'seed 42 FP32', 'llm_adapters': 'seed 42',
                     'cpu_only': args.cpu_only},
        'per_condition': per_round,
        'measurements_file': measurements.name,
        'models': summary,
        'scope': ('Warm inference on one machine, development tweets only. Timed region '
                  'includes tokenization/chat templating and transfer of predictions to the '
                  'CPU; excludes loading and validation. GPU memory is the PyTorch allocator '
                  'peak during that condition (excludes driver/runtime context). Not vLLM, '
                  'not cold start, not energy, not phone hardware. On a shared machine, check '
                  'system_before/after load averages and GPU free memory.'),
    })
    print(json.dumps({'event': 'finished', 'output': str(args.output)}), flush=True)


if __name__ == '__main__':
    main()
