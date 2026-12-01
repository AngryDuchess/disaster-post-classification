"""Fixed-recipe fine-tuning of compact encoders; development evaluation by default."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import time

# Keep downloaded checkpoints inside the git-ignored artifacts directory.
os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[1] / 'artifacts/hf'))
import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import (LABELS, ROOT, classification_metrics, file_digest,
                    read_jsonl, write_json, write_jsonl)
from run_baseline import bootstrap_intervals, calibration

# Pinned Hub revisions; checkpoints are loaded as weights only, never remote code.
MODELS = {
    'xtremedistil_l6_h256': {
        'hub_id': 'microsoft/xtremedistil-l6-h256-uncased',
        'revision': '8d58f0e6e83c1ab87f88d8c556ec537a111e2ee0',
        'role': 'XtremeDistil (Mukherjee et al.); the encoder adopted by DeLTran15 (Saleem et al.)',
    },
    'a2_tiny': {
        'hub_id': 'crisistransformers/tiny',
        'revision': '3f2fa65d3b7d9cc0a4a836b7584164d3ff036fe4',
        'role': 'CrisisTransformers mini model (Lamsal et al.); CT-mini tiny in the paper',
    },
    'bert_tiny': {
        'hub_id': 'google/bert_uncased_L-2_H-128_A-2',
        'revision': '30b0a37ccaaa32f332884b96992754e246e48c5f',
        'role': 'BERT-tiny (Turc et al.); also used by DeLTran15',
    },
    'bert_mini': {
        'hub_id': 'google/bert_uncased_L-4_H-256_A-4',
        'revision': '387825ce42dbb39b87911cdf8e383ee3b25184f8',
        'role': 'BERT-mini (Turc et al.); also used by DeLTran15',
    },
    'electra_small_disc': {
        'hub_id': 'google/electra-small-discriminator',
        'revision': 'fa8239aadc095e9164941d05878b98afe9b953c3',
        'role': 'ELECTRA-small discriminator; ESD in DeLTran15',
    },
    'xtremedistil_l6_h384': {
        'hub_id': 'microsoft/xtremedistil-l6-h384-uncased',
        'revision': '359df7d52613d4edc15647e6d65e0d87200eb747',
        'role': 'XtremeDistil (Mukherjee et al.); reference encoder for the primary comparisons',
    },
    'albert_base': {
        'hub_id': 'albert/albert-base-v2',
        'revision': '8e2f239c5f8a2c0f253781ca60135db913e5c80c',
        'role': 'ALBERT-base v2 (Lan et al.); also used by DeLTran15',
    },
    'a2_medium': {
        'hub_id': 'crisistransformers/medium',
        'revision': '0c67550e6da0427449f09545118dd8cc857fadb0',
        'role': 'CrisisTransformers mini model (Lamsal et al.); CT-mini medium in the paper',
    },
    'a2_small': {
        'hub_id': 'crisistransformers/small',
        'revision': 'eb914d12b2142744adc4ee1016e6af5471f9e8e1',
        'role': 'CrisisTransformers mini model (Lamsal et al.); CT-mini small in the paper',
    },
    'electra_small_gen': {
        'hub_id': 'google/electra-small-generator',
        'revision': '0dbbbf928f000ba9d2be7eb769dee35e8d9d6e39',
        'role': 'ELECTRA-small generator; ESG in DeLTran15',
    },
}


def batches(texts, size):
    for start in range(0, len(texts), size):
        yield texts[start:start + size]


def predict_proba(model, tokenizer, texts, device, batch_size, max_length):
    model.eval()
    out = []
    with torch.no_grad():
        for chunk in batches(texts, batch_size):
            enc = tokenizer(chunk, truncation=True, max_length=max_length, padding=True,
                            return_tensors='pt').to(device)
            out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=sorted(MODELS), required=True)
    parser.add_argument('--protocol', choices=['official', 'text_disjoint'], required=True)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--evaluate-test', action='store_true',
                        help='Explicitly acknowledge running final-test evaluation.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    parser.add_argument('--limit-train', type=int,
                        help='Smoke test only: use the first N training rows.')
    parser.add_argument('--learning-rate', type=float,
                        help='Disclosed exception to the shared 5e-5 recipe (e.g. after divergence).')
    parser.add_argument('--exception-reason',
                        help='Required with --learning-rate; recorded in the result JSON.')
    parser.add_argument('--log-every', type=int, default=0,
                        help='Print training progress every N batches; 0 keeps epoch-only logging.')
    args = parser.parse_args()
    if args.log_every < 0:
        parser.error('--log-every must be nonnegative.')
    if args.learning_rate is not None and not args.exception_reason:
        parser.error('--learning-rate requires --exception-reason.')
    if args.split == 'test' and not args.evaluate_test:
        parser.error('Test scoring requires --evaluate-test. Use development for exploratory work.')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable; pass --device cpu explicitly.')
    # One shared recipe for every encoder: no per-model tuning, no dev-based selection.
    config = {'epochs': 5, 'learning_rate': 5e-5, 'batch_size': 32, 'max_length': 128,
              'weight_decay': 0.01, 'warmup_ratio': 0.1, 'optimizer': 'AdamW',
              'schedule': 'linear', 'precision': 'float32', 'seed': args.seed,
              'checkpoint_selection': 'final epoch (per-epoch dev scores are diagnostics only)',
              'device': args.device, 'limit_train': args.limit_train}
    if args.learning_rate is not None:
        config['learning_rate'] = args.learning_rate
        config['recipe_exception'] = {'shared_learning_rate': 5e-5,
                                      'reason': args.exception_reason}
    spec = MODELS[args.model]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = ROOT / 'data/processed' / args.protocol
    train, evaluation = read_jsonl(data / 'train.jsonl'), read_jsonl(data / f'{args.split}.jsonl')
    if args.limit_train:
        train = train[:args.limit_train]
    label_index = {label: i for i, label in enumerate(LABELS)}
    x_train = [r['text'] for r in train]
    y_train = torch.tensor([label_index[r['label']] for r in train])
    x_eval, y_eval = [r['text'] for r in evaluation], [r['label'] for r in evaluation]

    tokenizer = AutoTokenizer.from_pretrained(spec['hub_id'], revision=spec['revision'])
    model = AutoModelForSequenceClassification.from_pretrained(
        spec['hub_id'], revision=spec['revision'], num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=label_index).to(args.device)
    head_prefixes = ('classifier', 'pre_classifier')
    params = {'encoder': sum(p.numel() for n, p in model.named_parameters()
                             if not n.startswith(head_prefixes)),
              'total_with_head': sum(p.numel() for p in model.parameters())}
    truncated = sum(len(ids) > config['max_length']
                    for ids in tokenizer(x_train)['input_ids'])

    no_decay = ('bias', 'LayerNorm.weight')
    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         'weight_decay': config['weight_decay']},
        {'params': [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         'weight_decay': 0.0},
    ], lr=config['learning_rate'])
    steps_per_epoch = math.ceil(len(x_train) / config['batch_size'])
    total_steps = steps_per_epoch * config['epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config['warmup_ratio'] * total_steps), total_steps)
    generator = torch.Generator().manual_seed(args.seed)

    epochs, fit_seconds = [], 0.0
    if args.log_every:
        print(json.dumps({'event': 'training_start', 'model': args.model, 'seed': args.seed,
                          'train_rows': len(train), 'evaluation_rows': len(evaluation),
                          'steps_per_epoch': steps_per_epoch, 'total_steps': total_steps,
                          'config': config}), flush=True)
    for epoch in range(config['epochs']):
        model.train()
        order = torch.randperm(len(x_train), generator=generator).tolist()
        losses = []
        sync(args.device)
        started = time.perf_counter()
        for start in range(0, len(order), config['batch_size']):
            ids = order[start:start + config['batch_size']]
            enc = tokenizer([x_train[i] for i in ids], truncation=True,
                            max_length=config['max_length'], padding=True,
                            return_tensors='pt').to(args.device)
            loss = model(**enc, labels=y_train[ids].to(args.device)).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            batch = start // config['batch_size'] + 1
            if args.log_every and (batch == 1 or batch % args.log_every == 0):
                elapsed = fit_seconds + time.perf_counter() - started
                completed = epoch * steps_per_epoch + batch
                print(json.dumps({'event': 'training_progress', 'seed': args.seed,
                                  'epoch': epoch + 1, 'batch': batch, 'of': steps_per_epoch,
                                  'mean_train_loss': float(np.mean(losses[-args.log_every:])),
                                  'fit_seconds': elapsed,
                                  'eta_training_hours': elapsed / completed *
                                                        (total_steps - completed) / 3600}),
                      flush=True)
        sync(args.device)
        seconds = time.perf_counter() - started
        fit_seconds += seconds
        probability = predict_proba(model, tokenizer, x_eval, args.device,
                                    config['batch_size'], config['max_length'])
        epoch_metrics = classification_metrics(
            y_eval, [LABELS[i] for i in probability.argmax(axis=1)])
        epochs.append({'epoch': epoch + 1, 'train_seconds': seconds,
                       'mean_train_loss': float(np.mean(losses)),
                       'eval_accuracy': epoch_metrics['accuracy'],
                       'eval_macro_f1': epoch_metrics['macro_f1']})
        print(json.dumps(epochs[-1]), flush=True)

    sync(args.device)
    started = time.perf_counter()
    probability = predict_proba(model, tokenizer, x_eval, args.device,
                                config['batch_size'], config['max_length'])
    sync(args.device)
    bulk_seconds = time.perf_counter() - started
    predictions = [LABELS[i] for i in probability.argmax(axis=1)]
    accelerator_memory = ({'mps_driver_allocated_bytes': torch.mps.driver_allocated_memory()}
                          if args.device == 'mps' else {})

    run_name = f'{args.model}_{args.protocol}_seed{args.seed}'
    if args.limit_train:
        run_name += f'_smoke{args.limit_train}'
    artifact = ROOT / 'artifacts/encoders' / run_name
    model.save_pretrained(artifact)
    tokenizer.save_pretrained(artifact)
    weights = artifact / 'model.safetensors'

    # Deployment-style probe: reload on CPU, one thread, one post at a time, including
    # tokenization. Same probe rows as the TF-IDF baseline for paired comparison.
    torch.set_num_threads(1)
    started = time.perf_counter()
    cpu_model = AutoModelForSequenceClassification.from_pretrained(artifact).eval()
    cpu_tokenizer = AutoTokenizer.from_pretrained(artifact)
    cached_load_seconds = time.perf_counter() - started
    rng = np.random.default_rng(42)
    probe_ids = rng.choice(len(x_eval), size=min(300, len(x_eval)), replace=False)
    latencies = []
    with torch.no_grad():
        for repeat, i in enumerate(list(probe_ids[:20]) + list(probe_ids)):
            started = time.perf_counter()
            enc = cpu_tokenizer([x_eval[int(i)]], truncation=True,
                                max_length=config['max_length'], return_tensors='pt')
            cpu_model(**enc)
            if repeat >= 20:
                latencies.append(time.perf_counter() - started)
        check = predict_proba(cpu_model, cpu_tokenizer, x_eval[:64], 'cpu',
                              config['batch_size'], config['max_length'])
    cpu_agreement = float(np.mean(check.argmax(axis=1) == probability[:64].argmax(axis=1)))

    output = ROOT / 'results' / f'{run_name}_{args.split}'
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': args.model, 'model_source': spec, 'parameters': params,
        'protocol': args.protocol, 'evaluation_split': args.split,
        'train_rows': len(train), 'train_rows_truncated': truncated, 'config': config,
        'data_manifest_sha256': file_digest(ROOT / 'data/manifest.json'),
        'processed_data_sha256': {name: file_digest(data / f'{name}.jsonl')
                                  for name in ['train', args.split]},
        'metrics': classification_metrics(y_eval, predictions),
        'per_epoch': epochs,
        'bootstrap_95pct_ci': bootstrap_intervals(y_eval, predictions),
        'calibration': calibration(y_eval, probability, np.array(LABELS)),
        'cpu_reload_top1_agreement_first64': cpu_agreement,
        'cost': {
            'fit_wall_seconds': fit_seconds,
            'fit_scope': f'Training loop on {args.device}, excluding per-epoch evaluation.',
            'whole_split_predict_seconds': bulk_seconds,
            'whole_split_throughput_posts_per_second': len(x_eval) / bulk_seconds,
            'throughput_scope': f'{args.device}, batch {config["batch_size"]}, float32, including tokenization.',
            'single_post_warm_p50_ms': float(np.percentile(latencies, 50) * 1000),
            'single_post_warm_p95_ms': float(np.percentile(latencies, 95) * 1000),
            'single_post_timing_samples': len(latencies),
            'timing_scope': 'CPU, 1 torch thread, batch 1, float32, tokenization plus forward pass.',
            'model_artifact_bytes': weights.stat().st_size,
            'cached_model_load_seconds': cached_load_seconds,
            'process_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                                     * (1 if platform.system() == 'Darwin' else 1024),
            'rss_scope': 'Whole process high-water mark, including data loading and training; NOT inference-only memory.',
            'load_scope': 'Same-process CPU reload with warm filesystem cache; NOT cold-start latency.',
            **accelerator_memory,
        },
        'environment': {
            'python': platform.python_version(), 'platform': platform.platform(),
            'cpu': 'Apple M3', 'system_memory_bytes': 17179869184,
            'packages': {name: importlib.metadata.version(name)
                         for name in ['numpy', 'torch', 'transformers', 'tokenizers',
                                      'scikit-learn']},
        },
        'limitations': [
            'One shared fixed recipe; no encoder was tuned, so any may be under-trained relative to its best recipe.',
            'MPS kernels are not guaranteed bitwise deterministic; seeds control order and initialization only.',
            'Confidence intervals reflect row sampling only; compare seeds for training variation.',
            'Uncompressed float32 models; no quantization has been applied.',
            'Priority categories have not been validated as operational safety outcomes.',
        ],
    }
    write_json(output.with_suffix('.json'), result)
    write_jsonl(output.with_suffix('.predictions.jsonl'), [
        {'row_id': row['row_id'], 'tweet_ids': row['tweet_ids'], 'events': row['events'],
         'gold': row['label'], 'prediction': pred,
         'probabilities': dict(zip(LABELS, map(float, p)))}
        for row, pred, p in zip(evaluation, predictions, probability)
    ])
    print(json.dumps({'run': run_name, 'split': args.split,
                      'accuracy': result['metrics']['accuracy'],
                      'macro_f1': result['metrics']['macro_f1'],
                      'bootstrap_95pct_ci': result['bootstrap_95pct_ci'],
                      'fit_wall_seconds': fit_seconds,
                      'cpu_single_post_p50_ms': result['cost']['single_post_warm_p50_ms']},
                     indent=2))


if __name__ == '__main__':
    main()
