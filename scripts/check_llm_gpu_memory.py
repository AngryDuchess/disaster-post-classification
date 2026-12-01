"""Setup check for the 8B model: does the GPU work, do bf16 LoRA and 4-bit QLoRA
steps run, what is their peak memory, and how long would the full training recipe take?
Each stage is independent: a failure is recorded and the next stage still runs."""
import argparse
from datetime import datetime, timezone
import json
import math
import time
import traceback

import numpy as np
import torch

from common import ROOT, read_jsonl, write_json
from llm_common import (LLM_RECIPE, MODELS, add_lora, collate, device_info, encode_example,
                        generate, load_model, load_tokenizer, memory, package_versions,
                        parse_label, release_memory, reset_peak, sync)

GIB = 1024 ** 3


def stage(report, name, function):
    print(f'== {name}', flush=True)
    started = time.perf_counter()
    try:
        report[name] = {'ok': True, **function()}
    except Exception as error:  # record and continue: the point is to see every failure
        report[name] = {'ok': False, 'error': f'{type(error).__name__}: {error}',
                        'traceback': traceback.format_exc(limit=8)}
    report[name]['seconds'] = time.perf_counter() - started
    print(json.dumps({k: v for k, v in report[name].items() if k != 'traceback'},
                     indent=2, default=str), flush=True)


def check_bitsandbytes(device):
    import bitsandbytes as bnb
    layer = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.bfloat16, quant_type='nf4').to(device)
    x = torch.randn(8, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    layer(x).float().pow(2).mean().backward()
    sync(device)
    return {'bitsandbytes': bnb.__version__, 'nf4_forward_backward': 'ok',
            'input_grad_finite': bool(torch.isfinite(x.grad).all())}


def lora_trial(spec, tokenizer, quantization, device, examples, longest, rank, steps,
               dev_texts, eval_batch, train_rows):
    load_started = time.perf_counter()
    model = load_model(spec, quantization, device)
    load_seconds = time.perf_counter() - load_started
    model = add_lora(model, rank, quantization)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=LLM_RECIPE['learning_rate'],
                                  weight_decay=LLM_RECIPE['weight_decay'])
    micro = LLM_RECIPE['micro_batch']
    model.train()
    reset_peak(device)
    # Worst case first (the longest training examples), then typical random batches.
    batches = [longest] + [examples[i * micro:(i + 1) * micro] for i in range(steps)]
    seconds, losses = [], []
    for batch_rows in batches:
        batch = collate(batch_rows, tokenizer.pad_token_id, device)
        sync(device)
        started = time.perf_counter()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        sync(device)
        seconds.append(time.perf_counter() - started)
        losses.append(loss.item())
    train_memory = memory(device)
    typical = float(np.median(seconds[2:] or seconds[1:]))  # skip worst case and warm-up
    micro_batches = math.ceil(train_rows / micro) * LLM_RECIPE['epochs']
    result = {'load_seconds': load_seconds, 'trainable_parameters': trainable,
              'longest_example_tokens': max(len(e['input_ids']) for e in longest),
              'losses': losses, 'loss_finite': bool(np.isfinite(losses).all()),
              'seconds_per_micro_batch': seconds, 'train_memory': train_memory,
              'projected_full_training_hours': typical * micro_batches / 3600,
              'projection_scope': f'median of typical micro-batches x {micro_batches} micro-batches '
                                  '(3 epochs); optimizer stepped every micro-batch here, '
                                  'every 4th in the real run'}
    del optimizer
    release_memory()
    reset_peak(device)
    sync(device)
    started = time.perf_counter()
    outputs = generate(model, tokenizer, dev_texts, device, eval_batch,
                       LLM_RECIPE['max_new_tokens'])
    sync(device)
    elapsed = time.perf_counter() - started
    result.update({'generate_rows': len(dev_texts),
                   'generate_posts_per_second': len(dev_texts) / elapsed,
                   'generate_memory': memory(device),
                   'valid_outputs_untrained_adapter': sum(parse_label(o) is not None
                                                          for o in outputs),
                   'example_outputs': outputs[:3]})
    del model
    release_memory()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=sorted(MODELS), default='llama31_8b_instruct')
    parser.add_argument('--device', choices=['cuda', 'mps', 'cpu'], default='cuda')
    parser.add_argument('--modes', nargs='+', choices=['lora', 'qlora'], default=['lora', 'qlora'])
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--steps', type=int, default=8, help='Typical micro-batches to time.')
    parser.add_argument('--eval-rows', type=int, default=64)
    parser.add_argument('--eval-batch', type=int, default=32)
    args = parser.parse_args()
    spec = MODELS[args.model]
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'model': spec,
              'environment': device_info(args.device), 'packages': package_versions()}
    print(json.dumps(report, indent=2), flush=True)
    if args.device == 'cuda' and not torch.cuda.is_available():
        report['fatal'] = 'torch.cuda.is_available() is False: PyTorch cannot see the GPU.'
        print(report['fatal'])
    else:
        def tiny_matmul():
            a = torch.randn(1024, 1024, device=args.device, dtype=torch.bfloat16)
            sync(args.device)
            return {'bf16_matmul_finite': bool(torch.isfinite(a @ a).all())}
        stage(report, 'gpu_bf16_matmul', tiny_matmul)
        if 'qlora' in args.modes:
            stage(report, 'bitsandbytes_nf4', lambda: check_bitsandbytes(args.device))

        tokenizer = load_tokenizer(spec)
        train = read_jsonl(ROOT / 'data/processed/official/train.jsonl')
        dev = read_jsonl(ROOT / 'data/processed/official/dev.jsonl')
        rng = np.random.default_rng(0)
        sample = [train[i] for i in rng.choice(len(train), args.steps * 4 + 4, replace=False)]
        max_length = LLM_RECIPE['max_length']
        examples = [encode_example(tokenizer, r['text'], r['label'], max_length) for r in sample]
        # Longest training texts by characters, then by tokens, for the memory worst case.
        candidates = sorted(train, key=lambda r: len(r['text']), reverse=True)[:64]
        encoded = sorted((encode_example(tokenizer, r['text'], r['label'], max_length)
                          for r in candidates),
                         key=lambda e: len(e['input_ids']), reverse=True)
        longest = encoded[:LLM_RECIPE['micro_batch']]
        dev_texts = [r['text'] for r in dev[:args.eval_rows]]
        quantization = {'lora': 'bf16', 'qlora': 'nf4'}
        for mode in args.modes:
            stage(report, f'{mode}_{quantization[mode]}', lambda mode=mode: lora_trial(
                spec, tokenizer, quantization[mode], args.device, examples, longest,
                args.rank, args.steps, dev_texts, args.eval_batch, len(train)))

    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    path = ROOT / 'results/llm' / f'setup_test_{args.model}_{report["environment"]["host"]}_{stamp}.json'
    write_json(path, report)
    print('\nSUMMARY')
    for name, value in report.items():
        if isinstance(value, dict) and 'ok' in value:
            line = f'{name:24s} {"OK" if value["ok"] else "FAILED: " + value["error"][:160]}'
            peak = value.get('train_memory', {}).get('peak_reserved_bytes')
            if peak:
                line += (f' | train peak reserved {peak / GIB:.1f} GiB'
                         f' | projected 3-epoch training {value["projected_full_training_hours"]:.1f} h')
            print(line)
    print(f'Report written to {path}')


if __name__ == '__main__':
    main()
