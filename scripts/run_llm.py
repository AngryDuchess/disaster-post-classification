"""LoRA/QLoRA fine-tuning following Han et al. (2026), or zero-shot use, of an instruction LLM on the
shared HumAID protocol; development evaluation by default. Invalid outputs are errors."""
import argparse
from datetime import datetime, timezone
import json
import math
import shutil
import time

import numpy as np
import torch

from common import LABELS, ROOT, classification_metrics, file_digest, read_jsonl, write_json, write_jsonl
from llm_common import (LLM_RECIPE, MODELS, PROMPT, add_lora, device_info, encode_example,
                        collate, generate, load_model, load_tokenizer, memory, package_versions,
                        parse_label, parse_label_lenient, release_memory, reset_peak, sync)

INVALID = '__invalid_output__'


def bootstrap_intervals(gold, pred, repeats=1000, seed=42):
    """Row bootstrap of accuracy/macro-F1 with an extra invalid-output column, which
    counts as a false negative for the gold class and a positive for no class."""
    k = len(LABELS)
    index = {label: i for i, label in enumerate(LABELS)}
    encoded = np.array([index[g] * (k + 1) + index.get(p, k) for g, p in zip(gold, pred)])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        sampled = encoded[rng.integers(0, len(encoded), size=len(encoded))]
        matrix = np.bincount(sampled, minlength=k * (k + 1)).reshape(k, k + 1)
        tp = matrix[:, :k].diagonal()
        denom = matrix[:, :k].sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
        values.append([float(tp.sum() / len(encoded)), float(f1.mean())])
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    return {'accuracy': [float(low[0]), float(high[0])],
            'macro_f1': [float(low[1]), float(high[1])],
            'repeats': repeats, 'unit': 'row'}


def save_checkpoint(directory, model, optimizer, scheduler, state):
    """Atomic replace so a crash during saving never leaves a half-written checkpoint."""
    tmp = directory.with_name(directory.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                **state}, tmp / 'training_state.pt')
    shutil.rmtree(directory, ignore_errors=True)
    tmp.rename(directory)


def load_checkpoint(directory, model, optimizer, scheduler, config):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    state = torch.load(directory / 'training_state.pt', map_location='cpu')
    if state['config'] != config:
        raise SystemExit(f'Checkpoint {directory} was made with a different config; '
                         'pass --fresh to discard it.')
    set_peft_model_state_dict(model, load_file(directory / 'adapter_model.safetensors'))
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=sorted(MODELS), default='llama31_8b_instruct')
    parser.add_argument('--mode', choices=['lora', 'qlora', 'zeroshot_bf16', 'zeroshot_nf4'],
                        required=True)
    parser.add_argument('--rank', type=int, default=32, help='Han et al. used 32 and 64; alpha = 2 x rank.')
    parser.add_argument('--protocol', choices=['official', 'text_disjoint'], default='official')
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--evaluate-test', action='store_true',
                        help='Explicitly acknowledge running final-test evaluation.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cuda', 'mps', 'cpu'], default='cuda')
    parser.add_argument('--eval-batch', type=int, default=32)
    parser.add_argument('--save-every', type=int, default=250,
                        help='Optimizer steps between resumable checkpoints.')
    parser.add_argument('--log-every', type=int, default=50, help='Optimizer steps between log lines.')
    parser.add_argument('--fresh', action='store_true', help='Discard an existing checkpoint.')
    parser.add_argument('--limit-train', type=int, help='Smoke test only: first N training rows.')
    parser.add_argument('--limit-eval', type=int, help='Smoke test only: first N evaluation rows.')
    parser.add_argument('--pilot-steps', type=int,
                        help='Stop after N optimizer steps (full-run LR schedule) and score held-out '
                             'training rows instead of development data.')
    parser.add_argument('--holdout', type=int, default=500,
                        help='Pilot only: training rows held out (seeded) and scored.')
    parser.add_argument('--no-clip', action='store_true',
                        help='Diagnostic only: disable gradient clipping (our first LoRA run had none and diverged).')
    args = parser.parse_args()
    if args.split == 'test' and not args.evaluate_test:
        parser.error('Test scoring requires --evaluate-test. Use development for exploratory work.')
    quantization = 'nf4' if args.mode in ('qlora', 'zeroshot_nf4') else 'bf16'
    train = args.mode in ('lora', 'qlora')
    if quantization == 'nf4' and args.device != 'cuda':
        parser.error('4-bit bitsandbytes loading needs a CUDA or ROCm GPU (--device cuda).')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('No CUDA/ROCm device visible to PyTorch.')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable.')

    if args.pilot_steps and not train:
        parser.error('--pilot-steps needs a training mode.')
    spec = MODELS[args.model]
    config = {**LLM_RECIPE, 'max_grad_norm': None if args.no_clip else LLM_RECIPE['max_grad_norm'], 'mode': args.mode, 'base_precision': quantization,
              'lora_rank': args.rank if train else None,
              'lora_alpha': LLM_RECIPE['alpha_over_rank'] * args.rank if train else None,
              'seed': args.seed, 'limit_train': args.limit_train, 'limit_eval': args.limit_eval,
              'loss': 'answer tokens only (prompt tokens masked)',
              'checkpoint_selection': 'final step; no development-based selection',
              'pilot_steps': args.pilot_steps, 'holdout': args.holdout if args.pilot_steps else None}
    if not train:
        config = {k: v for k, v in config.items() if k in (
            'mode', 'base_precision', 'max_new_tokens', 'decoding', 'limit_eval')}
    run_name = (f'{args.model}_{args.mode}_r{args.rank}_{args.protocol}_seed{args.seed}'
                if train else f'{args.model}_{args.mode}_{args.protocol}')
    if args.limit_train or args.limit_eval:
        run_name += f'_smoke{args.limit_train or 0}x{args.limit_eval or 0}'
    if args.no_clip:
        run_name += '_noclip'
    if args.pilot_steps:
        run_name += f'_pilot{args.pilot_steps}'
    artifact = ROOT / 'artifacts/llm' / run_name
    torch.manual_seed(args.seed)

    data = ROOT / 'data/processed' / args.protocol
    rows = read_jsonl(data / 'train.jsonl')[:args.limit_train]
    if args.pilot_steps:
        # Pilot: score a seeded held-out slice of training data; development data stays unused.
        held = set(np.random.default_rng(0).permutation(len(rows))[:args.holdout].tolist())
        evaluation = [r for i, r in enumerate(rows) if i in held]
        rows = [r for i, r in enumerate(rows) if i not in held]
        args.split = 'train_holdout'
    else:
        evaluation = read_jsonl(data / f'{args.split}.jsonl')[:args.limit_eval]
    x_eval, y_eval = [r['text'] for r in evaluation], [r['label'] for r in evaluation]
    tokenizer = load_tokenizer(spec)
    print(json.dumps({'run': run_name, 'device': device_info(args.device)}), flush=True)

    model = load_model(spec, quantization, args.device)
    params = {'base_total_stored': sum(p.numel() for p in model.parameters()),
              'note': '4-bit weights are stored packed, so the NF4 count is not the model size.'}
    history, fit_seconds, train_tokens, train_memory, adapter_bytes = [], 0.0, 0, {}, None
    train_truncated = None
    if train:
        examples = [encode_example(tokenizer, r['text'], r['label'], config['max_length'])
                    for r in rows]
        train_truncated = sum(e['truncated'] for e in examples)
        print(json.dumps({'train_rows': len(examples), 'tweets_truncated': train_truncated,
                          'max_tokens': max(len(e['input_ids']) for e in examples)}), flush=True)
        model = add_lora(model, args.rank, quantization)
        params['trainable'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        per_step = config['micro_batch'] * config['grad_accum']
        steps_per_epoch = math.ceil(len(examples) / per_step)
        total_steps = steps_per_epoch * config['epochs']
        from transformers import get_cosine_schedule_with_warmup
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=config['learning_rate'],
                                      weight_decay=config['weight_decay'])
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, math.ceil(config['warmup_ratio'] * total_steps), total_steps)
        generator = torch.Generator().manual_seed(args.seed)
        orders = [torch.randperm(len(examples), generator=generator).tolist()
                  for _ in range(config['epochs'])]

        checkpoint = artifact / 'checkpoint'
        step = 0
        if args.fresh:
            shutil.rmtree(checkpoint, ignore_errors=True)
        elif checkpoint.exists():
            state = load_checkpoint(checkpoint, model, optimizer, scheduler, config)
            step, history = state['step'], state['history']
            fit_seconds, train_tokens = state['fit_seconds'], state['train_tokens']
            print(json.dumps({'resumed_at_step': step, 'of': total_steps}), flush=True)
        # Data order is fixed by the seed; dropout draws after a resume are not.
        torch.manual_seed(args.seed + step)

        model.train()
        reset_peak(args.device)
        recent, norms = [], []
        trainable = [p for p in model.parameters() if p.requires_grad]
        stop_at = min(total_steps, args.pilot_steps or total_steps)
        while step < stop_at:
            epoch, within = divmod(step, steps_per_epoch)
            ids = orders[epoch][within * per_step:(within + 1) * per_step]
            sync(args.device)
            started = time.perf_counter()
            loss_sum = 0.0
            for start in range(0, len(ids), config['micro_batch']):
                chunk = ids[start:start + config['micro_batch']]
                batch = collate([examples[i] for i in chunk], tokenizer.pad_token_id,
                                args.device)
                loss = model(**batch).loss
                # Weight by rows so a short final step of an epoch is not over-weighted.
                (loss * len(chunk) / len(ids)).backward()
                loss_sum += loss.item() * len(chunk)
                train_tokens += int(batch['attention_mask'].sum())
            # Pre-clipping total norm; clipping is skipped (norm only) when disabled.
            norms.append(float(torch.nn.utils.clip_grad_norm_(
                trainable, config['max_grad_norm'] or float('inf'))))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            sync(args.device)
            fit_seconds += time.perf_counter() - started
            step += 1
            recent.append(loss_sum / len(ids))
            if step % args.log_every == 0 or step == stop_at:
                history.append({'step': step, 'epoch': epoch + 1,
                                'mean_train_loss': float(np.mean(recent)),
                                'grad_norm_median': float(np.median(norms)),
                                'grad_norm_max': float(np.max(norms)),
                                'learning_rate': scheduler.get_last_lr()[0],
                                'fit_seconds': fit_seconds})
                recent, norms = [], []
                eta = fit_seconds / step * (total_steps - step) if step else 0
                print(json.dumps({**history[-1], 'of': total_steps,
                                  'eta_hours': round(eta / 3600, 2)}), flush=True)
            if step % args.save_every == 0 and step < stop_at:
                save_checkpoint(checkpoint, model, optimizer, scheduler, {
                    'step': step, 'history': history, 'fit_seconds': fit_seconds,
                    'train_tokens': train_tokens, 'config': config})
        train_memory = memory(args.device)
        model.save_pretrained(artifact / 'adapter')
        adapter_bytes = (artifact / 'adapter/adapter_model.safetensors').stat().st_size
        del optimizer, scheduler
        release_memory()

    reset_peak(args.device)
    sync(args.device)
    started = time.perf_counter()
    outputs = generate(model, tokenizer, x_eval, args.device, args.eval_batch,
                       config['max_new_tokens'])
    sync(args.device)
    eval_seconds = time.perf_counter() - started
    eval_memory = memory(args.device)
    predictions = [parse_label(o) or INVALID for o in outputs]
    lenient = [parse_label_lenient(o) or INVALID for o in outputs]

    # Same probe rows as the encoder runs; batch 1, including chat templating. Not in pilots.
    rng = np.random.default_rng(42)
    probe_ids = [] if args.pilot_steps else rng.choice(len(x_eval), size=min(300, len(x_eval)),
                                                        replace=False)
    latencies = [float('nan')] if args.pilot_steps else []
    for repeat, i in enumerate(list(probe_ids[:20]) + list(probe_ids)):
        sync(args.device)
        started = time.perf_counter()
        generate(model, tokenizer, [x_eval[int(i)]], args.device, 1, config['max_new_tokens'])
        sync(args.device)
        if repeat >= 20:
            latencies.append(time.perf_counter() - started)

    output = ROOT / 'results/llm' / ('pilot' if args.pilot_steps else '') / f'{run_name}_{args.split}'
    output.parent.mkdir(parents=True, exist_ok=True)
    lenient_metrics = classification_metrics(y_eval, lenient)
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': args.model, 'model_source': spec, 'parameters': params,
        'protocol': args.protocol, 'evaluation_split': args.split,
        'train_rows': len(rows) if train else 0, 'config': config,
        'train_tweets_truncated_to_fit_max_length': train_truncated,
        'evaluation_truncation': 'none (max length applies to training only)',
        'prompt_template': PROMPT,
        'data_manifest_sha256': file_digest(ROOT / 'data/manifest.json'),
        'processed_data_sha256': {name: file_digest(data / f'{name}.jsonl')
                                  for name in sorted({'train', args.split} - {'train_holdout'})},
        'metrics': classification_metrics(y_eval, predictions),
        'metrics_scope': 'Strict format-only parse (Han et al.); every row scored, invalid outputs are errors.',
        'lenient_parse_diagnostic': {'invalid_outputs': lenient_metrics['invalid_outputs'],
                                     'macro_f1': lenient_metrics['macro_f1']},
        'training_history': history,
        'bootstrap_95pct_ci': bootstrap_intervals(y_eval, predictions),
        'cost': {
            'fit_wall_seconds': fit_seconds,
            'fit_scope': 'Training loop only, summed across resumes; excludes loading and evaluation.',
            'train_tokens_including_prompt': train_tokens,
            'train_memory': train_memory,
            'adapter_bytes': adapter_bytes,
            'whole_split_generate_seconds': eval_seconds,
            'whole_split_throughput_posts_per_second': len(x_eval) / eval_seconds,
            'throughput_scope': f'Hugging Face generate, batch {args.eval_batch}, greedy, '
                                f'max {config["max_new_tokens"]} new tokens, unmerged adapter; NOT vLLM.',
            'eval_memory': eval_memory,
            'single_post_warm_p50_ms': float(np.percentile(latencies, 50) * 1000),
            'single_post_warm_p95_ms': float(np.percentile(latencies, 95) * 1000),
            'single_post_timing_samples': 0 if args.pilot_steps else len(latencies),
            'timing_scope': f'{args.device}, batch 1, templating + tokenization + generation.',
        },
        'environment': {**device_info(args.device), 'packages': package_versions()},
        'limitations': [
            'Single-task humanitarian prompt adapted from Han et al.; not a replication of their dual-task setup.',
            'One recipe taken from Han et al. without tuning; one seed unless repeated.',
            'Resumed runs reproduce data order but not dropout draws.',
            'No probabilities: calibration is not measured for this arm.',
            'Confidence intervals reflect row sampling only.',
        ],
    }
    write_json(output.with_suffix('.json'), result)
    write_jsonl(output.with_suffix('.predictions.jsonl'), [
        {'row_id': row['row_id'], 'tweet_ids': row['tweet_ids'], 'events': row['events'],
         'gold': row['label'], 'prediction': pred, 'raw_output': raw}
        for row, pred, raw in zip(evaluation, predictions, outputs)
    ])
    if train:
        shutil.rmtree(artifact / 'checkpoint', ignore_errors=True)  # optimizer state is large
    print(json.dumps({'run': run_name, 'split': args.split,
                      'accuracy': result['metrics']['accuracy'],
                      'macro_f1': result['metrics']['macro_f1'],
                      'invalid_outputs': result['metrics']['invalid_outputs'],
                      'bootstrap_95pct_ci': result['bootstrap_95pct_ci'],
                      'fit_hours': fit_seconds / 3600,
                      'throughput_posts_per_second': result['cost']['whole_split_throughput_posts_per_second']},
                     indent=2))


if __name__ == '__main__':
    main()
