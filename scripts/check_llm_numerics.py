"""Checks GPU attention numerics against a CPU reference (run to rule out GPU numerics as
the cause when our first, unclipped LoRA run degraded).

Stage 1 (small model, ~1 GB): the same right-padded training batch through CPU fp32 eager
attention (reference) and through the GPU with sdpa/eager attention in fp32/bf16. Reports
loss, max logit difference on real tokens, and gradient cosine with the reference.
Stage 2 (batched vs single generation on GPU): left-padding check for evaluation.
Stage 3 (--llama only, ~7 GB): Llama 3.1 8B in NF4 on the GPU, forward pass only, sdpa vs
eager on the same batch (no CPU reference: 8B does not fit the comparison budget).
Safe to run beside a training job only if the GPU has the free memory listed above.
"""
import argparse
import json

from llm_common import MODELS, collate, encode_example, generate, load_tokenizer
from common import ROOT, read_jsonl
import torch


def batch_for(tokenizer, rows, device):
    examples = [encode_example(tokenizer, r['text'], r['label'], 512) for r in rows]
    return collate(examples, tokenizer.pad_token_id, device)


def forward_only(model, batch):
    with torch.no_grad():
        out = model(**batch)
    real = batch['attention_mask'].bool()
    return float(out.loss), out.logits.float()[real].cpu(), torch.empty(0)


def run(model, batch):
    model.zero_grad(set_to_none=True)
    out = model(**batch)
    out.loss.backward()
    grads = torch.cat([p.grad.detach().flatten().cpu().double() for p in model.parameters()
                       if p.grad is not None])
    real = batch['attention_mask'].bool()
    return float(out.loss), out.logits.detach().float()[real].cpu(), grads


def load(spec, attention, dtype, device, nf4=False):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kwargs = {'revision': spec['revision'], 'dtype': dtype, 'attn_implementation': attention}
    if nf4:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs['device_map'] = {'': 0}
    model = AutoModelForCausalLM.from_pretrained(spec['hub_id'], **kwargs)
    return (model if nf4 else model.to(device)).train()


def compare(name, ref, res):
    loss, logits, grads = res
    report = {'setting': name, 'loss': round(loss, 5),
              'max_abs_logit_diff': round(float((logits - ref[1]).abs().max()), 4),
              'top1_agreement': round(float((logits.argmax(-1) == ref[1].argmax(-1)).float().mean()), 4)}
    if grads.numel() == ref[2].numel():
        report['grad_cosine'] = round(float(torch.nn.functional.cosine_similarity(
            grads, ref[2], dim=0)), 5)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llama', action='store_true', help='Run only stage 3 (8B NF4, ~7 GB GPU).')
    args = parser.parse_args()
    torch.manual_seed(0)
    train = read_jsonl(ROOT / 'data/processed/official/train.jsonl')
    dev = read_jsonl(ROOT / 'data/processed/official/dev.jsonl')
    # Mixed lengths so padding is substantial. Both models have zero attention dropout.
    rows = sorted(train[:400], key=lambda r: len(r['text']))[::50][:8]
    if args.llama:
        return check_llama(rows)
    spec = MODELS['smollm2_135m_instruct']
    tokenizer = load_tokenizer(spec)

    print('== stage 1: small model, CPU fp32 eager reference vs GPU', flush=True)
    ref_model = load(spec, 'eager', torch.float32, 'cpu')
    ref = run(ref_model, batch_for(tokenizer, rows, 'cpu'))
    print(json.dumps({'setting': 'cpu fp32 eager (reference)', 'loss': round(ref[0], 5)}), flush=True)
    del ref_model
    for attention in ['eager', 'sdpa']:
        for dtype in [torch.float32, torch.bfloat16]:
            model = load(spec, attention, dtype, 'cuda')
            compare(f'gpu {str(dtype)[6:]} {attention}', ref,
                    run(model, batch_for(tokenizer, rows, 'cuda')))
            del model
            torch.cuda.empty_cache()

    print('== stage 2: GPU batched (left-padded) vs one-at-a-time greedy generation', flush=True)
    for attention in ['eager', 'sdpa']:
        model = load(spec, attention, torch.bfloat16, 'cuda').eval()
        tweets = [r['text'] for r in dev[:32]]
        batched = generate(model, tokenizer, tweets, 'cuda', 32, 20)
        single = [generate(model, tokenizer, [t], 'cuda', 1, 20)[0] for t in tweets]
        print(json.dumps({'attention': attention, 'batched_equals_single': sum(
            a == b for a, b in zip(batched, single)), 'of': len(tweets)}), flush=True)
        del model
        torch.cuda.empty_cache()


def check_llama(rows):
    print('== stage 3: Llama 3.1 8B NF4 on GPU, sdpa vs eager (no CPU reference)', flush=True)
    spec = MODELS['llama31_8b_instruct']
    tokenizer = load_tokenizer(spec)
    batch = batch_for(tokenizer, rows[:4], 'cuda')
    results = {}
    for attention in ['eager', 'sdpa']:
        model = load(spec, attention, torch.bfloat16, 'cuda', nf4=True).eval()
        results[attention] = forward_only(model, batch)
        del model
        torch.cuda.empty_cache()
    print(json.dumps({'setting': 'llama nf4 eager (reference)',
                      'loss': round(results['eager'][0], 5)}), flush=True)
    compare('llama nf4 sdpa', results['eager'], results['sdpa'])


if __name__ == '__main__':
    main()
