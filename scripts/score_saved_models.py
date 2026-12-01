"""Scoring-only evaluation of the saved runs named in the evaluation protocol frozen before test scoring.

Never trains. Loads each saved checkpoint / pipeline / adapter and scores one split with
the same inference settings as the development runs:
  * encoders: saved final-epoch FP32 checkpoint, batch 32, max 128 tokens (Apple MPS in our runs);
  * TF-IDF: saved scikit-learn pipeline;
  * LLMs: pinned Llama 3.1 8B base + saved adapter (unmerged), HF generate, greedy,
    max 50 new tokens, eval batch 32, strict JSON parse (invalid = error).

Two uses:
  1. --split dev --check : reproduce the saved development predictions (protocol step 6.2).
     Writes only a check report (default results/test_scoring/dev_check_<family>.json).
     For LLMs, --llm-check-batches N scores N whole original generation batches, spread
     across the length-sorted order, so batch composition equals the original run.
  2. --split test --evaluate-test : the one frozen test scoring. Writes
     results/test/<run>_test.json and .predictions.jsonl; refuses to overwrite.
"""
import argparse
from datetime import datetime, timezone
import json
import platform
import time

import numpy as np

from common import LABELS, ROOT, classification_metrics, file_digest, read_jsonl, write_json, write_jsonl

# The protocol document is not part of this repository; its hash at freezing is recorded
# below, and the file's own hash is added to each result when the file is present.
PROTOCOL_FILE = ROOT / 'notes/FINAL_PROTOCOL.md'
FROZEN_PROTOCOL_SHA256 = '14d4d8ef8837c7823d97f6b577d3de133bff886373296ecbe9175ab403ac9ecf'
INVALID = '__invalid_output__'  # same marker as run_llm.py

ENCODER_RUNS = [f'{m}_official_seed{s}' for m, seeds in [
    ('bert_tiny', [42]), ('bert_mini', [42]), ('electra_small_disc', [42]),
    ('electra_small_gen', [42]), ('xtremedistil_l6_h256', [42, 43, 44]),
    ('xtremedistil_l6_h384', [42, 43, 44]), ('albert_base', [42, 43, 44]),
    ('a2_tiny', [42, 43, 44]), ('a2_small', [42]), ('a2_medium', [42])] for s in seeds]
TFIDF_RUNS = ['tfidf_logreg_official']
LLM_RUNS = {  # run name suffix -> (precision, adapter folder or None)
    'zeroshot_bf16_official': ('bf16', None),
    'lora_r32_official_seed42': ('bf16', 'lora_r32_official_seed42'),
    'lora_r32_official_seed43': ('bf16', 'lora_r32_official_seed43'),
    'qlora_r32_official_seed42': ('nf4', 'qlora_r32_official_seed42'),
    'qlora_r32_official_seed43': ('nf4', 'qlora_r32_official_seed43'),
}
LLM_MODEL = 'llama31_8b_instruct'
EVAL_BATCH, ENCODER_MAX_LENGTH = 32, 128


def saved_dev_predictions(family, run):
    if family == 'llm':
        path = ROOT / 'results/llm' / f'{LLM_MODEL}_{run}_dev.predictions.jsonl'
    else:
        path = ROOT / 'results' / f'{run}_dev.predictions.jsonl'
    return read_jsonl(path), path


def score_encoder(run, rows, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from run_encoder import predict_proba
    path = ROOT / 'artifacts/encoders' / run
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    if [model.config.id2label[i] for i in range(len(LABELS))] != list(LABELS):
        raise SystemExit(f'{run}: label order differs from LABELS')
    probability = predict_proba(model, tokenizer, [r['text'] for r in rows], device,
                                EVAL_BATCH, ENCODER_MAX_LENGTH)
    del model
    if device == 'mps':
        torch.mps.empty_cache()
    preds = [LABELS[i] for i in probability.argmax(axis=1)]
    extra = [{'probabilities': dict(zip(LABELS, map(float, p)))} for p in probability]
    return preds, extra, {'weights_sha256': file_digest(path / 'model.safetensors')}


def score_tfidf(run, rows):
    import joblib
    path = ROOT / 'artifacts' / f'{run}.joblib'
    pipeline = joblib.load(path)
    texts = [r['text'] for r in rows]
    preds = list(pipeline.predict(texts))
    probability = pipeline.predict_proba(texts)
    classes = list(pipeline.classes_)
    extra = [{'probabilities': {c: float(p[classes.index(c)]) for c in LABELS}} for p in probability]
    return preds, extra, {'pipeline_sha256': file_digest(path)}


def llm_check_subset(rows, n_batches, tokenizer):
    """Whole original batches (length-sorted order of the full split), evenly spaced."""
    from llm_common import prompt_text
    prompts = [prompt_text(tokenizer, r['text']) for r in rows]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    full = len(order) // EVAL_BATCH
    picks = sorted(set(np.linspace(0, full - 1, n_batches).round().astype(int).tolist()))
    keep = sorted(i for b in picks for i in order[b * EVAL_BATCH:(b + 1) * EVAL_BATCH])
    return [rows[i] for i in keep], picks


class LlmScorer:
    def __init__(self, run, device):
        from llm_common import MODELS, load_model, load_tokenizer
        precision, adapter = LLM_RUNS[run]
        spec = MODELS[LLM_MODEL]
        self.tokenizer = load_tokenizer(spec)
        model = load_model(spec, precision, device)
        self.info = {'precision': precision, 'base_revision': spec['revision']}
        if adapter:
            from peft import PeftModel
            path = ROOT / 'artifacts/llm' / f'{LLM_MODEL}_{adapter}' / 'adapter'
            model = PeftModel.from_pretrained(model, path)
            self.info['adapter_sha256'] = file_digest(path / 'adapter_model.safetensors')
            self.info['adapter_config_sha256'] = file_digest(path / 'adapter_config.json')
        self.model, self.device = model.eval(), device

    def score(self, rows):
        from llm_common import LLM_RECIPE, generate, parse_label, parse_label_lenient
        outputs = generate(self.model, self.tokenizer, [r['text'] for r in rows], self.device,
                           EVAL_BATCH, LLM_RECIPE['max_new_tokens'])
        preds = [parse_label(o) or INVALID for o in outputs]
        lenient = [parse_label_lenient(o) or INVALID for o in outputs]
        return preds, [{'raw_output': o} for o in outputs], lenient


def environment(device):
    import importlib.metadata
    packages = {}
    for name in ['torch', 'transformers', 'peft', 'bitsandbytes', 'tokenizers', 'numpy',
                 'scikit-learn']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'host': platform.node(), 'device': device, 'packages': packages}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--family', choices=['encoders', 'tfidf', 'llm'], required=True)
    parser.add_argument('--runs', nargs='*', help='Subset of the frozen runs (default: all of the family).')
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--evaluate-test', action='store_true',
                        help='Required for --split test (the one frozen test scoring).')
    parser.add_argument('--check', action='store_true',
                        help='Dev only: compare with the saved development predictions.')
    parser.add_argument('--device', default=None, help='mps (encoders, Apple GPU) or cuda (LLMs; ROCm GPUs also appear as cuda).')
    parser.add_argument('--llm-check-batches', type=int, default=20)
    parser.add_argument('--check-output', default=None)
    args = parser.parse_args()

    if args.split == 'test' and not args.evaluate_test:
        parser.error('Test scoring requires --evaluate-test (the one frozen test scoring).')
    if args.split == 'test' and args.check:
        parser.error('--check is for the development reproduction only.')
    if args.split == 'dev' and not args.check:
        parser.error('Development scoring here is only a reproduction check; pass --check.')
    frozen = {'encoders': ENCODER_RUNS, 'tfidf': TFIDF_RUNS, 'llm': list(LLM_RUNS)}[args.family]
    runs = args.runs or frozen
    unknown = set(runs) - set(frozen)
    if unknown:
        parser.error(f'not in the frozen protocol: {sorted(unknown)}')
    device = args.device or {'encoders': 'mps', 'tfidf': 'cpu', 'llm': 'cuda'}[args.family]
    if args.family == 'tfidf':
        device = 'cpu'

    protocol_sha = file_digest(PROTOCOL_FILE) if PROTOCOL_FILE.exists() else None
    data = ROOT / 'data/processed/official'
    rows = read_jsonl(data / f'{args.split}.jsonl')
    common_meta = {
        'protocol_file_sha256': protocol_sha,
        'protocol_sha256_at_freeze': FROZEN_PROTOCOL_SHA256,
        'protocol_unchanged_since_freeze': protocol_sha == FROZEN_PROTOCOL_SHA256,
        'data_manifest_sha256': file_digest(ROOT / 'data/manifest.json'),
        'split_file_sha256': file_digest(data / f'{args.split}.jsonl'),
        'environment': environment(device)}

    out_dir = ROOT / 'results/test'
    if args.split == 'test':
        out_dir.mkdir(parents=True, exist_ok=True)
        clashes = [r for r in runs if (out_dir / f'{r}_test.json').exists()
                   or (out_dir / f'{r}_test.predictions.jsonl').exists()]
        if clashes:
            parser.error(f'refusing to overwrite existing test results: {clashes}')
        check_path = None
    else:
        check_path = (ROOT / args.check_output if args.check_output else
                      ROOT / f'results/test_scoring/dev_check_{args.family}.json')
        if check_path.exists():
            parser.error(f'{check_path} exists; pass another --check-output.')

    report = []
    for run in runs:
        started = time.perf_counter()
        lenient, subset_note = None, None
        scored_rows = rows
        if args.family == 'encoders':
            preds, extra, ident = score_encoder(run, scored_rows, device)
        elif args.family == 'tfidf':
            preds, extra, ident = score_tfidf(run, scored_rows)
        else:
            import torch
            scorer = LlmScorer(run, device)
            if args.split == 'dev':
                scored_rows, picks = llm_check_subset(rows, args.llm_check_batches, scorer.tokenizer)
                subset_note = {'original_batches_scored': picks, 'rows': len(scored_rows)}
            preds, extra, lenient = scorer.score(scored_rows)
            ident = scorer.info
            del scorer
            from llm_common import release_memory
            release_memory()
        seconds = time.perf_counter() - started
        gold = [r['label'] for r in scored_rows]
        metrics = classification_metrics(gold, preds)

        if args.split == 'dev':
            saved, saved_path = saved_dev_predictions(args.family, run)
            saved_by_id = {r['row_id']: r for r in saved}
            agree = sum(saved_by_id[r['row_id']]['prediction'] == p for r, p in zip(scored_rows, preds))
            entry = {'run': run, 'rows': len(scored_rows), 'agreement': agree / len(scored_rows),
                     'disagreements': len(scored_rows) - agree,
                     'saved_predictions': str(saved_path.relative_to(ROOT)),
                     'saved_predictions_sha256': file_digest(saved_path), 'seconds': seconds,
                     'macro_f1_on_scored_rows': metrics['macro_f1'], **ident}
            if subset_note:
                entry['llm_subset'] = subset_note
            if extra and 'probabilities' in extra[0] and 'probabilities' in saved[0]:
                diffs = [max(abs(e['probabilities'][c] - saved_by_id[r['row_id']]['probabilities'][c])
                             for c in LABELS) for r, e in zip(scored_rows, extra)]
                entry['max_abs_probability_difference'] = float(max(diffs))
            if args.family == 'llm':
                entry['raw_output_identical'] = sum(
                    saved_by_id[r['row_id']].get('raw_output') == e['raw_output']
                    for r, e in zip(scored_rows, extra))
            report.append(entry)
            print(json.dumps({k: v for k, v in entry.items() if k != 'llm_subset'}), flush=True)
            continue

        if args.family == 'llm':
            from run_llm import bootstrap_intervals
        else:
            from run_baseline import bootstrap_intervals
        result = {
            'created_utc': datetime.now(timezone.utc).isoformat(), 'run': run,
            'family': args.family, 'protocol': 'official', 'evaluation_split': 'test',
            'scoring': 'saved model, no training (scripts/score_saved_models.py)',
            'metrics': metrics,
            'bootstrap_95pct_ci': bootstrap_intervals(gold, preds),
            'seconds': seconds, 'model_identity': ident, **common_meta}
        if lenient is not None:
            lm = classification_metrics(gold, lenient)
            result['lenient_parse_diagnostic'] = {'invalid_outputs': lm['invalid_outputs'],
                                                  'macro_f1': lm['macro_f1']}
        write_json(out_dir / f'{run}_test.json', result)
        write_jsonl(out_dir / f'{run}_test.predictions.jsonl', [
            {'row_id': r['row_id'], 'tweet_ids': r['tweet_ids'], 'events': r['events'],
             'gold': r['label'], 'prediction': p, **e}
            for r, p, e in zip(scored_rows, preds, extra)])
        print(json.dumps({'run': run, 'split': 'test', 'written': True, 'seconds': round(seconds, 1)}),
              flush=True)

    if check_path:
        check_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(check_path, {'created_utc': datetime.now(timezone.utc).isoformat(),
                                'family': args.family, 'runs': report, **common_meta})
        print(json.dumps({'event': 'check_written', 'path': str(check_path),
                          'all_identical': all(r['disagreements'] == 0 for r in report)}))


if __name__ == '__main__':
    main()
