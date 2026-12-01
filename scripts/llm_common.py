"""Prompt, formatting, output parsing and model loading for the fine-tuned 8B LLM."""
import gc
import json
import os
from pathlib import Path
import platform

# Keep downloaded checkpoints inside the git-ignored artifacts directory.
os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[1] / 'artifacts/hf'))
import torch

from common import LABELS

# Pinned Hub revisions; weights only, never remote code. The 135M model shares the
# Llama architecture and has a chat template; it is used only for quick code checks.
MODELS = {
    'llama31_8b_instruct': {
        'hub_id': 'meta-llama/Llama-3.1-8B-Instruct',
        'revision': '0e9e39f249a16976918f6564b8830bc894c89659',
        'role': 'Backbone used by Han et al. (2026)',
    },
    'smollm2_135m_instruct': {
        'hub_id': 'HuggingFaceTB/SmolLM2-135M-Instruct',
        'revision': '12fd25f77366fa6b3b4b768ec3050bf629380bac',
        'role': 'Dry-run stand-in for code checks; not an experimental arm',
    },
}
# Han et al. (2026), Table II and Section IV-B.
LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
LLM_RECIPE = {'learning_rate': 2e-4, 'schedule': 'cosine', 'warmup_ratio': 0.03,
             'micro_batch': 4, 'grad_accum': 4, 'epochs': 3, 'max_length': 512,
             'optimizer': 'AdamW', 'weight_decay': 0.01, 'lora_dropout': 0.05,
             'alpha_over_rank': 2, 'max_new_tokens': 50, 'decoding': 'greedy',
             # Not stated by Han et al.; the Transformers TrainingArguments default under the
             # TRL 0.12 SFTTrainer they used. Without it, our first LoRA run diverged.
             'max_grad_norm': 1.0}

# Han et al.'s zero-shot template (Box IV-A2) with the event-type field removed: our
# comparison is the single humanitarian task, not their dual-task setup.
PROMPT = ('You are an expert disaster tweet classifier.\n'
          'You must classify the tweet into ONE field:\n'
          'Humanitarian Label (choose exactly ONE):\n'
          + ',\n'.join(LABELS) + '\n'
          'Return ONLY ONE JSON object. No explanation.\n'
          'Use this EXACT format:\n'
          '{"humanitarian_label": "..."}\n'
          'Tweet: {tweet}')


def answer_text(label):
    return json.dumps({'humanitarian_label': label})


def messages(tweet):
    return [{'role': 'user', 'content': PROMPT.replace('{tweet}', tweet)}]


def prompt_text(tokenizer, tweet):
    return tokenizer.apply_chat_template(messages(tweet), tokenize=False,
                                         add_generation_prompt=True)


def parse_label(output):
    """Strict format-only validation as in Han et al.: the whole output must be one JSON
    object whose label is in the label space. Anything else is an invalid output."""
    try:
        value = json.loads(output.strip())
    except json.JSONDecodeError:
        return None
    label = value.get('humanitarian_label') if isinstance(value, dict) else None
    return label if label in LABELS else None


def parse_label_lenient(output):
    """Diagnostic only: first JSON object anywhere in the output."""
    start = output.find('{')
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(output[start:])
    except json.JSONDecodeError:
        return None
    label = value.get('humanitarian_label') if isinstance(value, dict) else None
    return label if label in LABELS else None


def encode_example(tokenizer, tweet, label, max_length=None):
    """Token ids for prompt + answer; loss is computed on the answer tokens only.
    Over max_length, the tweet's end is cut (as in encoder truncation), never the answer."""
    truncated = False
    while True:
        prompt = prompt_text(tokenizer, tweet)
        full = tokenizer.apply_chat_template(
            messages(tweet) + [{'role': 'assistant', 'content': answer_text(label)}],
            tokenize=False)
        if not full.startswith(prompt):
            raise ValueError('Chat template does not extend the generation prompt.')
        prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
        answer_ids = tokenizer(full[len(prompt):], add_special_tokens=False)['input_ids']
        excess = len(prompt_ids) + len(answer_ids) - (max_length or float('inf'))
        if excess <= 0:
            return {'input_ids': prompt_ids + answer_ids,
                    'labels': [-100] * len(prompt_ids) + answer_ids, 'truncated': truncated}
        tweet_ids = tokenizer(tweet, add_special_tokens=False)['input_ids']
        if excess >= len(tweet_ids):
            raise ValueError('Prompt and answer alone exceed max_length.')
        # Small margin: re-tokenizing the decoded cut can differ by a token or two.
        tweet = tokenizer.decode(tweet_ids[:len(tweet_ids) - excess - 2])
        truncated = True


def collate(examples, pad_id, device):
    width = max(len(e['input_ids']) for e in examples)
    ids, labels, mask = [], [], []
    for e in examples:
        pad = width - len(e['input_ids'])
        ids.append(e['input_ids'] + [pad_id] * pad)
        labels.append(e['labels'] + [-100] * pad)
        mask.append([1] * len(e['input_ids']) + [0] * pad)
    return {'input_ids': torch.tensor(ids, device=device),
            'labels': torch.tensor(labels, device=device),
            'attention_mask': torch.tensor(mask, device=device)}


def load_tokenizer(spec):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec['hub_id'], revision=spec['revision'])
    if tokenizer.pad_token is None:
        reserved = '<|finetune_right_pad_id|>'  # Llama 3.1's dedicated padding token
        vocab = tokenizer.get_vocab()
        tokenizer.pad_token = reserved if reserved in vocab else tokenizer.eos_token
    return tokenizer


def load_model(spec, quantization, device):
    """quantization: 'bf16' (LoRA base) or 'nf4' (QLoRA base, NF4 + double quantization)."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kwargs = {'revision': spec['revision'], 'dtype': torch.bfloat16}
    if quantization == 'nf4':
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs['device_map'] = {'': 0}
    model = AutoModelForCausalLM.from_pretrained(spec['hub_id'], **kwargs)
    return model if quantization == 'nf4' else model.to(device)


def add_lora(model, rank, quantization, gradient_checkpointing=True):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    checkpoint_kwargs = {'use_reentrant': False}
    if quantization == 'nf4':
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs=checkpoint_kwargs)
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_kwargs)
        model.enable_input_require_grads()
    model.config.use_cache = False
    config = LoraConfig(r=rank, lora_alpha=LLM_RECIPE['alpha_over_rank'] * rank,
                        lora_dropout=LLM_RECIPE['lora_dropout'], bias='none',
                        target_modules=LORA_TARGETS, task_type='CAUSAL_LM')
    return get_peft_model(model, config)


def generate(model, tokenizer, tweets, device, batch_size, max_new_tokens):
    """Greedy decoding; rows are length-sorted for batching and returned in input order."""
    tokenizer.padding_side = 'left'
    model.eval()
    model.config.use_cache = True
    prompts = [prompt_text(tokenizer, t) for t in tweets]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [None] * len(prompts)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            enc = tokenizer([prompts[i] for i in ids], add_special_tokens=False,
                            padding=True, return_tensors='pt').to(device)
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None,
                                 pad_token_id=tokenizer.pad_token_id)
            texts = tokenizer.batch_decode(out[:, enc['input_ids'].shape[1]:],
                                           skip_special_tokens=True)
            for i, text in zip(ids, texts):
                outputs[i] = text
    return outputs


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def reset_peak(device):
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()


def memory(device):
    if device == 'cuda':
        return {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                'scope': 'PyTorch caching allocator high-water mark since last reset; '
                         'excludes runtime/driver context memory.'}
    if device == 'mps':
        return {'mps_driver_allocated_bytes': torch.mps.driver_allocated_memory(),
                'scope': 'Current MPS driver allocation, not a peak.'}
    return {}


def release_memory():
    """Call after the caller has deleted its own model references."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def device_info(device):
    info = {'python': platform.python_version(), 'platform': platform.platform(),
            'host': platform.node(), 'torch': torch.__version__,
            'torch_cuda_build': torch.version.cuda,
            'torch_hip_build': getattr(torch.version, 'hip', None), 'device': device}
    if device == 'cuda' and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({'gpu_name': props.name, 'gpu_total_memory_bytes': props.total_memory,
                     'gpu_arch': getattr(props, 'gcnArchName', None),
                     'bf16_supported': torch.cuda.is_bf16_supported(),
                     'visible_gpus': torch.cuda.device_count()})
    return info


def package_versions():
    import importlib.metadata
    versions = {}
    for name in ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes',
                 'tokenizers', 'numpy', 'scikit-learn']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions
