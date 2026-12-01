# Measuring What "Lightweight" Costs

Code for the paper *Measuring What "Lightweight" Costs: Compact Encoders versus
Parameter-Efficient LLMs for Crisis Tweet Classification*.

The study compares ten compact transformer encoders, a TF-IDF baseline and
Llama-3.1-8B-Instruct (zero-shot, LoRA and QLoRA) on the HumAID humanitarian
classification task, under one evaluation protocol fixed before the test set was
scored, and measures every model's inference cost on the same machine.

Data, checkpoints, adapters, predictions and results are not included. The scripts
download HumAID from its official source and write everything else to `data/`,
`artifacts/` and `results/` inside the repository.

## Contents

| Path | Purpose |
|---|---|
| `scripts/fetch_data.py` | Downloads the official HumAID files at pinned revisions |
| `scripts/prepare_humaid.py` | Validates the splits, audits duplicates and writes the processed data |
| `scripts/common.py` | Label space, text normalisation, metrics and file helpers |
| `scripts/run_baseline.py` | TF-IDF + logistic regression baseline |
| `scripts/run_encoder.py` | Fine-tunes one compact encoder with the shared recipe |
| `scripts/run_llm.py`, `scripts/llm_common.py` | 8B LoRA / QLoRA fine-tuning and zero-shot evaluation |
| `scripts/check_llm_gpu_memory.py` | Checks that bf16 LoRA and 4-bit QLoRA run on a GPU and records peak memory |
| `scripts/check_llm_numerics.py` | Compares GPU attention numerics with a CPU reference |
| `scripts/compare_runs.py`, `scripts/summarize_results.py` | Paired development-set comparisons and summaries |
| `scripts/score_saved_models.py` | Scores the saved models (development reproduction check; the single test scoring) |
| `scripts/analyze_test_results.py`, `scripts/summarize_test_results.py` | Independent audit of the test scores, protocol comparisons and decision rules |
| `scripts/benchmark_inference_cost.py`, `scripts/summarize_cost_benchmark.py` | Same-machine inference cost benchmark (GPU and CPU) |
| `scripts/compute_paper_numbers.py`, `scripts/make_paper_tables.py`, `scripts/make_paper_figures.py` | Numbers, tables and figures in the paper |
| `llm/` | Environment setup and run script for the 8B experiments |
| `tests/` | Unit tests for the protocol, metrics and LLM output handling |

## Setup

Encoders, baseline and analysis (Python 3.12):

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The 8B experiments need a GPU with about 20 GiB of memory for bf16 LoRA (about 13 GiB
for QLoRA) and access to `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face:

```sh
bash llm/setup_env.sh cuda                       # NVIDIA GPU
bash llm/setup_env.sh clone /path/to/rocm/venv   # AMD GPU with an existing ROCm torch
export HF_TOKEN=...
```

All model checkpoints are loaded at pinned revisions as weights only.

## Reproducing the paper

Run the commands from `scripts/` (`cd scripts`) with the environment's Python,
unless stated otherwise.

1. **Data**

   ```sh
   python fetch_data.py
   python prepare_humaid.py
   ```

2. **Baseline and encoders** (development set; we trained on an Apple M3 with MPS)

   ```sh
   python run_baseline.py --protocol official
   python run_encoder.py --model xtremedistil_l6_h384 --protocol official --seed 42
   ```

   Repeat `run_encoder.py` for each model and seed in the table below. ALBERT-base
   diverged at the shared learning rate, so it was trained at 2e-5:

   ```sh
   python run_encoder.py --model albert_base --protocol official --seed 42 \
     --learning-rate 2e-5 --exception-reason "Diverged at shared lr 5e-5"
   ```

3. **8B model** (from the repository root, on the GPU)

   ```sh
   bash llm/run_llm_experiments.sh                      # zero-shot, LoRA, QLoRA, seed 42
   SEED=43 bash llm/run_llm_experiments.sh lora qlora
   ```

4. **Development comparisons**

   ```sh
   python compare_runs.py
   python summarize_results.py
   ```

5. **Test scoring, once.** The runs and comparisons were fixed in advance; first
   check that the saved models reproduce their development predictions, then score
   the test set.

   ```sh
   python score_saved_models.py --family encoders --split dev --check
   python score_saved_models.py --family tfidf --split dev --check
   python score_saved_models.py --family llm --split dev --check --device cuda
   python score_saved_models.py --family encoders --split test --evaluate-test
   python score_saved_models.py --family tfidf --split test --evaluate-test
   python score_saved_models.py --family llm --split test --evaluate-test --device cuda
   python analyze_test_results.py
   python summarize_test_results.py
   ```

6. **Inference cost** (one machine, development tweets)

   ```sh
   python benchmark_inference_cost.py
   python benchmark_inference_cost.py --cpu-only --cpu-threads 6 \
     --output ../results/cost_benchmark/inference_cost_cpu_dev.json
   python summarize_cost_benchmark.py
   ```

7. **Paper numbers, tables and figures**

   ```sh
   python compute_paper_numbers.py
   python make_paper_tables.py
   python make_paper_figures.py
   ```

Unit tests: `python -m unittest discover -s tests` from the repository root.

## Models

| Key in the code | Name in the paper | Hugging Face checkpoint | Seeds |
|---|---|---|---|
| `bert_tiny` | BERT-tiny | `google/bert_uncased_L-2_H-128_A-2` | 42 |
| `bert_mini` | BERT-mini | `google/bert_uncased_L-4_H-256_A-4` | 42 |
| `electra_small_disc` | ELECTRA-small (disc.) | `google/electra-small-discriminator` | 42 |
| `electra_small_gen` | ELECTRA-small (gen.) | `google/electra-small-generator` | 42 |
| `albert_base` | ALBERT-base | `albert/albert-base-v2` | 42, 43, 44 |
| `xtremedistil_l6_h256` | XtremeDistil-l6-h256 | `microsoft/xtremedistil-l6-h256-uncased` | 42, 43, 44 |
| `xtremedistil_l6_h384` | XtremeDistil-l6-h384 (reference) | `microsoft/xtremedistil-l6-h384-uncased` | 42, 43, 44 |
| `a2_tiny` | CT-mini tiny | `crisistransformers/tiny` | 42, 43, 44 |
| `a2_small` | CT-mini small | `crisistransformers/small` | 42 |
| `a2_medium` | CT-mini medium | `crisistransformers/medium` | 42 |
| `llama31_8b_instruct` | Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | 42, 43 (LoRA, QLoRA) |

## Hardware used

- Encoder and baseline training: Apple M3, 16 GB unified memory (MPS).
- 8B training and the same-machine cost benchmark: AMD Radeon AI PRO R9700 (32 GB,
  ROCm) with an Intel Core i5-11500 CPU.

Timings depend on hardware and software versions; the cost benchmark records both.
