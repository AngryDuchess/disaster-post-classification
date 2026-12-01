#!/bin/bash
# Runs the 8B experiments in sequence, from the repository root: zero-shot first (short;
# catches generation or parsing problems early), then LoRA, then QLoRA, on one machine so
# the two adaptations share hardware. Interrupted training resumes from its last
# checkpoint when the script is started again.
# Usage: [SEED=43] bash llm/run_llm_experiments.sh [zeroshot_bf16 lora qlora ...]
# SEED (default 42) sets data order, LoRA initialisation and dropout; zero-shot ignores it.
# Needs HF_TOKEN with access to meta-llama/Llama-3.1-8B-Instruct.
set -u
PY="$PWD/.venv-llm/bin/python"
LOGS="$PWD/artifacts/logs"
mkdir -p "$LOGS"
export HF_HOME="${HF_HOME:-$PWD/artifacts/hf}"
[ -n "${HF_TOKEN:-}" ] || { echo "export HF_TOKEN=... first"; exit 1; }
MODES=${*:-zeroshot_bf16 lora qlora}
SEED=${SEED:-42}
SUFFIX=$([ "$SEED" = 42 ] || echo "_seed$SEED")
cd scripts || exit 1
for mode in $MODES; do
  LOG="$LOGS/llama31_8b_$mode$SUFFIX.log"
  echo "== $mode seed $SEED start $(date '+%F %H:%M')"
  "$PY" -u run_llm.py --mode "$mode" --protocol official --seed "$SEED" \
    >> "$LOG" 2>&1 || echo "FAILED $mode (see $LOG)"
  tail -12 "$LOG"
done
echo "== done $(date '+%F %H:%M')"
