#!/usr/bin/env bash
# Learning-rate probe for CPT: short runs (12,000 blocks = 12.3M tokens, 80% Urdu) at four
# learning rates, to choose the rate used in the main experiments.
# Usage (GPU instance, repo root):  bash scripts/run_lr_probe.sh
set -euo pipefail
CKPT=${CKPT:-/workspace/checkpoints}
mkdir -p results/perplexity

# Baseline perplexities (no training involved).
[ -f results/perplexity/base.json ]     || python scripts/eval_perplexity.py --model Qwen/Qwen2.5-0.5B --tag base
[ -f results/perplexity/instruct.json ] || python scripts/eval_perplexity.py --model Qwen/Qwen2.5-0.5B-Instruct --tag instruct

for LR in 2e-5 5e-5 1e-4 2e-4; do
  RUN=lrprobe_lr${LR}
  if [ -f results/runs/$RUN/log.jsonl ]; then echo "skip $RUN"; continue; fi
  python scripts/train_cpt.py --urdu-frac 0.8 --total-blocks 12000 --lr $LR \
    --eval-every 30 --micro-batch 4 --output-dir $CKPT/$RUN --overwrite
  rm -rf "$CKPT/$RUN"          # only the logs (copied to results/runs/) are needed
done
echo LR_PROBE_DONE
