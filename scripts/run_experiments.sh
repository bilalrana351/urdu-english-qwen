#!/usr/bin/env bash
# Main experiment driver. Runs, in order of importance and skipping anything already done:
#   1. CPT at Urdu share 80%, then direct SFT of the base model and SFT of
#      the CPT checkpoint (experiment Q2), with perplexity and generations for each.
#   2. CPT at Urdu shares 70/90/100/50% with the same token budget, each followed by the
#      same SFT recipe (experiment Q1).
# Usage (GPU instance, repo root):
#   LR=5e-5 T=100000 bash scripts/run_experiments.sh
set -euo pipefail
LR=${LR:-5e-5}              # CPT learning rate (chosen with scripts/run_lr_probe.sh)
T=${T:-100000}              # CPT budget in blocks of 1024 tokens, identical for every share
SHARES=${SHARES:-"80 70 90 100 50"}
CKPT=${CKPT:-/workspace/checkpoints}
SFT_MICRO=${SFT_MICRO:-4}       # 8 ran out of memory on a 32 GB card
mkdir -p results/perplexity results/generations

ppl() {   # ppl <model> <tag>
  [ -f results/perplexity/$2.json ] || python scripts/eval_perplexity.py --model "$1" --tag "$2"
}
gen() {   # gen <model> <tag> <template>
  [ -f results/generations/$2.jsonl ] || python scripts/eval_generate.py --model "$1" --tag "$2" --template "$3"
}
cpt() {   # cpt <share in %>
  local run=cpt_u$1 frac
  frac=$(python -c "print($1/100)")
  if [ ! -d $CKPT/$run/final ]; then
    python scripts/train_cpt.py --urdu-frac $frac --total-blocks $T --lr $LR \
      --eval-every 100 --micro-batch 4 --output-dir $CKPT/$run --overwrite
  fi
  ppl $CKPT/$run/final $run
}
sft() {   # sft <start model> <run name>
  if [ ! -d $CKPT/$2/final ]; then
    python scripts/train_sft.py --model "$1" --output-dir $CKPT/$2 --micro-batch $SFT_MICRO --overwrite
  fi
  ppl $CKPT/$2/final $2
  gen $CKPT/$2/final $2 chatml
}

# Baselines first: these don't depend on the Urdu share, so they only run once.
ppl Qwen/Qwen2.5-0.5B base
ppl Qwen/Qwen2.5-0.5B-Instruct instruct
# base gets our ChatML prompt like the fine-tuned models; Instruct keeps its own chat template.
gen Qwen/Qwen2.5-0.5B base chatml
gen Qwen/Qwen2.5-0.5B-Instruct instruct model

first=1
for P in $SHARES; do
  cpt $P
  # sft_base (the Q2 control) skips CPT entirely, so it only needs training once.
  if [ $first = 1 ]; then sft Qwen/Qwen2.5-0.5B sft_base; first=0; fi
  sft $CKPT/cpt_u$P/final sft_cpt_u$P
  echo "SHARE_${P}_DONE"
done
echo ALL_EXPERIMENTS_DONE
