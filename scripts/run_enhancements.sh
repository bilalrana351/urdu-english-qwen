#!/usr/bin/env bash
# Phase 2 driver: additions on top of the released model (sft_cpt_u70), which stays untouched.
# Everything is scored with scripts/eval_benchmarks.py on the main benchmark subset; a setting
# picked from these runs must then be confirmed with --holdout and the 60-prompt judge.
#   1. weight-space merges of existing checkpoints (no training)
#   2. SFT of the same CPT checkpoint on the translation-augmented set (sft_tr)
#   3. decoding settings for the released model (no training)
# Usage (GPU instance, repo root):  bash scripts/run_enhancements.sh
# Skips anything whose output already exists, so it can be restarted.
set -uo pipefail
C=${C:-/workspace/checkpoints}     # one folder per existing model tag
M=${M:-/workspace/merged}          # merged models
REL=$C/sft_cpt_u70                 # released model
GEN_TASKS="flores_en_ur flores_ur_en xlsum_ur uqa"
mkdir -p $M results/benchmarks

bench() {   # bench <model dir> <tag> [extra eval_benchmarks args]
  local model=$1 tag=$2; shift 2
  python scripts/eval_benchmarks.py --model "$model" --tag "$tag" --template chatml "$@" \
    || echo "FAILED bench $tag $*"
}
merge() {   # merge <tag> <merge_weights mode and args>
  local tag=$1; shift
  python scripts/merge_weights.py "$@" --out $M/$tag || { echo "FAILED merge $tag"; return; }
  bench $M/$tag $tag
}

# --- 1. merges ---------------------------------------------------------------------------
# Released model pulled toward the official Instruct model (both are chat models of one base).
for a in 0.1 0.2 0.3 0.5; do
  merge wise_instruct_a$a interpolate --model-a $REL --model-b $C/instruct --alpha $a
done
# Chat vector (instruct - base) added to the released model, and to its CPT parent (no SFT).
for a in 0.25 0.5 1.0; do
  merge cv_sft_a$a chat-vector --model-a $REL --instruct $C/instruct --base $C/base --alpha $a
done
merge cv_sft_noemb_a0.5 chat-vector --model-a $REL --instruct $C/instruct --base $C/base --alpha 0.5 --skip-embeddings
for a in 0.5 1.0; do
  merge cv_cpt_a$a chat-vector --model-a $C/cpt_u70 --instruct $C/instruct --base $C/base --alpha $a
done
merge cv_cpt_noemb_a1.0 chat-vector --model-a $C/cpt_u70 --instruct $C/instruct --base $C/base --alpha 1.0 --skip-embeddings
# Released model pulled back toward its CPT parent, and averaged with the other SFT models.
merge wise_cpt_a0.2 interpolate --model-a $REL --model-b $C/cpt_u70 --alpha 0.2
merge soup_sft_u70_base soup --models $REL $C/sft_base
merge soup_sft_u50_70_80_90 soup --models $C/sft_cpt_u50 $REL $C/sft_cpt_u80 $C/sft_cpt_u90
echo MERGES_DONE

# --- 2. SFT on the translation-augmented set ---------------------------------------------
# Same recipe and same CPT checkpoint as the released model; only the data differs
# (10,000 general rows replaced by parallel pairs, see scripts/data/05_...).
if [ ! -d $C/sft_tr_cpt_u70/final ]; then
  python scripts/train_sft.py --model $C/cpt_u70 --data-dir /workspace/data/sft_tr \
    --output-dir $C/sft_tr_cpt_u70 --micro-batch 4 --overwrite || echo "FAILED sft_tr"
fi
if [ -d $C/sft_tr_cpt_u70/final ]; then
  bench $C/sft_tr_cpt_u70/final sft_tr_cpt_u70
  [ -f results/perplexity/sft_tr_cpt_u70.json ] || python scripts/eval_perplexity.py --model $C/sft_tr_cpt_u70/final --tag sft_tr_cpt_u70
  [ -f results/generations/sft_tr_cpt_u70.jsonl ] || python scripts/eval_generate.py --model $C/sft_tr_cpt_u70/final --tag sft_tr_cpt_u70 --template chatml
fi
echo SFT_TR_DONE

# --- 3. decoding settings for the released model (generation tasks only) ------------------
dec() {     # dec <decode-name> <decoding args>
  local name=$1; shift
  bench $REL sft_cpt_u70 --tasks $GEN_TASKS --decode-name $name "$@"
}
dec greedy_rp1.0   --repetition-penalty 1.0
dec greedy_rp1.2   --repetition-penalty 1.2
dec greedy_ng3     --repetition-penalty 1.0 --no-repeat-ngram-size 3
dec beam4_rp1.1    --num-beams 4
dec beam4_rp1.0    --num-beams 4 --repetition-penalty 1.0
bench $REL sft_cpt_u70 --tasks flores_en_ur flores_ur_en --decode-name mbr8_t0.7 --mbr 8 --temperature 0.7
echo ALL_ENHANCEMENTS_DONE
