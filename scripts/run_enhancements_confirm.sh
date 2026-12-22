#!/usr/bin/env bash
# Phase 2, second step (run after scripts/run_enhancements.sh): combine the two changes that
# helped (translation-augmented SFT + chat vector with embeddings kept), then score the chosen
# settings on held-out items and generate answers to the 60 judge prompts.
# This is the script that produced results/benchmarks_holdout/ and the tr_cv_* results.
# Usage (GPU instance, repo root):  bash scripts/run_enhancements_confirm.sh
set -uo pipefail
C=${C:-/workspace/checkpoints}; M=${M:-/workspace/merged}
GEN="flores_en_ur flores_ur_en xlsum_ur uqa"
TR=$C/sft_tr_cpt_u70/final
b() {   # b <model dir> <tag> [extra eval_benchmarks args]
  local m=$1 t=$2; shift 2
  python scripts/eval_benchmarks.py --model $m --tag $t --template chatml "$@" || echo "FAILED $t $*"
}
for a in 0.25 0.5; do
  python scripts/merge_weights.py chat-vector --model-a $TR --instruct $C/instruct --base $C/base \
    --alpha $a --skip-embeddings --out $M/tr_cv_noemb_a$a || echo "FAILED merge $a"
  b $M/tr_cv_noemb_a$a tr_cv_noemb_a$a
done
b $TR sft_tr_cpt_u70 --tasks $GEN --decode-name beam4_rp1.1 --num-beams 4
b $M/tr_cv_noemb_a0.5 tr_cv_noemb_a0.5 --tasks $GEN --decode-name beam4_rp1.1 --num-beams 4
b $M/tr_cv_noemb_a0.5 tr_cv_noemb_a0.5 --tasks $GEN --decode-name greedy_rp1.0 --repetition-penalty 1.0
echo MAIN_DONE
# Held-out items: never used for any choice above.
for spec in "$C/sft_cpt_u70 sft_cpt_u70" "$C/sft_base sft_base" "$TR sft_tr_cpt_u70" \
            "$M/tr_cv_noemb_a0.5 tr_cv_noemb_a0.5" "$M/tr_cv_noemb_a0.25 tr_cv_noemb_a0.25" \
            "$M/cv_sft_noemb_a0.5 cv_sft_noemb_a0.5"; do
  set -- $spec
  b $1 $2 --holdout
  b $1 $2 --holdout --decode-name beam4_rp1.1 --num-beams 4
done
# Answers to the 60 judge prompts, same decoding as the original evaluation.
for spec in "$M/tr_cv_noemb_a0.5 tr_cv_noemb_a0.5" "$M/tr_cv_noemb_a0.25 tr_cv_noemb_a0.25" \
            "$M/cv_sft_noemb_a0.5 cv_sft_noemb_a0.5"; do
  set -- $spec
  [ -f results/generations/$2.jsonl ] || python scripts/eval_generate.py --model $1 --tag $2 --template chatml \
    || echo "FAILED gen $2"
done
echo CONFIRM_DONE
