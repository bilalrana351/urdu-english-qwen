# Follow-up experiments (phase 2)

This file reports the experiments run after the released model (`sft_cpt_u70`,
[bilalrana351/qwen2.5-0.5b-urdu-english](https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english))
was finished. The released model, its evaluation and everything in `results/summary.md` and the
report body are unchanged; phase 2 adds a pipeline audit, reference benchmarks, weight merges, a
translation-augmented SFT run, a decoding grid and one combined model, published separately as
[bilalrana351/qwen2.5-0.5b-urdu-english-enhanced](https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english-enhanced).

Every number below comes from the files in `results/` and was computed by
`scripts/make_enhancement_tables.py`, which writes `results/enhancements_tables.md` (all tables,
copied in full at the end of this file), `results/enhancements_tables.json` and the figure.

## Summary

- **Audit: no bug.** The inference prompt is token-identical to the training prompt on all
  55,145 training rows, the loss covers exactly the assistant tokens, and no row is longer than
  1,024 tokens.
- **Translation pairs help translation and cost English comprehension.** Replacing 10,000
  general SFT rows with English–Urdu parallel pairs (`sft_tr_cpt_u70`) raises FLORES chrF++ by
  +2.8 (en→ur) and +2.4 (ur→en) on the main subset, but English Belebele accuracy falls by 5.1
  points (95% CI [−8.1, −1.9]).
- **Adding half the chat vector repairs most of the English loss.** `tr_cv_noemb_a0.5`
  (= `sft_tr_cpt_u70` + 0.5 × (Instruct − base), embeddings kept) is 4.1 points better than
  `sft_tr_cpt_u70` on English Belebele (p = 0.001) and 1.0 point below the released model, which
  is within noise (CI [−3.7, +1.8], p = 0.49). It keeps the translation gain: +2.6 / +2.1 chrF++
  on the main subset and +2.8 / +1.8 on held-out items. Summarisation and QA do not change
  measurably on the held-out items. This is the "enhanced" model.
- **Beam search (4 beams) is the largest single gain for translation.** On held-out items it adds
  +4.0 / +2.6 chrF++ to the released model and +4.2 / +2.3 to the enhanced one, and +2.0 / +2.1
  ROUGE-L on XL-Sum (+1.4 / +1.6 on the main subset). It tends to lower UQA exact match (−3.6, p = 0.012 on the main subset;
  −3.0, p = 0.054 and −2.8, p = 0.061 on held-out items). Enhanced model with beam search against
  the released model with greedy decoding, on held-out items: **+7.0 / +4.1 chrF++**, +1.5
  ROUGE-L, UQA unchanged.
- **The 60-prompt judge sees no difference.** The enhanced model scores 2.68 overall, exactly
  the released model's 2.68 (Δ = +0.00, CI [−0.32, +0.32]); translation prompts trend up
  (+0.25, p = 0.56). The enhanced model's factual knowledge is not better: asked for the capital of
  Pakistan, it answers Lahore (judged with greedy decoding), where the released model answers
  Islamabad.
- **What did not work.** The chat vector added to the CPT model without SFT gives no usable
  assistant (ur→en chrF++ 0.3–2.1). Interpolating the released model toward Qwen2.5-0.5B-Instruct
  trades Urdu generation for English comprehension. Repetition penalty 1.2 and
  no-repeat-3-gram hurt every generation task. The chat vector alone on the released model
  helps the multiple-choice and UQA exact-match scores a little but changes no generation
  metric and no judge score.
- **The phase-1 Q2 conclusion holds on the benchmarks; Q1 now leans toward more Urdu.** Every
  CPT→SFT model beats direct SFT on FLORES (both directions), XL-Sum and (except 80%) Urdu
  Belebele. Among the shares, `sft_cpt_u100` is as good as or better than the released 70% on every
  benchmark, including English Belebele (44.0 vs 43.3, not significant), although its English
  perplexity is the worst.

## 0. Pipeline audit

`scripts/audit_sft_pipeline.py` (tokenizer only, no model) checked three things on the SFT data;
results in `results/audit/sft_pipeline.json`:

| check | train (55,145 rows) | val (1,000 rows) |
|---|---|---|
| `eval_generate.py --template chatml` prompt identical to the training prefix | 55,145 / 55,145 | 1,000 / 1,000 |
| `demo/app.py` prompt (model's own template) identical, per assistant turn | 55,767 / 55,767 turns | 1,012 / 1,012 turns |
| loss-mask failures (one contiguous run per assistant turn, ending in `<|im_end|>`) | 0 | 0 |
| trained / total tokens | 5,974,391 / 15,130,379 | 105,877 / 267,140 |
| rows longer than 1,024 tokens | 0 | 0 |

The chat templates shipped on the Hub with the released model and with the five SFT ablations
render exactly our ChatML (402 samples each, no system prompt inserted, token ids equal to the
base tokenizer's). No bug was found, so none of the phase-1 results needs a correction.

## 1. Reference benchmarks

`scripts/eval_benchmarks.py` scores a model on public test sets that never enter our training data
(the SFT build used only the XL-Sum train files and the UQA train split; FLORES and Belebele are
not used in training at all):

| task | data | n (main subset) | metric |
|---|---|---|---|
| `flores_en_ur`, `flores_ur_en` | FLORES-200 devtest (`mteb/flores`) | 500 sentences, same in both directions | corpus chrF++ |
| `xlsum_ur` | XL-Sum Urdu test | 300 articles | ROUGE-L F1 on whitespace tokens, corpus chrF |
| `uqa` | UQA validation (SQuAD 2.0 dev in Urdu), answerable only | 500 | SQuAD token F1, exact match |
| `belebele_ur`, `belebele_en` | Belebele `urd_Arab` / `eng_Latn` test | 900 each | accuracy from the A–D option-label logits (chance 25%) |

Prompts are worded like the SFT prompts of the same task. Our models and `base` get our ChatML
template; `instruct` gets its own template. Default decoding is the project's: greedy, repetition
penalty 1.1 (`greedy_rp1.1`). Subsets are drawn with a fixed seed (1234). Values come with 95%
bootstrap CIs over items; two runs are compared with a paired bootstrap over the shared items
(`scripts/benchmarks_compare.py`; corpus chrF++ recomputed on every resample).

**Held-out items.** All settings were chosen on the main subset. To check them, the chosen runs
were repeated with `--holdout` on items the main subset does not use: 500 of the other 512 FLORES
devtest sentences, and a second seeded draw of 300 XL-Sum and 500 UQA items. Belebele has no
held-out part, because all 900 items are in the main set.

## 2. Weight merges (no training)

`scripts/merge_weights.py` combines checkpoints tensor by tensor in float32 and saves bf16.
Tags (all evaluated on the main subset with greedy decoding):

| tag | formula | idea |
|---|---|---|
| `wise_instruct_a{0.1,0.2,0.3,0.5}` | (1−α)·released + α·Instruct | pull the released model toward Qwen2.5-0.5B-Instruct |
| `cv_sft_a{0.25,0.5,1.0}` | released + α·(Instruct − base) | add the "chat vector" of the official instruct tuning |
| `cv_sft_noemb_a0.5` | as above, embedding matrix left unchanged | keep our Urdu-adapted embeddings |
| `cv_cpt_a{0.5,1.0}`, `cv_cpt_noemb_a1.0` | `cpt_u70` + α·(Instruct − base) | a chat model without our SFT |
| `wise_cpt_a0.2` | 0.8·released + 0.2·`cpt_u70` | pull back toward the CPT parent |
| `soup_sft_u70_base` | mean of released and `sft_base` | model soup |
| `soup_sft_u50_70_80_90` | mean of the four CPT→SFT models | model soup |

Results (main subset; full table at the end, paired differences in table 2):

- **Toward Instruct** (`wise_instruct_*`): English Belebele rises steadily with α (43.3 → 46.8,
  47.9, 50.2, 53.6) while en→ur chrF++ falls (27.3 → 26.8, 26.1, 24.9, 21.0). At α = 0.3 the
  English gain is +6.9 (CI [+4.7, +9.1]) for −2.4 en→ur chrF++; at α = 0.5 XL-Sum ROUGE-L
  (−4.2) and UQA (−4.6 F1) also fall. It is a trade, not an improvement.
- **Chat vector on the released model**: with embeddings kept (`cv_sft_noemb_a0.5`), English
  Belebele +2.3 (p = 0.009), UQA exact match +3.0 (p = 0.011), Urdu Belebele +2.7 (p = 0.050),
  and no change on FLORES or XL-Sum. Changing the embeddings too (`cv_sft_a0.5`) gives the same
  English gain but lowers UQA (−3.7 F1, p = 0.005); at α = 1.0 UQA exact match drops to 21.6. On
  held-out items `cv_sft_noemb_a0.5` is level with the released model on every generation metric
  except +0.8 XL-Sum chrF (p = 0.023), and its judge score is 2.57 (Δ −0.12, p = 0.37).
- **Chat vector on the CPT model without SFT** (`cv_cpt_*`): not a usable assistant. ur→en
  chrF++ is 0.3–2.1 against 35.9 for the released model (outputs are not English translations),
  en→ur 12.7–16.4, UQA F1 6.7–9.3, although English Belebele is high (47.2–50.9). The official
  chat vector does not transfer to a model whose weights CPT has moved this far; our SFT stays
  necessary.
- **Toward the CPT parent** (`wise_cpt_a0.2`): English Belebele 46.4, but UQA exact match 22.0
  (released 31.6). **Soups**: the four-share soup is level or slightly up everywhere (ur→en
  +1.3, p < 0.001; nothing else significant); averaging with `sft_base` loses 1.2 ur→en chrF++.

## 3. Translation-augmented SFT (`sft_tr_cpt_u70`)

`scripts/data/05_build_sft_translation_variant.py` keeps the SFT set at 55,145 rows and the
validation set unchanged, and replaces 10,000 non-translation rows (sampled in proportion to their
buckets, seeded) with 10,000 English–Urdu parallel pairs, 5,000 in each direction, formatted like
the existing translation rows. Translation rows go from 7,170 to 17,170; the share of rows with an
Urdu response goes from 54.5% to 53.6%. Statistics in `results/sft_tr_stats.json`.

| source | licence | en→ur | ur→en |
|---|---|---|---|
| `google/smol` SmolSent + SmolDoc (professional translations) | CC BY 4.0 | 379 | 139 |
| Tatoeba (volunteer translations) | CC BY 2.0 FR | 729 | 266 |
| Global Voices (volunteer translations) | CC BY 3.0 | 962 | 352 |
| TED talk subtitles (volunteer translations) | CC BY-NC-ND 4.0 | 2,930 | 1,070 |
| OpenSubtitles (automatic alignment) | not stated | 0 | 1,500 |
| CCMatrix (web-mined) | not stated | 0 | 1,673 |

68.3% of the pairs are human translations; the two mined sources are used only in the ur→en
direction, so every Urdu answer the model learns to write is a human translation. Filters:
length bounds and ratio, the phase-1 text filters in both directions, a religious-text filter on
the mined sources, deduplication against each other and against the existing translation rows,
exclusion of FLORES dev/devtest and the 60 evaluation prompts (exact and near-duplicate), and
LaBSE cosine similarity ≥ 0.8 (9,013 candidates removed by LaBSE alone).

Training: the same CPT checkpoint (`cpt_u70`), recipe and seed as the released model
(`scripts/train_sft.py`, 2 epochs, 3,448 steps, 1,999 s on one RTX 5090; log in
`results/runs/sft_tr_cpt_u70/`). Final validation loss 1.306 against 1.296 for the released
model on the same validation set (which has fewer translation rows).

Result (main subset, against the released model): FLORES +2.8 [+2.2, +3.4] en→ur and +2.4
[+1.6, +3.1] ur→en; XL-Sum and UQA unchanged; Urdu Belebele unchanged (−0.3); **English Belebele
−5.1 [−8.1, −1.9]**. On held-out items the translation gain is smaller in the ur→en direction
(+2.4 and +1.3). The judge gives 2.77 (Δ +0.08, p = 0.67; translation +0.40, p = 0.28).

## 4. Decoding settings (released model, no training)

Generation tasks only (Belebele does not generate). Paired differences against greedy decoding
with repetition penalty 1.1, main subset:

| decoding | en→ur | ur→en | XL-Sum ROUGE-L | UQA F1 | UQA EM |
|---|---|---|---|---|---|
| greedy, repetition penalty 1.0 | +0.6* | +0.2 | +0.5 | +2.5* | +2.2 (p = 0.052) |
| greedy, repetition penalty 1.2 | −2.9* | −0.7* | −2.6* | −7.5* | −7.2* |
| greedy, no repeated 3-gram (rp 1.0) | −1.0* | −0.3 | −15.1* | −31.0* | −26.6* |
| beam 4, rp 1.1 | +3.5* | +1.6* | +1.4* | −1.5 | −3.6* |
| beam 4, rp 1.0 | +3.1 | +1.5 | +1.4 | −1.6 | −4.2 |
| MBR, 8 samples at T = 0.7 (translation only) | +0.8* | +1.1* | – | – | – |

\* p < 0.05 (paired bootstrap). The beam-4/rp-1.0 row is the difference of the two runs' values,
not a paired test. No-repeat-3-gram breaks Urdu summaries and answers, which legitimately repeat
3-grams of short, frequent Urdu words. Beam search helps the long outputs (translation,
summaries) and hurts exact-match short answers, probably because it prefers shorter or more
generic spans. Repetition penalty 1.0 is slightly better than the default 1.1; the default was
kept for every reported comparison so that the phase-1 numbers stay comparable.

## 5. The combined ("enhanced") model

`tr_cv_noemb_a0.5` = `sft_tr_cpt_u70` + 0.5 × (Qwen2.5-0.5B-Instruct − Qwen2.5-0.5B), with the
embedding matrix left as in `sft_tr_cpt_u70` (`results/merges/tr_cv_noemb_a0.5.json`: mean
relative weight change 2.2%, at most 5.2% for one tensor, 0 for the embeddings). α = 0.25 was
also tried and leaves English Belebele 3.7 points below the released model (p = 0.013), so 0.5 was
chosen. The choice was made on the main subset; the held-out runs were done after it.

| | FLORES en→ur | FLORES ur→en | XL-Sum ROUGE-L | UQA F1 | UQA EM | Belebele ur | Belebele en |
|---|---|---|---|---|---|---|---|
| released, greedy (main) | 27.3 | 35.9 | 25.0 | 45.6 | 31.6 | 33.1 | 43.3 |
| enhanced, greedy (main) | 30.0* | 38.1* | 25.5 | 47.5 | 34.2 | 34.6 | 42.3 |
| enhanced, beam 4 (main) | 33.9* | 40.5* | 27.1* | 49.6* | 32.8 | – | – |
| released, greedy (held-out) | 27.7 | 37.5 | 24.5 | 46.0 | 30.2 | – | – |
| released, beam 4 (held-out) | 31.7* | 40.1* | 26.5* | 44.6 | 27.2 | – | – |
| enhanced, greedy (held-out) | 30.5* | 39.2* | 23.9 | 45.5 | 30.8 | – | – |
| enhanced, beam 4 (held-out) | 34.7* | 41.5* | 26.0* | 45.3 | 28.0 | – | – |

\* p < 0.05 against the released model with greedy decoding on the same items (paired bootstrap).
The +4.0 UQA F1 of enhanced + beam on the main subset does not hold on held-out items (−0.7),
an example of why the held-out check was needed.

![FLORES chrF++ against English Belebele accuracy](figures/g_phase2_translation_vs_english.png)

*Figure: mean FLORES chrF++ of the two directions against English Belebele accuracy, main subset,
greedy decoding. Translation SFT moves up and to the left; adding the chat vector moves it back
right without losing height. Merges toward Instruct move right and down. 95% CIs are about
±0.5 chrF++ and ±3 accuracy points. The three chat-vector-on-CPT models (mean chrF++ 6.5–9.0)
are outside the plotted range.*

**Judge (60 prompts, greedy decoding, same judge and rubric as phase 1):**

| model | overall | Urdu answers | English answers | translation prompts | Δ vs released [95% CI], p |
|---|---|---|---|---|---|
| released `sft_cpt_u70` | 2.68 | 1.97 | 3.40 | 2.65 | – |
| `sft_tr_cpt_u70` | 2.77 | 2.13 | 3.40 | 3.05 | +0.08 [−0.22, +0.38], 0.67 |
| `cv_sft_noemb_a0.5` | 2.57 | 1.87 | 3.27 | 2.55 | −0.12 [−0.33, +0.08], 0.37 |
| enhanced `tr_cv_noemb_a0.5` | 2.68 | 2.13 | 3.23 | 2.90 | +0.00 [−0.32, +0.32], 1.00 |

The enhanced model wins 16, ties 31 and loses 13 prompts against the released model. Its QA
prompts score lower (−0.35, p = 0.37), and the capital-of-Pakistan answer changes from
Islamabad to Lahore (`sft_tr_cpt_u70` also says Lahore; `cv_sft_noemb_a0.5` says Riyadh).
None of these differences is significant; the judge can only detect differences of about
0.4 points.

**Use.** The enhanced model is the better choice for translation and the released model stays the
reference for everything reported in phase 1. Recommended decoding for translation and
summarisation: `num_beams=4` (repetition penalty 1.1); for short factual answers, greedy.

## 6. Q1 and Q2 on the benchmarks

**Q2 (CPT→SFT vs SFT only)** holds on the larger benchmark set. Against `sft_base`, every
CPT→SFT model is better on FLORES en→ur (+2.0 to +2.6 chrF++), FLORES ur→en (+4.8 to +6.0),
XL-Sum ROUGE-L (+1.6 to +2.6) and XL-Sum chrF (+1.0 to +1.7), all p < 0.05, and on Urdu
Belebele (+2.1 to +7.1; significant except at 80%). UQA does not differ except at 100% (+3.8 F1,
p = 0.026). English Belebele does not differ except at 90% (−4.3, p = 0.016). On held-out items,
the released model is ahead of `sft_base` by 2.4 / 5.0 chrF++, 1.9 ROUGE-L and 3.2 UQA F1.

**Q1 (Urdu share).** Against the released 70% model, no share is clearly better or worse; the
significant differences point in different directions (90%: +1.0 ur→en and +1.0 ROUGE-L but
−3.7 English Belebele; 80%: −3.2 Urdu Belebele). **The 100% model is as good as or better than
70% on every benchmark**: +1.2 ur→en chrF++ (p = 0.002), +3.5 UQA F1 (p = 0.025), and English
Belebele 44.0 against 43.3 (+0.7, p = 0.64), even though its English perplexity after SFT is the
worst (30.25 against 26.32). So the phase-1 perplexity trade-off does not show up in English
reading comprehension after SFT, at least not at the size Belebele can detect (CI ±3 points).
With one seed per share and no correction for multiple tests, the most we can say is that the
benchmarks give no reason to prefer 70% over 100%; the 70% choice rested on the brief's 20–30%
replay requirement, English perplexity and the judge, and is not changed.

Urdu Belebele is low for every fine-tuned or merged model (25.9–37.3%, chance 25%;
Qwen2.5-0.5B-Instruct 33.0%, base 22.7%), so
Urdu reading comprehension of multiple-choice questions is weak at this model size whatever the
training.

## 7. Limits and what was not done

- **Selection on the main subset.** α, the decoding and the merge recipe were chosen on the main
  subset; only the held-out runs are free of that selection, and they cover the generation tasks
  only (no held-out Belebele, so the English-Belebele recovery of the enhanced model rests on the
  same 900 items it was selected on).
- **One training seed.** The translation SFT run was trained once; seed variation is not
  measured.
- **Many comparisons, no correction.** Tables 2–4 hold more than 200 paired tests; a few p < 0.05
  results are expected by chance.
- **Small judge set.** 60 prompts detect only differences of about 0.4 points; the judge was not
  rerun with beam search.
- **No perplexity for the new models.** The perplexity block files were not rebuilt on the second
  GPU rental, so `sft_tr_cpt_u70` and the merges have no perplexity numbers.
- **Not attempted.** Teacher-written Urdu answers (rank 1 of the research shortlist) and DPO (rank
  5) were not tried; QE reranking and the oracle-passage diagnostic were not run.
- **Facts are not fixed.** No experiment here adds knowledge; the enhanced model makes the same
  kind of factual errors (and some new ones) as the released model.
- **Licences.** The parallel data adds TED subtitles (CC BY-NC-ND 4.0) and OpenSubtitles and
  CCMatrix pairs with no stated licence. The enhanced model stays under CC BY-NC-SA 4.0, for
  research and teaching only, like the released model.
- **Cost.** The second GPU rental (RTX 5090, about 3 hours) cost about US$1.35 (from the
  rental's billing, not recorded in this repository); the three judge runs cost an estimated
  US$0.41 (0.140 + 0.136 + 0.135 from the `.usage.json` files).

## 8. Reproduction

All commands from the repository root on the GPU machine, with phase-1 checkpoints in
`$C=/workspace/checkpoints/<tag>` (`base` and `instruct` saved there as plain copies of the Qwen
models) and merges written to `$M=/workspace/merged`.

```bash
# audit (tokenizer only)
python scripts/audit_sft_pipeline.py --data-dir /workspace/data/sft

# translation-augmented SFT set (needs /workspace/data/sft from 04_build_sft_dataset.py; LaBSE on the GPU)
python scripts/data/05_build_sft_translation_variant.py

# merges, the sft_tr training run and the decoding grid of the released model, all benchmarked
bash scripts/run_enhancements.sh

# the combined models (tr_cv_*), their extra decoding runs, the held-out confirmation runs
# (greedy and beam 4; Belebele is skipped automatically) and the 60-prompt generations
bash scripts/run_enhancements_confirm.sh

# 60-prompt generations and judge (the judge needs only the API key, no GPU)
for t in sft_tr_cpt_u70:$C/sft_tr_cpt_u70/final cv_sft_noemb_a0.5:$M/cv_sft_noemb_a0.5 \
         tr_cv_noemb_a0.5:$M/tr_cv_noemb_a0.5; do
  python scripts/eval_generate.py --model ${t#*:} --tag ${t%%:*} --template chatml
  python scripts/eval_judge.py --tag ${t%%:*}
done

# tables and figure (no GPU, about 45 s)
python scripts/make_enhancement_tables.py
```

`run_enhancements.sh` skips anything whose output exists, so it can be restarted. Merging takes a
few seconds per model; the SFT run 33 minutes; a full benchmark run of one model about one
minute with greedy decoding on the RTX 5090 (from `elapsed_s` in the result files).
`scripts/benchmarks_compare.py` gives any other comparison, for example
`python scripts/benchmarks_compare.py sft_cpt_u70 tr_cv_noemb_a0.5 --n-boot 2000` or, for held-out
items, with `--dir results/benchmarks_holdout`.

---

# All tables

The rest of this file is a copy of `results/enhancements_tables.md` as generated by
`scripts/make_enhancement_tables.py`.

Generated by `scripts/make_enhancement_tables.py` from `results/benchmarks/`, `results/benchmarks_holdout/` and `results/judge/`; do not edit by hand. Values: metric [95% bootstrap CI over items]. Paired cells: difference [95% CI] and p, from a paired bootstrap (2000 resamples, seed 0); * = p < 0.05. No multiple-comparison correction.

## Table 1. Main benchmark subset: all runs

FLORES-200 devtest 500 sentences per direction, XL-Sum Urdu test 300, UQA validation 500, Belebele 900 per language. Runs without a decoding suffix use greedy decoding with repetition penalty 1.1 (`greedy_rp1.1`). Released model in bold.

### Existing models (phase 1), default decoding

| run | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| base__greedy_rp1.1 | 1.8 [1.6, 2.1] | 4.1 [3.5, 4.7] | 13.6 [12.8, 14.5] | 24.0 [22.8, 25.2] | 8.7 [7.5, 9.9] | 0.0 [0.0, 0.0] | 22.7 [20.0, 25.6] | 41.4 [38.2, 44.7] |
| instruct__greedy_rp1.1 | 11.6 [11.3, 11.9] | 20.4 [19.9, 20.8] | 9.3 [8.2, 10.4] | 12.2 [10.6, 13.9] | 10.1 [8.9, 11.3] | 0.0 [0.0, 0.0] | 33.0 [30.1, 36.1] | 54.2 [50.9, 57.3] |
| sft_base__greedy_rp1.1 | 25.2 [24.6, 25.8] | 31.1 [30.3, 32.0] | 23.4 [22.3, 24.5] | 27.0 [26.1, 28.0] | 45.3 [41.4, 49.4] | 32.0 [28.0, 36.2] | 27.8 [24.8, 30.8] | 44.0 [40.7, 47.3] |
| sft_cpt_u50__greedy_rp1.1 | 27.2 [26.5, 27.9] | 36.0 [35.0, 36.9] | 25.2 [24.0, 26.3] | 28.3 [27.4, 29.2] | 46.1 [42.2, 50.1] | 31.0 [26.8, 35.2] | 31.1 [28.1, 34.1] | 43.1 [40.0, 46.3] |
| **sft_cpt_u70__greedy_rp1.1** | 27.3 [26.6, 28.0] | 35.9 [35.0, 36.8] | 25.0 [23.9, 26.3] | 28.3 [27.4, 29.3] | 45.6 [41.8, 49.3] | 31.6 [27.8, 35.8] | 33.1 [30.0, 36.1] | 43.3 [40.1, 46.7] |
| sft_cpt_u80__greedy_rp1.1 | 27.6 [27.0, 28.3] | 36.4 [35.5, 37.4] | 25.3 [24.1, 26.5] | 28.0 [27.1, 29.0] | 46.1 [42.2, 50.1] | 31.8 [27.8, 36.0] | 29.9 [27.0, 32.9] | 42.0 [38.7, 45.2] |
| sft_cpt_u90__greedy_rp1.1 | 27.4 [26.8, 28.1] | 36.9 [35.9, 37.9] | 26.0 [24.8, 27.3] | 28.7 [27.7, 29.7] | 45.9 [42.1, 50.0] | 32.0 [27.8, 36.2] | 32.7 [29.7, 35.7] | 39.7 [36.4, 42.9] |
| sft_cpt_u100__greedy_rp1.1 | 27.8 [27.1, 28.5] | 37.1 [36.2, 38.2] | 25.6 [24.4, 26.9] | 28.3 [27.3, 29.3] | 49.1 [45.0, 53.1] | 34.6 [30.6, 39.0] | 34.9 [31.7, 38.1] | 44.0 [40.7, 47.3] |

### Weight merges of existing checkpoints (no training)

| run | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| wise_instruct_a0.1__greedy_rp1.1 | 26.8 [26.1, 27.4] | 36.1 [35.2, 37.1] | 24.7 [23.5, 25.9] | 27.8 [26.8, 28.9] | 46.8 [42.8, 50.7] | 32.8 [29.0, 37.0] | 34.6 [31.4, 37.7] | 46.8 [43.4, 50.0] |
| wise_instruct_a0.2__greedy_rp1.1 | 26.1 [25.5, 26.7] | 36.1 [35.2, 37.1] | 23.9 [22.8, 25.0] | 27.3 [26.4, 28.2] | 47.7 [43.8, 51.7] | 33.8 [29.8, 37.8] | 35.4 [32.2, 38.7] | 47.9 [44.6, 51.1] |
| wise_instruct_a0.3__greedy_rp1.1 | 24.9 [24.3, 25.5] | 36.0 [35.1, 36.9] | 24.3 [23.1, 25.5] | 27.7 [26.7, 28.7] | 46.5 [42.8, 50.4] | 32.4 [28.4, 36.6] | 34.8 [31.7, 37.8] | 50.2 [46.9, 53.6] |
| wise_instruct_a0.5__greedy_rp1.1 | 21.0 [20.6, 21.5] | 33.5 [32.6, 34.5] | 20.8 [19.9, 21.8] | 27.8 [26.9, 28.7] | 41.0 [37.4, 44.6] | 26.2 [22.2, 30.0] | 35.6 [32.4, 38.8] | 53.6 [50.3, 56.8] |
| cv_sft_a0.25__greedy_rp1.1 | 27.0 [26.3, 27.7] | 36.2 [35.3, 37.1] | 25.0 [23.8, 26.2] | 28.0 [27.1, 29.0] | 45.2 [41.5, 49.2] | 34.0 [30.0, 38.2] | 34.1 [31.0, 37.2] | 44.3 [41.2, 47.6] |
| cv_sft_a0.5__greedy_rp1.1 | 27.2 [26.5, 27.9] | 35.9 [34.9, 36.8] | 25.2 [24.1, 26.3] | 28.3 [27.4, 29.3] | 41.9 [38.3, 45.8] | 28.2 [24.8, 32.0] | 35.4 [32.3, 38.6] | 45.8 [42.6, 49.0] |
| cv_sft_a1.0__greedy_rp1.1 | 26.9 [26.3, 27.6] | 35.2 [34.3, 36.2] | 24.9 [23.8, 26.1] | 27.1 [26.2, 28.1] | 37.7 [34.2, 41.4] | 21.6 [18.2, 25.4] | 37.3 [34.2, 40.4] | 44.8 [41.7, 48.1] |
| cv_sft_noemb_a0.5__greedy_rp1.1 | 27.4 [26.7, 28.1] | 36.1 [35.2, 37.1] | 24.6 [23.5, 25.8] | 28.5 [27.5, 29.5] | 47.4 [43.6, 51.5] | 34.6 [30.6, 38.8] | 35.8 [32.7, 38.8] | 45.7 [42.6, 48.9] |
| cv_cpt_a0.5__greedy_rp1.1 | 12.7 [12.1, 13.3] | 0.3 [0.2, 0.3] | 9.3 [8.4, 10.1] | 17.2 [16.0, 18.3] | 6.7 [5.8, 7.6] | 0.0 [0.0, 0.0] | 25.9 [23.0, 28.7] | 47.2 [44.0, 50.4] |
| cv_cpt_a1.0__greedy_rp1.1 | 16.4 [16.0, 16.8] | 1.6 [1.2, 2.0] | 12.7 [12.1, 13.4] | 21.4 [20.6, 22.1] | 9.3 [8.1, 10.4] | 0.0 [0.0, 0.0] | 31.8 [28.9, 34.9] | 50.2 [47.0, 53.6] |
| cv_cpt_noemb_a1.0__greedy_rp1.1 | 14.7 [14.2, 15.2] | 2.1 [1.5, 2.7] | 13.6 [12.9, 14.2] | 22.3 [21.5, 23.1] | 8.1 [7.2, 9.2] | 0.0 [0.0, 0.0] | 29.8 [26.8, 32.8] | 50.9 [47.7, 54.1] |
| wise_cpt_a0.2__greedy_rp1.1 | 26.4 [25.8, 27.0] | 36.3 [35.3, 37.2] | 24.5 [23.4, 25.8] | 28.6 [27.6, 29.6] | 40.6 [37.0, 44.0] | 22.0 [18.6, 25.6] | 33.1 [30.0, 36.1] | 46.4 [43.2, 49.8] |
| soup_sft_u70_base__greedy_rp1.1 | 26.5 [25.9, 27.1] | 34.7 [33.8, 35.7] | 24.3 [23.2, 25.5] | 28.1 [27.2, 29.0] | 44.6 [40.8, 48.5] | 29.8 [25.8, 33.8] | 33.9 [30.8, 37.0] | 45.8 [42.6, 49.0] |
| soup_sft_u50_70_80_90__greedy_rp1.1 | 27.7 [27.1, 28.4] | 37.2 [36.4, 38.2] | 25.7 [24.5, 27.0] | 28.5 [27.5, 29.5] | 46.9 [43.0, 51.0] | 32.4 [28.2, 36.4] | 33.4 [30.3, 36.6] | 45.0 [41.6, 48.2] |

### Translation-augmented SFT and its combination with the chat vector

| run | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| sft_tr_cpt_u70__greedy_rp1.1 | 30.1 [29.4, 30.8] | 38.3 [37.3, 39.3] | 25.9 [24.7, 27.1] | 27.8 [26.8, 28.8] | 47.4 [43.6, 51.2] | 31.6 [27.8, 35.6] | 32.8 [29.8, 35.8] | 38.2 [35.1, 41.4] |
| tr_cv_noemb_a0.25__greedy_rp1.1 | 30.0 [29.3, 30.7] | 38.0 [37.1, 39.0] | 25.7 [24.4, 26.9] | 28.0 [27.0, 29.0] | 47.4 [43.6, 51.1] | 33.8 [29.8, 37.8] | 34.0 [31.1, 37.0] | 39.7 [36.4, 42.9] |
| tr_cv_noemb_a0.5__greedy_rp1.1 | 30.0 [29.2, 30.7] | 38.1 [37.2, 39.0] | 25.5 [24.3, 26.7] | 27.8 [26.9, 28.7] | 47.5 [43.6, 51.3] | 34.2 [30.0, 38.4] | 34.6 [31.4, 37.4] | 42.3 [39.1, 45.8] |

### Other decoding settings (generation tasks only)

| run | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| sft_cpt_u70__greedy_rp1.0 | 28.0 [27.3, 28.7] | 36.1 [35.2, 37.0] | 25.6 [24.4, 26.7] | 28.4 [27.5, 29.4] | 48.1 [44.2, 52.1] | 33.8 [29.8, 38.0] | – | – |
| sft_cpt_u70__greedy_rp1.2 | 24.4 [23.8, 25.0] | 35.2 [34.3, 36.1] | 22.5 [21.5, 23.5] | 26.7 [25.7, 27.6] | 38.2 [34.6, 42.0] | 24.4 [20.8, 28.2] | – | – |
| sft_cpt_u70__greedy_ng3 | 26.4 [25.8, 27.0] | 35.6 [34.8, 36.5] | 10.0 [9.5, 10.4] | 19.5 [19.0, 20.0] | 14.6 [12.4, 17.0] | 5.0 [3.2, 7.0] | – | – |
| sft_cpt_u70__beam4_rp1.1 | 30.8 [30.1, 31.6] | 37.5 [36.6, 38.5] | 26.5 [25.1, 27.8] | 30.3 [29.2, 31.5] | 44.2 [40.5, 47.8] | 28.0 [24.2, 32.0] | – | – |
| sft_cpt_u70__beam4_rp1.0 | 30.4 [29.7, 31.3] | 37.4 [36.5, 38.5] | 26.4 [25.0, 27.8] | 30.4 [29.3, 31.6] | 44.0 [40.4, 47.6] | 27.4 [23.4, 31.4] | – | – |
| sft_cpt_u70__mbr8_t0.7 | 28.2 [27.5, 28.8] | 37.0 [36.1, 37.9] | – | – | – | – | – | – |
| sft_tr_cpt_u70__beam4_rp1.1 | 34.3 [33.4, 35.1] | 40.1 [39.1, 41.2] | 26.3 [24.9, 27.7] | 30.4 [29.3, 31.6] | 43.9 [40.3, 47.7] | 26.8 [23.0, 30.8] | – | – |
| tr_cv_noemb_a0.5__greedy_rp1.0 | 31.1 [30.4, 31.9] | 38.4 [37.5, 39.3] | 25.3 [24.1, 26.4] | 28.2 [27.2, 29.2] | 50.2 [46.0, 54.1] | 36.0 [32.0, 40.4] | – | – |
| tr_cv_noemb_a0.5__beam4_rp1.1 | 33.9 [33.1, 34.8] | 40.5 [39.6, 41.5] | 27.1 [25.7, 28.4] | 30.2 [29.1, 31.2] | 49.6 [45.8, 53.4] | 32.8 [28.8, 36.8] | – | – |

## Table 2. Main subset: paired differences

| run − baseline | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| sft_tr_cpt_u70__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +2.8 [+2.2, +3.4]* p<0.001 | +2.4 [+1.6, +3.1]* p<0.001 | +0.9 [-0.0, +1.8] p=0.052 | -0.6 [-1.3, +0.2] p=0.142 | +1.8 [-1.3, +4.8] p=0.273 | +0.0 [-3.8, +3.4] p=1.000 | -0.3 [-3.3, +2.7] p=0.845 | -5.1 [-8.1, -1.9]* p<0.001 |
| tr_cv_noemb_a0.5__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +2.6 [+2.0, +3.3]* p<0.001 | +2.1 [+1.4, +2.9]* p<0.001 | +0.5 [-0.5, +1.4] p=0.350 | -0.6 [-1.3, +0.2] p=0.152 | +1.9 [-1.3, +4.9] p=0.241 | +2.6 [-1.0, +6.0] p=0.149 | +1.4 [-1.9, +4.9] p=0.377 | -1.0 [-3.7, +1.8] p=0.489 |
| tr_cv_noemb_a0.25__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +2.7 [+2.1, +3.3]* p<0.001 | +2.1 [+1.3, +2.9]* p<0.001 | +0.7 [-0.2, +1.5] p=0.151 | -0.3 [-1.1, +0.4] p=0.366 | +1.8 [-1.4, +4.8] p=0.273 | +2.2 [-1.8, +5.8] p=0.253 | +0.9 [-2.2, +4.1] p=0.586 | -3.7 [-6.4, -0.7]* p=0.013 |
| cv_sft_noemb_a0.5__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +0.0 [-0.5, +0.6] p=0.874 | +0.2 [-0.4, +0.8] p=0.481 | -0.4 [-1.1, +0.3] p=0.274 | +0.2 [-0.5, +0.8] p=0.625 | +1.8 [-0.3, +3.9] p=0.088 | +3.0 [+0.8, +5.2]* p=0.011 | +2.7 [-0.1, +5.2]* p=0.050 | +2.3 [+0.6, +4.1]* p=0.009 |
| cv_sft_a0.5__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | -0.1 [-0.6, +0.4] p=0.680 | -0.1 [-0.7, +0.5] p=0.848 | +0.1 [-0.5, +0.8] p=0.708 | -0.0 [-0.7, +0.6] p=0.880 | -3.7 [-6.2, -1.2]* p=0.005 | -3.4 [-6.6, -0.2]* p=0.042 | +2.3 [-0.3, +5.1] p=0.098 | +2.4 [+0.6, +4.3]* p=0.007 |
| wise_instruct_a0.3__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | -2.4 [-3.0, -1.9]* p<0.001 | +0.1 [-0.6, +0.8] p=0.779 | -0.8 [-1.8, +0.4] p=0.173 | -0.6 [-1.5, +0.2] p=0.132 | +0.9 [-1.8, +3.7] p=0.505 | +0.8 [-2.2, +3.8] p=0.599 | +1.7 [-0.8, +4.1] p=0.175 | +6.9 [+4.7, +9.1]* p<0.001 |
| wise_instruct_a0.5__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | -6.3 [-7.0, -5.6]* p<0.001 | -2.4 [-3.2, -1.7]* p<0.001 | -4.2 [-5.4, -3.1]* p<0.001 | -0.5 [-1.6, +0.5] p=0.333 | -4.6 [-8.2, -1.1]* p=0.012 | -5.4 [-9.4, -1.6]* p=0.008 | +2.4 [-0.3, +5.2] p=0.086 | +10.2 [+7.2, +13.2]* p<0.001 |
| cv_cpt_noemb_a1.0__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | -12.6 [-13.5, -11.8]* p<0.001 | -33.8 [-34.9, -32.8]* p<0.001 | -11.5 [-12.7, -10.3]* p<0.001 | -6.1 [-7.2, -5.0]* p<0.001 | -37.5 [-41.3, -33.5]* p<0.001 | -31.6 [-35.8, -27.8]* p<0.001 | -3.3 [-6.9, +0.2] p=0.066 | +7.6 [+4.6, +10.6]* p<0.001 |
| soup_sft_u50_70_80_90__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +0.4 [-0.1, +0.9] p=0.124 | +1.3 [+0.7, +2.0]* p<0.001 | +0.7 [-0.1, +1.5] p=0.098 | +0.2 [-0.6, +0.8] p=0.681 | +1.3 [-1.2, +3.9] p=0.309 | +0.8 [-2.0, +3.6] p=0.565 | +0.3 [-2.0, +2.6] p=0.769 | +1.7 [-0.6, +3.9] p=0.150 |
| sft_cpt_u70__greedy_rp1.0 − sft_cpt_u70__greedy_rp1.1 | +0.6 [+0.1, +1.2]* p=0.032 | +0.2 [-0.2, +0.6] p=0.404 | +0.5 [-0.1, +1.2] p=0.107 | +0.1 [-0.5, +0.7] p=0.800 | +2.5 [+0.5, +4.6]* p=0.015 | +2.2 [+0.0, +4.4] p=0.052 | – | – |
| sft_cpt_u70__greedy_rp1.2 − sft_cpt_u70__greedy_rp1.1 | -2.9 [-3.5, -2.4]* p<0.001 | -0.7 [-1.1, -0.3]* p=0.002 | -2.6 [-3.5, -1.7]* p<0.001 | -1.7 [-2.5, -0.8]* p<0.001 | -7.5 [-9.9, -5.1]* p<0.001 | -7.2 [-9.8, -4.8]* p<0.001 | – | – |
| sft_cpt_u70__greedy_ng3 − sft_cpt_u70__greedy_rp1.1 | -1.0 [-1.5, -0.4]* p<0.001 | -0.3 [-0.7, +0.2] p=0.208 | -15.1 [-16.3, -13.9]* p<0.001 | -8.8 [-9.8, -7.9]* p<0.001 | -31.0 [-34.7, -27.2]* p<0.001 | -26.6 [-30.8, -22.8]* p<0.001 | – | – |
| sft_cpt_u70__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +3.5 [+2.9, +4.1]* p<0.001 | +1.6 [+0.9, +2.3]* p<0.001 | +1.4 [+0.4, +2.4]* p=0.005 | +2.0 [+1.1, +3.0]* p<0.001 | -1.5 [-4.5, +1.3] p=0.304 | -3.6 [-6.4, -0.8]* p=0.012 | – | – |
| sft_cpt_u70__mbr8_t0.7 − sft_cpt_u70__greedy_rp1.1 | +0.8 [+0.3, +1.4]* p=0.002 | +1.1 [+0.5, +1.7]* p<0.001 | – | – | – | – | – | – |
| tr_cv_noemb_a0.5__greedy_rp1.0 − sft_cpt_u70__greedy_rp1.1 | +3.8 [+3.1, +4.4]* p<0.001 | +2.5 [+1.7, +3.2]* p<0.001 | +0.3 [-0.7, +1.3] p=0.572 | -0.1 [-0.9, +0.7] p=0.719 | +4.5 [+1.2, +7.9]* p=0.010 | +4.4 [+0.6, +8.2]* p=0.022 | – | – |
| tr_cv_noemb_a0.5__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +6.6 [+5.9, +7.3]* p<0.001 | +4.6 [+3.8, +5.4]* p<0.001 | +2.0 [+1.1, +3.0]* p<0.001 | +1.9 [+1.0, +2.7]* p<0.001 | +4.0 [+0.9, +7.0]* p=0.014 | +1.2 [-2.4, +4.8] p=0.509 | – | – |
| tr_cv_noemb_a0.5__greedy_rp1.1 − sft_tr_cpt_u70__greedy_rp1.1 | -0.1 [-0.6, +0.3] p=0.637 | -0.2 [-0.8, +0.4] p=0.440 | -0.4 [-1.2, +0.3] p=0.271 | +0.0 [-0.6, +0.6] p=0.985 | +0.1 [-1.8, +2.0] p=0.897 | +2.6 [+0.6, +4.8]* p=0.015 | +1.8 [-0.6, +4.1] p=0.144 | +4.1 [+1.9, +6.6]* p=0.001 |
| tr_cv_noemb_a0.5__beam4_rp1.1 − tr_cv_noemb_a0.5__greedy_rp1.1 | +4.0 [+3.3, +4.6]* p<0.001 | +2.5 [+1.9, +3.1]* p<0.001 | +1.6 [+0.6, +2.6]* p=0.003 | +2.4 [+1.6, +3.2]* p<0.001 | +2.1 [-0.8, +4.9] p=0.155 | -1.4 [-4.2, +1.6] p=0.336 | – | – |

## Table 3. Q1 and Q2 on the benchmarks (main subset)

Q2: each CPT→SFT model minus SFT only (`sft_base`).

| run − baseline | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| sft_cpt_u50__greedy_rp1.1 − sft_base__greedy_rp1.1 | +2.0 [+1.4, +2.6]* p<0.001 | +4.8 [+4.0, +5.6]* p<0.001 | +1.8 [+0.8, +2.8]* p=0.002 | +1.3 [+0.4, +2.2]* p=0.003 | +0.8 [-2.8, +4.3] p=0.654 | -1.0 [-4.6, +2.4] p=0.571 | +3.3 [+0.4, +6.2]* p=0.025 | -0.9 [-3.8, +2.0] p=0.548 |
| sft_cpt_u70__greedy_rp1.1 − sft_base__greedy_rp1.1 | +2.2 [+1.6, +2.7]* p<0.001 | +4.8 [+4.0, +5.6]* p<0.001 | +1.6 [+0.7, +2.6]* p<0.001 | +1.3 [+0.4, +2.2]* p=0.004 | +0.3 [-3.1, +3.7] p=0.863 | -0.4 [-4.0, +3.2] p=0.833 | +5.3 [+2.2, +8.6]* p=0.002 | -0.7 [-3.6, +2.2] p=0.654 |
| sft_cpt_u80__greedy_rp1.1 − sft_base__greedy_rp1.1 | +2.5 [+1.9, +3.1]* p<0.001 | +5.3 [+4.5, +6.1]* p<0.001 | +1.9 [+0.9, +2.9]* p<0.001 | +1.0 [+0.2, +1.8]* p=0.022 | +0.8 [-2.5, +4.0] p=0.638 | -0.2 [-4.0, +3.2] p=0.906 | +2.1 [-0.9, +5.1] p=0.168 | -2.0 [-5.1, +1.2] p=0.218 |
| sft_cpt_u90__greedy_rp1.1 − sft_base__greedy_rp1.1 | +2.2 [+1.7, +2.8]* p<0.001 | +5.8 [+5.0, +6.6]* p<0.001 | +2.6 [+1.5, +3.8]* p<0.001 | +1.7 [+0.7, +2.6]* p<0.001 | +0.6 [-2.8, +4.1] p=0.728 | +0.0 [-3.6, +3.4] p=1.000 | +4.9 [+1.2, +8.4]* p=0.010 | -4.3 [-7.9, -0.8]* p=0.016 |
| sft_cpt_u100__greedy_rp1.1 − sft_base__greedy_rp1.1 | +2.6 [+2.0, +3.3]* p<0.001 | +6.0 [+5.2, +6.9]* p<0.001 | +2.2 [+1.1, +3.3]* p<0.001 | +1.2 [+0.4, +2.1]* p=0.008 | +3.8 [+0.5, +7.1]* p=0.026 | +2.6 [-0.8, +6.0] p=0.135 | +7.1 [+3.4, +10.8]* p<0.001 | +0.0 [-3.2, +3.1] p=1.000 |

Q1: each Urdu share minus the released 70% share.

| run − baseline | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| sft_cpt_u50__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | -0.1 [-0.7, +0.4] p=0.577 | +0.0 [-0.7, +0.8] p=0.896 | +0.2 [-0.7, +1.0] p=0.718 | -0.0 [-0.8, +0.7] p=0.933 | +0.5 [-2.4, +3.3] p=0.730 | -0.6 [-3.8, +2.4] p=0.703 | -2.0 [-4.8, +0.7] p=0.161 | -0.2 [-3.0, +2.6] p=0.877 |
| sft_cpt_u80__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +0.3 [-0.2, +0.9] p=0.291 | +0.5 [-0.2, +1.1] p=0.153 | +0.2 [-0.6, +1.0] p=0.596 | -0.3 [-1.0, +0.4] p=0.367 | +0.5 [-2.2, +3.2] p=0.724 | +0.2 [-3.0, +3.2] p=0.906 | -3.2 [-6.0, -0.4]* p=0.028 | -1.3 [-4.0, +1.2] p=0.350 |
| sft_cpt_u90__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +0.1 [-0.5, +0.7] p=0.811 | +1.0 [+0.2, +1.7]* p=0.007 | +1.0 [+0.1, +1.9]* p=0.033 | +0.3 [-0.3, +1.1] p=0.315 | +0.3 [-2.7, +3.1] p=0.830 | +0.4 [-2.6, +3.4] p=0.800 | -0.4 [-3.1, +2.2] p=0.729 | -3.7 [-6.6, -0.6]* p=0.017 |
| sft_cpt_u100__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +0.5 [-0.1, +1.1] p=0.126 | +1.2 [+0.5, +2.0]* p=0.002 | +0.6 [-0.4, +1.5] p=0.221 | -0.1 [-0.8, +0.7] p=0.843 | +3.5 [+0.5, +6.5]* p=0.025 | +3.0 [-0.4, +6.4] p=0.082 | +1.8 [-1.2, +4.9] p=0.251 | +0.7 [-2.1, +3.3] p=0.642 |

## Table 4. Held-out items

Items disjoint from the main subset (FLORES: 500 of the other 512 devtest sentences; XL-Sum and UQA: a second seeded draw from the items the main subset does not use). No setting was chosen on these. Belebele has no held-out part (all 900 items are in the main set).

| run | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| **sft_cpt_u70__greedy_rp1.1** | 27.7 [27.0, 28.4] | 37.5 [36.5, 38.5] | 24.5 [23.3, 25.6] | 27.5 [26.6, 28.4] | 46.0 [42.1, 49.9] | 30.2 [26.2, 34.2] | – | – |
| sft_cpt_u70__beam4_rp1.1 | 31.7 [30.9, 32.5] | 40.1 [39.0, 41.1] | 26.5 [25.2, 27.9] | 30.1 [29.0, 31.2] | 44.6 [40.9, 48.3] | 27.2 [23.4, 31.0] | – | – |
| sft_base__greedy_rp1.1 | 25.3 [24.7, 26.0] | 32.4 [31.5, 33.4] | 22.5 [21.4, 23.6] | 26.8 [25.9, 27.8] | 42.8 [38.9, 46.5] | 29.4 [25.2, 33.4] | – | – |
| sft_base__beam4_rp1.1 | 29.1 [28.3, 29.8] | 33.8 [32.8, 34.7] | 23.3 [22.1, 24.4] | 29.3 [28.3, 30.3] | 38.1 [34.6, 41.6] | 22.8 [19.2, 26.6] | – | – |
| cv_sft_noemb_a0.5__greedy_rp1.1 | 27.7 [27.1, 28.4] | 37.9 [36.9, 38.8] | 24.8 [23.7, 26.0] | 28.3 [27.3, 29.3] | 45.9 [42.0, 49.6] | 31.2 [27.2, 35.2] | – | – |
| cv_sft_noemb_a0.5__beam4_rp1.1 | 32.2 [31.5, 33.0] | 39.3 [38.3, 40.4] | 26.5 [25.2, 27.8] | 30.0 [28.9, 31.2] | 48.5 [44.8, 52.5] | 32.4 [28.0, 36.6] | – | – |
| sft_tr_cpt_u70__greedy_rp1.1 | 30.1 [29.4, 30.8] | 38.8 [37.8, 39.8] | 23.8 [22.7, 24.9] | 27.0 [26.1, 28.0] | 44.4 [40.6, 48.2] | 28.6 [24.6, 32.4] | – | – |
| sft_tr_cpt_u70__beam4_rp1.1 | 34.3 [33.4, 35.1] | 41.9 [40.8, 43.0] | 25.6 [24.4, 27.0] | 29.7 [28.7, 30.7] | 41.5 [37.9, 45.2] | 25.2 [21.6, 29.0] | – | – |
| tr_cv_noemb_a0.25__greedy_rp1.1 | 30.6 [29.8, 31.3] | 39.2 [38.2, 40.2] | 24.4 [23.3, 25.6] | 27.6 [26.6, 28.5] | 45.1 [41.3, 49.0] | 30.2 [26.2, 34.2] | – | – |
| tr_cv_noemb_a0.25__beam4_rp1.1 | 34.6 [33.7, 35.4] | 41.7 [40.6, 42.7] | 26.0 [24.8, 27.3] | 29.9 [28.7, 31.1] | 44.4 [40.8, 48.2] | 26.8 [23.0, 30.6] | – | – |
| tr_cv_noemb_a0.5__greedy_rp1.1 | 30.5 [29.8, 31.2] | 39.2 [38.2, 40.2] | 23.9 [22.8, 24.9] | 27.2 [26.2, 28.0] | 45.5 [41.7, 49.2] | 30.8 [26.8, 34.8] | – | – |
| tr_cv_noemb_a0.5__beam4_rp1.1 | 34.7 [33.9, 35.6] | 41.5 [40.5, 42.6] | 26.0 [24.7, 27.2] | 29.7 [28.6, 30.9] | 45.3 [41.8, 49.1] | 28.0 [24.2, 32.2] | – | – |

Paired differences on the held-out items:

| run − baseline | FLORES en→ur chrF++ | FLORES ur→en chrF++ | XL-Sum ROUGE-L | XL-Sum chrF | UQA F1 | UQA EM | Belebele ur acc. | Belebele en acc. |
|---|---|---|---|---|---|---|---|---|
| sft_cpt_u70__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +4.0 [+3.3, +4.5]* p<0.001 | +2.6 [+1.9, +3.3]* p<0.001 | +2.0 [+1.0, +3.1]* p<0.001 | +2.6 [+1.7, +3.5]* p<0.001 | -1.4 [-4.5, +1.4] p=0.333 | -3.0 [-6.2, +0.0] p=0.054 | – | – |
| sft_base__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | -2.4 [-3.0, -1.8]* p<0.001 | -5.0 [-5.9, -4.2]* p<0.001 | -1.9 [-3.0, -0.9]* p<0.001 | -0.7 [-1.5, +0.2] p=0.126 | -3.2 [-6.4, -0.2]* p=0.040 | -0.8 [-4.2, +2.4] p=0.626 | – | – |
| sft_base__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +1.3 [+0.7, +2.0]* p<0.001 | -3.7 [-4.5, -2.8]* p<0.001 | -1.2 [-2.4, -0.0]* p=0.047 | +1.8 [+0.9, +2.8]* p<0.001 | -7.9 [-11.6, -4.2]* p<0.001 | -7.4 [-11.4, -3.6]* p<0.001 | – | – |
| cv_sft_noemb_a0.5__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | -0.0 [-0.5, +0.5] p=0.956 | +0.4 [-0.2, +1.0] p=0.210 | +0.4 [-0.4, +1.2] p=0.359 | +0.8 [+0.1, +1.5]* p=0.023 | -0.2 [-2.3, +2.1] p=0.884 | +1.0 [-1.2, +3.4] p=0.408 | – | – |
| cv_sft_noemb_a0.5__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +4.5 [+3.9, +5.1]* p<0.001 | +1.9 [+1.2, +2.6]* p<0.001 | +2.1 [+1.0, +3.2]* p<0.001 | +2.5 [+1.6, +3.5]* p<0.001 | +2.5 [-0.2, +5.3] p=0.071 | +2.2 [-0.6, +5.0] p=0.130 | – | – |
| sft_tr_cpt_u70__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +2.4 [+1.8, +3.0]* p<0.001 | +1.3 [+0.5, +2.1]* p=0.002 | -0.6 [-1.8, +0.5] p=0.252 | -0.5 [-1.3, +0.4] p=0.281 | -1.6 [-4.7, +1.4] p=0.305 | -1.6 [-4.6, +1.4] p=0.281 | – | – |
| sft_tr_cpt_u70__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +6.5 [+5.8, +7.2]* p<0.001 | +4.4 [+3.6, +5.3]* p<0.001 | +1.2 [+0.1, +2.4]* p=0.040 | +2.2 [+1.3, +3.1]* p<0.001 | -4.5 [-8.1, -0.9]* p=0.014 | -5.0 [-8.8, -1.2]* p=0.009 | – | – |
| tr_cv_noemb_a0.25__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +2.8 [+2.3, +3.4]* p<0.001 | +1.7 [+0.9, +2.5]* p<0.001 | -0.0 [-1.1, +1.0] p=0.927 | +0.0 [-0.8, +0.9] p=0.913 | -0.9 [-4.1, +2.3] p=0.585 | +0.0 [-3.2, +3.2] p=1.000 | – | – |
| tr_cv_noemb_a0.25__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +6.8 [+6.1, +7.5]* p<0.001 | +4.2 [+3.3, +5.1]* p<0.001 | +1.5 [+0.4, +2.6]* p=0.009 | +2.4 [+1.4, +3.4]* p<0.001 | -1.6 [-5.1, +2.0] p=0.385 | -3.4 [-7.2, +0.4] p=0.075 | – | – |
| tr_cv_noemb_a0.5__greedy_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +2.8 [+2.1, +3.3]* p<0.001 | +1.8 [+1.0, +2.6]* p<0.001 | -0.6 [-1.6, +0.4] p=0.240 | -0.3 [-1.1, +0.5] p=0.425 | -0.5 [-3.8, +2.9] p=0.764 | +0.6 [-2.6, +4.2] p=0.719 | – | – |
| tr_cv_noemb_a0.5__beam4_rp1.1 − sft_cpt_u70__greedy_rp1.1 | +7.0 [+6.2, +7.6]* p<0.001 | +4.1 [+3.2, +4.9]* p<0.001 | +1.5 [+0.4, +2.6]* p=0.010 | +2.2 [+1.3, +3.3]* p<0.001 | -0.7 [-4.1, +2.9] p=0.693 | -2.2 [-5.6, +1.6] p=0.243 | – | – |
| tr_cv_noemb_a0.5__beam4_rp1.1 − sft_cpt_u70__beam4_rp1.1 | +3.0 [+2.4, +3.7]* p<0.001 | +1.5 [+0.7, +2.3]* p<0.001 | -0.5 [-1.4, +0.5] p=0.282 | -0.3 [-1.1, +0.5] p=0.404 | +0.7 [-2.3, +4.0] p=0.640 | +0.8 [-2.6, +4.2] p=0.646 | – | – |
| tr_cv_noemb_a0.5__greedy_rp1.1 − sft_tr_cpt_u70__greedy_rp1.1 | +0.4 [-0.2, +0.9] p=0.194 | +0.4 [-0.3, +1.1] p=0.180 | +0.0 [-0.8, +0.8] p=0.900 | +0.1 [-0.5, +0.8] p=0.712 | +1.1 [-0.8, +3.2] p=0.295 | +2.2 [+0.2, +4.6] p=0.053 | – | – |
| tr_cv_noemb_a0.5__beam4_rp1.1 − tr_cv_noemb_a0.5__greedy_rp1.1 | +4.2 [+3.6, +4.9]* p<0.001 | +2.3 [+1.6, +2.9]* p<0.001 | +2.1 [+1.1, +3.1]* p<0.001 | +2.6 [+1.7, +3.5]* p<0.001 | -0.1 [-2.9, +2.5] p=0.916 | -2.8 [-5.8, +0.0] p=0.061 | – | – |

## Table 5. LLM judge on the 60 evaluation prompts

Same judge, rubric and greedy decoding (repetition penalty 1.1) as phase 1; Δ is a paired difference over prompts, p a sign-flip permutation test (as in `results/summary.md`).

### Judge: overall score (1–5), mean [95% CI over prompts]

| model | all (60) | Urdu answers (30) | English answers (30) | QA (20) | summarisation (20) | translation (20) | correct language (judge) |
|---|---|---|---|---|---|---|---|
| sft_cpt_u70 | 2.68 [2.30, 3.07] | 1.97 [1.50, 2.47] | 3.40 [2.90, 3.87] | 3.10 [2.30, 3.90] | 2.30 [1.90, 2.75] | 2.65 [2.00, 3.35] | 60/60 |
| sft_tr_cpt_u70 | 2.77 [2.40, 3.13] | 2.13 [1.70, 2.63] | 3.40 [2.93, 3.87] | 3.00 [2.25, 3.80] | 2.25 [1.85, 2.70] | 3.05 [2.45, 3.70] | 60/60 |
| cv_sft_noemb_a0.5 | 2.57 [2.22, 2.93] | 1.87 [1.47, 2.30] | 3.27 [2.80, 3.73] | 2.90 [2.15, 3.70] | 2.25 [1.90, 2.65] | 2.55 [1.90, 3.20] | 60/60 |
| tr_cv_noemb_a0.5 | 2.68 [2.32, 3.07] | 2.13 [1.67, 2.63] | 3.23 [2.73, 3.73] | 2.75 [1.95, 3.60] | 2.40 [2.00, 2.80] | 2.90 [2.25, 3.55] | 60/60 |
| sft_base | 2.32 [1.97, 2.68] | 1.57 [1.23, 1.97] | 3.07 [2.60, 3.53] | 2.65 [1.90, 3.40] | 2.10 [1.70, 2.50] | 2.20 [1.60, 2.85] | 60/60 |

### Judge: paired difference in overall score vs `sft_cpt_u70` (released)

| model − sft_cpt_u70 | subset | n | Δ [95% CI] | p | wins/ties/losses |
|---|---|---|---|---|---|
| sft_tr_cpt_u70 | all | 60 | +0.08 [-0.22, +0.38] | 0.672 | 13/36/11 |
| sft_tr_cpt_u70 | Urdu answers | 30 | +0.17 [-0.27, +0.60] | 0.573 | 8/18/4 |
| sft_tr_cpt_u70 | English answers | 30 | +0.00 [-0.40, +0.40] | 1.000 | 5/18/7 |
| sft_tr_cpt_u70 | QA | 20 | -0.10 [-0.70, +0.50] | 0.878 | 3/13/4 |
| sft_tr_cpt_u70 | Summarization | 20 | -0.05 [-0.35, +0.30] | 1.000 | 3/12/5 |
| sft_tr_cpt_u70 | Translation | 20 | +0.40 [-0.15, +1.00] | 0.275 | 7/11/2 |
| cv_sft_noemb_a0.5 | all | 60 | -0.12 [-0.33, +0.08] | 0.367 | 7/43/10 |
| cv_sft_noemb_a0.5 | Urdu answers | 30 | -0.10 [-0.47, +0.17] | 0.777 | 4/22/4 |
| cv_sft_noemb_a0.5 | English answers | 30 | -0.13 [-0.40, +0.13] | 0.490 | 3/21/6 |
| cv_sft_noemb_a0.5 | QA | 20 | -0.20 [-0.75, +0.25] | 0.626 | 2/15/3 |
| cv_sft_noemb_a0.5 | Summarization | 20 | -0.05 [-0.40, +0.30] | 1.000 | 5/10/5 |
| cv_sft_noemb_a0.5 | Translation | 20 | -0.10 [-0.25, +0.00] | 0.502 | 0/18/2 |
| tr_cv_noemb_a0.5 | all | 60 | +0.00 [-0.32, +0.32] | 1.000 | 16/31/13 |
| tr_cv_noemb_a0.5 | Urdu answers | 30 | +0.17 [-0.27, +0.60] | 0.569 | 10/15/5 |
| tr_cv_noemb_a0.5 | English answers | 30 | -0.17 [-0.63, +0.27] | 0.585 | 6/16/8 |
| tr_cv_noemb_a0.5 | QA | 20 | -0.35 [-1.00, +0.20] | 0.374 | 2/14/4 |
| tr_cv_noemb_a0.5 | Summarization | 20 | +0.10 [-0.25, +0.45] | 0.780 | 7/8/5 |
| tr_cv_noemb_a0.5 | Translation | 20 | +0.25 [-0.40, +0.90] | 0.558 | 7/9/4 |
| sft_base | all | 60 | -0.37 [-0.65, -0.10] | 0.013 | 7/35/18 |
| sft_base | Urdu answers | 30 | -0.40 [-0.77, -0.10] | 0.039 | 2/19/9 |
| sft_base | English answers | 30 | -0.33 [-0.77, +0.07] | 0.184 | 5/16/9 |
| sft_base | QA | 20 | -0.45 [-1.10, +0.10] | 0.251 | 1/15/4 |
| sft_base | Summarization | 20 | -0.20 [-0.55, +0.15] | 0.432 | 4/9/7 |
| sft_base | Translation | 20 | -0.45 [-0.85, -0.05] | 0.076 | 2/11/7 |

Figure `results/figures/g_phase2_translation_vs_english.png`: models with mean FLORES chrF++ below 20 are left out of the plot: cv_cpt_a0.5 (6.5), cv_cpt_a1.0 (9.0), cv_cpt_noemb_a1.0 (8.4).
