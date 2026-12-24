# Bilingual Urdu–English Qwen2.5-0.5B: continual pre-training and instruction tuning.

CS 417 Large Language Models (NUST SEECS), semester group project. We adapt the base model
`Qwen/Qwen2.5-0.5B` into a bilingual Urdu–English instruction-following assistant in two stages:
continual pre-training (CPT) on our Assignment-1 Urdu corpus mixed with an English replay buffer
from FineWeb, then supervised fine-tuning (SFT) on a bilingual ChatML instruction set. CPT with
70% Urdu and 30% English lowers Urdu validation perplexity from 15.32 (base) to 4.46 while English
validation perplexity moves only from 21.08 to 21.65. After SFT, the final model (`sft_cpt_u70`)
gets a mean LLM-judge score of 2.68 out of 5 on 60 bilingual prompts, against 2.32 for direct SFT
of the base model (paired difference +0.37, p = 0.013), 1.65 for `Qwen2.5-0.5B-Instruct` and 1.35
for the base model, and it answers every prompt in the expected language. We ran CPT at Urdu shares
of 50, 70, 80, 90 and 100%. Perplexity separates them clearly; the judge scores do not, and none of
the other shares differs significantly from the 80% reference share.

## Links

| what | where |
|---|---|
| Final model (`sft_cpt_u70`) | https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english |
| Its CPT checkpoint (`cpt_u70`) | https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-cpt |
| All other checkpoints (one subfolder per tag) | https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english-ablations |
| Live demo | **[Hosted Space](https://huggingface.co/spaces/bilalrana351/urdu-english-qwen-demo)** (opens in the browser, free shared GPU); also [`demo/app.py`](demo/app.py) (Gradio, run locally) and [`demo/colab_demo.ipynb`](demo/colab_demo.ipynb), see [Demo](#6-demo) |
| Technical report | [`report/report.pdf`](report/report.pdf) (source `report/report.tex`) |
| All result tables | [`results/summary.md`](results/summary.md) (machine-readable: [`results/summary.json`](results/summary.json)) |
| Follow-up (phase 2) model, better at translation | https://huggingface.co/bilalrana351/qwen2.5-0.5b-urdu-english-enhanced, see [Follow-up experiments](#follow-up-experiments-phase-2) |
| Follow-up write-up | [`results/enhancements.md`](results/enhancements.md) |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("bilalrana351/qwen2.5-0.5b-urdu-english")
model = AutoModelForCausalLM.from_pretrained("bilalrana351/qwen2.5-0.5b-urdu-english")
inputs = tok.apply_chat_template([{"role": "user", "content": "پاکستان کا دارالحکومت کون سا شہر ہے؟"}],
                                 add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=128, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

An ablation checkpoint loads with `subfolder=`, for example
`AutoModelForCausalLM.from_pretrained("bilalrana351/qwen2.5-0.5b-urdu-english-ablations", subfolder="sft_base")`.

## Results

Model tags: `base` is `Qwen/Qwen2.5-0.5B`, `instruct` is `Qwen/Qwen2.5-0.5B-Instruct`, `cpt_uNN` is
CPT with NN% Urdu tokens, `sft_base` is SFT applied directly to the base model, and `sft_cpt_uNN`
is the same SFT applied to `cpt_uNN`. All CPT runs use the same budget of 102.4 M tokens; all SFT
runs use the same data and settings.

Perplexity is token-level, on held-out data (about 2 M Urdu tokens, 1 M English tokens). The judge
(Claude, `claude-sonnet-5-5`) scores each response from 1 to 5; "Urdu resp." and "English resp."
are the 30 prompts whose expected answer is in that language. Language consistency is an automatic
check that at least 60% of a response's letters are in the expected script. Brackets are 95%
bootstrap confidence intervals over prompts.

| model | Urdu val ppl | English val ppl | judge overall | judge, Urdu resp. | judge, English resp. | correct language |
|---|---|---|---|---|---|---|
| `base` | 15.32 | 21.08 | 1.35 [1.17, 1.57] | 1.00 [1.00, 1.00] | 1.70 [1.37, 2.07] | 63% (38/60) |
| `instruct` | 16.34 | 22.45 | 1.65 [1.38, 1.93] | 1.03 [1.00, 1.10] | 2.27 [1.83, 2.73] | 85% (51/60) |
| `sft_base` | 8.79 | 26.86 | 2.32 [1.97, 2.68] | 1.57 [1.23, 1.97] | 3.07 [2.60, 3.53] | 100% (60/60) |
| `sft_cpt_u50` | 5.71 | 25.73 | 2.37 [2.02, 2.73] | 1.80 [1.37, 2.30] | 2.93 [2.47, 3.43] | 100% (60/60) |
| **`sft_cpt_u70`** (final) | 5.40 | 26.32 | **2.68** [2.30, 3.07] | 1.97 [1.50, 2.47] | 3.40 [2.90, 3.87] | 100% (60/60) |
| `sft_cpt_u80` | 5.27 | 26.75 | 2.52 [2.15, 2.90] | 2.00 [1.50, 2.53] | 3.03 [2.57, 3.53] | 100% (60/60) |
| `sft_cpt_u90` | 5.16 | 27.58 | 2.65 [2.30, 3.00] | 2.10 [1.63, 2.60] | 3.20 [2.77, 3.63] | 100% (60/60) |
| `sft_cpt_u100` | 5.04 | 30.25 | 2.47 [2.13, 2.80] | 1.97 [1.57, 2.40] | 2.97 [2.57, 3.40] | 100% (60/60) |

Perplexity of the CPT checkpoints themselves (before SFT):

| CPT run | Urdu share | Urdu val ppl | Urdu test ppl | English val ppl |
|---|---|---|---|---|
| `base` (no CPT) | – | 15.32 | 15.91 | 21.08 |
| `cpt_u50` | 50% | 4.65 | 4.62 | 21.06 |
| `cpt_u70` | 70% | 4.46 | 4.42 | 21.65 |
| `cpt_u80` | 80% | 4.38 | 4.33 | 22.12 |
| `cpt_u90` | 90% | 4.32 | 4.27 | 22.93 |
| `cpt_u100` | 100% | 4.24 | 4.18 | 48.26 |

**Q1. Does a higher Urdu share in CPT improve Urdu at the expense of English?** In perplexity, yes:
with the token budget fixed, Urdu validation perplexity falls steadily from 4.65 (50%) to 4.24
(100%). English validation perplexity stays at the base model's level at 50% (21.06 against 21.08),
rises slowly to 22.93 at 90% and jumps to 48.26 when the English replay is removed entirely. After
SFT, the judge does not show this trade-off: no share differs significantly from the 80% share on
Urdu or English responses (all p > 0.05; the largest differences are +0.37 for 70% on English
responses, p = 0.081, and −0.20 for 50% on Urdu responses, p = 0.366).

**Q2. Does CPT followed by SFT beat direct SFT of the base model?** Yes on Urdu for most shares, not
measurably on English. All five CPT→SFT models score higher than `sft_base` on Urdu responses
(+0.23 to +0.53), significantly for 70%, 90% and 100% (p = 0.039, 0.008, 0.015) but not for 50%
(p = 0.219) or 80% (p = 0.072). Over all 60 prompts the gain is significant for 70% (+0.37,
p = 0.013) and 90% (+0.33, p = 0.028); at 50% it is +0.05 (p = 0.776). On English responses no
CPT→SFT model differs significantly from `sft_base`. CPT also leaves the SFT model with a much lower
Urdu perplexity (5.04 to 5.71 against 8.79).

Every fine-tuned model scores significantly higher than `Qwen2.5-0.5B-Instruct` overall (p < 0.001),
mostly on QA and translation; on summarization none of them differs significantly from Instruct.

![Q1: Urdu and English perplexity after CPT as a function of the Urdu share](results/figures/b_q1_ppl_vs_urdu_share.png)

![Q1: judge overall score of the CPT→SFT models by Urdu share and response language](results/figures/f_q1_judge_vs_urdu_share.png)

![Q2: direct SFT vs CPT→SFT (70% Urdu), every judge criterion, by response language](results/figures/e_q2_sft_vs_cpt_sft.png)

[`results/summary.md`](results/summary.md) has the full tables: every judge criterion, scores by
task and by prompt category, all paired comparisons with p-values and win/tie/loss counts,
language consistency, translation chrF and the training-run summary. The other figures (CPT and
SFT loss curves, judge scores by language and by task for every model) are in
[`results/figures/`](results/figures/).

## Follow-up experiments (phase 2)

After the release we ran a second, cheaper round of experiments (one more GPU rental, about
3 hours on an RTX 5090). The released model and every number above are unchanged; the full
write-up, with all tables, confidence intervals and commands, is in
[`results/enhancements.md`](results/enhancements.md).

- **Audit.** The inference prompt matches the training prompt token for token on all 55,145
  SFT rows, the loss covers exactly the assistant tokens and no row exceeds 1,024 tokens: no bug.
- **Reference benchmarks** (`scripts/eval_benchmarks.py`): FLORES-200 devtest en→ur and ur→en
  (500 sentences, chrF++), XL-Sum Urdu test (300, ROUGE-L), UQA validation (500, F1 / exact
  match) and Belebele Urdu and English (900 each, accuracy), none of them in the training data,
  plus held-out items for confirming any setting chosen on the main subset.
- **Weight merges without training** (`scripts/merge_weights.py`): interpolation toward
  Qwen2.5-0.5B-Instruct, the Instruct "chat vector" (Instruct − base) added to our models, and
  model soups.
- **Translation-augmented SFT** (`scripts/data/05_build_sft_translation_variant.py`): the same
  CPT checkpoint and SFT recipe, with 10,000 general rows replaced by filtered English–Urdu
  parallel pairs (68% human translations).
- **Decoding settings** for the released model: repetition penalty, n-gram blocking, beam search
  and MBR.

Main results (paired bootstrap against the released model with greedy decoding; * p < 0.05):

| model, decoding | FLORES en→ur | FLORES ur→en | XL-Sum ROUGE-L | UQA F1 | Belebele en | judge (60 prompts) |
|---|---|---|---|---|---|---|
| released `sft_cpt_u70`, greedy | 27.3 | 35.9 | 25.0 | 45.6 | 43.3 | 2.68 |
| translation SFT `sft_tr_cpt_u70`, greedy | 30.1* | 38.3* | 25.9 | 47.4 | 38.2* | 2.77 |
| **enhanced** `tr_cv_noemb_a0.5`, greedy | 30.0* | 38.1* | 25.5 | 47.5 | 42.3 | 2.68 |
| enhanced, held-out items, greedy | 30.5* (27.7) | 39.2* (37.5) | 23.9 (24.5) | 45.5 (46.0) | – | – |
| enhanced, held-out items, beam 4 | 34.7* (27.7) | 41.5* (37.5) | 26.0* (24.5) | 45.3 (46.0) | – | – |

Held-out rows: the released model's greedy score on the same items in brackets. The parallel pairs
add 2–3 chrF++ in both directions but cost 5 points of English Belebele; adding half the chat
vector with the embeddings left unchanged (`tr_cv_noemb_a0.5`) brings English Belebele back to
1.0 point below the released model (not significant) and keeps the translation gain. With beam
search (4 beams) it is +7.0 / +4.1 chrF++ above the released model on held-out items. The 60-prompt
judge shows no difference (2.68 for both), and factual knowledge is not better: the enhanced
model names Lahore as the capital of Pakistan, where the released model says Islamabad.

What did not help: the chat vector added to the CPT model without SFT (ur→en chrF++ 0.3–2.1),
interpolating toward Instruct (English Belebele up, Urdu generation down), repetition penalty 1.2
and no-repeat-3-gram (both worse everywhere). On the benchmarks, CPT→SFT still beats SFT only on
translation, summarisation and Urdu Belebele (Q2), and the 100% Urdu share does as well as or
better than 70% on every benchmark, including English Belebele (Q1). Not done: perplexity of the
new models, teacher-written Urdu data and DPO; the translation run has a single seed.

The enhanced model is published separately (CC BY-NC-SA 4.0 like the others; part of the added
parallel data is non-commercial or has no stated licence). Its `sft_tr_cpt_u70/` folder holds the
translation SFT model before merging. To chat with it:

```bash
MODEL_ID=bilalrana351/qwen2.5-0.5b-urdu-english-enhanced python demo/app.py
```

For translation and summarisation, generate with `num_beams=4`; for short factual answers greedy
decoding is better (beam search lowers UQA exact match).

## Repository layout

```
urdullm/                      shared package
  normalize.py                Unicode/Urdu normalisation used on all data, prompts and demo input
  chat.py                     ChatML template (no default system prompt) and prompt builder
scripts/
  data/01_download_corpus.py  download the Assignment-1 Urdu corpus from Google Drive, verify sizes
  data/02_clean_corpus.py     residual cleaning, normalisation, deduplication (val/test vs train)
  data/03_build_cpt_blocks.py tokenise Urdu + FineWeb English into 1024-token blocks (.npy)
  data/04_build_sft_dataset.py build the bilingual ChatML SFT set from nine Hub datasets
  data/05_build_sft_translation_variant.py  phase 2: SFT set with 10,000 rows replaced by parallel pairs
  train_cpt.py                CPT (full fine-tuning; LoRA available with --lora)
  train_sft.py                SFT with loss on assistant tokens only
  eval_perplexity.py          perplexity on the held-out block files
  eval_generate.py            responses to the 60 evaluation prompts
  eval_judge.py               LLM-as-a-judge scoring with Claude
  eval_aggregate.py           tables, paired statistics, figures -> results/summary.*
  eval_benchmarks.py          phase 2: FLORES, XL-Sum, UQA and Belebele benchmarks (--holdout for held-out items)
  benchmarks_compare.py       benchmark tables and paired bootstraps between runs
  merge_weights.py            chat vector, interpolation and model soups of checkpoints
  audit_sft_pipeline.py       checks prompt format, loss mask and lengths of the SFT data
  make_enhancement_tables.py  phase-2 tables and figure -> results/enhancements_tables.*
  publish_to_hub.py           upload checkpoints with generated model cards
  run_lr_probe.sh             learning-rate probe (4 short CPT runs)
  run_experiments.sh          main driver: all CPT/SFT runs, perplexity, generation
  run_enhancements.sh         phase-2 driver: merges, translation SFT, decoding grid
  run_enhancements_confirm.sh  phase-2 second step: combined models, held-out confirmation runs
eval/prompts.jsonl            60 hand-written bilingual evaluation prompts (see eval/README.md)
demo/app.py                   Gradio chat demo (see demo/README.md)
demo/colab_demo.ipynb         runs the demo on Google Colab with a public link
results/                      small outputs, committed
  data_stats.json             corpus cleaning and CPT block statistics
  sft_stats.json              SFT dataset composition, filters, sources and licences
  sft_tr_stats.json           phase 2: translation-augmented SFT set, sources and filters
  audit/                      SFT pipeline audit (sft_pipeline.json)
  benchmarks/                 benchmark results per model and decoding, per-item outputs in items/
  benchmarks_holdout/         the same on held-out items
  merges/                     merge settings of the published merged models
  enhancements.md             phase-2 write-up (tables in enhancements_tables.md / .json)
  runs/<run>/                 log.jsonl (loss curves) and run_config.json for every training run
  perplexity/ generations/ judge/   per-model evaluation outputs
  summary.md summary.json figures/  aggregated results
report/report.pdf             technical report (source report.tex, rebuilt with report/build.sh)
requirements.txt              pinned versions used for the experiments
```

Data, checkpoints and logs are not in the repository. The scripts read and write them under
`/workspace/data/`, `/workspace/checkpoints/` and `/workspace/logs/` by default; every path is a
command-line argument.

## Setup

Hardware used: one NVIDIA RTX 5090 (32 GB), 16 CPU threads, 30 GB RAM, about 5 GB of disk for data
and 1 GB per checkpoint (11 checkpoints when all shares are run). Software: Python 3.12.3, CUDA
13.0, the versions pinned in `requirements.txt` (torch 2.14.1, transformers 5.27.1, datasets 5.2.0,
accelerate 1.16.0, peft 0.22.0).

Measured peak GPU memory (`torch.cuda.max_memory_allocated`, all runs at `--micro-batch 4`): 19.1 GB
for CPT and 22.77 GB for SFT. CPT at `--micro-batch 8` needs about 29.9 GB, and SFT at
`--micro-batch 8` ran out of memory on the 32 GB card. On a 24 GB card, CPT with `--micro-batch 4`
should fit with room to spare; SFT with `--micro-batch 4` is close to the limit and was not tested
on such a card, so add `--grad-ckpt` (activation checkpointing, slower) or use `--micro-batch 2` if
it runs out of memory. The effective batch size, and therefore the result, does not depend on the
micro-batch size, apart from floating-point differences.

```bash
git clone <this repository> && cd urdu-english-qwen
pip install -r requirements.txt
hf auth login        # Hugging Face token; needed to publish, optional for downloading
```

The training scripts use the FlashAttention-2 kernel from the Hub through the `kernels` package
(`--attn-impl kernels-community/flash-attn2`, the default). If it is not available for your GPU,
pass `--attn-impl sdpa`.

`scripts/eval_judge.py` calls the Anthropic API. It reads the key from the environment variable
`ANTHROPIC_API_KEY`, or, if that is not set, from the file given by `--api-key-file` (default
`~/.config/urdu-llm/anthropic_api_key`). The judge needs only the `anthropic` package, not a GPU.

## Reproduction

Run everything from the repository root. Times are the measured times on the RTX 5090, taken from
`elapsed_s` in `results/runs/*/log.jsonl`, the `seconds` fields of the stats files and the
`.meta.json`/`.usage.json` files next to the evaluation outputs.

### 1. Data (about 6 minutes, no GPU)

```bash
python scripts/data/01_download_corpus.py      # 1 min 22 s: raw Urdu corpus, 1.3 GB, checked against the data card
python scripts/data/02_clean_corpus.py         # 23 s with 16 workers (--workers)
python scripts/data/03_build_cpt_blocks.py     # 75 s: also streams one FineWeb shard; writes results/data_stats.json
python scripts/data/04_build_sft_dataset.py    # 151 s once the sources are cached; first run downloads ~1.5 GB
```

Outputs: `/workspace/data/raw/urdu/`, `/workspace/data/clean/urdu/`, `/workspace/data/cpt/*.npy`
(117,187 Urdu and 58,593 English training blocks of 1024 tokens; 1,953 Urdu validation, 1,953 Urdu
test and 976 English validation blocks) and `/workspace/data/sft/{train,val}.jsonl` (55,145 and
1,000 conversations). `04_build_sft_dataset.py` removes any example that overlaps an evaluation
prompt in `eval/prompts.jsonl`.

### 2. Learning-rate probe (about 25 minutes)

```bash
bash scripts/run_lr_probe.sh
```

Four CPT runs of 12,000 blocks (12.3 M tokens, 80% Urdu) at learning rates 2e-5, 5e-5, 1e-4 and
2e-4, about 350 s each, plus the perplexity of `base` and `instruct`. Only the logs are kept
(`results/runs/lrprobe_lr*/`); the checkpoints are deleted.

### 3. Main experiments (6.9 hours of training for all five shares)

```bash
LR=5e-5 T=100000 bash scripts/run_experiments.sh
```

This is the exact command we ran. For each Urdu share it trains the CPT model, then the SFT model on
top of it, and computes perplexity and generations for every model; the first share also trains
`sft_base`. Anything whose output already exists is skipped, so the script can be restarted after
an interruption. Each of the five CPT runs took 2,576–2,580 s (0.72 h, about 42,600 tokens/s) and
each of the six SFT runs 2,013–2,027 s (0.56 h), 6.9 h of training in total. Perplexity takes about
45 s per model and generation 6–15 s per model, plus model loading.

| variable | default | meaning |
|---|---|---|
| `LR` | `5e-5` | CPT learning rate |
| `T` | `100000` | CPT budget in blocks of 1024 tokens, the same for every share (102.4 M tokens) |
| `SHARES` | `"80 70 90 100 50"` | Urdu shares in percent, run in this order |
| `CKPT` | `/workspace/checkpoints` | where checkpoints go (`$CKPT/<tag>/final`) |
| `SFT_MICRO` | `4` | SFT micro-batch size (sequences per forward pass; the effective batch stays 32) |

All reported SFT runs used micro-batch 4; a first attempt with 8 ran out of memory on the 32 GB
card. CPT always runs with `--micro-batch 4` in the driver. To run fewer shares, for example only
the final configuration:
`LR=5e-5 T=100000 SHARES="70" bash scripts/run_experiments.sh`.

To run a single stage by hand (these are the settings the driver uses):

```bash
# one CPT run: 70% Urdu, 100,000 blocks
python scripts/train_cpt.py --urdu-frac 0.7 --total-blocks 100000 --lr 5e-5 \
    --eval-every 100 --micro-batch 4 --output-dir /workspace/checkpoints/cpt_u70

# one SFT run on that checkpoint (defaults: lr 2e-5, 2 epochs, effective batch 32)
python scripts/train_sft.py --model /workspace/checkpoints/cpt_u70/final \
    --output-dir /workspace/checkpoints/sft_cpt_u70 --micro-batch 4

# direct SFT of the base model (the Q2 control)
python scripts/train_sft.py --model Qwen/Qwen2.5-0.5B \
    --output-dir /workspace/checkpoints/sft_base --micro-batch 4
```

Each run writes `log.jsonl`, `run_config.json` and `final/` (model and tokenizer) to `--output-dir`
and copies the two JSON files to `results/runs/<output-dir name>/`. `--overwrite` is needed to
replace an existing `final/`. Run `python scripts/train_cpt.py --help` for all options (LoRA,
checkpointing and resuming, attention implementation).

### 4. Evaluation

Perplexity and generation (GPU; `run_experiments.sh` already does this for every model):

```bash
python scripts/eval_perplexity.py --model /workspace/checkpoints/sft_cpt_u70/final --tag sft_cpt_u70
python scripts/eval_generate.py --model /workspace/checkpoints/sft_cpt_u70/final --tag sft_cpt_u70 --template chatml
python scripts/eval_generate.py --model Qwen/Qwen2.5-0.5B-Instruct --tag instruct --template model
```

Our models and `base` are prompted with our ChatML template (`--template chatml`); the official
Instruct model is prompted with its own template, which adds its default system prompt
(`--template model`). Decoding is greedy with repetition penalty 1.1 and at most 320 new tokens.

Judging (no GPU; about 30 s and an estimated US$0.14–0.17 per model with the default concurrency):

```bash
for t in base instruct sft_base sft_cpt_u50 sft_cpt_u70 sft_cpt_u80 sft_cpt_u90 sft_cpt_u100; do
  python scripts/eval_judge.py --tag $t
done
```

It reads `results/generations/<tag>.jsonl` and writes `results/judge/<tag>.jsonl`; already judged
prompts are skipped, so an interrupted run can be restarted. `--limit 4` makes a cheap test run. We
ran the judge on a separate machine after copying `results/generations/` there.

Aggregation (no GPU, a few seconds):

```bash
python scripts/eval_aggregate.py
```

This writes `results/summary.md`, `results/summary.json` and `results/figures/*.png` from whatever
results exist and lists the missing ones.

### 5. Publishing

```bash
python scripts/publish_to_hub.py --dry-run --print-cards   # show the plan and the cards
python scripts/publish_to_hub.py                           # upload
```

By default (`--final-tag sft_cpt_u70`) this publishes `sft_cpt_u70` as the final assistant and
`cpt_u70` as the CPT checkpoint; every other checkpoint goes to the ablations repository. Model
cards are generated from the files in `results/`. Uploads are incremental: unchanged files are
skipped, so the command can be run again after new results arrive.

### 6. Demo

The demo is a Gradio chat app with streamed replies, example prompts and right-to-left rendering
for Urdu. It is not hosted permanently; run it in one of two ways:

```bash
python demo/app.py                                                     # final model from the Hub, http://127.0.0.1:7860
python demo/app.py --share                                             # also prints a temporary public gradio.live link
python demo/app.py --model /workspace/checkpoints/sft_cpt_u70/final    # a local checkpoint
```

or open [`demo/colab_demo.ipynb`](demo/colab_demo.ipynb) in Google Colab
([direct link](https://colab.research.google.com/github/bilalrana351/urdu-english-qwen/blob/main/demo/colab_demo.ipynb)) and run its cells: it
gets the repository, installs the dependencies and starts `demo/app.py --share`, which prints a
public link that works while the cell runs. The model (1 GB) is downloaded from the Hub; the app
uses a GPU runtime if there is one and otherwise runs on CPU. `demo/README.md` lists all options.

### 7. Follow-up experiments (phase 2)

`bash scripts/run_enhancements.sh` runs the merges, the translation-augmented SFT run and the
decoding grid, and benchmarks each result; the dataset build it needs first, the combined model, the
held-out runs (`--holdout`, with and without `--decode-name beam4_rp1.1 --num-beams 4`) and the
judge runs are listed in [`results/enhancements.md`](results/enhancements.md#8-reproduction).
`python scripts/make_enhancement_tables.py` rebuilds the phase-2 tables and figure (no GPU).

### What is and is not bit-identical on a re-run

- Data building is deterministic: the Hub datasets and the FineWeb shard are pinned to revisions,
  and all shuffles are seeded (seed 417 for the CPT data, 1234 for the SFT data). The SFT build
  sorts candidates and derives ids from source ids, so the same files come out.
- Training uses a fixed seed (42) for the data order, but GPU kernels (FlashAttention,
  `torch.compile`, bf16 autocast, fused AdamW) are not bitwise deterministic, so losses and weights
  differ slightly between runs and between GPUs. The micro-batch size also changes the summation
  order.
- Perplexity and greedy generation are deterministic given the weights up to GPU numerics; a small
  numerical difference can change a greedy token and everything after it.
- Judge scores are not reproducible exactly: the API samples at its default temperature, and the
  model served behind the name can change. Each judgement records the model that answered and the
  SHA-256 of the rubric.

## Data and licences

**Urdu CPT corpus.** The corpus we collected and cleaned in course Assignment 1 (Urdu Wikipedia,
the UFAL Urdu corpus and Express news articles), already split into train/val/test and shuffled
with seed 417. It is not stored in this repository; `01_download_corpus.py` downloads it from the
group's shared Google Drive folder and checks file sizes and document counts. After the second
cleaning pass, 549,369 training documents remain; CPT uses the first 120 M tokens (136,427
documents). Licences of the components: Urdu Wikipedia CC BY-SA; UFAL Urdu corpus CC BY-NC-SA 3.0;
the Express articles carry no open licence and are used here for non-commercial research only.

**English replay buffer.** Documents from one shard of `HuggingFaceFW/fineweb` (`sample-10BT`,
pinned revision), filtered to English with a language score of at least 0.9 and at least 500
characters: 60 M training tokens and a disjoint 1 M-token validation set. Licence: ODC-By 1.0, also
subject to the Common Crawl terms of use.

**SFT data.** 55,145 training and 1,000 validation conversations, 54.5% with Urdu and 45.5% with
English responses (counts from `results/sft_stats.json`):

| dataset | training examples | licence | content |
|---|---|---|---|
| `large-traversaal/urdu-instruct` | 18,071 | CC BY-SA 4.0 | GPT-4o-generated native Urdu instructions, incl. translation |
| `ai4bharat/indic-align` | 8,843 | CC BY 4.0 | Dolly / OpenAssistant / WikiHow machine-translated to Urdu (IndicTrans2), and en↔ur pairs |
| `csebuetnlp/xlsum` | 7,267 | CC BY-NC-SA 4.0 | BBC articles and summaries, Urdu and English |
| `HuggingFaceH4/no_robots` | 5,898 | CC BY-NC 4.0 | human-written English instructions |
| `databricks/databricks-dolly-15k` | 5,881 | CC BY-SA 3.0 | human-written English instructions |
| `yahma/alpaca-cleaned` | 3,930 | CC BY 4.0 | cleaned Stanford Alpaca |
| `rajpurkar/squad` | 2,463 | CC BY-SA 4.0 | English context QA |
| `uqa/UQA` | 2,457 | CC BY 4.0 | SQuAD 2.0 translated to Urdu |
| `CohereLabs/aya_dataset` | 335 | Apache 2.0 | human-written Urdu instructions |

**Released weights.** The base model `Qwen/Qwen2.5-0.5B` is Apache 2.0, but the training data
includes non-commercial sources (the UFAL corpus, XL-Sum and No Robots), so the published checkpoints
are released under CC BY-NC-SA 4.0, for research and teaching only. The evaluation prompts in
`eval/prompts.jsonl` were written by us for this project.

## Design decisions

- **Full fine-tuning instead of LoRA.** A 0.5B model fits in GPU memory with full fine-tuning
  (19.1 GB peak for CPT), and CPT has to change the token embeddings and most weights to learn a
  new language. LoRA is implemented (`--lora`) but was not used for the reported runs.
- **CPT learning rate 5e-5, from the probe.** After 12.3 M tokens the probe gave (Urdu / English
  validation loss) 1.882 / 3.057 at 2e-5, 1.773 / 3.100 at 5e-5, 1.728 / 3.180 at 1e-4 and
  1.716 / 3.349 at 2e-4. Higher rates bought little Urdu improvement for a clear rise in English
  loss, so we took 5e-5. This is a judgement on a short run, not a full sweep.
- **Fixed token budget across Urdu shares.** Every CPT run sees 100,000 blocks (102.4 M tokens),
  and only the Urdu/English split changes, so Q1 compares data mixtures rather than amounts of
  training. Each run takes the first rows of the same pre-shuffled block files, so a smaller
  share's Urdu data is a subset of a larger share's.
- **Loss on assistant tokens only.** `train_sft.py` masks user turns, the assistant header and
  padding, and checks the mask for every example before training. The model is trained to answer,
  not to reproduce prompts. We wrote our own collator instead of trl's `SFTTrainer` so the masking
  is explicit and verified.
- **ChatML without a system prompt.** `<|im_start|>` and `<|im_end|>` are already single tokens in
  the Qwen2.5 vocabulary, so no embeddings are added; the template is saved with every SFT
  checkpoint. With no default system prompt, the response language is decided by the user's message.
- **Final model `sft_cpt_u70`.** It has the highest mean judge score of the five shares (2.68) and
  is one of the two (with 90%) that beat direct SFT significantly over all prompts. Its 30% English
  replay is inside the 20–30% range set by the project brief, and its CPT checkpoint keeps English
  perplexity close to the base model (21.65 against 21.08). The 50% share keeps English perplexity
  best (21.06) but has the weakest Urdu perplexity (4.65) and no significant gain over direct SFT
  (+0.05, p = 0.776); 90% and 100% lie outside the brief's replay range and raise English
  perplexity, sharply at 100%. The lead of `sft_cpt_u70` over `sft_cpt_u90` (2.65) and
  `sft_cpt_u80` (2.52) is not statistically significant, so the choice between 70% and 90% is close.

## Limitations and known issues

- **Small evaluation set.** 60 prompts (30 per response language, 20 per task) detect only large
  differences, and no correction for multiple comparisons is applied to the many paired tests in
  `results/summary.md`.
- **One judge, no human evaluation.** All quality scores come from one Claude model; its scores are
  not validated against human ratings, and they vary between runs.
- **One seed per configuration.** We did not measure seed-to-seed variation, so small differences
  between Urdu shares cannot be separated from it.
- **Urdu answers are still weak.** The fine-tuned models average 1.57–2.10 out of 5 on Urdu
  responses (against 2.93–3.40 on English), and 1.3–1.9 on Urdu summarization.
- **Machine-translated SFT data.** Much of the Urdu SFT data is machine-translated (IndicTrans2 in
  indic-align, the translated SQuAD in UQA) or generated by GPT-4o (urdu-instruct). Filters removed
  106 examples with MT artefacts, 258 with untranslated English runs and 877 with language
  mismatches, but translationese and literal phrasing remain in the training data.
- **Length bias in Urdu summarization data.** Examples must fit in 1,024 tokens; 9,079 Urdu XL-Sum
  candidates were dropped as too long, so the model mostly saw shorter articles.
- **SFT raises English web-text perplexity.** English validation perplexity goes from 21.08 (base)
  to 25.7–30.3 after SFT, for every model including `sft_base`. This measures FineWeb-style text,
  not chat quality, but it is a form of drift.
- **Language check is a script proxy.** The automatic check counts script, so Arabic or Persian text
  would pass as Urdu; the judge's `correct_language` field covers this.
- **Baseline prompting.** The raw base model is prompted in ChatML, a format it was never trained
  on, and 34 of its 60 responses hit the 320-token limit; its low scores partly reflect that.
- **The hosted demo depends on free shared hardware.** The Space runs on Hugging Face ZeroGPU,
  which gives each visitor a small daily GPU quota and may queue requests. The Colab notebook and
  `demo/app.py` are the fallbacks.

## Acknowledgements

Base models: `Qwen/Qwen2.5-0.5B` and `Qwen/Qwen2.5-0.5B-Instruct` by the Qwen team (Alibaba Cloud).
Data: the Urdu Wikipedia, UFAL and Express sources of our Assignment-1 corpus; FineWeb
(Hugging Face); urdu-instruct (Large Traversaal / Alif), Aya (Cohere Labs), IndicAlign
(AI4Bharat), UQA, XL-Sum (BUET CSE NLP), Dolly 15k (Databricks), No Robots (Hugging Face H4),
Alpaca-cleaned, and SQuAD. Phase 2 also uses FLORES-200 and Belebele (Meta), SMOL (Google),
Tatoeba, Global Voices, TED2020, OpenSubtitles and CCMatrix (via OPUS and sentence-transformers)
and LaBSE. Libraries: Hugging Face transformers, datasets, accelerate, peft and
huggingface_hub, PyTorch, Gradio, sacrebleu and the Anthropic SDK.

Authors: Bilal Rana (454035), Haseeb Ul Haq (454512), Samama Usman (454520), Muhammad Moiz (464192). CS 417 Large Language Models,
NUST SEECS.
