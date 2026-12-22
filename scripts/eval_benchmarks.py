"""Reference-based benchmarks for one model: translation, summarisation, extractive QA, reading MCQ.

Tasks (all evaluation-only data; see "Leakage" below):

- `flores_en_ur`, `flores_ur_en`: FLORES-200 devtest (parquet mirror `mteb/flores`, the gated
  `facebook/flores` / `openlanguagedata/flores_plus` need a token and the other mirrors are
  loading scripts, which datasets 5.x cannot run). A fixed seeded subset of 500 of the 1,012
  sentences, the same subset in both directions. Corpus chrF++ (sacrebleu) and the share of
  outputs whose letters are mostly in the target script.
- `xlsum_ur`: csebuetnlp/xlsum Urdu **test** split, 300 seeded articles. ROUGE-L F1 on
  whitespace tokens (punctuation stripped; the usual rouge_score tokenizer drops all non-Latin
  text, so it would score Urdu as empty) and corpus chrF.
- `uqa`: uqa/UQA **validation** split (SQuAD 2.0 dev translated into Urdu), 500 seeded
  answerable questions (one per question id; all gold answers kept). SQuAD-style token F1 and
  exact match (max over gold answers) after `urdullm.normalize` normalisation, punctuation
  removal and case folding.
- `belebele_ur`, `belebele_en`: facebook/belebele `urd_Arab` / `eng_Latn` test, all 900.
  No generation: the prompt ends at the assistant header and the prediction is the option
  label (A-D) with the highest next-token logit. Also reports how often the model's overall
  top-1 next token is one of the four labels (a format sanity check).

Leakage: scripts/data/04_build_sft_dataset.py used only the XL-Sum *train* files and only the
UQA *train* parquet, so the XL-Sum test and UQA validation items used here are not in the SFT
data. FLORES (and Belebele, whose passages are FLORES sentences) never enters training data.

Prompts are worded like the SFT prompts of the same task (the first template of each list in
04_build_sft_dataset.py), normalised with `urdullm.normalize.normalize_text`, and formatted
like scripts/eval_generate.py (`--template chatml` = our ChatML without system prompt,
`--template model` = the tokenizer's own chat template, for Qwen2.5-0.5B-Instruct). Hypotheses
and references are both normalised before scoring. Batched generation uses left padding and
cuts each output at the first `<|im_end|>` / `<|endoftext|>`, as in eval_generate.py.

Decoding defaults are the project's setting (greedy, repetition penalty 1.1), named
`greedy_rp1.1`. Any other setting needs its own `--decode-name`. `--mbr N` samples N candidates
per input and keeps the one with the highest mean chrF++ against the other N-1 (minimum Bayes
risk); it applies to the translation tasks only.

Output: `<out-dir>/<tag>__<decode-name>.json` (per-task metrics with 95% bootstrap CIs, n,
timing, dataset ids and all settings; tasks from earlier runs are kept) and per-item outputs in
`<out-dir>/items/<tag>__<decode-name>__<task>.jsonl` for paired tests
(scripts/benchmarks_compare.py). A task whose items file already holds exactly the expected
items is not regenerated, only rescored (use --overwrite to regenerate).

    python scripts/eval_benchmarks.py --model bilalrana351/qwen2.5-0.5b-urdu-english \
        --tag sft_cpt_u70 --template chatml
    python scripts/eval_benchmarks.py --model Qwen/Qwen2.5-0.5B-Instruct --tag instruct --template model
    python scripts/eval_benchmarks.py --model ... --tag sft_cpt_u70 --template chatml \
        --tasks flores_en_ur flores_ur_en --num-beams 4 --decode-name beam4_rp1.1
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import tarfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import regex  # noqa: E402
import sacrebleu  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from datasets import load_dataset  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from sacrebleu.metrics import CHRF  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig  # noqa: E402

from urdullm.chat import build_prompt  # noqa: E402
from urdullm.normalize import normalize_text  # noqa: E402

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")
TASKS = ("flores_en_ur", "flores_ur_en", "xlsum_ur", "uqa", "belebele_ur", "belebele_en")
TRANSLATION_TASKS = {"flores_en_ur", "flores_ur_en"}
SEED_SUBSET = 1234  # fixes which benchmark items are used; never change it between runs
HOLDOUT = False     # set by --holdout: draw from the items the main subset does not use
N_BOOT = 2000

# Datasets, pinned to the revisions that were verified to load with datasets 5.2.
DATA = {
    "flores": {"repo": "mteb/flores", "revision": "69edd3336d102dd184dd531b57defac6c9c60c8f",
               "split": "devtest", "columns": {"en": "eng_Latn", "ur": "urd_Arab"}, "n": 500},
    "xlsum": {"repo": "csebuetnlp/xlsum", "revision": "30fece425f9a3866e04321773ca7a80056d55ca6",
              "file": "data/urdu_XLSum_v2.0.tar.bz2", "split": "test", "n": 300},
    "uqa": {"repo": "uqa/UQA", "revision": "92455d5936280a83aa750edb12753f4a95488b7c",
            "split": "validation", "n": 500},
    "belebele": {"repo": "facebook/belebele", "revision": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
                 "split": "test", "configs": {"ur": "urd_Arab", "en": "eng_Latn"}},
}

# Per-task defaults: generation cap (outputs are cut at EOS long before this; the cap only
# bounds degenerate repetition) and batch size (prompts of a 0.5B model, KV cache is tiny).
MAX_NEW = {"flores_en_ur": 256, "flores_ur_en": 192, "xlsum_ur": 160, "uqa": 64}
BATCH = {"flores_en_ur": 128, "flores_ur_en": 128, "xlsum_ur": 32, "uqa": 64,
         "belebele_ur": 32, "belebele_en": 32}

# Prompts: the first template of the matching list in scripts/data/04_build_sft_dataset.py.
P_EN_UR = "Translate the following text into Urdu:\n\n{src}"                   # T_TR_EN_UR[0]
P_UR_EN = "درج ذیل متن کا انگریزی میں ترجمہ کریں:\n\n{src}"                     # T_TR_UR_EN[0]
P_SUM_UR = "درج ذیل خبر کا مختصر خلاصہ لکھیں۔\n\n{text}"                        # T_SUM_UR["any"][0]
P_QA_UR = "اقتباس:\n{context}\n\nسوال: {question}\nاس اقتباس کی مدد سے مختصر جواب دیں۔"  # T_QA_UR[2]
# Belebele has no SFT counterpart; plain multiple-choice wording in the passage's language.
LABELS = ("A", "B", "C", "D")
P_MCQ = {
    "en": ("Read the passage and answer the question by choosing one of the options.\n\n"
           "Passage:\n{passage}\n\nQuestion: {question}\n\n{options}\n\n"
           "Answer with only the letter of the correct option (A, B, C or D)."),
    "ur": ("اقتباس پڑھیں اور دیے گئے اختیارات میں سے ایک چن کر سوال کا جواب دیں۔\n\n"
           "اقتباس:\n{passage}\n\nسوال: {question}\n\n{options}\n\n"
           "صرف درست اختیار کا حرف لکھیں (A، B، C یا D)۔"),
}
# Written after the assistant header, so the next token is the label. Without it the SFT model
# usually starts Urdu answers with "جواب: C", and the first-token logits miss its choice.
ANSWER_PREFIX = {"en": "Answer:", "ur": "جواب:"}
# Same trailing-boilerplate cut as the SFT builder (XLSUM_TAIL there), so articles look alike.
XLSUM_TAIL = regex.compile(
    r"If you have a story suggestion|Send your story ideas|Follow BBC|Why not follow BBC|Find us on Instagram"
    r"|Listen to Newsbeat|Related Internet Links|haveyoursay|contact us in the following ways"
    r"|اسی بارے میں|متعلقہ عنوانات",
    regex.I,
)

DECODE_DEFAULTS = {"num_beams": 1, "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                   "repetition_penalty": 1.1, "no_repeat_ngram_size": 0, "max_new_tokens": None,
                   "mbr": 0}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face Hub id or local model directory")
    p.add_argument("--tag", required=True, help="model tag, e.g. sft_cpt_u70, instruct")
    p.add_argument("--template", required=True, choices=["chatml", "model"],
                   help="chatml = urdullm.chat ChatML without system prompt; "
                        "model = the tokenizer's bundled chat template (for the official Instruct)")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--limit", type=int, default=None, help="only the first N items per task (tests)")
    p.add_argument("--out-dir", default="results/benchmarks")
    p.add_argument("--decode-name", default="greedy_rp1.1",
                   help="name of the decoding setting, part of the output file names")
    p.add_argument("--num-beams", type=int, default=DECODE_DEFAULTS["num_beams"])
    p.add_argument("--temperature", type=float, default=DECODE_DEFAULTS["temperature"],
                   help="0 = greedy / beam search; >0 = sampling")
    p.add_argument("--top-p", type=float, default=DECODE_DEFAULTS["top_p"])
    p.add_argument("--top-k", type=int, default=DECODE_DEFAULTS["top_k"], help="0 = off")
    p.add_argument("--repetition-penalty", type=float, default=DECODE_DEFAULTS["repetition_penalty"])
    p.add_argument("--no-repeat-ngram-size", type=int, default=DECODE_DEFAULTS["no_repeat_ngram_size"])
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help=f"override the per-task caps {MAX_NEW}")
    p.add_argument("--mbr", type=int, default=0,
                   help="N>1: sample N candidates and pick by chrF++ MBR (translation tasks only); "
                        "samples at --temperature, or 0.7 if that is 0")
    p.add_argument("--batch-size", type=int, default=None,
                   help=f"override the per-task batch sizes {BATCH} (divided by beams / MBR samples)")
    # float32 by default, like eval_generate.py: in bf16 greedy outputs depend slightly on batch
    # composition. A 0.5B model in fp32 is fast enough; bfloat16 is there for quick checks.
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="float32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1234, help="sampling seed (MBR / temperature > 0)")
    p.add_argument("--mcq-prefix", choices=["answer", "none"], default="answer",
                   help="Belebele: end the prompt with an 'Answer:' prefix after the assistant header")
    p.add_argument("--overwrite", action="store_true", help="regenerate tasks whose items exist")
    p.add_argument("--holdout", action="store_true",
                   help="use held-out items (disjoint from the main subset) to confirm a setting chosen "
                        "on the main subset; write to a separate --out-dir. Not for the Belebele tasks")
    return p.parse_args()


# --------------------------------------------------------------------------- data

def seeded_subset(n_total: int, n: int) -> list[int]:
    """A fixed random subset of row indices (sorted), independent of everything but the seed."""
    if n >= n_total:
        if HOLDOUT:
            raise SystemExit("--holdout: this task uses every item, so it has no held-out part")
        return list(range(n_total))
    main = sorted(random.Random(SEED_SUBSET).sample(range(n_total), n))
    if not HOLDOUT:
        return main
    # Held-out confirmation set: items the main subset never uses (a second seeded draw from
    # the remainder), for checking a configuration that was chosen on the main subset.
    used = set(main)
    rest = [i for i in range(n_total) if i not in used]
    return sorted(random.Random(SEED_SUBSET + 1).sample(rest, min(n, len(rest))))


def load_flores(direction: str) -> list[dict]:
    d = DATA["flores"]
    ds = load_dataset(d["repo"], revision=d["revision"], split=d["split"])
    src_l, tgt_l = ("en", "ur") if direction == "en_ur" else ("ur", "en")
    tmpl = P_EN_UR if direction == "en_ur" else P_UR_EN
    items = []
    for i in seeded_subset(len(ds), d["n"]):
        row = ds[i]
        src, ref = row[d["columns"][src_l]], row[d["columns"][tgt_l]]
        items.append({"id": f"flores-devtest-{i}", "prompt": tmpl.format(src=normalize_text(src)),
                      "source": src, "reference": ref, "target_lang": tgt_l})
    return items


def load_xlsum() -> list[dict]:
    d = DATA["xlsum"]
    path = hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"])
    rows = []
    with tarfile.open(path, "r:bz2") as tar:
        f = tar.extractfile(f"./urdu_{d['split']}.jsonl")
        if f is None:
            raise SystemExit(f"urdu_{d['split']}.jsonl missing from {path}")
        for line in f:
            r = json.loads(line)
            text = r["text"].strip()
            cut = XLSUM_TAIL.search(text, pos=int(0.6 * len(text)))
            if cut:
                text = text[: cut.start()].rstrip()
            # Same length window as the SFT builder (300-4,500 characters), so test articles fit
            # the 1,024-token context the SFT models were trained with.
            if 300 <= len(text) <= 4500:
                rows.append({"id": f"xlsum-ur-{r['id']}", "text": text, "summary": r["summary"].strip()})
    rows.sort(key=lambda r: r["id"])  # order-independent before the seeded draw
    return [{"id": r["id"], "prompt": P_SUM_UR.format(text=normalize_text(r["text"])),
             "reference": r["summary"], "target_lang": "ur"}
            for r in (rows[i] for i in seeded_subset(len(rows), d["n"]))]


def load_uqa() -> list[dict]:
    """One item per question id. Like SQuAD dev, UQA validation repeats a question id once per
    gold answer, but each row was translated separately, so question and context wording can
    differ between rows. The first row gives the prompt; the gold answers are all answers of
    that id that occur in its context (scored as max over golds, as in SQuAD)."""
    d = DATA["uqa"]
    ds = load_dataset(d["repo"], revision=d["revision"], split=d["split"])
    groups: dict[str, list[dict]] = {}
    for r in ds:
        if not r["is_impossible"] and str(r["answer"]).strip():
            groups.setdefault(r["id"], []).append(r)
    keys = sorted(groups)
    items = []
    for k in (keys[i] for i in seeded_subset(len(keys), d["n"])):
        first = groups[k][0]
        golds = [first["answer"].strip()]
        for r in groups[k][1:]:
            a = r["answer"].strip()
            if a not in golds and a in first["context"]:
                golds.append(a)
        items.append({"id": f"uqa-{k}",
                      "prompt": P_QA_UR.format(context=normalize_text(first["context"]),
                                               question=normalize_text(first["question"])),
                      "reference": golds[0], "references": golds, "target_lang": "ur"})
    return items


def load_belebele(lang: str) -> list[dict]:
    d = DATA["belebele"]
    ds = load_dataset(d["repo"], d["configs"][lang], revision=d["revision"], split=d["split"])
    items = []
    for i, r in enumerate(ds):
        options = "\n".join(f"{lab}. {normalize_text(r[f'mc_answer{k}'])}" for k, lab in enumerate(LABELS, 1))
        items.append({"id": f"belebele-{lang}-{i}",
                      "prompt": P_MCQ[lang].format(passage=normalize_text(r["flores_passage"]),
                                                   question=normalize_text(r["question"]),
                                                   options=options),
                      "reference": LABELS[int(r["correct_answer_num"]) - 1], "lang": lang, "link": r["link"],
                      "question_number": r["question_number"]})
    return items


def load_task(task: str) -> list[dict]:
    if task == "flores_en_ur":
        return load_flores("en_ur")
    if task == "flores_ur_en":
        return load_flores("ur_en")
    if task == "xlsum_ur":
        return load_xlsum()
    if task == "uqa":
        return load_uqa()
    return load_belebele(task.split("_")[1])


def dataset_info(task: str) -> dict:
    key = task.split("_")[0]
    d = dict(DATA[key])
    if key == "belebele":
        d["config"] = d.pop("configs")[task.split("_")[1]]
    return d


# --------------------------------------------------------------------------- metrics

ARABIC = regex.compile(r"[\p{Arabic}&&\p{L}]", regex.V1)
LATIN = regex.compile(r"[\p{Latin}&&\p{L}]", regex.V1)
LETTER = regex.compile(r"\p{L}")


def script_ok(text: str, lang: str, threshold: float = 0.5) -> bool:
    """True if at least `threshold` of the letters are in the target language's script."""
    n = len(LETTER.findall(text))
    if n == 0:
        return False
    return len((ARABIC if lang == "ur" else LATIN).findall(text)) / n >= threshold


def word_tokens(text: str) -> list[str]:
    """Normalise, case-fold, replace punctuation (Unicode category P*, incl. Urdu ۔ ، ؟) by spaces,
    split on whitespace. Used for ROUGE-L and QA F1/EM."""
    text = normalize_text(text).casefold()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return text.split()


def lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(hyp: str, ref: str) -> float:
    h, r = word_tokens(hyp), word_tokens(ref)
    lcs = lcs_len(h, r)
    if lcs == 0:
        return 0.0
    p, rc = lcs / len(h), lcs / len(r)
    return 2 * p * rc / (p + rc)


def qa_f1_em(pred: str, gold: str) -> tuple[float, float]:
    p, g = word_tokens(pred), word_tokens(gold)
    em = float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0, em
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec), em


def mean_ci(values, seed: int = 0) -> dict:
    """Mean with a 95% percentile bootstrap interval over items."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(N_BOOT, x.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"value": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def corpus_chrf_ci(hyps: list[str], refs: list[str], word_order: int, seed: int = 0) -> dict:
    """Corpus chrF(++) with a 95% bootstrap interval: per-sentence n-gram statistics are summed
    over each resample, exactly as sacrebleu computes the corpus score."""
    metric = CHRF(word_order=word_order)
    stats = np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype=float)
    value = metric._compute_score_from_stats(list(stats.sum(axis=0))).score
    assert abs(value - metric.corpus_score(hyps, [refs]).score) < 1e-6
    rng = np.random.default_rng(seed)
    boot = [metric._compute_score_from_stats(list(stats[idx].sum(axis=0))).score
            for idx in rng.integers(0, len(hyps), size=(N_BOOT, len(hyps)))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"value": float(value), "ci_low": float(lo), "ci_high": float(hi)}


def score_task(task: str, items: list[dict]) -> dict:
    """Add per-item scores to `items` (in place) and return the task's metrics."""
    if task.startswith("belebele"):
        for it in items:
            it["correct"] = float(it["prediction"] == it["reference"])
        return {"accuracy": mean_ci([100 * it["correct"] for it in items]),
                "label_is_top1": mean_ci([100 * float(it["label_is_top1"]) for it in items])}
    hyps = [normalize_text(it["response"]) for it in items]
    refs = [normalize_text(it["reference"]) for it in items]
    metrics = {}
    if task in TRANSLATION_TASKS:
        chrfpp = CHRF(word_order=2)
        for it, h, r in zip(items, hyps, refs):
            it["chrf_pp"] = chrfpp.sentence_score(h, [r]).score
            it["script_ok"] = float(script_ok(h, it["target_lang"]))
        metrics["chrf_pp"] = corpus_chrf_ci(hyps, refs, word_order=2)
        metrics["script_ok"] = mean_ci([100 * it["script_ok"] for it in items])
    elif task == "xlsum_ur":
        for it, h, r in zip(items, hyps, refs):
            it["rouge_l"] = 100 * rouge_l(h, r)
            it["script_ok"] = float(script_ok(h, "ur"))
        metrics["rouge_l"] = mean_ci([it["rouge_l"] for it in items])
        metrics["chrf"] = corpus_chrf_ci(hyps, refs, word_order=0)
        metrics["script_ok"] = mean_ci([100 * it["script_ok"] for it in items])
    elif task == "uqa":
        for it, h in zip(items, hyps):
            scores = [qa_f1_em(h, g) for g in it["references"]]
            it["f1"], it["em"] = 100 * max(s[0] for s in scores), 100 * max(s[1] for s in scores)
        metrics["f1"] = mean_ci([it["f1"] for it in items])
        metrics["em"] = mean_ci([it["em"] for it in items])
    metrics["mean_output_words"] = {"value": float(np.mean([len(h.split()) for h in hyps]))}
    metrics["n_hit_max_new_tokens"] = {"value": sum(it["stop_reason"] == "length" for it in items)}
    return metrics


def chrf_signature(word_order: int) -> str:
    metric = CHRF(word_order=word_order)
    metric.corpus_score(["x"], [["x"]])  # sacrebleu fills the signature on first use
    return str(metric.get_signature())


def chrf_mbr(cands: list[str]) -> int:
    """Index of the candidate with the highest mean chrF++ against the other candidates."""
    metric = CHRF(word_order=2)
    best, best_score = 0, -1.0
    for i, h in enumerate(cands):
        others = [c for j, c in enumerate(cands) if j != i]
        s = float(np.mean([metric.sentence_score(h, [o]).score for o in others])) if others else 0.0
        if s > best_score:
            best, best_score = i, s
    return best


# --------------------------------------------------------------------------- model

def format_prompt(tokenizer, user_text: str, template: str) -> str:
    """Render one user turn plus the assistant header (same as scripts/eval_generate.py)."""
    messages = [{"role": "user", "content": user_text}]
    if template == "chatml":
        return build_prompt(messages, add_generation_prompt=True)
    if not tokenizer.chat_template:
        raise SystemExit("--template model requested but the tokenizer has no chat_template")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def length_order(tokenizer, texts: list[str]) -> list[int]:
    """Longest prompts first: similar lengths share a batch, and a memory problem shows at once."""
    lens = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    return sorted(range(len(texts)), key=lambda i: -lens[i])


def generate(model, tokenizer, texts: list[str], gen_config: GenerationConfig, batch_size: int,
             stop_ids: list[int], n_return: int, log_prefix: str) -> list[list[dict]]:
    """Batched generation with left padding; returns, per input, `n_return` decoded outputs."""
    out: list[list[dict] | None] = [None] * len(texts)
    order = length_order(tokenizer, texts)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            seqs = model.generate(**batch, generation_config=gen_config)
        new = seqs[:, batch["input_ids"].shape[1]:].tolist()  # strip the left-padded prompt
        for k, i in enumerate(idx):
            outs = []
            for toks in new[k * n_return:(k + 1) * n_return]:
                cut = next((j for j, t in enumerate(toks) if t in stop_ids), None)
                gen = toks[:cut] if cut is not None else toks
                outs.append({"response": tokenizer.decode(gen, skip_special_tokens=True).strip(),
                             "stop_reason": "eos" if cut is not None else "length",
                             "n_new_tokens": len(gen)})
            out[i] = outs
        print(f"  {log_prefix} {min(b + batch_size, len(order))}/{len(order)} ({time.time() - t0:.0f}s)",
              flush=True)
    return out  # type: ignore[return-value]


def score_labels(model, tokenizer, texts: list[str], batch_size: int, log_prefix: str) -> list[dict]:
    """Next-token logits of the option labels after the assistant header (no generation).

    A label may be tokenised as "A" or " A"; the two are combined with logsumexp. Position ids
    are derived from the attention mask, as generate() does, so left padding does not shift
    positions (a plain forward() would otherwise number the pad tokens too)."""
    label_ids = [[tokenizer.convert_tokens_to_ids(tokenizer.tokenize(v))[0] for v in (lab, " " + lab)]
                 for lab in LABELS]
    for lab, ids in zip(LABELS, label_ids):
        for v, i in zip((lab, " " + lab), ids):
            if tokenizer.decode([i]) != v:
                raise SystemExit(f"label {v!r} is not a single token in this tokenizer")
    flat = sorted({i for ids in label_ids for i in ids})
    out: list[dict | None] = [None] * len(texts)
    order = length_order(tokenizer, texts)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
        pos = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = model(**batch, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        top1 = logits.argmax(-1).tolist()
        for k, i in enumerate(idx):
            scores = [torch.logsumexp(logp[k, ids], 0).item() for ids in label_ids]
            out[i] = {"prediction": LABELS[int(np.argmax(scores))],
                      "label_logprobs": [round(s, 4) for s in scores],
                      "label_is_top1": top1[k] in flat,
                      "top1_token": tokenizer.decode([top1[k]])}
        print(f"  {log_prefix} {min(b + batch_size, len(order))}/{len(order)} ({time.time() - t0:.0f}s)",
              flush=True)
    return out  # type: ignore[return-value]


def make_gen_config(args, task: str, stop_ids: list[int], pad_id: int) -> tuple[GenerationConfig, int]:
    """GenerationConfig for one task, and the number of sequences returned per input.

    Built from scratch so checkpoint defaults (e.g. the Instruct model's sampling settings)
    cannot leak in, as in eval_generate.py."""
    use_mbr = args.mbr > 1 and task in TRANSLATION_TASKS
    sampling = use_mbr or args.temperature > 0
    temperature = (args.temperature or 0.7) if sampling else None
    cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens or MAX_NEW[task],
        do_sample=sampling,
        temperature=temperature,
        top_p=args.top_p if sampling and args.top_p < 1.0 else None,
        top_k=args.top_k if sampling and args.top_k > 0 else None,
        num_beams=1 if use_mbr else args.num_beams,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size or None,
        eos_token_id=stop_ids,
        pad_token_id=pad_id,
        num_return_sequences=args.mbr if use_mbr else 1,
    )
    return cfg, cfg.num_return_sequences


# --------------------------------------------------------------------------- main

def read_items(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_items(path: Path, items: list[dict]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    if args.holdout:
        global HOLDOUT
        HOLDOUT = True
        if args.out_dir == "results/benchmarks":
            args.out_dir = "results/benchmarks_holdout"
        args.tasks = [x for x in args.tasks if not x.startswith("belebele")]
    decode = {k: getattr(args, k) for k in DECODE_DEFAULTS}
    if decode != DECODE_DEFAULTS and args.decode_name == "greedy_rp1.1":
        raise SystemExit(f"decoding differs from the defaults {DECODE_DEFAULTS}: give it its own "
                         "--decode-name so it does not overwrite the greedy_rp1.1 results")
    if args.mbr > 1 and args.num_beams > 1:
        raise SystemExit("--mbr samples candidates; combine it with --num-beams 1")

    out_dir = Path(args.out_dir)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    stem = f"{args.tag}__{args.decode_name}"
    summary_path = out_dir / f"{stem}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary.setdefault("tasks", {})

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"  # decoder-only batching: pad on the left so generation continues the prompt
    stop_ids = tokenizer.convert_tokens_to_ids(list(STOP_TOKENS))
    if any(i is None or i == tokenizer.unk_token_id for i in stop_ids):
        raise SystemExit(f"tokenizer lacks one of the stop tokens {STOP_TOKENS}: {stop_ids}")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[1]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = pad_id
    model = None  # loaded on first use, so pure rescoring runs need no GPU

    t_all = time.time()
    for task in args.tasks:
        items = load_task(task)
        if len({it["id"] for it in items}) != len(items):
            raise SystemExit(f"{task}: item ids are not unique; paired comparisons would break")
        items = items[:args.limit] if args.limit else items
        items_path = out_dir / "items" / f"{stem}__{task}.jsonl"
        texts = [format_prompt(tokenizer, normalize_text(it["prompt"]), args.template) for it in items]
        if task.startswith("belebele") and args.mcq_prefix == "answer":
            texts = [t + ANSWER_PREFIX[it["lang"]] for t, it in zip(texts, items)]

        elapsed, reused = None, False
        if items_path.is_file() and not args.overwrite:
            old = read_items(items_path)
            # Reuse only if the items and the exact prompts match (template, prefix, wording).
            if [(o["id"], o.get("formatted_prompt")) for o in old] == [(it["id"], t) for it, t in zip(items, texts)]:
                items, reused = old, True
                print(f"[{args.tag}] {task}: reusing {len(items)} items from {items_path}")
            else:
                print(f"[{args.tag}] {task}: {items_path} holds other items; regenerating")
        if not reused:
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
                model.to(args.device).eval()
            torch.manual_seed(args.seed)
            print(f"[{args.tag}] {task}: {len(items)} items")
            t0 = time.time()
            if task.startswith("belebele"):
                res = score_labels(model, tokenizer, texts, args.batch_size or BATCH[task], task)
                for it, r in zip(items, res):
                    it.update(r)
            else:
                cfg, n_ret = make_gen_config(args, task, stop_ids, pad_id)
                bs = max(1, (args.batch_size or BATCH[task]) // max(args.num_beams if n_ret == 1 else 1, n_ret))
                res = generate(model, tokenizer, texts, cfg, bs, stop_ids, n_ret, task)
                for it, outs in zip(items, res):
                    if n_ret > 1:
                        best = chrf_mbr([normalize_text(o["response"]) for o in outs])
                        it["mbr_candidates"] = [o["response"] for o in outs]
                        it["mbr_choice"] = best
                        it.update(outs[best])
                    else:
                        it.update(outs[0])
            elapsed = time.time() - t0
            for it, t in zip(items, texts):
                it["formatted_prompt"] = t
        metrics = score_task(task, items)
        write_items(items_path, items)

        entry = {"n": len(items), "metrics": metrics, "dataset": dataset_info(task),
                 "items_file": str(items_path), "limit": args.limit}
        if task.startswith("belebele"):
            entry["mcq_prefix"] = args.mcq_prefix
        else:
            cfg, n_ret = make_gen_config(args, task, stop_ids, pad_id)
            entry["generation_config"] = cfg.to_diff_dict()
            entry["mbr_samples"] = n_ret if n_ret > 1 else None
        if elapsed is not None:
            entry["elapsed_s"] = round(elapsed, 1)
        elif task in summary["tasks"]:
            entry["elapsed_s"] = summary["tasks"][task].get("elapsed_s")
        entry["example_formatted_prompt"] = texts[0] if texts else None
        summary["tasks"][task] = entry
        shown = {k: round(v["value"], 2) for k, v in metrics.items()}
        print(f"[{args.tag}] {task}: {shown}" + (f" in {elapsed:.0f}s" if elapsed else ""), flush=True)

        summary.update({
            "model": args.model, "tag": args.tag, "template": args.template,
            "decode_name": args.decode_name, "decoding": decode, "dtype": args.dtype,
            "seed": args.seed, "subset_seed": SEED_SUBSET, "n_bootstrap": N_BOOT,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "sacrebleu": sacrebleu.__version__, "python": platform.python_version()},
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "chrf_signature": {"chrf_pp": chrf_signature(2), "chrf": chrf_signature(0)},
            "notes": ["hypotheses and references normalised with urdullm.normalize before scoring",
                      "ROUGE-L / QA F1 tokens: normalise, case-fold, punctuation -> space, whitespace split",
                      "95% percentile bootstrap over items; chrF CIs resample sentence statistics"],
        })
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {summary_path} ({time.time() - t_all:.0f}s total)")


if __name__ == "__main__":
    main()
