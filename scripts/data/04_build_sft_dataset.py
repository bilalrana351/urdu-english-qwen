"""Build the bilingual (Urdu + English) instruction-tuning dataset for SFT.

Output (one JSON object per line, see the shared spec):
    {"id", "messages": [{"role": "user"|"assistant", "content"}...], "lang", "task", "source"}
written to ``--out_dir/{train,val}.jsonl`` plus statistics in ``--stats_out``.

Sources (every Hub file is pinned to a revision, see ``SOURCES``):
    Urdu instructions   large-traversaal/urdu-instruct (GPT-4o-generated native Urdu),
                        CohereLabs/aya_dataset (Urdu, human-written),
                        ai4bharat/indic-align (Dolly / OpenAssistant / WikiHow machine-
                        translated into Urdu with IndicTrans2; only clean subsets used)
    Urdu context QA     uqa/UQA (SQuAD 2.0 translated to Urdu, answerable questions)
    English             databricks/databricks-dolly-15k, HuggingFaceH4/no_robots,
                        yahma/alpaca-cleaned, rajpurkar/squad (context QA)
    Summarization       csebuetnlp/xlsum (Urdu and English BBC articles, train split)
    Translation         large-traversaal/urdu-instruct "translation" category (kept with its
                        own instructions) + English/Urdu pairs from indic-align Dolly
                        (English original <-> IndicTrans2 Urdu), wrapped in templates

Pipeline, per bucket (a bucket is one source/subset with a quota, see ``BUCKETS``):
    load raw candidates -> normalise every text with ``urdullm.normalize.normalize_text``
    -> cheap filters (empty/short, special tokens, boilerplate, code, MT artefacts,
    language/script consistency, untranslated English leftovers, duplicate prompts,
    evaluation-prompt overlap) -> seeded shuffle -> token-length filter (rendered ChatML
    must fit in ``--max_tokens`` Qwen2.5 tokens) until the quota is filled.
Buckets run in a fixed priority order; a prompt (or source document) taken by an earlier
bucket is not reused by a later one. A stratified (lang x task) validation split of
``--val_size`` examples is then taken from the pool; the rest is the training set.

Everything is deterministic for a given ``--seed``: candidate lists are sorted by id
before shuffling, template choices are a hash of the example id, and ids are derived
from the source's own row/record ids, so they are stable across runs.

Usage (from the repo root, on the GPU instance; no GPU needed; ~3 min once the sources are
cached, first run also downloads ~1.5 GB):
    python scripts/data/04_build_sft_dataset.py
    python scripts/data/04_build_sft_dataset.py --out_dir /workspace/data/sft \\
        --stats_out results/sft_stats.json --exclude-prompts eval/prompts.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import tarfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import regex
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from urdullm.chat import build_prompt  # noqa: E402
from urdullm.normalize import normalize_text  # noqa: E402

# ----------------------------------------------------------------------------------------
# Sources: Hub id, pinned revision, licence (as stated on the dataset card)
# ----------------------------------------------------------------------------------------
SOURCES = {
    "large-traversaal/urdu-instruct": {
        "revision": "ef3bd1c37d13702335f57801d459f8c3818152c7",
        "license": "cc-by-sa-4.0",
        "note": "GPT-4o-generated native Urdu instructions (Alif-1.0 project)",
    },
    "CohereLabs/aya_dataset": {
        "revision": "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
        "license": "apache-2.0",
        "note": "human-written; Urdu rows of the train split",
    },
    "ai4bharat/indic-align": {
        "revision": "032b6a9070e7f85f1a38e0506419f4590a20455a",
        "license": "cc-by-4.0",
        "note": "Dolly/OpenAssistant/WikiHow machine-translated with IndicTrans2 (urd_Arab column)",
    },
    "uqa/UQA": {
        "revision": "92455d5936280a83aa750edb12753f4a95488b7c",
        "license": "cc-by-4.0",
        "note": "SQuAD 2.0 translated into Urdu; answerable questions only",
    },
    "csebuetnlp/xlsum": {
        "revision": "30fece425f9a3866e04321773ca7a80056d55ca6",
        "license": "cc-by-nc-sa-4.0",
        "note": "BBC articles + one/two-sentence summaries; train split only",
    },
    "databricks/databricks-dolly-15k": {
        "revision": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        "license": "cc-by-sa-3.0",
        "note": "human-written English instructions",
    },
    "HuggingFaceH4/no_robots": {
        "revision": "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b",
        "license": "cc-by-nc-4.0",
        "note": "human-written English instructions; Coding category and system-prompt chats dropped",
    },
    "yahma/alpaca-cleaned": {
        "revision": "12567cabf869d7c92e573c7c783905fc160e9639",
        "license": "cc-by-4.0",
        "note": "cleaned Stanford Alpaca (text-davinci-003 generated); code examples dropped",
    },
    "rajpurkar/squad": {
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "license": "cc-by-sa-4.0",
        "note": "SQuAD 1.1 train; one question per paragraph",
    },
}


def hub_file(repo: str, filename: str) -> str:
    """Download (or reuse from the HF cache) one file of a dataset at its pinned revision."""
    return hf_hub_download(repo, filename, repo_type="dataset", revision=SOURCES[repo]["revision"])


# ----------------------------------------------------------------------------------------
# Text checks
# ----------------------------------------------------------------------------------------
ARABIC_LETTER = regex.compile(r"[\p{Arabic}&&\p{L}]", regex.V1)
LATIN_LETTER = regex.compile(r"[\p{Latin}&&\p{L}]", regex.V1)
ANY_LETTER = regex.compile(r"\p{L}")
LATIN_WORD = regex.compile(r"^[^\p{Arabic}]*\p{Latin}[^\p{Arabic}]*$")
SENTENCE_END = regex.compile(r"[.!?۔؟]+(?=\s|$)")
REPEATED_WORD = regex.compile(r"\b(\w+)(?:\s+\1\b){3,}")
SPECIAL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
DIGITS = regex.compile(r"\d+")
URL_OR_EMAIL = regex.compile(r"https?:|www\.|\S@\S|\.com\b", regex.I)

# Assistant-identity boilerplate ("as an AI language model ...") in English and Urdu.
BOILERPLATE = regex.compile(
    r"as an ai\b|\bai (language )?model\b|\blanguage model\b|\bi am an ai\b|\bi'm an ai\b"
    r"|openai|chatgpt|\bgpt-?[34]|open ?assistant|\blaion\b|knowledge cutoff|as of my last"
    r"|اے ?آئی ماڈل|لینگویج ماڈل|زبان(ی)? کا ماڈل|لسانی ماڈل|اوپن اسسٹنٹ|مصنوعی ذہانت کا (ایک )?ماڈل"
    r"|میں ایک (اے ?آئی|AI)|بطور (اے ?آئی|AI)|براہِ? ?کرم تازہ ترین|گوگل سے رجوع",
    regex.I,
)
# Profanity/abuse (checked on English text and on the English originals of translated data;
# one OpenAssistant-T branch, for example, is a troll reply full of slurs).
PROFANITY = regex.compile(r"\b(fuck\w*|shit\w*|bitch\w*|cunt|asshole|nigg\w*|retard\w*|whore|slut)\b", regex.I)
# Trailing BBC boilerplate in XL-Sum articles ("Send your story ideas to ...@bbc.co.uk",
# "Follow BBC ... on Facebook", Urdu "related topics" link lists). The article is cut at
# the first marker found in its last 40%.
XLSUM_TAIL = regex.compile(
    r"If you have a story suggestion|Send your story ideas|Follow BBC|Why not follow BBC|Find us on Instagram"
    r"|Listen to Newsbeat|Related Internet Links|haveyoursay|contact us in the following ways"
    r"|اسی بارے میں|متعلقہ عنوانات",
    regex.I,
)
# Machine-translation artefacts: unknown-token marks left by the MT system.
MT_ARTEFACT = regex.compile(r"⁇|<unk>|\[UNK\]")
# Source code (we drop code from translated sources, where it gets mangled, and from Alpaca:
# coding is not a target task and a 0.5B model has little capacity to spare).
CODE = regex.compile(
    r"```|\bdef \w+\s*\(|^\s*(import|from) [\w.]+|#include|\bprint\(|console\.log|\bfunction\s*\w*\s*\("
    r"|</\w+>|\bpublic (static|class)\b|\bSELECT\b[^\n]*\bFROM\b|;\s*$|\{\s*$",
    regex.M,
)


def script_shares(text: str) -> tuple[float, float]:
    """(Arabic-script share, Latin share) of the letters in `text`; (0, 0) if no letters."""
    n = len(ANY_LETTER.findall(text))
    if n == 0:
        return 0.0, 0.0
    return len(ARABIC_LETTER.findall(text)) / n, len(LATIN_LETTER.findall(text)) / n


def longest_latin_run(text: str) -> int:
    """Longest run of consecutive Latin-script words (detects untranslated English in Urdu)."""
    best = run = 0
    for w in text.split():
        if LATIN_WORD.match(w):
            run += 1
            best = max(best, run)
        elif ANY_LETTER.search(w):
            run = 0
    return best


def is_urdu(text: str, min_share: float) -> bool:
    """True if >= min_share of the letters are Arabic-script. Text without any letters
    (an answer like "1,200" or "92%") is language-neutral and passes."""
    if not ANY_LETTER.search(text):
        return True
    return script_shares(text)[0] >= min_share


def is_english(text: str, min_share: float) -> bool:
    """True if >= min_share of the letters are Latin; letter-free text passes (see is_urdu)."""
    if not ANY_LETTER.search(text):
        return True
    return script_shares(text)[1] >= min_share


def n_sentences(text: str) -> int:
    return max(1, len(SENTENCE_END.findall(text.strip())) or 1)


def stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "big")


def pick(templates: list[str], key: str) -> str:
    """Deterministic template choice from the example id (independent of processing order)."""
    return templates[stable_hash(key) % len(templates)]


def norm_key(text: str) -> str:
    """Key for exact-duplicate detection: normalised, case-folded, whitespace-collapsed."""
    return " ".join(normalize_text(text).casefold().split())


# ----------------------------------------------------------------------------------------
# Templates (Urdu templates for Urdu-input tasks, English for English-input tasks)
# ----------------------------------------------------------------------------------------
T_QA_UR = [
    "درج ذیل متن پڑھ کر سوال کا جواب دیں۔\n\nمتن:\n{context}\n\nسوال: {question}",
    "{context}\n\nاوپر دیے گئے اقتباس کی روشنی میں اس سوال کا جواب دیں: {question}",
    "اقتباس:\n{context}\n\nسوال: {question}\nاس اقتباس کی مدد سے مختصر جواب دیں۔",
    "سوال: {question}\n\nنیچے دیے گئے متن میں سے اس سوال کا جواب تلاش کریں۔\n\n{context}",
    "اس پیراگراف کو غور سے پڑھیں:\n\n{context}\n\nاب بتائیں: {question}",
]
T_QA_EN = [
    "Read the passage below and answer the question.\n\nPassage:\n{context}\n\nQuestion: {question}",
    "{context}\n\nBased on the passage above, answer this question: {question}",
    "Context: {context}\n\nQuestion: {question}\nAnswer briefly, using the context.",
    "Question: {question}\n\nFind the answer in the text below.\n\n{context}",
    "Here is a paragraph:\n\n{context}\n\nUsing only this paragraph, answer: {question}",
]
T_SUM_UR = {
    "any": [
        "درج ذیل خبر کا مختصر خلاصہ لکھیں۔\n\n{text}",
        "اس مضمون کا خلاصہ اردو میں بیان کریں:\n\n{text}",
        "{text}\n\nاوپر دی گئی تحریر کا خلاصہ چند الفاظ میں پیش کریں۔",
        "نیچے دی گئی خبر پڑھیں اور اس کا مرکزی خیال مختصراً بیان کریں۔\n\n{text}",
        "اس خبر کا لبِ لباب کیا ہے؟ مختصر جواب دیں۔\n\n{text}",
        "خلاصہ لکھیں:\n\n{text}",
    ],
    1: [
        "درج ذیل خبر کا خلاصہ ایک جملے میں لکھیں۔\n\n{text}",
        "{text}\n\nاس متن کا خلاصہ صرف ایک جملے میں کریں۔",
        "اس تحریر کا مرکزی نکتہ ایک جملے میں بیان کریں:\n\n{text}",
    ],
    2: [
        "درج ذیل خبر کا خلاصہ دو جملوں میں لکھیں۔\n\n{text}",
        "{text}\n\nاوپر دی گئی خبر کا دو جملوں میں خلاصہ کریں۔",
    ],
}
T_SUM_EN = {
    "any": [
        "Summarize the following article briefly.\n\n{text}",
        "Write a short summary of this news report:\n\n{text}",
        "{text}\n\nWhat is the main point of the article above? Answer briefly.",
        "Give a concise summary of the text below.\n\n{text}",
        "Provide a brief summary of this article.\n\n{text}",
        "Summarize:\n\n{text}",
    ],
    1: [
        "Summarize the following article in one sentence.\n\n{text}",
        "{text}\n\nSum up the article above in a single sentence.",
        "In one sentence, what is this news story about?\n\n{text}",
    ],
    2: [
        "Summarize this article in two sentences.\n\n{text}",
        "{text}\n\nSummarize the passage above in two sentences.",
    ],
}
T_TR_EN_UR = [  # English instruction, names Urdu as the target
    "Translate the following text into Urdu:\n\n{src}",
    "Translate into Urdu:\n\n{src}",
    "Please translate this into Urdu.\n\n{src}",
    "What is the Urdu translation of the following?\n\n{src}",
    "{src}\n\nTranslate the text above into Urdu.",
    "Render the following English text in Urdu:\n\n{src}",
]
T_TR_UR_EN = [  # Urdu instruction, names English as the target
    "درج ذیل متن کا انگریزی میں ترجمہ کریں:\n\n{src}",
    "انگریزی میں ترجمہ کریں:\n\n{src}",
    "اس عبارت کا انگریزی ترجمہ لکھیں۔\n\n{src}",
    "{src}\n\nاوپر دی گئی عبارت کا انگریزی میں ترجمہ کیجیے۔",
    "براہِ کرم اس اردو تحریر کا انگریزی ترجمہ کر دیں:\n\n{src}",
    "اس کا انگریزی ترجمہ کیا ہوگا؟\n\n{src}",
]


def fill_summary(templates: dict, summary: str, text: str, key: str) -> str:
    """Use a length-specific template when the reference has 1 or 2 sentences (half the time)."""
    n = n_sentences(summary)
    pool = templates["any"]
    if n in templates and stable_hash(key + "#len") % 2 == 0:
        pool = templates[n]
    return pick(pool, key).format(text=text)


# ----------------------------------------------------------------------------------------
# Candidates and buckets
# ----------------------------------------------------------------------------------------
@dataclass
class Cand:
    id: str
    messages: list[dict]
    lang: str  # "ur" | "en" | "en-ur" | "ur-en" (response language / direction)
    task: str  # "instruct" | "qa" | "summarization" | "translation"
    source: str  # Hub id of the source dataset
    src: str | None = None  # for translation: the text being translated (language-checked)
    aux: str = ""  # extra text checked for code/boilerplate (e.g. the English original)
    group: str | None = None  # source document; a document is used by at most one example
    context: str | None = None  # for extractive QA: the passage the answer must occur in


@dataclass
class Bucket:
    name: str
    quota: int  # 0 = take everything that passes
    load: Callable[[], list[Cand]]
    min_resp_chars: int = 10
    no_code: bool = False
    one_per_group: bool = False  # e.g. one question per QA paragraph
    exclusive_groups: bool = False  # reserve this bucket's documents against later buckets
    max_resp_ratio: tuple[float, float] | None = None  # translation length-ratio bounds
    mt_pair_checks: bool = False  # machine-translated pairs: numbers must match, no URLs/e-mails


# ---- loaders ------------------------------------------------------------------------------
def load_lt() -> pd.DataFrame:
    df = pd.read_parquet(hub_file("large-traversaal/urdu-instruct", "data/train-00000-of-00001.parquet"))
    df["row"] = range(len(df))
    return df


_LT_CACHE: dict[str, pd.DataFrame] = {}


def lt_rows(categories: Iterable[str]) -> pd.DataFrame:
    if "df" not in _LT_CACHE:
        _LT_CACHE["df"] = load_lt()
    df = _LT_CACHE["df"]
    return df[df.category.isin(list(categories))]


def lt_instruct(categories: list[str], task: str) -> Callable[[], list[Cand]]:
    def load() -> list[Cand]:
        out = []
        for r in lt_rows(categories).itertuples():
            answer = r.output
            if r.category == "reasoning":
                # The dataset marks steps with English "Reasoning:"/"Answer:"; use Urdu labels.
                answer = answer.replace("Reasoning:", "حل:").replace("Answer:", "جواب:")
            out.append(Cand(
                id=f"lt-{r.category}-{r.row:05d}",
                messages=[{"role": "user", "content": r.instruction}, {"role": "assistant", "content": answer}],
                lang="ur", task=task, source="large-traversaal/urdu-instruct",
            ))
        return out
    return load


QUOTED = regex.compile(r"['\"‘“«](.+)['\"’”»]\s*\.?\s*$", regex.S)


def lt_translation(direction: str) -> Callable[[], list[Cand]]:
    """Translation rows keep their own (mixed English/Urdu) instructions; direction from the answer."""
    def load() -> list[Cand]:
        out = []
        for r in lt_rows(["translation"]).itertuples():
            ar, la = script_shares(r.output)
            d = "en-ur" if ar > la else "ur-en"
            if d != direction:
                continue
            m = QUOTED.search(r.instruction)
            src = m.group(1) if m else r.instruction.split(":", 1)[-1]
            out.append(Cand(
                id=f"lt-translation-{r.row:05d}",
                messages=[{"role": "user", "content": r.instruction}, {"role": "assistant", "content": r.output}],
                lang=d, task="translation", source="large-traversaal/urdu-instruct", src=src,
            ))
        return out
    return load


def load_aya_ur() -> list[Cand]:
    df = pd.read_parquet(hub_file("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet"))
    df["row"] = range(len(df))
    out = []
    for r in df[df.language == "Urdu"].itertuples():
        out.append(Cand(
            id=f"aya-ur-{r.row:06d}",
            messages=[{"role": "user", "content": r.inputs}, {"role": "assistant", "content": r.targets}],
            lang="ur", task="instruct", source="CohereLabs/aya_dataset",
        ))
    return out


_DOLLY: dict[str, pd.DataFrame] = {}


def dolly() -> pd.DataFrame:
    if "df" not in _DOLLY:
        df = pd.read_json(hub_file("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl"), lines=True)
        df["row"] = range(len(df))
        df["context"] = df["context"].fillna("")
        _DOLLY["df"] = df
    return _DOLLY["df"]


def indicalign_dolly() -> pd.DataFrame:
    """IndicAlign Dolly-T joined to the original Dolly rows (category, context, row id).

    IndicAlign dropped Dolly's `context` field, so rows that had a context ("Based on the
    passage above ...") are unusable as instructions; the join lets us exclude them.
    """
    if "ia" in _DOLLY:
        return _DOLLY["ia"]
    ia = pd.read_parquet(hub_file("ai4bharat/indic-align", "indicalign-instruct/dolly/Dolly.parquet"),
                         columns=["doc_id", "eng_Latn", "urd_Arab"])
    d = dolly()
    key = d.instruction.str.strip() + "\x00" + d.response.str.strip()
    d = d.assign(key=key).drop_duplicates("key", keep=False).set_index("key")
    rows = []
    for r in ia.itertuples():
        if r.urd_Arab is None or len(r.urd_Arab) != 1 or len(r.eng_Latn) != 1:
            continue
        en_q, en_a = (str(x).strip() for x in r.eng_Latn[0])
        ur_q, ur_a = (str(x).strip() for x in r.urd_Arab[0])
        k = en_q + "\x00" + en_a
        if k not in d.index:
            continue
        o = d.loc[k]
        rows.append({"doc_id": r.doc_id, "row": int(o.row), "category": o.category,
                     "has_context": bool(str(o.context).strip()), "en_q": en_q, "en_a": en_a,
                     "ur_q": ur_q, "ur_a": ur_a})
    _DOLLY["ia"] = pd.DataFrame(rows)
    return _DOLLY["ia"]


def ia_translation(direction: str) -> Callable[[], list[Cand]]:
    """English Dolly text <-> its IndicTrans2 Urdu translation, wrapped in templates.

    Each Dolly row goes to one direction only (hash parity) and contributes one segment:
    the response if it is 40-700 characters, else the instruction if 25-400 characters.
    """
    def load() -> list[Cand]:
        out = []
        for r in indicalign_dolly().itertuples():
            if r.has_context:
                continue
            d = "en-ur" if stable_hash(f"dolly-{r.row}") % 2 == 0 else "ur-en"
            if d != direction:
                continue
            if 40 <= len(r.en_a) <= 700:
                en, ur, part = r.en_a, r.ur_a, "a"
            elif 25 <= len(r.en_q) <= 400:
                en, ur, part = r.en_q, r.ur_q, "q"
            else:
                continue
            cid = f"iadolly-tr-{r.row:05d}{part}"
            if d == "en-ur":
                prompt, answer, src = pick(T_TR_EN_UR, cid).format(src=en), ur, en
            else:
                prompt, answer, src = pick(T_TR_UR_EN, cid).format(src=ur), en, ur
            out.append(Cand(
                id=cid, messages=[{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
                lang=d, task="translation", source="ai4bharat/indic-align", src=src, aux=en,
                group=f"dolly-{r.row}",
            ))
        return out
    return load


def load_ia_dolly_ur() -> list[Cand]:
    task_of = {"open_qa": "qa", "general_qa": "qa", "brainstorming": "instruct",
               "creative_writing": "instruct", "classification": "instruct"}
    out = []
    for r in indicalign_dolly().itertuples():
        if r.has_context or r.category not in task_of:
            continue
        out.append(Cand(
            id=f"iadolly-ur-{r.row:05d}",
            messages=[{"role": "user", "content": r.ur_q}, {"role": "assistant", "content": r.ur_a}],
            lang="ur", task=task_of[r.category], source="ai4bharat/indic-align",
            aux=r.en_q + "\n" + r.en_a, group=f"dolly-{r.row}",
        ))
    return out


def ia_conversations(path: str, prefix: str) -> Callable[[], list[Cand]]:
    """IndicAlign multi-turn sets (OpenAssistant-T, WikiHow): urd_Arab = [[user, assistant], ...]."""
    def load() -> list[Cand]:
        df = pd.read_parquet(hub_file("ai4bharat/indic-align", path), columns=["doc_id", "eng_Latn", "urd_Arab"])
        out = []
        for r in df.itertuples():
            if r.urd_Arab is None or len(r.urd_Arab) == 0:
                continue
            msgs = []
            for turn in r.urd_Arab:
                msgs += [{"role": "user", "content": str(turn[0])}, {"role": "assistant", "content": str(turn[1])}]
            eng = "\n".join(str(x) for turn in (r.eng_Latn if r.eng_Latn is not None else []) for x in turn)
            out.append(Cand(id=f"{prefix}-{r.doc_id}", messages=msgs, lang="ur", task="instruct",
                            source="ai4bharat/indic-align", aux=eng))
        return out
    return load


def load_uqa() -> list[Cand]:
    df = pd.read_parquet(hub_file("uqa/UQA", "data/train-00000-of-00001-bac007e8ca719235.parquet"))
    out = []
    for r in df.itertuples():
        if r.is_impossible or not str(r.answer).strip():
            continue
        cid = f"uqa-{r.id}"
        out.append(Cand(
            id=cid,
            messages=[{"role": "user", "content": pick(T_QA_UR, cid).format(context=r.context, question=r.question)},
                      {"role": "assistant", "content": r.answer}],
            lang="ur", task="qa", source="uqa/UQA",
            group=f"uqa-ctx-{stable_hash(r.context)}", context=r.context,
        ))
    return out


def xlsum(lang: str) -> Callable[[], list[Cand]]:
    name = {"ur": "urdu", "en": "english"}[lang]
    templates = {"ur": T_SUM_UR, "en": T_SUM_EN}[lang]

    def load() -> list[Cand]:
        path = hub_file("csebuetnlp/xlsum", f"data/{name}_XLSum_v2.0.tar.bz2")
        out = []
        with tarfile.open(path, "r:bz2") as tar:
            f = tar.extractfile(f"./{name}_train.jsonl")
            if f is None:
                raise RuntimeError(f"{name}_train.jsonl missing from {path}")
            for line in f:
                d = json.loads(line)
                text, summary = d["text"].strip(), d["summary"].strip()
                cut = XLSUM_TAIL.search(text, pos=int(0.6 * len(text)))  # tail markers only
                if cut:
                    text = text[: cut.start()].rstrip()
                # Cheap pre-filter: anything this long cannot fit in 1024 tokens anyway.
                if len(text) > 4500 or len(text) < 300:
                    continue
                cid = f"xlsum-{lang}-{d['id']}"
                out.append(Cand(
                    id=cid,
                    messages=[{"role": "user", "content": fill_summary(templates, summary, text, cid)},
                              {"role": "assistant", "content": summary}],
                    lang=lang, task="summarization", source="csebuetnlp/xlsum",
                ))
        return out
    return load


def load_dolly_en() -> list[Cand]:
    task_of = {"open_qa": "qa", "general_qa": "qa", "closed_qa": "qa", "summarization": "summarization"}
    out = []
    for r in dolly().itertuples():
        cid = f"dolly-en-{r.row:05d}"
        instr, ctx = r.instruction.strip(), str(r.context).strip()
        if ctx:
            prompt = f"{instr}\n\n{ctx}" if stable_hash(cid) % 2 == 0 else f"{ctx}\n\n{instr}"
        else:
            prompt = instr
        out.append(Cand(
            id=cid, messages=[{"role": "user", "content": prompt}, {"role": "assistant", "content": r.response}],
            lang="en", task=task_of.get(r.category, "instruct"), source="databricks/databricks-dolly-15k",
            group=f"dolly-{r.row}",
        ))
    return out


def load_no_robots() -> list[Cand]:
    df = pd.read_parquet(hub_file("HuggingFaceH4/no_robots", "data/train-00000-of-00001.parquet"))
    task_of = {"Open QA": "qa", "Closed QA": "qa", "Summarize": "summarization"}
    out = []
    for r in df.itertuples():
        msgs = [{"role": m["role"], "content": m["content"]} for m in r.messages]
        # No system prompts in this project, and dropping a persona prompt would change
        # the meaning of the chat, so those conversations are skipped entirely.
        if r.category == "Coding" or any(m["role"] == "system" for m in msgs):
            continue
        out.append(Cand(id=f"norobots-{r.prompt_id[:16]}", messages=msgs, lang="en",
                        task=task_of.get(r.category, "instruct"), source="HuggingFaceH4/no_robots"))
    return out


def load_alpaca() -> list[Cand]:
    data = json.load(open(hub_file("yahma/alpaca-cleaned", "alpaca_data_cleaned.json"), encoding="utf-8"))
    out = []
    for i, d in enumerate(data):
        prompt = d["instruction"].strip() + (f"\n\n{d['input'].strip()}" if d["input"].strip() else "")
        out.append(Cand(id=f"alpaca-{i:05d}",
                        messages=[{"role": "user", "content": prompt}, {"role": "assistant", "content": d["output"]}],
                        lang="en", task="instruct", source="yahma/alpaca-cleaned"))
    return out


def load_squad() -> list[Cand]:
    df = pd.read_parquet(hub_file("rajpurkar/squad", "plain_text/train-00000-of-00001.parquet"))
    out = []
    for r in df.itertuples():
        answer = r.answers["text"][0]
        cid = f"squad-{r.id}"
        out.append(Cand(
            id=cid,
            messages=[{"role": "user", "content": pick(T_QA_EN, cid).format(context=r.context, question=r.question.strip())},
                      {"role": "assistant", "content": answer}],
            lang="en", task="qa", source="rajpurkar/squad", group=f"squad-ctx-{stable_hash(r.context)}",
            context=r.context,
        ))
    return out


# ---- the mix (priority order) -------------------------------------------------------------
BUCKETS = [
    # translation (13%): en->ur and ur->en, half native short sentences, half paragraph pairs
    Bucket("ia_translation_en_ur", 1850, ia_translation("en-ur"), min_resp_chars=10, no_code=True,
           exclusive_groups=True, max_resp_ratio=(0.7, 1.6), mt_pair_checks=True),
    Bucket("ia_translation_ur_en", 1850, ia_translation("ur-en"), min_resp_chars=10, no_code=True,
           exclusive_groups=True, max_resp_ratio=(0.6, 1.45), mt_pair_checks=True),
    Bucket("lt_translation_en_ur", 1800, lt_translation("en-ur"), min_resp_chars=3),
    Bucket("lt_translation_ur_en", 1800, lt_translation("ur-en"), min_resp_chars=3),
    # Urdu instructions / QA (~40%)
    Bucket("ia_dolly_ur", 3000, load_ia_dolly_ur, min_resp_chars=2, no_code=True, exclusive_groups=True),
    Bucket("lt_qa", 6000, lt_instruct(["qa"], "qa"), min_resp_chars=2),
    Bucket("lt_generation", 4500, lt_instruct(["generation"], "instruct"), min_resp_chars=20),
    Bucket("lt_reasoning", 2000, lt_instruct(["reasoning"], "instruct"), min_resp_chars=2),
    Bucket("lt_classification", 1500, lt_instruct(["classification", "sentiment"], "instruct")),
    Bucket("lt_ethics", 800, lt_instruct(["ethics"], "instruct"), min_resp_chars=20),
    Bucket("aya_ur", 0, load_aya_ur, min_resp_chars=2),
    Bucket("ia_oasst_ur", 1500, ia_conversations("indicalign-instruct/oasst/oasst.parquet", "iaoasst"),
           min_resp_chars=20, no_code=True),
    Bucket("ia_wikihow_ur", 800, ia_conversations("indicalign-instruct/wikihow/wiki_how.parquet", "iawikihow"),
           min_resp_chars=50, no_code=True),
    Bucket("uqa_ur", 2500, load_uqa, min_resp_chars=1, one_per_group=True),
    # summarization (~14%)
    Bucket("xlsum_ur", 4000, xlsum("ur"), min_resp_chars=20),
    Bucket("xlsum_en", 3400, xlsum("en"), min_resp_chars=20),
    # English instructions / QA (~33%)
    Bucket("dolly_en", 6000, load_dolly_en, min_resp_chars=2),
    Bucket("no_robots_en", 6000, load_no_robots, min_resp_chars=10),
    Bucket("alpaca_en", 4000, load_alpaca, min_resp_chars=10, no_code=True),
    Bucket("squad_en", 2500, load_squad, min_resp_chars=1, one_per_group=True),
]


# ----------------------------------------------------------------------------------------
# Filtering
# ----------------------------------------------------------------------------------------
@dataclass
class EvalExclusion:
    exact: set[str] = field(default_factory=set)  # normalised full prompts
    payloads: list[str] = field(default_factory=list)  # the text body of each eval prompt


def load_eval_exclusion(path: str | None) -> tuple[EvalExclusion, dict]:
    ex = EvalExclusion()
    if not path:
        return ex, {"file": None, "found": False, "n_prompts": 0}
    p = Path(path)
    if not p.is_absolute():
        p = (Path.cwd() / p) if (Path.cwd() / p).exists() else REPO_ROOT / p
    if not p.exists():
        print(f"WARNING: --exclude-prompts file {path} does not exist; no evaluation prompts excluded.",
              file=sys.stderr)
        return ex, {"file": str(path), "found": False, "n_prompts": 0}
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        prompt = json.loads(line)["prompt"]
        n += 1
        ex.exact.add(norm_key(prompt))
        # The passage/sentence inside the prompt (the longest paragraph), to catch the same
        # text wrapped in a different instruction.
        body = max(normalize_text(prompt).split("\n"), key=len)
        if len(body) >= 30:
            ex.payloads.append(" ".join(body.casefold().split()))
    return ex, {"file": str(path), "found": True, "n_prompts": n, "n_payloads": len(ex.payloads)}


def cheap_reject(c: Cand, b: Bucket, ex: EvalExclusion) -> str | None:
    """Return the name of the first filter `c` fails (None if it passes). Texts are normalised."""
    users = [m["content"] for m in c.messages if m["role"] == "user"]
    answers = [m["content"] for m in c.messages if m["role"] == "assistant"]
    roles = [m["role"] for m in c.messages]
    if not roles or roles[0] != "user" or roles[-1] != "assistant" or any(
            roles[i] == roles[i + 1] for i in range(len(roles) - 1)):
        return "malformed"
    if any(not t.strip() for t in users + answers):
        return "empty"
    if min(len(a) for a in answers) < b.min_resp_chars:
        return "too_short"
    alltext = "\n".join(users + answers)
    if any(s in alltext for s in SPECIAL_TOKENS):
        return "special_token"
    if any(BOILERPLATE.search(a) for a in answers) or BOILERPLATE.search(c.aux or ""):
        return "boilerplate"
    if any(len(u) < 8 for u in users):  # e.g. Dolly's junk prompt "test"
        return "too_short"
    if PROFANITY.search(alltext) or PROFANITY.search(c.aux or ""):
        return "profanity"
    if b.no_code and (CODE.search(alltext) or CODE.search(c.aux or "")):
        return "code"
    if MT_ARTEFACT.search(alltext) or REPEATED_WORD.search(alltext):
        return "mt_artefact"
    # The same long line twice in one reply: an MT/generation loop or a scraping glitch. Not
    # applied to English sources, where it is usually a song chorus or a repeated list header.
    for a in (answers if c.lang != "en" else []):
        lines = [ln.strip() for ln in a.split("\n") if len(ln.strip()) >= 15]
        if len(lines) != len(set(lines)):
            return "repeated_line"
    if c.context is not None and answers[0] not in c.context:
        return "answer_not_in_context"

    # Language / script consistency.
    if c.lang == "ur":
        if not all(is_urdu(a, 0.85) for a in answers):
            return "lang_mismatch"
        if not all(is_urdu(u, 0.5) for u in users):
            return "lang_mismatch"
        if any(longest_latin_run(t) >= 5 for t in users + answers):
            return "english_leftover"
    elif c.lang == "en":
        if not all(is_english(a, 0.95) for a in answers) or not all(is_english(u, 0.9) for u in users):
            return "lang_mismatch"
    elif c.lang in ("en-ur", "ur-en") and not all(ANY_LETTER.search(a) for a in answers):
        return "lang_mismatch"  # a "translation" of a bare list of numbers
    elif c.lang == "en-ur":
        if not all(is_urdu(a, 0.85) for a in answers) or (c.src is not None and not is_english(c.src, 0.9)):
            return "lang_mismatch"
        if any(longest_latin_run(a) >= 4 for a in answers):
            return "english_leftover"
    elif c.lang == "ur-en":
        if not all(is_english(a, 0.95) for a in answers) or (c.src is not None and not is_urdu(c.src, 0.85)):
            return "lang_mismatch"
        if c.src is not None and longest_latin_run(c.src) >= 4:
            return "english_leftover"
    else:
        raise ValueError(f"bad lang {c.lang!r} for {c.id}")
    if c.source == "uqa/UQA" and script_shares(users[0])[1] > 0.1:  # context partly untranslated
        return "english_leftover"

    if b.max_resp_ratio is not None and c.src:
        ratio = len(answers[0]) / max(1, len(c.src))
        if not b.max_resp_ratio[0] <= ratio <= b.max_resp_ratio[1]:
            return "length_ratio"
    if b.mt_pair_checks and c.src:
        # Numbers must survive translation (normalize_text maps Urdu digits to ASCII), and
        # the MT system mangles URLs and e-mail addresses ("hotmail۔کام"), so skip those.
        if sorted(DIGITS.findall(c.src)) != sorted(DIGITS.findall(answers[0])):
            return "number_mismatch"
        if URL_OR_EMAIL.search(c.src + " " + answers[0] + " " + c.aux):
            return "url_or_email"

    keys = [norm_key(u) for u in users]
    if any(k in ex.exact for k in keys):
        return "eval_overlap_exact"
    if ex.payloads:
        folded = " ".join(" ".join(users).casefold().split())
        if any(p in folded for p in ex.payloads):
            return "eval_overlap_substring"
    return None


def normalise(c: Cand) -> Cand:
    c.messages = [{"role": m["role"], "content": normalize_text(m["content"])} for m in c.messages]
    if c.src is not None:
        c.src = normalize_text(c.src)
    c.aux = normalize_text(c.aux) if c.aux else ""
    if c.context is not None:
        c.context = normalize_text(c.context)
    return c


def token_lengths(tok, convs: list[list[dict]]) -> list[int]:
    if not convs:  # the tokenizer fails on an empty batch
        return []
    texts = [build_prompt(m, add_generation_prompt=False) for m in convs]
    return [len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]]


def run_bucket(b: Bucket, tok, ex: EvalExclusion, seen_prompts: set[str], used_groups: set[str],
               max_tokens: int, seed: int) -> tuple[list[dict], dict]:
    """Select up to `b.quota` examples from bucket `b` (all passing ones if quota is 0).

    Candidates are shuffled first and then normalised/filtered lazily, so large sources
    (e.g. 300k English XL-Sum articles) are only processed until the quota is filled.
    Filter counts therefore refer to the candidates examined, not to the whole source.
    """
    t0 = time.time()
    cands = b.load()
    ids = [c.id for c in cands]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"bucket {b.name}: duplicate candidate ids")
    cands.sort(key=lambda c: c.id)
    random.Random(f"{seed}-{b.name}").shuffle(cands)

    removed: Counter = Counter()
    selected: list[tuple[Cand, int]] = []
    groups_here: set[str] = set()
    quota = b.quota or len(cands)
    examined = passed = 0
    pending: list[Cand] = []

    def flush() -> None:
        """Token-count the pending candidates and select in order until the quota is full."""
        for c, n_tok in zip(pending, token_lengths(tok, [c.messages for c in pending])):
            if len(selected) >= quota:
                break
            key = "\n\x00".join(norm_key(m["content"]) for m in c.messages if m["role"] == "user")
            if key in seen_prompts:
                removed["duplicate_prompt"] += 1
            elif b.one_per_group and c.group in groups_here:
                removed["same_document"] += 1
            elif n_tok > max_tokens:
                removed["too_long"] += 1
            else:
                seen_prompts.add(key)
                if c.group is not None:
                    groups_here.add(c.group)
                selected.append((c, n_tok))
        pending.clear()

    for c in cands:
        if len(selected) >= quota:
            break
        examined += 1
        c = normalise(c)
        reason = cheap_reject(c, b, ex)
        if reason is None and c.group is not None and c.group in used_groups:
            reason = "document_used_elsewhere"
        if reason:
            removed[reason] += 1
            continue
        passed += 1
        pending.append(c)
        # Only fetch as many as could still be needed (x1.5 for later rejections), max 512.
        if len(pending) >= min(512, max(16, int(1.5 * (quota - len(selected))))):
            flush()
    flush()

    if b.exclusive_groups:
        used_groups |= groups_here
    if b.quota and len(selected) < b.quota:
        print(f"  NOTE: bucket {b.name} filled {len(selected)}/{b.quota} (ran out of clean candidates)")

    rows = [{"id": c.id, "messages": c.messages, "lang": c.lang, "task": c.task, "source": c.source,
             "_bucket": b.name, "_tokens": n} for c, n in selected]
    stats = {"candidates": len(cands), "examined": examined, "passed_text_filters": passed,
             "selected": len(selected), "quota": b.quota or None, "removed": dict(sorted(removed.items())),
             "seconds": round(time.time() - t0, 1)}
    print(f"  {b.name:22s} cand={len(cands):7d} examined={examined:7d} selected={len(selected):6d}"
          f"  removed={dict(removed.most_common(5))}  ({stats['seconds']}s)", flush=True)
    return rows, stats


# ----------------------------------------------------------------------------------------
# Split, statistics, output
# ----------------------------------------------------------------------------------------
def stratified_val(rows: list[dict], val_size: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Largest-remainder allocation of `val_size` over (lang, task) strata, random within each."""
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        strata[(r["lang"], r["task"])].append(r)
    total = len(rows)
    raw = {k: val_size * len(v) / total for k, v in strata.items()}
    alloc = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - alloc[k], k), reverse=True)[: val_size - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(f"{seed}-val")
    val_ids: set[str] = set()
    for k in sorted(strata):
        val_ids.update(r["id"] for r in rng.sample(strata[k], alloc[k]))
    train = [r for r in rows if r["id"] not in val_ids]
    val = [r for r in rows if r["id"] in val_ids]
    return train, val


def length_stats(xs: list[int]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return {"n": len(s), "mean": round(statistics.fmean(s), 1), "median": q(0.5), "p90": q(0.9),
            "p99": q(0.99), "max": s[-1], "total": sum(s)}


def split_stats(rows: list[dict]) -> dict:
    by = lambda f: dict(sorted(Counter(f(r) for r in rows).items()))  # noqa: E731
    tokens_by = defaultdict(list)
    for r in rows:
        tokens_by[f"{r['lang']}/{r['task']}"].append(r["_tokens"])
    return {
        "n": len(rows),
        "by_lang": by(lambda r: r["lang"]),
        "by_task": by(lambda r: r["task"]),
        "by_lang_task": by(lambda r: f"{r['lang']}/{r['task']}"),
        "by_source": by(lambda r: r["source"]),
        "by_bucket": by(lambda r: r["_bucket"]),
        "multi_turn": sum(1 for r in rows if len(r["messages"]) > 2),
        "response_language_share": {
            "urdu": round(sum(r["lang"] in ("ur", "en-ur") for r in rows) / max(1, len(rows)), 4),
            "english": round(sum(r["lang"] in ("en", "ur-en") for r in rows) / max(1, len(rows)), 4),
        },
        "tokens_all": length_stats([r["_tokens"] for r in rows]),
        "tokens_by_lang_task": {k: length_stats(v) for k, v in sorted(tokens_by.items())},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "messages", "lang", "task", "source")},
                               ensure_ascii=False) + "\n")


def print_summary(train: list[dict], val: list[dict]) -> None:
    n = len(train)
    print(f"\n=== SFT dataset: {n} train, {len(val)} val ===")
    print(f"{'lang/task':24s} {'train':>7s} {'share':>7s} {'val':>5s}")
    tr, va = Counter(f"{r['lang']}/{r['task']}" for r in train), Counter(f"{r['lang']}/{r['task']}" for r in val)
    for k in sorted(tr):
        print(f"{k:24s} {tr[k]:7d} {100 * tr[k] / n:6.1f}% {va[k]:5d}")
    print(f"\n{'bucket':24s} {'train':>7s} {'share':>7s}")
    for k, v in sorted(Counter(r["_bucket"] for r in train).items(), key=lambda kv: -kv[1]):
        print(f"{k:24s} {v:7d} {100 * v / n:6.1f}%")
    ur = sum(r["lang"] in ("ur", "en-ur") for r in train)
    print(f"\nresponses in Urdu: {100 * ur / n:.1f}%   in English: {100 * (n - ur) / n:.1f}%")
    toks = [r["_tokens"] for r in train]
    print(f"tokens/example: mean {statistics.fmean(toks):.0f}, max {max(toks)}, total {sum(toks):,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", "--out-dir", default="/workspace/data/sft")
    ap.add_argument("--stats_out", "--stats-out", default=str(REPO_ROOT / "results" / "sft_stats.json"))
    ap.add_argument("--exclude_prompts", "--exclude-prompts", default=str(REPO_ROOT / "eval" / "prompts.jsonl"),
                    help="eval prompts JSONL; training examples whose user message matches one (after "
                         "normalisation) are removed. A missing file only gives a warning. '' disables.")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--max_tokens", "--max-tokens", type=int, default=1024)
    ap.add_argument("--val_size", "--val-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # imported late: slow import

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ex, ex_info = load_eval_exclusion(args.exclude_prompts or None)
    print(f"eval exclusion: {ex_info}")

    seen_prompts: set[str] = set()
    used_groups: set[str] = set()
    pool: list[dict] = []
    bucket_stats = {}
    print("buckets:")
    for b in BUCKETS:
        rows, st = run_bucket(b, tok, ex, seen_prompts, used_groups, args.max_tokens, args.seed)
        pool += rows
        bucket_stats[b.name] = st

    ids = [r["id"] for r in pool]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate ids across buckets")
    if any(r["_tokens"] > args.max_tokens for r in pool):
        raise RuntimeError("an example exceeds max_tokens")

    train, val = stratified_val(pool, args.val_size, args.seed)
    random.Random(f"{args.seed}-train-order").shuffle(train)
    val.sort(key=lambda r: (r["lang"], r["task"], r["id"]))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)

    removed_total: Counter = Counter()
    for st in bucket_stats.values():
        removed_total.update(st["removed"])
    stats = {
        "description": "Bilingual Urdu/English SFT dataset built by scripts/data/04_build_sft_dataset.py",
        "args": vars(args),
        "tokenizer": args.tokenizer,
        "eval_exclusion": ex_info,
        "train": split_stats(train),
        "val": split_stats(val),
        "buckets": bucket_stats,
        "removed_by_filter_total": dict(sorted(removed_total.items())),
        "filter_notes": {
            "removed counts": "per bucket, over the candidates examined (in seeded random order) "
                              "before the bucket quota was filled, not over the whole source",
            "lang_mismatch": "Urdu responses need >=85% Arabic-script letters (prompts >=50%); English "
                             "responses >=95% Latin letters (prompts >=90%); translation sources checked too",
            "english_leftover": "a run of >=5 (translations: >=4) consecutive Latin-script words inside "
                                "Urdu text, or a UQA context with >10% Latin letters",
            "mt_artefact": "unknown-token marks (⁇, <unk>) or a word repeated 4+ times in a row",
            "code": "source code (only for machine-translated sources and Alpaca)",
            "boilerplate": "'as an AI language model' style assistant-identity text (English and Urdu)",
            "too_short": "reply shorter than the bucket minimum, or a user message under 8 characters",
            "profanity": "English profanity/slurs in the text or in the English original",
            "length_ratio": "translation pairs whose target/source character ratio is implausible",
            "number_mismatch / url_or_email": "machine-translated pairs whose numbers differ, or that "
                                              "contain URLs/e-mails (which the MT system mangles)",
            "repeated_line": "a reply contains the same line (>=15 chars) twice",
            "answer_not_in_context": "extractive QA answer is not a substring of its passage",
            "eval_overlap_*": "prompt equals an evaluation prompt, or contains an evaluation passage",
        },
        "sources": {k: {"hub_id": k, **v} for k, v in SOURCES.items()},
        "seconds": round(time.time() - t0, 1),
    }
    stats_path = Path(args.stats_out)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print_summary(train, val)
    print(f"\nwrote {out / 'train.jsonl'}, {out / 'val.jsonl'}, {stats_path}  ({stats['seconds']}s)")


if __name__ == "__main__":
    main()
