"""Build a translation-heavy variant of the SFT set (same size, same validation set).

About 10,000 non-translation training rows of the current SFT set (sampled proportionally over
its non-translation buckets, seeded) are replaced by clean English-Urdu parallel pairs, half
in each direction, formatted exactly like the existing translation rows: the instruction
templates (T_TR_EN_UR / T_TR_UR_EN), normalisation, text filters, id style and eval-prompt
exclusion are imported from scripts/data/04_build_sft_dataset.py. The validation file is
copied unchanged, so validation loss stays comparable with the original SFT run.

Parallel sources, in priority order (human-translated first; every file pinned to a revision):
    google/smol                     SmolSent + SmolDoc en->ur, professional human translations
                                    (CC BY 4.0); SmolDoc documents with factual errors dropped
    ...parallel-sentences-tatoeba   Tatoeba, volunteer human translations (CC BY 2.0 FR)
    ...parallel-sentences-global-voices  Global Voices news, volunteer translations (CC BY 3.0)
    ...parallel-sentences-talks     TED talk subtitles, volunteer translations (CC BY-NC-ND 4.0)
    ...parallel-sentences-opensubtitles  film subtitles (OPUS OpenSubtitles; no explicit licence),
                                    noisy alignment, capped
    ...parallel-sentences-ccmatrix  web-mined pairs (CCMatrix; no explicit licence), only the
                                    first shard, religious text dropped, capped
("..." = sentence-transformers/; those repos are parquet copies of the OPUS corpora.)
Each source has a share cap (--max-share, default 40% of the new pairs; lower for the noisy
ones). Raw OPUS-100 en-ur is not used: a sample of it is almost entirely Quran translations.

Filters (counted per source in the stats file):
    length bounds -> normalise -> the 04 text filters in BOTH directions (script/language
    shares, untranslated English runs, length ratio, numbers must match, no URLs, code,
    boilerplate, profanity, MT artefacts, eval-prompt overlap) -> religious-text filter
    (mined sources only) -> exact dedup (either side seen before, within the new pairs or in
    any existing SFT translation row) -> FLORES-200 dev/devtest and eval/prompts.jsonl exclusion
    (exact after normalisation, plus a word-overlap near-duplicate check) -> LaBSE cosine
    similarity >= --labse-threshold on the GPU (--no-labse to skip) -> Qwen token length.
FLORES is fetched here from mteb/flores (parquet, no loading script, not gated).

Directions: exactly half en->ur and half ur->en. Pairs from the non-human sources
(OpenSubtitles, CCMatrix), whose Urdu side often reads like machine translation, are used
only ur->en, so every Urdu answer the model is trained to write is a human translation; the
human-translated pairs fill the en->ur half, spread evenly over their sources.
Everything is deterministic for a given --seed (run twice and compare the sha256 values in
the stats file).

Usage (GPU box, repo root; first run downloads ~250 MB of data and the 1.9 GB LaBSE model):
    python scripts/data/05_build_sft_translation_variant.py
    python scripts/data/05_build_sft_translation_variant.py --in-dir /workspace/data/sft \\
        --out-dir /workspace/data/sft_tr --stats-out results/sft_tr_stats.json
Outputs are skipped if they exist (pass --overwrite to rebuild).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import regex

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from urdullm.normalize import normalize_text  # noqa: E402

# The 04 builder has a numeric file name, so it is loaded by path. Importing it has no side
# effects (it only defines helpers; main() runs under __name__ == "__main__").
_spec = importlib.util.spec_from_file_location("sft04", Path(__file__).with_name("04_build_sft_dataset.py"))
sft04 = importlib.util.module_from_spec(_spec)
sys.modules["sft04"] = sft04  # dataclasses look the module up while 04's classes are created
_spec.loader.exec_module(sft04)
Cand, Bucket = sft04.Cand, sft04.Bucket
pick, stable_hash, norm_key = sft04.pick, sft04.stable_hash, sft04.norm_key
T_TR_EN_UR, T_TR_UR_EN = sft04.T_TR_EN_UR, sft04.T_TR_UR_EN

# ----------------------------------------------------------------------------------------
# Sources (priority order). max_share = cap as a share of the new pairs (None = --max-share).
# ----------------------------------------------------------------------------------------
ST = "sentence-transformers/parallel-sentences-"


@dataclass
class TrSource:
    name: str  # id prefix and stats key
    repo: str
    revision: str
    license: str
    note: str
    human: bool
    max_share: float | None = None
    religious_filter: bool = False  # drop religious text (mined sources)


TR_SOURCES = [
    TrSource("smolsent", "google/smol", "fdaff3a1a019f89fa30a562a85d7c1d3e9150444", "cc-by-4.0",
             "SmolSent en->ur, professional human translation of English sentences", True),
    TrSource("smoldoc", "google/smol", "fdaff3a1a019f89fa30a562a85d7c1d3e9150444", "cc-by-4.0",
             "SmolDoc en->ur, human-translated short LLM-written documents (factuality == ok only)", True),
    TrSource("tatoeba", ST + "tatoeba", "cec1343ab5a7a8befe99af4a2d0ca847b6c84743", "cc-by-2.0-fr",
             "Tatoeba sentences, volunteer human translations", True),
    TrSource("globalvoices", ST + "global-voices", "4cc20add371f246bb1559b543f8b0dea178a1803", "cc-by-3.0",
             "Global Voices citizen-media news (OPUS GlobalVoices), volunteer translations", True),
    TrSource("ted", ST + "talks", "0c70bc6714efb1df12f8a16b9056e4653563d128", "cc-by-nc-nd-4.0",
             "TED talk subtitles (OPUS TED2020), volunteer translations", True),
    TrSource("opensubs", ST + "opensubtitles", "d86a387587ab6f2fd9ec7453b2765cec68111c87",
             "unspecified (OPUS OpenSubtitles)", "film/TV subtitles, sentence-aligned automatically", False,
             max_share=0.15, religious_filter=True),
    TrSource("ccmatrix", ST + "ccmatrix", "0c2ecfe22787e119991dbc482b776dc9aa25aa9f",
             "unspecified (OPUS CCMatrix, CommonCrawl terms)", "web-mined pairs (LASER margin), first shard only",
             False, max_share=0.30, religious_filter=True),
]
FLORES = {"repo": "mteb/flores", "revision": "69edd3336d102dd184dd531b57defac6c9c60c8f", "license": "cc-by-sa-4.0"}
LABSE = {"model": "sentence-transformers/LaBSE", "revision": "836121a0533e5664b21c7aacc5d22951f2b8b25b"}

# Religious-text markers (English side). OPUS en-ur is dominated by Quran/Bible verses; the
# human-translated sources have almost none, so the filter only runs on the mined ones.
RELIGIOUS = regex.compile(
    r"\b(allah|god|lord|prophet|apostle|messengers?|qur'?an|koran|bible|jesus|christ|jehovah|scriptures?"
    r"|verses?|believers|disbelievers|unbelievers|idolaters|hereafter|resurrection|paradise|hell|surah|sura"
    r"|psalms?|gospel|thee|thou|thy|ye|hath)\b", regex.I)
WORD = regex.compile(r"[\p{L}\p{N}]+")


@dataclass
class Pair:
    id: str
    source: str  # TrSource.name
    en: str
    ur: str
    segments: list[tuple[str, str]]  # aligned sentence pairs (LaBSE scores each, keeps the minimum)
    labse: float | None = None
    tokens: int = 0
    reject: str | None = None  # a reason known at load time


def load_pairs(s: TrSource) -> list[Pair]:
    """All raw pairs of one source (not normalised), with ids derived from the source row."""
    from datasets import load_dataset

    out = []
    if s.name == "smolsent":
        ds = load_dataset(s.repo, data_files="smolsent/en_ur.jsonl", split="train", revision=s.revision)
        for r in ds:
            out.append(Pair(f"smolsent-tr-{int(r['id']):05d}", s.name, r["src"], r["trg"], [(r["src"], r["trg"])]))
    elif s.name == "smoldoc":
        ds = load_dataset(s.repo, data_files="smoldoc/en_ur.jsonl", split="train", revision=s.revision)
        for r in ds:
            if r["factuality"] != "ok":  # the English source (LLM-written) has factual errors
                out.append(Pair(f"smoldoc-tr-{r['id']}", s.name, "", "", [], reject="smoldoc_factual_errors"))
                continue
            seps = list(r["sep"]) + [""] * len(r["srcs"])
            en = "".join(a + b for a, b in zip(r["srcs"], seps)).strip()
            ur = " ".join(t.strip() for t in r["trgs"]).strip()
            out.append(Pair(f"smoldoc-tr-{r['id']}", s.name, en, ur, list(zip(r["srcs"], r["trgs"]))))
    else:
        kw = {"data_files": "en-ur/train-00000-of-00003.parquet"} if s.name == "ccmatrix" else {"name": "en-ur"}
        ds = load_dataset(s.repo, split="train", revision=s.revision, **kw)
        width = len(str(len(ds)))
        for i, (en, ur) in enumerate(zip(ds["english"], ds["non_english"])):
            out.append(Pair(f"{s.name}-tr-{i:0{width}d}", s.name, en or "", ur or "", [(en or "", ur or "")]))
    return out


# ----------------------------------------------------------------------------------------
# Exclusion sets: FLORES, eval prompts, existing SFT translation rows
# ----------------------------------------------------------------------------------------
def words(text: str) -> list[str]:
    return WORD.findall(normalize_text(text).casefold())


class NearDupIndex:
    """Word-overlap near-duplicate check against a small reference set (FLORES + eval prompts).

    A candidate text matches a reference if their word-set Jaccard is >= 0.5, if the shorter
    one (>= 8 words) is >= 90% contained in the longer one (a lightly edited copy, or a FLORES
    sentence inside a longer document), or if the reference (>= 4 words) occurs verbatim
    inside the candidate after normalisation (short sentences inside a document). Only words
    that occur in at most 50 references are indexed, so common words do not make every pair a
    candidate match.
    """

    def __init__(self, refs: dict[str, str]):
        self.ref_words: dict[str, set[str]] = {k: set(words(v)) for k, v in refs.items()}
        self.ref_text: dict[str, str] = {k: " ".join(words(v)) for k, v in refs.items()}
        df: Counter = Counter(w for ws in self.ref_words.values() for w in ws)
        self.index: dict[str, list[str]] = defaultdict(list)
        for k, ws in self.ref_words.items():
            for w in ws:
                if df[w] <= 50:
                    self.index[w].append(k)

    def match(self, text: str) -> str | None:
        wl = words(text)
        ws = set(wl)
        if len(ws) < 3:
            return None
        joined = f" {' '.join(wl)} "
        hits = Counter(k for w in ws for k in self.index.get(w, ()))
        for k, _ in hits.most_common(20):
            rw = self.ref_words[k]
            inter = len(ws & rw)
            small = min(len(ws), len(rw))
            if inter / len(ws | rw) >= 0.5 or (small >= 8 and inter / small >= 0.9):
                return k
            if len(rw) >= 4 and f" {self.ref_text[k]} " in joined:
                return k
        return None


def load_flores() -> dict[str, str]:
    """FLORES-200 dev + devtest, English and Urdu sides: {ref id: sentence}."""
    from datasets import load_dataset

    ds = load_dataset(FLORES["repo"], data_files={"dev": "dev.parquet", "devtest": "devtest.parquet"},
                      revision=FLORES["revision"], columns=["eng_Latn", "urd_Arab"])
    refs = {}
    for split in ("dev", "devtest"):
        for i, r in enumerate(ds[split]):
            refs[f"flores-{split}-{i}-en"] = r["eng_Latn"]
            refs[f"flores-{split}-{i}-ur"] = r["urd_Arab"]
    return refs


def load_eval_refs(path: str | None) -> dict[str, str]:
    """Each paragraph of each eval prompt and reference answer (for the near-duplicate check)."""
    refs = {}
    if not path or not Path(path).exists():
        return refs
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for field in ("prompt", "reference"):
            for j, para in enumerate(str(r.get(field) or "").split("\n")):
                if len(para.strip()) >= 15:
                    refs[f"eval-{r['id']}-{field}-{j}"] = para
    return refs


def existing_translation_keys(rows: list[dict]) -> set[str]:
    """Normalised keys of every text in the current SFT translation rows (prompt paragraphs,
    the quoted source inside lt-translation instructions, and the answers)."""
    keys = set()
    for r in rows:
        if r["task"] != "translation":
            continue
        for m in r["messages"]:
            keys.add(norm_key(m["content"]))
            for para in m["content"].split("\n"):
                if para.strip():
                    keys.add(norm_key(para))
            q = sft04.QUOTED.search(m["content"])
            if q:
                keys.add(norm_key(q.group(1)))
            if ":" in m["content"]:
                keys.add(norm_key(m["content"].split(":", 1)[-1]))
    keys.discard("")
    return keys


# ----------------------------------------------------------------------------------------
# Formatting and filtering
# ----------------------------------------------------------------------------------------
def as_cand(p: Pair, direction: str) -> Cand:
    """The pair as a 04-style translation example (same templates and id-keyed template choice)."""
    if direction == "en-ur":
        prompt, answer, src = pick(T_TR_EN_UR, p.id).format(src=p.en), p.ur, p.en
    else:
        prompt, answer, src = pick(T_TR_UR_EN, p.id).format(src=p.ur), p.en, p.ur
    return Cand(id=p.id, messages=[{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
                lang=direction, task="translation", source=SOURCE_BY_NAME[p.source].repo, src=src, aux=p.en)


SOURCE_BY_NAME = {s.name: s for s in TR_SOURCES}
# The same bounds as the IndicAlign translation buckets of 04: Urdu/English character ratio
# 0.7-1.6 (en->ur) and English/Urdu 0.625-1.43 (ur->en, the same constraint inverted).
BUCKET_EN_UR = Bucket("tr_en_ur", 0, lambda: [], min_resp_chars=3, no_code=True, max_resp_ratio=(0.7, 1.6),
                      mt_pair_checks=True)
BUCKET_UR_EN = Bucket("tr_ur_en", 0, lambda: [], min_resp_chars=3, no_code=True,
                      max_resp_ratio=(1 / 1.6, 1 / 0.7), mt_pair_checks=True)


class Filter:
    def __init__(self, args, ex, existing_keys: set[str], flores: dict[str, str], eval_refs: dict[str, str]):
        self.args, self.ex = args, ex
        self.existing = existing_keys
        self.flores_exact = {norm_key(t) for t in flores.values()}
        self.near = NearDupIndex({**flores, **eval_refs})
        self.seen_en: set[str] = set()
        self.seen_ur: set[str] = set()

    def cheap(self, p: Pair, s: TrSource) -> str | None:
        """Every filter except LaBSE and token length. Normalises p in place."""
        a = self.args
        if p.reject:
            return p.reject
        if not (a.min_chars <= len(p.en) <= a.max_chars and a.min_chars // 2 <= len(p.ur) <= a.max_chars):
            return "length_bounds"
        p.en, p.ur = normalize_text(p.en), normalize_text(p.ur)
        p.segments = [(normalize_text(e), normalize_text(u)) for e, u in p.segments]
        if s.name != "smoldoc" and ("\n" in p.en or "\n" in p.ur):  # documents may have paragraphs
            return "multi_line"
        for direction, bucket in (("en-ur", BUCKET_EN_UR), ("ur-en", BUCKET_UR_EN)):
            reason = sft04.cheap_reject(as_cand(p, direction), bucket, self.ex)
            if reason:
                return reason
        if s.religious_filter and RELIGIOUS.search(p.en):
            return "religious"
        ke, ku = norm_key(p.en), norm_key(p.ur)
        if ke in self.seen_en or ku in self.seen_ur:
            return "duplicate_pair_side"
        if ke in self.existing or ku in self.existing:
            return "in_current_sft"
        if ke in self.flores_exact or ku in self.flores_exact:
            return "flores_exact"
        hit = self.near.match(p.en) or self.near.match(p.ur)
        if hit:
            return "flores_near_dup" if hit.startswith("flores") else "eval_near_dup"
        return None

    def mark_seen(self, p: Pair) -> None:
        self.seen_en.add(norm_key(p.en))
        self.seen_ur.add(norm_key(p.ur))


class Labse:
    def __init__(self, device: str, batch_size: int):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(LABSE["model"], revision=LABSE["revision"], device=device)
        self.bs = batch_size

    def score(self, pairs: list[Pair]) -> None:
        """Cosine similarity of each aligned segment pair; a pair keeps its minimum."""
        segs = [(i, e, u) for i, p in enumerate(pairs) for e, u in p.segments]
        if not segs:
            return
        ee = self.model.encode([e for _, e, _ in segs], batch_size=self.bs, normalize_embeddings=True,
                               convert_to_tensor=True)
        eu = self.model.encode([u for _, _, u in segs], batch_size=self.bs, normalize_embeddings=True,
                               convert_to_tensor=True)
        sims = (ee * eu).sum(-1).float().cpu().tolist()
        best: dict[int, float] = {}
        for (i, _, _), sim in zip(segs, sims):
            best[i] = min(best.get(i, 1.0), sim)
        for i, p in enumerate(pairs):
            p.labse = round(best[i], 4)


def run_source(s: TrSource, quota: int, flt: Filter, labse: Labse | None, tok, args) -> tuple[list[Pair], dict]:
    """Up to `quota` clean pairs of one source, examined in seeded random order (lazily, so
    the big mined source is only processed until its quota is full)."""
    t0 = time.time()
    pairs = load_pairs(s)
    pairs.sort(key=lambda p: p.id)
    if len({p.id for p in pairs}) != len(pairs):
        raise RuntimeError(f"{s.name}: duplicate ids")
    random.Random(f"{args.seed}-{s.name}").shuffle(pairs)
    removed: Counter = Counter()
    selected: list[Pair] = []
    pending: list[Pair] = []
    examined = 0

    def flush() -> None:
        if labse is not None:
            labse.score(pending)
        lengths = sft04.token_lengths(tok, [as_cand(p, "en-ur").messages for p in pending])
        for p, n_tok in zip(pending, lengths):
            if len(selected) >= quota:
                break
            if labse is not None and p.labse < args.labse_threshold:
                removed["labse"] += 1
            elif n_tok > args.max_tokens:
                removed["too_long"] += 1
            else:
                # Dedup sets are only updated for accepted pairs, so a pair rejected by LaBSE
                # does not block a cleaner duplicate later.
                if norm_key(p.en) in flt.seen_en or norm_key(p.ur) in flt.seen_ur:
                    removed["duplicate_pair_side"] += 1
                    continue
                p.tokens = n_tok
                flt.mark_seen(p)
                selected.append(p)
        pending.clear()

    for p in pairs:
        if len(selected) >= quota:
            break
        examined += 1
        reason = flt.cheap(p, s)
        if reason:
            removed[reason] += 1
            continue
        pending.append(p)
        if len(pending) >= min(2048, max(64, int(2 * (quota - len(selected))))):
            flush()
    flush()
    st = {"repo": s.repo, "revision": s.revision, "license": s.license, "note": s.note, "human_translated": s.human,
          "rows_in_source": len(pairs), "quota": quota, "examined": examined, "selected": len(selected),
          "removed": dict(sorted(removed.items())), "seconds": round(time.time() - t0, 1)}
    if selected and labse is not None:
        sc = sorted(p.labse for p in selected)
        st["labse_selected"] = {"min": sc[0], "median": sc[len(sc) // 2], "mean": round(statistics.fmean(sc), 4)}
    print(f"  {s.name:13s} rows={len(pairs):8d} examined={examined:8d} selected={len(selected):6d}/{quota:<6d} "
          f"removed={dict(removed.most_common(6))} ({st['seconds']}s)", flush=True)
    return selected, st


def assign_directions(pairs: list[Pair]) -> dict[str, str]:
    """Exactly half en->ur and half ur->en, with every Urdu TARGET human-translated.

    The Urdu side of the mined/subtitle sources often reads like machine translation, so those
    pairs only go ur->en (noisy Urdu input, natural English target: the back-translation
    setting). The human-translated pairs fill all en->ur slots, spread evenly over sources:
    within (source order, id hash) order, a Bresenham-style rule marks k of the H human pairs.
    If there are too few human pairs, the remaining en->ur slots go to mined pairs (warned).
    """
    order = {s.name: i for i, s in enumerate(TR_SOURCES)}
    key = lambda p: (order[p.source], stable_hash(p.id + "#dir"), p.id)  # noqa: E731
    human = sorted((p for p in pairs if SOURCE_BY_NAME[p.source].human), key=key)
    other = sorted((p for p in pairs if not SOURCE_BY_NAME[p.source].human), key=key)
    k = len(pairs) // 2
    out: dict[str, str] = {}
    k_h = min(k, len(human))
    for i, p in enumerate(human):
        out[p.id] = "en-ur" if (i + 1) * k_h // len(human) > i * k_h // len(human) else "ur-en"
    rest = k - k_h
    if rest:
        print(f"WARNING: only {len(human)} human-translated pairs; {rest} en->ur pairs come from mined sources")
    for i, p in enumerate(other):
        out[p.id] = "en-ur" if rest and (i + 1) * rest // len(other) > i * rest // len(other) else "ur-en"
    return out


# ----------------------------------------------------------------------------------------
# Removing rows from the current set
# ----------------------------------------------------------------------------------------
BUCKET_PREFIXES = [  # id prefix -> 04 bucket name (lt- and xlsum- ids carry their bucket inside)
    ("aya-ur-", "aya_ur"), ("iadolly-ur-", "ia_dolly_ur"), ("iaoasst-", "ia_oasst_ur"), ("iawikihow-", "ia_wikihow_ur"),
    ("uqa-", "uqa_ur"), ("dolly-en-", "dolly_en"), ("norobots-", "no_robots_en"), ("alpaca-", "alpaca_en"),
    ("squad-", "squad_en"), ("iadolly-tr-", "ia_translation"),
]


def bucket_of(row_id: str) -> str:
    if row_id.startswith("lt-") or row_id.startswith("xlsum-"):
        kind, sub = row_id.split("-")[:2]
        return f"{kind}_{sub}"
    for prefix, name in BUCKET_PREFIXES:
        if row_id.startswith(prefix):
            return name
    raise ValueError(f"unknown id scheme: {row_id}")


def choose_removals(train: list[dict], n: int, seed: int) -> tuple[set[str], dict]:
    """Largest-remainder allocation of `n` removals over the non-translation buckets
    (proportional to bucket size), seeded random rows within each bucket."""
    strata: dict[str, list[str]] = defaultdict(list)
    for r in train:
        if r["task"] != "translation":
            strata[bucket_of(r["id"])].append(r["id"])
    total = sum(len(v) for v in strata.values())
    raw = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - alloc[k], k), reverse=True)[: n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(f"{seed}-remove")
    removed: set[str] = set()
    for k in sorted(strata):
        removed.update(rng.sample(sorted(strata[k]), alloc[k]))
    return removed, {k: {"rows": len(strata[k]), "removed": alloc[k]} for k in sorted(strata)}


# ----------------------------------------------------------------------------------------
def composition(rows: list[dict]) -> dict:
    by = lambda f: dict(sorted(Counter(f(r) for r in rows).items()))  # noqa: E731
    return {"n": len(rows), "by_lang_task": by(lambda r: f"{r['lang']}/{r['task']}"),
            "by_task": by(lambda r: r["task"]), "by_source": by(lambda r: r["source"]),
            "by_bucket": by(lambda r: bucket_of(r["id"]) if r["task"] != "translation" or r["id"].startswith(
                ("lt-", "iadolly-tr-")) else r["id"].split("-tr-")[0] + "_tr"),
            "response_urdu_share": round(sum(r["lang"] in ("ur", "en-ur") for r in rows) / max(1, len(rows)), 4)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="/workspace/data/sft", help="current SFT set (train.jsonl, val.jsonl)")
    ap.add_argument("--out-dir", default="/workspace/data/sft_tr")
    ap.add_argument("--stats-out", default=str(REPO_ROOT / "results" / "sft_tr_stats.json"))
    ap.add_argument("--exclude-prompts", default=str(REPO_ROOT / "eval" / "prompts.jsonl"))
    ap.add_argument("--n-new", type=int, default=10000, help="parallel pairs to add (= rows removed)")
    ap.add_argument("--max-share", type=float, default=0.40, help="cap on any one source's share of the new pairs")
    ap.add_argument("--labse-threshold", type=float, default=0.80)
    ap.add_argument("--no-labse", action="store_true", help="skip the LaBSE similarity filter (no GPU needed)")
    ap.add_argument("--labse-device", default="cuda")
    ap.add_argument("--labse-batch-size", type=int, default=256)
    ap.add_argument("--min-chars", type=int, default=10, help="minimum English characters (Urdu: half)")
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    stats_path = Path(args.stats_out)
    if (out / "train.jsonl").exists() and (out / "val.jsonl").exists() and stats_path.exists() and not args.overwrite:
        print(f"{out} and {stats_path} exist; skipping (use --overwrite to rebuild)")
        return
    if args.n_new % 2:
        raise SystemExit("--n-new must be even (half the pairs in each direction)")

    from transformers import AutoTokenizer  # imported late: slow import

    t0 = time.time()
    in_dir = Path(args.in_dir)
    train, val = read_jsonl(in_dir / "train.jsonl"), read_jsonl(in_dir / "val.jsonl")
    print(f"current set: {len(train)} train / {len(val)} val; "
          f"{sum(r['task'] == 'translation' for r in train)} translation rows in train")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ex, ex_info = sft04.load_eval_exclusion(args.exclude_prompts or None)
    flores = load_flores()
    eval_refs = load_eval_refs(args.exclude_prompts)
    flt = Filter(args, ex, existing_translation_keys(train + val), flores, eval_refs)
    labse = None if args.no_labse else Labse(args.labse_device, args.labse_batch_size)
    print(f"exclusions: {len(flores)} FLORES sentences, {len(eval_refs)} eval paragraphs, "
          f"{len(flt.existing)} keys from current translation rows; LaBSE {'off' if labse is None else 'on'}")

    new: list[Pair] = []
    source_stats = {}
    print("sources:")
    for s in TR_SOURCES:
        remaining = args.n_new - len(new)
        if remaining <= 0:
            break
        cap = int((s.max_share or args.max_share) * args.n_new)
        sel, st = run_source(s, min(cap, remaining), flt, labse, tok, args)
        new += sel
        source_stats[s.name] = st
    if len(new) % 2:
        new.pop()  # keep the direction split exact
    if len(new) < args.n_new:
        print(f"NOTE: only {len(new)} clean pairs found; removing the same number of rows instead of {args.n_new}")

    directions = assign_directions(new)
    rows = []
    for p in new:
        c = as_cand(p, directions[p.id])
        rows.append({"id": c.id, "messages": c.messages, "lang": c.lang, "task": c.task, "source": c.source})

    removed, removal_alloc = choose_removals(train, len(rows), args.seed)
    kept = [r for r in train if r["id"] not in removed]
    new_train = kept + rows
    random.Random(f"{args.seed}-train-order").shuffle(new_train)
    ids = [r["id"] for r in new_train]
    if len(ids) != len(set(ids)) or len(new_train) != len(train):
        raise RuntimeError("id collision or size mismatch")

    out.mkdir(parents=True, exist_ok=True)
    sft04.write_jsonl(out / "train.jsonl", new_train)
    shutil.copyfile(in_dir / "val.jsonl", out / "val.jsonl")

    removed_total: Counter = Counter()
    for st in source_stats.values():
        removed_total.update(st["removed"])
    stats = {
        "description": "Translation-heavy SFT variant built by scripts/data/05_build_sft_translation_variant.py: "
                       "non-translation rows replaced by English-Urdu parallel pairs; same size, same val set",
        "args": vars(args),
        "n_new_pairs": len(rows),
        "new_pairs_by_direction": dict(Counter(r["lang"] for r in rows)),
        "new_pairs_by_source": {s: dict(Counter(r["lang"] for r, p in zip(rows, new) if p.source == s))
                                for s in source_stats},
        "new_pairs_share_human_translated": round(
            sum(SOURCE_BY_NAME[p.source].human for p in new) / max(1, len(new)), 4),
        "new_pairs_religious_marker_share": round(sum(bool(RELIGIOUS.search(p.en)) for p in new) / max(1, len(new)), 4),
        "new_pairs_tokens": sft04.length_stats([p.tokens for p in new]),
        "sources": source_stats,
        "removed_by_filter_total": dict(sorted(removed_total.items())),
        "flores": {**FLORES, "splits": ["dev", "devtest"], "n_sentences_both_sides": len(flores)},
        "eval_exclusion": {**ex_info, "near_dup_paragraphs": len(eval_refs)},
        "labse": None if labse is None else {**LABSE, "threshold": args.labse_threshold,
                                             "scoring": "cosine of L2-normalised embeddings; documents: "
                                                        "minimum over their aligned sentence pairs"},
        "removal": {"n": len(removed), "per_bucket": removal_alloc, "ids": sorted(removed)},
        "composition_before": {"train": composition(train)},
        "composition_after": {"train": composition(new_train)},
        "val": {"n": len(val), "identical_to_input": sha256(in_dir / "val.jsonl") == sha256(out / "val.jsonl")},
        "sha256": {"train": sha256(out / "train.jsonl"), "val": sha256(out / "val.jsonl")},
        "filter_notes": {
            "04 filter names (lang_mismatch, english_leftover, length_ratio, number_mismatch, url_or_email, code, "
            "boilerplate, profanity, mt_artefact, too_short, eval_overlap_*)":
                "04_build_sft_dataset.cheap_reject, applied to the pair formatted in BOTH directions; length ratio "
                "Urdu/English characters 0.7-1.6",
            "length_bounds": "English side outside [--min-chars, --max-chars] or Urdu side outside [min/2, max]",
            "multi_line": "a side of a sentence pair contains a line break (alignment problem)",
            "religious": "English side has a religious marker word (mined sources only)",
            "duplicate_pair_side": "English or Urdu side (normalised) already used by another new pair",
            "in_current_sft": "English or Urdu side equals a text in the current SFT translation rows",
            "flores_exact / flores_near_dup / eval_near_dup": "equals, or overlaps (word Jaccard >= 0.5, or >= 90% "
                "containment for >= 8 words) a FLORES dev/devtest sentence or an eval prompt/reference paragraph",
            "labse": "LaBSE cosine below the threshold",
            "too_long": "rendered ChatML longer than --max-tokens",
            "counts": "over the candidates examined in seeded random order until the source quota was full",
        },
        "seconds": round(time.time() - t0, 1),
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nnew pairs: {len(rows)} {stats['new_pairs_by_direction']}; by source "
          f"{ {k: v['selected'] for k, v in source_stats.items()} }")
    print(f"removed {len(removed)} rows: { {k: v['removed'] for k, v in removal_alloc.items()} }")
    print(f"train sha256 {stats['sha256']['train']}")
    print(f"wrote {out / 'train.jsonl'} ({len(new_train)}), {out / 'val.jsonl'} ({len(val)}), {stats_path} "
          f"({stats['seconds']}s)")


if __name__ == "__main__":
    main()
