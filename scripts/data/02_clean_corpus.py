"""Verification and residual-cleaning pass over the Urdu corpus (train/val/test).

The corpus was already cleaned once in Assignment 1 (see the data card). This pass
re-checks it, removes what is left, and records exactly how much every step changed,
for the report. Steps, applied per document in this order:

  1. html       strip HTML comments, ``<ref>...</ref>`` blocks, tags and decode entities
  2. wiki       resolve/strip leftover wiki markup: ``[[target|label]]`` -> label,
                ``[[File:...]]``/``[[Category:...]]`` removed, ``{{templates}}`` removed,
                ``[http://x label]`` -> label, ``== heading ==`` -> heading. Doubled apostrophes are NOT
                touched: in this corpus ``''...''`` is mostly used as quotation marks
  3. urls       remove inline URLs (http(s)://, www.)
  4. lines      drop lines that contain no letters at all (URL-only, markup-only,
                table remnants like ``|-``, punctuation/number-only lines)
  5. malformed  count U+FFFD, control, private-use and surrogate characters (they are
                removed by step 6; counted separately because the brief asks for it)
  6. normalize  ``urdullm.normalize.normalize_text`` (letters, digits, invisibles, whitespace)
  7. short      drop documents shorter than ``--min_chars`` characters (default 200)
  8. not_urdu   drop documents where under ``--min_urdu_frac`` (default 0.5) of the letters
                are Arabic-script
  9. dedup      drop exact duplicates (BLAKE2b hash of the normalised text): within each
                file, and drop from TRAIN every document that also appears in val or test

val and test are processed first so that their hashes are known before train is read.
Document order is preserved (the corpus is already shuffled). Files are streamed; workers
clean batches of documents in parallel and results are written back in order.

Output: ``--out_dir/{train,val,test}.txt`` (same ``<|endoftext|>`` format) and
``--out_dir/clean_stats.json``.

Usage (from the repo root):
    python scripts/data/02_clean_corpus.py
    python scripts/data/02_clean_corpus.py --in_dir /workspace/data/raw/urdu \\
        --out_dir /workspace/data/clean/urdu --workers 16
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdullm.normalize import normalize_text  # noqa: E402

SEPARATOR = "<|endoftext|>"
SPLITS = ("val", "test", "train")  # held-out sets first, see module docstring

# ---- step 1: HTML -------------------------------------------------------------------
HTML_COMMENT_RE = re.compile(r"<!--.*?(?:-->|$)", re.S)
REF_RE = re.compile(r"<ref\b[^<>]*?/>|<ref\b[^<>]*>.*?</ref\s*>", re.S | re.I)
# A tag must start with a letter (or "/" + letter) right after "<", so "a < b" survives.
# Also: closing tags in any script or with stray spaces ("</ ref>", "</ریف>"), numbered
# pseudo-tags ("<1>") and empty brackets ("</ >").
HTML_TAG_RE = re.compile(
    r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s[^<>\n]{0,500})?/?>|</\s*[^<>\s][^<>\n]{0,40}>|<\d{1,3}>|<\s*/?\s*>"
)
HTML_ENTITY_RE = re.compile(r"&(?:[A-Za-z][A-Za-z0-9]{1,30}|#[0-9]{1,7}|#[xX][0-9A-Fa-f]{1,6});")

# ---- step 2: wiki markup --------------------------------------------------------------
WIKILINK_RE = re.compile(r"\[\[([^\[\]]*)\]\]")
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
EXTLINK_RE = re.compile(r"\[(?:https?:)?//[^\s\]]+(?:\s+([^\]]*))?\]")
# Unclosed templates such as "{{convert" or "{{name|text...": drop the opening and the name.
UNCLOSED_TEMPLATE_RE = re.compile(r"\{\{[^{}|\n]{1,40}\||\{\{[^\s{}|]*")
# Headings, also with unbalanced "=" ("== title =").
HEADING_RE = re.compile(r"^={2,6}\s*(.*?)\s*=*\s*$", re.M)
MAGIC_WORD_RE = re.compile(r"__[A-Z]{3,}__")
LEFTOVER_BRACKETS_RE = re.compile(r"\[\[|\]\]|\{\{|\}\}")
# Namespaces whose links are media/categories, not text (English + Urdu + Arabic names).
DROP_NAMESPACES = (
    "file:", "image:", "category:", "media:", "فائل:", "تصویر:", "زمرہ:", "ملف:", "صورة:", "تصنيف:",
)

# ---- step 3/4: URLs and letter-less lines -----------------------------------------------
# Also matches the "www. example. com" spelling that UFAL's punctuation splitting produced.
URL_RE = re.compile(
    r"https?://\S+|www\.(?:\s?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
    r"(?:\.\s?(?:com|org|net|info|pk|gov|edu|co|uk|in|tv)\b)?(?:/\S*)?)?",
    re.I,
)
LETTER_RE = re.compile(r"[^\W\d_]")  # any Unicode letter

# ---- step 5: malformed characters (removed later by normalize_text) -----------------
MALFORMED_RE = re.compile("[�\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f-\ud800-\udfff]")

# ---- step 8: script check ---------------------------------------------------------------
ARABIC_LETTER_RE = re.compile("[ؠ-يٮ-ۓەۺ-ۿݐ-ݿࢠ-ࣿ]")

STEPS = ("html", "wiki", "urls", "lines", "malformed", "normalize", "short", "not_urdu",
         "dup_within", "dup_heldout")


def _wikilink(m: re.Match) -> str:
    inner = m.group(1)
    if inner.strip().lower().startswith(DROP_NAMESPACES):
        return ""
    return inner.split("|")[-1]


def _sub_until_stable(pattern: re.Pattern, repl, text: str, max_iter: int = 5) -> str:
    """Apply ``pattern.sub`` repeatedly to resolve nested markup (innermost first)."""
    for _ in range(max_iter):
        new = pattern.sub(repl, text)
        if new == text:
            break
        text = new
    return text


def strip_html(text: str) -> str:
    if "<" not in text and "&" not in text:
        return text
    text = HTML_COMMENT_RE.sub("", text)
    text = REF_RE.sub("", text)
    text = HTML_TAG_RE.sub("", text)
    return HTML_ENTITY_RE.sub(lambda m: html.unescape(m.group(0)), text)


def strip_wiki(text: str) -> str:
    if not any(s in text for s in ("[", "{{", "}}", "==", "__")):
        return text
    text = _sub_until_stable(TEMPLATE_RE, "", text)
    text = _sub_until_stable(WIKILINK_RE, _wikilink, text)
    text = EXTLINK_RE.sub(lambda m: m.group(1) or "", text)
    text = UNCLOSED_TEMPLATE_RE.sub("", text)
    text = HEADING_RE.sub(r"\1", text)
    text = MAGIC_WORD_RE.sub("", text)
    return LEFTOVER_BRACKETS_RE.sub("", text)


def drop_letterless_lines(text: str) -> tuple[str, int]:
    lines = text.split("\n")
    kept = [ln for ln in lines if not ln.strip() or LETTER_RE.search(ln)]
    return "\n".join(kept), len(lines) - len(kept)


def clean_document(doc: str, min_chars: int, min_urdu_frac: float) -> tuple[str | None, dict]:
    """Clean one document. Returns (text or None if dropped, per-step stats)."""
    st: dict = {}

    def step(name: str, before: str, after: str) -> None:
        if after != before:
            st[name] = {"docs": 1, "chars": len(before) - len(after),
                        "bytes": len(before.encode("utf-8", "surrogatepass"))
                        - len(after.encode("utf-8", "surrogatepass"))}

    text = doc
    new = strip_html(text); step("html", text, new); text = new
    new = strip_wiki(text); step("wiki", text, new); text = new
    new = URL_RE.sub("", text); step("urls", text, new); text = new
    new, n_lines = drop_letterless_lines(text); step("lines", text, new); text = new
    if n_lines:
        st["lines"]["lines"] = n_lines
    n_bad = len(MALFORMED_RE.findall(text))
    if n_bad:
        st["malformed"] = {"docs": 1, "chars": n_bad}
    new = normalize_text(text); step("normalize", text, new); text = new

    if len(text) < min_chars:
        st["drop"] = "short"
        return None, st
    n_letters = len(LETTER_RE.findall(text))
    n_arabic = len(ARABIC_LETTER_RE.findall(text))
    if n_letters == 0 or n_arabic / n_letters < min_urdu_frac:
        st["drop"] = "not_urdu"
        return None, st
    return text, st


def _clean_batch(args) -> list[tuple[str | None, dict, int, int]]:
    docs, min_chars, min_urdu_frac = args
    out = []
    for d in docs:
        text, st = clean_document(d, min_chars, min_urdu_frac)
        out.append((text, st, len(d), len(d.encode("utf-8", "surrogatepass"))))
    return out


def read_documents(path: Path) -> Iterator[str]:
    """Stream documents (text between separator lines, without the trailing newline)."""
    buf: list[str] = []
    # surrogateescape: undecodable bytes survive as lone surrogates and are counted as malformed.
    with open(path, "r", encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            if line.rstrip("\n") == SEPARATOR:
                yield "".join(buf).rstrip("\n")
                buf = []
            else:
                buf.append(line)
    if "".join(buf).strip():
        yield "".join(buf).rstrip("\n")


def batched(it: Iterator[str], n: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def doc_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def process_split(split: str, args, pool, heldout_hashes: set[bytes]) -> tuple[dict, set[bytes]]:
    src, dst = args.in_dir / f"{split}.txt", args.out_dir / f"{split}.txt"
    if not src.exists():
        sys.exit(f"missing input file {src}; run 01_download_corpus.py first")
    t0 = time.time()
    steps = {s: Counter() for s in STEPS}
    totals = Counter()
    seen: set[bytes] = set()
    tmp = dst.with_suffix(".txt.part")
    jobs = ((b, args.min_chars, args.min_urdu_frac) for b in batched(read_documents(src), args.batch_docs))
    with open(tmp, "w", encoding="utf-8") as out:
        for results in pool.imap(_clean_batch, jobs, chunksize=1):
            for text, st, in_chars, in_bytes in results:
                totals["docs_in"] += 1
                totals["chars_in"] += in_chars
                totals["bytes_in"] += in_bytes
                for name, c in st.items():
                    if name != "drop":
                        steps[name].update(c)
                if text is None:
                    steps[st["drop"]].update({"docs": 1})
                    continue
                h = doc_hash(text)
                reason = "dup_within" if h in seen else "dup_heldout" if h in heldout_hashes else None
                if reason:
                    steps[reason].update({"docs": 1, "chars": len(text), "bytes": len(text.encode("utf-8"))})
                    continue
                seen.add(h)
                out.write(text)
                out.write("\n" + SEPARATOR + "\n")
                totals["docs_out"] += 1
                totals["chars_out"] += len(text)
                totals["bytes_out"] += len(text.encode("utf-8"))
            if totals["docs_in"] % 50_000 < args.batch_docs:
                print(f"  {split}: {totals['docs_in']:,} docs read, {totals['docs_out']:,} kept "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    tmp.rename(dst)
    stats = {
        "input_file": str(src), "output_file": str(dst),
        **dict(totals),
        "file_bytes_in": src.stat().st_size, "file_bytes_out": dst.stat().st_size,
        "steps": {k: dict(v) for k, v in steps.items()},
        "seconds": round(time.time() - t0, 1),
    }
    print(f"{split}: {totals['docs_in']:,} -> {totals['docs_out']:,} documents, "
          f"{totals['bytes_in'] / 1e6:.1f} -> {totals['bytes_out'] / 1e6:.1f} MB text "
          f"[{stats['seconds']}s]", flush=True)
    for k, v in stats["steps"].items():
        if v:
            print(f"    {k:12s} {dict(v)}")
    return stats, seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in_dir", type=Path, default=Path("/workspace/data/raw/urdu"))
    ap.add_argument("--out_dir", type=Path, default=Path("/workspace/data/clean/urdu"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch_docs", type=int, default=500, help="documents per worker task")
    ap.add_argument("--min_chars", type=int, default=200)
    ap.add_argument("--min_urdu_frac", type=float, default=0.5)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    all_stats: dict = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                       "splits": {}}
    heldout: set[bytes] = set()
    with mp.Pool(args.workers) as pool:
        for split in SPLITS:
            # val/test: dedup within the file only; train: also against val+test.
            stats, hashes = process_split(split, args, pool, heldout if split == "train" else set())
            all_stats["splits"][split] = stats
            if split != "train":
                if split == "test":
                    stats["overlap_with_val_docs"] = len(hashes & heldout)
                heldout |= hashes
    all_stats["seconds_total"] = round(time.time() - t0, 1)
    out = args.out_dir / "clean_stats.json"
    out.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out} [{all_stats['seconds_total']}s total]")


if __name__ == "__main__":
    main()
