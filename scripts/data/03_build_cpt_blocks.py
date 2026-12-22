"""Tokenise the cleaned Urdu corpus and an English replay buffer into fixed-size CPT blocks.

Writes to ``--out_dir`` (default ``/workspace/data/cpt/``):

    urdu_train.npy    first documents of cleaned train.txt, up to --urdu_train_tokens (120 M)
    urdu_val.npy      first documents of cleaned val.txt,   up to --urdu_eval_tokens  (2 M)
    urdu_test.npy     first documents of cleaned test.txt,  up to --urdu_eval_tokens  (2 M)
    english_train.npy FineWeb documents, up to --english_train_tokens (60 M)
    english_val.npy   other FineWeb documents (disjoint from train), up to --english_val_tokens (1 M)
    meta.json         per-file blocks/tokens/documents/bytes, bytes-per-token, tokens-per-word,
                      sources, seeds, overlap checks

and ``results/data_stats.json`` in the repo (cleaning stats from 02 + the contents of meta.json).

Every ``.npy`` file is ``np.uint32`` with shape ``(N, block_size)`` (block_size 1024), saved
with ``np.save`` so it can be opened with ``np.load(path, mmap_mode="r")``. Rows are
consecutive token ids of documents concatenated in (shuffled) document order, with the
``<|endoftext|>`` id after every document; no other special tokens are added. Documents
are tokenised with ``Qwen/Qwen2.5-0.5B`` (fast tokenizer, batched, no BOS/EOS added by the
tokenizer). The final partial block is dropped, so a file never exceeds its token budget.

Document order:
  * Urdu: the cleaned corpus is already shuffled (seed 417 in Assignment 1) and is used in
    file order, so the first rows of urdu_train.npy are a random sample of the corpus.
  * English: documents are read from the start of one FineWeb ``sample-10BT`` parquet
    shard (only the needed row groups are fetched over HTTP), normalised with
    ``normalize_text``, filtered, then shuffled with ``--seed``. The first shuffled documents
    form english_val, the following ones english_train, so the two never share a document.

Any literal special-token string inside a document (e.g. ``<|endoftext|>`` or
``<|im_start|>`` typed into a web page) is removed before tokenising, so that the only
special id in the blocks is the document separator.

Usage (from the repo root):
    python scripts/data/03_build_cpt_blocks.py
    python scripts/data/03_build_cpt_blocks.py --urdu_train_tokens 120000000 --english_train_tokens 60000000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from urdullm.normalize import normalize_text  # noqa: E402

SEPARATOR = "<|endoftext|>"
TOKENIZER = "Qwen/Qwen2.5-0.5B"
FINEWEB = "HuggingFaceFW/fineweb"
FINEWEB_CONFIG = "sample-10BT"
# Pinned for reproducibility: the Hub revision of the dataset repo used for our run.
FINEWEB_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
FINEWEB_FILE = "sample/10BT/000_00000.parquet"


# ---------------------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------------------
def read_documents(path: Path) -> Iterator[str]:
    """Stream documents from a ``<|endoftext|>``-separated file (strict UTF-8)."""
    buf: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.rstrip("\n") == SEPARATOR:
                yield "".join(buf).rstrip("\n")
                buf = []
            else:
                buf.append(line)
    if "".join(buf).strip():
        raise ValueError(f"{path}: text after the last {SEPARATOR!r} line; file is truncated?")


def doc_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def fineweb_pool(args, n_tokens_needed: int) -> tuple[list[str], list[str], dict]:
    """Read FineWeb row groups in order until the filtered pool holds enough tokens.

    Returns (texts, ids, source_info). The pool size is estimated with FineWeb's own
    ``token_count`` column (GPT-2 tokens, close to Qwen's count for English); a margin of
    ``--english_pool_factor`` makes sure the shuffled pool still has enough Qwen tokens.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    card = HfApi().dataset_info(FINEWEB, revision=args.fineweb_revision).card_data
    licence = card.get("license") if card else None
    path = f"datasets/{FINEWEB}@{args.fineweb_revision}/{args.fineweb_file}"
    pf = pq.ParquetFile(HfFileSystem().open(path, "rb", block_size=8 << 20))
    target = int(n_tokens_needed * args.english_pool_factor)

    texts, ids = [], []
    est_tokens = 0
    seen = {"docs": 0, "not_en": 0, "low_lang_score": 0, "short": 0}
    rg = 0
    while est_tokens < target:
        if rg >= pf.metadata.num_row_groups:
            sys.exit(f"{args.fineweb_file} exhausted before reaching {target:,} tokens")
        table = pf.read_row_group(rg, columns=["text", "id", "language", "language_score", "token_count"])
        for row in table.to_pylist():
            seen["docs"] += 1
            if row["language"] != "en":
                seen["not_en"] += 1
                continue
            if row["language_score"] < args.english_min_lang_score:
                seen["low_lang_score"] += 1
                continue
            text = normalize_text(row["text"])
            if len(text) < args.english_min_chars:
                seen["short"] += 1
                continue
            texts.append(text)
            ids.append(row["id"])
            est_tokens += row["token_count"]
        rg += 1
    info = {
        "dataset": FINEWEB, "config": FINEWEB_CONFIG, "revision": args.fineweb_revision,
        "file": args.fineweb_file, "row_groups_read": [0, rg], "licence": licence,
        "licence_note": "ODC-By 1.0; also subject to the Common Crawl terms of use",
        "filter": {"language": "en", "min_language_score": args.english_min_lang_score,
                   "min_chars_after_normalize": args.english_min_chars},
        "docs_read": seen["docs"], "docs_dropped": {k: v for k, v in seen.items() if k != "docs"},
        "pool_docs": len(texts), "pool_est_gpt2_tokens": est_tokens, "shuffle_seed": args.seed,
    }
    print(f"FineWeb: read {rg} row groups, {seen['docs']:,} docs, pool {len(texts):,} docs "
          f"(~{est_tokens / 1e6:.1f} M GPT-2 tokens); dropped {info['docs_dropped']}", flush=True)
    return texts, ids, info


# ---------------------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------------------
class Packer:
    """Tokenise documents and pack them into ``block_size`` rows, up to ``max_tokens``."""

    def __init__(self, tokenizer, eos_id: int, special_re: re.Pattern, block_size: int, batch_docs: int):
        self.backend = tokenizer.backend_tokenizer
        self.eos_id = eos_id
        self.special_re = special_re
        self.block_size = block_size
        self.batch_docs = batch_docs

    def pack(self, docs: Iterable[str], max_tokens: int) -> tuple[np.ndarray, dict, list[str]]:
        """Return (blocks, stats, texts of the documents that contributed tokens)."""
        chunks: list[np.ndarray] = []
        total = 0  # tokens collected, including separators
        used_texts: list[str] = []
        doc_tokens: list[int] = []  # tokens per document, without the separator
        n_special_removed = 0
        batch: list[str] = []

        def flush() -> bool:
            nonlocal total, n_special_removed
            cleaned = []
            for t in batch:
                t2, n = self.special_re.subn("", t)
                n_special_removed += n
                cleaned.append(t2)
            encs = self.backend.encode_batch_fast(cleaned, add_special_tokens=False)
            for text, enc in zip(cleaned, encs):
                ids = enc.ids
                arr = np.empty(len(ids) + 1, dtype=np.uint32)
                arr[:-1] = ids
                arr[-1] = self.eos_id
                chunks.append(arr)
                used_texts.append(text)
                doc_tokens.append(len(ids))
                total += len(arr)
                if total >= max_tokens:
                    return True
            batch.clear()
            return False

        done = False
        for doc in docs:
            batch.append(doc)
            if len(batch) >= self.batch_docs and flush():
                done = True
                break
        if not done and batch:
            done = flush()

        n_blocks = min(total, max_tokens) // self.block_size
        if n_blocks == 0:
            raise ValueError(f"not enough text for one block of {self.block_size} tokens")
        flat = np.concatenate(chunks)
        blocks = flat[: n_blocks * self.block_size].reshape(n_blocks, self.block_size)
        del flat, chunks

        # Which documents made it into the blocks (the last one may be cut).
        n_kept = n_blocks * self.block_size
        ends = np.cumsum(np.array(doc_tokens, dtype=np.int64) + 1)  # end offset incl. separator
        n_docs = int(np.searchsorted(ends - np.array(doc_tokens) - 1, n_kept, side="left"))
        n_complete = int(np.searchsorted(ends, n_kept, side="right"))
        used_texts = used_texts[:n_docs]

        # Bytes/chars/words per token, measured over the complete documents only.
        comp = used_texts[:n_complete]
        comp_tokens = int(sum(doc_tokens[:n_complete]))
        comp_bytes = sum(len(t.encode("utf-8")) for t in comp)
        comp_chars = sum(len(t) for t in comp)
        comp_words = sum(len(t.split()) for t in comp)
        stats = {
            "blocks": n_blocks, "block_size": self.block_size, "tokens": n_kept,
            "documents": n_docs, "documents_complete": n_complete,
            "separator_tokens": int((blocks == self.eos_id).sum()),
            "source_bytes": sum(len(t.encode("utf-8")) for t in used_texts),
            "source_chars": sum(len(t) for t in used_texts),
            "source_words": sum(len(t.split()) for t in used_texts),
            "bytes_per_token": round(comp_bytes / comp_tokens, 4),
            "chars_per_token": round(comp_chars / comp_tokens, 4),
            "tokens_per_word": round(comp_tokens / comp_words, 4),
            "mean_doc_tokens": round(comp_tokens / max(n_complete, 1), 1),
            "special_token_strings_removed": n_special_removed,
        }
        return blocks, stats, used_texts


def save_blocks(blocks: np.ndarray, path: Path) -> None:
    tmp = path.with_name(path.stem + ".part.npy")
    np.save(tmp, blocks)
    tmp.rename(path)


# ---------------------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------------------
def sanity_check(out_dir: Path, names: list[str], tokenizer, eos_id: int, block_size: int, seed: int) -> dict:
    """Reopen every file with mmap, check dtype/shape/ids, print decoded random blocks."""
    rng = np.random.default_rng(seed)
    vocab = len(tokenizer)
    result = {}
    for name in names:
        arr = np.load(out_dir / f"{name}.npy", mmap_mode="r")
        assert arr.dtype == np.uint32, (name, arr.dtype)
        assert arr.ndim == 2 and arr.shape[1] == block_size, (name, arr.shape)
        mx = int(arr.max())
        assert mx < vocab, f"{name}: token id {mx} >= vocab size {vocab}"
        # The separator must be the only special/added token in the data.
        special = int((arr >= 151643).sum())
        n_eos = int((arr == eos_id).sum())
        assert special == n_eos, f"{name}: {special - n_eos} special tokens other than the separator"
        result[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "max_id": mx, "separator_tokens": n_eos}
        print(f"\n=== {name}: shape {arr.shape}, dtype {arr.dtype}, max id {mx}, separators {n_eos:,}")
        for i in sorted(rng.choice(arr.shape[0], size=min(2, arr.shape[0]), replace=False)):
            row = np.asarray(arr[i])
            pos = np.flatnonzero(row == eos_id)
            print(f"--- row {i}: separators at {pos.tolist()[:8]}")
            text = tokenizer.decode(row[:160].tolist(), skip_special_tokens=False)
            print(text.replace("\n", " ⏎ ")[:600])
            if len(pos):
                p = int(pos[0])
                around = tokenizer.decode(row[max(0, p - 15): p + 15].tolist(), skip_special_tokens=False)
                print("    around separator:", around.replace("\n", " ⏎ "))
    return result


# ---------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdu_dir", type=Path, default=Path("/workspace/data/clean/urdu"))
    ap.add_argument("--out_dir", type=Path, default=Path("/workspace/data/cpt"))
    ap.add_argument("--block_size", type=int, default=1024)
    ap.add_argument("--urdu_train_tokens", type=int, default=120_000_000)
    ap.add_argument("--urdu_eval_tokens", type=int, default=2_000_000, help="cap for urdu_val and urdu_test")
    ap.add_argument("--english_train_tokens", type=int, default=60_000_000)
    ap.add_argument("--english_val_tokens", type=int, default=1_000_000)
    ap.add_argument("--fineweb_revision", default=FINEWEB_REVISION)
    ap.add_argument("--fineweb_file", default=FINEWEB_FILE)
    ap.add_argument("--english_min_chars", type=int, default=500)
    ap.add_argument("--english_min_lang_score", type=float, default=0.9)
    ap.add_argument("--english_pool_factor", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=417, help="English shuffle and sanity-check sampling")
    ap.add_argument("--batch_docs", type=int, default=2000)
    ap.add_argument("--data_stats_out", type=Path,
                    default=Path(__file__).resolve().parents[2] / "results" / "data_stats.json",
                    help="report file: cleaning stats (from --urdu_dir/clean_stats.json) + meta.json")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    t_all = time.time()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tok_revision = HfApi().model_info(TOKENIZER).sha
    eos_id = tokenizer.convert_tokens_to_ids(SEPARATOR)
    assert isinstance(eos_id, int) and eos_id == tokenizer.eos_token_id, (eos_id, tokenizer.eos_token_id)
    special_strings = sorted(tokenizer.get_added_vocab(), key=len, reverse=True)
    special_re = re.compile("|".join(re.escape(s) for s in special_strings))
    packer = Packer(tokenizer, eos_id, special_re, args.block_size, args.batch_docs)

    meta: dict = {
        "tokenizer": TOKENIZER, "tokenizer_revision": tok_revision, "separator": SEPARATOR,
        "separator_id": eos_id, "block_size": args.block_size, "dtype": "uint32",
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "files": {},
    }
    hashes: dict[str, set[bytes]] = {}

    # ---- Urdu -----------------------------------------------------------------------
    urdu_source = {
        "corpus": "CS 417 Assignment-1 Urdu corpus (Wikipedia, UFAL, Express), cleaned by 02_clean_corpus.py",
        "order": "file order (corpus shuffled with seed 417 in Assignment 1)",
    }
    for name, split, budget in [("urdu_val", "val", args.urdu_eval_tokens),
                                ("urdu_test", "test", args.urdu_eval_tokens),
                                ("urdu_train", "train", args.urdu_train_tokens)]:
        t0 = time.time()
        src = args.urdu_dir / f"{split}.txt"
        if not src.exists():
            sys.exit(f"missing {src}; run 02_clean_corpus.py first")
        blocks, stats, texts = packer.pack(read_documents(src), budget)
        save_blocks(blocks, args.out_dir / f"{name}.npy")
        hashes[name] = {doc_hash(t) for t in texts}
        stats.update(source=str(src), **urdu_source, seconds=round(time.time() - t0, 1))
        meta["files"][name] = stats
        print(f"{name}: {stats['blocks']:,} blocks, {stats['tokens']:,} tokens, {stats['documents']:,} docs, "
              f"{stats['bytes_per_token']} bytes/token, {stats['tokens_per_word']} tokens/word "
              f"[{stats['seconds']}s]", flush=True)
        del blocks, texts

    # ---- English --------------------------------------------------------------------
    t0 = time.time()
    pool, pool_ids, source = fineweb_pool(args, args.english_train_tokens + args.english_val_tokens)
    order = np.random.default_rng(args.seed).permutation(len(pool))
    t_pool = time.time() - t0
    val_blocks, val_stats, val_texts = packer.pack((pool[i] for i in order), args.english_val_tokens)
    n_val_docs = val_stats["documents"]
    # Train continues right after the last document that touched english_val.
    train_order = order[n_val_docs:]
    t1 = time.time()
    train_blocks, train_stats, train_texts = packer.pack((pool[i] for i in train_order), args.english_train_tokens)
    if train_stats["tokens"] < args.english_train_tokens - args.block_size:
        sys.exit(f"English pool too small: {train_stats['tokens']:,} tokens; raise --english_pool_factor")
    val_ids = {pool_ids[i] for i in order[:n_val_docs]}
    train_ids = {pool_ids[i] for i in train_order[: train_stats["documents"]]}
    assert not (val_ids & train_ids), "English val/train share FineWeb ids"
    save_blocks(val_blocks, args.out_dir / "english_val.npy")
    save_blocks(train_blocks, args.out_dir / "english_train.npy")
    hashes["english_val"] = {doc_hash(t) for t in val_texts}
    hashes["english_train"] = {doc_hash(t) for t in train_texts}
    val_stats.update(source=source, seconds=round(t1 - t0 - t_pool, 1))  # excludes the pool download
    train_stats.update(source=source, seconds=round(time.time() - t1, 1))
    meta["files"]["english_val"] = val_stats
    meta["files"]["english_train"] = train_stats
    meta["english_pool_seconds"] = round(t_pool, 1)
    for name, st in [("english_val", val_stats), ("english_train", train_stats)]:
        print(f"{name}: {st['blocks']:,} blocks, {st['tokens']:,} tokens, {st['documents']:,} docs, "
              f"{st['bytes_per_token']} bytes/token, {st['tokens_per_word']} tokens/word", flush=True)
    del pool, val_blocks, train_blocks, val_texts, train_texts

    # ---- Overlap checks (exact document text) ------------------------------------------
    meta["overlap_checks"] = {
        "urdu_train&urdu_val": len(hashes["urdu_train"] & hashes["urdu_val"]),
        "urdu_train&urdu_test": len(hashes["urdu_train"] & hashes["urdu_test"]),
        "urdu_val&urdu_test": len(hashes["urdu_val"] & hashes["urdu_test"]),
        "english_train&english_val": len(hashes["english_train"] & hashes["english_val"]),
        "english_train&english_val_fineweb_ids": len(val_ids & train_ids),
    }
    print("overlap checks:", meta["overlap_checks"])
    if any(v for k, v in meta["overlap_checks"].items() if "train" in k):
        sys.exit("a held-out document also appears in a training file")

    meta["sanity"] = sanity_check(args.out_dir, list(meta["files"]), tokenizer, eos_id, args.block_size, args.seed)
    meta["seconds_total"] = round(time.time() - t_all, 1)
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.out_dir / 'meta.json'} [{meta['seconds_total']}s total]")

    clean_stats_path = args.urdu_dir / "clean_stats.json"
    if not clean_stats_path.exists():
        sys.exit(f"missing {clean_stats_path}; run 02_clean_corpus.py first")
    report = {"cleaning": json.loads(clean_stats_path.read_text()), "cpt_blocks": meta}
    args.data_stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.data_stats_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {args.data_stats_out}")


if __name__ == "__main__":
    main()
