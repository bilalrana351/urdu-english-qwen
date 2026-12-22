"""Download the Assignment-1 Urdu corpus (train/val/test) from a public Google Drive folder.

Files end up in ``--out_dir`` (default ``/workspace/data/raw/urdu/``) as ``train.txt``,
``val.txt`` and ``test.txt``. ``train.txt`` is stored on Drive gzip-compressed and is
decompressed here. Each file holds documents separated by a line containing exactly
``<|endoftext|>``. After downloading, the script checks the byte size and the document
count of every file against the numbers in the corpus data card and fails if they differ.

Usage (from the repo root):
    python scripts/data/01_download_corpus.py
    python scripts/data/01_download_corpus.py --out_dir /workspace/data/raw/urdu --force
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sys
import time
import urllib.request
from pathlib import Path

# Drive file IDs and the expected sizes / document counts from the data card.
# Sizes are of the decompressed text files, in bytes.
FILES = {
    "train.txt": {"id": "1ytacEk9_3ymPedfiFQSHiWiI8UMeqWBH", "gzip": True, "docs": 549_373, "approx_mb": 1273.5},
    "val.txt": {"id": "1WgeYpyHlF8YAH_qM395chKgk7u0aSYwm", "gzip": False, "docs": 5_606, "approx_mb": 13.2},
    "test.txt": {"id": "1r66afKXDhajvbGMbBowAqBoyZ0MG3AK_", "gzip": False, "docs": 5_606, "approx_mb": 13.0},
}
URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
SEPARATOR = "<|endoftext|>"


def download(file_id: str, dest: Path) -> None:
    """Stream a public Drive file to ``dest`` (via a .part file, renamed when complete)."""
    url = URL.format(id=file_id)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (corpus-download)"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        ctype = resp.headers.get("Content-Type", "")
        if "text/html" in ctype:
            # Drive answers with an HTML page (quota / virus-scan warning) instead of the file.
            raise RuntimeError(f"Drive returned an HTML page for {file_id}; try gdown or a later retry")
        shutil.copyfileobj(resp, f, length=8 << 20)
    tmp.rename(dest)
    mb = dest.stat().st_size / 1e6
    print(f"  downloaded {dest.name}: {mb:.1f} MB in {time.time() - t0:.0f}s", flush=True)


def gunzip(src: Path, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=8 << 20)
    tmp.rename(dest)


def count_docs(path: Path) -> tuple[int, int]:
    """Return (number of separator lines, number of non-separator lines after the last one)."""
    n_sep, trailing = 0, 0
    with open(path, "r", encoding="utf-8") as f:  # strict decoding: fails on malformed UTF-8
        for line in f:
            if line.rstrip("\n") == SEPARATOR:
                n_sep += 1
                trailing = 0
            elif line.strip():
                trailing += 1
    return n_sep, trailing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", type=Path, default=Path("/workspace/data/raw/urdu"))
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--keep_gz", action="store_true", help="keep train.txt.gz after decompressing")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ok = True
    for name, info in FILES.items():
        dest = args.out_dir / name
        t0 = time.time()
        if dest.exists() and not args.force:
            print(f"{name}: exists, skipping download (use --force to re-download)")
        elif info["gzip"]:
            gz = args.out_dir / (name + ".gz")
            print(f"{name}: downloading {gz.name}", flush=True)
            download(info["id"], gz)
            print(f"{name}: decompressing", flush=True)
            gunzip(gz, dest)
            if not args.keep_gz:
                gz.unlink()
        else:
            print(f"{name}: downloading", flush=True)
            download(info["id"], dest)

        size_mb = dest.stat().st_size / 1e6
        n_docs, trailing = count_docs(dest)
        size_ok = abs(size_mb - info["approx_mb"]) < 0.1  # data card rounds to 0.1 MB
        docs_ok = n_docs == info["docs"] and trailing == 0
        ok &= size_ok and docs_ok
        print(
            f"{name}: {dest.stat().st_size:,} bytes ({size_mb:.1f} MB, expected {info['approx_mb']} MB) "
            f"{'OK' if size_ok else 'MISMATCH'}; {n_docs:,} documents (expected {info['docs']:,}) "
            f"{'OK' if docs_ok else 'MISMATCH'}"
            + (f"; {trailing} lines after the last separator" if trailing else "")
            + f" [{time.time() - t0:.0f}s]",
            flush=True,
        )
    if not ok:
        sys.exit("Verification failed: sizes or document counts differ from the data card.")
    print("All files verified.")


if __name__ == "__main__":
    main()
