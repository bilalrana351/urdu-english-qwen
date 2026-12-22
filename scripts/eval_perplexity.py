"""Token-level cross-entropy and perplexity of a model on the held-out CPT block files.

Evaluates `urdu_val.npy`, `urdu_test.npy` and `english_val.npy` (uint32 (N, 1024) blocks of
`Qwen/Qwen2.5-0.5B` token ids, see SPEC) and writes `results/perplexity/<tag>.json`:

    {"model": ..., "urdu_val": {"loss": .., "ppl": .., "tokens": .., "blocks": ..}, "urdu_test": {...},
     "english_val": {...}}

`loss` is the mean next-token cross-entropy in nats over every predicted position
(1023 per block, each block scored independently), `ppl = exp(loss)`. This is the same
quantity as `eval_*_loss` logged by train_cpt.py. Numbers are only comparable because all
models share the Qwen2.5 tokenizer vocabulary; the script asserts that.

Works for Hub ids and local checkpoints (base, Instruct, CPT, SFT):
    cd /workspace/urdu-english-qwen
    python scripts/eval_perplexity.py --model Qwen/Qwen2.5-0.5B --tag base
    python scripts/eval_perplexity.py --model /workspace/checkpoints/cpt_u80/final --tag cpt_u80
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

REFERENCE_TOKENIZER = "Qwen/Qwen2.5-0.5B"  # the tokenizer the block files were made with
SPLITS = ("urdu_val", "urdu_test", "english_val")


def check_same_vocab(tokenizer, reference) -> None:
    """Perplexities are only comparable if token ids mean the same thing for every model."""
    if tokenizer.get_vocab() != reference.get_vocab():
        sys.exit("tokenizer vocabulary differs from Qwen/Qwen2.5-0.5B; perplexities would not be comparable")


@torch.inference_mode()
def score_blocks(model, blocks: np.ndarray, batch_size: int, device: str) -> dict:
    total_nll = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = 0
    for i in range(0, len(blocks), batch_size):
        ids = torch.from_numpy(blocks[i : i + batch_size].astype(np.int64)).to(device)
        logits = model(input_ids=ids).logits  # (B, L, V), ~0.3 GB per block in bf16
        # Next-token loss in fp32, one row at a time to bound the memory of the fp32 copy.
        for row in range(ids.size(0)):
            total_nll += F.cross_entropy(logits[row, :-1].float(), ids[row, 1:], reduction="sum").double()
        # The first token of each block has nothing before it to predict it from, so it is not counted.
        total_tokens += ids[:, 1:].numel()
        del logits
    loss = float(total_nll) / total_tokens
    return {"loss": loss, "ppl": math.exp(loss), "tokens": total_tokens, "blocks": len(blocks)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hub id or checkpoint directory")
    p.add_argument("--tag", required=True, help="output name, e.g. base, instruct, cpt_u80, sft_cpt_u80")
    p.add_argument("--data-dir", default="/workspace/data/cpt")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results" / "perplexity"))
    p.add_argument("--splits", default=",".join(SPLITS), help="comma-separated subset of " + ",".join(SPLITS))
    p.add_argument("--max-blocks", type=int, default=0, help="use only the first N blocks of each file (0 = all)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    check_same_vocab(tokenizer, AutoTokenizer.from_pretrained(REFERENCE_TOKENIZER))
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    n_embed = model.get_input_embeddings().num_embeddings

    result = {"model": args.model, "tag": args.tag, "dtype": args.dtype}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if split not in SPLITS:
            sys.exit(f"unknown split {split!r}")
        path = Path(args.data_dir) / f"{split}.npy"
        if not path.exists():
            sys.exit(f"missing {path}")
        blocks = np.load(path, mmap_mode="r")
        if blocks.dtype != np.uint32 or blocks.ndim != 2:
            sys.exit(f"{path}: expected 2-D uint32 blocks, got {blocks.dtype} {blocks.shape}")
        if args.max_blocks:
            blocks = blocks[: args.max_blocks]
        if int(blocks.max()) >= n_embed:
            sys.exit(f"{path}: token id outside the model's embedding matrix ({n_embed})")
        t0 = time.time()
        result[split] = score_blocks(model, blocks, args.batch_size, device)
        r = result[split]
        print(f"{args.tag:>14s} {split:12s} loss {r['loss']:.4f}  ppl {r['ppl']:8.3f}  "
              f"({r['tokens']:,} tokens, {time.time() - t0:.0f}s)", flush=True)

    out = Path(args.results_dir) / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
