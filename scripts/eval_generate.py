"""Generate responses to the bilingual evaluation prompts with one model.

Every model gets the same prompts and the same decoding: greedy by default,
`max_new_tokens` 320, repetition penalty 1.1, stopping at `<|im_end|>` or `<|endoftext|>`
(both are passed as EOS, because the raw base model was never trained to emit `<|im_end|>`).
Only the prompt *format* differs, and it is an explicit, recorded choice:

- `--template chatml`: our ChatML from `urdullm/chat.py`, no system prompt. Used for our SFT
  models and for the raw `base` model.
- `--template model`: the tokenizer's own bundled chat template. Used for the official
  `Qwen/Qwen2.5-0.5B-Instruct`, whose template adds its default system prompt
  ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.").

Prompts are normalised with `urdullm.normalize.normalize_text` before formatting, exactly as
the SFT data was. The output has one JSON object per prompt (same order as the input), with
the spec fields `id, task, lang_in, expected_lang, prompt, response, model` plus `tag`,
`reference`, `template`, `stop_reason` ("eos" or "length") and token counts. A sidecar
`<out>.meta.json` records the full generation config, versions and timing.

Run on the GPU instance from the repo root, for example:

    python scripts/eval_generate.py --model Qwen/Qwen2.5-0.5B --tag base --template chatml
    python scripts/eval_generate.py --model Qwen/Qwen2.5-0.5B-Instruct --tag instruct --template model
    python scripts/eval_generate.py --model /workspace/checkpoints/sft_cpt_u80/final \
        --tag sft_cpt_u80 --template chatml
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig  # noqa: E402

from urdullm.chat import build_prompt  # noqa: E402
from urdullm.normalize import normalize_text  # noqa: E402

PROMPT_FIELDS = ("id", "task", "lang_in", "expected_lang", "prompt", "reference")
TASKS = {"qa", "summarization", "translation"}
LANGS = {"ur", "en"}
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face Hub id or local model directory")
    p.add_argument("--tag", required=True, help="model tag, e.g. base, instruct, sft_cpt_u80")
    p.add_argument("--template", required=True, choices=["chatml", "model"],
                   help="chatml = urdullm.chat ChatML without system prompt; "
                        "model = the tokenizer's bundled chat template (for the official Instruct)")
    p.add_argument("--prompts", default="eval/prompts.jsonl")
    p.add_argument("--out", default=None, help="default: results/generations/<tag>.jsonl")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = greedy decoding (default); >0 enables sampling with --top-p and --seed")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=1234)
    # float32 by default: with bf16, greedy outputs change slightly with batch composition
    # (padding changes the kernels' reduction order); in fp32 batched == unbatched, verified.
    # A 0.5B model in fp32 is still only ~2 GB and the whole eval takes well under a minute.
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="float32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None, help="only the first N prompts (for tests)")
    return p.parse_args()


def load_prompts(path: Path, limit: int | None) -> list[dict]:
    """Read and validate eval prompts; fail loudly on anything malformed."""
    if not path.is_file():
        raise SystemExit(f"prompts file not found: {path}")
    rows, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in PROMPT_FIELDS if not isinstance(row.get(k), str)]
            if missing:
                raise SystemExit(f"{path}:{n}: missing or non-string fields {missing}")
            if row["task"] not in TASKS or row["lang_in"] not in LANGS or row["expected_lang"] not in LANGS:
                raise SystemExit(f"{path}:{n}: bad task/lang_in/expected_lang in {row['id']!r}")
            if row["id"] in seen:
                raise SystemExit(f"{path}:{n}: duplicate id {row['id']!r}")
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise SystemExit(f"no prompts in {path}")
    return rows[:limit] if limit else rows


def format_prompt(tokenizer, user_text: str, template: str) -> str:
    """Render one user turn plus the assistant generation header."""
    messages = [{"role": "user", "content": user_text}]
    if template == "chatml":
        return build_prompt(messages, add_generation_prompt=True)
    if not tokenizer.chat_template:
        raise SystemExit("--template model requested but the tokenizer has no chat_template")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main() -> None:
    args = parse_args()
    out_path = Path(args.out or f"results/generations/{args.tag}.jsonl")
    prompts = load_prompts(Path(args.prompts), args.limit)

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"  # decoder-only batching: pad on the left so generation continues the prompt
    stop_ids = tokenizer.convert_tokens_to_ids(list(STOP_TOKENS))
    if any(i is None or i == tokenizer.unk_token_id for i in stop_ids):
        raise SystemExit(f"tokenizer lacks one of the stop tokens {STOP_TOKENS}: {stop_ids}")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[1]

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model.to(args.device).eval()

    # Replace the checkpoint's generation_config entirely, so Hub defaults such as the Instruct
    # model's sampling settings (temperature 0.7, top_p 0.8, ...) cannot leak in: every model
    # is decoded with exactly the same settings.
    sampling = args.temperature > 0
    gen_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=sampling,
        temperature=args.temperature if sampling else None,
        top_p=args.top_p if sampling else None,
        top_k=None,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=stop_ids,
        pad_token_id=pad_id,
    )
    model.generation_config = gen_config

    texts = [format_prompt(tokenizer, normalize_text(r["prompt"]), args.template) for r in prompts]
    encoded = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    # Batch prompts of similar length together (less padding); results are written in input order.
    order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
    results: dict[int, dict] = {}

    t0 = time.time()
    n_new_total = 0
    for b in range(0, len(order), args.batch_size):
        idx = order[b:b + args.batch_size]
        batch = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(args.device)
        with torch.inference_mode():
            out = model.generate(**batch)
        new_tokens = out[:, batch["input_ids"].shape[1]:].tolist()  # strip the (left-padded) prompt
        for i, toks in zip(idx, new_tokens):
            # Cut at the first stop token; anything after it is padding from finished sequences.
            cut = next((k for k, t in enumerate(toks) if t in stop_ids), None)
            stop_reason = "eos" if cut is not None else "length"
            gen = toks[:cut] if cut is not None else toks
            n_new_total += len(gen) + (1 if cut is not None else 0)
            results[i] = {
                "response": tokenizer.decode(gen, skip_special_tokens=True).strip(),
                "stop_reason": stop_reason,
                "n_prompt_tokens": len(encoded[i]),
                "n_new_tokens": len(gen),
            }
        print(f"[{args.tag}] {min(b + args.batch_size, len(order))}/{len(order)} prompts "
              f"({time.time() - t0:.1f}s)", flush=True)
    elapsed = time.time() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(prompts):
            rec = {
                "id": r["id"], "task": r["task"], "lang_in": r["lang_in"],
                "expected_lang": r["expected_lang"],
                "prompt": normalize_text(r["prompt"]),  # the exact user message the model saw
                "reference": r["reference"],
                "response": results[i]["response"],
                "model": args.model, "tag": args.tag, "template": args.template,
                "stop_reason": results[i]["stop_reason"],
                "n_prompt_tokens": results[i]["n_prompt_tokens"],
                "n_new_tokens": results[i]["n_new_tokens"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "model": args.model, "tag": args.tag, "template": args.template,
        "prompts_file": args.prompts, "n_prompts": len(prompts),
        "example_formatted_prompt": texts[0],
        "generation_config": {k: v for k, v in gen_config.to_diff_dict().items()},
        "batch_size": args.batch_size, "dtype": args.dtype, "seed": args.seed,
        "elapsed_s": round(elapsed, 2), "new_tokens_total": n_new_total,
        "new_tokens_per_s": round(n_new_total / elapsed, 1) if elapsed else None,
        "n_truncated": sum(r["stop_reason"] == "length" for r in results.values()),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "python": platform.python_version()},
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    Path(str(out_path) + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    print(f"wrote {len(prompts)} generations to {out_path} in {elapsed:.1f}s "
          f"({meta['new_tokens_per_s']} new tok/s, {meta['n_truncated']} hit max_new_tokens)")


if __name__ == "__main__":
    main()
