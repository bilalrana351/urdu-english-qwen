"""Audit the SFT pipeline: prompt format, loss mask and sequence lengths (tokenizer only, no model).

Three checks, run over every row of the SFT `train.jsonl` and `val.jsonl`:

1. Prompt identity. For each assistant turn of each conversation, the prompt that inference
   would build for the conversation up to that turn must be token-for-token identical to the
   start of the training sequence, as `scripts/train_sft.py` tokenises it. Two inference paths
   are checked:
   - `scripts/eval_generate.py --template chatml`: its own `format_prompt` on the normalised
     user message (single-turn, so first assistant turn only), tokenised without special tokens;
   - `demo/app.py` with its default `--template model`: the released model's own tokenizer and
     bundled chat template, user turns normalised and earlier assistant turns stripped, exactly
     as `ChatModel.stream_reply` / `build_input_ids` do (replicated here, because importing the
     demo needs gradio).
   It also checks that the chat template shipped with the released model and with every SFT
   ablation on the Hub renders exactly `urdullm.chat.build_prompt` (so no default system prompt
   is inserted), and that their tokenizers give the same ids as the base tokenizer.
2. Loss mask. `train_sft.tokenize_example` + `train_sft.check_mask` on every row, plus an
   independent check on the label array: the trained tokens form exactly one contiguous run per
   assistant turn, each run starts right after `<|im_start|>assistant\\n` and ends with the
   `<|im_end|>` id, and the newline after it is not trained. A few rows are printed with the
   trained span in [[ ]].
3. Lengths. Token-length distribution (full sequence, prompt, trained tokens) by language and
   task, and how many rows exceed `--max-length` (train_sft.py would stop or, with --drop-long,
   drop them; it never truncates).

Writes `results/audit/sft_pipeline.json` and prints a short summary. Exits non-zero if a
prompt or mask check fails.

    python scripts/audit_sft_pipeline.py --data-dir ~/urdu-llm-artifacts/sft
    python scripts/audit_sft_pipeline.py --data-dir /workspace/data/sft --limit 2000
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from huggingface_hub import list_repo_files  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

# The functions under audit, imported (not copied) so the audit tests the real code.
from eval_generate import format_prompt as eval_format_prompt  # noqa: E402
from train_sft import IGNORE_INDEX, check_mask, tokenize_example  # noqa: E402
from urdullm.chat import IM_END, IM_START, build_prompt  # noqa: E402
from urdullm.normalize import normalize_text  # noqa: E402

RELEASED = "bilalrana351/qwen2.5-0.5b-urdu-english"
ABLATIONS = "bilalrana351/qwen2.5-0.5b-urdu-english-ablations"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", default="/workspace/data/sft", help="folder with train.jsonl and val.jsonl")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B",
                   help="tokenizer train_sft.py used (the CPT checkpoints carry the base tokenizer)")
    p.add_argument("--released-model", default=RELEASED, help="model whose bundled chat template the demo uses")
    p.add_argument("--ablations-repo", default=ABLATIONS,
                   help="Hub repo with sft_* subfolders whose templates are checked too ('' to skip)")
    p.add_argument("--max-length", type=int, default=1024, help="train_sft.py --max-length")
    p.add_argument("--limit", type=int, default=None, help="only the first N rows of each split (for tests)")
    p.add_argument("--show", type=int, default=3, help="rows to print with their loss mask")
    p.add_argument("--out", default="results/audit/sft_pipeline.json")
    return p.parse_args()


def read_rows(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def train_messages(row: dict) -> list[dict]:
    """The messages exactly as train_sft.load_split prepares them."""
    return [{"role": m["role"], "content": m["content"].strip()} for m in row["messages"]]


def demo_messages(row_messages: list[dict]) -> list[dict]:
    """The messages as demo/app.py would hold them: user turns normalised, replies stripped."""
    return [{"role": m["role"],
             "content": normalize_text(m["content"]) if m["role"] == "user" else m["content"].strip()}
            for m in row_messages]


def ids_of(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def first_diff(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def describe_mismatch(tok, row_id: str, path: str, prompt_ids: list[int], full_ids: list[int]) -> dict:
    i = first_diff(prompt_ids, full_ids)
    return {"id": row_id, "path": path, "first_diff_token": i,
            "prompt_tokens_near": tok.convert_ids_to_tokens(prompt_ids[max(0, i - 3):i + 3]),
            "train_tokens_near": tok.convert_ids_to_tokens(full_ids[max(0, i - 3):i + 3])}


def trained_runs(labels: list[int]) -> list[tuple[int, int]]:
    """[start, end) index ranges of consecutive trained (label != -100) positions."""
    runs, start = [], None
    for i, lab in enumerate(labels + [IGNORE_INDEX]):
        if lab != IGNORE_INDEX and start is None:
            start = i
        elif lab == IGNORE_INDEX and start is not None:
            runs.append((start, i))
            start = None
    return runs


def render_mask(tok, ex: dict) -> str:
    """Decoded sequence with trained segments inside [[ ]] (as train_sft.show_example)."""
    out, cur, state = [], [], None
    for tid, lab in zip(ex["input_ids"], ex["labels"]):
        t = lab != IGNORE_INDEX
        if state is not None and t != state:
            out.append(f"[[{tok.decode(cur)}]]" if state else tok.decode(cur))
            cur = []
        cur.append(tid)
        state = t
    out.append(f"[[{tok.decode(cur)}]]" if state else tok.decode(cur))
    return "".join(out)


def length_stats(xs: list[int], max_length: int) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return {"n": len(s), "mean": round(statistics.fmean(s), 1), "median": q(0.5), "p90": q(0.9),
            "p99": q(0.99), "max": s[-1], f"over_{max_length}": sum(x > max_length for x in s),
            "over_512": sum(x > 512 for x in s)}


def check_templates(base_tok, released: str, ablations_repo: str, samples: list[list[dict]]) -> dict:
    """Does every shipped chat template render exactly build_prompt (no system prompt added)?

    Also compares token ids with the base tokenizer, and records what the *base* tokenizer's own
    template does (it adds Qwen's default system prompt, which is why eval uses --template chatml
    for the base model).
    """
    targets = [(released, None)]
    if ablations_repo:
        subs = sorted({f.split("/")[0] for f in list_repo_files(ablations_repo)
                       if f.startswith("sft_") and f.endswith("tokenizer_config.json")})
        targets += [(ablations_repo, s) for s in subs]
    report = {}
    for repo, sub in targets:
        name = f"{repo}/{sub}" if sub else repo
        tok = AutoTokenizer.from_pretrained(repo, subfolder=sub) if sub else AutoTokenizer.from_pretrained(repo)
        n_text_mismatch = n_id_mismatch = 0
        example = None
        for msgs in samples:
            ours = build_prompt(msgs, add_generation_prompt=True)
            theirs = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if theirs != ours:
                n_text_mismatch += 1
                example = example or {"build_prompt": ours[:200], "chat_template": theirs[:200]}
            if ids_of(tok, ours) != ids_of(base_tok, ours):
                n_id_mismatch += 1
        no_system = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                            add_generation_prompt=True)
        report[name] = {
            "has_chat_template": bool(tok.chat_template),
            "samples": len(samples),
            "template_text_mismatches": n_text_mismatch,
            "token_id_mismatches_vs_base": n_id_mismatch,
            "inserts_system_prompt": "system" in no_system,
            "rendered_single_turn": no_system,
            "eos_token": tok.eos_token, "pad_token": tok.pad_token,
            "first_mismatch": example,
        }
    base_render = base_tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                               add_generation_prompt=True)
    report["_base_tokenizer_own_template"] = {
        "inserts_system_prompt": "system" in base_render, "rendered_single_turn": base_render,
        "note": "only matters for --template model on the base model; eval_generate uses chatml for base",
    }
    return report


def audit_split(name: str, rows: list[dict], tok, demo_tok, max_length: int, im_end_id: int,
                nl_id: int, show: int) -> dict:
    t0 = time.time()
    eval_mismatch, demo_mismatch, mask_fail, structure_fail = [], [], [], []
    not_normalised = 0
    n_eval_checked = n_demo_checked = 0
    lens = defaultdict(lambda: {"total": [], "prompt": [], "trained": []})
    shown = 0
    for row in rows:
        msgs = train_messages(row)
        ex = tokenize_example(tok, msgs)
        full, labels = ex["input_ids"], ex["labels"]
        try:
            check_mask(tok, msgs, ex)
        except AssertionError as e:
            mask_fail.append({"id": row["id"], "error": str(e)[:300]})

        # Independent structure check: one trained run per assistant turn, ending in <|im_end|>,
        # preceded by the assistant header and followed by an untrained "\n".
        n_asst = sum(m["role"] == "assistant" for m in msgs)
        runs = trained_runs(labels)
        header = ids_of(tok, f"{IM_START}assistant\n")
        problems = []
        if len(runs) != n_asst:
            problems.append(f"{len(runs)} trained runs for {n_asst} assistant turns")
        for s, e in runs:
            if full[e - 1] != im_end_id:
                problems.append(f"run {s}-{e} does not end with <|im_end|>")
            if full[max(0, s - len(header)):s] != header:
                problems.append(f"run {s}-{e} not preceded by the assistant header")
            if e < len(full) and full[e] != nl_id:
                problems.append(f"token after run {s}-{e} is {tok.convert_ids_to_tokens(full[e])!r}, not newline")
        if problems:
            structure_fail.append({"id": row["id"], "problems": problems})

        if any(normalize_text(m["content"]) != m["content"].strip() for m in row["messages"] if m["role"] == "user"):
            not_normalised += 1

        # Prompt identity, one check per assistant turn.
        for k, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            if k == 1:  # eval_generate.py is single-turn: the first user message only
                prompt = eval_format_prompt(tok, normalize_text(row["messages"][0]["content"]), "chatml")
                p_ids = ids_of(tok, prompt)
                n_eval_checked += 1
                if full[:len(p_ids)] != p_ids or labels[len(p_ids) - 1] != IGNORE_INDEX \
                        or labels[len(p_ids)] == IGNORE_INDEX:
                    eval_mismatch.append(describe_mismatch(tok, row["id"], "eval_generate", p_ids, full))
            # demo/app.py default: tokenizer's own template on the conversation so far.
            text = demo_tok.apply_chat_template(demo_messages(row["messages"][:k]), tokenize=False,
                                                add_generation_prompt=True)
            p_ids = ids_of(demo_tok, text)
            n_demo_checked += 1
            if full[:len(p_ids)] != p_ids or labels[len(p_ids) - 1] != IGNORE_INDEX \
                    or labels[len(p_ids)] == IGNORE_INDEX:
                demo_mismatch.append(describe_mismatch(tok, row["id"], f"demo turn {k}", p_ids, full))
            if k == 1:
                n_prompt = len(p_ids)

        key = f"{row['lang']}/{row['task']}"
        n_trained = sum(lab != IGNORE_INDEX for lab in labels)
        for k2 in (key, "ALL"):
            lens[k2]["total"].append(len(full))
            lens[k2]["prompt"].append(n_prompt)
            lens[k2]["trained"].append(n_trained)

        if shown < show and (shown == 0 or len(row["messages"]) > 2 or row["lang"] != "en"):
            print(f"--- {name} row {row['id']} ({key}), {len(full)} tokens, {n_trained} trained:")
            print(render_mask(tok, ex))
            shown += 1

    by_group = {k: {kind: length_stats(v, max_length) for kind, v in d.items()} for k, d in sorted(lens.items())}
    return {
        "rows": len(rows),
        "seconds": round(time.time() - t0, 1),
        "prompt_identity": {
            "eval_generate_checked": n_eval_checked, "eval_generate_mismatches": len(eval_mismatch),
            "demo_turns_checked": n_demo_checked, "demo_mismatches": len(demo_mismatch),
            "user_turns_changed_by_normalize_text": not_normalised,
            "examples": (eval_mismatch + demo_mismatch)[:10],
        },
        "loss_mask": {
            "check_mask_failures": len(mask_fail), "structure_failures": len(structure_fail),
            "examples": (mask_fail + structure_fail)[:10],
            "trained_tokens": sum(lens["ALL"]["trained"]), "total_tokens": sum(lens["ALL"]["total"]),
        },
        "lengths": {
            f"rows_over_{max_length}": sum(x > max_length for x in lens["ALL"]["total"]),
            "note": f"train_sft.py never truncates: rows over --max-length {max_length} stop the run, "
                    "or are dropped with --drop-long",
            "by_lang_task": by_group,
        },
    }


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    demo_tok = AutoTokenizer.from_pretrained(args.released_model)  # demo default: its own template
    im_end_id = tok.convert_tokens_to_ids(IM_END)
    nl_id = ids_of(tok, "\n")
    assert len(nl_id) == 1, nl_id
    nl_id = nl_id[0]

    report = {"data_dir": str(data_dir), "tokenizer": args.tokenizer, "released_model": args.released_model,
              "max_length": args.max_length, "limit": args.limit, "splits": {}}
    samples = []
    for split in ("train", "val"):
        rows = read_rows(data_dir / f"{split}.jsonl", args.limit)
        print(f"{split}: auditing {len(rows)} rows", flush=True)
        report["splits"][split] = audit_split(split, rows, tok, demo_tok, args.max_length, im_end_id,
                                              nl_id, args.show if split == "train" else 0)
        # Template check samples: single- and multi-turn prompts from this split.
        samples += [demo_messages(r["messages"][:k]) for r in rows[:200] for k in range(1, len(r["messages"]), 2)]

    print("checking shipped chat templates ...", flush=True)
    report["chat_templates"] = check_templates(tok, args.released_model, args.ablations_repo, samples)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Short summary.
    ok = True
    print("\n=== SFT pipeline audit ===")
    for split, r in report["splits"].items():
        pi, lm, ln = r["prompt_identity"], r["loss_mask"], r["lengths"]
        allst = ln["by_lang_task"]["ALL"]["total"]
        print(f"[{split}] {r['rows']} rows | prompt identity: eval_generate {pi['eval_generate_mismatches']}/"
              f"{pi['eval_generate_checked']} mismatches, demo {pi['demo_mismatches']}/{pi['demo_turns_checked']} | "
              f"mask: {lm['check_mask_failures']} check_mask failures, {lm['structure_failures']} structure failures | "
              f"tokens mean {allst['mean']} p99 {allst['p99']} max {allst['max']}, "
              f"{ln[f'rows_over_{args.max_length}']} over {args.max_length}")
        ok &= not (pi["eval_generate_mismatches"] or pi["demo_mismatches"] or lm["check_mask_failures"]
                   or lm["structure_failures"])
    for name, t in report["chat_templates"].items():
        if name.startswith("_"):
            continue
        print(f"[template] {name}: text mismatches {t['template_text_mismatches']}/{t['samples']}, "
              f"id mismatches {t['token_id_mismatches_vs_base']}, system prompt inserted: {t['inserts_system_prompt']}")
        ok &= not (t["template_text_mismatches"] or t["token_id_mismatches_vs_base"] or t["inserts_system_prompt"])
    print(f"wrote {out}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED: see the json")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
