"""Supervised fine-tuning (SFT) of a causal LM on ChatML conversations, loss on assistant tokens only.

Input: `train.jsonl` / `val.jsonl` from `scripts/data/04_build_sft_dataset.py`, one object per
line with a `messages` list (see SPEC). Each conversation is rendered with the ChatML format
of `urdullm/chat.py` and tokenised once; the loss mask is built from the tokenizer's offset
mapping so that exactly the assistant replies and their closing `<|im_end|>` are trained on
(system/user turns, the `<|im_start|>assistant\\n` headers and padding get label -100).
This is checked for every example before training starts, and one example is printed with
its mask.

The saved tokenizer gets `chat_template = CHATML_TEMPLATE` and `eos_token = <|im_end|>`, and
the saved generation config stops on `<|im_end|>` (and `<|endoftext|>`), so `model.generate`
ends at the end of the assistant turn.

Training uses the Hugging Face `Trainer` (bf16 autocast over fp32 master weights, fused AdamW,
cosine schedule with warmup, length-grouped batches with dynamic padding). We use our own
collator instead of trl's SFTTrainer so the masking is explicit and verified here.

Example (SFT of the 80 % Urdu CPT checkpoint):
    cd /workspace/urdu-english-qwen
    python scripts/train_sft.py --model /workspace/checkpoints/cpt_u80/final \
        --output-dir /workspace/checkpoints/sft_cpt_u80

Outputs in --output-dir: log.jsonl, run_config.json, final/ (model + tokenizer).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer  # noqa: E402
from transformers.trainer_callback import PrinterCallback  # noqa: E402

# Generic Trainer plumbing shared with CPT (logging, run metadata, LoRA, saving).
from train_cpt import (  # noqa: E402
    JsonlLogger,
    add_common_train_args,
    apply_lora,
    build_training_arguments,
    export_run_logs,
    find_resume_checkpoint,
    git_commit,
    last_eval_step,
    library_versions,
    prepare_output_dir,
    save_final,
)
from urdullm.chat import CHATML_TEMPLATE, IM_END, render_with_assistant_spans  # noqa: E402

IGNORE_INDEX = -100


def tokenize_example(tokenizer, messages: list[dict]) -> dict:
    """Tokenise one conversation and build its assistant-only label mask.

    A token is trained on iff its character span lies inside an assistant span
    (reply content + `<|im_end|>`). Returns input_ids and labels as lists of ints.
    """
    text, spans = render_with_assistant_spans(messages)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    labels = []
    for tok_id, (start, end) in zip(enc["input_ids"], enc["offset_mapping"]):
        inside = any(s <= start and end <= e for s, e in spans)
        labels.append(tok_id if inside else IGNORE_INDEX)
    return {"input_ids": enc["input_ids"], "labels": labels}


def check_mask(tokenizer, messages: list[dict], ex: dict) -> None:
    """Assert that the trained tokens decode to exactly the assistant replies + <|im_end|>.

    Also catches tokens straddling a span boundary (they would be dropped by
    `tokenize_example` and the decoded text would not match).
    """
    expected = "".join(m["content"] + IM_END for m in messages if m["role"] == "assistant")
    trained = tokenizer.decode([t for t in ex["labels"] if t != IGNORE_INDEX], skip_special_tokens=False)
    if trained != expected:
        raise AssertionError(f"label mask mismatch:\n expected {expected!r}\n got      {trained!r}")


def show_example(tokenizer, ex: dict) -> None:
    """Print one tokenised example: trained segments in [[...]], masked text as is."""
    print("=" * 80 + "\nMask check, one example (trained tokens shown inside [[ ]]):")
    out, cur, cur_trained = [], [], None
    for tok_id, lab in zip(ex["input_ids"], ex["labels"]):
        trained = lab != IGNORE_INDEX
        if cur_trained is not None and trained != cur_trained:
            seg = tokenizer.decode(cur)
            out.append(f"[[{seg}]]" if cur_trained else seg)
            cur = []
        cur.append(tok_id)
        cur_trained = trained
    seg = tokenizer.decode(cur)
    out.append(f"[[{seg}]]" if cur_trained else seg)
    print("".join(out))
    n_train = sum(lab != IGNORE_INDEX for lab in ex["labels"])
    print(f"tokens: {len(ex['input_ids'])}, trained: {n_train}, masked: {len(ex['input_ids']) - n_train}")
    print("=" * 80, flush=True)


def load_split(path: Path, tokenizer, max_length: int, drop_long: bool) -> tuple[list[dict], dict]:
    if not path.exists():
        sys.exit(f"missing SFT file: {path}")
    examples, too_long = [], []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                # Strip surrounding whitespace: a reply starting with "\n" would otherwise merge with
                # the "\n" of the "<|im_start|>assistant\n" header into one BPE token, which differs
                # from the inference-time tokenisation and blurs the mask boundary.
                messages = [{"role": m["role"], "content": m["content"].strip()} for m in row["messages"]]
                ex = tokenize_example(tokenizer, messages)
                check_mask(tokenizer, messages, ex)
            except (KeyError, TypeError, AttributeError, ValueError, AssertionError) as e:
                sys.exit(f"{path}:{line_no} (id={row.get('id')}): {e}")
            if not any(lab != IGNORE_INDEX for lab in ex["labels"]):
                sys.exit(f"{path}:{line_no}: no assistant tokens to train on")
            if len(ex["input_ids"]) > max_length:
                too_long.append(row.get("id", line_no))
                continue
            examples.append(ex)
    if too_long and not drop_long:
        sys.exit(f"{path}: {len(too_long)} examples exceed --max-length {max_length} (e.g. {too_long[:5]}); "
                 "fix the data or pass --drop-long")
    stats = {
        "examples": len(examples),
        "dropped_too_long": len(too_long),
        "tokens": sum(len(e["input_ids"]) for e in examples),
        "trained_tokens": sum(sum(lab != IGNORE_INDEX for lab in e["labels"]) for e in examples),
    }
    print(f"{path.name}: {stats}")
    return examples, stats


class SFTTrainer(Trainer):
    """Trainer whose eval batches are always the same (validation set in a fixed order).

    With `group_by_length` the stock Trainer also length-groups the eval set with a random
    sampler that keeps its state across evaluations (persistent dataloader), so the batch
    composition, and hence the batch-averaged eval_loss, changed between evaluations of the
    same weights. We pre-sort the validation set by length instead (same padding savings).
    """

    def _get_eval_sampler(self, eval_dataset):
        return torch.utils.data.SequentialSampler(eval_dataset)


class PadCollator:
    """Right-pad a batch to its longest sequence (rounded up to a multiple of 8)."""

    def __init__(self, pad_id: int, multiple: int = 8):
        self.pad_id = pad_id
        self.multiple = multiple

    def __call__(self, features: list[dict]) -> dict:
        n = max(len(f["input_ids"]) for f in features)
        n = math.ceil(n / self.multiple) * self.multiple
        batch = {"input_ids": [], "labels": [], "attention_mask": []}
        for f in features:
            pad = n - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_id] * pad)
            # Padding is labelled IGNORE_INDEX so it never contributes to the loss.
            batch["labels"].append(f["labels"] + [IGNORE_INDEX] * pad)
            batch["attention_mask"].append([1] * len(f["input_ids"]) + [0] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


def configure_chat_tokenizer(tokenizer, model) -> None:
    """ChatML template, <|im_end|> as end-of-turn/EOS, <|endoftext|> as padding."""
    tokenizer.chat_template = CHATML_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    tokenizer.eos_token = IM_END
    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
    eot_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    model.config.eos_token_id = im_end_id
    model.config.pad_token_id = tokenizer.pad_token_id
    if model.generation_config is not None:
        model.generation_config.eos_token_id = [im_end_id, eot_id]
        model.generation_config.pad_token_id = tokenizer.pad_token_id


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Hub id or directory (base or CPT checkpoint)")
    p.add_argument("--data-dir", default="/workspace/data/sft")
    p.add_argument("--output-dir", required=True, help="e.g. /workspace/checkpoints/sft_cpt_u80")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--drop-long", action="store_true", help="drop (and count) examples longer than --max-length")
    p.add_argument("--eval-every", type=int, default=50, help="optimizer steps between evaluations")
    p.add_argument("--no-group-by-length", action="store_true", help="plain random batches")
    add_common_train_args(p)
    # micro-batch 4: a worst-case batch of 4 x 1024 tokens stays far below 32 GB (8 x 1024 would
    # need ~30 GB, the same as CPT); length grouping puts the longest batch first, so an OOM shows at once.
    p.set_defaults(lr=2e-5, epochs=2.0, effective_batch=32, micro_batch=4)
    args = p.parse_args()
    if args.effective_batch % args.micro_batch:
        p.error("--effective-batch must be a multiple of --micro-batch")
    return args


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    prepare_output_dir(output_dir, args.overwrite)
    data_dir = Path(args.data_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    for tok in ("<|im_start|>", IM_END, "<|endoftext|>"):
        if tokenizer.convert_tokens_to_ids(tok) == tokenizer.unk_token_id or tok not in tokenizer.get_vocab():
            sys.exit(f"tokenizer of {args.model} has no single token {tok}")

    train_examples, train_stats = load_split(data_dir / "train.jsonl", tokenizer, args.max_length, args.drop_long)
    val_examples, val_stats = load_split(data_dir / "val.jsonl", tokenizer, args.max_length, args.drop_long)
    val_examples.sort(key=lambda e: len(e["input_ids"]), reverse=True)  # fixed eval order, little padding
    show_example(tokenizer, train_examples[0])

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation=args.attn_impl)
    model.config.use_cache = False
    configure_chat_tokenizer(tokenizer, model)
    if args.lora:
        model = apply_lora(model, args)

    grad_accum = args.effective_batch // args.micro_batch
    training_args = build_training_arguments(
        args,
        output_dir,
        grad_accum,
        train_sampling_strategy="random" if args.no_group_by_length else "group_by_length",
        include_num_input_tokens_seen="non_padding",
    )

    resume, resume_step = find_resume_checkpoint(args, output_dir, training_args)
    logger = JsonlLogger(
        output_dir / "log.jsonl",
        lambda state: state.num_input_tokens_seen,
        resume_step=resume_step,
        examples_per_step=args.effective_batch,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_examples,
        eval_dataset=val_examples,
        data_collator=PadCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
        callbacks=[logger],
    )
    trainer.remove_callback(PrinterCallback)

    steps_per_epoch = math.ceil(len(train_examples) / args.effective_batch)
    run_config = {
        "script": "train_sft.py",
        "args": vars(args),
        "data": {"train": train_stats, "val": val_stats},
        "gradient_accumulation_steps": grad_accum,
        "optimizer_steps": math.ceil(steps_per_epoch * args.epochs) if args.max_steps < 0 else args.max_steps,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "versions": library_versions(),
        "git_commit": git_commit(),
        "resumed_from": resume,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    if last_eval_step(trainer) != trainer.state.global_step:
        trainer.evaluate()
    train_runtime = time.time() - t0

    save_final(trainer.model, tokenizer, output_dir / "final", args.save_dtype)

    run_config["train_runtime_s"] = round(train_runtime, 1)
    run_config["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    run_config["final_eval_loss"] = next(
        (h["eval_loss"] for h in reversed(trainer.state.log_history) if "eval_loss" in h), None
    )
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    export_run_logs(output_dir, args.results_dir)
    print(f"done in {train_runtime / 60:.1f} min; final model in {output_dir / 'final'}")


if __name__ == "__main__":
    main()
