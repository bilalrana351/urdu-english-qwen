"""Continual pre-training (CPT) of Qwen2.5-0.5B on a mix of Urdu and English token blocks.

Reads the pre-tokenised block files written by `scripts/data/03_build_cpt_blocks.py`
(`np.uint32`, shape (N, 1024), opened with mmap) and trains a causal LM on them with the
Hugging Face `Trainer` (bf16 autocast over fp32 master weights, fused AdamW, cosine schedule
with warmup, gradient clipping and accumulation).

A run with Urdu share p and total budget T blocks uses the FIRST round(p*T) rows of
`urdu_train.npy` and the FIRST T - round(p*T) rows of `english_train.npy`, shuffled with a
fixed seed, for one epoch. Urdu and English validation loss are evaluated separately at
step 0, every --eval-every steps and at the end.

Outputs in --output-dir:
    log.jsonl         one JSON object per train-log / eval event (step, tokens_seen, elapsed_s, ...)
    run_config.json   all arguments, library versions, git commit, blocks used per language
    final/            the trained model + tokenizer (save_pretrained format, bf16 by default)

Example (Urdu share 80 %, 64 blocks = 65k tokens per optimizer step):
    cd /workspace/urdu-english-qwen
    python scripts/train_cpt.py --urdu-frac 0.8 --total-blocks 48000 \
        --output-dir /workspace/checkpoints/cpt_u80

The small helpers at the top (JsonlLogger, run metadata) are also imported by train_sft.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# Less fragmentation with the large, varying-size logits tensors (must be set before CUDA init).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_callback import PrinterCallback  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402

DEFAULT_LORA_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


# --------------------------------------------------------------------------------------
# Helpers shared with train_sft.py
# --------------------------------------------------------------------------------------


def library_versions() -> dict:
    import accelerate
    import peft
    import transformers

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "peft": peft.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        import liger_kernel  # noqa: F401
        from importlib.metadata import version

        versions["liger_kernel"] = version("liger_kernel")
    except ImportError:
        pass
    return versions


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None  # the instance copy is rsynced without .git


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    """Refuse to clobber a finished run unless --overwrite is given."""
    if (output_dir / "final").exists() and not overwrite:
        sys.exit(f"{output_dir}/final already exists; pass --overwrite to retrain, or pick another --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)


def export_run_logs(output_dir: Path, results_dir: str) -> None:
    """Copy log.jsonl and run_config.json to <results_dir>/<run name> (committed with the repo)."""
    if not results_dir:
        return
    dest = Path(results_dir) / output_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("log.jsonl", "run_config.json"):
        shutil.copy2(output_dir / name, dest / name)
    print(f"copied logs to {dest}")


def apply_lora(model, args):
    """Wrap `model` with a LoRA adapter (only used with --lora)."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.lora_target_modules.split(",") if m.strip()],
        modules_to_save=[m.strip() for m in args.lora_modules_to_save.split(",") if m.strip()] or None,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def save_final(model, tokenizer, out_dir: Path, save_dtype: str) -> None:
    """Save a plain (LoRA-merged) model + tokenizer with save_pretrained."""
    if hasattr(model, "merge_and_unload"):  # peft model: fold the adapter into the weights
        model = model.merge_and_unload()
    model = getattr(model, "_orig_mod", model)  # unwrap torch.compile if present
    model = model.to(torch.bfloat16 if save_dtype == "bf16" else torch.float32)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


def add_common_train_args(p: argparse.ArgumentParser) -> None:
    """Arguments shared by CPT and SFT (optimisation, speed, LoRA, bookkeeping)."""
    g = p.add_argument_group("optimisation")
    g.add_argument("--lr", type=float, required=False)
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--warmup-ratio", type=float, default=0.03)
    g.add_argument("--max-grad-norm", type=float, default=1.0)
    g.add_argument("--epochs", type=float, default=1.0)
    g.add_argument("--max-steps", type=int, default=-1, help="override the number of optimizer steps (debug/benchmark)")
    g.add_argument("--effective-batch", type=int, help="sequences per optimizer step")
    g.add_argument("--micro-batch", type=int, help="sequences per forward/backward pass")
    g.add_argument("--eval-batch", type=int, default=8)
    g.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("speed")
    g.add_argument(
        "--liger",
        choices=["off", "flce", "all"],
        default="off",
        help="Liger kernels: 'flce' = fused linear+cross-entropy only (never materialises the logits), "
        "'all' = also RMSNorm/SwiGLU/RoPE. Off by default: slower than plain PyTorch on the RTX 5090 in our tests.",
    )
    g.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="torch.compile the model (default on; about 30-60 s of compilation at the start)",
    )
    g.add_argument("--grad-ckpt", action="store_true", help="activation checkpointing (saves memory, ~20-30%% slower)")
    g.add_argument(
        "--attn-impl",
        default="kernels-community/flash-attn2",
        help="attention implementation for from_pretrained: the FlashAttention-2 kernel from the Hub "
        "(`kernels` package, fastest with torch.compile in our tests) or 'sdpa'",
    )
    g.add_argument("--optim", default="adamw_torch_fused")
    g.add_argument("--num-workers", type=int, default=2)

    g = p.add_argument_group("LoRA (off by default: full fine-tuning)")
    g.add_argument("--lora", action="store_true")
    g.add_argument("--lora-r", type=int, default=64)
    g.add_argument("--lora-alpha", type=int, default=128)
    g.add_argument("--lora-dropout", type=float, default=0.05)
    g.add_argument("--lora-target-modules", default=DEFAULT_LORA_TARGETS)
    g.add_argument("--lora-modules-to-save", default="", help="e.g. 'embed_tokens,lm_head' to also train these fully")

    g = p.add_argument_group("bookkeeping")
    g.add_argument("--log-every", type=int, default=10, help="optimizer steps between train-loss log lines")
    g.add_argument("--save-every", type=int, default=0, help="save a resumable checkpoint every N steps (0 = never)")
    g.add_argument("--resume", action="store_true", help="resume from the last checkpoint-* in --output-dir")
    g.add_argument("--save-dtype", choices=["bf16", "fp32"], default="bf16")
    g.add_argument("--overwrite", action="store_true", help="allow overwriting an existing <output-dir>/final")
    g.add_argument(
        "--results-dir",
        default=str(REPO_ROOT / "results" / "runs"),
        help="at the end, copy log.jsonl and run_config.json to <results-dir>/<output-dir name> ('' to skip)",
    )


def build_training_arguments(args, output_dir: Path, grad_accum: int, **extra) -> TrainingArguments:
    """TrainingArguments common to CPT and SFT."""
    return TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.eval_batch,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_ratio,  # a float in [0, 1) is a ratio of total steps in transformers 5.x
        max_grad_norm=args.max_grad_norm,
        optim=args.optim,
        bf16=True,  # autocast; master weights and optimizer state stay fp32
        tf32=True,
        use_liger_kernel=args.liger != "off",
        liger_kernel_config=(
            {"fused_linear_cross_entropy": True, "rms_norm": False, "swiglu": False, "rope": False}
            if args.liger == "flce"
            else None
        ),
        torch_compile=args.torch_compile,
        activation_checkpointing=args.grad_ckpt,
        eval_strategy="steps",
        eval_steps=args.eval_every,
        eval_on_start=True,
        prediction_loss_only=True,  # never keep the (huge) logits around during eval
        logging_strategy="steps",
        logging_steps=args.log_every,
        # The NaN filter does a host sync on every micro-batch; we log the raw loss instead.
        logging_nan_inf_filter=False,
        save_strategy="steps" if args.save_every > 0 else "no",
        save_steps=args.save_every if args.save_every > 0 else 500,
        save_total_limit=1,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=args.num_workers > 0,
        report_to="none",
        disable_tqdm=True,
        seed=args.seed,
        data_seed=args.seed,
        **extra,
    )


class JsonlLogger(TrainerCallback):
    """Write one JSON line per Trainer log event to <output_dir>/log.jsonl.

    Train events get `train_loss`, `lr`, `grad_norm`, `tokens_per_s` (training time only,
    eval excluded) and `peak_mem_gb`; eval events get `eval_<name>_loss`. Every event has
    `step`, `tokens_seen` and `elapsed_s` (wall time since the start of training).
    `tokens_seen_fn(state)` returns the number of (non-padding) training tokens consumed so
    far; `examples_per_step` (sequences per optimizer step) adds `examples_per_s`.
    """

    def __init__(self, path: Path, tokens_seen_fn, resume_step: int | None = None, examples_per_step: int | None = None):
        self.path = path
        self.tokens_seen_fn = tokens_seen_fn
        self.examples_per_step = examples_per_step
        self.steps_at_last_log = 0
        self.elapsed_offset = 0.0
        if resume_step is not None and path.exists():
            # Resuming: keep the history up to the checkpoint, drop events logged after it.
            kept = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            kept = [r for r in kept if r["step"] <= resume_step]
            path.write_text("".join(json.dumps(r) + "\n" for r in kept))
            self.elapsed_offset = kept[-1]["elapsed_s"] if kept else 0.0
        self.fh = open(path, "a" if resume_step is not None else "w", encoding="utf-8")
        self.t0 = None
        self.step_t = None
        self.train_time = 0.0  # seconds spent inside optimizer steps since the last train log
        self.tokens_at_last_log = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()
        self.tokens_at_last_log = self.tokens_seen_fn(state)
        self.steps_at_last_log = state.global_step

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_t = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        self.train_time += time.time() - self.step_t

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        rec = {
            "step": state.global_step,
            "tokens_seen": int(self.tokens_seen_fn(state)),
            "elapsed_s": round(self.elapsed_offset + time.time() - (self.t0 or time.time()), 2),
        }
        if "loss" in logs:
            # Throughput over the interval; the .item() in the Trainer's logging has just
            # synchronised the GPU, so the accumulated step times are accurate.
            new_tokens = rec["tokens_seen"] - self.tokens_at_last_log
            tps = new_tokens / self.train_time if self.train_time > 0 else float("nan")
            rec.update(
                train_loss=logs["loss"],
                lr=logs.get("learning_rate"),
                grad_norm=float(logs["grad_norm"]) if logs.get("grad_norm") is not None else None,
                tokens_per_s=round(tps, 1),
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
            )
            if self.examples_per_step and self.train_time > 0:
                steps = state.global_step - self.steps_at_last_log
                rec["examples_per_s"] = round(steps * self.examples_per_step / self.train_time, 2)
            self.train_time, self.tokens_at_last_log = 0.0, rec["tokens_seen"]
            self.steps_at_last_log = state.global_step
            print(
                f"step {rec['step']:>6}  loss {rec['train_loss']:.4f}  lr {rec['lr']:.2e}  "
                f"{tps:,.0f} tok/s  peak {rec['peak_mem_gb']} GB  elapsed {rec['elapsed_s']:.0f}s",
                flush=True,
            )
        eval_keys = {k: v for k, v in logs.items() if k.startswith("eval_") and k.endswith("_loss")}
        if eval_keys:
            rec.update(eval_keys)
            print(f"step {rec['step']:>6}  " + "  ".join(f"{k} {v:.4f}" for k, v in eval_keys.items()), flush=True)
        if len(rec) > 3:
            self.fh.write(json.dumps(rec) + "\n")
            self.fh.flush()

    def on_train_end(self, args, state, control, **kwargs):
        self.fh.flush()


def find_resume_checkpoint(args, output_dir: Path, training_args) -> tuple[str | None, int | None]:
    """With --resume, return (last checkpoint dir, its step); also skip the step-0 eval then."""
    if not args.resume:
        return None, None
    ckpt = get_last_checkpoint(str(output_dir))
    if ckpt is None:
        print("--resume given but no checkpoint found; starting from scratch")
        return None, None
    training_args.eval_on_start = False  # already evaluated before the interruption
    step = json.loads((Path(ckpt) / "trainer_state.json").read_text())["global_step"]
    print(f"resuming from {ckpt} (step {step})")
    return ckpt, step


def last_eval_step(trainer) -> int | None:
    steps = [h["step"] for h in trainer.state.log_history if any(k.startswith("eval_") for k in h)]
    return max(steps) if steps else None


# --------------------------------------------------------------------------------------
# CPT data
# --------------------------------------------------------------------------------------


class BlockDataset(torch.utils.data.Dataset):
    """Rows from one or more mmap'ed (N, L) uint32 block arrays, in a given order.

    `index` is an int array of shape (n, 2): (source id, row) pairs.
    """

    def __init__(self, arrays: list[np.ndarray], index: np.ndarray):
        self.arrays = arrays
        self.index = index

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        src, row = self.index[i]
        return {"input_ids": torch.from_numpy(self.arrays[src][row].astype(np.int64))}


def collate_blocks(features: list[dict]) -> dict:
    input_ids = torch.stack([f["input_ids"] for f in features])
    # Labels = inputs; the model shifts them internally. Full blocks, so no padding/mask.
    return {"input_ids": input_ids, "labels": input_ids.clone()}


def open_blocks(path: Path, vocab_size: int) -> np.ndarray:
    if not path.exists():
        sys.exit(f"missing block file: {path}")
    arr = np.load(path, mmap_mode="r")
    if arr.dtype != np.uint32 or arr.ndim != 2:
        sys.exit(f"{path}: expected a 2-D uint32 array, got {arr.dtype} {arr.shape}")
    # Cheap sanity check on the first rows (a full scan of a 0.5 GB file is not worth it).
    if arr.shape[0] and int(arr[: min(64, len(arr))].max()) >= vocab_size:
        sys.exit(f"{path}: token id >= vocabulary size {vocab_size}; wrong tokenizer?")
    return arr


def build_train_index(n_urdu: int, n_english: int, seed: int) -> np.ndarray:
    """(source, row) pairs for the first n_urdu Urdu rows and first n_english English rows, shuffled."""
    index = np.concatenate(
        [
            np.stack([np.zeros(n_urdu, np.int64), np.arange(n_urdu)], axis=1),
            np.stack([np.ones(n_english, np.int64), np.arange(n_english)], axis=1),
        ]
    )
    np.random.default_rng(seed).shuffle(index)  # shuffles rows of the (n, 2) array
    return index


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Hub id or local directory")
    p.add_argument("--data-dir", default="/workspace/data/cpt")
    p.add_argument("--output-dir", required=True, help="e.g. /workspace/checkpoints/cpt_u80")
    p.add_argument("--urdu-frac", type=float, required=True, help="share of Urdu blocks, 0..1")
    p.add_argument("--total-blocks", type=int, required=True, help="total training blocks (Urdu + English)")
    p.add_argument("--eval-blocks", type=int, default=256, help="blocks of each validation file used for eval")
    p.add_argument("--eval-every", type=int, default=100, help="optimizer steps between evaluations")
    add_common_train_args(p)
    # micro-batch 8: ~47k tok/s, 29.9 GB peak on the RTX 5090 (needs the GPU to itself);
    # use --micro-batch 4 (~43k tok/s, 19 GB) if anything else is using the GPU.
    p.set_defaults(lr=5e-5, effective_batch=64, micro_batch=8)
    args = p.parse_args()
    if not 0.0 <= args.urdu_frac <= 1.0:
        p.error("--urdu-frac must be in [0, 1]")
    if args.effective_batch % args.micro_batch:
        p.error("--effective-batch must be a multiple of --micro-batch")
    return args


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    prepare_output_dir(output_dir, args.overwrite)
    data_dir = Path(args.data_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    vocab = len(tokenizer)

    # ---- data -------------------------------------------------------------------------
    urdu = open_blocks(data_dir / "urdu_train.npy", vocab)
    english = open_blocks(data_dir / "english_train.npy", vocab)
    seq_len = urdu.shape[1]
    n_urdu = round(args.urdu_frac * args.total_blocks)
    n_english = args.total_blocks - n_urdu
    if n_urdu > len(urdu):
        sys.exit(f"need {n_urdu} Urdu blocks but urdu_train.npy has only {len(urdu)}")
    if n_english > len(english):
        sys.exit(f"need {n_english} English blocks but english_train.npy has only {len(english)}")
    if args.total_blocks % args.effective_batch:
        print(f"note: --total-blocks is not a multiple of {args.effective_batch}; the last step is smaller")
    train_ds = BlockDataset([urdu, english], build_train_index(n_urdu, n_english, args.seed))

    eval_sets = {}
    for name, fname in [("urdu", "urdu_val.npy"), ("english", "english_val.npy")]:
        arr = open_blocks(data_dir / fname, vocab)
        k = min(args.eval_blocks, len(arr))
        # First k rows: the files are already in random document order, so this is a fixed random subset.
        eval_sets[name] = BlockDataset([arr], np.stack([np.zeros(k, np.int64), np.arange(k)], axis=1))
    print(f"train blocks: {n_urdu} Urdu + {n_english} English = {len(train_ds)} ({len(train_ds) * seq_len / 1e6:.1f} M tokens)")

    # ---- model ------------------------------------------------------------------------
    # fp32 master weights; the forward/backward runs in bf16 autocast (bf16=True below).
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation=args.attn_impl)
    model.config.use_cache = False
    if args.lora:
        model = apply_lora(model, args)

    grad_accum = args.effective_batch // args.micro_batch
    training_args = build_training_arguments(
        args, output_dir, grad_accum, train_sampling_strategy="sequential"  # we shuffled with our own seed
    )

    def tokens_seen(state) -> int:
        return min(state.global_step * args.effective_batch, len(train_ds)) * seq_len

    resume, resume_step = find_resume_checkpoint(args, output_dir, training_args)
    logger = JsonlLogger(output_dir / "log.jsonl", tokens_seen, resume_step=resume_step)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_sets,
        data_collator=collate_blocks,
        processing_class=tokenizer,
        callbacks=[logger],
    )
    trainer.remove_callback(PrinterCallback)  # JsonlLogger prints a compact line instead

    run_config = {
        "script": "train_cpt.py",
        "args": vars(args),
        "blocks_used": {"urdu": n_urdu, "english": n_english, "total": len(train_ds)},
        "seq_len": seq_len,
        "train_tokens": len(train_ds) * seq_len,
        "gradient_accumulation_steps": grad_accum,
        "optimizer_steps": math.ceil(len(train_ds) / args.effective_batch) if args.max_steps < 0 else args.max_steps,
        "eval_blocks": {k: len(v) for k, v in eval_sets.items()},
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "versions": library_versions(),
        "git_commit": git_commit(),
        "resumed_from": resume,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    if last_eval_step(trainer) != trainer.state.global_step:
        trainer.evaluate()  # final evaluation, logged through JsonlLogger
    train_runtime = time.time() - t0

    save_final(trainer.model, tokenizer, output_dir / "final", args.save_dtype)

    run_config["train_runtime_s"] = round(train_runtime, 1)
    run_config["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    run_config["final_eval"] = {
        k: v for h in trainer.state.log_history if h["step"] == trainer.state.global_step for k, v in h.items()
        if k.startswith("eval_") and k.endswith("_loss")
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    export_run_logs(output_dir, args.results_dir)
    print(f"done in {train_runtime / 60:.1f} min; final model in {output_dir / 'final'}")


if __name__ == "__main__":
    main()
