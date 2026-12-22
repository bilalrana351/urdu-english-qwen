"""Weight-space combinations of same-architecture checkpoints (chat vector, WiSE-FT, model soup).

Modes (all tensors are combined name by name; every input must have the same tensor names
and shapes, and the same tokenizer ids):

- `chat-vector`:  out = A + alpha * (instruct - base)
  Adds the "chat vector" of the official Qwen2.5-0.5B-Instruct (its difference from the base
  model it was tuned from) to our model A. `--skip-embeddings` keeps A's embedding matrix
  (and `lm_head`, if a checkpoint has an untied one) unchanged.
- `interpolate`:  out = (1 - alpha) * A + alpha * B
  WiSE-FT style: A = an SFT model, B = its CPT parent or the base model. alpha=0 gives A,
  alpha=1 gives B.
- `soup`:         out = sum_i w_i * M_i  with weights normalised to sum to 1 (uniform by default)

Memory: tensors are read one at a time with `safetensors.safe_open`, combined in float32,
cast to `--save-dtype` and streamed straight into the output file, so peak memory is a few
tensors (the 151936 x 896 embedding is the largest, ~0.5 GB in float32), never whole models.

Dtypes: the Qwen originals and our checkpoints are all stored in bfloat16 (checked from the
safetensors headers on the Hub). Arithmetic is always done in float32 whatever the input
dtypes are; the result is saved in `--save-dtype` (bf16 by default, like our checkpoints;
fp32 keeps small deltas such as alpha * chat-vector from being rounded away).

Inputs can be Hub ids, Hub ids with a subfolder written as `repo_id:subfolder` (the
ablations repo keeps each checkpoint in its own folder), or local directories:

    Qwen/Qwen2.5-0.5B
    bilalrana351/qwen2.5-0.5b-urdu-english
    bilalrana351/qwen2.5-0.5b-urdu-english-ablations:sft_cpt_u80
    /workspace/checkpoints/sft_cpt_u70/final

Output: a normal `save_pretrained`-style directory (config.json, generation_config.json,
model.safetensors, tokenizer files) that loads with AutoModelForCausalLM/AutoTokenizer, plus
merge_info.json (mode, alpha/weights, inputs with resolved Hub revisions, per-tensor change
summary). Config, generation config and tokenizer come from the first model (A). By default
the tokenizer gets the project's ChatML template (urdullm.chat.CHATML_TEMPLATE) and
<|im_end|> as EOS, exactly like train_sft.py sets them on the SFT checkpoints
(`--template keep` leaves A's tokenizer and config as they are).

If <out>/model.safetensors and <out>/merge_info.json already exist the run is skipped
(resumable); pass --overwrite to redo it.

Examples (GPU box, from the repo root):

    python scripts/merge_weights.py chat-vector --model-a bilalrana351/qwen2.5-0.5b-urdu-english \\
        --alpha 0.5 --out /workspace/checkpoints/merge_cv_a0.5
    python scripts/merge_weights.py chat-vector --model-a bilalrana351/qwen2.5-0.5b-urdu-english \\
        --alpha 0.5 --skip-embeddings --out /workspace/checkpoints/merge_cv_a0.5_noemb
    python scripts/merge_weights.py interpolate --model-a bilalrana351/qwen2.5-0.5b-urdu-english \\
        --model-b bilalrana351/qwen2.5-0.5b-urdu-cpt --alpha 0.3 --out /workspace/checkpoints/wise_a0.3
    python scripts/merge_weights.py soup --models bilalrana351/qwen2.5-0.5b-urdu-english \\
        bilalrana351/qwen2.5-0.5b-urdu-english-ablations:sft_cpt_u80 --out /workspace/checkpoints/soup_u70_u80
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import statistics
import struct
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from urdullm.chat import CHATML_TEMPLATE, IM_END  # noqa: E402

SAVE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
ST_DTYPE_NAME = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
# Config fields that must agree for a tensor-wise combination to make sense.
ARCH_KEYS = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
             "num_key_value_heads", "vocab_size", "tie_word_embeddings")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "chat_template.json")


# ----------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------
class ModelRef:
    """One input checkpoint: where its files are and where they came from."""

    def __init__(self, spec: str, path: Path, repo: str | None = None, subfolder: str | None = None,
                 revision: str | None = None):
        self.spec, self.path, self.repo, self.subfolder, self.revision = spec, path, repo, subfolder, revision
        self._shards: dict[str, Path] | None = None

    def info(self) -> dict:
        return {"spec": self.spec, "path": str(self.path), "hub_repo": self.repo,
                "subfolder": self.subfolder, "revision": self.revision}

    def shards(self) -> dict[str, Path]:
        """tensor name -> safetensors file (handles single-file and sharded checkpoints)."""
        if self._shards is None:
            index = self.path / "model.safetensors.index.json"
            if index.exists():
                wm = json.loads(index.read_text())["weight_map"]
                self._shards = {k: self.path / v for k, v in wm.items()}
            elif (self.path / "model.safetensors").exists():
                with safe_open(self.path / "model.safetensors", framework="pt") as f:
                    self._shards = {k: self.path / "model.safetensors" for k in f.keys()}
            else:
                raise SystemExit(f"{self.spec}: no model.safetensors(.index.json) in {self.path}")
        return self._shards

    def config(self) -> dict:
        return json.loads((self.path / "config.json").read_text())


def resolve_model(spec: str, allow_patterns: list[str] | None = None) -> ModelRef:
    """A local directory, `repo_id` or `repo_id:subfolder` -> files on disk.

    Hub files are fetched with snapshot_download (HF cache, reused across runs); the
    snapshot directory name is the commit hash, recorded for reproducibility.
    """
    local = Path(spec).expanduser()
    if local.is_dir():
        return ModelRef(spec, local.resolve())
    from huggingface_hub import snapshot_download

    repo, _, sub = spec.partition(":")
    sub = sub.strip("/") or None
    patterns = allow_patterns or ["*.json", "*.safetensors", "*.jinja", "*.txt"]
    if sub:
        patterns = [f"{sub}/{p}" for p in patterns]
    snap = Path(snapshot_download(repo, allow_patterns=patterns))
    path = snap / sub if sub else snap
    if not (path / "config.json").exists():
        raise SystemExit(f"{spec}: no config.json at {path} (wrong subfolder name?)")
    return ModelRef(spec, path, repo=repo, subfolder=sub, revision=snap.name)


def is_embedding(name: str) -> bool:
    return name.endswith("embed_tokens.weight") or name.endswith("lm_head.weight")


def tokenizer_signature(ref: ModelRef) -> dict | None:
    """Vocabulary and special-token ids from tokenizer.json (None if the file is missing)."""
    p = ref.path / "tokenizer.json"
    if not p.exists():
        return None
    tj = json.loads(p.read_text(encoding="utf-8"))
    return {"vocab": tj["model"].get("vocab"),
            "added": sorted((a["id"], a["content"], a["special"]) for a in tj.get("added_tokens", []))}


def check_compatible(refs: list[ModelRef], allow_tokenizer_mismatch: bool) -> list[str]:
    """Abort unless all inputs share architecture, tensor names/shapes and tokenizer ids.

    Returns the tensor names (sorted). Dtypes may differ (arithmetic is in float32).
    """
    first = refs[0]
    cfg0 = first.config()
    for r in refs[1:]:
        cfg = r.config()
        diff = {k: (cfg0.get(k), cfg.get(k)) for k in ARCH_KEYS if cfg0.get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"architecture mismatch between {first.spec} and {r.spec}: {diff}")

    names0 = set(first.shards())
    shapes0 = header_shapes(first)
    for r in refs[1:]:
        names = set(r.shards())
        if names != names0:
            raise SystemExit(f"tensor names differ between {first.spec} and {r.spec}: "
                             f"only in first {sorted(names0 - names)[:5]}, only in other {sorted(names - names0)[:5]}")
        shapes = header_shapes(r)
        bad = [n for n in names0 if shapes[n][1] != shapes0[n][1]]
        if bad:
            raise SystemExit(f"shape mismatch between {first.spec} and {r.spec}: {bad[:5]}")

    sig0 = tokenizer_signature(first)
    for r in refs[1:]:
        sig = tokenizer_signature(r)
        if sig0 is None or sig is None:
            print(f"WARNING: cannot compare tokenizers of {first.spec} and {r.spec} (tokenizer.json missing)")
        elif sig != sig0:
            msg = f"tokenizer vocabulary / special-token ids differ between {first.spec} and {r.spec}"
            if not allow_tokenizer_mismatch:
                raise SystemExit(msg + " (pass --allow-tokenizer-mismatch to merge anyway)")
            print("WARNING: " + msg)
    return sorted(names0)


def header_shapes(ref: ModelRef) -> dict[str, tuple[str, tuple]]:
    """name -> (dtype string, shape) read from the safetensors headers only (no tensor data)."""
    out = {}
    for f in sorted(set(ref.shards().values())):
        with f.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        header.pop("__metadata__", None)
        out.update({k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()})
    return out


# ----------------------------------------------------------------------------------------
# Streaming safetensors writer
# ----------------------------------------------------------------------------------------
class TensorReader:
    """Keeps one safe_open handle per shard file and returns tensors as float32."""

    def __init__(self, ref: ModelRef):
        self.ref = ref
        self.handles: dict[Path, object] = {}

    def get(self, name: str) -> torch.Tensor:
        f = self.ref.shards()[name]
        if f not in self.handles:
            self.handles[f] = safe_open(f, framework="pt")
        # copy=True: combine() works in place, so never hand out a view of a shared buffer.
        return self.handles[f].get_tensor(name).to(torch.float32, copy=True)


def write_streaming(path: Path, names: list[str], shapes: dict[str, tuple], dtype: torch.dtype, produce) -> None:
    """Write a .safetensors file tensor by tensor.

    The header (names, dtype, shapes, byte offsets) is known up front, so it is written first
    and each tensor's bytes are appended as soon as `produce(name)` returns it. The layout is
    the standard one (8-byte little-endian header length, JSON header padded with spaces to a
    multiple of 8, then the data in header order), so safetensors/transformers read it normally.
    """
    itemsize = torch.empty(0, dtype=dtype).element_size()
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for n in names:
        nbytes = math.prod(shapes[n]) * itemsize
        header[n] = {"dtype": ST_DTYPE_NAME[dtype], "shape": list(shapes[n]), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    tmp = path.with_suffix(".safetensors.tmp")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for n in names:
            t = produce(n)
            if tuple(t.shape) != tuple(shapes[n]):
                raise RuntimeError(f"{n}: produced shape {tuple(t.shape)}, expected {shapes[n]}")
            fh.write(t.to(dtype).contiguous().view(torch.uint8).numpy().tobytes())
    tmp.replace(path)  # only a complete file gets the final name


# ----------------------------------------------------------------------------------------
# Modes
# ----------------------------------------------------------------------------------------
def plan(args) -> tuple[list[ModelRef], list[float], dict]:
    """Inputs and the linear coefficients so that out = sum_i coef_i * input_i.

    The first input is always "model A": the copy source for config/tokenizer, and the
    source of embedding tensors with --skip-embeddings.
    """
    if args.mode == "chat-vector":
        specs = [args.model_a, args.instruct, args.base]
        coefs = [1.0, args.alpha, -args.alpha]
        desc = {"formula": "A + alpha * (instruct - base)", "alpha": args.alpha,
                "roles": {"A": args.model_a, "instruct": args.instruct, "base": args.base}}
    elif args.mode == "interpolate":
        specs = [args.model_a, args.model_b]
        coefs = [1.0 - args.alpha, args.alpha]
        desc = {"formula": "(1 - alpha) * A + alpha * B", "alpha": args.alpha,
                "roles": {"A": args.model_a, "B": args.model_b}}
    else:  # soup
        specs = list(args.models)
        if len(specs) < 2:
            raise SystemExit("soup needs at least two --models")
        w = args.weights or [1.0] * len(specs)
        if len(w) != len(specs):
            raise SystemExit("--weights must have one value per --models entry")
        if any(x < 0 for x in w) or sum(w) <= 0:
            raise SystemExit("--weights must be non-negative with a positive sum")
        coefs = [x / sum(w) for x in w]
        desc = {"formula": "sum_i w_i * M_i, weights normalised to sum to 1",
                "weights_given": args.weights, "weights_normalised": coefs}
    if len(set(specs)) != len(specs) and args.mode != "soup":
        print(f"WARNING: the same checkpoint appears twice in the inputs: {specs}")
    refs = [resolve_model(s) for s in specs]
    return refs, coefs, desc


def combine(readers: list[TensorReader], coefs: list[float], name: str, skip_embeddings: bool) -> torch.Tensor:
    """One output tensor in float32."""
    if skip_embeddings and is_embedding(name):
        return readers[0].get(name)
    out = None
    for r, c in zip(readers, coefs):
        if c == 0.0:
            continue
        t = r.get(name)
        out = t.mul_(c) if out is None else out.add_(t, alpha=c)
    return out if out is not None else torch.zeros_like(readers[0].get(name))


# ----------------------------------------------------------------------------------------
# Config / tokenizer
# ----------------------------------------------------------------------------------------
def write_config_and_tokenizer(ref_a: ModelRef, out: Path, save_dtype: str, template: str) -> dict:
    """Copy A's config/generation config/tokenizer; optionally apply the project's ChatML setup."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    config = AutoConfig.from_pretrained(ref_a.path)
    config.dtype = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[save_dtype]
    try:
        gen = GenerationConfig.from_pretrained(ref_a.path)
    except OSError:
        gen = None
    tok = AutoTokenizer.from_pretrained(ref_a.path)
    if template == "chatml":
        # Same as train_sft.configure_chat_tokenizer (copied, not imported: that module pulls in trl).
        tok.chat_template = CHATML_TEMPLATE
        if tok.pad_token is None:
            tok.pad_token = "<|endoftext|>"
        tok.eos_token = IM_END
        im_end_id = tok.convert_tokens_to_ids(IM_END)
        eot_id = tok.convert_tokens_to_ids("<|endoftext|>")
        config.eos_token_id = im_end_id
        config.pad_token_id = tok.pad_token_id
        if gen is not None:
            gen.eos_token_id = [im_end_id, eot_id]
            gen.pad_token_id = tok.pad_token_id
    config.save_pretrained(out)
    if gen is not None:
        gen.save_pretrained(out)
    tok.save_pretrained(out)
    return {"template": template, "eos_token": tok.eos_token, "pad_token": tok.pad_token,
            "chat_template_is_project_chatml": tok.chat_template == CHATML_TEMPLATE}


def library_versions() -> dict:
    import safetensors
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "safetensors": safetensors.__version__}


# ----------------------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    def common(sp):
        sp.add_argument("--out", required=True, help="output model directory")
        sp.add_argument("--save-dtype", choices=list(SAVE_DTYPES), default="bf16")
        sp.add_argument("--skip-embeddings", action="store_true",
                        help="copy embed_tokens (and lm_head if untied) from model A unchanged")
        sp.add_argument("--template", choices=["chatml", "keep"], default="chatml",
                        help="chatml: project ChatML template + <|im_end|> EOS (like the SFT checkpoints); "
                             "keep: A's tokenizer/config unchanged")
        sp.add_argument("--allow-tokenizer-mismatch", action="store_true")
        sp.add_argument("--overwrite", action="store_true")

    cv = sub.add_parser("chat-vector", help="A + alpha * (instruct - base)")
    cv.add_argument("--model-a", required=True)
    cv.add_argument("--instruct", default="Qwen/Qwen2.5-0.5B-Instruct")
    cv.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
    cv.add_argument("--alpha", type=float, default=1.0)
    common(cv)

    ip = sub.add_parser("interpolate", help="(1 - alpha) * A + alpha * B (WiSE-FT)")
    ip.add_argument("--model-a", required=True)
    ip.add_argument("--model-b", required=True)
    ip.add_argument("--alpha", type=float, required=True)
    common(ip)

    sp = sub.add_parser("soup", help="weighted mean of N models")
    sp.add_argument("--models", nargs="+", required=True)
    sp.add_argument("--weights", nargs="+", type=float, default=None, help="default: uniform")
    common(sp)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    if (out / "model.safetensors").exists() and (out / "merge_info.json").exists() and not args.overwrite:
        print(f"{out} already has model.safetensors and merge_info.json; skipping (use --overwrite to redo)")
        return
    t0 = time.time()
    refs, coefs, desc = plan(args)
    for r, c in zip(refs, coefs):
        print(f"  {c:+.4f} x {r.spec}  ({r.path}{', rev ' + r.revision if r.revision else ''})")
    names = check_compatible(refs, args.allow_tokenizer_mismatch)
    shapes_a = header_shapes(refs[0])
    input_dtypes = {r.spec: sorted({d for d, _ in header_shapes(r).values()}) for r in refs}
    print(f"{len(names)} tensors; input dtypes {input_dtypes}; computing in float32, saving {args.save_dtype}")

    if out.exists() and args.overwrite:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    readers = [TensorReader(r) for r in refs]
    rel_change: dict[str, float] = {}

    def produce(name: str) -> torch.Tensor:
        t = combine(readers, coefs, name, args.skip_embeddings)
        a = readers[0].get(name)
        # Relative change from model A, a cheap sanity signal recorded in merge_info.json.
        rel_change[name] = float((t - a).norm() / a.norm().clamp_min(1e-12))
        return t

    write_streaming(out / "model.safetensors", names, {n: shapes_a[n][1] for n in names},
                    SAVE_DTYPES[args.save_dtype], produce)
    tok_info = write_config_and_tokenizer(refs[0], out, args.save_dtype, args.template)

    emb = {n: round(v, 6) for n, v in rel_change.items() if is_embedding(n)}
    vals = list(rel_change.values())
    info = {
        "script": "scripts/merge_weights.py",
        "mode": args.mode,
        **desc,
        "inputs": [{**r.info(), "coefficient": c} for r, c in zip(refs, coefs)],
        "skip_embeddings": args.skip_embeddings,
        "compute_dtype": "float32",
        "input_dtypes": input_dtypes,
        "save_dtype": args.save_dtype,
        "n_tensors": len(names),
        "relative_change_from_A": {"mean": round(statistics.fmean(vals), 6), "max": round(max(vals), 6),
                                   "min": round(min(vals), 6), "embeddings": emb},
        "tokenizer": tok_info,
        "args": vars(args),
        "versions": library_versions(),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "merge_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"wrote {out} ({info['seconds']}s); relative change from A: mean {info['relative_change_from_A']['mean']:.4g}, "
          f"max {info['relative_change_from_A']['max']:.4g}")


if __name__ == "__main__":
    main()
