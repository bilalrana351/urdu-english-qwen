"""Upload the trained checkpoints to the Hugging Face Hub with generated model cards.

Hub layout (repo names are arguments, these are the defaults):

    bilalrana351/qwen2.5-0.5b-urdu-english            final assistant (--final-tag, default sft_cpt_u70),
                                                      at the repo root
    bilalrana351/qwen2.5-0.5b-urdu-cpt                its CPT-only checkpoint (--cpt-tag, default cpt_u70),
                                                      at the repo root
    bilalrana351/qwen2.5-0.5b-urdu-english-ablations  every other experiment checkpoint in a subfolder
                                                      named by its tag (cpt_u50/, sft_base/, ...)

    AutoModelForCausalLM.from_pretrained("bilalrana351/qwen2.5-0.5b-urdu-english")
    AutoModelForCausalLM.from_pretrained("bilalrana351/qwen2.5-0.5b-urdu-english-ablations", subfolder="cpt_u50")

Checkpoints are read from <--checkpoints-dir>/<tag>/final (a `save_pretrained` directory).
Only the files needed to load the model are uploaded (weights, config, generation config,
tokenizer files, chat template); anything else in final/ is listed and skipped.

Model cards (README.md with YAML front matter) are rendered at publish time from the result
files, so no number in a card is typed by hand:

    results/perplexity/<tag>.json       Urdu / English perplexity
    results/summary.json                judge scores, language consistency, chrF (scripts/eval_aggregate.py)
    results/runs/<tag>/run_config.json  training hyper-parameters and token budgets
    results/data_stats.json             CPT corpus statistics and sources
    results/sft_stats.json              SFT dataset composition, sources and licences
    results/generations/<tag>.jsonl.meta.json   decoding settings used in the evaluation

A missing file only removes the section that needs it (with a warning), so the script can
run before the evaluation is finished and again afterwards to refresh the cards.

Idempotent and resumable: each file is compared with the Hub copy (sha256 for LFS/Xet files,
git blob id otherwise) and only new or changed files are committed, one commit per
checkpoint. A tag whose checkpoint does not exist locally is skipped; if the Hub already
has it, only the card is refreshed.

Visibility: new repos are public (the graders need access) unless --private is given;
existing repos keep their visibility unless --public or --private is given explicitly.

Run on the GPU instance (no GPU needed), from the repo root, with a Hub write token configured:

    python scripts/publish_to_hub.py --dry-run --print-cards     # show the plan and the cards
    python scripts/publish_to_hub.py                             # upload everything that exists
    python scripts/publish_to_hub.py --only sft_cpt_u80 cpt_u80  # restrict to some tags
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, ModelCard, ModelCardData

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_URL = "https://github.com/bilalrana351/urdu-english-qwen"
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SHARES = (50, 70, 80, 90, 100)
ALL_TAGS = [f"cpt_u{s}" for s in SHARES] + ["sft_base"] + [f"sft_cpt_u{s}" for s in SHARES]
CARD_LICENSE = "cc-by-nc-sa-4.0"

# Files of a save_pretrained directory that are needed to load model + tokenizer. Anything
# else (optimizer state, trainer state, training args, logs) is skipped.
ALLOWED_FILES = {
    "config.json", "generation_config.json", "model.safetensors", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json",
}
SHARD_RE = re.compile(r"^model-\d{5}-of-\d{5}\.safetensors$")
REMOTE_KEEP = {".gitattributes", "README.md"}  # Hub files that are not part of a checkpoint

# Licences of the Urdu CPT corpus components. results/data_stats.json names the components
# ("Wikipedia, UFAL, Express") but not their licences, so they are stated here.
URDU_CORPUS_PARTS = [
    ("Urdu Wikipedia", "CC BY-SA"),
    ("UFAL Urdu corpus", "CC BY-NC-SA 3.0"),
    ("Express news articles", "no open licence stated, used here for non-commercial research"),
]
NC_URDU_CORPUS = "the UFAL Urdu corpus (CC BY-NC-SA 3.0)"

TAGS_META = ["urdu", "english", "bilingual", "qwen2", "continual-pretraining", "course-project"]


_warned: set[str] = set()


def warn(msg: str) -> None:
    if msg not in _warned:  # several cards can need the same missing file
        _warned.add(msg)
        print(f"WARNING: {msg}", file=sys.stderr)


# --------------------------------------------------------------------------- result files

def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"malformed JSON in {path}: {e}")


def dig(d, dotted: str):
    """d["a"]["b"] for "a.b", None if any key is missing."""
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


@dataclass
class Results:
    """Everything the cards are rendered from; any part may be missing."""
    ppl: dict = field(default_factory=dict)          # tag -> results/perplexity/<tag>.json
    summary: dict | None = None                      # results/summary.json
    runs: dict = field(default_factory=dict)         # tag -> run_config.json
    gen_meta: dict = field(default_factory=dict)     # tag -> generations/<tag>.jsonl.meta.json
    data_stats: dict | None = None
    sft_stats: dict | None = None

    @classmethod
    def load(cls, res: Path) -> "Results":
        r = cls()
        for f in sorted((res / "perplexity").glob("*.json")):
            r.ppl[f.stem] = read_json(f)
        if not r.ppl:
            warn(f"no perplexity results in {res / 'perplexity'}: perplexity tables omitted")
        for f in sorted((res / "runs").glob("*/run_config.json")):
            r.runs[f.parent.name] = read_json(f)
        for f in sorted((res / "generations").glob("*.jsonl.meta.json")):
            r.gen_meta[f.name.removesuffix(".jsonl.meta.json")] = read_json(f)
        summary = res / "summary.json"
        if summary.exists():
            r.summary = read_json(summary)
            newer = [f.name for d in ("judge", "generations", "perplexity") for f in (res / d).glob("*.json*")
                     if f.stat().st_mtime > summary.stat().st_mtime]
            if newer:
                warn(f"{summary} is older than {', '.join(sorted(newer)[:5])}"
                     f"{' ...' if len(newer) > 5 else ''}; re-run scripts/eval_aggregate.py")
        else:
            warn(f"{summary} not found (run scripts/eval_aggregate.py): judge, language-consistency "
                 "and chrF sections omitted")
        for name in ("data_stats", "sft_stats"):
            p = res / f"{name}.json"
            if p.exists():
                setattr(r, name, read_json(p))
            else:
                warn(f"{p} not found: the sections that need it are omitted")
        return r

    def judge(self, tag: str) -> dict | None:
        return dig(self.summary, f"judge.{tag}") if self.summary else None

    def lang(self, tag: str) -> dict | None:
        return dig(self.summary, f"language_consistency.{tag}") if self.summary else None

    def chrf(self, tag: str) -> dict | None:
        return dig(self.summary, f"chrf.{tag}") if self.summary else None

    def judge_models(self) -> list[str]:
        models = set()
        for d in (dig(self.summary, "judge") or {}).values():
            models.update(m for m in d.get("judge_models_served", []) if not m.startswith("rule:"))
        return sorted(models)


# --------------------------------------------------------------------------- formatting

def f_ppl(r: Results, tag: str, split: str) -> str:
    v = dig(r.ppl.get(tag), f"{split}.ppl")
    return f"{v:.2f}" if v is not None else "–"


def f_ci(st: dict | None) -> str:
    if not st or st.get("mean") is None:
        return "–"
    return f"{st['mean']:.2f} [{st['lo']:.2f}, {st['hi']:.2f}]"


def f_rate(rt: dict | None) -> str:
    if not rt or rt.get("rate") is None:
        return "–"
    return f"{100 * rt['rate']:.0f}% ({rt['n_pass']}/{rt['n']})"


def f_tokens(n) -> str:
    if n is None:
        return "–"
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M" if n >= 1e5 else f"{n:,}"


def f_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} kB"


def f_num(x) -> str:
    return f"{x:g}" if isinstance(x, float) else str(x)


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(row) + " |" for row in rows])


def model_label(tag: str, final_tag: str, cpt_tag: str) -> str:
    fixed = {"base": f"`{BASE_MODEL}` (base)", "instruct": f"`{INSTRUCT_MODEL}`"}
    if tag in fixed:
        return fixed[tag]
    if tag == final_tag:
        return f"**this model** (`{tag}`)"
    if tag == cpt_tag:
        return f"after CPT only (`{tag}`)"
    return f"`{tag}`"


def share_of(tag: str) -> int | None:
    m = re.search(r"_u(\d+)$", tag)
    return int(m.group(1)) if m else None


def describe_tag(tag: str, r: Results) -> str:
    """One-line description of an experiment checkpoint, from its tag and run_config."""
    cfg = r.runs.get(tag)
    s = share_of(tag)
    if tag.startswith("cpt_u") and s is not None:
        tokens = f", {f_tokens(cfg['train_tokens'])} tokens" if cfg and cfg.get("train_tokens") else ""
        return f"CPT only (no chat tuning), {s}% Urdu / {100 - s}% English{tokens}"
    if tag == "sft_base":
        return f"SFT of `{BASE_MODEL}` without CPT (control for Q2)"
    if tag.startswith("sft_cpt_u") and s is not None:
        return f"CPT at {s}% Urdu, then SFT"
    return "experiment checkpoint"


# --------------------------------------------------------------------------- card sections

def section_cpt_training(r: Results, cpt_tag: str, heading: str) -> list[str]:
    cfg = r.runs.get(cpt_tag)
    if not cfg:
        warn(f"results/runs/{cpt_tag}/run_config.json not found: CPT training details omitted")
        return []
    a = cfg.get("args", {})
    seq = cfg.get("seq_len")
    bu = cfg.get("blocks_used", {})
    rows = [
        ["Start checkpoint", f"`{a.get('model', BASE_MODEL)}`"],
        ["Objective", f"next-token prediction on {seq}-token blocks of Urdu and English text"],
        ["Tokens (one epoch)", f_tokens(cfg.get("train_tokens"))],
    ]
    if seq and bu:
        u, e = bu.get("urdu", 0) * seq, bu.get("english", 0) * seq
        rows.append(["Urdu : English tokens",
                     f"{f_tokens(u)} : {f_tokens(e)} ({100 * u / (u + e):.0f}% Urdu)"])
    rows += [
        ["Fine-tuning", "LoRA (merged)" if a.get("lora") else "full (all parameters)"],
        ["Peak learning rate", f_num(a.get("lr"))],
        ["Schedule", f"cosine, warm-up ratio {f_num(a.get('warmup_ratio'))}"],
        ["Optimizer", f"{a.get('optim')}, weight decay {f_num(a.get('weight_decay'))}, "
                      f"gradient clipping at norm {a.get('max_grad_norm')}"],
        ["Batch", f"{a.get('effective_batch')} sequences x {seq} tokens "
                  f"({f_tokens((a.get('effective_batch') or 0) * (seq or 0))} tokens per step)"],
        ["Optimizer steps", str(cfg.get("optimizer_steps"))],
        ["Precision", "bf16 autocast, fp32 master weights; saved in "
                      f"{a.get('save_dtype', 'bf16')}"],
        ["Seed", str(a.get("seed"))],
    ]
    fe = cfg.get("final_eval") or {}
    if fe:
        rows.append(["Final validation loss", f"Urdu {fe.get('eval_urdu_loss', float('nan')):.3f}, "
                                              f"English {fe.get('eval_english_loss', float('nan')):.3f}"])
    hw = dig(cfg, "versions.gpu")
    if cfg.get("train_runtime_s") is not None:
        rows.append(["Training time", f"{cfg['train_runtime_s'] / 3600:.2f} h on one {hw or 'GPU'}"])
    rows = [x for x in rows if "None" not in x[1]]
    return [heading, "", table(["setting", "value"], rows), ""]


def start_label(model: str | None, repos: dict) -> str:
    """`/workspace/checkpoints/cpt_u80/final` -> `cpt_u80` with a link to its Hub repo."""
    if model is None:
        return "None"
    p = Path(model)
    if p.name != "final":
        return f"`{model}`"
    tag = p.parent.name
    if repos.get("cpt_tag") == tag:
        return f"`{tag}` ([`{repos['cpt']}`](https://huggingface.co/{repos['cpt']}))"
    return f"`{tag}` ([`{repos['ablations']}`](https://huggingface.co/{repos['ablations']}), subfolder `{tag}`)"


def section_sft_training(r: Results, tag: str, heading: str, repos: dict) -> list[str]:
    cfg = r.runs.get(tag)
    if not cfg:
        warn(f"results/runs/{tag}/run_config.json not found: SFT training details omitted")
        return []
    a = cfg.get("args", {})
    d = dig(cfg, "data.train") or {}
    rows = [
        ["Start checkpoint", start_label(a.get("model"), repos)],
        ["Format", "ChatML conversations, no system prompt; loss on assistant replies only"],
        ["Training examples", f"{d.get('examples'):,}" if d.get("examples") is not None else "None"],
        ["Tokens per epoch", f"{f_tokens(d.get('tokens'))} total, {f_tokens(d.get('trained_tokens'))} "
                             "assistant tokens with loss"],
        ["Epochs", f_num(a.get("epochs"))],
        ["Max sequence length", str(a.get("max_length"))],
        ["Fine-tuning", "LoRA (merged)" if a.get("lora") else "full (all parameters)"],
        ["Peak learning rate", f_num(a.get("lr"))],
        ["Schedule", f"cosine, warm-up ratio {f_num(a.get('warmup_ratio'))}"],
        ["Optimizer", f"{a.get('optim')}, weight decay {f_num(a.get('weight_decay'))}, "
                      f"gradient clipping at norm {a.get('max_grad_norm')}"],
        ["Batch", f"{a.get('effective_batch')} conversations (length-grouped, dynamic padding)"],
        ["Optimizer steps", str(cfg.get("optimizer_steps"))],
        ["Seed", str(a.get("seed"))],
    ]
    if cfg.get("final_eval_loss") is not None:
        rows.append(["Final validation loss", f"{cfg['final_eval_loss']:.3f}"])
    if cfg.get("train_runtime_s") is not None:
        rows.append(["Training time", f"{cfg['train_runtime_s'] / 3600:.2f} h on one "
                                      f"{dig(cfg, 'versions.gpu') or 'GPU'}"])
    rows = [x for x in rows if "None" not in x[1]]
    out = [heading, "", table(["setting", "value"], rows), ""]
    st = r.sft_stats
    if st:
        share = dig(st, "train.response_language_share") or {}
        n_eval = dig(st, "eval_exclusion.n_prompts")
        by_task = dig(st, "train.by_task") or {}
        if share:
            out += [f"Responses are {100 * share.get('urdu', 0):.0f}% Urdu and "
                    f"{100 * share.get('english', 0):.0f}% English; tasks: "
                    + ", ".join(f"{k} {v:,}" for k, v in sorted(by_task.items(), key=lambda kv: -kv[1]))
                    + "." + (f" The {n_eval} evaluation prompts were excluded from the training data." if n_eval else ""), ""]
    return out


def section_ppl(r: Results, tags: list[str], final_tag: str, cpt_tag: str, need: list[str]) -> list[str]:
    """Perplexity table for `tags`; omitted unless at least one of `need` (our models) has results."""
    if not any(t in r.ppl for t in need):
        warn(f"no perplexity results for {' / '.join(need)}: perplexity table omitted")
        return []
    tags = [t for t in tags if t in r.ppl]
    rows = [[model_label(t, final_tag, cpt_tag), f_ppl(r, t, "urdu_val"), f_ppl(r, t, "urdu_test"),
             f_ppl(r, t, "english_val")] for t in tags]
    return ["### Perplexity", "",
            f"Token-level perplexity on held-out text (lower is better): {ppl_data(r)}. English "
            "perplexity measures how much English was forgotten.", "",
            table(["model", "Urdu val", "Urdu test", "English val"], rows), ""]


def ppl_data(r: Results) -> str:
    """Description of the perplexity test sets, with token counts from the result files."""
    ref = next(iter(r.ppl.values()))
    n = {k: f_tokens(dig(ref, f"{k}.tokens")) for k in ("urdu_val", "urdu_test", "english_val")}
    urdu = (f"{n['urdu_val']} tokens each" if n["urdu_val"] == n["urdu_test"]
            else f"{n['urdu_val']} and {n['urdu_test']} tokens")
    return (f"Urdu validation and test documents from the course corpus ({urdu}) and held-out "
            f"English FineWeb documents ({n['english_val']} tokens)")


def section_judge(r: Results, tags: list[str], final_tag: str, cpt_tag: str) -> list[str]:
    if r.summary is None:
        return []
    if not (r.judge(final_tag) or r.lang(final_tag)):
        warn(f"summary.json has no judge / language results for {final_tag}: section omitted")
        return []
    tags = [t for t in tags if r.judge(t) or r.lang(t)]
    j_models = r.judge_models()
    thr = dig(r.summary, "settings.lang_threshold")
    n = next((dig(r.judge(t), "overall.n") for t in tags if r.judge(t)), None)
    rows = []
    for t in tags:
        j = r.judge(t) or {}
        rows.append([model_label(t, final_tag, cpt_tag), f_ci(j.get("overall")),
                     f_ci(dig(j, "by_lang.ur.overall")), f_ci(dig(j, "by_lang.en.overall")),
                     f_rate((r.lang(t) or {}).get("overall"))])
    out = ["### Instruction following (LLM-as-a-judge) and response language", "",
           f"{n or 'The'} bilingual prompts (question answering, summarisation and translation, in "
           "Urdu and English) were answered with greedy decoding and scored 1-5 by "
           + (f"an LLM judge (`{'`, `'.join(j_models)}`)" if j_models else "an LLM judge")
           + " that saw the prompt, a reference answer and one response, without the model name. "
           "Mean overall score with 95% bootstrap confidence interval; Urdu/English is the expected "
           "response language. *Right language* is an automatic check: the share of responses "
           + (f"with at least {100 * thr:.0f}% of their letters " if thr is not None else "mostly ")
           + "in the expected script (Perso-Arabic for Urdu, Latin for English).", "",
           table(["model", "overall", "Urdu responses", "English responses", "right language"], rows), ""]
    chrf_rows = [[model_label(t, final_tag, cpt_tag), f"{c['en->ur']['chrf']:.1f}" if "en->ur" in c else "–",
                  f"{c['ur->en']['chrf']:.1f}" if "ur->en" in c else "–"]
                 for t in tags if (c := r.chrf(t))]
    if chrf_rows:
        out += ["Translation chrF (sacrebleu) on the translation prompts of the same set:", "",
                table(["model", "English→Urdu", "Urdu→English"], chrf_rows), ""]
    return out


def section_cpt_data(r: Results) -> list[str]:
    st = r.data_stats
    if not st:
        return []
    files = dig(st, "cpt_blocks.files") or {}
    ut, et = files.get("urdu_train", {}), files.get("english_train", {})
    src = et.get("source") if isinstance(et.get("source"), dict) else {}
    out = [f"**Continual pre-training** (pools of pre-tokenised {dig(st, 'cpt_blocks.block_size')}-token "
           "blocks; each CPT run uses the first blocks of each pool):", ""]
    if ut:
        out.append(f"- Urdu: {ut.get('corpus', 'course Urdu corpus')}; {f_tokens(ut.get('tokens'))} tokens "
                   f"from {ut.get('documents', 0):,} documents in the pool. Components and licences: "
                   + "; ".join(f"{name}: {lic}" for name, lic in URDU_CORPUS_PARTS) + ".")
    if et:
        out.append(f"- English replay: [`{src.get('dataset', 'HuggingFaceFW/fineweb')}`]"
                   f"(https://huggingface.co/datasets/{src.get('dataset', 'HuggingFaceFW/fineweb')}) "
                   f"(`{src.get('config', '')}`), {f_tokens(et.get('tokens'))} tokens from "
                   f"{et.get('documents', 0):,} documents in the pool; licence: "
                   f"{src.get('licence_note') or src.get('licence', 'see dataset card')}.")
    return out + [""]


def section_sft_data(r: Results) -> list[str]:
    st = r.sft_stats
    if not st:
        return []
    sources = st.get("sources", {})
    counts = dig(st, "train.by_source") or {}
    rows = [[f"[`{hid}`](https://huggingface.co/datasets/{hid})", f"{counts.get(hid, 0):,}",
             s.get("license", "?"), s.get("note", "")]
            for hid, s in sorted(sources.items(), key=lambda kv: -counts.get(kv[0], 0))]
    return ["**Supervised fine-tuning** (Urdu sources partly machine-translated or LLM-generated; "
            "all filtered and normalised, see the code repository):", "",
            table(["dataset", "training examples", "licence", "notes"], rows), ""]


def nc_sources(r: Results, include_sft: bool) -> list[str]:
    """Training data under non-commercial licences, taken from the stats files."""
    out = [NC_URDU_CORPUS] if r.data_stats else []
    if include_sft and r.sft_stats:
        out += [f"{hid} ({s['license']})" for hid, s in r.sft_stats.get("sources", {}).items()
                if "nc" in s.get("license", "").lower().split("-")]
    return out


def section_license(r: Results, include_sft: bool, plural: bool = False) -> list[str]:
    nc = nc_sources(r, include_sft)
    names = (", ".join(nc[:-1]) + " and " + nc[-1]) if len(nc) > 1 else "".join(nc)
    reason = f": {names}" if nc else ""
    what, its = ("these checkpoints are", "their") if plural else ("this checkpoint is", "its")
    return ["## Licence", "",
            f"The base model `{BASE_MODEL}` is Apache-2.0, but {what} released under CC BY-NC-SA 4.0 "
            f"because {its} training data includes sources with non-commercial licences{reason}. "
            "Use for research and teaching only, and check the licences of the training datasets "
            "before any other use.", ""]


def usage_final(repo: str) -> str:
    return f'''```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16)  # torch.float32 on older CPUs

# ChatML, no system prompt. Normalise Urdu input first (see below).
messages = [{{"role": "user", "content": "پاکستان کا دارالحکومت کون سا شہر ہے؟"}}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.1)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```'''


def usage_cpt(repo: str) -> str:
    return f'''```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{repo}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16)

inputs = tokenizer("پاکستان کے شمالی علاقے", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=100, do_sample=True, top_p=0.9, temperature=0.7)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```'''


NORMALIZE_NOTE_TMPL = (
    "All training and evaluation text was normalised with `urdullm.normalize.normalize_text` from "
    f"the [code repository]({CODE_URL}) (Arabic letter variants mapped to the Urdu code points, "
    "presentation forms folded, zero-width and other format characters removed, NFC, whitespace "
    "cleaned; English text is left unchanged). Apply the same function to Urdu input:\n\n"
    "```python\n"
    "# from a clone of the code repository\n"
    "from urdullm.normalize import normalize_text\n"
    "{example}\n"
    "```")
NORMALIZE_NOTE = NORMALIZE_NOTE_TMPL.replace(
    "{example}", 'messages = [{"role": "user", "content": normalize_text(user_text)}]')
NORMALIZE_NOTE_CPT = NORMALIZE_NOTE_TMPL.replace(
    "{example}", 'inputs = tokenizer(normalize_text(text), return_tensors="pt")')


def limitations(chat: bool) -> list[str]:
    items = [
        "It is a small (0.5B-parameter) model trained with a small compute budget: it makes factual "
        "mistakes and states invented facts (hallucination) with confidence, in both languages.",
        "Urdu quality drops on long inputs and outputs and on specialised domains (law, medicine, "
        "religion, technical text); the training data is mostly news, encyclopaedic text and "
        + ("general instructions." if chat else "web text."),
        "The pre-training corpus is web and news text; the model can reproduce its biases.",
        "No safety tuning or red-teaming was done beyond filtering the training data.",
        "Not for high-stakes use (medical, legal, financial or other decisions about people).",
    ]
    if chat:
        items[2:2] = [
            "Much of the Urdu instruction data is machine-translated or LLM-generated, so replies can "
            "contain translation artefacts, unnatural phrasing or English word order.",
            "Replies can switch to the wrong language or repeat themselves."]
    else:
        items.insert(0, "This is a base language model, not a chat model: it continues text and does "
                        "not follow instructions. The chat template in the tokenizer files is "
                        "inherited from Qwen2.5 and was not trained.")
    return ["## Limitations", ""] + [f"- {x}" for x in items] + [""]


def project_line() -> str:
    return ("Course project for CS 417 (Large Language Models), NUST SEECS. Code, data preparation, "
            f"training and evaluation scripts: [{CODE_URL}]({CODE_URL}).")


# --------------------------------------------------------------------------- cards

def front_matter(model_name: str, datasets: list[str], extra_tags: list[str]) -> str:
    data = ModelCardData(
        language=["ur", "en"], license=CARD_LICENSE, base_model=BASE_MODEL, base_model_relation="finetune",
        pipeline_tag="text-generation", library_name="transformers", tags=TAGS_META + extra_tags,
        datasets=datasets or None, model_name=model_name, ignore_metadata_errors=False,
    )
    return data.to_yaml()


def cpt_datasets(r: Results) -> list[str]:
    src = dig(r.data_stats, "cpt_blocks.files.english_train.source")
    return [src["dataset"]] if isinstance(src, dict) and src.get("dataset") else []


def sft_datasets(r: Results) -> list[str]:
    return sorted((r.sft_stats or {}).get("sources", {}))


def assemble(yaml: str, body: list[str]) -> str:
    text = f"---\n{yaml}\n---\n\n" + "\n".join(body).rstrip() + "\n"
    card = ModelCard(text)  # parses the front matter back: fails loudly on invalid YAML
    if card.data.license != CARD_LICENSE or card.data.base_model != BASE_MODEL:
        raise SystemExit("rendered model card metadata does not round-trip")
    return text


def card_final(r: Results, repos: dict, final_tag: str, cpt_tag: str) -> str:
    repo = repos["final"]
    body = [
        f"# Qwen2.5-0.5B Urdu–English assistant", "",
        f"A small bilingual Urdu–English instruction-following model, made by adapting `{BASE_MODEL}` "
        "in two stages: continual pre-training (CPT) on Urdu text mixed with English replay data, "
        f"then supervised fine-tuning (SFT) on Urdu and English instructions. {project_line()}", "",
        "It answers questions, summarises and translates between Urdu and English in a chat format. "
        "It is meant for study and comparison, not as a production assistant.", "",
        "Related checkpoints:", "",
        f"- [`{repos['cpt']}`](https://huggingface.co/{repos['cpt']}): the CPT-only model this one was "
        f"fine-tuned from (`{cpt_tag}`).",
        f"- [`{repos['ablations']}`](https://huggingface.co/{repos['ablations']}): the other experiment "
        "checkpoints (other Urdu shares in CPT, SFT without CPT).", "",
        "## Usage", "",
        "The tokenizer carries a ChatML chat template without a default system prompt "
        "(`<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n`). The generation config "
        "stops at `<|im_end|>`.", "",
        usage_final(repo), "",
        NORMALIZE_NOTE, "",
    ]
    train = section_cpt_training(r, cpt_tag, f"### Stage 1: continual pre-training (`{cpt_tag}`)")
    train += section_sft_training(r, final_tag, f"### Stage 2: supervised fine-tuning (`{final_tag}`)",
                                  repos | {"cpt_tag": cpt_tag})
    if train:
        body += ["## Training", ""] + train
    ev = section_ppl(r, ["base", "instruct", cpt_tag, final_tag], final_tag, cpt_tag, [cpt_tag, final_tag])
    judge = section_judge(r, ["base", "instruct", final_tag], final_tag, cpt_tag)
    ev += judge
    if ev:
        meta = r.gen_meta.get(final_tag, {}).get("generation_config") if judge else None
        dec = (f" Generation settings for the judged answers: repetition penalty "
               f"{f_num(meta.get('repetition_penalty'))}, at most {meta.get('max_new_tokens')} new tokens."
               if meta else "")
        body += ["## Evaluation", "",
                 "Compared with the untouched base model and the official instruction-tuned model of "
                 f"the same size.{dec} The other experiments are listed in the ablations repository.", ""]
        body += ev
    data = section_cpt_data(r) + section_sft_data(r)
    if data:
        body += ["## Training data", ""] + data
    body += limitations(chat=True) + section_license(r, include_sft=True)
    yaml = front_matter(repo.split("/")[-1], cpt_datasets(r) + sft_datasets(r), ["chatml", "sft"])
    return assemble(yaml, body)


def card_cpt(r: Results, repos: dict, final_tag: str, cpt_tag: str) -> str:
    repo = repos["cpt"]
    body = [
        "# Qwen2.5-0.5B Urdu continual pre-training checkpoint", "",
        f"`{BASE_MODEL}` after continual pre-training (CPT) on Urdu text mixed with an English "
        f"replay buffer (`{cpt_tag}`). It is a base language model without chat or instruction tuning: "
        f"it continues text. {project_line()}", "",
        f"The chat model fine-tuned from it is [`{repos['final']}`](https://huggingface.co/{repos['final']}); "
        f"the CPT runs with other Urdu shares are in [`{repos['ablations']}`]"
        f"(https://huggingface.co/{repos['ablations']}).", "",
        "## Usage", "", usage_cpt(repo), "", NORMALIZE_NOTE_CPT, "",
    ]
    body += section_cpt_training(r, cpt_tag, "## Training")
    ev = section_ppl(r, ["base", cpt_tag], final_tag, cpt_tag, [cpt_tag])
    if ev:
        body += ["## Evaluation", ""] + ev
    data = section_cpt_data(r)
    if data:
        body += ["## Training data", ""] + data
    body += limitations(chat=False) + section_license(r, include_sft=False)
    yaml = front_matter(repo.split("/")[-1], cpt_datasets(r), ["base-model"])
    return assemble(yaml, body)


def card_ablations(r: Results, repos: dict, tags: list[str], final_tag: str, cpt_tag: str) -> str:
    repo = repos["ablations"]
    body = [
        "# Qwen2.5-0.5B Urdu–English: experiment checkpoints", "",
        f"All checkpoints of the controlled experiments behind [`{repos['final']}`]"
        f"(https://huggingface.co/{repos['final']}), one subfolder per run. Every subfolder is a full "
        f"model + tokenizer in `save_pretrained` format. {project_line()}", "",
        "- **Q1**: does a higher Urdu share in CPT improve Urdu at the expense of English? CPT runs at "
        f"Urdu shares {'/'.join(map(str, SHARES))}% with the same total token budget (`cpt_u*`), each followed by "
        "the same SFT recipe (`sft_cpt_u*`).",
        f"- **Q2**: does CPT followed by SFT beat SFT of the base model? `sft_base` is SFT of `{BASE_MODEL}` "
        "with the same data and settings.", "",
        f"The chosen final model (`{final_tag}`) and its CPT checkpoint (`{cpt_tag}`) are in their own "
        f"repositories: [`{repos['final']}`](https://huggingface.co/{repos['final']}) and "
        f"[`{repos['cpt']}`](https://huggingface.co/{repos['cpt']}).", "",
        "## Usage", "",
        "```python",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "",
        f'repo, tag = "{repo}", "{tags[0] if tags else "sft_base"}"',
        "tokenizer = AutoTokenizer.from_pretrained(repo, subfolder=tag)",
        "model = AutoModelForCausalLM.from_pretrained(repo, subfolder=tag)",
        "```", "",
        "`sft_*` checkpoints carry the ChatML chat template (no system prompt) and stop at "
        "`<|im_end|>`; use them as in the final model's card. `cpt_*` checkpoints are base language "
        "models for plain text continuation. Normalise Urdu input with "
        f"`urdullm.normalize.normalize_text` from the [code repository]({CODE_URL}).", "",
        "## Checkpoints", "",
    ]
    if tags:
        has_j = any(r.judge(t) for t in tags)
        has_l = any(r.lang(t) for t in tags)
        header = ["checkpoint", "description", "Urdu val PPL", "English val PPL"] + \
            (["judge overall"] if has_j else []) + (["right language"] if has_l else [])
        ref_tags = [t for t in ("base", "instruct") if t in r.ppl or r.judge(t)]
        rows = []
        for t in tags + [final_tag, cpt_tag] + ref_tags:
            if t == final_tag:
                where, desc = f"(`{repos['final']}`)", "final model: " + describe_tag(t, r)
            elif t == cpt_tag:
                where, desc = f"(`{repos['cpt']}`)", describe_tag(t, r)
            elif t in ("base", "instruct"):
                where, desc = "(reference)", f"`{BASE_MODEL if t == 'base' else INSTRUCT_MODEL}`, not trained by us"
            else:
                where, desc = f"`{t}/`", describe_tag(t, r)
            row = [where if t in tags else f"`{t}` {where}", desc, f_ppl(r, t, "urdu_val"), f_ppl(r, t, "english_val")]
            row += [f_ci((r.judge(t) or {}).get("overall")) if t.startswith("sft") or t in ("base", "instruct")
                    else "–"] if has_j else []
            row += [f_rate((r.lang(t) or {}).get("overall")) if t.startswith("sft") or t in ("base", "instruct")
                    else "–"] if has_l else []
            rows.append(row)
        body += [table(header, rows), ""]
        notes = [f"Perplexity (PPL): token-level, lower is better; {ppl_data(r)}."] if r.ppl else []
        if has_j:
            jm = r.judge_models()
            notes.append(f"Judge overall: mean 1-5 score from an LLM judge"
                         f"{' (`' + '`, `'.join(jm) + '`)' if jm else ''} on the bilingual evaluation "
                         "prompts, with 95% bootstrap confidence interval. Right language: share of "
                         "responses mainly in the expected script.")
        body += [f"- {n}" for n in notes] + [""]
        cpt_rows = []
        for t in tags + [cpt_tag]:
            cfg = r.runs.get(t)
            if t.startswith("cpt_") and cfg:
                fe = cfg.get("final_eval") or {}
                cpt_rows.append([f"`{t}`", f_tokens(cfg.get("train_tokens")),
                                 f"{100 * cfg['args']['urdu_frac']:.0f}%", f_num(cfg["args"]["lr"]),
                                 str(cfg.get("optimizer_steps")),
                                 f"{fe['eval_urdu_loss']:.3f}" if "eval_urdu_loss" in fe else "–",
                                 f"{fe['eval_english_loss']:.3f}" if "eval_english_loss" in fe else "–"])
        if cpt_rows:
            body += ["CPT runs (from each run's `run_config.json`):", "",
                     table(["run", "tokens", "Urdu share", "peak LR", "steps", "final Urdu val loss",
                            "final English val loss"], cpt_rows), ""]
    else:
        body += ["No experiment checkpoints have been uploaded yet.", ""]
    body += ["Training details, data sources and their licences are described in the final model's card.", ""]
    body += ["## Limitations", "",  # short version; the final model's card has the full list
        "- Small (0.5B) research models: they hallucinate, are weak on long or specialised Urdu "
        "text, and inherit artefacts of machine-translated training data. Not for high-stakes use.", ""]
    body += section_license(r, include_sft=True, plural=True)
    yaml = front_matter(repo.split("/")[-1], cpt_datasets(r) + sft_datasets(r), ["ablation", "experiments"])
    return assemble(yaml, body)


# --------------------------------------------------------------------------- Hub sync

def local_hashes(path: Path) -> tuple[str, str]:
    """(sha256, git blob sha1) of a file, in one pass."""
    sha256 = hashlib.sha256()
    sha1 = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            sha256.update(chunk)
            sha1.update(chunk)
    return sha256.hexdigest(), sha1.hexdigest()


def bytes_git_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def same_as_remote(remote, sha256: str, sha1: str) -> bool:
    if remote is None:
        return False
    if remote.lfs is not None:
        return remote.lfs.sha256 == sha256
    return remote.blob_id == sha1


def checkpoint_files(ckpt: Path) -> tuple[list[Path], list[str]]:
    """Files to upload and files skipped. Fails if the directory cannot be a loadable model."""
    upload, skipped = [], []
    for p in sorted(ckpt.iterdir()):
        if p.is_file() and (p.name in ALLOWED_FILES or SHARD_RE.match(p.name)):
            upload.append(p)
        else:
            skipped.append(p.name + ("/" if p.is_dir() else ""))
    names = {p.name for p in upload}
    if "config.json" not in names:
        raise SystemExit(f"{ckpt}: no config.json")
    if not any(n.endswith(".safetensors") for n in names):
        raise SystemExit(f"{ckpt}: no *.safetensors weights")
    if any(SHARD_RE.match(n) for n in names) and "model.safetensors.index.json" not in names:
        raise SystemExit(f"{ckpt}: sharded weights without model.safetensors.index.json")
    if "tokenizer.json" not in names and "vocab.json" not in names:
        raise SystemExit(f"{ckpt}: no tokenizer files")
    return upload, skipped


class Hub:
    def __init__(self, dry_run: bool, private: bool | None):
        self.api = HfApi()
        self.dry_run = dry_run
        self.private = private
        self._trees: dict[str, dict] = {}

    def tree(self, repo: str) -> dict:
        """path -> RepoFile of the repo's main branch ({} if the repo does not exist)."""
        if repo not in self._trees:
            if self.api.repo_exists(repo):
                self._trees[repo] = {f.path: f for f in self.api.list_repo_tree(repo, recursive=True)
                                     if hasattr(f, "blob_id")}
            else:
                self._trees[repo] = {}
        return self._trees[repo]

    def ensure_repo(self, repo: str) -> None:
        exists = self.api.repo_exists(repo)
        if not exists:
            private = bool(self.private)
            print(f"{'[dry-run] would create' if self.dry_run else 'creating'} repo {repo} "
                  f"({'private' if private else 'public'})")
            if not self.dry_run:
                self.api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
            return
        current = self.api.model_info(repo).private
        print(f"repo {repo} exists ({'private' if current else 'public'})")
        if self.private is not None and current != self.private:
            want = "private" if self.private else "public"
            print(f"  {'[dry-run] would make' if self.dry_run else 'making'} it {want}")
            if not self.dry_run:
                self.api.update_repo_settings(repo, private=self.private)

    def sync(self, repo: str, prefix: str, ckpt: Path | None, readme: str | None, what: str) -> None:
        """Upload changed checkpoint files under `prefix` (and README.md at the root) in one commit."""
        remote = self.tree(repo)
        ops, total = [], 0
        if ckpt is not None:
            files, skipped = checkpoint_files(ckpt)
            if skipped:
                print(f"  {what}: not uploaded (not needed to load the model): {', '.join(skipped)}")
            local_paths = set()
            for p in files:
                path_in_repo = f"{prefix}{p.name}"
                local_paths.add(path_in_repo)
                sha256, sha1 = local_hashes(p)
                size = p.stat().st_size
                if same_as_remote(remote.get(path_in_repo), sha256, sha1):
                    print(f"  unchanged  {path_in_repo} ({f_size(size)})")
                    continue
                print(f"  {'would upload' if self.dry_run else 'upload'}  {path_in_repo} ({f_size(size)})")
                ops.append(CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=str(p)))
                total += size
            stale = sorted(k for k in remote if k.startswith(prefix) and k not in local_paths
                           and k not in REMOTE_KEEP and (prefix or "/" not in k))
            if stale:
                warn(f"{repo}: files under '{prefix or '/'}' that are not in {ckpt} (left in place, "
                     f"delete them on the Hub if they are obsolete): {', '.join(stale)}")
        if readme is not None:
            data = readme.encode("utf-8")
            if same_as_remote(remote.get("README.md"), "", bytes_git_sha1(data)):
                print("  unchanged  README.md")
            else:
                print(f"  {'would upload' if self.dry_run else 'upload'}  README.md ({len(data):,} bytes)")
                ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=data))
        if not ops:
            print(f"  {what}: nothing to commit")
            return
        if self.dry_run:
            print(f"  [dry-run] would commit {len(ops)} file(s)" + (f", {f_size(total)} of checkpoint data" if total else ""))
            return
        info = self.api.create_commit(repo, operations=ops, commit_message=f"Upload {what}")
        print(f"  committed {len(ops)} file(s): {info.commit_url}")
        self._trees.pop(repo, None)  # refresh on next use


# --------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                epilog="See the module docstring for the Hub layout.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoints-dir", default="/workspace/checkpoints", help="contains <tag>/final/")
    p.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    p.add_argument("--final-tag", default="sft_cpt_u70", help="SFT model published as the final assistant")
    p.add_argument("--cpt-tag", default=None,
                   help="CPT checkpoint published on its own; default: the CPT run the final tag was "
                        "fine-tuned from (sft_cpt_uXX -> cpt_uXX)")
    p.add_argument("--final-repo", default="bilalrana351/qwen2.5-0.5b-urdu-english")
    p.add_argument("--cpt-repo", default="bilalrana351/qwen2.5-0.5b-urdu-cpt")
    p.add_argument("--ablations-repo", default="bilalrana351/qwen2.5-0.5b-urdu-english-ablations")
    p.add_argument("--roles", nargs="+", choices=["final", "cpt", "ablations"],
                   default=["final", "cpt", "ablations"], help="which repos to publish")
    p.add_argument("--only", nargs="+", metavar="TAG", help="restrict to these tags (and their repos' cards)")
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--private", dest="private", action="store_true", default=None,
                     help="create new repos private / make existing repos private")
    vis.add_argument("--public", dest="private", action="store_false",
                     help="make existing repos public too (new repos are public by default)")
    p.add_argument("--dry-run", action="store_true", help="print what would be created/uploaded; write nothing")
    p.add_argument("--print-cards", action="store_true", help="print every rendered model card in full")
    p.add_argument("--cards-dir", default=None, help="also write the rendered cards to this directory")
    p.add_argument("--no-validate", action="store_true",
                   help="skip the Hub's metadata validation of the cards in --dry-run")
    args = p.parse_args()

    m = re.fullmatch(r"sft_cpt_u(\d+)", args.final_tag)
    if args.cpt_tag is None:
        if not m:
            p.error("--cpt-tag is required when --final-tag is not of the form sft_cpt_uXX")
        args.cpt_tag = f"cpt_u{m.group(1)}"
    known = set(ALL_TAGS) | {args.final_tag, args.cpt_tag}
    if args.only and (bad := set(args.only) - known):
        p.error(f"unknown tags in --only: {sorted(bad)}; known: {sorted(known)}")
    repos = [getattr(args, f"{r}_repo") for r in args.roles]
    if len(set(repos)) != len(repos):
        p.error("two roles point to the same repo; publish them in separate runs")
    return args


def main() -> None:
    args = parse_args()
    ckpt_root = Path(args.checkpoints_dir)
    r = Results.load(Path(args.results_dir))
    repos = {"final": args.final_repo, "cpt": args.cpt_repo, "ablations": args.ablations_repo}
    ablation_tags = [t for t in ALL_TAGS if t not in (args.final_tag, args.cpt_tag)]
    wanted = set(args.only) if args.only else None

    sft_from = dig(r.runs.get(args.final_tag), "args.model")
    if sft_from and Path(sft_from).parent.name != args.cpt_tag:
        warn(f"{args.final_tag} was fine-tuned from {sft_from}, not from {args.cpt_tag}")

    hub = Hub(args.dry_run, args.private)
    print(f"Hub user: {hub.api.whoami().get('name')}{'  (dry run: nothing is written)' if args.dry_run else ''}")
    cards = {}

    def ckpt_of(tag: str) -> Path | None:
        d = ckpt_root / tag / "final"
        return d if d.is_dir() else None

    def publish_root(role: str, tag: str, render) -> None:
        if wanted is not None and tag not in wanted:
            return
        repo = repos[role]
        print(f"\n== {role}: {tag} -> {repo}")
        ckpt = ckpt_of(tag)
        if ckpt is None:
            if "config.json" in hub.tree(repo):
                print(f"  checkpoint {ckpt_root / tag / 'final'} not found; weights on the Hub kept, "
                      "only the card is refreshed")
            else:
                print(f"  SKIP: checkpoint {ckpt_root / tag / 'final'} does not exist (not trained yet?)")
                return
        cards[repo] = render(r, repos, args.final_tag, args.cpt_tag)
        hub.ensure_repo(repo)
        hub.sync(repo, "", ckpt, cards[repo], f"{tag} checkpoint and model card")

    if "final" in args.roles:
        publish_root("final", args.final_tag, card_final)
    if "cpt" in args.roles:
        publish_root("cpt", args.cpt_tag, card_cpt)
    if "ablations" in args.roles and (wanted is None or wanted & set(ablation_tags)):
        repo = repos["ablations"]
        print(f"\n== ablations -> {repo}")
        todo = [t for t in ablation_tags if wanted is None or t in wanted]
        present = [t for t in todo if ckpt_of(t)]
        for t in todo:
            if t not in present:
                print(f"  SKIP {t}: {ckpt_root / t / 'final'} does not exist")
        if present or hub.tree(repo):
            hub.ensure_repo(repo)
            for t in present:
                print(f"-- {t}/")
                hub.sync(repo, f"{t}/", ckpt_of(t), None, f"{t} checkpoint")
            # The card lists every subfolder that is (or, in a dry run, would be) on the Hub.
            on_hub = {k.split("/")[0] for k in hub.tree(repo) if k.endswith("/config.json")}
            listed = [t for t in ablation_tags if t in on_hub or t in present]
            cards[repo] = card_ablations(r, repos, listed, args.final_tag, args.cpt_tag)
            print("-- README.md")
            hub.sync(repo, "", None, cards[repo], "model card")
        else:
            print("  nothing to publish yet")

    for repo, text in cards.items():
        if args.cards_dir:
            out = Path(args.cards_dir) / f"{repo.replace('/', '__')}.md"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"wrote {out}")
        if args.dry_run and not args.no_validate:
            ModelCard(text).validate()  # Hub-side metadata check (read-only request)
            print(f"card for {repo}: metadata valid ({len(text):,} characters)")
        if args.print_cards:
            print(f"\n{'=' * 30} {repo} README.md {'=' * 30}\n{text}")
    print("\ndone" + (" (dry run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
