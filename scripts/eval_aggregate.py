"""Aggregate all evaluation results into tables, a JSON summary and report figures.

Reads whatever exists of

    results/perplexity/<tag>.json        (scripts/eval_perplexity.py)
    results/generations/<tag>.jsonl      (scripts/eval_generate.py)
    results/judge/<tag>.jsonl            (scripts/eval_judge.py)
    results/runs/<run>/log.jsonl         (scripts/train_cpt.py, scripts/train_sft.py)

and writes

    results/summary.json                 every number below, machine-readable
    results/summary.md                   markdown tables for the report
    results/figures/*.png                300-dpi figures:
      a_cpt_loss_curves.png    CPT train / Urdu-val / English-val loss per run
      a2_sft_loss_curves.png   SFT train / val loss per run (if SFT logs exist)
      b_q1_ppl_vs_urdu_share.png   Q1: Urdu and English perplexity vs Urdu share in CPT
      c_judge_by_language.png  judge overall score per model, Urdu vs English responses
      d_judge_by_task.png      judge overall score per model and task
      e_q2_sft_vs_cpt_sft.png  Q2: direct SFT vs CPT->SFT, every criterion, by language

Missing inputs are reported (in the console, summary.json and summary.md) and the affected
tables/figures are skipped; malformed files are an error.

Besides the judge, two automatic, API-free metrics are computed from the generations:
- language consistency: the response is "in the expected language" when at least
  `--lang-threshold` of its letters are in the expected script (Perso-Arabic for Urdu,
  Latin for English). Empty responses or responses without letters count as failures.
  Script is a proxy: Arabic/Persian text would pass as Urdu; the judge's `correct_language`
  catches those.
- chrF (sacrebleu, optional) of translation outputs against the references.

"Language" in the judge breakdowns is the expected RESPONSE language (`expected_lang`), so
English->Urdu translation counts as an Urdu response. Confidence intervals are 95%
percentile bootstrap intervals over prompts (10,000 resamples, fixed seed).

Run anywhere (numpy + matplotlib; sacrebleu optional), from the repo root:

    python scripts/eval_aggregate.py
    python scripts/eval_aggregate.py --results-dir results --q2-tag sft_cpt_u80
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import sacrebleu
except ImportError:  # optional dependency
    sacrebleu = None

# --------------------------------------------------------------------------- models & style

SHARES = (50, 70, 80, 90, 100)
EXPECTED_JUDGED = ["base", "instruct", "sft_base"] + [f"sft_cpt_u{s}" for s in SHARES]
EXPECTED_PPL = ["base", "instruct"] + [f"cpt_u{s}" for s in SHARES] + ["sft_base"] + \
    [f"sft_cpt_u{s}" for s in SHARES]
CRITERIA = ("overall", "correctness", "fluency", "instruction_following")
CRIT_LABEL = {"overall": "Overall", "correctness": "Correctness", "fluency": "Fluency",
              "instruction_following": "Instr. following"}
LANG_LABEL = {"ur": "Urdu", "en": "English"}
TASKS = ("qa", "summarization", "translation")
TASK_LABEL = {"qa": "QA", "summarization": "Summarization", "translation": "Translation"}

# Colours: three categorical hues for the three model families, plus one single-hue (blue)
# ordinal ramp for the Urdu share of CPT, light (50 %) -> dark (100 %). Validated with the
# dataviz palette checker: the categorical triple passes colour-blind separation, the ramp
# is monotone in lightness, so it stays ordered in greyscale. Bars also carry a hatch per
# family and every bar is labelled on the axis, so identity never relies on colour alone.
BASE_COLOR, INSTRUCT_COLOR, SFT_BASE_COLOR = "#7a7a7a", "#f47230", "#00b894"
SHARE_RAMP = {50: "#84b9f3", 70: "#519ced", 80: "#257de0", 90: "#1b64be", 100: "#0e3d7e"}
INK, GRID = "#2b2b2b", "#e7e7e7"


def share_of(tag: str) -> int | None:
    m = re.search(r"(?:^|_)u(\d+)(?:_|$)", tag)  # cpt_u80, sft_cpt_u80, cpt_u80_seed1
    return int(m.group(1)) if m else None


def model_color(tag: str) -> str:
    if tag == "base":
        return BASE_COLOR
    if tag == "instruct":
        return INSTRUCT_COLOR
    if tag == "sft_base":
        return SFT_BASE_COLOR
    s = share_of(tag)
    if s is not None:
        return SHARE_RAMP.get(s, "#257de0")
    return "#6a4ce2"


def model_hatch(tag: str) -> str:
    return {"base": "", "instruct": "//", "sft_base": "xx"}.get(tag, "..")


def model_label(tag: str) -> str:
    fixed = {"base": "Base", "instruct": "Qwen Instruct", "sft_base": "SFT (no CPT)"}
    if tag in fixed:
        return fixed[tag]
    s = share_of(tag)
    if tag.startswith("sft_cpt_u") and s is not None:
        return f"CPT{s}→SFT"
    if tag.startswith("cpt_u") and s is not None:
        return f"CPT {s}%"
    return tag


def model_sort_key(tag: str):
    order = EXPECTED_PPL
    return (order.index(tag), "") if tag in order else (len(order), tag)


# --------------------------------------------------------------------------- loading

def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SystemExit(f"malformed JSON in {path}: {e}")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise SystemExit(f"malformed JSON in {path}:{n}: {e}")
    return rows


def require(rows: list[dict], fields: tuple, path: Path) -> None:
    for r in rows:
        missing = [k for k in fields if k not in r]
        if missing:
            raise SystemExit(f"{path}: item {r.get('id')!r} lacks fields {missing}")


# --------------------------------------------------------------------------- statistics

def bootstrap_ci(values, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean with a 95 % percentile bootstrap interval (resampling prompts)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(x.size)}


def rate(flags) -> dict:
    flags = list(flags)
    return {"rate": (sum(flags) / len(flags)) if flags else None, "n": len(flags),
            "n_pass": int(sum(flags))}


# --------------------------------------------------------------------------- language check

def script_counts(text: str) -> dict:
    """Count letters by script: Perso-Arabic, Latin, other (Devanagari, Cyrillic, CJK, ...)."""
    c = {"arabic": 0, "latin": 0, "other": 0}
    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        o = ord(ch)
        if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF \
                or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
            c["arabic"] += 1
        elif o <= 0x024F or 0x1E00 <= o <= 0x1EFF:  # Basic Latin .. Latin Extended
            c["latin"] += 1
        else:
            c["other"] += 1
    return c


def in_expected_language(text: str, expected: str, threshold: float) -> tuple[bool, float]:
    """(passes, share of letters in the expected script). Empty/no letters -> fail."""
    c = script_counts(text)
    total = sum(c.values())
    if total == 0:
        return False, 0.0
    share = c["arabic" if expected == "ur" else "latin"] / total
    return share >= threshold, share


# --------------------------------------------------------------------------- aggregation

def aggregate_judge(rows: list[dict]) -> dict:
    out = {c: bootstrap_ci([r[c] for r in rows]) for c in CRITERIA}
    out["correct_language_judge"] = rate(bool(r["correct_language"]) for r in rows)
    out["by_lang"], out["by_task"], out["by_category"] = {}, {}, {}
    for lang in ("ur", "en"):
        sub = [r for r in rows if r["expected_lang"] == lang]
        if sub:
            out["by_lang"][lang] = {c: bootstrap_ci([r[c] for r in sub]) for c in CRITERIA}
    for task in TASKS:
        sub = [r for r in rows if r["task"] == task]
        if sub:
            out["by_task"][task] = {c: bootstrap_ci([r[c] for r in sub]) for c in CRITERIA}
    cats = defaultdict(list)
    for r in rows:
        cats[f"{r['task']}:{r['lang_in']}->{r['expected_lang']}"].append(r)
    for k, sub in sorted(cats.items()):
        out["by_category"][k] = {c: bootstrap_ci([r[c] for r in sub]) for c in CRITERIA}
    return out


def aggregate_language(rows: list[dict], threshold: float) -> dict:
    flags = []
    for r in rows:
        ok, share = in_expected_language(r["response"], r["expected_lang"], threshold)
        flags.append((r, ok, share))
    out = {"overall": rate(ok for _, ok, _ in flags),
           "n_empty": sum(1 for r, _, _ in flags if not r["response"].strip()),
           "by_lang_in": {}, "by_task": {}, "by_expected_lang": {}}
    for lang in ("ur", "en"):
        out["by_lang_in"][lang] = rate(ok for r, ok, _ in flags if r["lang_in"] == lang)
        out["by_expected_lang"][lang] = rate(ok for r, ok, _ in flags if r["expected_lang"] == lang)
    for task in TASKS:
        out["by_task"][task] = rate(ok for r, ok, _ in flags if r["task"] == task)
    return out


def chrf_scores(rows: list[dict]) -> dict:
    out = {}
    for direction in (("en", "ur"), ("ur", "en")):
        sub = [r for r in rows if r["task"] == "translation"
               and (r["lang_in"], r["expected_lang"]) == direction]
        if sub:
            score = sacrebleu.corpus_chrf([r["response"] for r in sub], [[r["reference"] for r in sub]])
            out[f"{direction[0]}->{direction[1]}"] = {"chrf": round(score.score, 2), "n": len(sub)}
    return out


def load_runs(runs_dir: Path, notes: list[str]) -> dict:
    runs = {}
    if not runs_dir.is_dir():
        notes.append(f"no training logs: {runs_dir} does not exist")
        return runs
    for log in sorted(runs_dir.glob("*/log.jsonl")):
        rows = read_jsonl(log)
        if not rows:
            notes.append(f"empty training log {log}")
            continue
        require(rows, ("step",), log)
        runs[log.parent.name] = rows
    if not runs:
        notes.append(f"no training logs found under {runs_dir}/*/log.jsonl")
    return runs


def run_summary(rows: list[dict]) -> dict:
    def last(key):
        vals = [r for r in rows if r.get(key) is not None]
        return {"step": vals[-1]["step"], "value": vals[-1][key],
                "tokens_seen": vals[-1].get("tokens_seen")} if vals else None
    return {k: last(k) for k in ("train_loss", "eval_urdu_loss", "eval_english_loss", "eval_loss")} | {
        "steps": max(r["step"] for r in rows),
        "elapsed_s": max((r.get("elapsed_s") or 0) for r in rows)}


# --------------------------------------------------------------------------- figures

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.edgecolor": "#9c9c9c",
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "savefig.dpi": 300, "savefig.bbox": "tight",
        "hatch.color": "#ffffff", "hatch.linewidth": 0.8, "font.family": "DejaVu Sans",
    })
    return plt


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or y.size < window:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="valid")


def x_axis(rows: list[dict]) -> tuple[str, str]:
    """Plot against tokens seen (millions) when logged, else optimizer steps."""
    if all(r.get("tokens_seen") is not None for r in rows):
        return "tokens_seen", "Tokens seen (millions)"
    return "step", "Optimizer step"


def series(rows: list[dict], key: str, xkey: str):
    pts = [(r[xkey], r[key]) for r in rows if r.get(key) is not None]
    if not pts:
        return None, None
    x, y = map(np.asarray, zip(*pts))
    return (x / 1e6 if xkey == "tokens_seen" else x), y


def run_color(name: str, i: int) -> str:
    s = share_of(name)
    if name.startswith("sft_base"):
        return SFT_BASE_COLOR
    if s in SHARE_RAMP:
        return SHARE_RAMP[s]
    return ["#6a4ce2", "#f47230", "#00b894", "#7a7a7a"][i % 4]


def fig_loss_curves(plt, runs: dict, names: list[str], panels: list[tuple[str, str]],
                    title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.2), squeeze=False)
    names = sorted(names, key=lambda n: (share_of(n) or 0, n))
    for ax, (key, label) in zip(axes[0], panels):
        drawn = False
        for i, name in enumerate(names):
            rows = runs[name]
            xkey, xlabel = x_axis(rows)
            x, y = series(rows, key, xkey)
            if x is None:
                continue
            color = run_color(name, i)
            if key == "train_loss" and y.size > 20:
                w = max(1, y.size // 50)  # light smoothing of the noisy training loss
                ax.plot(x, y, color=color, alpha=0.18, linewidth=1)
                ax.plot(x[w - 1:], smooth(y, w), color=color, label=name)
            else:
                ax.plot(x, y, color=color, marker="o", markersize=3.5, label=name)
            ax.set_xlabel(xlabel)
            drawn = True
        ax.set_title(label)
        ax.set_ylabel("Cross-entropy loss (nats/token)")
        if not drawn:
            ax.text(0.5, 0.5, "not logged", ha="center", va="center", transform=ax.transAxes,
                    color="#9c9c9c")
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_q1(plt, ppl: dict, path: Path) -> bool:
    cpt = sorted((share_of(t), t) for t in ppl if t.startswith("cpt_u") and share_of(t) is not None)
    if len(cpt) < 2:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for ax, (split, title) in zip(axes, [("urdu_val", "Urdu validation perplexity"),
                                         ("english_val", "English validation perplexity")]):
        pts = [(s, ppl[t][split]["ppl"]) for s, t in cpt if ppl[t].get(split)]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=SHARE_RAMP[80], marker="o", markersize=6, label="after CPT")
            for x, y in pts:
                ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7),
                            ha="center", fontsize=8)
        for ref, color, style in (("base", BASE_COLOR, "--"), ("instruct", INSTRUCT_COLOR, ":")):
            if ref in ppl and ppl[ref].get(split):
                y = ppl[ref][split]["ppl"]
                ax.axhline(y, color=color, linestyle=style, linewidth=1.5)
                ax.text(1.0, y, f" {model_label(ref)} ({y:.1f})", color=INK, fontsize=8,
                        va="center", ha="left", transform=ax.get_yaxis_transform())
        ax.margins(y=0.15)  # headroom for the value labels
        ax.set_xlim(44, 106)
        ax.set_xticks(SHARES)
        ax.set_xlabel("Urdu share of CPT tokens (%)")
        ax.set_ylabel("Perplexity (lower is better)")
        ax.set_title(title)
    fig.suptitle("Q1: Urdu vs English perplexity after CPT, same token budget", y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def bars(ax, tags: list[str], stats: list[dict]) -> None:
    """Bars on the 1-5 judge scale (baseline 1), with 95 % CI whiskers; labelled on the x axis."""
    x = np.arange(len(tags))
    for i, (tag, st) in enumerate(zip(tags, stats)):
        if st is None or st["mean"] is None:
            ax.text(i, 1.1, "n/a", ha="center", fontsize=8, color="#9c9c9c")
            continue
        ax.bar(i, st["mean"] - 1, bottom=1, width=0.72, color=model_color(tag),
               hatch=model_hatch(tag), edgecolor="white", linewidth=1)
        ax.errorbar(i, st["mean"], yerr=[[st["mean"] - st["lo"]], [st["hi"] - st["mean"]]],
                    color=INK, capsize=3, linewidth=1.2)
        ax.text(i, st["hi"] + 0.08, f"{st['mean']:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xlim(-0.6, len(tags) - 0.4)
    ax.set_xticklabels([model_label(t) for t in tags], rotation=40, ha="right")
    ax.set_ylim(1, 5.45)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.grid(axis="x", visible=False)


def fig_judge_split(plt, judge: dict, groups: list[tuple[str, str]], key: str, title: str,
                    path: Path) -> bool:
    tags = [t for t in sorted(judge, key=model_sort_key)]
    if not tags:
        return False
    fig, axes = plt.subplots(1, len(groups), figsize=(max(3.0 * len(groups), 0.55 * len(tags) * len(groups)), 3.6),
                             sharey=True, squeeze=False)
    for ax, (g, label) in zip(axes[0], groups):
        bars(ax, tags, [judge[t][key].get(g, {}).get("overall") for t in tags])
        ax.set_title(label)
    axes[0][0].set_ylabel("Judge overall score (1-5)")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_q2(plt, judge: dict, a: str, b: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    width = 0.38
    for ax, lang in zip(axes, ("ur", "en")):
        x = np.arange(len(CRITERIA))
        for j, tag in enumerate((a, b)):
            st = [judge[tag]["by_lang"].get(lang, {}).get(c) for c in CRITERIA]
            for i, s in enumerate(st):
                if s is None or s["mean"] is None:
                    continue
                xi = i + (j - 0.5) * width
                ax.bar(xi, s["mean"] - 1, bottom=1, width=width - 0.03, color=model_color(tag),
                       hatch=model_hatch(tag), edgecolor="white", linewidth=1,
                       label=model_label(tag) if i == 0 else None)
                ax.errorbar(xi, s["mean"], yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]],
                            color=INK, capsize=2.5, linewidth=1.1)
        ax.set_xticks(x)
        ax.set_xticklabels([CRIT_LABEL[c] for c in CRITERIA], rotation=20, ha="right")
        ax.set_title(f"{LANG_LABEL[lang]} responses")
        ax.set_ylim(1, 5.2)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Judge score (1-5), mean and 95% CI")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Q2: direct SFT vs CPT→SFT ({model_label(b)})", y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- markdown

def fmt_ci(st: dict | None, digits: int = 2) -> str:
    if not st or st.get("mean") is None:
        return "–"
    return f"{st['mean']:.{digits}f} [{st['lo']:.{digits}f}, {st['hi']:.{digits}f}]"


def fmt_rate(r: dict | None) -> str:
    if not r or r.get("rate") is None:
        return "–"
    return f"{100 * r['rate']:.0f}% ({r['n_pass']}/{r['n']})"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def build_markdown(s: dict) -> str:
    out = ["# Evaluation summary", "",
           "Generated by `scripts/eval_aggregate.py`. Judge scores are means over prompts with "
           "95% bootstrap confidence intervals in brackets; \"language\" means the expected "
           "response language.", ""]
    if s["notes"]:
        out += ["## Missing or partial inputs", ""] + [f"- {n}" for n in s["notes"]] + [""]

    if s["perplexity"]:
        out += ["## Perplexity", "", "Lower is better. Token-level perplexity on held-out data.", ""]
        rows = []
        for tag in sorted(s["perplexity"], key=model_sort_key):
            p = s["perplexity"][tag]
            cell = lambda k: f"{p[k]['ppl']:.2f}" if p.get(k) else "–"  # noqa: E731
            rows.append([f"`{tag}`", cell("urdu_val"), cell("urdu_test"), cell("english_val")])
        out += [md_table(["model", "Urdu val", "Urdu test", "English val"], rows), ""]

    j = s["judge"]
    if j:
        tags = sorted(j, key=model_sort_key)
        out += ["## LLM-as-a-judge: all prompts", ""]
        rows = [[f"`{t}`", str(j[t]["overall"]["n"])] + [fmt_ci(j[t][c]) for c in CRITERIA]
                + [fmt_rate(j[t]["correct_language_judge"])] for t in tags]
        out += [md_table(["model", "n"] + [CRIT_LABEL[c] for c in CRITERIA] + ["correct lang. (judge)"],
                         rows), ""]
        for lang in ("ur", "en"):
            out += [f"## LLM-as-a-judge: {LANG_LABEL[lang]} responses", ""]
            rows = [[f"`{t}`"] + [fmt_ci(j[t]["by_lang"].get(lang, {}).get(c)) for c in CRITERIA]
                    for t in tags]
            out += [md_table(["model"] + [CRIT_LABEL[c] for c in CRITERIA], rows), ""]
        out += ["## LLM-as-a-judge: overall score by task", ""]
        rows = [[f"`{t}`"] + [fmt_ci(j[t]["by_task"].get(task, {}).get("overall")) for task in TASKS]
                for t in tags]
        out += [md_table(["model"] + [TASK_LABEL[t] for t in TASKS], rows), ""]
        cats = sorted({c for t in tags for c in j[t]["by_category"]})
        out += ["## LLM-as-a-judge: overall score by prompt category", ""]
        rows = [[f"`{t}`"] + [f"{j[t]['by_category'][c]['overall']['mean']:.2f}"
                              if c in j[t]["by_category"] else "–" for c in cats] for t in tags]
        out += [md_table(["model"] + cats, rows), ""]

    lc = s["language_consistency"]
    if lc:
        out += ["## Language consistency (automatic script check)", "",
                f"Share of responses whose letters are at least {100 * s['settings']['lang_threshold']:.0f}% "
                "in the expected script. Empty responses count as failures.", ""]
        rows = []
        for t in sorted(lc, key=model_sort_key):
            r = lc[t]
            rows.append([f"`{t}`", fmt_rate(r["overall"]), fmt_rate(r["by_lang_in"]["ur"]),
                         fmt_rate(r["by_lang_in"]["en"])] + [fmt_rate(r["by_task"][k]) for k in TASKS]
                        + [str(r["n_empty"])])
        out += [md_table(["model", "all", "Urdu input", "English input"]
                         + [TASK_LABEL[k] for k in TASKS] + ["empty"], rows), ""]

    if s["chrf"]:
        out += ["## Translation chrF (sacrebleu)", ""]
        cell = lambda t, d: f"{s['chrf'][t][d]['chrf']:.1f}" if d in s["chrf"][t] else "–"  # noqa: E731
        rows = [[f"`{t}`", cell(t, "en->ur"), cell(t, "ur->en")]
                for t in sorted(s["chrf"], key=model_sort_key)]
        out += [md_table(["model", "en→ur", "ur→en"], rows), ""]

    if s["runs"]:
        out += ["## Training runs (last logged values)", ""]
        rows = []
        for name, r in sorted(s["runs"].items(), key=lambda kv: (kv[0][:3], share_of(kv[0]) or 0, kv[0])):
            v = lambda k: f"{r[k]['value']:.3f}" if r.get(k) else "–"  # noqa: E731
            rows.append([f"`{name}`", str(r["steps"]), v("train_loss"), v("eval_urdu_loss"),
                         v("eval_english_loss"), v("eval_loss"), f"{r['elapsed_s'] / 3600:.2f}"])
        out += [md_table(["run", "steps", "train loss", "Urdu val loss", "English val loss",
                          "val loss", "hours"], rows), ""]

    if s["figures"]:
        out += ["## Figures", ""] + [f"- `{f}`" for f in s["figures"]] + [""]
    return "\n".join(out)


# --------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out-dir", default=None, help="where summary.* and figures/ go; default: --results-dir")
    p.add_argument("--lang-threshold", type=float, default=0.6,
                   help="minimum share of letters in the expected script")
    p.add_argument("--q2-tag", default=None,
                   help="CPT->SFT model for the Q2 figure; default sft_cpt_u80, else the "
                        "sft_cpt_* with the highest judge overall mean")
    p.add_argument("--no-figures", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    res = Path(args.results_dir)
    out_dir = Path(args.out_dir or res)
    notes: list[str] = []
    summary = {"settings": {"lang_threshold": args.lang_threshold, "bootstrap": "95% percentile, 10000 resamples, seed 0",
                            "language_breakdown": "expected_lang"},
               "notes": notes, "perplexity": {}, "judge": {}, "language_consistency": {}, "chrf": {},
               "runs": {}, "figures": []}

    # Perplexity.
    ppl_dir = res / "perplexity"
    for f in sorted(ppl_dir.glob("*.json")) if ppl_dir.is_dir() else []:
        d = read_json(f)
        for split in ("urdu_val", "urdu_test", "english_val"):
            if split in d and "ppl" not in d[split]:
                raise SystemExit(f"{f}: '{split}' has no 'ppl'")
        summary["perplexity"][f.stem] = d
    missing = [t for t in EXPECTED_PPL if t not in summary["perplexity"]]
    if missing:
        notes.append(f"perplexity missing for: {', '.join(missing)}")

    # Generations: language check and chrF.
    gen_dir = res / "generations"
    gens = {}
    for f in sorted(gen_dir.glob("*.jsonl")) if gen_dir.is_dir() else []:
        rows = read_jsonl(f)
        require(rows, ("id", "task", "lang_in", "expected_lang", "response"), f)
        gens[f.stem] = rows
        summary["language_consistency"][f.stem] = aggregate_language(rows, args.lang_threshold)
        if sacrebleu is not None:
            if all("reference" in r for r in rows):
                summary["chrf"][f.stem] = chrf_scores(rows)
            else:
                notes.append(f"{f}: no 'reference' field, chrF skipped")
    if sacrebleu is None:
        notes.append("sacrebleu is not installed: translation chrF skipped (pip install sacrebleu)")
    missing = [t for t in EXPECTED_JUDGED if t not in gens]
    if missing:
        notes.append(f"generations missing for: {', '.join(missing)}")

    # Judge.
    judge_dir = res / "judge"
    for f in sorted(judge_dir.glob("*.jsonl")) if judge_dir.is_dir() else []:
        rows = read_jsonl(f)
        if not rows:
            notes.append(f"{f} is empty")
            continue
        require(rows, ("id", "task", "lang_in", "expected_lang", "correct_language") + CRITERIA, f)
        summary["judge"][f.stem] = aggregate_judge(rows)
        judges = sorted({r.get("judge_model_served", r.get("judge_model", "?")) for r in rows})
        summary["judge"][f.stem]["judge_models_served"] = judges
        if f.stem in gens and len(rows) < len(gens[f.stem]):
            notes.append(f"judge for `{f.stem}` is partial: {len(rows)}/{len(gens[f.stem])} prompts judged")
    missing = [t for t in EXPECTED_JUDGED if t not in summary["judge"]]
    if missing:
        notes.append(f"judge scores missing for: {', '.join(missing)}")
    served = {m for d in summary["judge"].values() for m in d["judge_models_served"]}
    if len(served - {"rule:empty"}) > 1:
        notes.append(f"more than one judge model answered (refusal fallback?): {sorted(served)}")

    # Training logs.
    runs = load_runs(res / "runs", notes)
    summary["runs"] = {name: run_summary(rows) for name, rows in runs.items()}

    # Figures.
    if not args.no_figures:
        plt = setup_matplotlib()
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        def done(name):
            summary["figures"].append(f"figures/{name}")

        cpt_runs = [n for n in runs if n.startswith("cpt")]
        if cpt_runs:
            fig_loss_curves(plt, runs, cpt_runs,
                            [("train_loss", "Training loss (mixed data)"),
                             ("eval_urdu_loss", "Urdu validation loss"),
                             ("eval_english_loss", "English validation loss")],
                            "CPT loss curves by Urdu share", fig_dir / "a_cpt_loss_curves.png")
            done("a_cpt_loss_curves.png")
        else:
            notes.append("figure (a) skipped: no CPT run logs (results/runs/cpt*/log.jsonl)")
        sft_runs = [n for n in runs if n.startswith("sft")]
        if sft_runs:
            fig_loss_curves(plt, runs, sft_runs, [("train_loss", "SFT training loss"),
                                                  ("eval_loss", "SFT validation loss")],
                            "SFT loss curves", fig_dir / "a2_sft_loss_curves.png")
            done("a2_sft_loss_curves.png")

        if fig_q1(plt, summary["perplexity"], fig_dir / "b_q1_ppl_vs_urdu_share.png"):
            done("b_q1_ppl_vs_urdu_share.png")
        else:
            notes.append("figure (b) skipped: needs perplexity for at least two cpt_u* models")

        if summary["judge"]:
            fig_judge_split(plt, summary["judge"], [("ur", "Urdu responses"), ("en", "English responses")],
                            "by_lang", "Judge overall score by response language (mean, 95% CI)",
                            fig_dir / "c_judge_by_language.png")
            done("c_judge_by_language.png")
            fig_judge_split(plt, summary["judge"], [(t, TASK_LABEL[t]) for t in TASKS], "by_task",
                            "Judge overall score by task (mean, 95% CI)", fig_dir / "d_judge_by_task.png")
            done("d_judge_by_task.png")
        else:
            notes.append("figures (c), (d) skipped: no judge results")

        q2 = args.q2_tag
        cands = [t for t in summary["judge"] if t.startswith("sft_cpt_")]
        if q2 is None:
            if "sft_cpt_u80" in summary["judge"]:
                q2 = "sft_cpt_u80"
            elif cands:
                q2 = max(cands, key=lambda t: summary["judge"][t]["overall"]["mean"])
                notes.append(f"Q2 figure uses `{q2}` (highest judge overall among {sorted(cands)}); "
                             "pass --q2-tag to fix the choice")
        summary["settings"]["q2_tag"] = q2
        if q2 and "sft_base" in summary["judge"] and q2 in summary["judge"]:
            fig_q2(plt, summary["judge"], "sft_base", q2, fig_dir / "e_q2_sft_vs_cpt_sft.png")
            done("e_q2_sft_vs_cpt_sft.png")
        else:
            notes.append("figure (e) skipped: needs judge results for `sft_base` and a `sft_cpt_*` model")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    (out_dir / "summary.md").write_text(build_markdown(summary) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'summary.json'}, {out_dir / 'summary.md'} and {len(summary['figures'])} figures")
    for n in notes:
        print(f"  note: {n}", file=sys.stderr)


if __name__ == "__main__":
    main()
