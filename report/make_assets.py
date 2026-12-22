"""Build the report's figures and data-driven LaTeX tables from `results/`.

Everything that depends on the set of CPT Urdu shares is discovered from the files
(`results/perplexity/cpt_u*.json`, `results/judge/sft_cpt_u*.jsonl`, `results/summary.json`),
so a new share (e.g. 50 %) appears in every table and figure after re-running
`scripts/eval_aggregate.py` and then this script. Nothing is typed in by hand here.

Outputs:
    report/figures/fig_cpt_curves.pdf    CPT Urdu/English and SFT validation loss; judge score by Urdu share
    report/generated/tab_main.tex        perplexity (after CPT, final) and judge scores per model
    report/generated/tab_q2.tex          paired judge differences CPT->SFT minus direct SFT, per share
    report/generated/macros.tex          share list quoted in the text
Figures are sized for the single-column report (text width 160 mm = 6.3 in).

Run from anywhere:  /home/bilal/urdu-english-qwen/.venv/bin/python report/make_assets.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPORT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("REPORT_RESULTS", REPORT.parent / "results"))  # override only for tests
FIG = Path(os.environ.get("REPORT_OUT", REPORT)) / "figures"
GEN = Path(os.environ.get("REPORT_OUT", REPORT)) / "generated"
FIG.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)

FINAL = "sft_cpt_u70"  # the published model

# ---------------------------------------------------------------- style
# Ordinal blue ramp (light -> dark = low -> high Urdu share); text in neutral inks.
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
GRAY = "#666666"
TEXT = "#191919"
MARKERS = ["v", "o", "s", "D", "^", "P"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def shares() -> list[int]:
    """Urdu shares (in %) with a finished CPT run AND CPT perplexity."""
    out = []
    for p in (RESULTS / "perplexity").glob("cpt_u*.json"):
        s = int(re.fullmatch(r"cpt_u(\d+)\.json", p.name).group(1))
        if (RESULTS / "runs" / f"cpt_u{s}" / "log.jsonl").exists():
            out.append(s)
    return sorted(out)


SHARES = shares()
JSHARES = [s for s in SHARES if (RESULTS / "judge" / f"sft_cpt_u{s}.jsonl").exists()
           and (RESULTS / "perplexity" / f"sft_cpt_u{s}.json").exists()]
ALL_RAMP_SHARES = [50, 70, 80, 90, 100]


def color(s: int) -> str:
    """Colour follows the share, not its rank, so adding 50 % does not repaint others."""
    return RAMP[ALL_RAMP_SHARES.index(s)] if s in ALL_RAMP_SHARES else RAMP[-1]


def marker(s: int) -> str:
    return MARKERS[ALL_RAMP_SHARES.index(s)] if s in ALL_RAMP_SHARES else "o"


SUMMARY = json.loads((RESULTS / "summary.json").read_text())
PPL = {t: json.loads(p.read_text()) for p in (RESULTS / "perplexity").glob("*.json") for t in [p.stem]}


def log(run: str) -> list[dict]:
    return load_jsonl(RESULTS / "runs" / run / "log.jsonl")


def series(rows, key):
    pts = [(r["tokens_seen"], r[key]) for r in rows if key in r]
    return [x / 1e6 for x, _ in pts], [y for _, y in pts]


# ---------------------------------------------------------------- figure 1: training curves and Q1
def fig_curves():
    fig, ax = plt.subplots(1, 4, figsize=(6.3, 1.55))
    for s in SHARES:
        L = log(f"cpt_u{s}")
        x, y = series(L, "eval_urdu_loss")
        ax[0].plot(x, y, color=color(s), marker=marker(s), ms=2.6, label=f"{s}% Urdu")
        x, y = series(L, "eval_english_loss")
        ax[1].plot(x, y, color=color(s), marker=marker(s), ms=2.6, label=f"{s}% Urdu")
    ax[0].set_title("(a) CPT: Urdu val. loss")
    ax[1].set_title("(b) CPT: English val. loss")
    for a in ax[:2]:
        a.set_xlabel("CPT tokens seen (M)")
    ax[0].set_ylabel("cross-entropy (nats/token)")
    ax[0].set_ylim(1.35, 3.75)
    ax[0].legend(frameon=False, loc="upper right", handlelength=1.4, fontsize=6, labelspacing=0.2)
    # direct label for the outlier curve in (b)
    base_en = series(log(f"cpt_u{SHARES[0]}"), "eval_english_loss")[1][0]
    ax[1].axhline(base_en, color=GRAY, lw=0.8, ls=":")
    ax[1].set_ylim(2.92, None)
    ax[1].text(102, base_en - 0.015, "base model", color=GRAY, fontsize=6.5, ha="right", va="top")

    # (c) SFT validation loss
    a = ax[2]
    L = log("sft_base")
    st = [r["step"] for r in L if "eval_loss" in r]
    a.plot(st, [r["eval_loss"] for r in L if "eval_loss" in r], color=GRAY, ls="--",
           label="no CPT")
    for s in JSHARES:
        L = log(f"sft_cpt_u{s}")
        a.plot([r["step"] for r in L if "eval_loss" in r], [r["eval_loss"] for r in L if "eval_loss" in r],
               color=color(s), lw=1.0, label=f"CPT {s}%")
    a.set_ylim(1.2, 2.95)
    a.set_title("(c) SFT: val. loss")
    a.set_xlabel("SFT optimizer step")
    a.legend(frameon=False, loc="upper right", handlelength=1.4, fontsize=6, labelspacing=0.2)

    # (d) Q1: judge overall score after SFT against the Urdu share, by response language
    a = ax[3]
    rows = SUMMARY["paired"]["urdu_share"]["rows"]
    ref = SUMMARY["judge"]["sft_base"]["by_lang"]
    for lang, col, mk, off, lab in [("ur", RAMP[3], "o", -0.9, "Urdu ans."),
                                    ("en", "#f47230", "s", 0.9, "English ans.")]:
        ss = [s for s in JSHARES if str(s) in rows]
        m = [rows[str(s)]["judge_overall"][lang]["mean"] for s in ss]
        lo = [rows[str(s)]["judge_overall"][lang]["lo"] for s in ss]
        hi = [rows[str(s)]["judge_overall"][lang]["hi"] for s in ss]
        a.errorbar([s + off for s in ss], m, yerr=[[mm - l for mm, l in zip(m, lo)],
                   [h - mm for mm, h in zip(m, hi)]], color=col, marker=mk, ms=3.2, capsize=1.5,
                   elinewidth=0.7, lw=1.0, label=lab)
        a.axhline(ref[lang]["overall"]["mean"], color=col, ls="--", lw=0.8)
    a.set_title("(d) Judge score after SFT")
    a.set_xlabel("Urdu share in CPT (%)")
    a.set_xticks(SHARES)
    a.set_ylim(1, 5.6)
    a.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.6,
             fontsize=6.2, handletextpad=0.3)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_cpt_curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- paired comparisons
SUBSETS = [("all", "all", None), ("Urdu resp.", "by_lang", "ur"), ("English resp.", "by_lang", "en"),
           ("QA", "by_task", "qa"), ("Summarization", "by_task", "summarization"),
           ("Translation", "by_task", "translation")]


def q2_cell(tag: str, group: str, key: str | None, crit: str = "overall") -> dict:
    d = SUMMARY["paired"]["q2_vs_sft_base"][tag]
    return d["all"][crit] if group == "all" else d[group][key][crit]


# ---------------------------------------------------------------- tables
def fmt_p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fmt_d(c: dict, star: bool = True, small: bool = False) -> str:
    """'+0.37 [+0.10, +0.65]*' (* = p < 0.05); small=True sets the interval in \\scriptsize."""
    iv = f"[{c['lo']:+.2f}, {c['hi']:+.2f}]"
    s = f"{c['mean_diff']:+.2f} " + ("{\\scriptsize" + iv + "}" if small else iv)
    s = s.replace("-", "$-$")
    if star and c["p"] < 0.05:
        s += "$^{*}$"
    return s


def name(tag: str) -> str:
    if tag == "base":
        return "Qwen base"
    if tag == "instruct":
        return "Qwen Instruct"
    if tag == "sft_base":
        return "SFT only"
    m = re.fullmatch(r"sft_cpt_u(\d+)", tag)
    if m:
        return f"CPT {m.group(1)}\\%$\\to$SFT"
    m = re.fullmatch(r"cpt_u(\d+)", tag)
    if m:
        return f"CPT {m.group(1)}\\% (no SFT)"
    return tag


def row_style(tag: str, cells: list[str]) -> str:
    """The published model is marked with a dagger in its first cell."""
    if tag == FINAL:
        cells = [cells[0] + "$^{\\dagger}$"] + cells[1:]
    return " & ".join(cells) + " \\\\"


def ci(c: dict) -> str:
    return f"{c['mean']:.2f} {{\\scriptsize[{c['lo']:.2f}, {c['hi']:.2f}]}}"


def table_main():
    """One row per model: perplexity after CPT and of the final model (Urdu val, English val), and
    judge overall score on all prompts (with 95% CI) and on Urdu- and English-answer prompts."""
    J = SUMMARY["judge"]
    groups = [["base", "instruct"], ["sft_base"] + [f"sft_cpt_u{s}" for s in JSHARES]]
    lines = []
    for gi, g in enumerate(groups):
        if gi:
            lines.append("\\midrule")
        for t in g:
            m = re.fullmatch(r"sft_cpt_u(\d+)", t)
            c = PPL.get(f"cpt_u{m.group(1)}") if m else None
            p = PPL[t]
            cells = [name(t)]
            cells += [f"{c['urdu_val']['ppl']:.2f}", f"{c['english_val']['ppl']:.2f}"] if c else ["--", "--"]
            cells += [f"{p['urdu_val']['ppl']:.2f}", f"{p['english_val']['ppl']:.2f}"]
            j = J[t]
            cells += [ci(j["overall"]), f"{j['by_lang']['ur']['overall']['mean']:.2f}",
                      f"{j['by_lang']['en']['overall']['mean']:.2f}"]
            lines.append(row_style(t, cells))
    (GEN / "tab_main.tex").write_text("\n".join(lines) + "\n")


def table_q2():
    """Per share: paired judge difference to direct SFT, all prompts and by response language."""
    d = SUMMARY["paired"]["q2_vs_sft_base"]
    lines = []
    for s in JSHARES:
        t = f"sft_cpt_u{s}"
        if t not in d:
            continue
        c = q2_cell(t, "all", None)
        cells = [f"{s}\\%", fmt_d(c, small=True), fmt_p(c["p"])]
        for _, g, k in SUBSETS[1:3]:
            c = q2_cell(t, g, k)
            cells += [fmt_d(c, small=True), fmt_p(c["p"])]
        lines.append(row_style(t, cells))
    (GEN / "tab_q2.tex").write_text("\n".join(lines) + "\n")


def macros():
    """Numbers quoted in the text that depend on the set of shares."""
    out = [f"\\newcommand{{\\nshares}}{{{len(SHARES)}}}",
           f"\\newcommand{{\\sharelist}}{{{', '.join(str(s) for s in SHARES[:-1])} and {SHARES[-1]}\\%}}"]
    (GEN / "macros.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    print("CPT shares:", SHARES, "with SFT+judge:", JSHARES)
    fig_curves()
    table_main()
    table_q2()
    macros()
    print("wrote", sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in GEN.iterdir()))
