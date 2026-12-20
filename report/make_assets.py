"""Build the report's figures and data-driven LaTeX tables from `results/`.

Everything that depends on the set of CPT Urdu shares is discovered from the files
(`results/perplexity/cpt_u*.json`, `results/judge/sft_cpt_u*.jsonl`, `results/summary.json`),
so a new share (e.g. 50 %) appears in every table and figure after re-running
`scripts/eval_aggregate.py` and then this script. Nothing is typed in by hand here.

Outputs:
    report/figures/fig_cpt_curves.pdf    CPT Urdu/English validation loss, LR probe, SFT val loss
    report/figures/fig_q1.pdf            perplexity and judge score against Urdu share
    report/figures/fig_q2.pdf            paired judge differences CPT->SFT minus direct SFT
    report/generated/*.tex               table bodies \\input by report.tex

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
from matplotlib.lines import Line2D  # noqa: E402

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


# ---------------------------------------------------------------- figure 1: training curves
def fig_curves():
    fig, ax = plt.subplots(1, 4, figsize=(7.05, 1.95))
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
    ax[0].legend(frameon=False, loc="upper right", handlelength=1.6)
    # direct label for the outlier curve in (b)
    base_en = series(log(f"cpt_u{SHARES[0]}"), "eval_english_loss")[1][0]
    ax[1].axhline(base_en, color=GRAY, lw=0.8, ls=":")
    ax[1].set_ylim(2.97, None)
    ax[1].text(102, base_en - 0.015, "base model", color=GRAY, fontsize=6.5, ha="right", va="top")

    # (c) learning-rate probe: final Urdu vs English val loss
    probe = []
    for p in sorted((RESULTS / "runs").glob("lrprobe_lr*")):
        lr = float(p.name.replace("lrprobe_lr", ""))
        L = load_jsonl(p / "log.jsonl")
        u = [r["eval_urdu_loss"] for r in L if "eval_urdu_loss" in r]
        e = [r["eval_english_loss"] for r in L if "eval_english_loss" in r]
        probe.append((lr, u[-1], e[-1], u[0], e[0]))
    probe.sort()
    a = ax[2]
    a.plot([p[2] for p in probe], [p[1] for p in probe], color=GRAY, lw=0.8, zorder=1)
    for i, (lr, u, e, _, _) in enumerate(probe):
        c = RAMP[[0, 2, 3, 5][i]] if len(probe) == 4 else RAMP[2]
        chosen = abs(lr - 5e-5) < 1e-12
        a.scatter(e, u, s=70 if chosen else 26, color=c, edgecolor="white", linewidth=0.6, zorder=3,
                  marker="*" if chosen else "o")
        a.annotate(f"{lr:.0e}".replace("e-0", "e-"), (e, u), textcoords="offset points",
                   xytext=(4, 2), fontsize=6.5)
    a.set_title("(c) LR probe, 12.3M tokens")
    a.set_xlabel("English val. loss")
    a.set_ylabel("Urdu val. loss")
    a.set_xlim(3.03, 3.42)

    # (d) SFT validation loss
    a = ax[3]
    L = log("sft_base")
    st = [r["step"] for r in L if "eval_loss" in r]
    a.plot(st, [r["eval_loss"] for r in L if "eval_loss" in r], color=GRAY, ls="--",
           label="no CPT")
    for s in JSHARES:
        L = log(f"sft_cpt_u{s}")
        a.plot([r["step"] for r in L if "eval_loss" in r], [r["eval_loss"] for r in L if "eval_loss" in r],
               color=color(s), lw=1.0, label=f"CPT {s}%")
    a.set_ylim(1.2, 2.3)
    a.set_title("(d) SFT: val. loss")
    a.set_xlabel("SFT optimizer step")
    a.legend(frameon=False, loc="upper right", handlelength=1.4, fontsize=6.2, labelspacing=0.25)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_cpt_curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2: Q1
def fig_q1():
    fig, ax = plt.subplots(1, 3, figsize=(7.05, 1.85))
    xs = SHARES
    for k, (split, title) in enumerate([("urdu_val", "(a) Urdu val. perplexity"),
                                        ("english_val", "(b) English val. perplexity")]):
        a = ax[k]
        a.plot(xs, [PPL[f"cpt_u{s}"][split]["ppl"] for s in xs], color=RAMP[3], marker="o", ms=3.5,
               label="after CPT")
        js = [s for s in xs if f"sft_cpt_u{s}" in PPL]
        a.plot(js, [PPL[f"sft_cpt_u{s}"][split]["ppl"] for s in js], color=RAMP[0], marker="s", ms=3.5,
               ls="-", label="after CPT→SFT")
        a.axhline(PPL["base"][split]["ppl"], color=GRAY, ls=":", lw=0.8)
        a.axhline(PPL["sft_base"][split]["ppl"], color=GRAY, ls="--", lw=0.8)
        a.set_title(title)
        a.set_xlabel("Urdu share in CPT (%)")
        a.set_xticks(xs)
        a.set_yscale("log")
        a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_yticks([4, 5, 6, 8, 10, 15])
    ax[1].set_yticks([20, 25, 30, 40, 50])
    ax[0].text(xs[0], PPL["base"]["urdu_val"]["ppl"] * 0.93, "base", color=GRAY, fontsize=6.5, va="top")
    ax[0].text(xs[0], PPL["sft_base"]["urdu_val"]["ppl"] * 0.95, "SFT, no CPT", color=GRAY,
               fontsize=6.5, va="top")
    ax[1].text(xs[-1], PPL["base"]["english_val"]["ppl"] * 1.02, "base", color=GRAY, fontsize=6.5,
               va="bottom", ha="right")
    ax[1].text(xs[0], PPL["sft_base"]["english_val"]["ppl"] * 1.03, "SFT, no CPT", color=GRAY,
               fontsize=6.5, va="bottom")
    ax[0].set_ylabel("perplexity (log scale)")
    ax[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.22), handlelength=1.6)

    a = ax[2]
    rows = SUMMARY["paired"]["urdu_share"]["rows"]
    ref = SUMMARY["judge"]["sft_base"]["by_lang"]
    for lang, col, mk, off, name in [("ur", RAMP[3], "o", -0.9, "Urdu resp."),
                                     ("en", "#f47230", "s", 0.9, "English resp.")]:
        ss = [s for s in JSHARES if str(s) in rows]
        m = [rows[str(s)]["judge_overall"][lang]["mean"] for s in ss]
        lo = [rows[str(s)]["judge_overall"][lang]["lo"] for s in ss]
        hi = [rows[str(s)]["judge_overall"][lang]["hi"] for s in ss]
        a.errorbar([s + off for s in ss], m, yerr=[[mm - l for mm, l in zip(m, lo)],
                   [h - mm for mm, h in zip(m, hi)]], color=col, marker=mk, ms=3.5, capsize=1.5,
                   elinewidth=0.7, lw=1.0, label=name)
        a.axhline(ref[lang]["overall"]["mean"], color=col, ls="--", lw=0.8)
    a.set_title("(c) Judge overall score (1–5)")
    a.set_xlabel("Urdu share in CPT (%)")
    a.set_xticks(SHARES)
    a.set_ylim(1, 4.7)
    a.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_q1.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3: Q2 forest plot
SUBSETS = [("all", "all", None), ("Urdu resp.", "by_lang", "ur"), ("English resp.", "by_lang", "en"),
           ("QA", "by_task", "qa"), ("Summarization", "by_task", "summarization"),
           ("Translation", "by_task", "translation")]


def q2_cell(tag: str, group: str, key: str | None, crit: str = "overall") -> dict:
    d = SUMMARY["paired"]["q2_vs_sft_base"][tag]
    return d["all"][crit] if group == "all" else d[group][key][crit]


def fig_q2():
    fig, a = plt.subplots(figsize=(3.35, 2.6))
    ss = [s for s in JSHARES if f"sft_cpt_u{s}" in SUMMARY["paired"]["q2_vs_sft_base"]]
    n = len(ss)
    for i, (label, g, k) in enumerate(SUBSETS):
        for j, s in enumerate(ss):
            c = q2_cell(f"sft_cpt_u{s}", g, k)
            y = i + (j - (n - 1) / 2) * 0.16
            sig = c["p"] < 0.05
            a.plot([c["lo"], c["hi"]], [y, y], color=color(s), lw=1.0)
            a.scatter(c["mean_diff"], y, s=16, marker=marker(s), color=color(s) if sig else "white",
                      edgecolor=color(s), linewidth=0.9, zorder=3)
    a.axvline(0, color=GRAY, lw=0.8)
    a.set_yticks(range(len(SUBSETS)))
    a.set_yticklabels([f"{l} (n={q2_cell('sft_cpt_u%d' % ss[0], g, k)['n']})" for l, g, k in SUBSETS])
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    a.set_xlabel("Δ judge overall score, CPT→SFT − direct SFT")
    handles = [Line2D([], [], color=color(s), marker=marker(s), ms=4, lw=1.0, label=f"CPT {s}%")
               for s in ss]
    handles.append(Line2D([], [], color=GRAY, marker="o", ms=4, lw=0, markerfacecolor="white",
                          label="open: p ≥ 0.05"))
    a.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3,
             fontsize=6.5, handlelength=1.4, columnspacing=0.9, borderaxespad=0.1)
    fig.tight_layout()
    fig.savefig(FIG / "fig_q2.pdf")
    plt.close(fig)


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
        return "Qwen2.5-0.5B (base)"
    if tag == "instruct":
        return "Qwen2.5-0.5B-Instruct"
    if tag == "sft_base":
        return "SFT only (no CPT)"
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


def table_ppl():
    tags = ["base", "instruct"] + [f"cpt_u{s}" for s in SHARES] + ["sft_base"] + \
           [f"sft_cpt_u{s}" for s in SHARES if f"sft_cpt_u{s}" in PPL]
    lines = []
    for t in tags:
        if t in ("cpt_u%d" % SHARES[0], "sft_base"):
            lines.append("\\midrule")
        p = PPL[t]
        cells = [name(t), f"{p['urdu_val']['ppl']:.2f}", f"{p['urdu_test']['ppl']:.2f}",
                 f"{p['english_val']['ppl']:.2f}"]
        lines.append(row_style(t, cells))
    (GEN / "tab_ppl.tex").write_text("\n".join(lines) + "\n")


def ci(c: dict) -> str:
    return f"{c['mean']:.2f} {{\\scriptsize[{c['lo']:.2f}, {c['hi']:.2f}]}}"


def table_judge():
    J = SUMMARY["judge"]
    LC = SUMMARY["language_consistency"]
    tags = ["base", "instruct", "sft_base"] + [f"sft_cpt_u{s}" for s in JSHARES]
    lines = []
    for t in tags:
        if t == "sft_base":
            lines.append("\\midrule")
        j = J[t]
        lj = j["correct_language_judge"]
        ls = LC[t]["overall"]
        chrf = SUMMARY["chrf"].get(t, {})
        cells = [name(t), ci(j["overall"]), ci(j["by_lang"]["ur"]["overall"]),
                 ci(j["by_lang"]["en"]["overall"]),
                 f"{j['by_task']['qa']['overall']['mean']:.2f}",
                 f"{j['by_task']['summarization']['overall']['mean']:.2f}",
                 f"{j['by_task']['translation']['overall']['mean']:.2f}",
                 f"{lj['n_pass']}/{lj['n']}", f"{ls['n_pass']}/{ls['n']}",
                 f"{chrf['en->ur']['chrf']:.1f}/{chrf['ur->en']['chrf']:.1f}" if chrf else "--"]
        lines.append(row_style(t, cells))
    (GEN / "tab_judge.tex").write_text("\n".join(lines) + "\n")


def table_q2():
    """Main comparison for the final model, all subsets and criteria, then 'all' rows of the others."""
    d = SUMMARY["paired"]["q2_vs_sft_base"]
    lines = []
    for label, g, k in SUBSETS:
        c = q2_cell(FINAL, g, k)
        cr = q2_cell(FINAL, g, k, "correctness")
        fl = q2_cell(FINAL, g, k, "fluency")
        inf = q2_cell(FINAL, g, k, "instruction_following")
        lines.append(" & ".join([label, str(c["n"]), f"{c['mean_a']:.2f}", f"{c['mean_b']:.2f}",
                                 fmt_d(c), fmt_p(c["p"]), f"{c['wins']}/{c['ties']}/{c['losses']}",
                                 fmt_d(cr, small=True), fmt_d(fl, small=True),
                                 fmt_d(inf, small=True)]) + " \\\\")
    (GEN / "tab_q2_final.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for s in JSHARES:
        t = f"sft_cpt_u{s}"
        if t not in d:
            continue
        cells = [f"{s}\\%"]
        for label, g, k in SUBSETS[:3]:
            c = q2_cell(t, g, k)
            cells += [fmt_d(c), fmt_p(c["p"])]
        lines.append(row_style(t, cells))
    (GEN / "tab_q2_shares.tex").write_text("\n".join(lines) + "\n")


def table_q1():
    rows = SUMMARY["paired"]["urdu_share"]["rows"]
    ref = SUMMARY["paired"]["urdu_share"]["reference"]
    lines = []
    for s in SHARES:
        r = rows.get(str(s))
        cpt = PPL[f"cpt_u{s}"]
        replay = 100 - s
        cells = [f"{s}\\% / {replay}\\%", f"{0.01 * s * 102.4:.1f}",
                 f"{cpt['urdu_val']['ppl']:.2f}", f"{cpt['english_val']['ppl']:.2f}"]
        if r and r.get("judge_available"):
            cells += [ci(r["judge_overall"]["ur"]), ci(r["judge_overall"]["en"])]
            if f"sft_cpt_u{s}" == ref:
                cells += ["reference", "reference"]
            else:
                cells += [fmt_d(r["vs_ref"]["ur"]) + f", p={r['vs_ref']['ur']['p']:.2f}",
                          fmt_d(r["vs_ref"]["en"]) + f", p={r['vs_ref']['en']['p']:.2f}"]
        else:
            cells += ["--"] * 4
        lines.append(row_style(f"sft_cpt_u{s}", cells))
    (GEN / "tab_q1.tex").write_text("\n".join(lines) + "\n")


def table_runs():
    """Wall-clock time, throughput and memory of each training run."""
    lines = []
    for s in SHARES:
        c = json.loads((RESULTS / "runs" / f"cpt_u{s}" / "run_config.json").read_text())
        tps = [r["tokens_per_s"] for r in log(f"cpt_u{s}") if "tokens_per_s" in r]
        lines.append(f"% cpt_u{s}: {c['train_runtime_s'] / 60:.1f} min, last tokens/s {tps[-1]:.0f}, "
                     f"peak {c['peak_mem_gb']} GB")
    (GEN / "runs_note.tex").write_text("\n".join(lines) + "\n")


def macros():
    """Numbers quoted in the text that depend on the set of shares."""
    out = [f"\\newcommand{{\\nshares}}{{{len(SHARES)}}}",
           f"\\newcommand{{\\sharelist}}{{{', '.join(str(s) for s in SHARES[:-1])} and {SHARES[-1]}\\%}}"]
    (GEN / "macros.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    print("CPT shares:", SHARES, "with SFT+judge:", JSHARES)
    fig_curves()
    fig_q1()
    fig_q2()
    table_ppl()
    table_judge()
    table_q2()
    table_q1()
    table_runs()
    macros()
    print("wrote", sorted(p.name for p in FIG.iterdir()), sorted(p.name for p in GEN.iterdir()))
