"""Tables and the figure for the phase-2 (follow-up) experiments, computed from the result files.

Reads
    results/benchmarks/<tag>__<decode>.json + items/        main benchmark subset
    results/benchmarks_holdout/<tag>__<decode>.json + items/ held-out items (--holdout runs)
    results/judge/<tag>.jsonl                              60-prompt LLM judge

and writes
    results/enhancements_tables.md       every table quoted in results/enhancements.md
    results/enhancements_tables.json     the same numbers, machine-readable
    results/figures/g_phase2_translation_vs_english.png
    report/generated/tab_phase2.tex      rows of the report's appendix table

Benchmark values and their 95% CIs are the ones eval_benchmarks.py stored (bootstrap over items).
Paired differences use scripts/benchmarks_compare.py's paired bootstrap (same resampled items for
both runs; corpus chrF++ recomputed per resample; two-sided p against a shifted null), 2,000
resamples, seed 0. Judge differences use scripts/eval_aggregate.py's paired_stats (bootstrap CI
over prompts, sign-flip permutation p, 10,000 each), the statistics of results/summary.md.
No correction for multiple comparisons. Only numpy, sacrebleu and matplotlib are needed:

    python scripts/make_enhancement_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import benchmarks_compare as bc  # noqa: E402
import eval_aggregate as ea  # noqa: E402

MAIN, HOLD = REPO / "results/benchmarks", REPO / "results/benchmarks_holdout"
JUDGE = REPO / "results/judge"
N_BOOT = 2000
REL = "sft_cpt_u70__greedy_rp1.1"   # the released model with its default decoding

METRICS = [(t, m, k) for t, m, k in bc.HEADLINE]
COLS = ["FLORES en→ur chrF++", "FLORES ur→en chrF++", "XL-Sum ROUGE-L", "XL-Sum chrF",
        "UQA F1", "UQA EM", "Belebele ur acc.", "Belebele en acc."]

GROUPS = [
    ("Existing models (phase 1), default decoding", [
        "base", "instruct", "sft_base", "sft_cpt_u50", "sft_cpt_u70", "sft_cpt_u80",
        "sft_cpt_u90", "sft_cpt_u100"]),
    ("Weight merges of existing checkpoints (no training)", [
        "wise_instruct_a0.1", "wise_instruct_a0.2", "wise_instruct_a0.3", "wise_instruct_a0.5",
        "cv_sft_a0.25", "cv_sft_a0.5", "cv_sft_a1.0", "cv_sft_noemb_a0.5",
        "cv_cpt_a0.5", "cv_cpt_a1.0", "cv_cpt_noemb_a1.0", "wise_cpt_a0.2",
        "soup_sft_u70_base", "soup_sft_u50_70_80_90"]),
    ("Translation-augmented SFT and its combination with the chat vector", [
        "sft_tr_cpt_u70", "tr_cv_noemb_a0.25", "tr_cv_noemb_a0.5"]),
    ("Other decoding settings (generation tasks only)", [
        "sft_cpt_u70__greedy_rp1.0", "sft_cpt_u70__greedy_rp1.2", "sft_cpt_u70__greedy_ng3",
        "sft_cpt_u70__beam4_rp1.1", "sft_cpt_u70__beam4_rp1.0", "sft_cpt_u70__mbr8_t0.7",
        "sft_tr_cpt_u70__beam4_rp1.1", "tr_cv_noemb_a0.5__greedy_rp1.0",
        "tr_cv_noemb_a0.5__beam4_rp1.1"]),
]

# Paired comparisons on the main subset: (run, baseline).
MAIN_PAIRS = [(r, REL) for r in [
    "sft_tr_cpt_u70", "tr_cv_noemb_a0.5", "tr_cv_noemb_a0.25", "cv_sft_noemb_a0.5",
    "cv_sft_a0.5", "wise_instruct_a0.3", "wise_instruct_a0.5", "cv_cpt_noemb_a1.0",
    "soup_sft_u50_70_80_90", "sft_cpt_u70__greedy_rp1.0", "sft_cpt_u70__greedy_rp1.2",
    "sft_cpt_u70__greedy_ng3", "sft_cpt_u70__beam4_rp1.1", "sft_cpt_u70__mbr8_t0.7",
    "tr_cv_noemb_a0.5__greedy_rp1.0", "tr_cv_noemb_a0.5__beam4_rp1.1"]] + [
    ("tr_cv_noemb_a0.5", "sft_tr_cpt_u70"),
    ("tr_cv_noemb_a0.5__beam4_rp1.1", "tr_cv_noemb_a0.5")]
Q2_PAIRS = [(f"sft_cpt_u{s}", "sft_base") for s in (50, 70, 80, 90, 100)]
Q1_PAIRS = [(f"sft_cpt_u{s}", "sft_cpt_u70") for s in (50, 80, 90, 100)]
HOLD_RUNS = ["sft_cpt_u70__greedy_rp1.1", "sft_cpt_u70__beam4_rp1.1",
             "sft_base__greedy_rp1.1", "sft_base__beam4_rp1.1",
             "cv_sft_noemb_a0.5__greedy_rp1.1", "cv_sft_noemb_a0.5__beam4_rp1.1",
             "sft_tr_cpt_u70__greedy_rp1.1", "sft_tr_cpt_u70__beam4_rp1.1",
             "tr_cv_noemb_a0.25__greedy_rp1.1", "tr_cv_noemb_a0.25__beam4_rp1.1",
             "tr_cv_noemb_a0.5__greedy_rp1.1", "tr_cv_noemb_a0.5__beam4_rp1.1"]
HOLD_PAIRS = [(r, REL) for r in HOLD_RUNS if r != REL] + [
    ("tr_cv_noemb_a0.5__beam4_rp1.1", "sft_cpt_u70__beam4_rp1.1"),
    ("tr_cv_noemb_a0.5__greedy_rp1.1", "sft_tr_cpt_u70__greedy_rp1.1"),
    ("tr_cv_noemb_a0.5__beam4_rp1.1", "tr_cv_noemb_a0.5__greedy_rp1.1")]
JUDGE_TAGS = ["sft_cpt_u70", "sft_tr_cpt_u70", "cv_sft_noemb_a0.5", "tr_cv_noemb_a0.5", "sft_base"]


def summary(d: Path, run: str) -> tuple[str, dict]:
    stem = bc.resolve(run, d)
    return stem, json.loads((d / f"{stem}.json").read_text(encoding="utf-8"))


def value(s: dict, task: str, metric: str) -> dict | None:
    return s["tasks"].get(task, {}).get("metrics", {}).get(metric)


def paired_run(d: Path, run: str, base: str) -> dict:
    a, sa = summary(d, run)
    b, sb = summary(d, base)
    out = {}
    for task, metric, kind in METRICS:
        if task not in sa["tasks"] or task not in sb["tasks"]:
            continue
        ia, ib = bc.read_items(d, a, task), bc.read_items(d, b, task)
        ids = [i for i in ia if i in ib]
        out[f"{task}/{metric}"] = bc.paired([ia[i] for i in ids], [ib[i] for i in ids], kind, N_BOOT, 0)
    return out


def pcell(r: dict | None) -> str:
    if not r:
        return "–"
    star = "*" if r["p"] < 0.05 else ""
    p = "p<0.001" if r["p"] < 0.001 else f"p={r['p']:.3f}"
    return f"{r['diff']:+.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]{star} {p}"


def vcell(m: dict | None) -> str:
    return "–" if not m else f"{m['value']:.1f} [{m['ci_low']:.1f}, {m['ci_high']:.1f}]"


def value_table(d: Path, runs: list[str], md: list[str], js: dict) -> None:
    md += ["| run | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for run in runs:
        stem, s = summary(d, run)
        vals = [value(s, t, m) for t, m, _ in METRICS]
        js[stem] = {f"{t}/{m}": v for (t, m, _), v in zip(METRICS, vals)}
        name = f"**{stem}**" if stem == REL else stem
        md.append(f"| {name} | " + " | ".join(vcell(v) for v in vals) + " |")


def pair_table(d: Path, pairs: list[tuple[str, str]], md: list[str], js: dict) -> None:
    md += ["| run − baseline | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for run, base in pairs:
        r = paired_run(d, run, base)
        a, b = bc.resolve(run, d), bc.resolve(base, d)
        js[f"{a} vs {b}"] = r
        md.append(f"| {a} − {b} | " + " | ".join(pcell(r.get(f"{t}/{m}")) for t, m, _ in METRICS) + " |")


def judge_tables(md: list[str], js: dict) -> None:
    rows = {t: ea.read_jsonl(JUDGE / f"{t}.jsonl") for t in JUDGE_TAGS}
    def ci(x):
        c = ea.bootstrap_ci(x)
        return c, f"{c['mean']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"
    md += ["### Judge: overall score (1–5), mean [95% CI over prompts]", "",
           "| model | all (60) | Urdu answers (30) | English answers (30) | QA (20) | summarisation (20) | translation (20) | correct language (judge) |",
           "|---|---|---|---|---|---|---|---|"]
    js["judge"] = {}
    for t, rs in rows.items():
        cells, jt = [], {}
        for key, sub in [("all", rs), ("ur", [r for r in rs if r["expected_lang"] == "ur"]),
                         ("en", [r for r in rs if r["expected_lang"] == "en"])] + \
                [(k, [r for r in rs if r["task"] == k]) for k in ea.TASKS]:
            c, s = ci([r["overall"] for r in sub])
            jt[key] = c
            cells.append(s)
        n_ok = sum(bool(r["correct_language"]) for r in rs)
        jt["correct_language"] = n_ok
        js["judge"][t] = jt
        md.append(f"| {t} | " + " | ".join(cells) + f" | {n_ok}/{len(rs)} |")
    md += ["", "### Judge: paired difference in overall score vs `sft_cpt_u70` (released)", "",
           "| model − sft_cpt_u70 | subset | n | Δ [95% CI] | p | wins/ties/losses |", "|---|---|---|---|---|---|"]
    js["judge_paired"] = {}
    for t in JUDGE_TAGS[1:]:
        pc = ea.paired_compare(rows[t], rows["sft_cpt_u70"])
        js["judge_paired"][t] = pc
        subsets = [("all", pc["all"])] + [(f"{ea.LANG_LABEL[k]} answers", v) for k, v in pc["by_lang"].items()] + \
                  [(ea.TASK_LABEL[k], v) for k, v in pc["by_task"].items()]
        for name, blk in subsets:
            s = blk["overall"]
            p = "<0.001" if s["p"] < 0.001 else f"{s['p']:.3f}"
            md.append(f"| {t} | {name} | {s['n']} | {s['mean_diff']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] | "
                      f"{p} | {s['wins']}/{s['ties']}/{s['losses']} |")


def figure(js_main: dict, path: Path) -> list[str]:
    """English Belebele accuracy vs mean FLORES chrF++ (both directions), default decoding."""
    plt = ea.setup_matplotlib()
    fam = {  # family -> (colour, marker, members); colours are eval_aggregate's validated palette
        "Phase-1 models (CPT→SFT, SFT only)": (ea.SHARE_RAMP[80], "o",
            ["sft_base", "sft_cpt_u50", "sft_cpt_u70", "sft_cpt_u80", "sft_cpt_u90", "sft_cpt_u100"]),
        "Merges of phase-1 checkpoints": (ea.INSTRUCT_COLOR, "s",
            [r for r in GROUPS[1][1]]),
        "Translation-augmented SFT (+ chat vector)": (ea.SFT_BASE_COLOR, "D", GROUPS[2][1]),
    }
    # label text positions in data coordinates (x = accuracy, y = chrF++), placed in empty space
    labels = {"sft_cpt_u70": ("released (sft_cpt_u70)", 39.6, 30.1),
              "tr_cv_noemb_a0.5": ("enhanced (tr_cv_noemb_a0.5)", 45.6, 34.3),
              "sft_tr_cpt_u70": ("sft_tr_cpt_u70", 38.3, 33.2),
              "sft_cpt_u100": ("sft_cpt_u100", 47.0, 33.1),
              "cv_sft_noemb_a0.5": ("cv_sft_noemb_a0.5", 48.6, 32.3),
              "wise_instruct_a0.5": ("wise_instruct_a0.5", 49.6, 28.2),
              "sft_base": ("sft_base", 45.6, 28.4)}
    key = {"sft_cpt_u70", "tr_cv_noemb_a0.5"}
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    off_axes = []
    for name, (col, mk, tags) in fam.items():
        xs, ys = [], []
        for t in tags:
            v = js_main[bc.resolve(t, MAIN)]
            x = v["belebele_en/accuracy"]["value"]
            y = (v["flores_en_ur/chrf_pp"]["value"] + v["flores_ur_en/chrf_pp"]["value"]) / 2
            if y < 20:
                off_axes.append(f"{t} ({y:.1f})")
                continue
            xs.append(x)
            ys.append(y)
            if t in key:  # the two models the write-up is about: larger, outlined
                ax.scatter([x], [y], s=110, color=col, marker=mk, edgecolors=ea.INK, linewidths=1.2, zorder=4)
            if t in labels:
                text, tx, ty = labels[t]
                ax.annotate(text, (x, y), xytext=(tx, ty), textcoords="data", fontsize=8, color=ea.INK,
                            arrowprops={"arrowstyle": "-", "color": "#9c9c9c", "linewidth": 0.8,
                                        "shrinkA": 2, "shrinkB": 5})
        ax.scatter(xs, ys, s=46, color=col, marker=mk, edgecolors="white", linewidths=1.2, label=name, zorder=3)
    ax.set_xlabel("Belebele English accuracy (%), 900 items")
    ax.set_ylabel("FLORES chrF++, mean of en→ur and ur→en")
    ax.set_ylim(26.5, 35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return off_axes


def tex_rows(js_main: dict, js_hold: dict, pmain: dict, phold: dict) -> str:
    cols = [("flores_en_ur", "chrf_pp"), ("flores_ur_en", "chrf_pp"), ("xlsum_ur", "rouge_l"),
            ("uqa", "f1"), ("uqa", "em"), ("belebele_ur", "accuracy"), ("belebele_en", "accuracy")]
    def row(label, stem, vals, pairs, base):
        cells = []
        for t, m in cols:
            v = vals[stem].get(f"{t}/{m}")
            if not v:
                cells.append("--")
                continue
            r = pairs.get(f"{stem} vs {base}", {}).get(f"{t}/{m}")
            star = "$^{*}$" if r and r["p"] < 0.05 else ""
            cells.append(f"{v['value']:.1f}{star}")
        return f"{label} & " + " & ".join(cells) + r" \\"
    main = [("Released, greedy$^{\\dagger}$", REL),
            ("Chat vector 0.5, no emb.", "cv_sft_noemb_a0.5__greedy_rp1.1"),
            ("WiSE to Instruct 0.3", "wise_instruct_a0.3__greedy_rp1.1"),
            ("Chat vector on CPT, no SFT", "cv_cpt_noemb_a1.0__greedy_rp1.1"),
            ("Translation SFT", "sft_tr_cpt_u70__greedy_rp1.1"),
            ("Enhanced, greedy", "tr_cv_noemb_a0.5__greedy_rp1.1"),
            ("Enhanced, beam 4", "tr_cv_noemb_a0.5__beam4_rp1.1")]
    hold = [("Released, greedy$^{\\dagger}$", REL), ("Released, beam 4", "sft_cpt_u70__beam4_rp1.1"),
            ("Enhanced, greedy", "tr_cv_noemb_a0.5__greedy_rp1.1"),
            ("Enhanced, beam 4", "tr_cv_noemb_a0.5__beam4_rp1.1")]
    lines = ["% written by scripts/make_enhancement_tables.py; * = paired bootstrap p < 0.05 vs released greedy"]
    lines += [row(l, s, js_main, pmain, REL) for l, s in main]
    lines += [r"\midrule", r"\multicolumn{8}{@{}l}{\emph{Held-out items}}\\"]
    lines += [row(l, s, js_hold, phold, REL) for l, s in hold]
    return "\n".join(lines) + "\n"


def main() -> None:
    md = ["# Phase-2 tables", "",
          "Generated by `scripts/make_enhancement_tables.py` from `results/benchmarks/`, "
          "`results/benchmarks_holdout/` and `results/judge/`; do not edit by hand. Values: metric "
          "[95% bootstrap CI over items]. Paired cells: difference [95% CI] and p, from a paired "
          f"bootstrap ({N_BOOT} resamples, seed 0); * = p < 0.05. No multiple-comparison correction.", ""]
    js: dict = {"main": {}, "main_paired": {}, "q_paired": {}, "holdout": {}, "holdout_paired": {}}
    md += ["## Table 1. Main benchmark subset: all runs", "",
           "FLORES-200 devtest 500 sentences per direction, XL-Sum Urdu test 300, UQA validation 500, "
           "Belebele 900 per language. Runs without a decoding suffix use greedy decoding with "
           "repetition penalty 1.1 (`greedy_rp1.1`). Released model in bold.", ""]
    for title, runs in GROUPS:
        md += [f"### {title}", ""]
        value_table(MAIN, runs, md, js["main"])
        md.append("")
    md += ["## Table 2. Main subset: paired differences", ""]
    pair_table(MAIN, MAIN_PAIRS, md, js["main_paired"])
    md += ["", "## Table 3. Q1 and Q2 on the benchmarks (main subset)", "",
           "Q2: each CPT→SFT model minus SFT only (`sft_base`).", ""]
    pair_table(MAIN, Q2_PAIRS, md, js["q_paired"])
    md += ["", "Q1: each Urdu share minus the released 70% share.", ""]
    pair_table(MAIN, Q1_PAIRS, md, js["q_paired"])
    md += ["", "## Table 4. Held-out items", "",
           "Items disjoint from the main subset (FLORES: 500 of the other 512 devtest sentences; "
           "XL-Sum and UQA: a second seeded draw from the items the main subset does not use). "
           "No setting was chosen on these. Belebele has no held-out part (all 900 items are in the "
           "main set).", ""]
    value_table(HOLD, HOLD_RUNS, md, js["holdout"])
    md += ["", "Paired differences on the held-out items:", ""]
    pair_table(HOLD, HOLD_PAIRS, md, js["holdout_paired"])
    md += ["", "## Table 5. LLM judge on the 60 evaluation prompts", "",
           "Same judge, rubric and greedy decoding (repetition penalty 1.1) as phase 1; Δ is a paired "
           "difference over prompts, p a sign-flip permutation test (as in `results/summary.md`).", ""]
    judge_tables(md, js)
    fig = REPO / "results/figures/g_phase2_translation_vs_english.png"
    off = figure(js["main"], fig)
    js["figure_off_axes"] = off
    md += ["", f"Figure `results/figures/{fig.name}`: models with mean FLORES chrF++ below 20 are "
           f"left out of the plot: {', '.join(off)}.", ""]
    (REPO / "results/enhancements_tables.md").write_text("\n".join(md), encoding="utf-8")
    (REPO / "results/enhancements_tables.json").write_text(json.dumps(js, indent=1) + "\n", encoding="utf-8")
    (REPO / "report/generated/tab_phase2.tex").write_text(
        tex_rows(js["main"], js["holdout"], js["main_paired"], js["holdout_paired"]), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
