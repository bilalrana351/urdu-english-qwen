"""Compare benchmark runs from scripts/eval_benchmarks.py: a markdown table and paired bootstraps.

A run is named by its result stem `<tag>__<decode-name>` (a bare tag means
`<tag>__greedy_rp1.1`). The table lists every run's headline metrics with 95% CIs. Every run
after the baseline (default: the first run) is also compared with the baseline per task on the
items both runs share, by paired bootstrap: the same resampled item indices are scored for both
runs, so the interval is for the difference itself. Corpus chrF(++) is recomputed from summed
sentence statistics on each resample, the mean metrics from the per-item scores. The p-value is
two-sided against a shifted null (as sacrebleu's paired bootstrap does):
p = (1 + #{|d_b - mean(d)| >= |d_obs|}) / (1 + B).

    python scripts/benchmarks_compare.py sft_cpt_u70 instruct base
    python scripts/benchmarks_compare.py sft_cpt_u70 sft_cpt_u70__beam4_rp1.1 --out results/benchmarks/compare.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from sacrebleu.metrics import CHRF  # noqa: E402

from urdullm.normalize import normalize_text  # noqa: E402

DEFAULT_DECODE = "greedy_rp1.1"
# (task, metric, kind): kind "chrf<word_order>" = corpus chrF recomputed from items,
# otherwise the name of a per-item score field that is averaged.
HEADLINE = [
    ("flores_en_ur", "chrf_pp", "chrf2"),
    ("flores_ur_en", "chrf_pp", "chrf2"),
    ("xlsum_ur", "rouge_l", "rouge_l"),
    ("xlsum_ur", "chrf", "chrf0"),
    ("uqa", "f1", "f1"),
    ("uqa", "em", "em"),
    ("belebele_ur", "accuracy", "correct"),
    ("belebele_en", "accuracy", "correct"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("runs", nargs="+", help="result stems <tag>__<decode-name>, or bare tags")
    p.add_argument("--dir", default="results/benchmarks", help="eval_benchmarks.py --out-dir")
    p.add_argument("--baseline", default=None, help="run to compare the others with (default: first)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="also write the markdown here")
    p.add_argument("--json-out", default=None, help="also write the paired results as JSON here")
    return p.parse_args()


def resolve(run: str, d: Path) -> str:
    if (d / f"{run}.json").is_file():
        return run
    if (d / f"{run}__{DEFAULT_DECODE}.json").is_file():
        return f"{run}__{DEFAULT_DECODE}"
    raise SystemExit(f"no results for {run!r} in {d}")


def read_items(d: Path, stem: str, task: str) -> dict[str, dict]:
    path = d / "items" / f"{stem}__{task}.jsonl"
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}


def chrf_stats(items: list[dict], word_order: int) -> np.ndarray:
    metric = CHRF(word_order=word_order)
    hyps = [normalize_text(r["response"]) for r in items]
    refs = [normalize_text(r["reference"]) for r in items]
    return np.asarray(metric._extract_corpus_statistics(hyps, [refs]), dtype=float)


def paired(a_items: list[dict], b_items: list[dict], kind: str, n_boot: int, seed: int) -> dict:
    """Paired bootstrap of metric(a) - metric(b) over the shared items (same order in both)."""
    n = len(a_items)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    if kind.startswith("chrf"):
        metric = CHRF(word_order=int(kind[-1]))
        sa, sb = chrf_stats(a_items, metric.word_order), chrf_stats(b_items, metric.word_order)

        def score(stats, ix):
            return metric._compute_score_from_stats(list(stats[ix].sum(axis=0))).score
        va, vb = score(sa, slice(None)), score(sb, slice(None))
        diffs = np.array([score(sa, ix) - score(sb, ix) for ix in idx])
    else:
        scale = 100.0 if kind == "correct" else 1.0  # accuracy in percent, like the summaries
        xa = scale * np.array([r[kind] for r in a_items], dtype=float)
        xb = scale * np.array([r[kind] for r in b_items], dtype=float)
        va, vb = float(xa.mean()), float(xb.mean())
        d = xa - xb
        diffs = d[idx].mean(axis=1)
    obs = va - vb
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = (1 + int((np.abs(diffs - diffs.mean()) >= abs(obs) - 1e-12).sum())) / (n_boot + 1)
    return {"n": n, "a": va, "b": vb, "diff": obs, "ci_low": float(lo), "ci_high": float(hi), "p": p}


def fmt_ci(m: dict | None) -> str:
    if not m:
        return "–"
    return f"{m['value']:.1f} [{m['ci_low']:.1f}, {m['ci_high']:.1f}]"


def main() -> None:
    args = parse_args()
    d = Path(args.dir)
    stems = [resolve(r, d) for r in args.runs]
    base = resolve(args.baseline, d) if args.baseline else stems[0]
    if base not in stems:
        stems.insert(0, base)
    summaries = {s: json.loads((d / f"{s}.json").read_text(encoding="utf-8")) for s in stems}

    lines = ["## Benchmarks", "",
             "Metric value with 95% bootstrap CI over items; n per task in the last column.", ""]
    head = [f"{t} {m}" for t, m, _ in HEADLINE]
    lines += ["| run | " + " | ".join(head) + " | n |", "|---" * (len(head) + 2) + "|"]
    for s in stems:
        tasks = summaries[s]["tasks"]
        cells = [fmt_ci(tasks.get(t, {}).get("metrics", {}).get(m)) for t, m, _ in HEADLINE]
        ns = sorted({str(tasks[t]["n"]) for t, _, _ in HEADLINE if t in tasks})
        limited = any(tasks[t].get("limit") for t in tasks)
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {'/'.join(ns)}{' (limit)' if limited else ''} |")

    paired_out = {}
    for s in stems:
        if s == base:
            continue
        lines += ["", f"## {s} vs {base} (paired bootstrap, {args.n_boot} resamples)", "",
                  "| task | metric | n | " + base + " | " + s + " | diff | 95% CI | p |",
                  "|---|---|---|---|---|---|---|---|"]
        res = {}
        for task, metric, kind in HEADLINE:
            if task not in summaries[s]["tasks"] or task not in summaries[base]["tasks"]:
                continue
            ia, ib = read_items(d, s, task), read_items(d, base, task)
            ids = [i for i in ia if i in ib]
            if not ids:
                continue
            r = paired([ia[i] for i in ids], [ib[i] for i in ids], kind, args.n_boot, args.seed)
            res[f"{task}/{metric}"] = r
            lines.append(f"| {task} | {metric} | {r['n']} | {r['b']:.2f} | {r['a']:.2f} | "
                         f"{r['diff']:+.2f} | [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['p']:.4f} |")
        paired_out[f"{s} vs {base}"] = res

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(paired_out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
