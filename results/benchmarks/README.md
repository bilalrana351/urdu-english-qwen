# Reference-based benchmark results

Written by `scripts/eval_benchmarks.py`; compare runs with `scripts/benchmarks_compare.py`.

- `<tag>__<decode-name>.json`: metrics per task with 95% bootstrap intervals and all settings.
- `items/<tag>__<decode-name>__<task>.jsonl`: one line per test item (id, reference, model
  output, per-item scores), enough for paired tests. The prompt text was removed from these
  files to keep the repository small; the script rebuilds identical prompts from the item ids.
- `../benchmarks_holdout/`: the same for held-out items (`--holdout`), which were not used to
  choose any setting.
