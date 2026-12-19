#!/usr/bin/env bash
# Rebuild the technical report: figures and tables from results/, then the PDF.
#   report/build.sh            (from anywhere)
# Needs: the repo virtualenv (numpy, matplotlib) and Tectonic (a self-contained XeLaTeX,
# https://tectonic-typesetting.github.io; downloads the LaTeX packages it needs on first use).
# The Urdu font (Noto Naskh Arabic, SIL OFL) is in report/fonts/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HERE/../.venv/bin/python}"
TECTONIC="${TECTONIC:-$(command -v tectonic || echo "$HOME/.local/bin/tectonic")}"
if [ ! -x "$TECTONIC" ]; then
  echo "Tectonic not found. Install it with:" >&2
  echo "  cd ~/.local/bin && curl --proto '=https' --tlsv1.2 -fsSL https://drop-sh.fullyjustified.net | sh" >&2
  exit 1
fi
"$PY" "$HERE/make_assets.py"
cd "$HERE"
"$TECTONIC" report.tex
echo "built $HERE/report.pdf"
