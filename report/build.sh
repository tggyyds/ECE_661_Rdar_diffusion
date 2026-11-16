#!/bin/bash
# Build the report from the Markdown source (single source of truth).
#   ECE661_final_report.md  (pandoc Markdown + references.bib)  -- edit this
#   -> ECE661_final_report.tex  (standalone LaTeX, natbib; editable)
#   -> ECE661_final_report.pdf  (tectonic)
#   -> ECE661_final_report_rendered.md (GitHub Markdown with resolved citations, PNG figures)
# Tools: conda env "report" (pandoc, tectonic; installed 2026-11-15). Figures are read from ../figures/out (no inference).
set -euo pipefail
cd "$(dirname "$0")"
ENV=${REPORT_ENV:-$HOME/miniforge3/envs/report/bin}
PANDOC=$ENV/pandoc
TECTONIC=$ENV/tectonic
SRC=${1:-ECE661_final_report.md}   # e.g. ./build.sh FINAL_REPORT_REVISED.md
BASE=${SRC%.md}

$PANDOC "$SRC" -s --from markdown --to latex --natbib \
  --default-image-extension=pdf \
  -V documentclass=article -V fontsize=10pt -V geometry:margin=0.9in \
  -V natbiboptions=numbers,sort\&compress -V biblio-style=unsrtnat -V biblio-title=References \
  -V colorlinks=true -V linkcolor=blue -V citecolor=blue -V urlcolor=blue \
  --include-in-header=latex_header.tex \
  -o $BASE.tex
# natbib puts \bibliography at the very end; move it to the "References" section (before the appendices)
BASE=$BASE python3 - <<'PY'
import os
from pathlib import Path
p = Path(os.environ["BASE"] + ".tex"); t = p.read_text()
bib = "\\renewcommand\\refname{References}\n\\bibliography{references.bib}"
assert bib in t, "bibliography block not found"
t = t.replace(bib, "")
t = t.replace("\\section{References}\\label{references}", "\\renewcommand\\refname{References}\n\\bibliography{references.bib}\n\\clearpage")
p.write_text(t)
PY
$TECTONIC --keep-logs $BASE.tex

CSL=()
[ -f ieee.csl ] && CSL=(--csl ieee.csl)
$PANDOC "$SRC" --from markdown --to gfm --citeproc "${CSL[@]}" --default-image-extension=png \
  --standalone --metadata link-citations=true -o ${BASE}_rendered.md
echo "built: $BASE.tex, $BASE.pdf, ${BASE}_rendered.md"
