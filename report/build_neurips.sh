#!/bin/bash
# Build the NeurIPS-2026-style course report (main <= 6 content pages) and the SEPARATE supplementary PDF.
# Requires: conda env "report" (tectonic). Figures: report/figures (paper-width redraws: figures/scripts/paper_figures.py).
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC=${REPORT_ENV:-$HOME/miniforge3/envs/report/bin}/tectonic
$HOME/miniforge3/envs/lotus2/bin/python ../figures/scripts/paper_plots.py
$HOME/miniforge3/envs/lotus2/bin/python ../figures/scripts/paper_diagrams.py
python3 make_supp_tables.py
$TECTONIC --keep-logs main.tex
$TECTONIC --keep-logs supplementary.tex
cp main.pdf ECE661_Final_Report.pdf
cp supplementary.pdf ECE661_Supplementary.pdf
grep -E "Overfull|Undefined|undefined" main.log supplementary.log || echo "no overfull boxes / undefined references"
echo "references start on page: $(for p in $(seq 1 12); do pdftotext -f $p -l $p main.pdf - 2>/dev/null | grep '^References' >/dev/null && { echo $p; break; }; done)"
