#!/bin/bash
# Build the NeurIPS-2026-style course report (main <= 6 content pages) and the SEPARATE supplementary PDF.
# Requires: conda env "report" (tectonic). Figures: report/figures (paper-width redraws: figures/scripts/paper_figures.py).
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC=${REPORT_ENV:-$HOME/miniforge3/envs/report/bin}/tectonic
$HOME/miniforge3/envs/lotus2/bin/python ../figures/scripts/paper_plots.py
$HOME/miniforge3/envs/lotus2/bin/python ../figures/scripts/paper_diagrams.py
# supplement figures: presentation-only redraws from the frozen figures/data files (write only report/figures/supp_*)
for s in supp_redraw_train supp_redraw_claims supp_redraw_gallery; do
  $HOME/miniforge3/envs/lotus2/bin/python ../figures/scripts/$s.py > /dev/null
done
# post-test (validation-only) figures: plot() only, from figures/data/PT0*
for s in PT01_sampling_budgets PT02_ddpm_gallery PT03_new_models; do
  $HOME/miniforge3/envs/lotus2/bin/python ../figures/scripts/$s.py --plot > /dev/null
done
python3 make_supp_tables.py
$TECTONIC --keep-logs main.tex
$TECTONIC --keep-logs supplementary.tex
cp main.pdf ECE661_Final_Report.pdf
cp supplementary.pdf ECE661_Supplementary.pdf
grep -E "Overfull|Undefined|undefined" main.log supplementary.log || echo "no overfull boxes / undefined references"
echo "references start on page: $(for p in $(seq 1 12); do pdftotext -f $p -l $p main.pdf - 2>/dev/null | grep '^References' >/dev/null && { echo $p; break; }; done)"
