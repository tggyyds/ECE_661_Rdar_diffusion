# Report format audit: NeurIPS 2026 template, 6-page course limit

**Template.** The official `Formatting_Instructions_For_NeurIPS_2026.zip`, downloaded 2026-11-16 from `media.neurips.cc`.
- It contains `neurips_2026.sty` (2026-01-29), `neurips_2026.tex` and `checklist.tex`.
- `report/neurips_2026.sty` is the unmodified file: SHA-256 `c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a`, identical to the zip copy (zip SHA-256 `82473931…d9817d9`).

**Build.** `report/build_neurips.sh` runs:
1. the paper-width figures (`figures/scripts/paper_figures.py`, frozen data only);
2. the supplement tables (`make_supp_tables.py`, frozen and post-test CSVs only);
3. tectonic (XeTeX) on `main.tex` and `supplementary.tex`.

Outputs: `ECE661_Final_Report.pdf` and `ECE661_Supplementary.pdf`.

| # | Check | Result |
|---|---|---|
| 1 | Main PDF page count; page on which references begin | 8 pages in total; **References begin on page 6**, below the Conclusion. All substantive content (abstract, text, 3 figures, 2 tables, conclusion) ends on page 6 |
| 2 | ≤ 6 pages of main content | **yes**. No appendix in the main PDF |
| 3 | LaTeX compilation errors | none (main and supplement) |
| 4 | Undefined citations or references | none: tectonic log has no undefined warnings; the PDF text contains no "??" |
| 5 | Overfull boxes / clipped content | **0 overfull boxes** in both documents. One underfull vbox (page-break badness) in main, harmless |
| 6 | Embedded fonts; readable figures | all fonts embedded (`pdffonts`: emb = yes for every font). Main figures are re-drawn at the 5.5 in text width with ≥ 6.3 pt text (pipeline 6.6 pt, Pareto 7.5 pt, Claim C 6.8–7.5 pt). Supplement figures are the registered 7 in figures scaled to 5.5 in (≈ 5–6 pt text; legible but small; enlarged versions are possible from the same data) |
| 7 | Title / author information | title as in the paper; authors are **placeholders "[Author 1], [Author 2], [Author 3]"** (no real names in any project file); PDF metadata set |
| 8 | Numerical consistency | every frozen headline number required by the brief was found verbatim in the PDF text (automated check: 18/18). Supplement tables are generated from the frozen CSVs, not typed by hand |
| 9 | Figure/table references resolve | yes (`\ref`, no "??") |
| 10 | Separate PDFs | yes: `ECE661_Final_Report.pdf` (8 pages incl. references) and `ECE661_Supplementary.pdf` (12 pages) |

**Template options and restrictions.**
- **`preprint` option used.** It is author-visible, with the footer "Preprint.", no line numbers and no "Submitted to NeurIPS". Neither the `final` option nor any track option is used, so there is no implication of acceptance.
- **Style and fonts unchanged.** The `.sty` file is unmodified. There is no font-size, margin or spacing change in the body text.
- **Tables.**
  - The two main-text tables use `\small` with `\tabcolsep` 4 pt; this is common NeurIPS practice and does not change the body text.
  - They use `booktabs` with no vertical rules.
- **natbib** with numeric citations (`\PassOptionsToPackage{numbers,sort&compress}{natbib}`, as the template allows) and `unsrtnat`.

**Not included.** The NeurIPS paper checklist (`checklist.tex`) is required for conference submissions, not by the course; it is omitted. Add it if the course template expects it.

**Remaining items for the authors.**
- Real author names.
- Confirm that the course "Paper Template" is exactly the public NeurIPS 2026 style (the brief says "based on NeurIPS 2026").
- Decide whether main figures 2–3 (paper-width redraws of F27T/F26T data) or the registered figures should be used.
