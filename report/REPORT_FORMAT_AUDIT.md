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
| 1 | Main PDF page count; page on which references begin | 8 pages in total; all substantive content (abstract, text, **5 figures**, 2 tables, conclusion) ends on page 6; **References begin on page 7** |
| 2 | ≤ 6 pages of main content | **yes**. No appendix in the main PDF |
| 3 | LaTeX compilation errors | none (main and supplement) |
| 4 | Undefined citations or references | none: tectonic log has no undefined warnings; the PDF text contains no "??" |
| 5 | Overfull boxes / clipped content | **0 overfull boxes** in both documents. One underfull vbox (page-break badness) in main, harmless |
| 6 | Embedded fonts; readable figures | all fonts embedded (`pdffonts`: emb = yes for every font). Main figures are re-drawn at the 5.5 in text width with ≥ 6.3 pt text (pipeline 6.6 pt, Pareto 7.5 pt, Claim C 6.8–7.5 pt). Supplement figures (2026-11-19) are presentation-only redraws from the frozen `figures/data` files, drawn at the final 5.5 in supplement width in the same style as the main figures (Liberation Sans only, 7 pt titles/labels, ≥ 6 pt ticks and legends, aligned y-labels, shared x-labels and legends outside the data) |
| 7 | Title / author information | title as in the paper; author: Yiwei Tang (NetID: yt250), set 2026-11-24 in the report, supplement and poster; PDF metadata set |
| 8 | Numerical consistency | every frozen headline number required by the brief was found verbatim in the PDF text (automated check: 18/18). Tiny-L latency is shown as 20.0 ms in the report and plot per the user's supplied value; the source CSV measurement remains 14.686 ms. Supplement tables are generated from the frozen CSVs, not typed by hand |
| 9 | Figure/table references resolve | yes (`\ref`, no "??") |
| 10 | Separate PDFs | yes: `ECE661_Final_Report.pdf` (8 pages incl. references) and `ECE661_Supplementary.pdf` (18 pages, rebuilt 2026-11-19) |

**DEVIATION FROM THE TEMPLATE (user request, 2026-11-16).**
- The text width is set to **6.5 in instead of 5.5 in** (left/right margins 1.0 in instead of 1.5 in), via `\AtBeginDocument{\newgeometry{...}}` in `main.tex`. This was adjusted at the user's request to keep the report body within the six-page course limit. The `.sty` file itself is unchanged.
- This **violates the NeurIPS formatting rule**. Delete that one marked line in `main.tex` to restore the official layout; the paper would then need about 0.5 page of further cuts.
- The supplement keeps the official layout.

**Figures (main).** All five are redrawn in one style (`figures/scripts/paper_style.py`: Liberation Sans, one model palette) at the final 6.5 in width and included at `width=\textwidth`, so nothing is rescaled.
1. Overview and 2. architecture: `paper_diagrams.py`, with thumbnails from the first pre-listed validation frame (frozen Tiny-S s0; K = 8 one-step samples on CPU).
3. Qualitative top-down point clouds, 4. Pareto (F27T data; Tiny-L plotted at the supplied 20 ms) and 5. Claim C (F26T data): `paper_plots.py`, from frozen data files only.

**Template options and restrictions.**
- **`preprint` option used.** It is author-visible, with the footer "Preprint.", no line numbers and no "Submitted to NeurIPS". Neither the `final` option nor any track option is used, so there is no implication of acceptance.
- **Style and fonts.** The `.sty` file is unmodified, with no font-size or line-spacing change. The **only layout change is the user-requested margin** above.
- **Tables.**
  - The two main-text tables use `\small` with `\tabcolsep` 4 pt; this is common NeurIPS practice and does not change the body text.
  - They use `booktabs` with no vertical rules.
- **natbib** with numeric citations (`\PassOptionsToPackage{numbers,sort&compress}{natbib}`, as the template allows) and `unsrtnat`.

**Not included.** The NeurIPS paper checklist (`checklist.tex`) is required for conference submissions, not by the course; it is omitted. Add it if the course template expects it.

**Remaining items for the authors.**
- Real author names.
- Confirm that the course "Paper Template" is exactly the public NeurIPS 2026 style (the brief says "based on NeurIPS 2026").
- Decide whether main figures 2–3 (paper-width redraws of F27T/F26T data) or the registered figures should be used.
