# Final report (ECE 661, Project 7) — draft of 2026-11-15

| File | What it is |
|---|---|
| `ECE661_final_report.md` | **Source**, written in pandoc Markdown with `[@key]` citations. Edit this file. |
| `references.bib` | Bibliography. Every entry was checked against DOI, publisher, arXiv or proceedings pages on 2026-11-15. |
| `ECE661_final_report.tex` | Editable LaTeX, generated from the source by `build.sh`. It is standalone; natbib and `unsrtnat`. |
| `ECE661_final_report.pdf` | PDF built with tectonic (XeLaTeX). |
| `ECE661_final_report_rendered.md` | GitHub Markdown with resolved citations and PNG figures, for reading in a browser. Citations use author–date style here (no CSL file offline); the PDF uses numeric citations. |
| `FIGURE_TABLE_MANIFEST.md` | For every figure and table: its source, its kind (measured / calculated / conceptual) and its split. |
| `PROPOSAL_COVERAGE_CHECKLIST.md` | Which proposal items were completed, modified, done in part, or not executed. |
| `OPEN_ISSUES.md` | Unverified course requirements, document inconsistencies, and citation and figure issues. |
| `build.sh`, `latex_header.tex` | Build pipeline. |

**Build.** Run `bash report/build.sh`. It needs the conda env `report` (pandoc 3 + tectonic, created 2026-11-15). It reads the figures from `../figures/out/`.

**Scope.**
- No new experiment, inference or test access was used.
- Two figures were added for the report:
  - F01, a schematic;
  - F29/F29A, a validation gallery from saved outputs.
- Every number comes from committed result files (see the manifest).
