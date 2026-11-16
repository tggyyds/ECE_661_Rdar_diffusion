# Open writing, citation and consistency issues (for review)

Status: 2026-11-15, first full draft. None of these needs new experiments, test access or TPU time.

## A. Course requirements: not documented in the repository (check Canvas or the course page)
1. **Deadline.**
   - The only record is "2026-12-03 (report deadline per user)" in review/EXECUTION_PLAN.md.
   - The same document marks the course deadline as UNVERIFIED.
2. **Page limit.**
   - "6 pages excl. references" appears in EXECUTION_PLAN §6 and FIGURE_PLAN, but only as an *assumption* marked UNVERIFIED.
   - The draft runs to about 16 pages of main text (single column, 10 pt) plus references and about 6 pages of appendix.
   - **If 6 pages is real, the draft must be cut by about 60 %.** Suggested order:
     - shorten §2 and §3.2–3.3;
     - move §4.6–4.8 and §5.5–5.6 to the appendix;
     - keep Tables 2, 4 and 6 and Figures 1–4.
3. **Template, format and citation style.**
   - None is documented (REVIEW.md lists them as unknown).
   - The draft uses a neutral single-column article with numeric natbib citations (`unsrtnat`).
   - The Markdown source can be re-targeted to a course template by changing `build.sh`.
4. **Mandatory sections.**
   - None are documented.
   - The draft follows the structure in the writing request: Abstract … Conclusion, References.
   - The proposal's "Basic deliverables" (1)–(3) are covered or flagged in PROPOSAL_COVERAGE_CHECKLIST.md.
5. **Author names.** Placeholder "[Group member names]", following the proposal's own "[Name 1], [Name 2], [Name 3]".

## B. Inconsistencies found in existing project documents (the report uses the verified value)
1. **Latency repetitions.**
   - FINAL_VALIDATION_SUMMARY §2 says "10 warm-up + 100 timed runs".
   - `bench_latency.py` and `results/c3/session/latency_fixed.json` show 5 warm-up calls (1 + 4), then 50 timed calls at batch 1, 20 at batch 32, and 10 for SD2 batch 32 and for DDIM-50.
   - The report states the latter. FINAL_VALIDATION_SUMMARY was not edited, to preserve it.
2. **"DDIM-2, 10 and 50 latencies were never measured"** (FINAL_VALIDATION_SUMMARY §2).
   - They *were* measured, validly, in C3: 22.8 / 90.8 / 430 ms (GATE_C_REPORT B6.2, `latency_fixed.json`).
   - The report gives them as measured. DDPM-1000 latency was indeed never measured.
3. **Two bootstrap analyses of the same pooled difference give slightly different CIs.** This is because they draw independent bootstrap streams.
   - Test OR-CD: F26T gives [−0.0085, +0.0155] and F25T gives [−0.0090, +0.0147].
   - Validation OR-CD: [−0.0118, +0.0005] vs [−0.0119, +0.0004].
   - The report quotes F26T for OR-CD and HD95 (the Claim C analysis) and F25T for range MAE and UPF. Consider stating this in a footnote.
4. **Tiny-L learning rate.**
   - REVISED_RESEARCH_PLAN §3 planned 1e-4 for Tiny-L.
   - The run metadata shows 2e-4, the same as the other models.
   - This was not recorded as a deviation in earlier reports. The report now states it in §4.4.
5. **Freeze file count.** FINAL_VALIDATION_SUMMARY §5 and the protocol text mention 32 or 37 files from earlier freeze builds; the final freeze has 40. The report uses 40.

6. **`figures/regenerate_all.py` rewrites `review/FIGURE_REGISTRY.csv` from its own script list.**
   - Running it would drop the hand-registered rows F25T–F28T and F29A, as happened once while the report was being prepared; the registry was restored from a copy.
   - Re-add those rows after any future run, or teach the harness about split-mode and multi-output figures. The test figures themselves are produced by `run_final_test_analysis.py`, not by this harness.
7. **The validation-package documents keep their pre-test wording on purpose.** For example, FINAL_VALIDATION_SUMMARY.md still says "test split locked"; these documents record the state at freeze time.
   - PROJECT_STATUS.md and the FINAL_TEST_PROTOCOL.md header were updated to say that the test was executed.
   - FINAL_TEST_PROTOCOL.md is not part of the freeze file, so editing it does not affect freeze verification.
## C. Citation issues
1. **SD2 model card.** `huggingface.co/stabilityai/stable-diffusion-2-base` currently returns HTTP 401. The bib entry cites the URL together with an archived Wayback copy from 2025-11-04.
2. **Page-number convention.**
   - LDM, ControlNet and Lin et al. use CVF open-access pages, which differ from IEEE Xplore's.
   - PSGN uses IEEE pages, because CVF gives none.
   - Pick one convention if the course prescribes a style.
3. **Entries without page numbers.**
   - Vaswani et al.: the official NeurIPS BibTeX has none.
   - FiLM: AAAI registers none.
   - ICLR papers: not paginated.
4. **RaLD year.** AAAI-26 (vol. 40) is cited as 2026; the authors' GitHub BibTeX says 2025.
5. **R³D** is cited as an arXiv preprint (2601.06465) with no venue.
6. **R2LDM** is a 4-D radar super-resolution method, not radar-to-LiDAR; the draft is worded accordingly.
7. **Unverified sensor and preprocessing claims.**
   - The prior-project heatmap is described as "angle-resampled log power in [0, 1], Doppler in [−1, 1]". The source is the project documents (REVISED_RESEARCH_PLAN §3, B0_REPORT); the preprocessing code in the old repository was not re-audited for this report.
   - The LiDAR model name is not given, because it is not in the calibration files (FOV_AUDIT: "consistent with an OS1-64").
8. **Field & Welsh (2007)** is cited for the cluster bootstrap. The two-stage sequence × seed scheme itself is the project's own design (CLAIM_C_PROTOCOL_ADDENDUM §3), not taken from that paper.

## D. Figures and qualitative results
1. **Qualitative test figures were not produced on purpose.** Rendering them would require reading test labels again. Figure 5 / C3 uses the 8 validation frames whose outputs were saved during the frozen validation evaluations; the list was fixed before results existed.
2. **No point-cloud (3-D) renderings, no radar-input panel and no DDPM grids** (proposal deliverable 2a/2b). Possible without new inference:
   - 3-D point-cloud views and a radar-heatmap panel for the same validation gallery frames;
   - a DDIM-5 gallery row from the existing `gallery_ddim5_correct.npz`.
   DDPM grids are impossible without running DDPM.
3. **Figure 4 (F26T)** has small fonts at full page width; consider an enlarged or split version.
4. **F27T label fix.** The y-axis label changed after the test; this is documented in report Appendix D, in FINAL_TEST_REPORT §1, and by the one intended mismatch in `test_freeze.py verify`.

## E. Content decisions for the reviewer
1. **Length and emphasis.** The validation tables are in Appendix B, so test numbers lead. Should validation be shown side by side in the main text instead?
2. **Wording of the lightweight result.** The abstract and conclusion say "within the pre-registered margin", not "matches". Tiny-S is significantly worse on OR-F (−0.022, inside the −0.05 margin).
3. **The "why more steps hurt" explanation (§5.5, §6) is a hypothesis**, labelled as untested.
4. **Budget sentence (Appendix D).** It states the total TPU spend ($39.78, measured). The group balance (≈ $98.9) is an estimate and is deliberately left out of the report.
5. **Repository-relative file names** appear in the text (for example `review/FINAL_TEST_FREEZE.json`). Remove them for a course submission if the reader has no repository access.
