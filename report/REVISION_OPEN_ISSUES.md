# Unresolved issues requiring human review (revision of 2026-11-16)

Ordered by impact on course compliance. Items in `OPEN_ISSUES.md` (2026-11-15) still apply unless noted.

1. **The Optional Requirement was not completed.**
   - The proposal chose temporal multi-frame conditioning; no temporal model was trained.
   - The course rule quoted in the revision brief requires a three-person team to complete at least one Optional Requirement.
   - The strongest completed exploration is the three-seed diffusion-vs-regression study (Claim C: boundary error + sampling uncertainty). The report presents it as the main exploration beyond the Basic Requirements and does **not** claim that it replaces the Optional Requirement.
   - **Decision needed:** whether to (a) accept the gap as reported, (b) seek course approval for the substitution (you have decided not to contact the TA from this workspace), or (c) run the temporal experiment. Option (c) would need new training, which this revision was not allowed to do.
   - **Resolved 2026-11-19 (post-test, validation only, option c):** an input-aligned K=3 temporal model was trained for the full 30 000 steps (one training seed) and lowers validation DDIM-1 OR-CD vs. the frozen single-frame Tiny-S s1 by 0.013 [0.010, 0.017] m (OR-F +0.021); TPU latency 15.3 ms + 543 ms host alignment. Supp. §K.3, Table S15; `REQUIREMENTS_COVERAGE_FINAL.md` §3.
2. **Basic Requirements that remain partial.** None of these can be closed by writing:
   - ε-prediction comparison: not trained.
   - Noise-schedule comparison: only cosine trained.
   - DDPM: never run on a trained model, so there are no DDPM grids (D2a).
   - DDIM-50 quality: not evaluated.
   - The observed-region change to the target/evaluation (1.2, 1.13, D2c) has no recorded course approval.
   - The report states all of this in §6 and §8.
3. **Poster template missing.** No poster source or PDF was produced. `POSTER_CONTENT_PLAN.md` is ready to be placed into the official template.
4. **Written-report requirements unverified.**
   - Page limit, template, citation style and deadline are not in the repository.
   - The brief names only the poster as mandatory.
   - The revised report is 23 pages, about 17 of main text; check whether a written report is required at all and in what format.
5. **Author names** are still placeholders.
6. **New since the last draft, please check:**
   - **F30 sample grid** (validation, saved outputs, no inference). The radar panel assumes that radar azimuth bin 0 = −78.3°, the same convention as the LiDAR columns. The preprocessing projects both with one azimuth span. A quick check correlated the strongest-return range per azimuth with the nearest LiDAR range: on 4 of the 8 gallery frames it favours this orientation (r 0.20–0.66 vs ≤ −0.15 flipped), 1 frame favours the flipped one, and 3 are ambiguous. The orientation is plausible but not proven. It affects only the radar panel's visual alignment, not any metric.
     **Resolved 2026-11-16 (post-test, validation only):** the pose-warp check for temporal conditioning (`radar_ldm/tests/test_temporal.py`, real-data alignment test) settles the sign independently. With radar azimuth sign +1 (bin 0 = −78.3°, as above), warping the previous radar frame into the current one raised the frame-to-frame correlation from 0.613 to 0.662 and improved 79 % of 24 turning pairs; the opposite sign gave 0.513. The F30, F29 and paper figures therefore use the correct orientation.
   - **`radar_ldm/README.md`** (Basic Deliverable 3). Commands are taken from the launch scripts; `claim_c_cpu.py` arguments refer to `run_final_test_cpu.sh` instead of being copied.
   - **`report/build.sh`** now takes the source file as an argument (`./build.sh FINAL_REPORT_REVISED.md`); the default is unchanged.
7. **Correction to an earlier statement.** On validation, the DDIM step diagnostic shows HD95 *improving* slightly at 2–5 steps (−0.055 [−0.101, −0.027] at DDIM-2), even though the other metrics degrade. The earlier draft said quality falls "monotonically"; the revision qualifies this. That diagnostic also used τ = 0.5, not τ*.
8. **The original report is preserved unchanged** (`ECE661_final_report.md/.tex/.pdf`). Decide which version to submit, and delete or archive the other.
