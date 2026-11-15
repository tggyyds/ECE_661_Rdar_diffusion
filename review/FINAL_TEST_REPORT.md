# Final test report (one-time test run, 2026-11-15)

*Single pre-specified run on the locked test split under review/FINAL_TEST_PROTOCOL.md. Every checkpoint, sampler, threshold, metric, statistic and decision rule was frozen on validation before test access (review/FINAL_TEST_FREEZE.json, sha256 `9f27af83…`). Nothing was selected, tuned or re-run on test. Validation numbers are unchanged and given for reference only.*

## 1. Execution record
- **Approval and lock:**
  - The user wrote "Go: Option T" on 2026-11-15.
  - TEST_LOCK.json was written by `write_test_lock.py` and committed in 3883eef, before any test frame was staged.
  - It binds the approval to freeze sha256 `9f27af83601a02af…`.
- **Pre-flight (local, before any request):**
  - freeze verify: 40 files OK, plus Tiny-L, which is only in the bucket;
  - the lock is approved and bound to the freeze;
  - the code archive was built from 3883eef, 52 files checksummed.
  - One earlier launch was refused by the clean-tree check, because I had placed the run log inside the repo. No request was made then; the log was moved out of the repo and the run relaunched.
- **TPU session `3359ec800089adc6`** (flex v6e-1, europe-west4-a, first zone, first attempt):

  | Event | Time (UTC) |
  |---|---|
  | Requested | 20:01:19 |
  | SSH ready | 20:05:19 |
  | Staging done | 20:10:46 |
  | `FT_DONE` | 21:37:27 |
  | Stopped explicitly; `ended_at` | 21:41:51 |

  **1.63 h, $2.205** (quote $6.75).
- **VM integrity checks:**
  - lock and code checksums verified;
  - SD2 sha256 OK;
  - all 7 checkpoints matched the freeze before use, including Tiny-L (`3a314b3c…`).
- **VM runs:** 16 of 16 exited with code 0, none failed or skipped.
  - 8 evaluations: Regression-S s0–2, Tiny-S s0–2 (DDIM-1 and DDIM-5), Tiny-L s0 (DDIM-1 and DDIM-5), SD2.
  - 8 control runs: zero and shuffled radar on the pre-registered 960-frame subset.
  - Outputs are in `results/final_test/{eval,controls,session}` and in the bucket under `final_test/`.
  - The Tiny-L checkpoint was fetched and sha-verified to `results/ckpt_local/runs/j8_tinyl_x0cos_s0/`, for CPU reproduction only.
- **Local CPU part** (21:42–23:12), all exit code 0:
  - 9 Claim C runs: Regression-S, Tiny-S DDIM-5, and Tiny-S DDIM-1 with K = 8, each × 3 seeds;
  - B0 with the frozen detector (α 0.08, r_min 0.5, azimuth peak);
  - one-pass analysis: F25T, F26T, F27T, F28T.
- **No test output was opened before every run had finished.** `results/failures.csv` has no entry for this run.
- **Frames:** the 8 test sequences have 7,882 frames before duplicate exclusion and **7,368** after it. Exclusion uses the same rule as validation, `data.py`.
- **One presentation fix after the analysis:** the F27T y-axis label read "held-out validation", hard-coded in the plot. It was made split-aware and only the plot step was re-run. The F27T data files are byte-identical before and after. As a consequence, `test_freeze.py verify` now reports one intended hash difference: `figures/scripts/F27_final_validation_pareto.py`. The freeze file is left unchanged, as the record of what ran.

## 2. Main results (test, each model at its frozen τ* = 0.70)
OR = observed-region metrics (DATA_PROTOCOL §5). Three-seed models show the mean over seeds, with the seed range for Chamfer. Tiny-L and SD2 have one seed. 95 % CIs (sequence bootstrap) are in figures/data/F27T_final_table.csv.

| Model | OR-CD (m) ↓ | OR-F@0.25 ↑ | OR-HD95 (m) ↓ | Range MAE (m) ↓ | UPF | Unmasked CD (m) | Validation OR-CD |
|---|---|---|---|---|---|---|---|
| B0 CFAR (classical) | 0.999 | 0.206 | 2.69 | — | 0.51 | 1.34 | 0.694 |
| Regression-S (3 seeds) | 0.297 (0.293–0.301) | 0.669 | 1.230 | 0.675 | 0.32 (0.29–0.38) | 1.06 | 0.233 |
| **Tiny-S DDIM-1** (3 seeds, deployed) | 0.299 (0.297–0.302) | 0.673 | 1.234 | 0.614 | 0.275 | 1.08 | 0.227 |
| Tiny-S DDIM-5 (3 seeds) | 0.314 (0.308–0.326) | 0.651 | 1.288 | 0.746 | 0.29 | 1.05 | 0.233 |
| Tiny-L DDIM-1 (1 seed) | **0.284** | 0.692 | **1.184** | 0.597 | 0.28 | 1.06 | 0.210 |
| Tiny-L DDIM-5 (1 seed) | 0.293 | 0.685 | 1.233 | 0.698 | 0.30 | 1.02 | 0.208 |
| SD2-Radar-Large (1 seed) | 0.289 | **0.695** | 1.256 | **0.574** | **0.17** | **0.30** | 0.226 |

- **Test is harder than validation for every model:**
  - OR-Chamfer is 0.06–0.07 m higher for the learned models and 0.31 m higher for B0.
  - The test split contains 3 longboard sequences; validation contains none (DATA_PROTOCOL).
  - Model ordering is largely preserved.
- **All learned models** reconstruct observed geometry far better than B0 (0.28–0.31 m vs 1.00 m Chamfer).
- **Sampling steps:** DDIM-5 is again worse than DDIM-1 for both Tiny-S and Tiny-L.
- **Radar use** (controls, 960 frames, frozen τ):
  - with zero radar, OR-CD rises to 1.02–4.15 m;
  - with radar shuffled from another sequence, to 1.32–1.38 m;
  - with the correct radar it is 0.28–0.30 m.
  - Every model and seed depends on the radar input.
- **Efficiency** was not re-measured on test, because latency does not depend on the split. Validation-run measurements apply (FINAL_VALIDATION_SUMMARY §2):
  - TPU v6e-1, batch 1: Tiny-S 14.9 ms, Regression-S 14.1 ms, Tiny-L 14.7 ms, SD2 58.6 ms.
  - On the test Pareto plot (F27T), Regression-S and Tiny-L DDIM-1 are on the latency front.
  - Tiny-S DDIM-1 is 0.0015 m worse than Regression-S at a 0.8 ms higher latency; differences below 1 ms are not meaningful at batch 1.

## 3. Criterion A (pre-registered; rule frozen before test access, protocol §5) — **met on test**
Each clause is met only if its 95 % CI lies entirely on the passing side. The CIs use a two-stage bootstrap over sequences and Tiny-S seeds; source: figures/data/F28T_criterion_a.csv.

| Clause | Quantity | Test estimate [95 % CI] | Threshold | Verdict | Validation |
|---|---|---|---|---|---|
| A1 | OR-CD ratio Tiny-S DDIM-1 / SD2 | 1.033 [0.992, 1.061] | ≤ 1.15 | met | 1.006 [0.968, 1.041] |
| A1 | OR-F difference Tiny-S − SD2 | −0.022 [−0.039, −0.005] | ≥ −0.05 | met | −0.016 [−0.030, −0.005] |
| A2 | Compute ratio SD2 / Tiny-S (calculated GMAC) | 9.1× | ≥ 5× | met | same |
| A2 | Parameter ratio SD2 / Tiny-S | 281× | ≥ 100× | met | same |
| A3 | Chamfer improvement Tiny-L over Tiny-S | 5.0 % [3.3, 6.7] | < 10 % | met | 7.7 % [5.4, 9.5] |

Per seed: the A1 ratio is 1.027 / 1.029 / 1.043, and the A3 improvement is 4.5 / 4.6 / 5.9 %.

**Qualifications, unchanged from validation:**
- Tiny-L was trained with one seed, so its own seed variation is not in the A3 interval.
- Tiny-L itself is 34× smaller than SD2. It fails the 100× parameter requirement, so it is not "lightweight" under A2.
- The criterion is passed by Tiny-S matching SD2 within the margins at 281× fewer parameters, not by Tiny-L's accuracy.
- Tiny-M was never trained.
- On test, Tiny-S is somewhat further from SD2 than on validation (ratio 1.033 vs 1.006), but well inside the 1.15 margin.

## 4. Claim C (diffusion vs deterministic regression; frozen addendum 4ff4b46) — **Supported on test**
Tiny-S DDIM-1 minus Regression-S on identical frames, pooled over 3 seeds per model. The CIs use a two-stage bootstrap over sequences and seeds; source: figures/data/F26T_verdict.json and F26T_tests.csv.

| Test | Pooled difference [95 % CI] | p (two-sided) | Result | Validation |
|---|---|---|---|---|
| OR-Chamfer (τ*) | +0.0015 [−0.0085, +0.0155] m | 0.83 | no established difference | −0.0054 [−0.0118, +0.0005], p 0.073 |
| OR-HD95 (τ*) | +0.003 [−0.034, +0.046] m | 0.87 | no established difference | n.s. |
| Boundary-region range MAE (δ 0.5 m) | **−0.060 [−0.085, −0.034] m** | 0.0005 | Tiny-S better | −0.055 [−0.091, −0.023] |
| Uncertainty: Spearman ρ (spread vs error) | **0.425 [0.385, 0.457]** | 0.0005 (one-sided) | informative | 0.429 [0.406, 0.455] |
| Uncertainty: AUSE ratio (vs random) | **0.489 [0.446, 0.537]**, upper bound < 0.8 | 0.0005 | informative | 0.462 [0.432, 0.496] |

- **Multiplicity:**
  - Holm over the 3 geometry tests rejects only the boundary test (adjusted p 0.0015).
  - Holm-4 and Bonferroni-4 over the four success criteria reject the boundary and uncertainty tests (adjusted p 0.002 each).
  - The verdict **Supported** holds under every correction.
- **Consistency:**
  - The boundary advantage holds in each seed (−0.058, −0.064, −0.057 m) and in **all 24 sequence-seed pairs**. It also holds at δ 0.25 m and 1 m (sensitivity analyses).
  - The uncertainty ranking is informative in every sequence and seed: per-pair ρ 0.30–0.50, worst AUSE ratio 0.64.
  - Invalid frames for the uncertainty metrics: 3 of 22,104 frame-seed pairs (0.01 %). Imputing them leaves the result unchanged.
- **Not boundary-specific:**
  - The relative boundary gain (7.1–7.8 %) is no larger than Tiny-S's whole-image range-MAE gain (8.1–10.4 %; pooled 0.675 → 0.614 m, 9 %).
  - As on validation, we attribute it to generally better range prediction and do **not** claim a boundary-specific benefit.
- **Uncertainty is error ranking only.** The sampling spread ranks errors; its calibration in metres was not evaluated.
- **DDIM-5 reverses the boundary result:** pooled +0.081 [+0.046, +0.130] m, worse than Regression-S.
- **Seed 0 HD95:** individually, Tiny-S s0 has a higher HD95 than Regression-S s0 (+0.018 [+0.004, +0.037] m, p 0.003). Seeds 1 and 2 and the pooled estimate are not significant.
- **Disclosed definitions:** the boundary and uncertainty definitions were fixed after the seed-0 validation Chamfer/HD95 results and before any boundary or uncertainty result. The test confirms them under unchanged definitions and thresholds.

## 5. Limitations specific to the test results
- **Observed-region protocol only.** Our models put 27–38 % of their points in directions the LiDAR never observed (UPF), against 17 % for SD2. Under the original unmasked protocol, SD2 is far better: Chamfer 0.30 m vs 1.02–1.12 m. Regression-S s1 has an unusually high UPF on test (0.38, vs 0.29 for s0 and s2).
- **τ at the grid edge.** τ* = 0.70, the upper edge of the pre-registered grid, was frozen from validation and applied unchanged.
- **Few independent units:** 8 test sequences, 3 seeds (1 for Tiny-L and SD2). Non-significant differences are not evidence of equivalence.
- **Seed-0 optimizer path:** Tiny-S s0 was trained with the non-capturable AdamW path (float rounding only). This is unchanged and disclosed as for validation.
- **Distribution shift:** test contains longboard sequences that validation lacks. All absolute errors are higher on test. Relative conclusions are stable, but the A1 margin narrowed (ratio 1.006 → 1.033).
- **Backend:** all test evaluations ran on TPU, like the validation evaluations, but without the latent cache. The cache is not used by the metrics; with and without it, CPU results agree to 4e-5 (protocol §11).

## 6. Cost and reproducibility
- **Session:** $2.205 (1.63 h). The confirmed ledger total is now **$39.78** (was $37.58).
  - The broker quoted a group balance of $94.37 after the $6.75 reservation, so the balance before was $101.12.
  - After the actual cost, the balance is about **$98.9**. This is an estimate until broker verification.
- **Inputs:** checkpoints are the frozen ones (FINAL_TEST_FREEZE.json); code at 3883eef; lock in TEST_LOCK.json.
- **Outputs:**
  - per-frame CSVs: `results/final_test/{eval,controls,claim_c,b0}`;
  - figure data: `figures/data/F2[5-8]T_*`;
  - figures: `figures/out/F2[5-8]T_*`;
  - analysis report: `figures/final_test_analysis_report.json`;
  - session logs: `results/final_test/session/`, plus the bucket copy under `final_test/`.
- **Claim C prediction shards** (6.8 GB) are kept locally under `results/final_test/claim_c_preds/` and git-ignored.
- **Re-running the analysis** reads only the committed per-frame outputs: `ECE661_SPLIT=test python figures/run_final_test_analysis.py`.
- **One access only.** The test split has now been used once. It will not be used for any further selection, tuning or model change.
