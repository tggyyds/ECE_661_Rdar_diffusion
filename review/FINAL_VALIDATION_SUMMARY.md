# Final validation summary (results frozen 2026-11-15)

**Scope:**
- **Validation only.** The test split is locked: no test frame, label, prediction or metric has been read (FINAL_TEST_PROTOCOL.md).
- **Training is finished.** No further training or paid sessions are authorized.
- **Frames:** every number below uses the **same 4664 held-out validation frames** (the full validation split minus the 512 threshold-selection frames; 8 sequences).
- **Thresholds:** each model and seed is scored at its own τ\*, selected on the 512 frames (τ\* = 0.70 for all, at the edge of the grid; see Limitations).
- **Metrics:** observed-region metrics (LiDAR-observed directions within 7.59 m). They are not full-scene 3-D quality (DATA_PROTOCOL §5).
- **Source of the tables:** `figures/data/F27_final_table.csv`, `F27_across_seeds.csv` and `F27_pareto.csv`, built by `figures/scripts/F27_final_validation_pareto.py` from the per-frame evaluation outputs. The build asserts that its numbers equal the published F24/F25 values.

## 1. Quality (held-out validation, τ\*)
95 % CIs come from a sequence-level bootstrap. Bold rows are the 3-seed means (mean ± SD across seeds).

| Model | Seed | OR-CD (m) ↓ | OR-F@0.25 ↑ | OR-IoU ↑ | OR-HD95 (m) ↓ | range MAE (m) ↓ | UPF ↓ |
|---|---|---|---|---|---|---|---|
| B0 CFAR (classical) | – | 0.694 [0.543, 0.960] | 0.306 [0.193, 0.397] | 0.042 | 2.077 | n/a (sparse) | 0.459 |
| Regression-S | 0 | 0.2334 | 0.7259 | 0.9108 | 0.914 | 0.530 | 0.287 |
| Regression-S | 1 | 0.2338 | 0.7218 | 0.9114 | 0.903 | 0.537 | 0.302 |
| Regression-S | 2 | 0.2309 | 0.7266 | 0.9131 | 0.889 | 0.531 | 0.278 |
| **Regression-S** | **mean** | **0.2327 ± 0.0015** | **0.7248 ± 0.0026** | **0.9118** | **0.902 ± 0.012** | **0.533 ± 0.004** | **0.289 ± 0.012** |
| Tiny-S DDIM-1 (deployed) | 0 | 0.2309 | 0.7336 | 0.9174 | 0.913 | 0.488 | 0.266 |
| Tiny-S DDIM-1 | 1 | 0.2276 | 0.7353 | 0.9192 | 0.900 | 0.481 | 0.266 |
| Tiny-S DDIM-1 | 2 | 0.2235 | 0.7399 | 0.9199 | 0.884 | 0.475 | 0.267 |
| **Tiny-S DDIM-1** | **mean** | **0.2273 ± 0.0037** | **0.7363 ± 0.0033** | **0.9188** | **0.899 ± 0.014** | **0.481 ± 0.006** | **0.266 ± 0.0004** |
| **Tiny-S DDIM-5** (secondary) | mean of 3 | 0.2331 ± 0.0090 | 0.7190 ± 0.0139 | 0.9077 | 0.874 ± 0.027 | 0.575 ± 0.020 | 0.271 ± 0.009 |
| Tiny-L DDIM-1 | 0 | 0.2098 [0.157, 0.268] | 0.7643 | 0.9241 | 0.844 | 0.456 | 0.269 |
| Tiny-L DDIM-5 | 0 | 0.2084 | 0.7606 | 0.9146 | 0.805 | 0.522 | 0.270 |
| SD2-Radar-Large (reference, 1 step) | – | 0.2260 [0.173, 0.288] | 0.7521 | 0.8720 | 0.969 | 0.455 | **0.149** |

- **Per-row CIs** for OR-CD are wide (about ±0.06 m), because the 8 sequences differ a lot from each other. Model comparisons therefore use **paired** tests on the same frames (F22, F24, F25, F26), not overlapping CIs.
- **Empty predictions:** the failure rate is **0 for every model and seed**, and for B0. The all-frame and non-failed-frame metrics are identical.

**Paired comparisons (pooled over 3 seeds, Tiny-S DDIM-1 − Regression-S; F25 / F26):**
| Metric | Difference | Reading |
|---|---|---|
| OR-CD | −0.0054 [−0.0119, +0.0004] | no established difference; not equivalence |
| OR-HD95 | −0.003 [−0.038, +0.033] | no established difference |
| OR-F | +0.0115 [+0.006, +0.020] | Tiny-S better |
| OR-IoU | +0.007 [+0.003, +0.012] | Tiny-S better |
| range MAE | −0.051 [−0.081, −0.028] | Tiny-S better |
| UPF | −0.023 [−0.049, −0.012] | Tiny-S better |
| BR-MAE δ 0.5 | −0.055 [−0.091, −0.023] | Tiny-S better |

- **Claim C: Supported on validation** (CLAIM_C_FINAL_VALIDATION_REPORT.md).
- **Tiny-L vs Tiny-S s0 (DDIM-1):** OR-CD ratio 0.909 [0.898, 0.920]. Against the 3-seed Tiny-S mean, the improvement is 7.7 % [5.4, 9.5 %] (F28).
- **Tiny-L vs SD2:** OR-CD ratio 0.928 [0.900, 0.953], ΔOR-F +0.012 [+0.004, +0.023].
- **Tiny-S s0 vs SD2:** OR-CD ratio 1.022 [0.985, 1.055], ΔOR-F −0.019 [−0.035, −0.005].

**Controls (512 selection frames, τ 0.5).** Every radar-conditioned model, in every seed, meets the proposal criterion that radar Chamfer is ≤ 0.5 × zero-radar and ≤ 0.5 × shuffled-radar. The weakest case is Tiny-S s1 with zero radar: 0.88 m vs ≈ 0.22 m, a ratio of 0.25.

| Model | Zero radar OR-CD (m) | Shuffled radar OR-CD (m) | Correct radar OR-CD (m) |
|---|---|---|---|
| Regression-S s0 / s1 / s2 | 1.56 / 2.23 / 3.71 | 1.20 / 1.18 / 1.21 | ≈ 0.22–0.23 |
| Tiny-S DDIM-1 s0 / s1 / s2 | 3.15 / 0.88 / 1.22 | 1.21 / 1.21 / 1.21 | ≈ 0.22–0.23 |
| Tiny-L | 2.98 | 1.20 | ≈ 0.22–0.23 |
| SD2 | 1.15 | 1.25 | ≈ 0.22–0.23 |

### 1.1 Limitation metrics (always reported next to the OR metrics)
| Model (3-seed mean where available) | UPF | orig_CD (m) | orig_F | orig_HD95 (m) | orig_IoU |
|---|---|---|---|---|---|
| Regression-S | 0.289 | 0.783 | 0.475 | 4.11 | 0.331 |
| Tiny-S DDIM-1 | 0.266 | 0.835 | 0.457 | 4.22 | 0.311 |
| Tiny-L DDIM-1 | 0.269 | 0.806 | 0.484 | 4.31 | 0.323 |
| SD2-Radar-Large | **0.149** | **0.233** | **0.747** | **1.05** | **0.757** |
| B0 CFAR | 0.459 | 1.072 | 0.136 | 3.85 | 0.033 |

- **UPF:** 27–29 % of our models' in-band predicted points fall in directions the LiDAR never observed. That is about twice SD2's 15 %. The OR metrics cannot score these points.
- **Original-protocol (unmasked) metrics:** these count every unobserved pixel as empty. Under them, **SD2-Radar-Large is far better than all our models** (Chamfer 0.23 vs 0.78–0.84 m).
  - SD2 was trained on the original unmasked protocol. Our models were trained with observed-region masking (DATA_PROTOCOL §3), which leaves over-prediction into UNKNOWN regions weakly penalised (DATA_PROTOCOL §6).
  - **Every quality statement in this project is therefore conditional on the observed-region protocol.**

## 2. Efficiency — measured vs calculated (never estimated in a table)
| Model | Params (M) [C] | GMAC / frame [C] | TPU v6e-1 batch-1 latency, median / p95 (ms) [M] | Batch-32 per frame (ms) [M] | Peak device memory (GB) [M] |
|---|---|---|---|---|---|
| Regression-S | 3.29 | 11.05 | 14.1 / 14.3 | 2.05 | 0.43 |
| Tiny-S DDIM-1 | 3.29 | 11.05 | 14.9 / 15.1 | 2.05 | 0.92 |
| Tiny-S DDIM-5 | 3.29 | 12.31 | 47.5 / 47.7 | not measured | 0.92 |
| Tiny-L DDIM-1 | 27.0 | 15.67 | 14.7 / 14.8 | 2.26 | 1.63 |
| Tiny-L DDIM-5 | 27.0 | 35.42 | 47.2 / 47.4 | not measured | 1.63 |
| SD2-Radar-Large | 925.5 | 101.07 | 58.6 / 58.8 | 7.65 | ≤ 5.86 (upper bound: measured after Tiny-S in the same process) |
| B0 CFAR | – | – | **not measured on TPU** (CPU detector) | – | – |

- **[M] = measured; [C] = calculated.** The measurements are fp32, end to end, with compile excluded, 10 warm-up + 100 timed runs, on the C3 / Batch D2 benchmarks whose timed calls verifiably executed.
- **Seeds 1 and 2** have the identical architecture; the seed-0 measurement is reported for them and was not re-measured.
- **Excluded estimates:**
  - The **≈ 8.5 ms per additional DDIM step** is a derived difference ((47.5 − 14.9) / 4), not a measurement of any other budget. DDIM-2, 10 and 50 and DDPM-1000 latencies were never measured and appear nowhere.
  - The J0 / F15 latencies (untrained weights, SD2 timing invalid) are superseded and not used.
- **The pre-registered timing plan said bf16;** every measurement here is fp32 (C3 decision). bf16 was not measured.
- **All models are far below the 200 ms radar period.** Tiny-S DDIM-1 is 3.9× faster than SD2 at batch 1 and 3.7× faster at batch 32.

**Pareto figure (F27, `figures/out/F27_final_validation_pareto.*`):**
- **Front:** Tiny-L DDIM-1 and Tiny-L DDIM-5 are Pareto-optimal for quality vs measured latency and vs GMAC. Tiny-S DDIM-1 is on the GMAC front at the lowest compute; Regression-S is on the latency front at 14.1 ms.
- **Sub-millisecond differences:** Regression-S, Tiny-S DDIM-1 and Tiny-L DDIM-1 all run in 14.1–14.9 ms (batch 1 is dispatch-bound). Their latency-panel ordering is not meaningful.
- **SD2 is dominated in both panels.**

## 3. Pre-registered criteria — status on validation (final status only after test)
| Criterion | Status on validation |
|---|---|
| **A1** Tiny-S quality: OR-CD ≤ 1.15 × SD2 and OR-F ≥ SD2 − 0.05 | **Met** (F28; 3-seed Tiny-S mean, two-stage CI). Ratio 1.006 [0.968, 1.041]; ΔF −0.016 [−0.030, −0.005]. Per seed: ratio 1.022 / 1.007 / 0.988, all CIs ≤ 1.06. |
| **A2** Tiny-S efficiency: ≥ 5× fewer GMAC and ≥ 100× fewer parameters | **Met.** 9.1× fewer GMAC, 281× fewer parameters (calculated). |
| **A3** Tiny-L improves on Tiny-S by < 10 % Chamfer | **Met** (F28): 7.7 % [5.4, 9.5 %] against the 3-seed Tiny-S mean. **Caveats:** (i) Tiny-L has one seed, so its seed variability is not in the CI; Tiny-S's seed SD (1.6 % of Chamfer) suggests the true uncertainty is wider and could reach 10 %. (ii) Against Tiny-S seed 0 alone it is 9.1 % [8.0, 10.2 %], the figure reported earlier as undetermined. |
| **Complete criterion A (A1 ∧ A2 ∧ A3)** | **All three clauses met on validation** under the rule frozen in FINAL_TEST_PROTOCOL §5 (CI entirely on the passing side). The final status is decided on test. **Tiny-L itself fails the ≥ 100× parameter requirement** (34×); it is not a lightweight model under A, and its better quality is not what passes A. A3 asks only whether scaling up helps by less than 10 %. Tiny-M was not trained. |
| **B** Efficient sampling: best DDIM ≤ 5 within 5 % of the best budget incl. DDPM-1000, at ≥ 5× lower latency | **Partially tested.** DDIM 1, 2, 5 and 10 on 512 frames (seed 0): quality worsens monotonically with steps, so DDIM-1 is best. DDIM-50 and DDPM-1000 were never run, so the "within 5 % of the best of all budgets" part is **not tested**. |
| **B′** Few-step diagnostics (noise sensitivity / regression comparison / error correlation) | Partly covered by the Claim C uncertainty arm (K = 8, DDIM-1, all held-out frames). The 1 000-frame subset and the 10× noise probe were not run. |
| **C** Diffusion is useful | **Supported on validation** (3 seeds): BR-MAE and uncertainty-ranking paths; **no** Chamfer or HD95 advantage. |
| Radar vs zero / shuffle ≤ 0.5× | **Met** for every model and seed. |
| Latency < 200 ms | **Met** (≤ 58.6 ms measured). |

## 4. Training and infrastructure facts that qualify the results
- **Seed-0 optimizer path:** Tiny-S seed 0 used a different optimizer implementation path (non-capturable AdamW). Seeds 1–2 and every Regression-S run used `--opt_device_scalars` (Regression-S s0 from its 6.3k resume). The seed effect cannot be separated from this. Tiny-S s0 is the weakest Tiny-S seed.
- **Claim C protocol timing:** the operational definitions were finalised after the seed-0 Chamfer/HD95 results were known (not fully pre-registered).
- **Memory guard:** the E1R/E2 guard baseline was set before host memory had stabilised, so the decline guard was about 32 GB less sensitive (MEMORY_GUARD_AUDIT.md). No run was stopped or altered by it, and the completed runs stand as trained.
- **Spend:** **$37.58** confirmed on our sessions (broker per-session costs, all ended). The group balance is **≈ $102.0, an estimate until the next broker quote verifies it.** The failed parallel reservations cost $0 and never overlapped billable sessions (budget/PARALLEL_RESERVATION_AUDIT.md).

## 5. Reproducibility
- **Freeze:** `python radar_ldm/scripts/test_freeze.py verify` re-hashes all 32 local checkpoint, weight, metadata and code files. The one bucket-only checkpoint (Tiny-L) is listed with its logged sha256.
- **Figures:** `python figures/regenerate_all.py --build` rebuilds every figure from the saved per-frame outputs. `figures/manifests/F*.json` hold the data hashes and git SHA.
- **Data and records:** per-frame outputs are in `results/` (committed; predictions and checkpoints are git-ignored). The registries are `review/EXPERIMENT_REGISTRY.csv`, `review/FIGURE_REGISTRY.csv` and `budget/ledger.csv`.
