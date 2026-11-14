# Claim C — is diffusion useful? (VALIDATION, seeds 0 + 1; PROVISIONAL)

**Protocol:** `review/CLAIM_C_PROTOCOL_ADDENDUM.md`, frozen at commit 4ff4b46 before any aggregate boundary-region or uncertainty number was computed.
- **Not fully pre-registered:** the operational definitions were written after the seed-0 Chamfer/HD95 results were known (addendum §6).
- **Code:** `radar_ldm/scripts/claim_c_cpu.py` (CPU, $0), `figures/scripts/F26_claim_c_full_validation.py`.
- **Data:** `results/claim_c/`, `figures/data/F26_*`. Figure F26.
- **Frames:** 4664 held-out validation frames. Test split locked.

**Compared:** Tiny-S (x0, cosine; deployed DDIM-1 sampler) vs Regression-S. Identical encoder, backbone, AE decoder, losses, data and 30k-step schedule.

**Checkpoints:**
| Seed | Tiny-S | Regression-S |
|---|---|---|
| 0 | `ckpt_step30000` (sha 779f7f3c…) | `ckpt_final` (sha e284774e…) |
| 1 | `ckpt_final` (sha e799b211…) | `ckpt_final` (sha 1b72e6f8…) |

- **Seed 1** comes from the E1 recovery session (BATCH_E1_REPORT §5).
- **Seed 2** is training now (E2). The pre-registered rule needs 3 seeds, so **every verdict below is provisional.**
- **Pooled** = two-stage bootstrap over sequences (paired) and seeds, so it now includes a seed component, estimated from only 2 seeds.

## 1. Results (95 % CIs; 8 validation sequences)

### Geometry (pre-registered: any of OR-CD, OR-HD95, BR-MAE with CI in Tiny-S's favour)
| Metric (Tiny-S DDIM-1 − Regression-S) | Seed 0 | Seed 1 | Pooled (0 + 1) | Pooled p | Reading |
|---|---|---|---|---|---|
| OR-Chamfer (m), τ\* | −0.0025 [−0.0048, +0.0009] | −0.0061 [−0.0128, −0.0000] | −0.0043 [−0.0091, +0.0005] | 0.078 | pooled CI includes 0. **Not** evidence of equivalence |
| OR-HD95 (m), τ\* | −0.0013 [−0.027, +0.036] | −0.0028 [−0.026, +0.028] | −0.0021 [−0.032, +0.032] | 0.94 | CI includes 0 |
| **BR-MAE (m), δ = 0.5 m** (primary boundary metric) | −0.050 [−0.089, −0.017] | −0.051 [−0.093, −0.016] | **−0.050 [−0.089, −0.017]** | 0.0005 | **Tiny-S better in both seeds** |
| BR-MAE, δ = 0.25 m (sensitivity) | −0.049 | −0.052 | −0.051 [−0.087, −0.020] | 0.0005 | same direction |
| BR-MAE, δ = 1.0 m (sensitivity; 2 empty-boundary frames excluded for both models) | −0.055 | −0.057 | −0.056 [−0.092, −0.025] | 0.0005 | same direction |

**Absolute BR-MAE (δ 0.5):**
| Seed | Regression-S | Tiny-S DDIM-1 |
|---|---|---|
| 0 | 0.715 m | 0.665 m |
| 1 | 0.713 m | 0.662 m |

**Per sequence:** Tiny-S has the lower BR-MAE in 7 of 8 sequences in seed 0 and in 6 of 8 in seed 1.

- **Secondary sampler:** Tiny-S DDIM-5 is *worse* than Regression-S at boundaries in both seeds: +0.066 (s0), +0.050 (s1), pooled +0.058 m [+0.036, +0.080].
- **Fixed τ = 0.5:** OR-CD pooled −0.0040 [−0.0084, +0.0004] and OR-HD95 are also non-significant.
- **Empty-boundary exclusions:** 0 frames at δ 0.5 / 0.25, and 2 frames at δ 1.0 per seed. Both models use the same GT masks (F26_per_sequence.csv).

### Uncertainty arm (Tiny-S only; K = 8 DDIM-1 draws; std vs the deployed draw's error)
| Quantity | Seed 0 | Seed 1 | Pooled | Frozen criterion | Met |
|---|---|---|---|---|---|
| Mean Spearman ρ(std, \|err\|) | 0.427 | 0.431 | **0.429 [0.406, 0.454]** | ≥ 0.3, and CI excludes 0 | yes |
| Mean AUSE / AUSE_random | 0.463 | 0.460 | **0.462 [0.432, 0.497]** | CI upper bound < 0.8 | yes |
| Diagnostic: ρ, 7 non-deployed draws | 0.416 | 0.420 | 0.418 [0.395, 0.444] | (diagnostic) | – |
| Diagnostic: AUSE ratio, 7 non-deployed draws | 0.474 | 0.471 | 0.473 [0.443, 0.508] | (diagnostic) | – |

- **Invalid frames** (degeneracy rule §2.4): **0 of 4664 in each seed**, for ρ and for the AUSE ratio, primary and diagnostic. The imputation sensitivity is therefore identical.
- **Every sequence passes in both seeds:** sequence means are ρ 0.36–0.48 and AUSE ratio 0.39–0.59.
- **No self-inclusion artefact:** the 7-draw diagnostic is within 0.012 of the primary.

### Multiplicity (pooled p-values)
| Analysis | Adjusted p (OR-CD, OR-HD95, BR-MAE, uncertainty) | Supported? |
|---|---|---|
| Unadjusted (pre-registered decision) | 0.078, 0.94, 0.0005, 0.0005 | yes |
| Holm, 3 geometry tests | 0.156, 0.94, 0.0015 | yes (BR-MAE) |
| Holm, all 4 success paths | 0.156, 0.94, 0.002, 0.002 | yes (BR-MAE and uncertainty) |
| Bonferroni, all 4 paths | 0.31, 1.0, 0.002, 0.002 | yes |

The bootstrap p-value floor is 1/2000. The uncertainty-arm p is the larger of its two one-sided p-values.

## 2. Verdict (frozen §4 categories)
**Supported — PROVISIONAL (2 of 3 seeds).** The same two success paths hold in both seeds and pooled:
- a smaller boundary-region range error;
- informative sample spread.

**What this does not show:**
- **No advantage on the main geometry metrics:** on OR-Chamfer and OR-HD95 there is no significant pooled difference. Seed 1 alone reaches the edge of significance on OR-CD; the pooled result does not. That is not evidence that the models are equivalent.
- **Probably not boundary-specific:** the boundary-region gain (−6.9 % s0, −7.1 % s1) is no larger than Tiny-S's full-image range-MAE gain on the same frames (−8.1 % s0, −10.3 % s1). The boundary result most likely reflects Tiny-S's generally better range accuracy. This comparison is descriptive and was not pre-specified.
- **"Informative uncertainty" is about ranking, not calibration:** ρ ≈ 0.43 means the spread ranks pixel errors moderately well. It does not show calibration in metres.
- **Seed variability is estimated from 2 seeds:** Tiny-S s1 is slightly better than s0 on OR-CD / HD95 / range MAE (BATCH_E1_REPORT §5.3), while Regression-S reproduces. The seed component of the pooled CIs is therefore crude. The verdict can still change with seed 2.
- **Training configuration differences across seeds** (optimizer path, guard timing; BATCH_E1_REPORT §4.2) do not change the update rule. They are disclosed, not controlled.
- **Only the deployed sampler:** with DDIM-5, Tiny-S is worse than regression at boundaries.

## 3. Reproduce
```
bash results/claim_c/run_s0.sh && bash results/claim_c/run_s1.sh    # per-frame CSVs (CPU; ~35 min per Tiny-S K=8 run)
python figures/regenerate_all.py --only F25,F26 --build
```
Seed 2: `bash results/claim_c/run_s2.sh` once the E2 checkpoints are fetched (sha-verified), then rebuild.
