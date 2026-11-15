# Claim C — is diffusion useful? (VALIDATION, seeds 0 + 1 + 2; final)

**Protocol:** `review/CLAIM_C_PROTOCOL_ADDENDUM.md`, frozen at commit 4ff4b46 before any aggregate boundary-region or uncertainty number was computed.
- **Not fully pre-registered:** the operational definitions were written after the seed-0 Chamfer/HD95 results were known (addendum §6).
- **Code:** `radar_ldm/scripts/claim_c_cpu.py` (CPU, $0), `figures/scripts/F26_claim_c_full_validation.py`.
- **Data:** `results/claim_c/`, `figures/data/F26_*`. Figure F26.
- **Frames:** 4664 held-out validation frames. Test split locked.

**Compared:** Tiny-S (x0, cosine; deployed DDIM-1 sampler) vs Regression-S. Identical encoder, backbone, AE decoder, losses, data and 30k-step schedule.

**Checkpoints:**
| Seed | Tiny-S | Regression-S | Session |
|---|---|---|---|
| 0 | `ckpt_step30000` (sha 779f7f3c…) | `ckpt_final` (sha e284774e…) | J4 / Batch D2 |
| 1 | `ckpt_final` (sha e799b211…) | `ckpt_final` (sha 1b72e6f8…) | E1 recovery (BATCH_E1_REPORT §5) |
| 2 | `ckpt_final` (sha b1d9477a…) | `ckpt_final` (sha 7dfe2d98…) | E2 (BATCH_E2_REPORT) |

- The pre-registered rule needs 3 seeds. **All 3 are now in, so the verdict is no longer provisional.**
- **Pooled** = two-stage bootstrap over sequences (paired) and seeds.

## 1. Results (95 % CIs; 8 validation sequences)

### Geometry (pre-registered: any of OR-CD, OR-HD95, BR-MAE with CI in Tiny-S's favour)
| Metric (Tiny-S DDIM-1 − Regression-S) | Seed 0 | Seed 1 | Seed 2 | Pooled (0 + 1 + 2) | Pooled p | Reading |
|---|---|---|---|---|---|---|
| OR-Chamfer (m), τ\* | −0.0025 [−0.0048, +0.0009] | −0.0061 [−0.0128, −0.0000] | −0.0075 [−0.0133, −0.0016] | −0.0054 [−0.0118, +0.0005] | 0.073 | pooled CI includes 0. **Not** evidence of equivalence |
| OR-HD95 (m), τ\* | −0.0013 [−0.027, +0.036] | −0.0028 [−0.026, +0.027] | −0.0051 [−0.035, +0.032] | −0.0031 [−0.040, +0.034] | 0.92 | CI includes 0 |
| **BR-MAE (m), δ = 0.5 m** (primary boundary metric) | −0.050 [−0.089, −0.017] | −0.051 [−0.093, −0.016] | −0.065 [−0.093, −0.041] | **−0.055 [−0.091, −0.023]** | 0.0005 | **Tiny-S better in all three seeds** |
| BR-MAE, δ = 0.25 m (sensitivity) | −0.049 | −0.052 | −0.063 | −0.055 [−0.089, −0.024] | 0.0005 | same direction |
| BR-MAE, δ = 1.0 m (sensitivity; 2 empty-boundary frames excluded for both models) | −0.054 | −0.057 | −0.065 | −0.059 [−0.093, −0.029] | 0.0005 | same direction |

**OR-CD by seed:** individual seeds 1 and 2 have CIs excluding 0 (seed 1 only at the edge), seed 0 does not. Pooled, the seed component keeps the CI just above 0 (p 0.073). By the frozen rule this is **not** a geometry success.

**Absolute BR-MAE (δ 0.5):**
| Seed | Regression-S | Tiny-S DDIM-1 |
|---|---|---|
| 0 | 0.715 m | 0.665 m |
| 1 | 0.713 m | 0.662 m |
| 2 | 0.714 m | 0.650 m |

**Per sequence:** Tiny-S has the lower BR-MAE in 7 of 8 sequences (seed 0), 6 of 8 (seed 1) and 8 of 8 (seed 2).

- **Secondary sampler:** Tiny-S DDIM-5 is *worse* than Regression-S at boundaries in every seed: +0.066 (s0), +0.050 (s1), +0.034 (s2), pooled +0.050 m [+0.028, +0.073].
- **Fixed τ = 0.5:** OR-CD pooled −0.0050 [−0.0110, +0.0005] and OR-HD95 are also non-significant.
- **Empty-boundary exclusions:** 0 frames at δ 0.5 / 0.25, and 2 frames at δ 1.0 per seed. Both models use the same GT masks (F26_per_sequence.csv).

### Uncertainty arm (Tiny-S only; K = 8 DDIM-1 draws; std vs the deployed draw's error)
| Quantity | Seed 0 | Seed 1 | Seed 2 | Pooled | Frozen criterion | Met |
|---|---|---|---|---|---|---|
| Mean Spearman ρ(std, \|err\|) | 0.427 | 0.431 | 0.428 | **0.429 [0.406, 0.455]** | ≥ 0.3, and CI excludes 0 | yes |
| Mean AUSE / AUSE_random | 0.463 | 0.460 | 0.461 | **0.462 [0.432, 0.496]** | CI upper bound < 0.8 | yes |
| Diagnostic: ρ, 7 non-deployed draws | 0.416 | 0.420 | 0.418 | 0.418 [0.396, 0.445] | (diagnostic) | – |
| Diagnostic: AUSE ratio, 7 non-deployed draws | 0.474 | 0.471 | 0.472 | 0.472 [0.443, 0.507] | (diagnostic) | – |

- **Invalid frames** (degeneracy rule §2.4): **0 of 4664 in every seed**, for ρ and for the AUSE ratio, primary and diagnostic. The imputation sensitivity is therefore identical.
- **Every sequence passes in every seed:** sequence means are ρ 0.36–0.48 and AUSE ratio 0.39–0.59.
- **No self-inclusion artefact:** the 7-draw diagnostic is within 0.011 of the primary.

### Multiplicity (pooled p-values)
| Analysis | Adjusted p (OR-CD, OR-HD95, BR-MAE, uncertainty) | Supported? |
|---|---|---|
| Unadjusted (pre-registered decision) | 0.073, 0.92, 0.0005, 0.0005 | yes |
| Holm, 3 geometry tests | 0.146, 0.92, 0.0015 | yes (BR-MAE) |
| Holm, all 4 success paths | 0.146, 0.92, 0.002, 0.002 | yes (BR-MAE and uncertainty) |
| Bonferroni, all 4 paths | 0.29, 1.0, 0.002, 0.002 | yes |

The bootstrap p-value floor is 1/2000. The uncertainty-arm p is the larger of its two one-sided p-values.

## 2. Verdict (frozen §4 categories)
**Supported (3 of 3 seeds; validation only).** The same two success paths hold in every seed and pooled:
- a smaller boundary-region range error;
- informative sample spread.

**What this does not show:**
- **No advantage on the main geometry metrics:** on OR-Chamfer and OR-HD95 there is no significant pooled difference. Two of three individual seeds favour Tiny-S on OR-CD, but the pooled CI (which includes between-seed variability) includes 0. That is not evidence that the models are equivalent either.
- **Probably not boundary-specific:** the boundary-region gain (−6.9 % s0, −7.1 % s1, −9.1 % s2) is no larger than Tiny-S's full-image range-MAE gain on the same frames (−8.1 %, −10.3 %, −10.4 %). The boundary result most likely reflects Tiny-S's generally better range accuracy. This comparison is descriptive and was not pre-specified.
- **"Informative uncertainty" is about ranking, not calibration:** ρ ≈ 0.43 means the spread ranks pixel errors moderately well. It does not show calibration in metres.
- **Seed variability:** Tiny-S varies more across seeds than Regression-S (s1 and s2 both better than s0 on OR-CD; BATCH_E2_REPORT §3). With 3 seeds the seed component of the pooled CIs is still estimated from few seeds.
- **Training configuration differences across seeds** (optimizer path, guard timing; BATCH_E1_REPORT §4.2) do not change the update rule. They are disclosed, not controlled.
- **Only the deployed sampler:** with DDIM-5, Tiny-S is worse than regression at boundaries.
- **Validation only:** the test split stays locked; this is not a test-set result.

## 3. Reproduce
```
bash results/claim_c/run_s0.sh && bash results/claim_c/run_s1.sh && bash results/claim_c/run_s2.sh   # per-frame CSVs (CPU; ~35 min per Tiny-S K=8 run)
python figures/regenerate_all.py --only F25,F26 --build
```
Seed 2's Regression-S run used `run_s2.sh` line 1; its two Tiny-S runs were launched in parallel with identical arguments via `results/claim_c/run_s2_tinys_parallel.sh`.
