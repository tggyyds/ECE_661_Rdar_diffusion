# Claim C — is diffusion useful? (VALIDATION, seed 0 only; PROVISIONAL)

**Protocol:** `review/CLAIM_C_PROTOCOL_ADDENDUM.md`, frozen at commit 4ff4b46 before any aggregate boundary-region or uncertainty number was computed.
- **Not fully pre-registered:** the operational definitions were written after the seed-0 Chamfer/HD95 results were known (addendum §6).
- **Code:** `radar_ldm/scripts/claim_c_cpu.py` (CPU, $0), `figures/scripts/F26_claim_c_full_validation.py`.
- **Data:** `results/claim_c/`, `figures/data/F26_*`. Figure F26.
- **Frames:** 4664 held-out validation frames. Test split locked.

**Compared:** Tiny-S (x0, cosine; deployed DDIM-1 sampler) vs Regression-S. Identical encoder, backbone, AE decoder, losses, data and 30k-step schedule.
- Checkpoints: Tiny-S s0 `ckpt_step30000` (sha 779f7f3c…), Regression-S s0 `ckpt_final` (sha e284774e…).
- **Seeds 1 and 2 do not exist yet**: Regression-S s1 was stopped by the guard at step 1100 and its resume is pending (BATCH_E1_REPORT); seed 2 is not authorized. The pre-registered rule needs 3 seeds, so **every verdict below is provisional.** "Pooled" equals seed 0 here.

## 1. Results (seed 0; 95 % paired sequence-cluster bootstrap CIs, 8 sequences)

### Geometry (pre-registered: any of OR-CD, OR-HD95, BR-MAE with CI in Tiny-S's favour)
| Metric (Tiny-S DDIM-1 − Regression-S) | Difference | 95 % CI | Two-sided p | Reading |
|---|---|---|---|---|
| OR-Chamfer (m), τ\* | −0.0025 | [−0.0048, +0.0009] | 0.14 | CI includes 0. **Not** evidence of equivalence |
| OR-HD95 (m), τ\* | −0.0013 | [−0.027, +0.036] | 0.93 | CI includes 0 |
| **BR-MAE (m), δ = 0.5 m** (primary boundary metric) | **−0.050** | **[−0.089, −0.017]** | 0.0005 | **Tiny-S better** |
| BR-MAE, δ = 0.25 m (sensitivity) | −0.049 | [−0.086, −0.020] | 0.0005 | same direction |
| BR-MAE, δ = 1.0 m (sensitivity; 2 empty-boundary frames excluded for both models) | −0.055 | [−0.089, −0.026] | 0.0005 | same direction |

**Absolute BR-MAE (δ 0.5):** Regression-S 0.715 m, Tiny-S DDIM-1 0.666 m, Tiny-S DDIM-5 0.781 m.
- **Secondary sampler:** Tiny-S DDIM-5 is *worse* than Regression-S (+0.066 m [+0.048, +0.086]), consistent with F23.
- **Boundary occupancy error (secondary, not a Claim C criterion):** Regression-S 0.083, Tiny-S DDIM-1 0.078 at τ 0.5; both 0.088 at τ\* = 0.70.
- **Fixed τ = 0.5:** OR-CD and OR-HD95 are also non-significant (F25).

### Uncertainty arm (Tiny-S only; K = 8 DDIM-1 draws; std vs the deployed draw's error)
| Quantity | Value | 95 % CI | Frozen criterion | Met |
|---|---|---|---|---|
| Mean Spearman ρ(std, \|err\|) | **0.427** | [0.404, 0.454] | ≥ 0.3, and CI excludes 0 | yes |
| Mean AUSE / AUSE_random | **0.463** | [0.435, 0.496] | CI upper bound < 0.8 | yes |
| Diagnostic: ρ from the 7 non-deployed draws | 0.417 | [0.394, 0.443] | (diagnostic) | – |
| Diagnostic: AUSE ratio from the 7 non-deployed draws | 0.474 | [0.446, 0.506] | (diagnostic) | – |

- **Invalid frames** (degeneracy rule §2.4): **0 of 4664** for ρ and for the AUSE ratio, in the primary and in the diagnostic. The imputation sensitivity is therefore identical.
- **No self-inclusion artefact:** the 7-draw diagnostic is within 0.01 of the primary, so including the evaluated draw in its own variance does not create the correlation.
- **Every sequence passes on its own:** all 8 sequences have mean ρ between 0.37 and 0.47 and mean AUSE ratio between 0.40 and 0.57.

### Multiplicity
| Analysis | Adjusted p (OR-CD, OR-HD95, BR-MAE[, uncertainty]) | Supported? |
|---|---|---|
| Unadjusted (pre-registered decision) | 0.14, 0.93, 0.0005, 0.0005 | yes |
| Holm, 3 geometry tests | 0.27, 0.93, 0.0015 | yes (BR-MAE) |
| Holm, all 4 success paths | 0.27, 0.93, 0.002, 0.002 | yes (BR-MAE and uncertainty) |
| Bonferroni, all 4 paths | 0.55, 1.0, 0.002, 0.002 | yes |

The bootstrap p-value floor is 1/2000. The uncertainty-arm p is the larger of its two one-sided p-values.

## 2. Verdict (frozen §4 categories)
**Supported — PROVISIONAL (1 of 3 seeds).** Two independent success paths hold:
- a smaller boundary-region range error;
- informative sample spread.

**What this does not show:**
- **No geometry advantage on the main metrics:** on OR-Chamfer and OR-HD95 there is no significant difference. That is not evidence that the two models are equivalent.
- **Probably not boundary-specific:** the boundary-region gain (−6.9 % relative) is about as large as Tiny-S's full-image range-MAE gain on the same frames (0.488 vs 0.530 m, −8.1 %). The boundary region covers ≈ 35 % of the GT-occupied in-band pixels. So the boundary result most likely reflects Tiny-S's generally better range accuracy, not a boundary-specific sharpening. This comparison is descriptive and was not pre-specified.
- **"Informative uncertainty" is about ranking, not calibration:** a ρ of 0.43 means the spread ranks pixel errors moderately well. It does not show that the std is calibrated in metres, and some of the correlation may come from shared dependence on range or scene structure.
- **No seed variability yet:** the pre-registered rule requires the advantage "beyond seed variability". With one seed, the seed component of the uncertainty is absent. The verdict can change with seeds 1 and 2.
- **Only the deployed sampler:** the result is specific to DDIM-1. With DDIM-5, Tiny-S is worse than regression on boundary error.

## 3. Reproduce
```
bash results/claim_c/run_s0.sh                        # per-frame CSVs (CPU, ~50 min on this host)
python figures/regenerate_all.py --only F25,F26 --build
```
Seeds 1 and 2: copy the final checkpoints back during their sessions (sha-verified, as for seed 0), run `claim_c_cpu.py` with the same arguments, and rebuild. The pooled two-stage bootstrap then includes seed variability.
