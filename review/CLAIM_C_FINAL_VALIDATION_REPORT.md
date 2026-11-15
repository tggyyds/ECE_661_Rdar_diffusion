# Claim C — final validation report (3 seeds)

**Claim C (pre-registered, REVISED_RESEARCH_PLAN §1):** "diffusion is useful". Tiny-S latent diffusion (x0, cosine; deployed sampler DDIM-1) vs Regression-S, a deterministic model with the identical encoder, backbone, AE decoder, losses, data and 30k-step schedule.

**Verdict: SUPPORTED on validation under the frozen protocol addendum.** This is validation-level support. It is not a test confirmation: the test split is locked, and a test result needs separate approval (FINAL_TEST_PROTOCOL.md).

The support rests on two of the four success paths:

| Result | Status |
|---|---|
| **Pooled Chamfer (OR-CD)** | **No statistically established diffusion advantage.** |
| **Pooled HD95 (OR-HD95)** | **No statistically established diffusion advantage.** |
| **Boundary-region range MAE (BR-MAE)** | **Significant Tiny-S advantage.** It is *not* boundary-specific: it matches Tiny-S's overall range-MAE advantage. |
| **Sample-spread uncertainty** | **Informative error ranking.** It is *not* calibrated predictive uncertainty. |

**Required disclosures:**
1. **Protocol timing:** the Claim C operational definitions (boundary region, uncertainty arm, statistics, verdict categories) were finalised on 2026-11-13, **after the seed-0 OR-Chamfer and OR-HD95 validation results were known**. The addendum was frozen at commit 4ff4b46 before any aggregate boundary or uncertainty number existed, and its thresholds were never changed. Even so, the protocol is **not fully pre-registered** (addendum §6).
2. **Seed 0 used a different optimizer implementation path.** Tiny-S seed 0 was trained with the non-capturable AdamW path; seeds 1 and 2 used `--opt_device_scalars` (AdamW capturable, learning rate as a device tensor). The update rule is the same and the two paths differ only by floating-point rounding. Even so, **these experiments cannot separate random-seed effects from that implementation difference** (BATCH_E1_REPORT §4.2). All Regression-S seeds and Tiny-S seeds 1–2 used the device-scalar path; Regression-S seed 0 switched to it at its 6.3k resume.
3. **Memory-guard timing:** E1R/E2 used a post-hoc guard-timing rule whose baseline was set too early (MEMORY_GUARD_AUDIT.md). It changed no training update and stopped no run. The completed runs are not altered.

**Data and code:**
- **Frames:** 4664 held-out validation frames (the full validation split minus the 512 threshold-selection frames), 8 sequences, seeds 0, 1 and 2 for both models.
- **Code:** `radar_ldm/scripts/claim_c_cpu.py` (CPU), `figures/scripts/F26_claim_c_full_validation.py` (statistics and verdict).
- **Data:** `figures/data/F26_*`, `figures/data/F25_*`. Figures F25 and F26.

## 1. Geometry (success path: pooled 3-seed CI entirely in Tiny-S's favour)
Difference is Tiny-S DDIM-1 − Regression-S (negative = Tiny-S better), 95 % CIs. Per-seed CIs come from a paired sequence bootstrap; pooled CIs from the two-stage bootstrap (sequences paired, seeds resampled per model).

| Metric | Seed 0 | Seed 1 | Seed 2 | **Pooled** | Pooled p | Reading |
|---|---|---|---|---|---|---|
| OR-CD (m), τ\* | −0.0025 [−0.0048, +0.0009] | −0.0061 [−0.0128, −0.0000] | −0.0075 [−0.0133, −0.0016] | **−0.0054 [−0.0118, +0.0005]** | 0.073 | no established advantage |
| OR-HD95 (m), τ\* | −0.0013 [−0.027, +0.036] | −0.0028 [−0.026, +0.027] | −0.0051 [−0.035, +0.032] | **−0.0031 [−0.040, +0.034]** | 0.92 | no established advantage |
| **BR-MAE (m), δ 0.5 (primary boundary metric)** | −0.050 [−0.089, −0.017] | −0.051 [−0.093, −0.016] | −0.065 [−0.093, −0.041] | **−0.055 [−0.091, −0.023]** | 0.0005 | **Tiny-S better** |

**Hierarchical components of the pooled OR-CD estimate** (F25, τ\*):
| Component | 95 % CI |
|---|---|
| Sequence-only | [−0.0092, −0.0009] |
| Seed-only | [−0.0091, −0.0019] |
| Combined (both) | [−0.0119, +0.0004] |

- Between-seed SD of the difference: 0.0026 m. Per-seed differences: −0.0025, −0.0061, −0.0075.
- Either source of variation alone would exclude 0. **Together they do not, and by the frozen rule that is not an established advantage.**
- A CI that contains 0 is **not** evidence of equivalence; no equivalence margin was defined.
- F25 and F26 draw their bootstrap samples separately, so the combined CI differs in the fourth decimal (F25 +0.0004, F26 +0.0005). **The Claim C decision uses F26.**

**Sensitivity:**
- **BR-MAE sensitivity thresholds (never used for the claim):**
  - δ 0.25: −0.055 [−0.089, −0.024]
  - δ 1.0: −0.059 [−0.093, −0.029]
  - At δ 1.0, 2 frames have an empty boundary and are excluded for both models; the GT masks are shared.
- **Fixed τ 0.5 (secondary):**
  - OR-CD −0.0050 [−0.0110, +0.0005]
  - OR-HD95 −0.0075 [−0.041, +0.027]
  - Both non-significant, the same reading.
- **Absolute BR-MAE (δ 0.5), Regression-S → Tiny-S:**
  - seed 0: 0.715 → 0.665 m
  - seed 1: 0.713 → 0.662 m
  - seed 2: 0.714 → 0.650 m
  - Tiny-S is lower in 7, 6 and 8 of the 8 sequences.

**Not boundary-specific (descriptive comparison, not pre-specified).** The relative BR-MAE gain is no larger than Tiny-S's full-image range-MAE gain on the same frames. **No boundary-specific benefit is claimed.** The boundary result most likely reflects Tiny-S's generally better range accuracy (pooled range-MAE difference −0.051 m [−0.081, −0.028]).

| Seed | Boundary-region gain | Full-image range-MAE gain |
|---|---|---|
| 0 | −6.9 % | −8.1 % |
| 1 | −7.1 % | −10.3 % |
| 2 | −9.1 % | −10.4 % |

**Secondary sampler:** Tiny-S DDIM-5 is **worse** than Regression-S at boundaries in every seed (+0.066, +0.050, +0.034; pooled +0.050 m [+0.028, +0.073]). The benefit holds only for the deployed DDIM-1 sampler.

## 2. Uncertainty arm (Tiny-S only; K = 8 DDIM-1 draws; std vs |error| of the deployed draw)
| Quantity | Seed 0 | Seed 1 | Seed 2 | **Pooled (two-stage)** |
|---|---|---|---|---|
| Mean Spearman ρ(std, \|err\|) | 0.427 [0.404, 0.454] | 0.431 [0.408, 0.456] | 0.428 [0.405, 0.455] | **0.429 [0.406, 0.455]** |
| Mean AUSE / AUSE_random | 0.463 [0.435, 0.496] | 0.460 [0.428, 0.500] | 0.461 [0.431, 0.497] | **0.462 [0.432, 0.496]** |
| Diagnostic ρ, 7 non-deployed draws | 0.416 | 0.420 | 0.418 | 0.418 [0.396, 0.445] |
| Diagnostic AUSE ratio, 7 non-deployed draws | 0.474 | 0.471 | 0.472 | 0.472 [0.443, 0.507] |

**Frozen criterion (addendum §2.5), checked explicitly:**
| Requirement | Value | Met? |
|---|---|---|
| 1. Mean ρ ≥ 0.3 | 0.429 | **yes** |
| 2. 95 % CI of mean ρ excludes 0 | [0.406, 0.455] | **yes** |
| 3. Upper bound of the 95 % CI of the mean AUSE ratio < 0.8 | **0.496 < 0.8** | **yes** |

The per-seed upper bounds are also all below 0.8: 0.496, 0.500, 0.497. The 7-draw diagnostic upper bound is 0.507.

- **Invalid frames** (degeneracy rule §2.4): **0 of 4664 in every seed**, for ρ and for the AUSE ratio, primary and diagnostic. The imputation sensitivity is therefore identical to the primary.
- **Every sequence in every seed passes:** sequence means are ρ 0.36–0.48 and AUSE ratio 0.39–0.59.
- **No self-inclusion artefact:** the 7-draw diagnostic is within 0.011 of the primary.
- **Interpretation:** the spread across sampling noise **ranks** pixel range errors moderately well (ρ ≈ 0.43; AUSE about 46 % of random). It is an **error-ranking signal, not calibrated predictive uncertainty.** Nothing here shows that the std matches the error magnitude in metres, or that intervals derived from it have nominal coverage. Regression-S has no comparable signal: it is deterministic, so its std is 0 by construction.

## 3. Multiplicity (pooled two-sided bootstrap p-values; floor 1/2000)
**Hypothesis families corrected for:**
- **Family G** (geometry, 3 tests): H_CD (pooled OR-CD difference = 0), H_HD95 (pooled OR-HD95 difference = 0), H_BR (pooled BR-MAE δ0.5 difference = 0).
- **Family P** (all 4 success paths): G plus H_U (the uncertainty arm). The arm's p is the larger of the one-sided p for mean ρ > 0.3 and for mean AUSE ratio < 0.8.

| Analysis | Family | Adjusted p (H_CD, H_HD95, H_BR, H_U) | Rejected | Supported? |
|---|---|---|---|---|
| Unadjusted (pre-registered decision) | – | 0.073, 0.92, 0.0005, 0.0005 | H_BR, H_U | **yes** |
| Holm | G (3) | 0.146, 0.92, 0.0015 | H_BR | yes |
| Holm | P (4) | 0.146, 0.92, 0.002, 0.002 | H_BR, H_U | yes |
| Bonferroni | P (4) | 0.29, 1.0, 0.002, 0.002 | H_BR, H_U | yes |

All analyses agree. H_CD and H_HD95 are not rejected under any correction.

## 4. Seed variability (F25_seed_stability.csv; seed s − seed 0, same model, τ\*)
| Model | OR-CD, s1 − s0 | OR-CD, s2 − s0 |
|---|---|---|
| Regression-S | +0.0004 [−0.0043, +0.0051] | −0.0024 [−0.0063, +0.0008] |
| Tiny-S DDIM-1 | −0.0033 [−0.0068, −0.0004] | −0.0075 [−0.0131, −0.0025] |

- **Regression-S reproduces** across seeds.
- **Tiny-S seed 0 is the weakest Tiny-S seed.** Part of that gap may come from seed 0's optimizer path (disclosure 2), not from the seed itself.
- **That spread is why the pooled OR-CD CI contains 0** although seeds 1 and 2 individually exclude it.

## 5. Frozen verdict (addendum §4)
**Supported (3 of 3 seeds; validation).** The verdict holds by the pre-registered unadjusted rule, through BR-MAE and the uncertainty arm, and under every multiplicity correction.

**What it does not show:**
- a Chamfer or HD95 advantage, or equivalence;
- a boundary-specific benefit;
- calibrated uncertainty;
- any benefit for DDIM-5;
- a test-set result.

**Reproduce:**
```
bash results/claim_c/run_s0.sh; bash results/claim_c/run_s1.sh; bash results/claim_c/run_s2.sh   # CPU per-frame values
python figures/regenerate_all.py --only F25,F26 --build
```
