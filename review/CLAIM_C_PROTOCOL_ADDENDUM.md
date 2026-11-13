# Claim C protocol addendum — FROZEN 2026-11-13

**Status:** proposed 2026-11-13; conditionally approved by the user 2026-11-13 with amendments; amendments integrated; **frozen before any aggregate boundary or uncertainty result was computed** (freeze commit recorded in git; file sha256 in `results/claim_c/PROTOCOL_FROZEN.txt`). Thresholds will not be changed in light of results.

**This is not a fully pre-registered protocol.** Claim C itself and its thresholds (ρ ≥ 0.3, "AUSE clearly below random", 3 seeds, sequence-level bootstrap) were pre-registered in REVISED_RESEARCH_PLAN §1 on 2026-11-06. The *operational definitions* below were added later (see §6, Provenance).

## 0. The pre-registered rule (REVISED_RESEARCH_PLAN §1, unchanged)

> Diffusion is better on ≥ 1 of {Chamfer, HD95, **boundary-region error**} beyond seed variability (sequence-level paired bootstrap 95 % CI excludes 0), **or** its sample std gives **informative uncertainty** (AUSE clearly below random, Spearman ρ(std, |err|) ≥ 0.3). It is falsified if regression ≥ diffusion on all metrics and the uncertainty is uninformative (a negative result is then reported).

**Comparison:** Tiny-S (x0/cosine) with the deployed DDIM-1 sampler vs Regression-S. Same encoder, backbone, decoder, losses, schedule and data; 30k steps each; one checkpoint per training seed. Tiny-S DDIM-5 is reported as secondary only.

**Frames:**
- Primary: the **4664 held-out validation frames**, i.e. the complete validation split minus the 512 threshold-selection frames.
- The 512 frames are reported separately.
- Test split locked.

**Threshold τ** (only for metrics that need one): the F22/F25 protocol. τ\* = argmax mean OR-F on the 512 frames, per model and seed, applied to the held-out frames; fixed τ = 0.5 is reported separately.

## 1. Boundary-region error (approved as proposed)

**Notation:** all arrays are 128 × 512 range-image pixels.
- GT occupied: `gt_occ`. Verified FREE: `free`. Observed region: `V = gt_occ ∪ free`.
- Static band: `band`. GT range: `r` (m). Predicted range of the evaluated draw: `r̂` (m). Occupancy probability: `p`.

**Discontinuity pixels D.** A GT-occupied in-band pixel is in D if a 4-neighbour satisfies either condition. Neighbours do not wrap around the image border.
- **(a) range jump:** the neighbour is in-band, GT-occupied, and `|r − r_nbr| > δ`, with **δ = 0.5 m**;
- **(b) occupancy edge:** the neighbour is in-band and verified FREE.

**Boundary region:** `B = dilate(D, 5 × 5 square) ∩ V ∩ band`.
- **The masks are computed from ground truth only. They are identical for every model and seed.**

**Primary metric, BR-MAE (m):** per frame, the mean `|r̂ − r|` over **all** pixels of `B ∩ gt_occ`.
- No pixel is excluded because a model predicts low occupancy there. The predicted range is used wherever ground truth is occupied, by the same frozen computation for both models.
- It does not depend on τ.

**Secondary metric, BR-OccErr:** `(FP + FN) / |B|`, where FP = predicted-occupied (`p ≥ τ`, in band) in `B ∩ free`, and FN = not predicted in `B ∩ gt_occ`.
- Reported at fixed τ 0.5 and at τ\*. **It is not a Claim C criterion.**

**Empty boundary:** a frame with an empty `B ∩ gt_occ` has no BR-MAE. It is excluded from BR-MAE for both models, because the masks are shared.
- The number **and rate** of such frames **per sequence** are reported, together with the number of valid boundary pixels (`|B ∩ gt_occ|`, `|B|`) per sequence.

**Sensitivity analyses (reported, never used for the claim):** δ = 0.25 m and δ = 1.0 m.

## 2. Uncertainty arm (Tiny-S only; approved as proposed, plus a degeneracy rule and a diagnostic)

Regression-S is deterministic: its std is 0 by construction, so it has no uncertainty.

### 2.1 Draws
- K = 8 DDIM-1 draws per frame.
- **Draw 0 is the deployed draw.** Its initial noise comes from `torch.Generator().manual_seed(1234)` consumed in evaluate.py's batch order, so it reproduces the TPU evaluation (verified to ≤ 0.0026 m per-frame range MAE).
- Draw k = 1…7 uses `torch.Generator().manual_seed(1_000_003 · k + frame_index)`, where `frame_index` is the position in the validation frame list.
- The same noise is used for every checkpoint.

### 2.2 Per frame (pixels `m = gt_occ ∩ band`)
- `std` = standard deviation over draws of `r̂`.
- `err` = `|r̂₀ − r|`, the absolute range error of the deployed draw.
- ρ = Spearman(std, err) over the frame's pixels.
- **AUSE:**
  - curve(f) = MAE of the pixels left after removing the fraction f with the highest `std`, for f = 0, 0.01, …, 0.99;
  - oracle(f) = the same, removing by highest `err`;
  - AUSE = mean_f [curve − oracle];
  - AUSE_random = mean_f [MAE_all − oracle], because random removal leaves the expected MAE constant;
  - ratio = AUSE / AUSE_random (1 = random, 0 = oracle).

### 2.3 Primary vs diagnostic
- **Primary (pre-declared):** `std` over all K = 8 draws, including the deployed draw.
- **Diagnostic (added at approval):** `std` over the 7 non-deployed draws only (columns `_7`), with the same `err`. This shows whether including the evaluated draw in its own variance estimate inflates the correlation. It is reported next to the primary and never replaces it.

### 2.4 Degeneracy rule (numerical, frozen)
- **ρ is invalid for a frame** if `|m| < 20` pixels, or `std` is constant, or `err` is constant.
- **The AUSE ratio is invalid for a frame** if `|m| < 20`, or AUSE / AUSE_random is non-finite, or **AUSE_random ≤ 1e-6 m** (all errors essentially equal, so no ranking exists).
- **Invalid frames are never silently discarded.** Their count and rate (invalid / all held-out frames) are reported per sequence and per seed.
  - Primary statistics use the valid frames.
  - A sensitivity analysis sets every invalid AUSE ratio to 1.0 (no better than random) and every invalid ρ to 0.
- Each rule applies to the primary and to the diagnostic separately.

### 2.5 Informative-uncertainty criterion (all three required; thresholds as proposed)
1. Mean ρ ≥ 0.3 (mean over seeds of the per-seed mean over frames).
2. The 95 % CI of mean ρ excludes 0.
3. The upper bound of the 95 % CI of the mean AUSE ratio is < 0.8.

## 3. Statistics

**Unit of variation:** sequences (8 validation sequences) and training seeds (up to 3). **Frames and pixels are never treated as independent observations.**
- Pixel-level quantities are first reduced per frame.
- Frames are averaged within the resampled sequences.

**Per seed:**
- Paired sequence-cluster bootstrap: resample the 8 sequences with replacement, 2000 resamples, percentile 95 % CI.
- Reported for every seed, together with the per-sequence means.

**Pooled across seeds** (two-stage bootstrap, as F25):
- In each resample, draw sequences with replacement (shared by both models, so paired) and, independently per model, draw its seeds with replacement.
- The statistic is the difference of seed-averaged frame metrics (geometry), or the seed-averaged mean (ρ, AUSE ratio).
- Sequence-only and seed-only components are reported too, as is the between-seed SD.
- **With fewer than 3 completed seeds the pooled result is labelled provisional.**

**Two-sided bootstrap p-value**, for the multiplicity analyses only:
- p = min(1, 2 · min(P\*(Δ ≤ 0), P\*(Δ ≥ 0))), floored at 1/2000, from the same two-stage bootstrap distribution.
- For the uncertainty arm the tested quantity is "mean ρ − 0.3 ≥ 0", together with "ratio upper bound < 0.8". The arm's p-value is the larger of the one-sided p-values for (mean ρ > 0.3) and (mean ratio < 0.8).

**Reported:**
1. Unadjusted: each geometry metric (OR-CD, OR-HD95, BR-MAE) with its CI, and the uncertainty criterion. This is the pre-registered decision.
2. Holm-adjusted geometry analysis (3 tests: OR-CD, OR-HD95, BR-MAE; family-wise α = 0.05).
3. Multiplicity sensitivity over all four success paths (3 geometry + uncertainty): Holm and Bonferroni over 4.
4. Per-seed results and per-sequence means.

**Interpretation rules:**
- A CI that contains 0 is **not** evidence of equivalence, non-inferiority or inferiority. No equivalence margin has been defined.
- Geometry primary rule: held-out frames at τ\* (OR-CD, OR-HD95); BR-MAE does not depend on τ. Fixed τ 0.5 is reported separately.

## 4. Verdict categories

- **Supported:** by the pre-registered (unadjusted) rule, at least one of OR-CD, OR-HD95 or BR-MAE has a pooled 3-seed CI entirely in Tiny-S's favour, **or** the uncertainty criterion (§2.5) holds. The adjusted analyses (§3 items 2–3) are reported next to it and noted if they disagree.
- **Not supported:** none of the above holds. This means the evidence does **not establish** a benefit of diffusion. It does **not** mean regression is as good or better.
- **Demonstrated negative** (the strong, "falsified" reading). The original falsification wording ("regression ≥ diffusion on all metrics") cannot be demonstrated by intervals that contain 0, because no non-inferiority margin was registered. It is therefore claimed only if **both** hold:
  - (a) all three geometry metrics have pooled CIs entirely in **Regression-S's** favour;
  - (b) the uncertainty is demonstrably uninformative: the ρ CI's upper bound is < 0.3 **and** the AUSE-ratio CI's lower bound is ≥ 0.8.
  - Anything weaker is reported as "not supported", with this limitation stated.
- **Provisional:** any verdict with fewer than 3 completed seeds.

## 5. Implementation (CPU only; no TPU cost; no model changed or retrained)

**Code:**
- `radar_ldm/scripts/claim_c_cpu.py` produces the per-frame values, at the commit recorded in `results/claim_c/PROTOCOL_FROZEN.txt`.
- `figures/scripts/F26_claim_c_full_validation.py` produces the statistics, verdict and figure.
- Checkpoints are loaded with their EMA weights, exactly as in evaluate.py.

**Inputs:**
- Regression-S s0: `runs/j6_regs_s0/ckpt_final.pt`, sha256 `e284774e…`, copied from the bucket in the E1 session and sha-verified.
- Tiny-S s0: `runs/j4_tinys_x0cos_s0/ckpt_step30000.pt`, sha256 `779f7f3c…`, as C3.
- Later seeds as they become available.

**Outputs, in `results/claim_c/<model>_s<seed>/`:**
- `per_frame_claimc.csv`;
- `eval_meta.json` (args, checkpoint and AE sha256, frame list, noise definition);
- deployed-draw predictions (git-ignored, `results/claim_c_preds/`).

**Runs per seed:**
- Regression-S: deterministic, one draw.
- Tiny-S DDIM-1: K = 8.
- Tiny-S DDIM-5: deployed draw only, for secondary BR-MAE.

## 6. Provenance and protocol deviations (recorded as requested)

1. **Timing:** the operational definitions in §1–§4 were written on 2026-11-13, **after the seed-0 OR-Chamfer and OR-HD95 results were known** (F24, 2026-11-12: no significant difference). They were not part of the 2026-11-06 pre-registration.
2. **The pre-registered "1 000-frame subset" was never specified** (no frame list exists). This analysis uses the 4664 held-out validation frames instead: a superset of any such subset, and the same frames as the other Claim C metrics.
3. **One frame was inspected:** during the code smoke test (2026-11-13, Tiny-S seed 0, first 64 validation frames), the BR-MAE and uncertainty values of **one** frame were printed.
4. **No aggregate** boundary-region or uncertainty result, and no Regression-S boundary or uncertainty value, existed when the definitions were submitted (2026-11-13) or when they were frozen.
5. **Amendments at approval (2026-11-13):**
   - explicit wording that no boundary pixel is excluded because of predicted occupancy;
   - per-sequence counts of boundary pixels and empty-boundary frames;
   - the numerical degeneracy rule (§2.4) with no silent discarding;
   - the 7-draw diagnostic (§2.3);
   - Holm (3) plus 4-path multiplicity sensitivity;
   - the separation of "not supported" from "demonstrated negative" (§4).
6. **Seeds:** the rule needs 3 seeds. At freeze time only seed 0 exists for both models. Regression-S seed 1 was stopped by the memory guard at step 1100 (BATCH_E1_REPORT), and seed 2 is not authorized. Results are therefore labelled provisional until 3 seeds exist.
