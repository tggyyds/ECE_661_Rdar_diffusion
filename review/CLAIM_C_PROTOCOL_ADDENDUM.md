# Claim C protocol addendum (PROPOSED 2026-11-13; awaiting approval; nothing computed)

**Why this exists:** the pre-registered Claim C rule (REVISED_RESEARCH_PLAN §1) is:

> Diffusion is better on ≥ 1 of {Chamfer, HD95, **boundary-region error**} beyond seed variability (sequence-level paired bootstrap 95 % CI excludes 0), **or** its sample std gives **informative uncertainty** (AUSE clearly below random, Spearman ρ(std, |err|) ≥ 0.3). It is falsified if regression ≥ diffusion on all metrics and the uncertainty is uninformative (a negative result is then reported).

Chamfer and HD95 are implemented (F22/F24/F25). The other two parts were only sketched (FIGURE_PLAN F21: "pixels within 2 px of a GT depth discontinuity", "K = 8 samples on a 1 000-frame pre-registered subset"). Several details needed to compute them were never fixed:
- the discontinuity threshold;
- which error is measured;
- which frames;
- which noise draws;
- what "clearly below random" means.

The definitions below are proposed **before any boundary-region or uncertainty number exists for any model or seed**. Once approved they are frozen. Nothing here changes a model, the training, the splits, the existing metrics or the τ protocol.

## 1. Boundary-region error

**Notation:** all arrays are 128 × 512 range-image pixels.
- GT occupied: `gt_occ`. Verified FREE: `free`. Observed region: `V = gt_occ ∪ free`.
- Static band: `band`. GT range: `r` (m). Predicted range: `r̂` (m). Occupancy probability: `p`.

**Discontinuity pixels D.** A GT-occupied pixel is in D if a 4-neighbour inside the band satisfies either:
- **(a) range jump:** the neighbour is GT-occupied and `|r − r_nbr| > δ`, with **δ = 0.5 m**;
- **(b) occupancy edge:** the neighbour is verified FREE.

**Boundary region:** `B = dilate(D, 5 × 5 square, i.e. ≤ 2 px in each direction) ∩ V ∩ band`.

**Primary metric, BR-MAE (m):** mean `|r̂ − r|` over `B ∩ gt_occ`, per frame.
- It does not depend on τ, so there is one value per frame and model.
- Frames with an empty `B ∩ gt_occ` are excluded and their count is reported.

**Secondary metric, BR-OccErr:** `(FP + FN) / |B|` at the model's τ. FP is predicted-occupied in `B ∩ free`; FN is not predicted in `B ∩ gt_occ`.
- Reported under F25's rules: fixed τ 0.5, and the tuned τ\* from the 512-frame selection.

**Sensitivity analyses (reported, not used for the claim):** δ = 0.25 m and δ = 1.0 m.

**Frames and statistics:** as F25.
- Primary: the 4664 held-out validation frames. Also reported: the 512 selection frames.
- Per-seed paired sequence bootstrap, plus the pooled two-stage bootstrap over sequences × seeds.
- Comparison: Tiny-S DDIM-1 vs Regression-S. Tiny-S DDIM-5 is reported as secondary.

**Claim C reading:** diffusion is better on boundary-region error if the pooled 3-seed CI of BR-MAE (Tiny-S − Regression-S) lies entirely below 0. BR-OccErr is reported but is not a Claim C criterion.

## 2. Uncertainty arm (Tiny-S only)

Regression-S is deterministic: its std is 0 by construction, so it has no uncertainty.

**Samples:**
- K = 8 DDIM-1 draws per frame (the deployed sampler).
- Draw k uses initial noise from `torch.Generator().manual_seed(1_000_003 · k + frame_index)`, where `frame_index` is the frame's position in the validation frame list.
- The same noise is used for every seed and checkpoint.

**Frames:**
- The pre-registered "1 000-frame subset" was a cost bound for TPU/DDPM-1000 and was never listed.
- On CPU the full set is affordable (≈ 1 h per checkpoint), so the proposal is all **4664 held-out validation frames**, a superset documented as a deviation, with the 512 selection frames reported separately.
- Alternative if you prefer the literal 1 000: every 5th validation frame (1036 frames).

**Per pixel, over `gt_occ ∩ band`:**
- `std` = standard deviation of `r̂` over the K draws;
- `err` = `|r̂₀ − r|`, the absolute range error of the deployed draw.
- Using the deployed draw means the metric asks whether the spread flags where *the output actually used* is wrong.
- The deployed draw uses the F22/F24 evaluation noise (seed 1234, batch order), included as one of the 8 draws in place of k = 0.
- Secondary: the error of the K-draw mean.

**Spearman ρ(std, err):** computed per frame over its pixels, then averaged over frames. Sequence bootstrap per seed; two-stage bootstrap over sequences × seeds when pooling.

**AUSE (range MAE), per frame:**
- Remove pixels in order of decreasing `std` for fractions 0, 0.01, …, 0.99, and record the MAE of the remaining pixels.
- The oracle curve removes in order of decreasing `err`.
- AUSE = mean over fractions of (curve − oracle).
- Random removal leaves the expected MAE constant, so AUSE_random = mean over fractions of (MAE_all − oracle).
- Report the mean over frames of AUSE / AUSE_random (1 = no better than random).

**Informative uncertainty (for Claim C), all three required:**
- seed-mean ρ ≥ 0.3;
- the pooled CI for ρ excludes 0;
- the pooled CI upper bound of AUSE / AUSE_random is < 0.8 ("clearly below random" = at least 20 % better than random).

## 3. Overall Claim C verdict (3 seeds, validation; test only after TEST_LOCK)

- **Supported:** Tiny-S DDIM-1 is better than Regression-S on Chamfer **or** HD95 **or** BR-MAE (pooled 3-seed two-stage CI excludes 0 in Tiny-S's favour), **or** the uncertainty is informative (§2).
- **Falsified** (negative result reported): Regression-S ≥ Tiny-S on all three (each point estimate favours regression or the CI includes 0) **and** the uncertainty is not informative.
- **Inconclusive:** otherwise. The report then says so and does not claim equivalence: no equivalence margin has been defined.

**Multiplicity:** with three geometry metrics and an "or" rule, the chance of a false "supported" exceeds 5 %. Each CI is reported as is, and so is the number of tests. A Holm-adjusted version (3 tests) is added as a robustness line.

## 4. Implementation (CPU only; no TPU cost)

**Script:** `radar_ldm/scripts/claim_c_cpu.py`.
- It reuses evaluate.py's data path, model loading (EMA weights), AE decoder and `frame_metrics` inputs.
- It writes per-frame CSVs (BR-MAE and BR-OccErr per δ and τ; ρ and AUSE ratio per frame) plus `eval_meta.json` with the checkpoint sha256.

**Checkpoints:** copied from the bucket during the E1 and E2 sessions (sha-verified).
- Regression-S: s0 `ckpt_final`, s1, s2.
- Tiny-S: s0 `ckpt_step30000` (local), s1, s2.

**Test split:** not touched (the loader enforces TEST_LOCK).

## 5. Code verification (2026-11-13; not results)
- **Unit tests (synthetic):** discontinuity placement is correct with no image-border wrap-around; AUSE ratio is 0 for a perfect ranking, ≈ 1 for a random one and > 1 for an inverted one; Spearman behaves as expected.
- **Smoke run on Tiny-S seed 0 only** (first 64 validation frames, K = 8, CPU):
  - The deployed draw reproduces the TPU full-validation evaluation (per-frame range MAE differs by ≤ 0.0026 m, mean 0.0007 m: CPU vs TPU float differences).
  - Runtime is 24 s for 64 frames, so ≈ 32 min per Tiny-S checkpoint over the full split.
- **Disclosure:** the smoke output printed the values of **one frame** (BR-MAE and the uncertainty columns). No aggregate over frames, no Regression-S value and no comparison was computed before this addendum was submitted for approval.
