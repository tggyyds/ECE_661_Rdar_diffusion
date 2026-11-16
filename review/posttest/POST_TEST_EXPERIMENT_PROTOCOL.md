# Post-test supplementary experiment protocol

**Written 2026-11-16, before any result of these experiments was inspected.** The CPU sampling run had been launched, but none of its outputs had been read, apart from the 32-frame reproduction pilot.

**What these experiments are and are not.**
- They are **post-test supplementary experiments**. They are **not pre-registered** in the sense of the frozen test protocol. They are **validation-only**, and they **do not belong to the Criterion A or Claim C hypothesis family**.
- They cannot change any frozen result, verdict, checkpoint, figure or manifest.
- The test split is never staged, loaded or evaluated:
  - `posttest_sampling_eval.py` refuses any split other than validation;
  - `TemporalRadarLidarLatentData` refuses `test`;
  - the TPU launcher aborts if a test sequence is staged.

## 1. Common evaluation (all experiments)
- **Frames.**
  - Inference runs on all 5 176 validation frames, in the frozen order with batch 32.
  - **Primary reporting set: the 4 664 held-out validation frames**, i.e. those not in the 512-frame selection subset.
  - The 512 selection frames may be used only to choose a sampling budget (§3).
- **Thresholds.**
  - τ* = 0.70, frozen and identical for every model; reported as primary.
  - τ = 0.5, reported for continuity with F23.
  - No new threshold selection.
- **Metrics.** The frozen per-frame code (`train_ldm._host_metrics`, `radar_ldm/metrics.py`): OR-Chamfer, OR-F@0.25, OR-IoU, OR-HD95, range MAE, UPF, empty rate.
- **Noise.** z_T comes from `torch.Generator(1234)` with one draw per batch, exactly as in the frozen evaluations, so every configuration of a model starts from the same z_T per frame. DDPM per-step noise comes from a separate generator seeded `20261116 + batch index`.
- **Weights.** EMA, as in every frozen evaluation.
- **Statistics.**
  - 95 % percentile sequence-cluster bootstrap over the 8 validation sequences, 2 000 resamples, with paired differences between configurations or models on identical frames.
  - With several seeds: the two-stage bootstrap over sequences × seeds.
  - Frames are never treated as independent.
  - A CI that contains 0 is not equivalence.
  - **Single-seed results are reported as single-seed and are not generalised.**
  - No multiplicity correction is applied (descriptive, supplementary analyses); this is stated wherever p-values appear.
- **Reproduction gate.** For the frozen Tiny-S checkpoints, the DDIM-1 and DDIM-5 rows of the new CPU run must reproduce the frozen TPU full-validation per-frame values up to float arithmetic. The pilot gave |ΔOR-CD| ≤ 0.9 mm on 32 frames. If this gate fails on the full run, no new number from that run is reported.

## 2. B2 + B3: DDPM-1000 and DDIM through 50 steps (frozen Tiny-S, CPU, free)
- **Models.** Tiny-S seeds 0, 1 and 2, frozen checkpoints, with SHA-256 verified against `FINAL_TEST_FREEZE.json`.
- **Configs.**
  - DDIM 1, 2, 5, 10, 50 (η = 0, trailing).
  - DDPM-1000 (ancestral, fixed-small posterior variance).
  - The sampler code and the clamp are as frozen: no x₀ clamp for x₀ models.
- **Reported.**
  - Per seed and pooled (two-stage), every metric, at τ* and τ 0.5.
  - Paired differences of every config vs DDIM-1.
  - Range-image and BEV point-cloud galleries of the 8 pre-listed gallery frames (fixed in the launch scripts before any result), with **all 8 shown** (no selection).
- **Latency.**
  - DDIM 1/2/5/10/50: the existing TPU measurements.
  - DDPM-1000: TPU measurement in the temporal session if approved. Otherwise reported as not measured, with the calculated GMAC (325 per frame) only.
  - CPU wall times are recorded but are **not** latency results.
- **Interpretation rule.** The step-budget trade-off is described as measured. No budget is "selected" for the frozen model, which stays DDIM-1.

## 3. B1: ε-prediction vs x₀-prediction (TPU training; CPU evaluation)
- **New run.** `pt_tinys_eps_cos_s1` uses the arguments of the frozen `j4_tinys_x0cos_s1` run, with `--param eps` as the only change.
  - Same: seed 1 (identical initialisation, data order and t/noise draws), width 32, cosine schedule, batch 32, 30 000 steps, AdamW 2e-4, warm-up and cosine decay, EMA 0.999 from step 1 000, `--opt_device_scalars`, fp32, frozen AE.
  - Memory guard v2 instead of v1-ema. It only affects when a run is stopped, not the training numerics.
- **Loss changes, exactly** (as implemented in `train_ldm.py` before the test):
  1. Latent term ‖ε̂ − ε‖² on the 6 in-band latent rows, instead of ‖x̂₀ − z₀‖². Same weight λ = 1.
  2. The geometry losses (BCE, Tversky, 5·Huber, 0.2·normal, 0.1·Chamfer) are computed on the decoded x̂₀ = (z_t − √(1−ᾱ_t) ε̂)/√ᾱ_t, clamped to [−6, 6].
  3. Every geometry term is multiplied by the batch-mean min(1, SNR(t)), because x̂₀ from ε is unreliable at low SNR.

  Nothing else changes.
- **Sampling.**
  - DDIM 1/2/5/10/50 and DDPM-1000, with the same z_T as x₀ s1.
  - **x̂₀ is clamped to [−6, 6] at every step for the ε model** (the training clamp).
  - With the cosine schedule ᾱ₉₉₉ = 2.4·10⁻⁹, so a 1-step ε sample amplifies prediction error by ≈ 2·10⁴. One-step ε sampling is expected to be degenerate, and is reported as measured.
- **Comparison.**
  - Primary: ε-cos s1 vs the frozen x₀-cos s1 at **each** budget, paired on the held-out frames.
  - Headline: each model's best budget, chosen by mean OR-F on the 512 selection frames at τ* (as for τ*), then reported on the held-out frames.
  - Context: the 3-seed spread of x₀ Tiny-S (s0–s2) shows the seed-to-seed variation of a single run.
- **Also reported.**
  - Training curves: trainer validation every 2 500 steps.
  - Training time, s/step and device memory, from the run logs.

## 4. Noise schedule: linear vs cosine (TPU training; CPU evaluation)
- **New run.** `pt_tinys_x0_lin_s1` is identical to `j4_tinys_x0cos_s1` except `--schedule linear` (β 1e-4 → 0.02, T = 1000; ᾱ₉₉₉ = 4.0·10⁻⁵).
- **Evaluation and reporting.** Exactly as §3, with x₀ parameterisation and no clamp.
- **Not run.** ε-linear (the fourth cell of a 2×2) is not part of the minimum plan.

## 5. Optional requirement: temporal multi-frame conditioning (TPU training; CPU evaluation)
- **Design** (`radar_ldm/temporal.py`; planned in REVISED_RESEARCH_PLAN §3 before the test, implemented now):
  - **Frames:** causal K = 3 ({t, t−1, t−2}, same sequence).
  - **Past frame validity:** a past frame is valid only if:
    - it exists;
    - it is not in a duplicated-radar block;
    - both poses are valid;
    - 0 < Δt ≤ 0.5 s per step.

    Invalid frames are masked out.
  - **Shared encoder:** the unchanged Conv3D encoder computes each frame's 3-D feature volume [64, 16, 16, 64].
  - **Alignment:** past volumes are warped into the current radar frame with the **oracle** ColoRadar ground-truth poses, using trilinear interpolation.
  - **Fusion:** a softmax over 3 learned per-offset logits, masked per voxel by validity and warp coverage.
  - **Frame dropout:** p = 0.2 per past frame during training.
  - **Unchanged:** the range collapse, pyramid, U-Net, AE, losses and sampler.
  - **Extra parameters:** 3.
- **Verification (CPU, `tests/test_temporal.py`, 10/10 pass).**
  - The gather-based warp equals `grid_sample`.
  - Identity transform → identity.
  - Yaw → the expected azimuth shift.
  - All-past-invalid and repeated-current-frame inputs → output identical to the single-frame model.
  - Gradients reach the fusion logits and the past frames.
  - Causality / same-sequence / test-refusal checks.
  - **On real TRAIN pairs (|yaw| > 8°), pose warping increases past-to-current radar correlation** (24 pairs: 0.613 → 0.662, improved in 79 % with the chosen azimuth sign; the opposite sign lowers it to 0.513). This fixes the cube azimuth sign, which is also the LiDAR column convention.
- **New run.** `pt_tinys_tmp3_s1` = `j4_tinys_x0cos_s1` + `--temporal_frames 3 --temporal_mode aligned --frame_dropout 0.2`.
- **Evaluation** (held-out validation, DDIM-1 and DDIM-5, τ*):
  - (a) temporal, aligned: **the primary result**;
  - (b) temporal model with past frames replaced by the current frame ("repeat"): isolates genuine past information;
  - (c) temporal model, no alignment (identity warp);
  - (d) temporal model with past frames dropped ("single");
  - (e) the frozen single-frame Tiny-S s1, paired.

  Ablations (b)–(d) are inference-only.
- **Primary claim test.** (a) − (e) and (a) − (b), paired, with sequence bootstrap CIs. Single seed, so this is stated as such, with the 3-seed spread of single-frame Tiny-S as context.
- **Static vs changing geometry.** Frames are split by ego motion over the window (oracle-pose translation and yaw between t−2 and t; tertiles fixed on the TRAIN split before evaluation). This is reported descriptively only: no reliable annotation of moving objects exists, so "changing geometry" means ego-motion only.
- **Cost.**
  - Parameters: +3.
  - GMAC: radar encoder × 3 (calculated).
  - TPU latency (DDIM-1, batch 1 and 32, recompute mode = upper bound for streaming).
  - Training s/step and device memory.
- **Not run.** Temporal-5 and a trained no-alignment model: inference ablation (c) covers alignment only partially, and this is stated.

## 6. Reporting rules
- Every new table, figure and file is labelled **"post-test supplementary, validation only"**.
- New results go to the Supplementary Material. The main paper keeps the frozen story; a one-sentence summary may be added only if it fits.
- **Required in the report text:**
  - Failed or incomplete runs (guard stops, skips) are reported.
  - Negative results are reported.
  - CPU wall time is never reported as latency.

## Amendment 1 (2026-11-16, written BEFORE any DDIM-2/10/50 or DDPM-1000 result was inspected) — requires the user's decision
**What happened.** The reproduction gate of §1, as pre-declared ("|ΔOR-CD| < 0.02 m per frame, mean < 1 mm"), **failed on its per-frame maximum** for the full seed-0 run:

| Config, τ | Max \|ΔOR-CD\| | Frames > 2 cm | Mean \|ΔOR-CD\| | Mean OR-CD (CPU / TPU) |
|---|---|---|---|---|
| DDIM-1, τ 0.70 | 0.062 m | 2 of 5 176 (0.04 %) | 0.48 mm | 0.23033 / 0.23023 m |
| DDIM-5, τ 0.70 | 0.044 m | 2 of 5 176 | 0.57 mm | 0.24126 / 0.24132 m |
| DDIM-5, τ 0.50 | 0.625 m | 2 of 5 176 | 0.70 mm | 0.24141 / 0.24138 m |

- **Outliers.** Every outlier is in the sparse outdoor sequence `outdoors_run7` (110–1 300 true positives). A one- or two-pixel threshold flip from CPU-vs-TPU float arithmetic changes the Chamfer distance of such a frame strongly. The same effect is in the frozen CPU-vs-TPU check `figures/data/F23_cpu_tpu_consistency.csv` (per-frame max up to 0.055 m).
- **The 99th percentile** of \|ΔOR-CD\| is 2.7–3.2 mm.

**All three seeds (final).** The original gate fails in 11 of 12 seed × sampler × τ cells: per-cell max |ΔOR-CD| is 0.014–0.625 m, mean |ΔOR-CD| is 0.45–0.70 mm, and 99.94–100 % of frames are within 2 cm. All 12 cells pass Amendment 1.

**Proposed amended gate.** The mean \|ΔOR-CD\| < 1 mm **and** ≥ 99.9 % of frames within 2 cm.
- The failed original gate is reported, not hidden.
- Under the original rule, the B2/B3 numbers would not be reported. They are therefore labelled "reported under Amendment 1 (pending approval)" until you decide.

**Decision (2026-11-16, user): Amendment 1 APPROVED.** The B2/B3 results (supp. §K.1) are reported under the amended reproduction gate. The failure of the original gate stays documented above.
