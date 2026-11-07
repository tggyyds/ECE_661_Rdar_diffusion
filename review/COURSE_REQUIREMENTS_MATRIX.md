# COURSE_REQUIREMENTS_MATRIX.md

Source of truth: the submitted proposal (`Project_Lightweight_Radar_Diffusion_Proposal.pdf`).
Status date 2026-11-06. Status legend:
**VERIFIED** = checked on disk/metadata today · **EXISTS-OLD** = code exists in `~/Lotus-range-aware-v2` (reusable after review, not yet ported/tested on TPU) · **TODO** = not started · **UNVERIFIED** = assumption not yet checked.

Planned new repo: `~/ece661/radar_ldm/` (module names below are planned paths).

## Basic requirement 1 — Radar-conditioned latent DDPM training pipeline

| # | Proposal requirement (verbatim intent) | Code module | Experiment | Figure/Table | Status |
|---|---|---|---|---|---|
| 1.1 | Paired data: cascade power/Doppler cube 128×32×128 | `data/coloradar.py` (port of `radar_lidar/range_image_dataset.py`) | all | F3, F4 | **VERIFIED**: npz holds `radar_power`, `radar_doppler` fp16 [128,32,128] |
| 1.2 | LiDAR spherical range image, occupancy + normalized range, 1×128×512, inside radar FoV | same | all | F3 | **VERIFIED**: `lidar` fp16 [1,128,512] + `lidar_mask`; FoV az ±78.3°, el ±73.0°; range normalized by 7.5897 m |
| 1.3 | Time-synchronized | — | — | F4(d) | **VERIFIED with caveat**: nearest timestamp, no motion compensation, median 23 ms, max 50 ms |
| 1.4 | Exclude duplicated radar frames | `duplicate_radar_report.json` consumer | all | F4 caption | **VERIFIED** report exists: 10 frozen blocks, 634 affected samples; EXISTS-OLD exclusion logic |
| 1.5 | Train a small LiDAR AE → 4×16×64 latent | `models/lidar_ae.py` (from `radar_lidar/lidar_autoencoder.py`), `train_ae.py` | E-AE | F5, F6, T1 (oracle row) | EXISTS-OLD code (2.36 M params, calculated); old weights trained on GPU — **must retrain on TPU** |
| 1.6 | Forward noising on latent | `diffusion/schedule.py: q_sample` | unit test | F7 | TODO |
| 1.7 | ≥2 schedules (linear, cosine) | `diffusion/schedule.py` | E-SCHED | F8, F12, T2 | TODO |
| 1.8 | Utility to sample noised latent at any t | `q_sample(x0, t, noise)` | unit test | F7 | TODO |
| 1.9 | Sinusoidal t-embedding → small MLP → injected into denoiser | `models/unet.py` (FiLM scale-shift per ResBlock) | all | F1/F2 | TODO (prototype in `review/tools/arch_profile.py`) |
| 1.10 | Radar encoder: Conv3D over [power, power×Doppler] + learned range collapse | `models/radar_encoder.py` | all | F1, F15 | EXISTS-OLD (`range_aware_condition.py`), to be slimmed; prototype calculated 0.50 M / 4.68 GMAC |
| 1.11 | Multi-scale radar features into tiny U-Net via zero-init residual convs | `models/unet.py` injections | all | F1 | TODO (prototype exists) |
| 1.12 | Denoiser predicts x₀; compare with ε-prediction | `diffusion/param.py` | E-SCHED (2×2) | F12, T2 | TODO |
| 1.13 | Loss: latent + occupancy Tversky + masked range Huber + spherical normal + truncated Chamfer | `losses/geometry.py` (port of `range_image_loss_v3.py`, fixed-size Chamfer) | all | F9 | EXISTS-OLD; **XLA-compat UNVERIFIED** (old Chamfer samples variable index sets) |
| 1.14 | EMA of weights; sample with EMA | `train/ema.py` | all | F9 (EMA vs raw) | TODO |

## Basic requirement 2 — DDPM sampling

| # | Requirement | Module | Experiment | Figure/Table | Status |
|---|---|---|---|---|---|
| 2.1 | Stochastic ancestral sampling using x₀ prediction → posterior mean/variance | `diffusion/samplers.py: ddpm_sample` | E-EVAL | F12 (dashed ref), F11 marker | TODO; unit-test against `diffusers.DDPMScheduler` on CPU |
| 2.2 | Same radar frame conditions every step | encoder called once, features reused | — | F15 | TODO |
| 2.3 | Decode with AE, back-project to 3-D point cloud | `geometry/backproject.py` (from `radar_lidar/geometry.py`) | — | F16 | EXISTS-OLD |
| 2.4 | Use EMA weights for best samples | — | — | F9, T1 | TODO |

## Basic requirement 3 — DDIM sampling

| # | Requirement | Module | Experiment | Figure/Table | Status |
|---|---|---|---|---|---|
| 3.1 | Deterministic DDIM, far fewer steps | `samplers.py: ddim_sample(eta=0)` | E-EVAL | F12, F13 | TODO; unit-test vs `diffusers.DDIMScheduler` |
| 3.2 | Variable budgets 1, 2, 5, 10, 50; 1 step = direct x₀ from pure noise | same; t-grid documented | E-EVAL | F11–F13 | TODO |
| 3.3 | Measure accuracy–latency trade-off | `bench/latency.py` | E-PROF | F11, F13, F15 | TODO |

## Basic deliverables

| # | Deliverable | Where | Status |
|---|---|---|---|
| D1 | Training logs + loss curves | TensorBoard → `results/*/scalars.csv` | F6, F9 · TODO |
| D2a | Range-image + point-cloud grids (radar / prediction / GT), DDPM full budget, EMA | `figures/scripts/F16…` | F16 + appendix DDPM grid · TODO |
| D2b | Same with DDIM at several budgets | appendix grid | TODO |
| D2c | Occupancy IoU, Chamfer, Hausdorff, F-score@0.25 m | `eval/metrics.py` (port of `evaluate_radar2lidar_ablation_v2.py` metric block; Chamfer = ½(mean p→g + mean g→p), unsquared, metres — **VERIFIED in old code**) | T1 · TODO |
| D2d | Radar vs zero / shuffled radar ablation | E-ABL | F18, T1 · TODO |
| D2e | Parameter count + inference latency | E-PROF | F14, F15, T1 · params calculated, latency TODO |
| D3 | Documentation: hyperparameters + commands for training and sampling | `radar_ldm/README.md`, `configs/*.yaml` | TODO |

## Optional requirement — Temporal multi-frame conditioning

| # | Requirement | Module | Experiment | Figure | Status |
|---|---|---|---|---|---|
| O.1 | 3 or 5 consecutive radar frames | `data/temporal.py` (from `temporal_range_image_dataset.py`) | E-TEMP3 (P0), E-TEMP5 (P1) | F19 | EXISTS-OLD; **old SD2-initialized runs v5/v6 used future frames (offsets [−1,0,1], [−2..2]) — new design is causal (t−2,t−1,t)** |
| O.2 | Aligned to current frame by ego-pose | warp module | E-TEMP3; E-TEMP3-noalign (P1) | F19 | EXISTS-OLD; pose = ColoRadar `groundtruth_poses.txt` (**oracle pose** — must be stated) |
| O.3 | Learned per-frame weights | fusion module | E-TEMP3 | F19 inset | TODO |
| O.4 | Frame dropout | training aug | E-TEMP3 (eval with dropped frames is free) | F19 | TODO |
| O.5 | Measure gain over single-frame | E-TEMP3 vs M-S | F19, T1 | TODO |

## Success criteria stated in the proposal (Heilmeier section)

| Criterion | How it is tested | Risk / note |
|---|---|---|
| Table comparing schedules, parameterizations, DDIM budgets **on the test split** | T2 (selection on val, one test pass) | none |
| Clearly beats zero- and shuffled-radar | F18 with frozen thresholds | Old SD2-initialized runs: zero/shuffle much worse — encouraging but not our model |
| Approaches a large pretrained-diffusion baseline | SD2-Radar-Large (single-frame, causal) re-evaluated on test on TPU | **SD2-Radar-Large is a fixed-t (t=999) single-step model initialized from SD2 — a "pretrained-diffusion-initialized predictor", not a multi-step diffusion sampler. Must be described exactly so.** Its checkpoints were trained on GPU before this course; inference only on TPU. |
| Runs faster than the radar frame rate | latency vs 200 ms (radar 5.0 Hz, **measured** from timestamps) | The bar is low: almost any model incl. SD2-Radar-Large is likely to pass on an accelerator. Not sufficient evidence of a lightweight advantage — supplemented with GMAC, memory, params, CPU latency. |
| "with a small fraction of its parameters" | F10, T1 | Tiny-S ≈ 3.3 M inference params vs SD2-Radar-Large ≈ 925 M (calculated) |

## Ambiguities / contradictions in the proposal (flagged, not silently rewritten)

1. **"radar point cloud enhancement" / "sparse radar points"** vs input that is a dense resampled heatmap (99.2 % non-zero cells). The input is not a point cloud. Wording in the report: "radar heatmap → dense LiDAR-like point cloud"; B0 provides the sparse-point reference.
2. **"Consecutive frames"** does not specify causal. We adopt causal (past + current) for a real-time claim and flag the old non-causal SD2-initialized runs (v5/v6/v7).
3. **"1 step equals direct x₀ prediction from pure noise"** — only true for x₀ (or v) parameterization. For ε-prediction a 1-step DDIM is a poor x₀ estimate; T2 will show it, and the text must not imply equivalence.
4. **"Use EMA weights for the best samples"** — we will report EMA and non-EMA and select by val, not assume EMA wins.
5. **"Approach a large pretrained-diffusion baseline"** — see table above; the only large model available is single-step SD2-Radar-Large (Lotus-style recipe).
6. **5-week plan in proposal vs 4-week execution window** (11/06–12/03).
7. **"Hausdorff distance"** — max-Hausdorff is dominated by single outliers; we report HD and HD95 (the proposal names only HD).
9. **"Inside the radar field of view"** (1.2): the radar heatmap spans ±73° elevation, but the LiDAR observes only −16.2°…+17.1° in its own frame. About 65.5 % of the 128×512 target is therefore never observable (FOV_AUDIT.md). Shapes are kept. Supervision and evaluation are restricted to observed pixels (V = POS ∪ FAR), and the report states that the 3-D target is a ≈33–50° vertical band in which the radar has ≈2–3 physical elevation resolution cells.
8. Proposal states AE input "2×128×512" in one place and "1×128×512 (occupancy + normalized range)" in another — both are consistent if read as 2 channels (occupancy, range) on a 128×512 grid; the stored file is 1 range channel + 1 mask channel.
