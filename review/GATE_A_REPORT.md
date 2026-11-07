# GATE_A_REPORT.md — LiDAR autoencoder (J2) and readiness for diffusion

Date 2026-11-07. Run `j2_ae_v1_s0`.
Artifacts: `gs://<bucket>/runs/j2_ae_v1_s0/`, mirrored in `results/runs/j2_ae_v1_s0/`. Frozen AE: `ae_v1_frozen.pt`, sha256 `af7fcd9f…6e2e`.
Labels: [M] measured · [S] estimate.

## 1. What ran
AE-v1 (LidarAutoencoder base 32, 2.36 M params; 2×128×512 → 4×16×64):
- 20 000 steps, batch 32, AdamW (2e-4, cosine), **fp32**, 0.80 h of training at **0.118 s/step [M]**
- TPU v6e-1, europe-west4-a flex, session 1.43 h, **$1.94 [M]**
- Recipe per DATA_PROTOCOL §7: hole-filled encoder input; BCE + Tversky on V; masked Huber + normal on OCCUPIED
- Final code: commit `9a3af76`

Failures fixed inside the session (all logs kept in the bucket):

| Attempt | Failure | Root cause (bisected on the TPU) | Fix |
|---|---|---|---|
| 1, 2 | SIGSEGV stack overflow in an XLA compiler thread at the first step (batch 32); `ulimit -s 512 MB` did not help | **input gradient of strided convolutions** (block 0 alone trains; block 0 + stride-2 conv crashes). The J0 "batch 8" conclusion was wrong: the crash is graph-dependent, not batch-dependent | `radar_ldm/xla_compat.py`: exact rewrite of a strided conv as a stride-1 conv followed by subsampling (max \|Δ\| = 0.0; same parameters) |
| 3 | NaN at step 100 | first suspected: d‖n‖/dn at n = 0 in normals → fixed anyway (explicit cross, `rsqrt(‖n‖² + ε)`); NaN persisted | — |
| 4 | NaN at step 82 even without the normal loss | **bf16 autocast** (fp32 run stable for 150+ steps; bf16 without normals NaN at step 82) | AE trained in fp32; `--precision` flag; a non-finite-loss guard now stops runs immediately |

## 2. Results

**Full validation, TPU, 5 176 frames [M]**

| Metric (threshold 0.5) | AE-v1 | Gate G2 |
|---|---|---|
| OR-IoU on V | **0.9991** | ≥ 0.88 ✅ |
| Range MAE on OCCUPIED | **0.0786 m** (RMSE 0.209 m) | ≤ 0.12 m ✅ |
| Original-protocol IoU (no band crop; continuity only) | 0.360 | — |
| UPF (no band crop) | 0.639 | — |

For reference, the old AE scored range MAE 0.093 m under its own protocol.

**Validation subset diagnostics, CPU, 240 frames (30 per sequence, seeded), WITH the static band crop [M]**
- OR-Chamfer **0.045 m**, OR-HD95 0.147 m, OR-HD 1.02 m, **OR-F@0.25 0.987**, 0 empty predictions.
- UPF (in band) **0.286**:
  - HOLE 0.142: inpainting of sampling gaps, intended
  - FAR-rejected 0.032
  - no-return 0.112
- **52 % of all raw predicted occupancy lies outside the static LiDAR band.** The masked loss never supervises those rows, so the decoder fills them. That is why the uncropped UPF is 0.64 and the original-protocol IoU only 0.36.
  - The static crop removes this at inference (allowed: calibration-derived).
  - It must be stated in the report and visible in the qualitative figures.

**Latent re-check, DATA_PROTOCOL §7 pre-registered acceptance (CPU, 240 validation frames) [M]**

| Criterion | Old AE | AE-v1 | Pass? |
|---|---|---|---|
| Decoded occupancy at fillable HOLE pixels (from the hole-filled input) ≈ OCCUPIED level | 0.30 (from raw input) | **0.989** vs 0.999 at OCCUPIED | ✅ |
| Relative latent change when HOLEs are filled < 5 % | 38 % | **23.6 %** | ❌ |
| Out-of-band latent rows constant | std 0.117 (in-band 0.256) | std 0.092 (in-band 0.216) | ✗ (not constant) |

How to read the failed criterion:
- Diffusion targets are **always** encoded from the hole-filled input, so the encoder's sensitivity to unfilled holes never enters a target.
- The out-of-band latent cells are excluded from the diffusion latent loss (band-row restriction, DATA_PROTOCOL §7.3).
- The criterion was pre-registered, however, so accepting AE-v1 is your decision (§4).

**Latent statistics for standardisation (train subset, 2 048 frames):** mean (0.014, 0.027, −0.009, −0.035), std (0.214, 0.177, 0.208, 0.166).

## 3. Budget [M]
- J2 attempts: $0.11 (us-east5-b on-demand failure) + $1.94 (europe flex) = **$2.04**.
- Total project spend: **$3.83**. **Available: $146.17** (broker quote).
- Dataset upload to the bucket: 476 s.
- Per-session staging of train+val from europe-west4-a: 45 GB in 336 s; cross-region egress billing still UNVERIFIED.

## 4. Decisions for you
1. **Accept AE-v1 as the frozen AE?** Recommended: **yes, with the deviation documented** (criterion 2 failed for a sensitivity that never enters the targets; G2 passes clearly).
   - Alternative: retrain J2b with hole-augmentation consistency (random extra holes, loss on latent difference). ≈ $2, ≈ 1.5 h, no guarantee of reaching < 5 %.
2. **Gate B request — J4 (Tiny-S, x₀ + cosine, seed 0):**

| Item | Proposal |
|---|---|
| Steps | 30 k, batch 32, fp32 (bf16 diverged in J2; diffusion bf16 untested) |
| Learning curve | checkpoints kept at 5 k / 10 k / 15 k / 20 k / 25 k / 30 k; validation every 2.5 k (512 validation frames, EMA weights, DDIM-1 and DDIM-5, OR-IoU / range MAE / UPF) |
| Step time | **unknown in fp32 [S: 0.4–0.8 s]**; J0 bf16 full step was 0.61 s |
| Session | ≤ 7 h, one session, capacity order as before |
| Max quote | **≤ $9.45 flex** (7 h) / ≤ $18.90 on-demand only if flex is unavailable (I would ask before on-demand) |
| Stop rules | measure step time over the first 500 steps → if 30 k projects beyond 6.3 h, set max_steps to fit and keep the preserved checkpoints; NaN guard; watchdog at reservation − 5 min |
| Deliverable | Gate B report: learning curve 5 k → 30 k, DDIM-1/5 validation quality, step decision for later runs, measured fp32 step time, revised budget |

3. **Optional engineering approval:** cache AE-v1 latents of the hole-filled GT once per frame (exact; removes the AE encode from every diffusion step). Not required for J4.

J3 (SD2-Radar-Large evaluation) is **not** requested yet: its TPU inference adapter is still being written and CPU-tested.
