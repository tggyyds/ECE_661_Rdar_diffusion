# GATE_B_REPORT.md — J4 Tiny-S (x₀, cosine, seed 0)

Date 2026-11-09. Run `j4_tinys_x0cos_s0`.
Artifacts: `gs://<bucket>/runs/j4_tinys_x0cos_s0/`; logs and validation CSVs mirrored in `results/runs/j4_tinys_x0cos_s0/`.
Code: `7b73521` (training); OOM fix in `faefa97`.
Figure: F09 (`figures/out/F09_tinys_learning_curve.*`, data in `figures/data/F09_*`).
Labels: [M] measured, [S] estimate. All metrics: fixed 512-frame **validation** subset, EMA weights, τ = 0.5, static band crop, observed-region (OR) metrics. These are **not** full-scene 3-D accuracy. Test split untouched.

## 1. Steps completed: **15 000 of 30 000** (run stopped early — not converged; see §3)
Milestone checkpoints preserved in the bucket: `ckpt_step5000/10000/15000.pt`, `ckpt_latest.pt` (step 15 000), plus all 6 validation CSVs (2.5 k … 15 k).

## 2. Throughput [M]
| Item | Value |
|---|---|
| Steady full training step (fp32, batch 32, cached latents, masked geometry losses, EMA) | **0.226 s/step** (J0 measured 0.607 s in bf16 with online encoding; different precision and pipeline, so not a controlled comparison) |
| First-step compile | 123 s (11 compiled graphs, constant from step 100 on) |
| One validation (512 frames × DDIM-1, DDIM-5, zero-radar DDIM-1 + host metrics) | 362 s |
| Staging train+val (45 GB, us-east5 bucket → europe-west4 VM) | 347 s |

## 3. Stability
- **Early checks: 9/9 passed.**
  - AE frozen; AE checksum unchanged after training.
  - Same AE + preprocessing for train and validation.
  - Latent-row mask rows 6–11.
  - Masks change the geometry loss.
  - Losses and gradients finite.
  - Timesteps and noise vary.
  - No recompilation between steps 100 and 500.
  - fp32 step time measured.
- No NaN; no compiler crash (the strided-conv rewrite was verified exact on the full graph on CPU, and it compiled on the TPU).
- **Failure: the training process was SIGKILLed (exit 137) right after the step-15 000 validation**, which points to host-RAM exhaustion.
  - **Root cause (my bug, high confidence, not directly observed on the TPU):** the trainer created a new DataLoader with persistent workers every epoch and every validation. Under `MpDeviceLoader` the old workers, each caching latents (≤ 0.5 GB) and mask bit-planes (≈ 0.7 GB), were not released. 8 workers × ~16 epochs ≈ 150 GB against 172 GB of RAM. Step 15 000 = epoch 16.3.
  - **Fix (`faefa97`):** train and validation loaders are created once and re-iterated. Host-RAM telemetry (available GB, process count) is logged every 100 steps, with a guard that checkpoints and stops cleanly below 20 GB. CPU-tested; **TPU confirmation pending** (the next run's telemetry will show it).

## 4–7. Learning curve and validation results [M] (F09)

| Step | DDIM-1 OR-IoU | DDIM-1 OR-CD (m) | DDIM-1 OR-F@0.25 | DDIM-1 OR-HD95 | DDIM-1 range MAE / p95 (m) | DDIM-1 UPF | DDIM-5 OR-CD | DDIM-5 OR-F@0.25 | zero-radar OR-CD | zero-radar OR-F |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 500 | 0.889 | 0.369 | 0.550 | 1.376 | 0.690 / 2.06 | 0.265 | 0.365 | 0.544 | 1.003 | 0.160 |
| 5 000 | 0.916 | 0.288 | 0.651 | 1.143 | 0.550 / 1.74 | 0.266 | 0.302 | 0.621 | 1.861 | 0.035 |
| 7 500 | 0.924 | 0.262 | 0.686 | 1.061 | 0.515 / 1.66 | 0.266 | 0.276 | 0.651 | 2.480 | 0.021 |
| 10 000 | 0.930 | 0.248 | 0.707 | 1.014 | 0.491 / 1.58 | 0.267 | 0.265 | 0.668 | 2.735 | 0.015 |
| 12 500 | 0.933 | 0.239 | 0.719 | 0.980 | 0.477 / 1.55 | 0.267 | 0.256 | 0.680 | 2.454 | 0.020 |
| **15 000** | **0.935** | **0.232** | **0.729** | **0.948** | **0.471 / 1.55** | 0.268 | 0.251 | 0.686 | 2.709 | 0.014 |

Empty-prediction rate: 0 for DDIM-1/5 at every step (zero radar: ≤ 2.1 %).
Uncertainty: shaded bands in F09 are sequence-level bootstrap 95 % CIs over the 8 validation sequences, single seed. At 15 k, DDIM-1 OR-F@0.25 CI ≈ 0.64–0.80.

Observations:
- **Converging but not converged.** OR-CD fell 0.369 → 0.232 m. The last interval (12.5 k → 15 k) still improved it by 3 %. The pre-registered "15 k vs 30 k within 2 %" decision cannot be made without the second half of the run.
- **DDIM-5 is consistently worse than DDIM-1** (15 k: OR-CD +0.019 m, range MAE +0.14 m, OR-F −0.043). For this x₀-parameterised model, more DDIM steps have not helped. This bears directly on Claim B/B′ and will be studied in the evaluation (noise sensitivity, DDPM-1000).
- **Radar conditioning is used strongly (G3 pass).** Zero radar gives OR-CD 2.71 m vs 0.232 m, a 0.086× ratio (gate: ≤ 0.5×), and OR-F collapses to 0.014. UPF also rises to 0.56 without radar.
- **No excess occupancy in UNKNOWN regions so far.** UPF is stable at ≈ 0.27, similar to the AE oracle's in-band UPF (0.286, Gate A).
- **Range-error outliers:** the p95 absolute range error per frame (1.55 m) is ≈ 3× the mean (0.47 m), so errors are heavy-tailed. Reported alongside MAE; per-frame values are in the CSVs.
- **Not yet comparable to SD2-Radar-Large.** Its numbers must be recomputed under the same OR protocol (J3); old-protocol numbers are not used.

## 8. Latent cache
- **Correctness:**
  - CPU: cached vs online encoding identical (max |Δ| = 0.0, 64 frames, train and validation).
  - TPU online encoding differs from the cache by up to 0.013 (mean |z| = 0.15). Most likely cause: TPU reduced-precision matmul/conv defaults. So the CPU-built cache is the *more* exact target.
- **Manifest:** AE hash, obsmask, dataset and code hashes, plus an invalidation rule.
- **Build cost:** 178 s on local CPU.
- **Measured benefit: not isolated.** No same-precision online-encoding J4 step was timed, so I do not claim a speed-up number.

## 9. Spend [M]
- J4 capacity attempts: us-east5-a flex and us-east5-b flex failed, $0.
- J4 session: europe-west4-a flex, 1.77 h, **$2.39**.
- **Total project spend $6.21; available $143.79.**

## 10. Assessment
Tiny-S trains stably and **is converging, not underfitting badly**: OR-F@0.25 0.73 at 15 k and still rising. It **clearly uses the radar**. Two open questions: whether 30 k is needed, and why multi-step DDIM is worse than DDIM-1.

## 11. Recommended training duration
Resume J4 from `ckpt_latest` (15 k) to 30 k.
- Cost ≈ 15 k × 0.226 s = 0.94 h + 6 validations × 0.1 h + setup/staging/compile 0.25 h ≈ **1.8 h [S]**.
- This (a) completes the learning curve and decides 15 k vs 30 k for all later runs by the pre-registered 2 % rule, and (b) confirms the OOM fix on the TPU.
- Until then, the default for later runs is **15 k steps**, with all comparisons at matched steps.

## 12. Updated plan and costs (from measured rates)
- A 15 k run ≈ 0.94 h of training + validation (5 k-step interval: 3 × 0.1 h) + 0.25 h overhead ≈ **1.5 h ≈ $2.0 flex**.
- A 30 k run ≈ 2.9 h ≈ $3.9.

| Job | Content | Est. |
|---|---|---|
| J4-resume | Tiny-S 15 k → 30 k | 1.8 h, $2.4 |
| J3 | SD2-Radar-Large on validation (OR protocol) + latency; adapter CPU-parity-exact. Needs a one-time 3.5 GB weight upload | ≈ 1 h, $1.4 |
| J5/J6 | Tiny-S seeds 1–2, Regression-S seeds 0–2 | 5 runs, ≈ $10–20 |
| J8 / J9 | Tiny-L; x₀-linear, ε-cosine, ε-linear | 4 runs, ≈ $8–16 |
| J10 / J10b | Temporal-3 (encoder ×3, est. 0.35 s/step [S]); elevation-collapse | ≈ $5–9 |
| J11 | Full evaluation incl. DDPM-1000, TEST_LOCK, test pass, profiling | ≈ 4–6 h, $5–8 |
| **P0 total** | | **≈ $32–58 [S]**, well inside $143.79 minus the $30 reserve |

## Gate C request (next bounded batch)
**One europe-west4-a flex session ≤ 4 h, quote ≤ $5.40:**
1. **J4-resume** to 30 k: same configuration, resumes from the bucket checkpoint; host-RAM telemetry must stay flat.
2. **J3** SD2-Radar-Large validation evaluation (OR protocol, τ sweep on validation, correct/zero/shuffle) + batch-1 latency. Evaluation only; weights unmodified.

Stop rules:
- watchdog at reservation − 5 min
- RAM guard
- NaN guard
- if J4-resume is not done by 3 h, skip J3 and stop
