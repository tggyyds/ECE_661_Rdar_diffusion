# REVISED_RESEARCH_PLAN.md

Status date 2026-11-06. Supersedes the plan discussed in chat on the same day. Proposal commitments are preserved; every deviation is listed in §9.

## 1. Research questions and pre-registered claims

Main question: *Can a lightweight radar-conditioned latent diffusion model retain competitive 3-D reconstruction quality while substantially reducing parameters, compute (MACs), device memory and latency?*

| Claim | Test | Supported if (pre-registered, evaluated on **test** after val-only selection) | Falsified if |
|---|---|---|---|
| **A — lightweight architecture** | Tiny-S / Tiny-M / Tiny-L (same family) + SD2-Radar-Large (external, 925 M) | Tiny-S Chamfer ≤ 1.15 × SD2-Radar-Large Chamfer **and** F@0.25 ≥ SD2-Radar-Large − 0.05, with ≥ 5× fewer GMAC/frame and ≥ 100× fewer params; and Tiny-L improves on Tiny-S by < 10 % Chamfer (diminishing returns) | Tiny-S Chamfer > 1.30 × SD2-Radar-Large, or Tiny-L beats Tiny-S by > 20 % (then "lightweight" costs real accuracy; report as a trade-off, not an advantage) |
| **B — efficient sampling** | DDIM {1,2,5,10,50} and DDPM-1000 on the same checkpoints | For x₀-param, best DDIM budget ≤ 5 is within 5 % Chamfer of the best of all budgets incl. DDPM-1000, at ≥ 5× lower latency | Quality requires ≥ 10 steps (then the sampler is the bottleneck) |
| **B′ — what does "few steps" mean here?** | Three separate measurements on a pre-registered 1 000-frame val subset (test only after TEST_LOCK): (i) **noise sensitivity** — K = 8 initial-noise realizations per frame at each DDIM budget, per-pixel std of occupancy prob and range, and the spread of per-frame Chamfer across seeds; (ii) **comparison with matched Regression-S** (deterministic, std = 0 by construction) at equal compute; (iii) **error correlation** — Spearman ρ(std, abs error) per pixel and AUSE sparsification curve | Report the three quantities as they are. Interpretation rule: diversity that tracks error (ρ ≥ 0.3, AUSE clearly below random) shows the stochastic sampler carries information the regressor lacks | **Near-zero diversity alone is not proof that the noise input is ignored** — a correctly learned posterior can be sharp when the radar is informative. "Ignores noise" is concluded only if (i) is ≈ 0 **and** Tiny-S ≈ Regression-S on every metric **and** a direct probe (replacing z_T by a fixed constant / by noise with 10× variance) changes outputs negligibly. Otherwise the text says "near-deterministic posterior under strong conditioning" |
| **C — diffusion is useful** | Tiny-S diffusion vs Regression-S (identical encoder, backbone, decoder, losses, steps, data), 3 seeds each | Diffusion better on ≥ 1 of {Chamfer, HD95, boundary-region error} beyond seed variability (sequence-level paired bootstrap 95 % CI excludes 0) **or** its sample std gives informative uncertainty (AUSE clearly below random, Spearman ρ(std, |err|) ≥ 0.3) | Regression ≥ diffusion on all metrics and uncertainty uninformative → report negative result |
| Proposal success criteria | radar vs zero / shuffle; approach SD2-Radar-Large; < radar period | Radar Chamfer ≤ 0.5 × zero and ≤ 0.5 × shuffle; latency < 200 ms (5.0 Hz measured) | — |

## 2. Strategy decision

| | A: tiny LDM from scratch | B: adapt Radar-Diffusion | C: reuse/distill SD2-Radar-Large |
|---|---|---|---|
| Implementation | Moderate; schedules/samplers are ~300 lines, unit-tested against `diffusers` DDPM/DDIM schedulers on CPU | High: 2-D single-chip BEV EDM U-Net → must re-plumb input (3-D cascade cube) and output (128×512 range image); EDM ≠ proposal's DDPM/DDIM linear/cosine | High: 868 M teacher on TPU every step; distillation pipeline |
| TPU compatibility | Plain Conv2D/3D, GroupNorm, SDPA — **probe needed** | Pure PyTorch, hard-coded `.cuda()` to patch; LPIPS VGG | diffusers SD2 under torch_xla — UNVERIFIED |
| Stability | Prior project shows radar→latent mapping is learnable (SD2-Radar-Large prior GPU val Chamfer 0.233, single-frame); tiny model may underfit | Paper: 280 k EDM + 140 k CD steps on RTX 4090 | Teacher fine; student = regression-like |
| Compute | ~1.5–3 TPU-h per run [S] | ≥ 10× more [S] | Teacher inference ~86 GMAC/sample/step + student |
| Fairness / course fit | Exactly the proposal | Changes sensor, representation, sampler family | Blurs "train a lightweight DDPM"; teacher used future frames in v5+ |
| P(complete in 4 wk) | High | Low | Medium |

**Primary: Strategy A.** **Fallback 1** (if Tiny-S underfits, e.g. val Chamfer > 1.5 × SD2-Radar-Large at end of week 2): warm-start the diffusion denoiser from Regression-S weights and/or switch Tiny-S → Tiny-M as the "lightweight" default. **Fallback 2** (only if both fail): output-level distillation from SD2-Radar-Large (single-frame, causal) predictions on train as an auxiliary target — documented as a change.

## 3. Exact architecture (shared family; sizes are [C] calculated, `review/tools/arch_profile.py`)

**Data**: power P∈[0,1], Doppler D∈[−1,1] (fp16 npz) → radar tensor `[2,128,32,128]` = (P, P·D) over (range, elevation, azimuth). LiDAR: occupancy O and normalized range r (÷7.5897 m) on `[128,512]`, FoV az ±78.3°, el ±73.0°.

**LiDAR AE** (proposal 1.5): architecture of `radar_lidar/lidar_autoencoder.py` unchanged (4 conv stages, base 32, tanh latent) → z ∈ `[4,16,64]`; 2.36 M params; decoder 6.05 GMAC. **Retrained on TPU.** Latents standardized per channel with train-set mean/std before diffusion (recorded in config).

**Radar encoder** (proposal 1.10–1.11): 3 Conv3D stages, channels (16,32,64), strides (2,2,2),(2,1,1),(2,1,1), each [Conv3³–GN–SiLU]×2 → `[64,16,16,64]` (R/8, E/2, A/2); **learned range collapse** Conv3D kernel (16,1,1) → `[64,16,64]` (matches latent grid); Conv2D stride-2 pyramid → `[128,8,32]`, `[128,4,16]`. 0.50 M, 4.68 GMAC. Computed **once per frame** and reused across sampling steps. Lite variant (8,16,32): 0.31 M, 1.22 GMAC (P1).

**Denoiser** (proposal 1.9, 1.11): U-Net on z, width w, levels 16×64 (w) → 8×32 (2w) → 4×16 (2w); 2 ResBlocks per level down, 3 up; GroupNorm(8), SiLU; t-embedding sinusoidal(dim w) → Linear(w,4w)–SiLU–Linear(4w,4w) → FiLM scale/shift in every ResBlock; one 4-head self-attention block at 4×16 only (64 tokens); radar features added after each encoder level through **zero-initialized 1×1 convs**.

| Name | w | Denoiser params | GMAC/step | Total inference params (enc + denoiser + AE decoder 1.18 M) |
|---|---|---|---|---|
| Tiny-S (M1, main) | 32 | 1.61 M | 0.31 | ≈ 3.3 M |
| Tiny-M | 64 | 6.36 M | 1.24 | ≈ 8.0 M |
| Tiny-L (M2) | 128 | 25.3 M | 4.94 | ≈ 27.0 M |
| SD2-Radar-Large (B3) | SD2 | 867.6 M | 86.3 | ≈ 925 M (+55.4 M conditioner) |

**Diffusion**: T = 1000. Schedules: linear β∈[1e-4, 0.02] (Ho et al.); cosine s = 0.008, β ≤ 0.999 (Nichol & Dhariwal). Parameterizations: x₀ (main), ε. `q_sample(z0,t,ε)=√ᾱ_t z0+√(1−ᾱ_t) ε`. t ~ Uniform{0..999}.

**Loss** (proposal 1.13): L = λ_lat·L_latent + λ_occ·(BCE + Tversky) + λ_rng·masked-Huber(range) + λ_n·spherical-normal + λ_cd·truncated-Chamfer, computed on the decoded x̂₀ through the **frozen** AE decoder. Weights inherited from the prior project (λ_occ 1, λ_rng 5, λ_n 0.2, λ_cd 0.1) with λ_lat = 1 (prior used 0.005–0.01 because its latent was SD-VAE-scaled; re-checked on val in a 5 k-step pilot, never on test). Truncated Chamfer uses **fixed-size** samples (2 048 pred-side, 2 048 GT-side) with validity masks, truncation 1.0 m (XLA static shapes; the prior implementation sampled variable index sets).
- x₀-param: L_latent = ‖ẑ₀ − z₀‖²; geometry terms at all t.
- ε-param: L_latent = ‖ε̂ − ε‖²; geometry terms on derived ẑ₀ = (z_t − √(1−ᾱ)ε̂)/√ᾱ, clamped to the latent range, weighted by min(1, SNR(t)) because 1/√ᾱ amplifies noise up to ~160× at t≈T under cosine. **This asymmetry is a documented design decision**; P2 control: x₀ with the same min(1,SNR) weighting.

**Training**: AdamW (lr 2e-4 for S/M, 1e-4 for L; wd 0.01), 1 k warmup + cosine decay, batch 32, 30 k steps (≈ 32 epochs; re-set after probe), bf16 autocast, grad-clip 1.0, EMA 0.999 from step 1 k; checkpoint every 2 k steps to bucket; seed fixed per run.

**Samplers** (proposal 2, 3): DDPM ancestral with posterior q(z_{t−1}|z_t, ẑ₀), fixed-small variance, 1 000 steps; DDIM η = 0, budgets {1,2,5,10,50} on "trailing" timestep spacing so the first step is t = 999 (1 step = x̂₀ from pure noise for x₀/v-param). Both unit-tested against `diffusers` schedulers on CPU (max abs diff < 1e-5).

**Regression-S (B1)**: same encoder + w32 U-Net, input z_in = 0, t fixed = 999, predicts z₀, same losses/steps/optimizer/EMA. One forward pass at inference.

**Temporal (optional requirement)**: causal frames {t−2, t−1, t} (P0) and {t−4..t} (P1). Shared encoder per frame up to `[64,16,16,64]`; past features warped into the current radar frame with the rigid transform from ColoRadar ground-truth poses (**oracle poses**, stated) via trilinear `grid_sample` in spherical coordinates (op support checked by probe); fusion = softmax over learned per-frame-offset logits (+ validity mask); frame dropout p = 0.2 per past frame; sequence starts padded with the current frame and masked. Streaming inference caches past encoded features (cost reported both ways).

**SD2-Radar-Large (B3): canonical definition, used in every document, table and figure label**
- **Full name:** SD2-Initialized Radar-Conditioned Predictor. **Role:** Large Pretrained Reference. **Priority:** P0, evaluation only (no training, no weight changes).
- **What it is:** a previously trained model (prior project, GPU, before this course) consisting of:
  - the Stable-Diffusion-2-base U-Net (867.6 M params), fine-tuned
  - a range-token Conv3D radar conditioner (55.4 M) with ControlNet-style residuals
  - its own older LiDAR AE (2.36 M, trained on unmasked labels)

  Total ≈ 925 M parameters. It is trained and run at a **fixed timestep t = 999 with a single forward pass** (Lotus-style recipe). It is **not a multi-step diffusion sampler**, and DDIM/DDPM step budgets do not apply to it.
- **Provenance / original configuration:**
  - checkpoint `~/Lotus-range-aware-v2/outputs/radar2lidar_range_token_v3_15k/final` (path and code identifiers unchanged)
  - fine-tuned 15 k steps from the v2 checkpoint `radar2lidar_range_aware_50k` (50 k steps from SD2-base)
  - lr 1e-5 / 2e-5 (conditioner) / 1e-4 (new modules), batch 1, fp16
  - loss weights occ 1.0, range 5.0, sph-grad 0.5, normal 0.2, Chamfer 0.1, coverage 0.2, tail 0.05, radar-coarse 0.1, latent 0.005
  - same `splits.json`; single-frame and causal
  - the v5/v6/v7 runs used future frames and are excluded
- **Known limitations to state in the report:**
  - It decodes with the **old AE**, which encodes UNKNOWN-region patterns (DATA_PROTOCOL §7) and was trained on unmasked labels.
  - Its prior numbers are GPU, validation-only, with τ re-optimised per condition. They are never reused; it is re-evaluated on TPU under DATA_PROTOCOL rules.
- **Question it answers:** does the lightweight diffusion model approach the reconstruction quality of a large pretrained model?

## 4. Baseline matrix (final)

| ID | Model | Arch | Params (total, [C]) | Training | Data / supervision | Purpose | TPU-h [S] | Risks | Priority |
|---|---|---|---|---|---|---|---|---|---|
| **M1** | Tiny-S diffusion (x₀, cosine) | §3, w32 | 3.3 M | from scratch, 3 seeds | ColoRadar cascade, our split, LiDAR range image | main method | 1.5×3 | underfit; ignores noise (B′) | P0 |
| **M1.5** | Tiny-M diffusion | w64 | 8.0 M | from scratch, 1 seed | same | middle point of scaling curve | 1.5 | — | P0 |
| **M2** | Tiny-L diffusion | w128 | 27 M | from scratch, 1 seed (+2 P1) | same | same-family scale-up, matched data/objective/decoder/budgets | 2 | single seed | P0 |
| **B1** | Regression-S | w32, no noise | 3.3 M | from scratch, 3 seeds | same | Claim C, matched backbone | 1.3×3 | — | P0 |
| **B3** | SD2-Radar-Large (`radar2lidar_range_token_v3_15k/final`) | SD2 U-Net + range-token Conv3D conditioner, fixed t = 999, 1 step | ≈ 925 M | **none** (trained earlier on GPU on the same `splits.json`; disclosed) | same split; own (old) AE | large pretrained-diffusion-initialized reference | 2 (eval only) | diffusers/torch_xla compat UNVERIFIED; decoder confound (old AE) | P0 |
| **B0** | Classical radar points | OS-CFAR along range on the cascade heatmap + angular peak picking → points in common FoV/range | 0 | none | — | geometric reference ("what the radar gives") — **not** a metric lower bound | 0.5 (host CPU) | heatmap is angle-resampled log-power, not raw ADC; our detector ≠ ColoRadar official (none exists for cascade) | P0 (cheap) |
| **REF-AE** | AE encode–decode of GT (ours and old) | — | — | — | — | oracle reconstruction reference for this decoder — **not** a mathematical upper bound | 0.3 | — | P0 |
| B1-L | Regression-L | w128 | 27 M | 1 seed | same | does Claim C change with scale? | 2 | — | P1 |
| B3′ | SD2-Radar-Large (v2 checkpoint) (`radar2lidar_range_aware_50k/final`) | as B3 without range tokens | ≈ 923 M | none | same | second large point | incl. in B3 | — | P1 |
| B2 | RadarHD-inspired 2-D U-Net | elevation folded into channels, 2-D U-Net, BCE+Dice, output 2×128×512 directly (no latent) | ~10–18 M (to be calculated) | from scratch, 1 seed | same | external *design* reference, adapted; **not a reproduction** (RadarHD: single-chip 2-D polar, own dataset, 40-frame history, no code license → reimplemented from the paper only) | 2 | — | P2 |
| B4 | Radar-Diffusion released weights (EDM / CD-1-step) | 34 M, 2-D | 34 M | none | ColoRadar **single-chip** 2-D BEV; its train set contains 2 of our 8 test sequences | cross-sensor literature reference, only on the 5 overlapping test sequences (ec_hallways_run3, longboard_run4/7, aspen_run8, outdoors_run5), in its own 2-D BEV protocol with our 3-D outputs projected | 1.5 | sensor, range (16 m vs 7.59 m), ground removal and CD convention (sum vs mean) differ — must not enter Table 1 | P2 |
| — | RaLD (AAAI'26), R3D (arXiv'26), R2LDM (IROS'25) | — | — | — | single-chip 3-D points / single-chip 2-D BEV / 4-D radar voxels | related work only | 0 | incompatible protocols; R3D code expired; R2LDM no weights; RaLD CUDA-only deps | literature |

Dropped from the previous plan: "SD2-Radar-Large five-frame" as a temporal baseline (non-causal), "TPU-host CPU latency as onboard proxy", "RadarHD reproduction" wording, mixing published numbers into our table.

## 5. Experiment matrix (training runs only; everything else is evaluation of these checkpoints)

| Exp | Runs | Varies | Fixed | Claim | Pri |
|---|---|---|---|---|---|
| E-AE | 1 | — | AE arch | prerequisite | P0 |
| E-MAIN | Tiny-S x₀-cos ×3 seeds | seed | all | A, B, C | P0 |
| E-REG | Regression-S ×3 seeds | diffusion vs none | backbone, losses, steps | C | P0 |
| E-SCALE | Tiny-M, Tiny-L (×1) | width | everything else | A | P0 |
| E-SCHED | Tiny-S {x₀-lin, ε-cos, ε-lin} ×1 | schedule × param | everything else | B, proposal | P0 |
| E-TEMP3 | Tiny-S 3-frame causal aligned ×1 | #frames | everything else | optional req. | P0 |
| E-TEMP5 / E-NOALIGN | ×1 each | frames / alignment | | optional req. | P1 |
| E-LITE | Tiny-S + lite encoder (8,16,32): −3.46 GMAC/frame [C] | encoder width | denoiser, decoder, losses, steps | A (bottleneck) — judged on **measured end-to-end latency and test quality**, not GMAC | **P1, first** (right after the P0 scaling runs) |
| E-LOSS | Tiny-S latent-only | geometry losses | | design | P1 |
| E-SCALE-SEEDS / B1-L | Tiny-L ×2, Regression-L ×1 | | | A, C robustness | P1 |
| E-NODROP, B2, B4 | | | | | P2 |

Evaluation-only (no retraining): DDIM {1,2,5,10,50}, DDPM-1000, EMA vs raw, zero/shuffled radar, K=8 diversity subset, frame dropout at inference, profiling.

## 6. Evaluation protocol

1. **Split**: existing sequence-level `splits.json` (seed 42): 36 / 8 / 8 sequences, 29 633 / 5 195 / 7 882 frames before duplicate exclusion. Kept unchanged because B3 was trained on it. Known imbalance: no longboard in val, 3 longboard sequences in test → report per-scene results; do not re-split.
2. **Leakage**: sequence-level split prevents temporal leakage; temporal models use only past frames; normalization statistics from train only; test touched once per frozen configuration (`TEST_LOCK.json` records threshold, DDIM default, EMA choice, checkpoint before the run).
3. **Sync / calibration**: nearest-timestamp pairing as preprocessed (|Δt| median 23 ms, max 50 ms, **no motion compensation**); LiDAR → base → cascade chain from ColoRadar calib. Stated as a limitation (longboard motion during 50 ms can approach the 0.25 m F-score tolerance).
4. **FoV and range**: az ±78.3°, el ±73.0°, range ≤ 7.5897 m for GT, predictions and B0 alike; nearest return per pixel.
5. **Invalid / unobserved pixels**: GT mask = 0 means "no return in FoV/range" and is scored as empty for occupancy IoU; range metrics only on GT-valid pixels.
6. **Points**: all predicted-occupied pixels (prob ≥ τ) back-projected with predicted range; no subsampling for metrics. Report mean predicted and GT point counts per model.
7. **Threshold τ**: chosen once per model on val (radar mode) by max mean F@0.25; frozen for test **and for zero/shuffle ablations** (the prior project re-optimized τ per ablation — optimistic; that number may be reported separately as a labeled upper bound).
8. **Metrics**: Chamfer = ½(mean d(p,G) + mean d(g,P)), unsquared Euclidean, metres, per frame then averaged; HD = max of directed maxima; HD95 = max of directed 95th percentiles; F@0.25 = 2PR/(P+R); occupancy IoU micro (pooled pixels) and per-frame mean; range MAE on GT-valid pixels. Implementation ported from `scripts/evaluate_radar2lidar_ablation_v2.py` (verified definitions) and run on the TPU host after TPU inference.
9. **Empty predictions** (no pixel ≥ τ). Identical rule for every model and for correct / zero / shuffled radar:
   - **Failure rate** = fraction of frames with an empty prediction (always reported).
   - **All-frame metrics (primary)**: every test frame counts. For an empty prediction, CD = HD = HD95 = c and F@0.25 = 0, IoU computed normally (all predicted pixels empty), with penalty c = 7.5897 m (the evaluation range limit, i.e. the largest distance a valid point can have from the sensor origin — fixed before seeing results).
   - **Non-failed-frame metrics (secondary)**: CD/HD over non-empty frames only, always printed together with the failure rate.
   - Frames with an empty **GT** (no valid LiDAR return in FoV/range) are excluded for all models identically; their count is reported.
   - Table 1 shows the all-frame numbers; the non-failed numbers go to the appendix.
10. **Variability**: seeds (where trained) + sequence-level bootstrap (1 000 resamples) 95 % CI; paired comparisons use the same frames and the same noise seeds.
11. **Sampling noise**: fixed noise seed per frame shared across models/budgets; DDPM-1000 on the full test set (estimated affordable: Tiny-S ≈ 325 GMAC/frame [C]); if the probe shows otherwise, a **pre-registered** subset (every 8th test frame, ≈ 985 frames) is used for DDPM and K=8 diversity only, and every compared row on that subset is recomputed on the same subset.
12. **Timing**: TPU v6e-1, bf16, batch 1 (latency) and batch 32 (throughput); compile excluded and reported separately; 10 warm-up + 100 timed runs; `xm.wait_device_ops()` around each; median and p95; components (encoder / one denoiser call / decoder) timed separately and end-to-end measured (not summed); host back-projection + thresholding timed on the TPU-host CPU and labeled. **No GPU/Jetson claims**; hardware-agnostic GMAC reported alongside.
13. **Memory**: peak device memory via torch_xla memory info (API availability checked by probe); checkpoint size bf16/fp32.
14. **Timeouts/failures**: any eval job that crashes or exceeds its budget is logged in `results/failures.csv` and the table cell shows "—" with a footnote; never filled by interpolation.

## 7. Acceptance criteria (gates)

| Gate | Criterion (val) | If failed |
|---|---|---|
| G1 env | probe: Conv3D, GN, SDPA, AdamW, masked Chamfer, 5-D grid_sample run; no recompilation after warm-up for fixed (shape, model); **full training step** (data loading + forward + backward + all geometry losses + optimizer + EMA + sync) measured for Tiny-S and Tiny-L; the P0 budget recomputed from these measurements must be ≤ $96 (80 % of the $120 usable) | §8 fallback "TPU"; reduce steps only after a val learning curve justifies it |
| G2 AE | IoU ≥ 0.88 and range MAE ≤ 0.12 m (old AE: 0.904 / 0.093 m) | §8 "AE" |
| G3 radar use | Tiny-S seed 0: Chamfer(radar) ≤ 0.5 × Chamfer(zero) | §8 "ignores radar" |
| G4 SD2-Radar-Large | SD2-Radar-Large TPU val Chamfer within 5 % of prior GPU val number (0.233 m at its old τ) | §8 "SD2-Radar-Large" |
| G5 sampler | DDIM-1 for x₀ ≈ direct prediction; DDPM-1000 not worse than DDIM-50 by > 10 % | debug samplers (unit tests) |

## 8. Fallbacks

| Situation | Fallback |
|---|---|
| AE poor (G2 fails) | Use the old AE weights (trained on GPU — disclosed) frozen, or raise AE base width 32→48; report oracle either way |
| Model ignores radar | Inject radar also into decoder levels and concatenate the 16×64 radar map to the denoiser input; check P·D normalization; verify zero-init convs actually receive gradients |
| TPU backend fails | Conv3D → fold elevation into channels + Conv2D; diffusers SD2 fails → SD2-Radar-Large eval with a local minimal UNet loader; last resort JAX port of encoder only |
| Training slower than estimated | Halve steps only after checking J4's val curve (documented); drop P2 first (J19, J17, J18), then P1 in order J16, J15, J13, J12; **J14 (lite encoder) is the last P1 item to be cut** |
| Large model over budget | Tiny-L is only 27 M; if still too slow, use w96 (calculated in a follow-up) instead of w128 |
| SD2-Radar-Large unavailable on TPU | Report SD2-Radar-Large params/GMAC [C] only and remove it from latency plots; keep Tiny-S/M/L as the scaling evidence |
| DDIM few-step poor | Expected for ε-param; for x₀ check t-spacing ("trailing") and clipping; report honestly |

## 9. Deviations from the submitted proposal (explicit)

1. Temporal frames are causal (past + current); proposal says "consecutive".
2. The "large pretrained-diffusion baseline" is **SD2-Radar-Large** (SD2-Initialized Radar-Conditioned Predictor; role: Large Pretrained Reference): a previously trained, SD2-initialized, **single-step, fixed-t (t = 999)** radar-conditioned predictor (Lotus-style recipe), **not** a multi-step diffusion sampler; described precisely in the report.
3. HD95 added next to HD; boundary-region error, AUSE and diversity added for Claim C.
4. ε-param geometry-loss weighting min(1, SNR) (documented).
5. Truncated Chamfer implemented with fixed-size masked sampling (XLA).
6. Execution window is 4 weeks, not the proposal's 5.
7. Evaluation adds an all-frame metric with a fixed empty-prediction penalty (c = 7.5897 m) and a failure rate (§6.9).
8. Quality–efficiency is shown as two side-by-side panels (vs measured latency, vs calculated GMAC); no assumed GMAC↔latency mapping.

## 9b. Supervision validity (from FOV_AUDIT.md, 2026-11-06)
- Observation-validity mask **V = POS ∪ FAR**, built from the raw LiDAR scans as a per-sequence sidecar (existing npz files untouched).
  - FAR = a LiDAR return in that direction beyond 7.59 m.
  - Occupancy BCE/Tversky, the AE reconstruction loss and the Chamfer pred-side are computed on V only; range/normal stay on POS.
  - HOLE (sampling gaps), NORET (in-band no return) and OUTFOV (65.5 % of pixels, never observable) carry no loss.
  - V is a label, **never a model input**.
- Inference: a static, calibration-derived overlap mask (46-row union band) is applied to every model before back-projection.
- Evaluation: all metrics on V; plus "unverifiable prediction fraction" and per-elevation-band metrics (FOV_AUDIT §6). Original-protocol numbers go to the appendix.
- Tversky α/β and BCE weighting re-checked on **validation** (positives are now ~70 % of supervised pixels instead of ~16 %).
- New P0 control **E-ELEVCOLLAPSE**: Tiny-S trained and tested on radar with elevation replaced by its mean (same shapes). It tests whether radar elevation information is used (physical elevation resolution ≈ 16.6° [C], measured spread ≈ 23.5° [M]).
- Shapes unchanged: radar [2,128,32,128], target 1×128×512, latent 4×16×64.

## 10. Change log of this document
- 2026-11-06 v1: initial revision.
- 2026-11-06 v2 (after user review): B′ interpretation rule (noise sensitivity + matched regression + error correlation; near-zero diversity ≠ "ignores noise"); empty-prediction all-frame metric; G1 redefined via measured full-step time and recomputed budget; E-LITE promoted to first P1.
- 2026-11-06 v5: baseline B3 renamed "Lotus-v3" → **SD2-Radar-Large** (SD2-Initialized Radar-Conditioned Predictor; role Large Pretrained Reference) across all review docs; checkpoint paths/code identifiers unchanged; canonical definition added before §4.
- 2026-11-06 v4: obsmask_v1 generated locally, validated and uploaded; FREE requires a parallax check (DATA_PROTOCOL.md). Primary metrics renamed to observed-region (OR-) metrics with mandatory UPF diagnostics; DATA_PROTOCOL.md supersedes §6/§9b wherever they differ.
- 2026-11-06 v3 (FoV audit): §9b validity-masked supervision/evaluation, static overlap mask at inference, per-band elevation metrics, E-ELEVCOLLAPSE added as P0. The AE-oracle and prior SD2-Radar-Large numbers (scored on unmasked labels) must be recomputed under §9b before use.
