# FIGURE_PLAN.md — Figure storyboard

Status date: 2026-11-06. **No figure contains results yet.** Every number a figure will show comes
from a run logged in `results/` (metrics JSON/CSV) and is plotted by a script in `figures/scripts/`.
"Conceptual" figures (diagrams) are labeled as such in their captions.

## Conventions (apply to every figure)

| Item | Rule |
|---|---|
| Output | `figures/out/<ID>_<slug>.pdf` + `.svg` + `.png` (300 dpi preview). Underlying data in `figures/data/<ID>_<slug>.csv`. |
| Script | `figures/scripts/<ID>_<slug>.py`, reads only `results/**.json`; no hard-coded numbers. |
| Style | One shared `figures/style.py`: serif 8 pt, column width 3.35 in, full width 7.0 in; Okabe–Ito palette with **fixed model→color map** (Raw radar=grey, Regression=orange, Tiny-S=blue, Tiny-M=sky, Tiny-L=bluish-green, SD2-Radar-Large=vermillion, GT=black); markers differ per model so print/greyscale still works. |
| Units | Meters for geometry, ms for latency (state device + batch + precision in caption), M for params, GMAC for compute, GB for memory. |
| Variability | Error bars = std over 3 training seeds where seeds exist; per-frame dispersion shown as IQR or bootstrap 95 % CI over **sequences** (frames inside a sequence are correlated). Caption states which. If only one seed exists, the caption says "single seed". |
| 3-D views | Fixed camera (azimuth −60°, elevation 25°), fixed axis limits x∈[0,7.6] m, y∈[−7.6,7.6] m, z∈[−2,3] m, points colored by range with one shared colormap (viridis, 0–7.6 m). Range images: same colormap, invalid = white. |
| Sample selection | Pre-registered: gallery frames = test frames at fixed indices chosen by a seeded script **before** any test evaluation (stratified by scene), plus the 10th / 50th / 90th percentile frames by Chamfer of the **main model** (disclosed in caption). Never hand-picked after looking at results. |
| Labels | "measured on TPU v6e-1", "calculated (FLOP counter)", or "conceptual" in every caption. No Jetson/GPU claims. |

## Main-paper composite figures (target 7, plus 2 tables)

| Paper fig | Composed of | Width | Why it earns space |
|---|---|---|---|
| **Fig. 1** | F1 (+F2 inset) | full | Defines the system and *where* lightweighting happens |
| **Fig. 2** | F11 (latency panel + GMAC panel) + F10 | full | **Core claim A/B**: quality vs measured latency, vs calculated GMAC, and vs params |
| **Fig. 3** | F12 + F13 | column | Claim B: step budget vs accuracy and runtime |
| **Fig. 4** | F15 + F14 | column | What remains expensive after lightweighting |
| **Fig. 5** | F16 | full | Qualitative 3-D evidence incl. failures |
| **Fig. 6** | F18 + F17 | column | Uses radar? Fails at far range? |
| **Fig. 7** | F19 (+F20 strip) | column | Optional requirement: temporal gain vs compute |
| Table 1 | — | full | Main test results (all models, all metrics, params, MACs, latency, memory) |
| Table 2 | — | column | Schedule × parameterization × DDIM steps (val→test) |

Appendix/supplement: F3, F4, F5, F6, F7, F8, F9, extended F16 gallery, per-scene table, F20 full sequence.
Presentation-only: animated F7 (denoising GIF), F20 video, rotating point clouds.

## Storyboard

Columns: RQ = research question; Exp = experiment/data needed (IDs from REVISED_RESEARCH_PLAN.md);
Cost = incremental TPU-h beyond the training/eval already budgeted (speculative until probe).

### Group A — System and data

**F1 — System architecture** · P0 · Main (Fig. 1) · Cost 0 · `F01_system_architecture`
- RQ: What exactly is the pipeline, with real tensor shapes?
- Content (conceptual, vector, drawn in TikZ or draw.io → SVG): Radar cube [2×128×32×128] → Conv3D encoder (3 stages) → learned range collapse → features at 16×64 / 8×32 / 4×16 → zero-init 1×1 injections → U-Net on z∈[4×16×64] with t-embedding MLP → DDIM/DDPM loop (dashed loop arrow, "N steps") → frozen LiDAR decoder → occupancy + range [2×128×512] → back-projection → point cloud. Second lane (grey): AE training branch LiDAR → encoder → z → decoder. Shapes taken from code assertions, not typed by hand.
- Supports: reader understands that radar features are computed once and reused across steps.

**F2 — Tiny vs. large architecture** · P0 · Main (inset of Fig. 1) or appendix · Cost 0 · `F02_tiny_vs_large_arch`
- RQ: Where does lightweighting happen?
- Layout: three aligned bars per model (S w32 / M w64 / L w128 / SD2-Radar-Large): channels per level, #ResBlocks, attention positions, params per component (radar encoder / denoiser / decoder), GMAC/step. Numbers auto-filled from `review/tools/arch_profile.py` output (**calculated**).
- Current calculated values (CPU FLOP counter, batch 1): denoiser w32 1.61 M / 0.31 GMAC; w64 6.36 M / 1.24; w128 25.3 M / 4.94; SD2 U-Net 867.6 M / 86.3 GMAC per step at 16×64; radar encoder 0.50 M / 4.68 GMAC; AE decoder 6.05 GMAC; SD2-Radar-Large radar conditioner 55.4 M.

**F3 — ColoRadar sample** · P1 · Appendix (one strip may go in Fig. 5) · Cost 0 (CPU) · `F03_coloradar_sample`
- RQ: What does the input look like versus the target?
- Panels for one synchronized test frame per scene type (lab, hallway, outdoor): max-over-elevation range–azimuth power; max-over-azimuth range–elevation power; power-weighted Doppler (range–azimuth, diverging map); LiDAR range image (FoV-cropped); LiDAR point cloud BEV.
- Must state: heatmaps are angle-resampled log-power (not raw detections); |t_lidar − t_radar| for that frame.

**F4 — Dataset statistics** · P1 · Appendix · Cost 0 · `F04_dataset_stats`
- RQ: Is the split balanced, and what range of geometry is evaluated?
- Panels: (a) frames per sequence colored by split, grouped by scene; (b) valid-LiDAR-pixel ratio per split (violin); (c) LiDAR range histogram per split (0–7.59 m); (d) |Δt| radar–LiDAR distribution (median 23 ms, max 50 ms measured from manifest).
- Measured facts already known: 42 710 frames; train/val/test 29 633 / 5 195 / 7 882 (before duplicate exclusion); 36/8/8 sequences; radar 5.0 Hz; valid LiDAR pixels mean 13.4 % / 15.1 % / 11.1 % (train/val/test); **validation has no longboard sequence while test has three** — this panel must show it.
- Dropped: "radar measurement density" — the cascade cube is a dense heatmap (520 192 of 524 288 cells non-zero), so density is not meaningful; replace with B0 CFAR point count if B0 runs.

### Group B — Autoencoder and diffusion

**F5 — AE reconstruction** · P1 · Appendix · Cost ~0.2 h · `F05_ae_reconstruction`
- RQ: How much does the latent bottleneck alone lose?
- Rows near / mid / far example (selected by median GT range tercile, seeded); columns GT range image, AE recon, occupancy diff (TP/FP/FN colors), |range error| heatmap, 3-D overlay GT vs recon.
- Supports: the AE oracle is the reference ceiling *for this decoder*, not a mathematical bound.

**F6 — AE training curves** · P1 · Appendix · Cost 0 · `F06_ae_training`
- Train/val loss (total + components) and val IoU / range-MAE vs step, from TensorBoard scalars exported to CSV.

**F7 — Forward and reverse process** · P2 · Appendix + slides · Cost ~0.1 h · `F07_forward_reverse`
- Top row: decoded x_t for t ∈ {0, 100, 300, 600, 900, 999} (cosine schedule) of one frame. Bottom row: DDIM-10 trajectory, decoded predicted x̂₀ at each step. Real latents, decoded with the frozen decoder.

**F8 — Noise schedules** · P1 · Appendix (or a small panel in Table 2) · Cost 0 · `F08_noise_schedules`
- Panels: β_t, ᾱ_t, log-SNR(t) for linear vs cosine (analytic, labeled "analytic"). A fourth panel with val Chamfer for each schedule at DDIM {1,5,50} only if those runs exist.

**F9 — Diffusion training diagnostics** · P1 · Appendix · Cost 0 · `F09_training_diagnostics`
- Latent loss; each geometry component; periodic val Chamfer (DDIM-1, fixed 512-frame val subset) for EMA vs raw weights; one line per run in the S/M/L + regression family. Required by the proposal ("loss curves").

### Group C — Lightweight and efficiency (most important)

**F10 — Params vs quality** · P0 · Main (Fig. 2b) · Cost 0 (uses eval of P0 runs) · `F10_params_vs_quality`
- RQ (Claim A): Does quality degrade gracefully as the denoiser shrinks?
- x: total inference params (log, M) = radar encoder + denoiser + decoder; y: test Chamfer (m) (second panel F-score@0.25). Points: Tiny-S, Tiny-M, Tiny-L (3 seeds for S), Regression-S, SD2-Radar-Large (single seed, external). AE-oracle as a horizontal dashed line, zero-radar as a dotted line. Default inference = DDIM budget chosen on val.

**F11 — Latency vs quality Pareto** · P0 · Main (Fig. 2a) · **the key figure** · Cost 0 · `F11_latency_vs_chamfer_pareto`
- RQ (Claims A+B jointly): Which configurations are Pareto-optimal?
- **Two side-by-side panels with a shared y-axis** (test all-frame Chamfer, m):
  - (a) x = **measured** end-to-end TPU v6e-1 latency, batch 1, bf16, log scale (ms).
  - (b) x = **calculated** GMAC per frame, log scale.
  Each model is a polyline across DDIM {1,2,5,10,50} (+ DDPM-1000 as an isolated marker); the Pareto front is computed **separately in each panel** (step line, filled Pareto points). No secondary axis and no assumed GMAC→latency mapping: at batch 1 the TPU is dispatch/launch-bound, so the two orderings may differ, and that difference is itself a result. A third small panel (P1) repeats (a) at batch 32 (throughput-oriented latency per frame).
- Vertical line at 200 ms (radar period, 5 Hz measured) — labeled as a deadline, not as evidence of lightweight advantage.

**F12 — Steps vs accuracy** · P0 · Main (Fig. 3a) · Cost included in eval · `F12_steps_vs_accuracy`
- x: DDIM steps {1,2,5,10,50} (log); y: Chamfer and F-score (two panels). Lines: x₀-cosine (main), x₀-linear, ε-cosine, ε-linear, each for Tiny-S; Tiny-L x₀-cosine. DDPM-1000 as horizontal dashed line per model. Seeds → shaded band where available.

**F13 — Steps vs runtime** · P0 · Main (Fig. 3b) · Cost included · `F13_steps_vs_runtime`
- x: steps; y: measured latency (ms, log). Overlay: NFE-proportional prediction `t_enc + N·t_denoise + t_dec` from component timings (dashed, labeled "predicted from components") vs measured (solid). Shows fixed-cost floor.

**F14 — Efficiency small multiples** · P0 · Main (Fig. 4b) · Cost ~0.3 h profiling · `F14_efficiency_breakdown`
- Five small bar panels sharing the model axis: params (M), checkpoint size (MB, bf16 and fp32), GMAC per inference at default budget, peak device memory (GB, from `xm.get_memory_info`, batch 1 and batch 32), latency (ms). No mixed-unit axis.

**F15 — Latency decomposition** · P0 · Main (Fig. 4a) · Cost included · `F15_latency_decomposition`
- Stacked bars per model/budget: radar encoder | denoiser×N | LiDAR decoder | host back-projection + thresholding (host CPU, labeled). Same device, batch 1, bf16. Expected (calculated) message to verify: at 1–2 steps the encoder (4.7 GMAC) + decoder (6.1 GMAC) dominate the tiny model — the remaining bottleneck after lightweighting.

### Group D — Reconstruction quality

**F16 — Qualitative 3-D gallery** · P0 · Main (Fig. 5) · Cost ~0.2 h · `F16_qualitative_gallery`
- Rows: 4 pre-registered test frames (lab, hallway, longboard, outdoor) + 1 failure case (90th-percentile Chamfer of Tiny-S). Columns: B0 raw-radar (CFAR) points, Regression-S, Tiny-S (DDIM default), Tiny-L, SD2-Radar-Large, LiDAR GT. Top half 3-D view, bottom thin strip range image. Identical settings per column.

**F17 — Error vs distance** · P0 · Main (Fig. 6b) · Cost included (computed from saved predictions) · `F17_error_vs_distance`
- x: GT range bins [0–1, 1–2, …, 6–7.59] m; y: GT→pred mean distance (completeness) and pred→GT (accuracy), plus per-bin F@0.25. Models: Regression-S, Tiny-S, Tiny-L, SD2-Radar-Large. Bin counts in a top strip (far bins have few points).

**F18 — Radar conditioning ablation** · P0 · Main (Fig. 6a) · Cost ~0.5 h · `F18_radar_ablation`
- Grouped bars: Chamfer / F-score / IoU for correct, zero, shuffled (shuffle = radar from a different **test sequence**, fixed permutation seed) for Tiny-S, Regression-S, SD2-Radar-Large. Occupancy threshold frozen from val (radar mode) — not re-optimized per ablation. One qualitative triple underneath.

### Group E — Temporal

**F19 — Temporal comparison** · P0 (1-vs-3 frames) / P1 (5 frames, no-align) · Main (Fig. 7) · Cost included · `F19_temporal_gain`
- x: added GMAC (or measured ms) relative to single-frame; y: ΔChamfer vs single-frame (negative is better), with seed error bars where available. Points: 1 frame, 3 frames causal (t−2,t−1,t) pose-aligned, 3 frames unaligned (P1), 5 frames causal (P1). Two compute variants for each multi-frame model: recompute all frames vs streaming cache of past-frame features (the latter is what a robot would run). Inset: learned per-frame fusion weights (mean ± std over test).
- Pose source labeled "ColoRadar ground-truth poses (oracle)".

**F20 — Temporal sequence strip** · P1 · Appendix + slides · Cost ~0.1 h · `F20_temporal_sequence`
- 5 consecutive test frames (1 s at 5 Hz) from a moving longboard segment; rows: GT, single-frame Tiny-S, 3-frame Tiny-S. Only past frames are used for each prediction (stated in caption).

## Figures added by the FoV audit (FOV_AUDIT.md)

**F22 — Elevation-wise reconstruction** · P0 · Main (merge into Fig. 6) · Cost: eval only + E-ELEVCOLLAPSE run · `F22_elevation_bands`
- RQ: Does the model recover elevation structure from radar, or is error dominated by missing supervision / scene priors?
- x: elevation band (6 bands across the overlap band); y: F1 on V and range MAE; lines: Tiny-S, Tiny-S elevation-collapsed control, prior baseline, AE oracle; bars underneath: supervision density (fraction of V, POS) per band. Physical radar elevation resolution (16.6° calculated; 23.5° measured spread) marked as a scale bar.

**F23 — Supervision categories** · P1 · Appendix (one panel may join F3) · Cost 0 (done) · `review/fov_audit/out/A4_*, A5, A6`
- Real-frame category maps (POS / FAR / HOLE / NORET / OUTFOV), coverage frequency maps and row profiles from train+val; overlap geometry (A3) and radar array/elevation spread (A1, A7). These replace the "radar measurement density" panel of F4.

**F24 — Unverifiable predictions (UPF)** · P0 · Main (small panel in Fig. 6) or Table 1 column · Cost: eval only · `F24_unverifiable_predictions`
- RQ: Do models over-predict where the LiDAR cannot check them (DATA_PROTOCOL §5–6)?
- Bars per model: UPF split into HOLE / no-return / rejected-FAR, with reference bars for "occupy all of band_any" and the AE oracle. Plus one qualitative panel with UNKNOWN shaded grey.

**Wording applied to all quantitative figures (DATA_PROTOCOL §5):** y-axes and captions say "observed-region Chamfer (OR-CD)", "OR-F@0.25", etc. F10, F11, F12, F17, F18, F19 and F21 use OR-metrics. F16 galleries shade UNKNOWN pixels in light grey so readers see what is unverified. No caption may describe OR-metrics as full-scene 3-D reconstruction quality.

**Mask figures (done, real data, appendix):** `review/fov_audit/out/V1_obs_mask_samples.{png,pdf}` (OCCUPIED / verified FREE / parallax-rejected FAR / UNKNOWN for 6 train/val scenes). Together with A1–A7 these form appendix Fig. A1–A3.

## Additional figure recommended by the review (not in the original F1–F20 list)

**F21 — Is diffusion useful? (Claim C)** · P0 · Main (merge into Fig. 6 or Table 1) or appendix · Cost ~1 h (K=8 samples on 1 000-frame pre-registered val/test subset) · `F21_diffusion_vs_regression`
- (a) Paired per-sequence ΔChamfer (Tiny-S − Regression-S) with bootstrap CI; (b) boundary-region error (pixels within 2 px of a GT depth discontinuity) for both; (c) noise sensitivity: distribution of per-frame Chamfer across K = 8 initial-noise draws at DDIM-1/5/50 and DDPM-1000, with Regression-S as the zero-spread reference; (d) sparsification curve: error vs fraction of pixels removed by sample std (AUSE) plus Spearman ρ(std, |err|); (e) best-of-8 oracle Chamfer labeled **oracle**. Caption must not equate small spread with "noise ignored" (see REVISED_RESEARCH_PLAN §1 B′ rule). Without this figure Claim C has no direct evidence.

## Page budget (assuming 6 pages excl. references — UNVERIFIED, check Canvas)

| Section | Pages | Figures/tables |
|---|---|---|
| 1 Intro + contributions | 0.6 | Fig. 1 (top of p.2) |
| 2 Related work | 0.4 | — |
| 3 Method | 1.0 | Fig. 1 referenced |
| 4 Setup + baselines | 0.7 | Table 1 header defines baselines |
| 5 Accuracy–efficiency results | 1.9 | Fig. 2, Fig. 3, Fig. 4, Table 1 |
| 6 Ablations, temporal, limitations, conclusion | 1.4 | Fig. 5, Fig. 6, Fig. 7, Table 2 |

If over length: move Fig. 7 to a half-column inset of Fig. 6, then move Table 2 to appendix (keep one sentence + F12 in main).

## Presentation figure list (slides, not paper)
F1 animated build; F11 Pareto with click-through to samples; F7 denoising GIF; F16 rotating point clouds; F20 video; F15 with "what's left" call-out; F21 uncertainty heatmap overlay.
