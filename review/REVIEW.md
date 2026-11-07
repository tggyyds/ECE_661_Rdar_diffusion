# REVIEW.md — Critical review of the ECE 661 project plan

Project: *Lightweight Diffusion Models for Radar Point Cloud Enhancement* · Reviewer pass 2026-11-06
Companion docs: REVISED_RESEARCH_PLAN.md · FIGURE_PLAN.md · COMPUTE_BUDGET.md · EXECUTION_PLAN.md · COURSE_REQUIREMENTS_MATRIX.md

Revision v2 (2026-11-06, after user review):
- Budget recomputed from the measured full training step.
- Lite encoder is now the first P1.
- Added an all-frame metric with an empty-prediction penalty plus a failure rate.
- F11 split into latency and GMAC panels.
- Corrected the diversity interpretation (near-zero diversity ≠ ignoring noise).

Only J0 (probe) is approved.
Evidence used: proposal PDF; `~/Lotus-range-aware-v2` code, configs, checkpoints, eval CSVs; dataset metadata (`manifest.json`, `splits.json`, duplicate/pose reports); `~/Radar-Diffusion` checkout; course CLI source, course site, live `/v1/quote`; arXiv/GitHub for five published methods. No training was run. One CPU load test of a Lotus checkpoint (3 val frames) and a CPU FLOP count were run.

## 1. Executive verdict: **PROCEED WITH CHANGES**

The core idea is feasible and fits the budget, but the earlier plan would have produced weak or misleading evidence for all three claims:

- **Claim A (lightweight)** was framed as "beats the 5 Hz radar frame rate" and "fewer parameters". The deadline is 200 ms (measured), which a large model is also likely to meet on an accelerator. And at 1–5 steps the tiny model's cost is dominated by the fixed radar encoder (4.7 GMAC) and LiDAR decoder (6.1 GMAC), not by the denoiser (0.3 GMAC/step at w32) [calculated]. Claim A needs a same-family scaling curve plus GMAC, memory and measured latency, with the encoder/decoder bottleneck shown explicitly.
- **Claim B (few-step DDIM)** may be hard to interpret. With x₀-parameterization and strong conditioning, "1 step ≈ 50 steps" is consistent with *either* a sharp, correctly learned posterior *or* a model that ignores its noise input. The prior project saw step-invariance (Lotus v7 at 1/2/5 steps: val Chamfer 0.2078/0.2077/0.2078 m). Near-zero sample diversity alone does not distinguish the two. The plan therefore measures noise sensitivity (K draws), compares against matched regression, tests whether diversity correlates with error, and directly probes the noise input (REVISED_RESEARCH_PLAN §1, B′).
- **Claim C (diffusion helps)** had no test that could actually show a benefit beyond mean Chamfer. It needs matched regression with seeds, boundary/tail metrics, uncertainty quality, and a pre-registered falsification rule.
- **The "large pretrained diffusion baseline" was mis-described** (see §2.1), and **published baselines cannot be compared numerically** (§2.2).

None of this requires a different architecture. It requires a better baseline set, better measurements, and honest framing.

## 2. Scientific weaknesses found

### 2.1 SD2-Radar-Large baseline — verified facts
| Question | Finding | Evidence |
|---|---|---|
| Do checkpoints exist? | Yes. `final/` dirs with SD2 U-Net safetensors (3.5 GB), radar conditioner `.pt`, old AE, scheduler config | `outputs/*/final` |
| Fine-tuned on radar→LiDAR? | Yes, same dataset root and same `splits.json`; v2 50 k steps from SD2-base; v3 15 k from v2; v5/v6/v7 from v3/v5 | `training_config.json` |
| Representation | Input: our cascade cube via Conv3D conditioner (55.4 M params) + ControlNet-style residuals into SD2 U-Net (867.6 M); output: the **same** 4×16×64 AE latent, decoded by the **old** AE | config + `arch_profile` |
| Is it a diffusion sampler? | **No, not in the multi-step sense.** All runs train and infer at **fixed t = 999** (Lotus-G style single step). v7 added multi-timestep training for only 5 k steps. | `timestep: 999` in configs |
| Causal? | **v5, v6, v7 use future frames** (offsets [−1,0,1] and [−2..2]) → invalid as a real-time baseline. Only **v2 and v3 are single-frame and causal.** | `temporal_offsets` |
| Loadable? | v3 loads and runs on CPU (3 val frames, sanity only) | scratch run |
| TPU inference | **UNVERIFIED** (diffusers + torch_xla) | — |
| Fair? | Reasonable as a "large SD2-initialized predictor" if described exactly; confounds: different (old, GPU-trained) AE; trained outside course compute (inference-only on TPU; disclose) | — |
| Prior numbers | GPU val only; τ re-optimized per condition (incl. zero/shuffle) on the same val set → optimistic; **no test-set numbers exist** | ablation CSVs |

Decision: B3 = **SD2-Radar-Large** (v2 as P1). Name: **SD2-Radar-Large** — "SD2-Initialized Radar-Conditioned Predictor", role "Large Pretrained Reference". Never cite v5/v6 numbers as a baseline.

### 2.2 Published methods (verified by a dedicated search, sources in agent report)
| Method | Status | Sensor/data | Output | Code | Classification |
|---|---|---|---|---|---|
| RadarHD | ICRA 2023 | own AWR1843 data, not ColoRadar | 2-D polar, 10 m | yes + weights, **no license** | **paper-inspired only** (P2) |
| Radar-Diffusion | RA-L 2024 | ColoRadar **single-chip**, 2-D RA heatmap | 2-D polar BEV, 16 m, ground removed | MIT, weights local (`~/Radar-Diffusion/.../checkpoint`), retrained ≠ paper | cross-sensor reference on 5 overlapping test sequences only (its train set includes our `arpg_lab_run1`, `ec_hallways_run2`) (P2) |
| RaLD | AAAI 2026 (oral per README) | ColoRadar **single-chip** 3-D cube, 3 indoor scenes | 3-D points, 15.8 m | Apache-2.0; spconv/pcdet/torch_cluster (CUDA) | literature only |
| R3D | arXiv Jan 2026, no venue | ColoRadar single-chip, 2-D | 2-D BEV | anonymous repo **expired** | literature only |
| R2LDM | IROS 2025 | VoD/GPAL 4-D radar points | 3-D voxels | Apache-2.0, **no weights**, CUDA ext | literature only |

**No published method uses the ColoRadar cascade radar or a LiDAR range-image target.** Chamfer conventions differ (Radar-Diffusion/R3D: *sum* of directional means; RadarHD/RaLD/ours: *average*; R2LDM code: *squared*). Any number copied into our tables would be wrong by up to 2× before even considering 2-D vs 3-D and 7.6 m vs 16 m range. **Published numbers go only into related-work prose.**

### 2.3 Data and protocol issues
1. **Radar rate is 5.0 Hz** (median Δt 0.200 s). "Faster than the frame rate" = < 200 ms. Necessary, not sufficient.
2. **Range limited to 7.59 m** (cascade config). "Far range" means 5–7.6 m. Outdoor scenes lose most geometry. Valid LiDAR pixels per frame are only 11–15 % of 65 536.
3. **No motion compensation**, |Δt| up to 50 ms. On fast longboard runs the GT misalignment can approach the F@0.25 m tolerance. Must be stated, and per-scene results reported.
4. **Split imbalance**: validation has **no longboard** sequence, while test has three. Edgar-army is train-only. Thresholds tuned on val may transfer poorly. Do not re-split (B3 was trained on this split); report per-scene.
5. The input is a **dense heatmap** (99.2 % non-zero cells), not a sparse point cloud. "Point cloud enhancement" wording needs care. B0 (CFAR) supplies the sparse-point reference.
6. Prior evaluation re-optimized τ per condition on val → optimistic zero/shuffle numbers. The new protocol freezes τ from val radar mode.
7. Temporal poses come from ColoRadar **ground-truth poses** → oracle. A smoke-robust system would need radar/IMU odometry. Label as oracle; P1 "no-alignment" ablation shows the dependence.

### 2.4 Method issues
1. ε-prediction with geometry losses on derived x̂₀ is numerically unstable at high t (1/√ᾱ up to ~160 under cosine). It needs a documented weighting, otherwise the x₀-vs-ε comparison is unfair in a way that cannot be detected.
2. The prior truncated-Chamfer loss samples variable index sets → dynamic shapes on XLA. Must be rewritten with fixed-size masked samples (the probe tests this). This changes no semantics but must be documented.
3. The AE latent is tanh-bounded, not unit-variance. Latents need standardization before diffusion, otherwise schedule comparisons are distorted.
4. Seeds: the prior temporal gain (val Chamfer 0.236 → 0.217) was single-seed. Claim C deltas will be similarly small → 3 seeds for M1 and B1 are P0, not P1.

## 3. Technical feasibility

| Area | Status |
|---|---|
| TPU software stack (torch_xla vs JAX vs TorchTPU, versions) | **UNVERIFIED** — not documented anywhere. `review/tools/tpu_probe.py` is ready; needs one ≈1.5 h session (≈ $2) |
| Conv3D, GroupNorm, SDPA, AdamW, EMA (foreach lerp), masked Chamfer, 5-D grid_sample, recompilation on t / batch changes | **UNVERIFIED** → probe |
| Throughput / memory / disk / host CPUs | **UNVERIFIED** → probe. Local npz decode 85 frames/s/worker (local CPU, not TPU host) |
| Storage | Bucket at `/mnt/group` [verified]; VM disk is deleted per session [verified]; disk size UNVERIFIED |
| Concurrency | 2 sessions [verified] |
| Budget | TPU cap **$150** of the group's $250 (rest Gemini; split adjustable until 12/20) [verified]; $0 spent [verified] |
| Model size / compute | calculated (§COMPUTE_BUDGET 3); small enough that P0 ≈ 30 TPU-h likely, 59 h pessimistic [speculative] |

Fixed shapes do **not** guarantee no recompilation. Python-side control flow, changing batch sizes (the last batch), boolean-mask indexing, `.item()` calls in loss logging, and per-step graph differences in samplers can all trigger recompiles. The probe measures compile counts; training uses `drop_last=True`; samplers pass t as a tensor.

## 4. Unverified assumptions (must stay labeled until checked)
TPU image and versions; diffusers on TPU; v6e-4 admission vs docs; flex preemption/queue; refund of unused reservation on early stop; VM disk size; bucket quota; course page limit, reference policy, template, deadline (Canvas); RadarHD parameter count; RaLD exact split IDs.

## 5. Major risks (ranked)
1. **TPU stack incompatibility / slow Conv3D** → blocks everything. Mitigation: probe first; Conv2D-fold fallback.
2. **Claim C negative** (likely, given prior v7 behaviour). Mitigation: pre-registered metrics; a negative result is reportable and still scientifically useful.
3. **Diversity ≈ 0** making Claim B hard to interpret. Mitigation: B′ measurements in week 2. Only if noise sensitivity ≈ 0 **and** Tiny-S ≈ Regression-S **and** the direct noise-input probe shows no effect, conclude "the model ignores its noise input". Otherwise report a near-deterministic posterior. Either way it is a finding.
4. **Wall-clock**, not money. One engineer, 4 weeks, sessions that delete disks. Mitigation: job queues, auto-resume, two parallel sessions.
5. **SD2-Radar-Large on TPU** fails → lose the large external point. Mitigation: Tiny-S/M/L scaling curve still supports Claim A internally.

## 6. Recommended corrections (summary)
1. Replace "old five-frame SD2 runs (v5/v6, non-causal) / multi-step large diffusion" with **SD2-Radar-Large single-frame**, described exactly.
2. Make **scaling (S/M/L) and Regression-S×3 seeds P0**; demote extra temporal variants to P1.
3. Add **B′ diversity** and **F21 Claim-C figure**; pre-register falsification thresholds (REVISED_RESEARCH_PLAN §1).
4. Report **GMAC + memory + measured TPU latency + component decomposition**; drop "TPU-host CPU = onboard proxy"; never claim Jetson/GPU.
5. **Freeze τ from val radar mode** for all ablations; one test pass after `TEST_LOCK`.
6. Use **causal** temporal frames; label **oracle poses**.
7. Keep published methods in **related work**. B4 (Radar-Diffusion) runs only as a labeled cross-sensor reference on overlapping sequences (P2). B2 is "RadarHD-inspired", reimplemented from the paper.
8. **Run the probe before writing any training estimate into the report.**

## 7. Priority summary

| Experiment | Pri | Fits budget? |
|---|---|---|
| Probe, AE retrain, SD2-Radar-Large eval, B0, AE oracle | P0 | yes |
| Tiny-S ×3, Regression-S ×3 | P0 | yes |
| Tiny-M, Tiny-L (scaling) | P0 | yes |
| x₀/ε × linear/cosine (3 extra runs) | P0 | yes |
| Temporal 3-frame causal | P0 | yes |
| Eval suite (DDIM 1–50, DDPM-1000 full test, EMA, zero/shuffle, diversity, profiling) | P0 | yes (DDPM-1000 full-test feasibility UNVERIFIED → pre-registered subset fallback) |
| Temporal 5-frame, no-alignment | P1 | likely |
| Lite encoder, Regression-L, loss ablation, Tiny-L seeds, SD2-Radar-Large (v2 checkpoint) | P1 | likely/partly |
| RadarHD-inspired, Radar-Diffusion cross-sensor, no-dropout | P2 | only with headroom |

**No P0 item is expected to exceed the budget:** P0 ≈ $41 likely / $80 pessimistic vs $120 usable. The P0 risk is schedule, not money.

## 8. Answers to the final questions

**Q1. From scratch or reuse?** From scratch (Strategy A). Adapting Radar-Diffusion means changing sensor, representation and sampler family, and costs ≥ 10× more compute. Distilling SD2-Radar-Large confounds the claim and needs the 868 M teacher in the training loop on an unverified TPU stack. Reuse the *code* (data loader, AE architecture, Conv3D encoder, losses, metrics) and the *SD2-Radar-Large checkpoint as an evaluation-only baseline*. Fallback: warm-start from Regression-S, then SD2-Radar-Large output distillation.

**Q2. Three most important baselines.** (1) **Regression-S**, matched backbone ×3 seeds (Claim C). (2) **Tiny-L** same-family scale-up, with Tiny-M as the middle point (Claim A). (3) **SD2-Radar-Large** single-frame causal large model (Claim A external anchor and proposal commitment). Zero/shuffled radar and the AE oracle are required controls, not baselines.

**Q3. Minimum experiments for a genuine lightweight advantage.** Tiny-S and Tiny-L (same data/objective/decoder/budgets) + SD2-Radar-Large, all evaluated on the same test frames with the same τ rule; measured TPU latency (batch 1 and 32), peak memory, GMAC and params per component; DDIM {1,5,50}. The advantage is genuine only if Tiny-S is on or near the Pareto front of F11 **and** within the pre-registered quality margin of SD2-Radar-Large.

**Q4. Most convincing figure.** **F11**: two side-by-side panels sharing the y-axis (test all-frame Chamfer). One plots measured end-to-end TPU latency, the other calculated GMAC. Each model is a polyline over DDIM budgets, the Pareto front is marked separately in each panel, and the AE-oracle line is shown. No twin axis and no assumed GMAC→latency mapping. It shows Claims A and B at once, and also shows honestly where the floor (encoder + decoder) is.

**Q5. Main vs supplementary.** Main: Fig. 1 (F1+F2), Fig. 2 (F11+F10), Fig. 3 (F12+F13), Fig. 4 (F15+F14), Fig. 5 (F16), Fig. 6 (F18+F17, + F21 panel), Fig. 7 (F19); Tables 1–2. Supplement: F3–F9, F20, extended gallery, per-scene table.

**Q6. Largest threat to finishing in 4 weeks.** An unverified TPU software stack combined with disk-less sessions. If Conv3D/torch_xla or data staging misbehaves, every job slips. Hence the probe first and the fallback encoder ready.

**Q7. What to remove if compute is limited (in order).** J19 no-dropout → J17 RadarHD-inspired → J18 Radar-Diffusion reference → J16 Tiny-L seeds → J15 loss ablation → J13 Regression-L → J12 5-frame/no-align → J14 lite encoder (last P1 to go, because it targets the measured bottleneck). Then cut steps 30 k → 15 k (after checking the J4 val curve), then x₀-linear from E-SCHED (keep ε-cos vs x₀-cos). Never cut: Tiny-S/L, Regression-S seeds, SD2-Radar-Large, zero/shuffle, temporal 3-frame.

**Q8. What would falsify the contribution.**
- Tiny-S Chamfer > 1.30 × SD2-Radar-Large, or Tiny-L beating Tiny-S by > 20 % (lightweighting costs accuracy).
- Measured Tiny-S latency not meaningfully below SD2-Radar-Large on TPU at batch 1. Possible, because small graphs are dispatch-bound; then only GMAC/memory support Claim A.
- Regression-S ≥ Tiny-S on all metrics with uninformative uncertainty (Claim C).
- Zero noise sensitivity **together with** Tiny-S ≈ Regression-S and no effect of the direct noise-input probe (then "few-step diffusion" adds nothing over regression; zero diversity alone is not falsifying).
- Radar Chamfer not ≤ 0.5 × zero/shuffle (model memorizes scenes).

**Q9. Minimum viable successful course project.** All proposal basics working end-to-end on TPU: retrained AE; Tiny-S with x₀ and ε, linear and cosine; EMA; DDPM-1000 and DDIM {1,2,5,10,50} samples with grids; test-set table with IoU/Chamfer/HD/F@0.25, params and latency; radar beats zero/shuffle; one temporal 3-frame comparison; documentation. Plus the Tiny-S vs Regression-S and Tiny-S vs Tiny-L comparisons, **reported honestly even if negative**.

**Q10. Proceed, revise, or change?** **PROCEED WITH CHANGES.** The architecture is sound and cheap (Tiny-S ≈ 3.3 M params, ≈ 11 GMAC/frame at 1 step [calculated]). What must change is the baseline set (SD2-Radar-Large instead of non-causal or "multi-step" claims; Regression×3; same-family scaling as P0), the measurements (diversity, GMAC, memory, component latency, frozen τ), and the order of work (probe → AE → Tiny-S gate → everything else). Proceeding to large-scale training without the probe would risk the whole budget on an unknown software stack.
