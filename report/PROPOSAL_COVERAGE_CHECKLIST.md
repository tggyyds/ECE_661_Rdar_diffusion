# Proposal coverage checklist (status 2026-11-15, after the one-time test)

**Sources:**
- the submitted proposal, `Project7_Lightweight_Radar_Diffusion_Proposal.docx`;
- review/COURSE_REQUIREMENTS_MATRIX.md;
- review/REVISED_RESEARCH_PLAN.md §1, §4–§5.

**Legend:**
- ✅ **completed** as proposed;
- 🔶 **modified**: done, but differently from the proposal or plan;
- ⚠️ **partial**: implemented or partly evaluated;
- ❌ **not executed**.

## Basic requirement 1 — radar-conditioned latent DDPM training pipeline
| # | Proposal item | Status | Note |
|---|---|---|---|
| 1.1 | Paired radar power/Doppler cube 128×32×128 | ✅ | preprocessed data from the prior project, unchanged |
| 1.2 | LiDAR range image (occupancy + range) 1×128×512 inside radar FoV | 🔶 | shape unchanged; supervision and evaluation restricted to the LiDAR-observed region (obsmask_v1), because ~65 % of the image is never observable |
| 1.3 | Time synchronisation | ✅ | nearest timestamp (median 23 ms, max 50 ms), no motion compensation |
| 1.4 | Exclude duplicated radar frames | ✅ | 634 frames excluded |
| 1.5 | Small LiDAR AE → 4×16×64 latent | 🔶 | retrained on TPU with masked loss + hole-filled input; G2 passed; latent-robustness criterion failed (23.6 % > 5 %) and was accepted as a deviation |
| 1.6 / 1.8 | Forward noising, sample z_t at any t | ✅ | unit-tested |
| 1.7 | ≥ 2 noise schedules (linear, cosine) | ⚠️ | both implemented and unit-tested; only cosine trained |
| 1.9 | Sinusoidal t-embedding → MLP → injected | ✅ | FiLM in every ResBlock |
| 1.10 | Conv3D radar encoder over [P, P·D] + learned range collapse | ✅ | |
| 1.11 | Multi-scale radar features via zero-init residual convs into tiny U-Net | ✅ | |
| 1.12 | x₀-prediction, compared with ε-prediction | ⚠️ | x₀ trained; ε implemented and unit-tested but **not trained** → no comparison |
| 1.13 | Latent + Tversky + masked Huber + normal + truncated Chamfer losses | 🔶 | all terms used; masked to the observed region; fixed-size Chamfer (XLA); latent loss on in-band latent rows |
| 1.14 | EMA; sample with EMA | ✅ / ❌ | EMA used for every evaluation; EMA-vs-raw comparison **not run** |

## Basic requirement 2 — DDPM sampling
| Item | Status | Note |
|---|---|---|
| Ancestral sampling with x₀-based posterior | ⚠️ | implemented and unit-tested against `diffusers`; **never run on a trained model** (DDPM-1000 not evaluated) |
| Same radar frame at every step | ✅ | encoder runs once per frame |
| Decode with AE, back-project to 3-D | ✅ | |
| EMA weights | ✅ | |

## Basic requirement 3 — DDIM sampling
| Item | Status | Note |
|---|---|---|
| Deterministic DDIM, few steps | ✅ | η = 0, trailing spacing |
| Budgets 1, 2, 5, 10, 50; 1 step = x₀ from noise | ⚠️ | quality: DDIM 1/2/5/10 on validation (seed 0, 512 frames), DDIM 1/5 on all models and test; DDIM-50 latency only, quality not run |
| Accuracy–latency trade-off | ✅ | measured; quality falls with more steps, so DDIM-1 is deployed |

## Basic deliverables
| # | Deliverable | Status | Where |
|---|---|---|---|
| 1 | Training logs and loss curves | ✅ | F06 (AE), F09 (Tiny-S); report Appendix C5–C6 |
| 2a | Range-image + point-cloud grids with DDPM (full budget), EMA | ❌ | DDPM never run on trained models |
| 2b | Grids with DDIM at several budgets | ⚠️ | validation range-image gallery for DDIM-1 (F29/F29A). DDIM-5 gallery outputs exist but are not plotted. No point-cloud renderings and no radar panel |
| 2c | Occupancy IoU, Chamfer, Hausdorff, F@0.25 | 🔶 | observed-region versions, plus unmasked as diagnostic; HD95 reported in tables (max-HD is in the per-frame files) |
| 2d | Radar vs zero/shuffled radar | ✅ | validation and test (Table 3) |
| 2e | Parameter count and inference latency | ✅ | Table 5 (TPU v6e-1, fp32) |
| 3 | Documentation: hyperparameters and commands | ⚠️ | report Appendix A; no standalone `radar_ldm/README.md` |

## Optional requirement — temporal multi-frame conditioning
| Item | Status |
|---|---|
| 3 or 5 consecutive frames, ego-pose alignment, learned per-frame weights, frame dropout, gain over single frame | ❌ not executed (not trained; no temporal code path was run) |

## Heilmeier success criteria (proposal)
| Criterion | Status |
|---|---|
| Table comparing schedules, parameterisations, DDIM budgets on test | ⚠️ only DDIM 1 vs 5 on test; schedules and parameterisations not trained |
| Clearly beats zero / shuffled radar | ✅ every model and seed (ratio ≤ 0.30 on test) |
| Approaches a large pretrained-diffusion baseline | ✅ criterion A met on test (observed-region protocol only) |
| Faster than the radar frame rate (200 ms) | ✅ 14.9 ms (Tiny-S DDIM-1, TPU) |
| Small fraction of the large model's parameters | ✅ 281× fewer |

## Pre-registered claims and experiment matrix (REVISED_RESEARCH_PLAN)
| Item | Status | Note |
|---|---|---|
| Claim A (lightweight) | ✅ met on test | Tiny-M missing; Tiny-L 1 seed |
| Claim B (efficient sampling) | ⚠️ partial | DDIM-50 / DDPM-1000 quality not run |
| Claim B′ (few-step diagnostics) | ⚠️ partial | covered by the Claim C uncertainty arm; 10× noise probe not run |
| Claim C (diffusion useful) | ✅ Supported on test | boundary + uncertainty paths; no Chamfer/HD95 advantage |
| E-AE | ✅ | |
| E-MAIN Tiny-S × 3 seeds | ✅ | seed 0 optimizer path differs |
| E-REG Regression-S × 3 seeds | ✅ | |
| E-SCALE Tiny-L | 🔶 | 1 seed; learning rate 2e-4 instead of planned 1e-4 |
| E-SCALE Tiny-M | ❌ | |
| E-SCHED (x₀-lin, ε-cos, ε-lin) | ❌ | |
| E-TEMP3 / E-TEMP5 / E-NOALIGN | ❌ | |
| E-ELEVCOLLAPSE (P0 control) | ❌ | |
| E-LITE, E-LOSS, Tiny-L seeds, Regression-L | ❌ | |
| B0 CFAR | ✅ | |
| B3 SD2-Radar-Large (eval only) | ✅ | |
| REF-AE oracle | 🔶 | validation only (GATE_A); not run on test (optional) |
| B2 RadarHD-inspired, B4 Radar-Diffusion, B3′ v2 checkpoint | ❌ | P1/P2, literature only |
| Timing in bf16 | ❌ | fp32 only (bf16 diverged in AE training) |
| One-time locked test | ✅ | 2026-11-15, commit c4c44ed |
