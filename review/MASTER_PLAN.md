# MASTER_PLAN.md — single source of truth for execution (v1, 2026-11-07)

**Authority order**
1. Submitted proposal (`Project_Lightweight_Radar_Diffusion_Proposal.pdf`)
2. DATA_PROTOCOL.md (supervision/evaluation)
3. this file (priorities, run list, schedule, gates)
4. REVISED_RESEARCH_PLAN.md (architecture/details)
5. FIGURE_PLAN.md, COMPUTE_BUDGET.md

Where an older document disagrees with this file, this file wins (§9 lists the resolved contradictions).
**Knowing the roadmap ≠ authorization.** Every TPU job group needs explicit approval. Currently approved: **J2 (LiDAR AE) only**.

## 1. Goal
Complete every commitment of the proposal and test, on ColoRadar cascade radar → 3-D LiDAR range image, whether a lightweight radar-conditioned latent diffusion model (Tiny-S, ≈ 3.3 M parameters) approaches the observed-region reconstruction quality of **SD2-Radar-Large** (≈ 925 M, single-step, evaluation-only) at a small fraction of parameters, GMAC, memory and TPU latency. Pre-registered claims A/B/B′/C are in REVISED_RESEARCH_PLAN §1. Negative results are reported as such.

## 2. Canonical names
| Name | Meaning |
|---|---|
| Tiny-S / Tiny-M / Tiny-L | latent diffusion, denoiser width 32 / 64 / 128, shared encoder + AE |
| Regression-S | same as Tiny-S, no noise, fixed t, one forward pass |
| SD2-Radar-Large | SD2-Initialized Radar-Conditioned Predictor; Large Pretrained Reference; P0 evaluation only; checkpoint `radar2lidar_range_token_v3_15k` |
| AE-v1 | LiDAR autoencoder trained in J2 with the DATA_PROTOCOL §7 recipe |
| obsmask_v1, V, OR-metrics, UPF | DATA_PROTOCOL.md |
| E-ELEVCOLLAPSE | Tiny-S on elevation-averaged radar (same shapes) |
| Temporal-3 | Tiny-S with causal frames {t−2, t−1, t}, oracle-pose warp, learned fusion weights, frame dropout |

## 3. Proposal commitments → where they are delivered
| Proposal item | Delivered by | Status |
|---|---|---|
| Paired data, duplicates excluded | existing dataset + obsmask_v1 | ✅ verified |
| Small LiDAR AE → 4×16×64 | **J2** | approved, next |
| Forward noising, linear + cosine, q_sample utility, sinusoidal t-emb + MLP | `radar_ldm/diffusion`, CPU unit tests | code (local) |
| Conv3D radar encoder + learned range collapse + zero-init multi-scale residuals into tiny U-Net | `radar_ldm/models` | prototype exists |
| x₀ vs ε; latent + Tversky + masked Huber + spherical normal + truncated Chamfer; EMA | J4–J9 | P0 |
| DDPM (full) + DDIM 1/2/5/10/50 (1 step = x₀ from noise), decode, back-project | `radar_ldm/samplers` + J11 | P0 |
| Loss curves; grids radar/pred/GT for DDPM-EMA and DDIM budgets | F6, F9, F16 + appendix grids | P0 |
| IoU, Chamfer, Hausdorff, F@0.25, radar vs zero/shuffle, params, latency | J11 (OR-metrics + original-protocol appendix) | P0 |
| Table comparing schedules, parameterizations, DDIM budgets **on test** | J9 + J11, Table 2 | P0 |
| Approach a large pretrained-diffusion baseline, faster than radar frame rate, small parameter fraction | SD2-Radar-Large eval (J3) + F10/F11 | P0 |
| Optional: temporal 3/5 frames, pose alignment, learned weights, dropout, gain vs single frame | Temporal-3 (P0), Temporal-5 (P1) | P0/P1 |
| Documentation of hyperparameters + commands | `radar_ldm/README.md`, configs | P0 |

## 4. Run list (training runs; everything else is evaluation of these checkpoints)
Measured cost basis (J0): full training step 0.61 s at batch 32 (width-independent), compile ≈ 6 min per process. Flex $1.35/h, on-demand $2.70/h.

| Job | Run | Steps | Est. TPU-h | Pri | Status |
|---|---|---|---|---|---|
| J2 | AE-v1 (hole-filled input, V-masked loss) | ≤ 20 k (time-capped) | ≤ 3 | P0 | **approved** |
| J3 | SD2-Radar-Large eval: load on TPU, val (old + OR protocol), latency | — | ≈ 1 | P0 | needs approval |
| J4 | Tiny-S x₀-cosine seed 0 **with validation learning curve** | 30 k | 5.2 | P0 | needs approval |
| — | step decision: if J4's val OR-Chamfer at 15 k is within 2 % of 30 k, all later runs use 15 k | — | — | gate | — |
| J5 | Tiny-S seeds 1, 2 | 15 k | 5.2 | P0 | |
| J6 | Regression-S seeds 0, 1, 2 | 15 k | 7.8 | P0 | |
| J8 | Tiny-L | 15 k | 2.6 | P0 | |
| J9 | Tiny-S x₀-linear, ε-cosine, ε-linear | 15 k | 7.8 | P0 | |
| J10 | Temporal-3 | 15 k | ≈ 3.4 [S] | P0 | |
| J10b | E-ELEVCOLLAPSE | 15 k | 2.6 | P0 | |
| J11 | Evaluation suite (val selection → TEST_LOCK → one test pass; DDPM-1000, DDIM budgets, zero/shuffle, K = 8 diversity, profiling) | — | ≈ 6 [S] | P0 | |
| J14 | Lite radar encoder | 15 k | 2.6 | P1 (first) | |
| J7 | Tiny-M | 15 k | 2.6 | P1 | |
| J12 | Temporal-5 (+ no-alignment) | 15 k | ≈ 7 | P1 | |
| J13 / J15 / J16 | Regression-L / latent-only loss / Tiny-L seeds | 15 k | 2.6 each | P1 | |
| — | Radar-Diffusion, RadarHD-inspired | — | 0 | **removed** (related work only) | |

**Budget** (available $148.21; 20 % reserve ≈ $30 → usable ≈ $118):

| | TPU-h | Flex | On-demand |
|---|---|---|---|
| P0 total | ≈ 46 | ≈ $62 | ≈ $124 |
| P0 + J14 + J7 | ≈ 51 | ≈ $69 | ≈ $138 |

P0 fits on flex. On-demand-only would exceed the usable budget, so on-demand is used only when flex has no capacity, for short jobs.

## 5. Schedule (2026-11-07 → 12-03) and gates
| Window | Work | Gate at end |
|---|---|---|
| 11/07–11/09 | J2 AE; locally: diffusion/sampler/eval code + CPU unit tests | **G2**: AE oracle on validation V meets IoU ≥ 0.88 and range MAE ≤ 0.12 m; DATA_PROTOCOL §7 latent re-check passes. Report → approval for J3 + J4 |
| 11/10–11/13 | J3, J4 (30 k + curve) | G3 (radar use), G4 (SD2-Radar-Large loads, sane on val), G5 (samplers); step decision |
| 11/14–11/22 | J5, J6, J8, J9, J10, J10b (two sessions in parallel when capacity allows) | all P0 checkpoints exist |
| 11/23–11/27 | J11 evaluation, TEST_LOCK, single test pass; P1 only if spend < $90 | P0 numbers frozen |
| 11/28–12/03 | figures, report, README | every number traceable to results JSON |

## 6. Engineering rules (from J0)
- Bare TPU image: setup script installs torch 2.9.0+cpu, torch_xla[tpu] 2.9.0 and sets the TPU env vars (J0 report §2).
- Training batch ≥ 32 (batch-8 SIGSEGV).
- `shutil.copyfile` on gcsfuse.
- Per-session data staging to local disk; train+val only until TEST_LOCK.
- Checkpoint every 1–2 k steps to the bucket; resume tested.
- Persistent XLA compile cache on local disk (to verify in J2).
- Watchdog hard stop below the reserved hours; explicit `compute stop` after each job.
- Capacity order (as approved for J0): us-east5-a OD → us-east5-b OD → europe-west4-a flex → southamerica-west1-a flex; one attempt each; quote checked first.

## 7. Pending approvals (not yet granted)
J3; J4 and later; cached AE latents for diffusion training (exact, no objective change); test-split staging (only after TEST_LOCK).

## 8. Reporting rules (fixed)
- Observed-region wording (DATA_PROTOCOL §5).
- UPF next to every OR-metric.
- SD2-Radar-Large described as a single-step, previously trained reference with the old-AE limitation.
- Oracle poses for temporal.
- TPU-only latency, no GPU/embedded claims.
- Measured vs calculated vs estimated always labelled.

## 9. Contradictions resolved in this version
| Topic | Old statement | Resolution |
|---|---|---|
| Unobserved pixels in evaluation | REVISED_RESEARCH_PLAN §6.5: "mask = 0 scored as empty" | DATA_PROTOCOL: OR-metrics on V; original protocol only in the appendix |
| Validity mask definition | §9b: V = POS ∪ FAR | V = OCCUPIED ∪ **parallax-verified** FREE (obsmask_v1) |
| Large reference name | Lotus-v3 / Lotus-SD2 | SD2-Radar-Large |
| Tiny-M priority | P0 (research plan) | P1 (budget; Tiny-S vs Tiny-L carries the scaling claim, as the user specified) |
| B2 RadarHD-inspired, B4 Radar-Diffusion | P2 | removed (related work only) |
| Training steps | 30 k for all runs (COMPUTE_BUDGET [S]) | 30 k only for J4; others 15 k if the J4 curve justifies it (measured 0.61 s/step) |
| G1 threshold "≤ 400 ms/step" | — | superseded by measured budget gate (≤ usable budget) |
| G4 reference number 0.233 m | old protocol, GPU, τ re-optimised | used only as a load/sanity check under the old protocol; reported numbers use OR-metrics |
| Seeds | E-MAIN/E-REG × 3 (P0) | unchanged, at 15 k steps |
| AE | "retrain with old recipe" | AE-v1 recipe of DATA_PROTOCOL §7 |
