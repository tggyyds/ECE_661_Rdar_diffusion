# Requirements coverage audit — Basic and Optional Requirements (2026-11-16)

**Sources** (all read for this audit):
- the submitted proposal (`Project7_Lightweight_Radar_Diffusion_Proposal.docx`, text quoted below);
- `review/COURSE_REQUIREMENTS_MATRIX.md`, `review/REVISED_RESEARCH_PLAN.md`, `review/MASTER_PLAN.md`, `review/REVIEW.md`;
- the final reports (`review/FINAL_TEST_REPORT.md`, `FINAL_VALIDATION_SUMMARY.md`, `CLAIM_C_*`, `GATE_*`);
- the code in `radar_ldm/` and the saved results in `results/`.

**Status values:** COMPLETE · PARTIAL · MODIFIED · NOT COMPLETED.

## 0. Course rules: what is and is not documented

The course rules below come from the revision request. None of them is in the repository, and no course document was found on this machine.

| Course rule | Verified source | Consequence for this project |
|---|---|---|
| **Mandatory deliverable:** a poster PDF in the "ECE661 Poster Template" | **Template not found** (searched the repository, the home directory and system paths for poster/template/.pptx/.potx/.tex files) | Poster **cannot be finalised**; only a content/layout plan exists (`POSTER_CONTENT_PLAN.md`) |
| Written-report format (length, template, sections, deadline) | **Not documented** anywhere. The only date is "2026-12-03 (report deadline per user)", marked UNVERIFIED in `review/EXECUTION_PLAN.md` | Markdown master + neutral LaTeX/PDF build; must be checked against the course page |
| All Basic Requirements are necessary | From the revision request | Gaps listed in §1–§3 below |
| A three-person team must complete ≥ 1 Optional Requirement | From the revision request; the proposal lists three group members | **The one chosen Optional Requirement was not completed** (§5) |
| Changing Basic Requirements requires TA discussion and a proposal update | From the revision request | **No such discussion or update is recorded** in the repository. None of the deviations below has course approval |
| Extensive hyperparameter search is discouraged | From the revision request | Complied with (§6) |

## 1. Basic Requirement 1 — radar-conditioned latent DDPM training pipeline
| # | Requirement (proposal) | Actual implementation | Supporting experiment / evidence | Status | Deviation / note |
|---|---|---|---|---|---|
| 1.1 | Paired data: cascade power/Doppler cubes 128×32×128 | (P, P·D) tensor, 2×128×32×128 (`data.py: radar_tensor`) | every run; dataset inherited from the prior project | COMPLETE | The input is a dense heatmap, not a radar point cloud (proposal title) |
| 1.2 | LiDAR spherical range image, occupancy + normalised range, 1×128×512, inside radar FoV | 128×512, range ÷ 7.5897 m, ±78.3° az / ±73° el | `geometry.py`; FOV_AUDIT.md | MODIFIED | Shape kept. **Supervision and evaluation restricted to the LiDAR-observed region** (OCCUPIED/FREE/UNKNOWN labels), because ≈ 65 % of the target is never observable. Not approved by the course; documented in DATA_PROTOCOL.md |
| 1.3 | Time-synchronised | nearest timestamp; median 23 ms, max 50 ms | COURSE_REQUIREMENTS_MATRIX 1.3 | COMPLETE | no motion compensation |
| 1.4 | Exclude duplicated radar frames | 634 frames excluded | split counts (29 532 / 5 176 / 7 368) | COMPLETE | |
| 1.5 | Small LiDAR AE → 4×16×64 latent | AE-v1, 2.36 M params, retrained on TPU, masked loss, hole-filled input | E-AE (`results/runs/j2_ae_v1_s0`), GATE_A_REPORT (OR-IoU 0.999, range MAE 0.079 m on validation) | COMPLETE | Pre-registered latent-robustness check failed (23.6 % > 5 %), accepted as a documented deviation |
| 1.6 | Forward noising on the latent | `diffusion.py: q_sample` | unit test `test_q_sample_moments` | COMPLETE | |
| 1.7 | ≥ 2 noise schedules (linear, cosine) | both implemented | unit test `test_schedules_match_diffusers` | PARTIAL | Requirement "support" is met in code. **Only cosine was trained**; the proposal's schedule comparison (project description, Heilmeier table) was not run |
| 1.8 | Utility to sample a noised latent at any t | `q_sample(x0, t, noise)` | unit test | COMPLETE | |
| 1.9 | Sinusoidal t-embedding → small MLP → injected into the denoiser | sinusoidal (dim w) → MLP w→4w→4w → FiLM scale/shift in every ResBlock | `models.py`; unit test `test_sinusoidal_embedding_shape_and_values` | COMPLETE | |
| 1.10 | Radar encoder: Conv3D over [P, P·D] + learned range collapse | 3 Conv3D stages (16/32/64) + Conv3D range collapse (kernel 16×1×1), 0.50 M params | `models.py`; every trained model | COMPLETE | |
| 1.11 | Multi-scale radar features via zero-initialised residual convs into a tiny U-Net | 3-level pyramid, zero-init 1×1 conv per encoder level | `models.py`; radar controls show the radar is used (Table 3 of the report) | COMPLETE | |
| 1.12 | Denoiser predicts x₀; **compare with ε-prediction** | x₀ trained; ε implemented (`--param eps`) and unit-tested (`test_x0_eps_roundtrip`) | — | PARTIAL | **ε-prediction was never trained, so the required comparison does not exist** |
| 1.13 | Latent loss + Tversky + masked range Huber + spherical normal + truncated Chamfer | all five terms (weights 1/1/1/5/0.2/0.1) | `losses.py`; every model | MODIFIED | Masked to the observed region; fixed-size Chamfer for XLA; latent loss only on the 6 in-band latent rows |
| 1.14 | EMA of weights; sample with EMA | EMA 0.999 from step 1 000; all evaluations use EMA | run metadata | COMPLETE | Planned EMA-vs-raw comparison (not a proposal requirement) not run |

## 2. Basic Requirement 2 — DDPM sampling
| # | Requirement | Implementation | Evidence | Status | Note |
|---|---|---|---|---|---|
| 2.1 | Stochastic ancestral sampling via x₀ → posterior → next latent | `diffusion.py: ddpm_sample` (fixed-small variance) | unit tests `test_ddpm_step_matches_diffusers`, `test_ddpm_full_runs_and_recovers_constant_x0` | PARTIAL | **Implemented and unit-tested against `diffusers`, but never run on a trained model.** No DDPM sample, metric or latency exists |
| 2.2 | Conditioned on the same radar frame at every step | encoder runs once, features reused | `evaluate.py`, `bench_latency.py` (DDIM paths) | COMPLETE | |
| 2.3 | Decode with the AE, back-project to a 3-D point cloud | `geometry.py: range_image_to_points` | every evaluation (metrics are computed on 3-D points); report Figure 5 (F30) | COMPLETE | |
| 2.4 | Use EMA weights | yes | run metadata | COMPLETE | |

## 3. Basic Requirement 3 — DDIM sampling
| # | Requirement | Implementation | Evidence | Status | Note |
|---|---|---|---|---|---|
| 3.1 | Deterministic DDIM, far fewer steps than DDPM | η = 0, trailing spacing | unit test `test_ddim_matches_diffusers_trailing` | COMPLETE | |
| 3.2 | Variable budgets 1, 2, 5, 10, 50; 1 step = direct x₀ from noise | any budget supported; `test_ddim1_is_direct_x0_prediction` | Quality: DDIM 1/2/5/10 (validation, Tiny-S seed 0, 512 frames, F23); DDIM 1/5 (all models, validation and test). Latency: 1/2/5/10/50 | PARTIAL | **DDIM-50 quality was not evaluated**; DDIM-2/10 quality only on one seed, validation |
| 3.3 | Measure the accuracy–latency trade-off | measured | report Table 5, Table 7 (ablation), Figure 3 | COMPLETE | Quality *decreases* with more steps (negative result, reported) |

## 4. Basic Deliverables
| # | Deliverable | Status | Evidence / gap |
|---|---|---|---|
| D1 | Training logs and loss curves | COMPLETE | F06 (AE), F09 (Tiny-S with radar controls); per-run `train_log.jsonl` |
| D2(a) | Range-image and point-cloud grids (radar / prediction / GT) with **DDPM, full budget, EMA** | **NOT COMPLETED** | DDPM was never run on a trained model. This gap cannot be closed without new inference |
| D2(b) | Same grids with DDIM at several budgets | PARTIAL | **New (2026-11-16): F30**, a radar / GT / DDIM-1 / DDIM-5 grid with BEV point clouds, plus F29/F29A range images (DDIM-1, all models). Validation only, from saved outputs. Only budgets 1 and 5 were saved |
| D2(c) | Occupancy IoU, Chamfer, Hausdorff, F@0.25 m | MODIFIED | Observed-region versions are primary; unmasked versions are reported as a diagnostic; HD95 in the tables (max-HD in the per-frame files) |
| D2(d) | Radar vs zero / shuffled radar ablation | COMPLETE | validation and test (report Table 3); every model and seed passes |
| D2(e) | Parameter count and inference latency | COMPLETE | report Table 5 (calculated params/GMAC; measured TPU latency/memory) |
| D3 | Documentation of hyperparameters and commands | COMPLETE (new) | **`radar_ldm/README.md`** written 2026-11-16 from run metadata and launch scripts; report Appendix A |

## 5. Optional Requirement
**What was proposed.** The proposal ("Optional requirement chosen: Temporal multi-frame conditioning") lists exactly one option: condition on 3 or 5 consecutive frames aligned by ego-pose, fuse them with learned per-frame weights and frame dropout, and measure the gain over single-frame radar. REVIEW.md and MASTER_PLAN.md planned it as P0 ("never cut: … temporal 3-frame").

| # | Optional requirement item | Status | Evidence |
|---|---|---|---|
| O.1–O.5 | Temporal 3/5 frames, pose alignment, learned fusion weights, frame dropout, gain over single frame | **NOT COMPLETED** | No temporal model was trained, and the `radar_ldm` package has no temporal code path. Old SD2-initialized temporal runs from the earlier project (non-causal) are not part of this course project and are not reported |

**No approved substitute exists.** The repository contains no record of a TA discussion, an approved change or a proposal update.

**Completed explorations beyond the Basic Requirements.** These are candidates that the team could argue for. Whether any of them may count toward the Optional Requirement is a course decision.

| Rank | Candidate | Why it is meaningful | Weaknesses | Qualifies on its own? |
|---|---|---|---|---|
| **1** | **Claim C: is diffusion useful over a matched deterministic regressor?** Regression-S × 3 seeds vs Tiny-S × 3 seeds, with boundary-region range error and K = 8 sample-spread uncertainty (Spearman ρ, AUSE). | Pre-registered claim. It needed an extra trained model family (3 seeds) and a new analysis. It answers a question the proposal raises implicitly. Test-confirmed with frozen rules: boundary −0.060 m [−0.085, −0.034]; ρ 0.425 [0.385, 0.457]; AUSE ratio 0.489 [0.446, 0.537]. | No Chamfer/HD95 advantage. The boundary gain is not boundary-specific. Operational definitions were written after the seed-0 Chamfer/HD95 validation results. | **Strongest candidate.** It is empirical, substantial and not a hyperparameter search. The boundary and uncertainty analyses are parts of this one study, not separate requirements. |
| 2 | Scaling Tiny-S (3.3 M) vs Tiny-L (27 M), criterion A3 | An extra trained model; it tests whether capacity is the bottleneck (5.0 % [3.3, 6.7] gain). | One seed; only two points (Tiny-M not trained). | Weak alone. It belongs to the main lightweight claim. |
| 3 | DDIM step ablation (1/2/5/10, η 0/1, x₀-error by step) | A clear negative result with a diagnostic explanation. | It is **part of Basic Requirement 3** (step budgets). | **No**: it is a basic requirement, not optional. |
| 4 | Observed-region evaluation protocol (FREE/UNKNOWN labelling, UPF) | It changes what can be claimed about every model, including the large reference. | It is a methodological change to Basic Requirement 1.2, not an exploration. | No (a modification, see 1.2). |

**Recommendation.**
- Present Claim C as the project's main exploration beyond the Basic Requirements (Contribution 3 in the revised report).
- State plainly that the chosen Optional Requirement (temporal conditioning) was not completed.
- Do **not** write that Claim C replaces it. Only the course staff can decide that, and the team has decided not to contact the TA from this workspace (see `REVISION_OPEN_ISSUES.md`, item 1).

## 6. Hyperparameter search (discouraged by the course)
Only two small, pre-registered selections were made, both on validation:
- the occupancy threshold τ: 9 values (0.30–0.70) on 512 validation frames;
- the B0 CFAR offset: 60 settings.

All networks used one fixed configuration (learning rate, weights, steps), with no learning-rate or loss-weight search. **Complied with.**

## 7. Proposal success criteria (Heilmeier section)
| Criterion | Status | Evidence |
|---|---|---|
| Code for training, DDPM and DDIM sampling | PARTIAL | All implemented and unit-tested; DDPM never run on a trained model |
| Loss curves and sample grids | PARTIAL | Curves: F06, F09. Grids: F29/F30 (DDIM-1/5, validation); no DDPM grid |
| Test-split table comparing **schedules, parameterisations and DDIM budgets** | PARTIAL | Only DDIM-1 vs DDIM-5 on test. Schedules and parameterisations were not trained |
| Clearly beats zero/shuffled radar | COMPLETE | Every model and seed; test OR-CD with radar 0.28–0.30 m vs 1.02–4.15 m (zero) and 1.32–1.38 m (shuffled) |
| Approaches a large pretrained-diffusion baseline | COMPLETE (observed region only) | Criterion A met on test: ratio 1.033 [0.992, 1.061] |
| Faster than the radar frame rate (200 ms) | COMPLETE | 14.9 ms (Tiny-S DDIM-1, TPU v6e, batch 1) |
| Small fraction of the large model's parameters | COMPLETE | 281× fewer (3.29 M vs 925.5 M, calculated) |

## 8. Summary for the cover note
- **COMPLETE.** Data pairing, AE, forward process, timestep embedding, radar encoder, zero-init injection, losses, EMA, DDIM, the radar ablation, params and latency, loss curves, documentation.
- **PARTIAL.**
  - ε comparison (Basic Requirement 1): not trained.
  - Schedule comparison: not trained.
  - DDPM (Basic Requirement 2): implemented, never run on a model.
  - DDIM-50 quality: not run.
  - Sample grids: DDIM only.
- **NOT COMPLETED.**
  - D2(a) DDPM grids.
  - **The Optional Requirement (temporal multi-frame conditioning).**
- **MODIFIED without recorded course approval.** Observed-region supervision and evaluation (1.2, 1.13, D2c).

These gaps cannot be closed by writing alone. Closing any of them requires new training or inference, which this revision was not allowed to run.
