# Missing-requirements audit (post-test, 2026-11-16)

**Scope.** Every proposal requirement or deliverable that was PARTIAL or NOT COMPLETED in `report/REQUIREMENTS_COVERAGE.md`, re-checked against:
- the proposal text (`Project7_Lightweight_Radar_Diffusion_Proposal.docx`; quotes below are verbatim);
- `review/REVISED_RESEARCH_PLAN.md` and `review/COURSE_REQUIREMENTS_MATRIX.md`;
- the code in `radar_ldm/`.

**Constraints for all new work.**
- Post-test supplementary only.
- Validation and training data only.
- No change to frozen models, results or verdicts.

## Summary
| ID | Requirement (proposal) | Implemented before today | Missing | Smallest meaningful completion | Compute | Status now |
|---|---|---|---|---|---|---|
| B1-ε | "The denoiser predicts the clean latent x₀ [8] (**compare with ε-prediction** [5])" | ε path in `train_ldm.py` (ε latent loss; x̂₀ = (z_t − √(1−ᾱ)ε̂)/√ᾱ clamped ±6 for geometry losses, weighted by batch-mean min(1, SNR)); unit-tested conversions | a trained ε model and the comparison | 1 Tiny-S ε-cosine run (seed 1, 30k steps, otherwise identical to Tiny-S s1) + held-out-validation comparison at DDIM 1/2/5/10/50 and DDPM-1000 | TPU ≈ 2.6 h (paid) + CPU eval (free) | **COMPLETE (post-test, validation, one seed)**: trained 2026-11-18 (PT-A); DDIM-1 OR-CD +0.043 [+0.019, +0.067] m vs x₀; ε better only with DDPM-1000 (−0.026 [−0.039, −0.014] m). Supp. §K.2 |
| B1-sched | "support at least two noise schedules (e.g., linear and cosine)"; project description: "perform experiments with model design on **noise schedules**, parameterizations, sampler step budgets"; success criteria: "a table that **compares noise schedules**, parameterizations and DDIM step budgets on the test split" | both schedules implemented and unit-tested | an empirical comparison. The basic bullet itself only requires *support*, but the project description and the success criteria promise an experiment | 1 Tiny-S x₀-**linear** run (seed 1, 30k) vs existing x₀-cosine s1 | TPU ≈ 2.6 h (paid) + CPU eval | **COMPLETE (post-test, validation, one seed)**: equal at DDIM-1 (+0.002 [−0.002, +0.006] m); linear degrades less with more steps (DDPM-1000 −0.039 [−0.057, −0.025] m). Supp. §K.2 |
| B2 | "Implement the standard stochastic reverse sampling … conditioned on the same radar frame. Decode … back-project … Use the EMA weights" | sampler implemented and unit-tested vs `diffusers` | run on a trained model | DDPM-1000 on the frozen Tiny-S (3 seeds), all 5 176 validation frames (held-out 4 664 reported), same z_T as DDIM | CPU only (free) | **COMPLETE (post-test), under reproduction-gate Amendment 1 (pending approval)**: pooled OR-CD +0.043 m [+0.015, +0.073] vs DDIM-1 |
| B3 | "variable step budgets (e.g., 1, 2, 5, 10, 50 …) to measure the accuracy–latency trade-off" | quality 1/2/5/10 (seed 0, 512 frames, τ 0.5); latency 1/2/5/10/50 | DDIM-50 quality; budgets on the held-out set and on all seeds | DDIM 1/2/5/10/50 with the frozen Tiny-S (3 seeds), held-out validation, τ 0.5 and τ* 0.70 | CPU only (free); DDPM-1000 *latency* needs TPU (≈ 2 min, inside the temporal session) | **COMPLETE (post-test), under Amendment 1**: DDIM-50 OR-CD +0.021 m [+0.005, +0.037] vs DDIM-1 (3 seeds, 4 664 held-out frames) |
| D2(a) | "Range-image and point-cloud grids (radar / prediction / LiDAR ground truth) generated with: (a) DDPM (full step budget) using EMA weights" | none | grid | grid from the saved DDPM-1000 outputs of the CPU run (pre-listed gallery frames) | CPU (free) | **COMPLETE (post-test)**: supp. Figs. S10–S11 |
| D2(b) | "(b) DDIM with several step budgets" | F30 (DDIM-1/5, BEV), F29 (DDIM-1) | DDIM-50 | same grid: DDIM-1/5/50 + DDPM-1000 | CPU (free) | **COMPLETE (post-test)** |
| D2(c–e) | metrics, radar ablation, params, latency for the new configurations | – | metrics and latency of new models | from the CPU evaluation; latency of the temporal model on TPU | inside the temporal session | **done**: ε and linear (metrics, radar ablation via training-time validation, parameters unchanged). Temporal model: metrics from the CPU evaluation, +3 parameters. TPU latency (2026-11-19): DDIM-1 15.3 ms, DDIM-5 49.1 ms, plus host alignment 543 ms per frame. |
| Optional | "Condition the denoiser on 3 or 5 consecutive radar frames aligned to the current frame by ego-pose, fuse them with learned per-frame weights and frame dropout, and measure the gain over single-frame radar." | nothing in `radar_ldm` (old non-causal SD2-based temporal code existed only in the earlier project) | everything | `radar_ldm/temporal.py`: causal K = 3, oracle-pose warp of 3-D encoder features, learned per-frame softmax weights, frame dropout 0.2; 1 run (seed 1, 30k) vs single-frame Tiny-S s1; inference ablations (repeated current frame, no alignment, past dropped) | TPU ≈ 4–7 h [S] (paid) + CPU eval | **COMPLETE (post-test, validation only, one training seed).** The first design (feature warp) reached 1 395 steps at 16.7 s/step. The third design (input-space alignment, a reported variant) trained the full 30 000 steps over two sessions (resumed at 20 100). **Gain over single-frame Tiny-S s1, DDIM-1:** OR-CD −0.013 [−0.017, −0.010] m (0.215 vs 0.228), OR-F +0.021 [+0.017, +0.025]. The gain holds in all three ego-motion tertiles. Dropping or not warping the past frames removes it. Supp. §K.3, Table S14. |

## Other items re-checked
| Item | Finding |
|---|---|
| D1 loss curves, D2(d) radar ablation, D2(e) params/latency, D3 documentation | complete (no action) |
| EMA vs raw weights | in the plan, **not a proposal requirement** ("Use the EMA weights for the best samples" is satisfied). The raw weights of every checkpoint are saved, so a CPU comparison is possible for free. **Optional; not in the minimum plan.** |
| Proposal success criterion "table … on the **test** split" | **cannot be met for any new experiment**: the test split was used once (2026-11-15). New comparisons are validation-only. This is reported as a deviation and must not be hidden. |
| Tiny-M, elevation-collapse control, lite encoder, loss ablation | in the revised plan only, **not proposal requirements**; not proposed for completion |

## What the course rules imply (unchanged; not resolved by experiments)
- **Optional Requirement.** Completed (post-test, validation only). The temporal model was trained to 30 000 steps and its gain over single-frame radar was measured (supp. §K.3). The deviations from the proposal are stated: input-space instead of feature-space alignment, oracle poses, one training seed and no test-split evaluation. The three-seed diffusion-vs-regression study remains a separate *additional* exploration.
- **Observed-region change.** The change to observed-region supervision and evaluation (1.2, 1.13, D2c) still has no recorded course approval.
