# Requirements coverage: final status and compliance risks (2026-11-16; updated 2026-11-19, all post-test work finished)

**Status legend.**
- **COMPLETE**: done as proposed.
- **COMPLETE (post-test)**: done after the one-time test, on validation only.
- **PARTIAL**: started or implemented, but not fully done.
- **MODIFIED**: done differently from the proposal.
- **NOT COMPLETED**.

Full evidence:
- `report/REQUIREMENTS_COVERAGE.md` (pre-Stage-1 audit);
- `review/posttest/MISSING_REQUIREMENTS_AUDIT.md`;
- supplement §I and §K.

## 1. Completed original requirements
| Requirement | Status | Evidence |
|---|---|---|
| B1 paired data (128×32×128 cube; 1×128×512 range image; synchronisation; duplicate exclusion) | COMPLETE | supp. §A; `data.py` |
| B1 LiDAR AE → 4×16×64 latent | COMPLETE | AE-v1, GATE_A_REPORT; supp. Fig. S2 |
| B1 forward noising, noised-latent utility, ≥ 2 schedules *implemented*, sinusoidal t-embedding + MLP | COMPLETE | `diffusion.py`, unit tests |
| B1 Conv3D radar encoder, learned range collapse, zero-init multi-scale injection | COMPLETE | `models.py`; radar controls |
| B1 latent + Tversky + Huber + normal + truncated-Chamfer losses; EMA, sampling with EMA | COMPLETE (masked variants, see §4) | `train_ldm.py` |
| B2 DDPM ancestral sampling on a trained model, decode, back-project, EMA | **COMPLETE (post-test)** | CPU run, frozen Tiny-S seeds 0–2, 4 664 held-out validation frames (supp. §K.1). Reported under **Amendment 1** of the reproduction gate (approved by the user 2026-11-16) |
| B3 DDIM budgets 1, 2, 5, 10, 50 and accuracy–latency trade-off | **COMPLETE (post-test)** for DDIM-50 quality; latency 1–50 measured before the test | supp. §K.1 table + figure |
| D1 training logs and loss curves | COMPLETE | supp. Fig. S2 |
| D2(a) range-image + point-cloud grids with DDPM, full budget, EMA | **COMPLETE (post-test)** | supp. Figs (PT02a/b): all 8 pre-listed validation frames, radar / GT / DDIM-1/5/50 / DDPM-1000 |
| D2(b) grids with DDIM at several budgets | **COMPLETE (post-test)** | same figures; F30 |
| D2(c) IoU, Chamfer, Hausdorff, F@0.25 | COMPLETE / MODIFIED (observed-region versions + unmasked diagnostics; HD95 reported, max-HD in the per-frame files) | main Table 1; supp. §C |
| D2(d) radar vs zero/shuffled radar | COMPLETE; temporal model (post-test, training-time validation, 512 frames): OR-CD 0.208 → 1.031 m (zero) / 1.214 m (shuffled) | supp. Table S5; §K.3 |
| D2(e) parameters and latency | COMPLETE; DDPM-1000 TPU latency **measured post-test**: 9.30 s per frame (batch 1; DDIM-50 432 ms, DDIM-1 14.1 ms; session 2026-11-18, `results/posttest/tpu_ptd/latency_tinys_s0_ddpm.json`). Temporal model (post-test, 2026-11-19, `results/posttest/tpu_ptf/latency_tmp3.json`): DDIM-1 15.3 ms, DDIM-5 49.1 ms, plus 543 ms host-CPU alignment per frame | supp. Table S6 |
| D3 hyperparameters and commands | COMPLETE | `radar_ldm/README.md`, supp. §B |

## 2. Completed post-test, and the one item that cannot be completed
| Requirement | Status | What is missing |
|---|---|---|
| B1 "compare with ε-prediction" | **COMPLETED POST-TEST (validation only, one training seed)** | PT-A trained on TPU 2026-11-18 (second approved retry round, pass 3; $7.25 of the session cap). Evaluated on the 4 664 held-out validation frames, DDIM 1/2/5/10/50 + DDPM-1000 (supp. §K.2, `figures/data/PT03_new_models.csv`). ε is worse than x₀ at 1–10 steps (DDIM-1 OR-CD +0.043 [+0.019, +0.067] m), better only with DDPM-1000. Not test-confirmed, not pre-registered. |
| Noise-schedule experiment (project description; Heilmeier "table comparing noise schedules") | **COMPLETED POST-TEST (validation only, one training seed)** | linear vs cosine (x₀), same session and evaluation (supp. §K.2, Table "ptnew"). Equal at one step; linear degrades less with more steps (DDPM-1000 OR-CD −0.039 [−0.057, −0.025] m). The table is on validation, not test (deviation, supp. §I). |
| Heilmeier success criterion: comparison table **"on the test split"** | **PARTLY MET (2026-11-23)** | supp. Table S11 (`supp_tables/T_criterion.tex`) compares sampler budgets, parameterisations and schedules; test columns come from the frozen one-time test and exist only for DDIM-1/5 of x₀/cosine; everything else is validation-only (user decision 2026-11-23: no new test access). Stated as a deviation in supp. §I |
| DDPM-1000 latency | **MEASURED** (post-test): 9.30 s, batch 1, TPU v6e | supp. §K.1 table and §K.3 |

## 3. Optional requirement: temporal multi-frame conditioning (original proposal)
| Item | Status |
|---|---|
| 3 consecutive frames, aligned by ego-pose, learned per-frame weights, frame dropout | **COMPLETE (post-test, validation only, one training seed)** | **Final:** the input-space-aligned variant (past cubes warped on the host CPU with the same oracle poses and trilinear interpolation; fusion, dropout and seed unchanged) was trained to 30 000 steps. PT-E (2026-11-18, $8.35) reached step 20 100, where the memory guard tripped on a post-validation transient. PT-F (2026-11-19, $4.61) resumed it to 30 000. TPU latency: DDIM-1 15.3 ms, DDIM-5 49.1 ms, plus 543 ms host alignment per frame. Supp. §K.3, Table S15, temporal figure (`supp_pt04_temporal`). **History:** PT-B ran 2026-11-18 (7.18 h, $9.70) but trained at 16.7 s/step on TPU (≈65× the single-frame models; most likely the gather-based warp on XLA, not profiled) and stopped at its time bound as pre-specified. Validation (4 664 frames): aligned past frames beat dropped (OR-CD −0.011 [−0.017, −0.004] m) and unwarped (−0.020 [−0.023, −0.016] m) past frames within the same model; vs the 30k-step single-frame model it is far worse (0.434 vs 0.228 m), confounded by 21× shorter training. TPU latency not measured (no session time left). A second, approved attempt with a TPU-friendly warp (PT-C, $0.45) ran at 2.2 s/step and was stopped by its pre-set speed gate (0.7 s/step); 30k steps would need ≈ 18 h. Supp. §K.3. |
| "measure the gain over single-frame radar" | **MEASURED (post-test, validation, 4 664 held-out frames).** DDIM-1 vs frozen single-frame Tiny-S s1: OR-CD −0.013 [−0.017, −0.010] m (0.215 vs 0.228; −5.6 %), OR-F +0.021 [+0.017, +0.025], range MAE −0.019 [−0.030, −0.011] m; DDIM-5 is similar. Within the model, aligned beats dropped (−0.015 m) and unwarped (−0.029 m) past frames. The gain holds in all three ego-motion tertiles (−0.007 / −0.017 / −0.015 m). The CIs cover frames, not training seeds; the frozen single-frame seeds give 0.224–0.231 m. |

The original Optional Requirement is therefore **completed**, with a validation-only (post-test) evaluation. The deviations from the proposal are stated: input-space alignment, oracle poses, one training seed, and no test-split evaluation (forbidden after the one-time test).

**Separate from the Optional Requirement:** the three-seed diffusion-vs-regression study (boundary error, uncertainty) is complete and test-confirmed. It is presented as an *additional exploration*, **not** as a substitute for the Optional Requirement.

## 4. Changes that may require course-staff approval (none obtained; the team decided not to contact the TA)
1. **Observed-region supervision and evaluation.** This modifies B1-1.2 / 1.13 / D2(c). It is reported transparently, with unmasked diagnostics.
2. **Validation-only evaluation of every post-test experiment**, instead of the proposal's test-split comparison table.
3. **Oracle (ground-truth) poses for temporal alignment.** The proposal says "aligned … by ego-pose" without specifying the source; this is stated as oracle.

## 5. Compliance-risk summary (for your review)
| Risk | Severity | Mitigation / decision needed |
|---|---|---|
| Optional Requirement | **low** (resolved 2026-11-19) | trained to 30 000 steps and gain measured on validation (supp. §K.3). Remaining caveats: one training seed, input-space alignment variant, and the 543 ms CPU alignment cost |
| ε comparison and schedule experiment | **low** (resolved) | completed post-test on validation (one seed); the only remaining gap is that the comparison table is not on test (row below) |
| Reproduction gate of the post-test protocol failed its per-frame maximum (2 of 5 176 frames, sparse outdoor sequence; mean \|Δ\| < 0.7 mm) | low (process; resolved) | **Amendment 1 approved by the user 2026-11-16** (`review/posttest/POST_TEST_EXPERIMENT_PROTOCOL.md`); B2/B3 numbers are reported under it and labelled so in supp. §K.1 |
| Test-split comparison table impossible for new experiments | medium | partly met by supp. Table S11 (test columns only where the frozen test ran); deviation stated in supp. §I |
| Observed-region change not approved | medium | already disclosed in the paper and the supplement |
| Poster | resolved (2026-11-24) | built from the official template: `report/poster/ECE661_Poster.pptx` + `ECE661_Poster.pdf` (build: `report/poster/build_poster.py`). Author names are still placeholders |
