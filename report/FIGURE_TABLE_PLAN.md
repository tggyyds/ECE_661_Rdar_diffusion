# Figure and table plan: revised report (`FINAL_REPORT_REVISED.md`) and poster

**Principles:**
- Test results lead.
- Validation-only material is labelled as such in the caption.
- No figure repeats another without adding information.
- All figures come from saved outputs; no inference was run and no test data was read for any figure created after the test.
- Kinds follow `review/FIGURE_REGISTRY.csv`: **measured**, **calculated** or **conceptual**.

## Main-text figures
| Report label | ID | Shows | Split | Kind | Reader's takeaway (stated in the caption) | Status |
|---|---|---|---|---|---|---|
| Figure 1 | F01 | Pipeline: radar encoder → zero-init injection → tiny U-Net → AE decoder → mask/τ → 3-D points; training-only paths dashed | – | conceptual | what was implemented; Regression-S = same network with zero latent and fixed t | existing (2026-11-15) |
| Figure 2 | F28T | Criterion A: A1 per seed + pooled, A3 | **test** | measured | every clause's CI on the passing side | frozen, unchanged |
| Figure 3 | F27T | OR-CD vs measured latency and vs GMAC (Pareto) | **test** quality; latency on a validation frame | measured | SD2 dominated; more steps cost latency and lose quality; sub-ms latency gaps not meaningful | frozen data; **y-label corrected after the test (presentation only, documented in Appendix D)** |
| Figure 4 | F26T | Claim C: per-seed/pooled CD, HD95, BR-MAE; ρ and AUSE; per-sequence | **test** | measured | no CD/HD95 advantage; boundary MAE and uncertainty pass | frozen, unchanged |
| Figure 5 | **F30** | Radar BEV / LiDAR GT / Tiny-S DDIM-1 / DDIM-5 point clouds (top-down), observed vs UNKNOWN points coloured | **validation** only | measured | observed structure recovered; extra surfaces in unobserved directions; 5 steps noisier | **new 2026-11-16** (saved outputs; Basic Deliverable 2b, partial) |

## Appendix figures
| Label | ID | Shows | Split | Why it is in the appendix |
|---|---|---|---|---|
| C1 | F25T | Tiny-S vs Regression-S, all metrics, per seed + pooled, τ* and τ 0.5 | test | supports §5.4; overlaps Figure 4 for CD/HD95 |
| C2 | F23 | DDIM step diagnostic (x₀ error by step; metric change vs DDIM-1) | validation (seed 0, 512 frames, τ 0.5) | Table 7 carries the numbers |
| C3 | F29 | Range images, all four learned models, 4 frames | validation | shows the SD2-vs-ours behaviour in unobserved regions; F29A (8 frames) is not used, to avoid repetition |
| C4 | F02 | Parameters and GMAC per component | calculated | Table 1 / 5 carry the totals |
| C5 | F06 | AE training curves | train / validation | Basic Deliverable 1 |
| C6 | F09 | Tiny-S learning curve with radar controls | train / validation | Basic Deliverable 1 |

**Dropped from the revised report:**
- F29A (duplicates F29 with more frames);
- validation versions F22, F24–F28 (their numbers are in Appendix B);
- F04, F08, F15.

## Tables
| Label | Content | Source |
|---|---|---|
| Table 1 | Models: who trained them, backbone, AE, inference, params, GMAC, seeds | `F24_efficiency.csv`, run metadata, `review/RADAR_DIFFUSION_BASELINE_AUDIT.md` (SD2 components) |
| Table 2 | Main test comparison (OR metrics + UPF + unmasked) | `figures/data/F27T_final_table.csv`, `F27T_across_seeds.csv` |
| Table 3 | Radar controls on test | `results/final_test/controls/*/summary.json` |
| Table 4 | Criterion A, test and validation | `F28T_criterion_a.csv`; FINAL_VALIDATION_SUMMARY §3 |
| Table 5 | Efficiency [M]/[C] | `F24_efficiency.csv`; `results/c3/session/latency_fixed.json` |
| Table 6 | Claim C on test (+ validation column) | `F26T_tests.csv`, `F26T_verdict.json`; CLAIM_C_FINAL_VALIDATION_REPORT |
| Table 7 | **Ablations (new layout)**: DDIM 1/2/5/10 on validation with paired CIs; DDIM-5 and Tiny-L on test | `figures/data/F23_ddim_diag_summary.csv` (τ 0.5); Table 2; A3 |
| Table 8 | **Requirement coverage (new)** | `report/REQUIREMENTS_COVERAGE.md` |
| Table 9 | **Claim → evidence → strength (new)** | `report/CONTRIBUTIONS_EVIDENCE.md` |
| A1 | Hyperparameters | run metadata |
| B1 | Held-out validation results | FINAL_VALIDATION_SUMMARY §1 |

**Validation versus test**, as stated in every caption:
- Tables 2–6: test.
- Table 7: mixed; the "Split, frames, τ" column says which.
- Figure 5, Figures C2 and C3, Table B1: validation only.

## Poster subset (see `POSTER_CONTENT_PLAN.md`)
Figures 1, 3 and 5; a reduced Table 2 (OR-CD, OR-F, UPF, unmasked CD, params, latency); a reduced Table 6; and Figure 2 if space permits.
