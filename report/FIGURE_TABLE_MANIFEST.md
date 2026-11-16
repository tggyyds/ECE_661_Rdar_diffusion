# Figure and table manifest — final report draft (2026-11-15)

Every figure is produced by `figures/scripts/<ID>_*.py` from saved outputs; data hashes and git SHA are in `figures/manifests/<ID>.json`, captions in `figures/captions/<ID>.md`. Kind: **measured**, **calculated** or **conceptual** (as in `review/FIGURE_REGISTRY.csv`). Split: where the numbers come from.

## Figures in the main text
| Report label | Figure ID | Content | Kind | Split | Data source | Status |
|---|---|---|---|---|---|---|
| Figure 1 | F01 | Pipeline / architecture schematic | conceptual | – | code (`models.py`, `lidar_ae.py`, `train_ldm.py`); `figures/data/F01_architecture.json` | **new** (made for the report, no data) |
| Figure 2 | F28T | Criterion A (A1 per seed + pooled, A3) | measured | **test** | `figures/data/F28T_criterion_a.csv/json` | existing, unchanged |
| Figure 3 | F27T | Quality vs measured latency and vs GMAC (Pareto) | measured | **test** quality; latency measured on a validation frame | `figures/data/F27T_*.csv`, `F24_efficiency.csv` | existing; y-label corrected after the test (label only, data byte-identical; see Appendix D) |
| Figure 4 | F26T | Claim C: geometry, boundary MAE, uncertainty (ρ, AUSE) | measured | **test** | `figures/data/F26T_*` | existing, unchanged |
| Figure 5 | F29 | Range-image gallery, 4 frames (first listed frame per scene) | measured | **validation** only | gallery npz of the frozen validation evaluations + validation GT + obsmask_v1; `figures/data/F29_validation_gallery.npz` | **new** (made for the report; existing saved outputs, no inference, no test data) |

## Figures in the appendix
| Report label | Figure ID | Content | Kind | Split | Status |
|---|---|---|---|---|---|
| Figure C1 | F25T | Regression-S vs Tiny-S, all metrics, per seed and pooled | measured | test | existing |
| Figure C2 | F23 | DDIM step diagnostic (DDIM 1/2/5/10, η 0/1) | measured | validation (seed 0, 512 frames) | existing |
| Figure C3 | F29A | Range-image gallery, all 8 pre-listed frames | measured | validation | **new** |
| Figure C4 | F02 | Parameters and GMAC per component | calculated | – | existing (shows Tiny-M, never trained; caption says so) |
| Figure C5 | F06 | AE-v1 training/validation curves (proposal deliverable 1) | measured | train / validation | existing |
| Figure C6 | F09 | Tiny-S learning curve with radar controls (proposal deliverable 1) | measured | train / validation | existing |

Not used in the report:
- F04 (dataset statistics);
- F08 (noise schedules);
- F15 (preliminary J0 latency, superseded);
- F22/F24/F25/F26/F27/F28 (validation versions of the test figures; their numbers are in Appendix B).

## Tables
| Report label | Content | Source (no number typed from memory) |
|---|---|---|
| Table 1 | Models, parameters, GMAC, seeds | `figures/data/F24_efficiency.csv`, `results/gmac_calculated*.json`, run metadata |
| Table 2 | Main test results | `figures/data/F27T_final_table.csv`, `F27T_across_seeds.csv` (= review/FINAL_TEST_REPORT.md §2) |
| Table 3 | Radar controls on test (960 frames, τ 0.70) | `results/final_test/controls/*/summary.json` (existing evaluation summaries; nothing recomputed) |
| Table 4 | Criterion A (test vs validation) | `figures/data/F28T_criterion_a.csv`; validation: FINAL_VALIDATION_SUMMARY §3 |
| Table 5 | Efficiency (measured latency/memory, calculated params/GMAC) | `figures/data/F24_efficiency.csv`; components and DDIM-2/10/50 from `results/c3/session/latency_fixed.json` |
| Table 6 | Claim C on test | `figures/data/F26T_tests.csv`, `F26T_verdict.json`; validation: CLAIM_C_FINAL_VALIDATION_REPORT.md |
| Table A1 | Hyperparameters | `results/**/run_meta.json`, `results/runs/j2_ae_v1_s0/config.json`, `radar_ldm/scripts/train_ldm.py` |
| Table B1 | Held-out validation results | review/FINAL_VALIDATION_SUMMARY.md §1, §1.1 |

In-text numbers that are not in a table:
- per-seed A1 and A3 values: F28T;
- per-seed boundary differences and multiplicity: F26T;
- pooled range-MAE and UPF differences: F25T_paired_diff.csv;
- latency method: `radar_ldm/scripts/bench_latency.py`;
- AE quality: GATE_A_REPORT.md.

## Measured vs calculated vs estimated
- **[M] measured:** all quality metrics, latency, device memory, TPU cost.
- **[C] calculated:** parameter counts and GMAC (FLOP counter, batch 1).
- **Derived, not measured:** the "≈ 8.5 ms per extra DDIM step" (from DDIM-1 and DDIM-5).
- **Not reported:** no estimated latency or accuracy appears in any table. The post-test group balance (≈ $98.9) is an estimate and is not in the report.
