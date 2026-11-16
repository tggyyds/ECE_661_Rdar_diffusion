# Contributions and the exact evidence behind each claim (revised report, 2026-11-16)

**Rules applied:**
- Every number is copied from a frozen analysis file (path given); nothing was recomputed.
- "Test" means the one-time locked evaluation of 2026-11-15 (commit c4c44ed).
- [M] = measured, [C] = calculated.

## C1 — Lightweight radar-to-LiDAR reconstruction (system contribution)
**Claim as written.** An end-to-end radar-conditioned latent diffusion pipeline (3.29 M parameters, one DDIM step) reaches the pre-registered margin of the 925 M SD2-initialized reference on *observed-region* geometry, with far lower cost.

| Statement | Evidence | Source file |
|---|---|---|
| OR-Chamfer ratio Tiny-S / SD2 = 1.033 [0.992, 1.061] (≤ 1.15 required) | Pooled two-stage bootstrap, 3 seeds | `figures/data/F28T_criterion_a.csv`; `review/FINAL_TEST_REPORT.md` |
| OR-F difference −0.022 [−0.039, −0.005] (≥ −0.05 required) | same | same |
| Per-seed ratio 1.027 / 1.029 / 1.043 | per-seed paired bootstrap | `F28T_criterion_a.csv` |
| 281× fewer parameters [C], 9.1× fewer GMAC [C] | 3.29 M vs 925.5 M; 11.05 vs 101.07 GMAC | `figures/data/F24_efficiency.csv`, `results/gmac_calculated*.json` |
| 3.9× lower batch-1 latency [M]: 14.9 vs 58.6 ms | median of 50 timed calls after 5 warm-up calls, TPU v6e, fp32 | `F24_efficiency.csv`; `radar_ldm/scripts/bench_latency.py` |
| Uses the radar | Zero radar 1.02–4.15 m, shuffled 1.32–1.38 m, vs 0.28–0.30 m with radar (test, 960 frames) | `results/final_test/controls/*/summary.json` |

**What is not claimed.**
- No architectural novelty. LDM, ControlNet-style zero-init injection and Lotus-style x₀/single-step are prior work, and the design follows the proposal.
- No claim of superiority over SD2. SD2's F-score advantage is significant.
- No claim of unmasked or complete 3-D reconstruction quality. SD2's unmasked Chamfer is 0.30 m vs 1.02–1.12 m for our models.
- Tiny-L does **not** meet the lightweight clause: it is only 34× smaller than SD2, against the 100× required.

## C2 — Controlled quality–efficiency evaluation (evaluation contribution)
**Claim as written.** All five systems are compared under one protocol: observed-region metrics plus UPF and unmasked diagnostics, measured latency and memory, calculated parameters and compute, and sequence/seed-aware CIs.

| Statement | Evidence | Source |
|---|---|---|
| ≈ 65 % of the target can never be observed; 46 / 128 rows can contain a return | FoV audit on train + validation data | `review/FOV_AUDIT.md`, `review/DATA_PROTOCOL.md` |
| Label shares OCCUPIED 13.4 % / FREE 5.0 % / UNKNOWN 81.7 % (training pixels) | obsmask_v1 statistics | `review/DATA_PROTOCOL.md` |
| Main test table (Table 2) | per-model test evaluation at τ* = 0.70 | `figures/data/F27T_final_table.csv`, `F27T_across_seeds.csv` |
| Pareto: SD2 dominated in latency and in GMAC | F27T | `figures/data/F27T_pareto.csv` |
| Test harder than validation (+0.06–0.07 m OR-CD for every learned model) | comparison of Table 2 with Appendix B | `review/FINAL_TEST_REPORT.md`, `review/FINAL_VALIDATION_SUMMARY.md` |
| CFAR baseline OR-CD 0.999 m (test) | B0 run with α selected on validation | `review/FINAL_TEST_REPORT.md` |

**Caveat.** The observed-region protocol is a *modification* of the proposal's evaluation and was not approved by the course. It is reported together with both bounding diagnostics, not instead of them.

## C3 — Value and limitations of diffusion (main exploration beyond the Basic Requirements)
**Claim as written.**
- Over three seeds, diffusion establishes **no** global Chamfer or HD95 advantage over an architecture-matched regressor.
- It lowers range error, including near boundaries, but not boundary-specifically.
- It provides a sample-spread uncertainty that ranks errors but is not calibrated.

| Statement | Evidence (test, pooled 3 + 3 seeds) | Source |
|---|---|---|
| OR-CD difference +0.0015 [−0.0085, +0.0155] m, p 0.83 | two-stage bootstrap | `figures/data/F26T_tests.csv` |
| OR-HD95 difference +0.003 [−0.034, +0.046] m, p 0.87 | same | same |
| BR-MAE (δ 0.5 m) −0.060 [−0.085, −0.034] m, p 0.0005; per seed −0.058 / −0.064 / −0.057 | same | `F26T_tests.csv` |
| δ 0.25 m: −0.059 [−0.083, −0.033]; δ 1 m: −0.060 [−0.083, −0.036] | sensitivity | `F26T_tests.csv` |
| Whole-image range MAE −0.060 [−0.082, −0.038] m; UPF −0.044 [−0.113, −0.010] | F25T (separate bootstrap stream) | `figures/data/F25T_paired_diff.csv` |
| Not boundary-specific: relative boundary gain 7.1–7.8 % ≤ whole-image gain 8.1–10.4 % | per seed | `review/FINAL_TEST_REPORT.md` / `CLAIM_C_FINAL_VALIDATION_REPORT.md` |
| Spearman ρ 0.425 [0.385, 0.457]; AUSE ratio 0.489 [0.446, 0.537] | K = 8 DDIM-1 draws | `F26T_tests.csv` / `F26T_verdict.json` |
| Holds in every sequence and seed (ρ 0.30–0.50, worst AUSE 0.64); 7-draw ρ 0.416 | per-pair analysis | `figures/data/F26T_per_sequence.csv` |
| Multiplicity: Holm over geometry rejects only boundary (adj. p 0.0015); Holm/Bonferroni over 4 paths reject boundary and uncertainty (adj. p 0.002) | frozen addendum | `F26T_verdict.json` |
| DDIM-5 reverses the boundary result: +0.081 [+0.046, +0.130] m | same test | `F26T_tests.csv` |

**Required disclosures** (all are in the report, §4.4 and §8):
- The operational Claim C definitions were written after the seed-0 validation Chamfer/HD95 comparison was known. They were fixed before any boundary or uncertainty result and before test access.
- Tiny-S seed 0 used a different (non-capturable) AdamW path.
- The uncertainty is a ranking, not a calibrated interval.

## Negative results (reported as findings, not hidden)
| Finding | Evidence |
|---|---|
| More DDIM steps hurt | Test: DDIM-5 vs DDIM-1, OR-CD +0.016 m, OR-F −0.022, range MAE +0.13 m (Table 2). Validation seed 0: OR-CD +0.000 / +0.012 / +0.020 m at 2 / 5 / 10 steps (`figures/data/F23_ddim_diag_summary.csv`). Supervised-row x₀ error rises 0.546 → 0.743 → 0.802 (`F23_inband_paired_vs_ddim1.csv`). |
| Exception | HD95 improves slightly at 2–5 steps on validation (−0.055 [−0.101, −0.027] at DDIM-2) but is worse on test with DDIM-5 |
| 8× capacity gives only 5 % | A3 5.0 % [3.3, 6.7] (1 seed) |
| Over-prediction into unobserved space | UPF 0.27–0.38 vs 0.17 (SD2), unmasked CD 1.02–1.12 vs 0.30 m |

## Statements deliberately NOT made
- "State of the art", "novel architecture" or "diffusion is better than regression".
- "Equivalent to SD2" or "equivalent to regression". Non-significance is not equivalence.
- "Completed temporal conditioning", "compared noise schedules or parameterisations" or "DDPM results". None of these was run.
- Any claim that the course approved the observed-region modification or a substitute optional requirement.
