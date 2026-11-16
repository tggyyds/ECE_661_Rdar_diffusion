# PROJECT_STATUS.md

Last update: 2026-11-15, evening. Training is finished and all results are frozen. The one-time final test was **executed** (c4c44ed): criterion A met, Claim C Supported on test. The test split is used up; there will be no re-test or tuning. Full report draft written: `report/` (see below). No experiments remain.

## Completed
- Proposal review, master plan, data protocol (obsmask_v1: generated, validated on 42 710 frames, uploaded).
- FoV/elevation audit; Radar-Diffusion audit (NO-GO, related work only); SD2-Radar-Large naming.
- J0 TPU feasibility (europe-west4-a flex, $1.64); batch ≥ 32 rule.
- Dataset (52 GB) uploaded to the bucket (476 s).
- `radar_ldm/`: data loader (duplicate exclusion, test lock, hole-filled AE input), masked geometry losses, AE training with provenance / atomic checkpoints / bucket sync / resume, diffusion schedules + DDPM + DDIM samplers — **13/13 CPU unit tests pass** (vs diffusers).
- Figure infrastructure (`figures/`):
  - F02, F04, F06, F08, F09 (to 30k), F22 (Tiny-S 30k vs SD2, with valid TPU latency) and F23 (DDIM step diagnostic) are final.
  - F15 is preliminary: J0 latency with untrained weights; the never-executed SD2 timing was removed. Superseded by the C3 measurements (F22, GATE_C_REPORT B6.2).
- J4 Tiny-S main run complete (30k); C1 SD2-Radar-Large vs Tiny-S evaluation complete; C3 valid latency/memory + 30k full-split evaluation + DDIM diagnostic complete.
- radar_ldm: models.py (params verified), train_ldm.py (diffusion/regression/elev-collapse, CPU-tested), metrics.py, ae_oracle_diag.py.

## Running
- Nothing. No open sessions. The one-time final test is complete (2026-11-15); the test split is not used again.

## Final test (2026-11-15, one-time, Option T) — review/FINAL_TEST_REPORT.md
- Lock 3883eef ("Go: Option T"); TPU session 3359ec80, 1.63 h, $2.205; 16/16 VM runs and 9 Claim C runs, B0 and F25T-F28T all rc 0; 7368 test frames.
- Criterion A **met on test**: A1 OR-CD ratio Tiny-S/SD2 1.033 [0.992, 1.061], dF -0.022 [-0.039, -0.005]; A2 9.1x / 281x; A3 Tiny-L improvement 5.0 % [3.3, 6.7]. Caveats: Tiny-L 1 seed and itself only 34x smaller than SD2; Tiny-M not trained.
- Claim C **Supported on test**: BR-MAE -0.060 [-0.085, -0.034] m (24/24 sequence-seed pairs); rho 0.425 [0.385, 0.457]; AUSE ratio 0.489 [0.446, 0.537]; OR-CD and HD95 no established difference; not boundary-specific; ranking, not calibration.
- Test is harder than validation for every model (OR-CD +0.06-0.07 m); SD2 still far better under the unmasked protocol (0.30 vs 1.02-1.12 m); UPF 27-38 % vs 17 % for SD2.

## Final-test readiness (2026-11-15; historical, before the test was run)
- Final validation package: review/FINAL_VALIDATION_SUMMARY.md, review/CLAIM_C_FINAL_VALIDATION_REPORT.md, F27 (final table + quality-latency Pareto), F22-F26.
- Frozen configuration: review/FINAL_TEST_FREEZE.json (checkpoints, SHA256, DDIM-1, tau*, metrics, code hashes); `python radar_ldm/scripts/test_freeze.py verify` -> 32 local files OK, Tiny-L bucket-only.
- Protocol: review/FINAL_TEST_PROTOCOL.md, executed once on 2026-11-15 (Option T; orchestration mock-rehearsed in 17 scenarios, protocol §11.2).
- Memory guard: review/MEMORY_GUARD_AUDIT.md (defect recorded; completed runs unaltered; guard v2 opt-in, CPU-tested; no TPU validation authorized).
- Budget: $37.58 confirmed (our sessions); group balance ~$102.0 ESTIMATE until broker verification; budget/PARALLEL_RESERVATION_AUDIT.md (failed parallel reservations: $0, no overlapping billable session).
- Report draft: review/REPORT_RESULTS_LIMITATIONS_DRAFT.md.
- 2026-11-15 (later, $0, no test access): test-mode plumbing finished and dry-run tested (FINAL_TEST_PROTOCOL §7, §11): lock-gated claim_c_cpu.py / b0_cfar.py test modes (validation reproduction exact), figures/split_mode.py + F25T-F28T analysis (validation data byte-identical), launchers run_final_test_vm.sh (MODE vm/local/dry) and run_final_test_cpu.sh, freeze rebuilt (37 files).
- New F28 (criterion A, 3 Tiny-S seeds, validation): A1 met (ratio 1.006 [0.968, 1.041]; dF -0.016 [-0.030, -0.005]); A2 met; A3 met (Tiny-L improvement 7.7 % [5.4, 9.5 %] vs the 3-seed Tiny-S mean; Tiny-L 1 seed, its seed variability not in the CI). Tiny-L itself fails the >= 100x parameter requirement (34x).

## Latest results (validation; test results above and in FINAL_TEST_REPORT.md)
- **J4 Tiny-S: complete (30 000 steps).**
  - Pre-registered 15k-vs-30k rule: 15k is 3.5 % worse than 30k (> 2 %), so later runs use 30k.
  - At 30k (512 frames, DDIM-1, τ 0.5): OR-CD 0.2241 m, OR-F 0.738.
  - Controls: zero radar OR-CD 3.14, shuffled radar 1.21.
  - DDIM-5 is still significantly worse than DDIM-1.
- **Tiny-S 30k vs SD2-Radar-Large on identical validation frames** (F22; SD2 from C1, Tiny-S 30k from C3):
  - On the 4664 held-out frames at τ\* = 0.70, Tiny-S DDIM-1 has an OR-CD ratio of **1.022 [0.985, 1.055]** and ΔOR-F of **−0.019 [−0.035, −0.005]**.
  - **Criterion A (Tiny-S vs SD2 part) is met**, with both CIs inside the margins, 9.1× fewer GMAC and 281× fewer parameters. (Superseded by F28, 2026-11-15: with 3 Tiny-S seeds, A1/A2/A3 are all met on validation; see FINAL_VALIDATION_SUMMARY §3 for the caveats.)
  - DDIM-5 meets it on the point estimate only (ΔF −0.045, CI to −0.065).
  - **Tiny-S is clearly worse on UPF** (0.27 vs 0.15) and on range MAE (×1.07); it is better on OR-IoU and OR-HD95.
- **TPU latency (valid, C3; fp32, batch 1, end to end):**
  - Tiny-S DDIM-1 **14.9 ms** vs SD2-Radar-Large **58.6 ms** (3.9×); batch-32 per frame 2.05 vs 7.65 ms (3.7×).
  - Peak device memory 0.92 GB vs ≤ 5.86 GB (an upper bound for SD2, measured in the same process).
  - Each extra DDIM step adds ≈ 8.5 ms.
- **DDIM diagnostic (F23):** more steps make geometry monotonically worse (DDIM-10: OR-CD +0.020 m, ΔF −0.040), and η 1 does not help. Use DDIM-1.
  - CPU follow-up: on the 6 supervised latent rows, the x0 error rises with every step (0.546 → 0.743 at DDIM-5); the earlier falling all-row error came from unsupervised rows.
- **Claim C, seeds 0 + 1 + 2 (CPU, frozen protocol; review/CLAIM_C_REPORT.md, F26): Supported (final, 3 of 3 seeds; validation only).** Pooled BR-MAE Tiny-S DDIM-1 − Regression-S −0.055 m [−0.091, −0.023] (seeds −0.050 / −0.051 / −0.065; ≈ the general range-MAE gain, so probably not boundary-specific); uncertainty ρ 0.429 [0.406, 0.455], AUSE ratio 0.462 [0.432, 0.496], 0 invalid frames; OR-CD −0.0054 [−0.0118, +0.0005] (p 0.073) and OR-HD95 n.s. (not equivalence). Robust to Holm / Bonferroni. DDIM-5 is worse than regression at boundaries.
- **E2 seed 2 (BATCH_E2_REPORT, F25):** held-out τ\* OR-CD Regression-S 0.2309, Tiny-S DDIM-1 0.2235 (diff −0.0075 [−0.0133, −0.0016]). Pooled over 3 seeds Tiny-S DDIM-1 is better on OR-F (+0.012), OR-IoU (+0.007), range MAE (−0.051), UPF (−0.023); OR-CD and HD95 n.s. Regression-S reproduces across seeds; Tiny-S s0 is the weakest Tiny-S seed (s1, s2 better on OR-CD/HD95/range MAE; s0 also used the non-capturable optimizer path).
- **E1 seed 1 (BATCH_E1_REPORT §5, F25):** held-out τ\* OR-CD Regression-S 0.2338, Tiny-S DDIM-1 0.2276; Tiny-S better on OR-F, OR-IoU, range MAE, UPF (both seeds and pooled); OR-CD pooled −0.0043 [−0.0098, +0.0007] n.s.; HD95 n.s. Seed 0 vs 1: Regression-S reproduces; Tiny-S s1 slightly better than s0 (OR-CD −0.003, CI excludes 0).
- **Batch D2 (F24, validation, 1 seed each; BATCH_D_REPORT §7):**
  - **Regression-S vs Tiny-S: no significant difference on Chamfer or HD95 (not evidence of equivalence; no equivalence margin defined).** Held-out OR-CD 0.2334 vs 0.2309, diff +0.0025 [−0.0009, +0.0048]; HD95 diff +0.001 [−0.036, +0.027]. **No diffusion advantage on Chamfer/HD95 at seed 0; no diffusion benefit is claimed. Claim C is still undecided** (its boundary-region and uncertainty arms and seeds 1–2 are pending). Tiny-S DDIM-1 is slightly better on OR-F (+0.008), range MAE (−8 %) and UPF.
  - **Tiny-L DDIM-1 improves on Tiny-S by 9.1 % OR-CD** (ratio 0.909 [0.898, 0.920]; pre-registered < 10 % → diminishing returns, marginal) and beats SD2-Radar-Large (OR-CD ratio 0.928 [0.900, 0.953], ΔF +0.012).
  - Same TPU batch-1 latency as Tiny-S (14.7 vs 14.9 ms), but 27.0 M params (34× fewer than SD2, which misses Criterion A's ≥ 100×), 15.7 GMAC, 1.63 GB.
  - Recompile fix (`--opt_device_scalars`) confirmed on TPU: no mid-run compile, no guard event in either run.
- **C2 memory fixes verified on TPU:**
  - no memory-guard event;
  - 33 processes constant;
  - validation after the first: < 3 GB transient, ~0 retained.
- **J2 AE-v1** (GATE_A_REPORT.md): accepted with a documented deviation (hole-sensitivity criterion failed, 23.6 % > 5 %).

## Next
1. Review of the report draft (`report/ECE661_final_report.md` → `.tex` / `.pdf`; open points in `report/OPEN_ISSUES.md`).
2. Verify the course deadline, page limit and template (not documented in the repository; `report/OPEN_ISSUES.md` §A).
3. No experiments, TPU sessions or test access remain or are authorized. (The final test and its plumbing were completed on 2026-11-15.)

## Blockers / risks
- **Flex capacity is uneven:**
  - overnight 9–10 Nov, 16 requests across all 5 zones gave 1 session;
  - daytime 10 Nov, 2 of 2 succeeded in europe-west4-a at 10–11:30 AM ET, then 0 of 4 at about 1:30 PM and 5:10 PM ET (europe-west4-a, southamerica-west1-a);
  - evening 10 Nov, 8:44 PM ET: europe-west4-a succeeded on the first request (C3);
  - 11 Nov, 12:11 AM ET: europe-west4-a succeeded on the first request (Batch D);
  - 11 Nov 1:14 PM ET to 11:41 PM ET: 0 of 19 (4 zones plus us-central1-b; Batch D2);
  - 12 Nov 10:56 AM ET: europe-west4-a succeeded on the first request (Batch D2);
  - on-demand has never produced a usable session.
- **Compile-cache hits on TPU** are unverified; this matters for the first validation's transient dip in a new session.
- **Cross-region egress** for europe sessions: billing unverified.

## TPU spend
| | $ |
|---|---|
| J0 (incl. failed attempts) | 1.79 |
| J2 (incl. failed us-east5-b attempt) | 2.04 |
| J4 segment 1 | 2.39 |
| Gate C (attempts $0.09 + session $0.65) | 0.74 |
| C1 (SD2 vs Tiny-S evaluation) | 1.62 |
| C2 (J4 17.6k → 30k) | 1.62 |
| C3 (latency + 30k evaluation + DDIM diagnostic; failed attempts $0) | 1.49 |
| Batch D (Regression-S to 6.3k, guard stop) | 1.22 |
| Batch D2 (Regression-S 6.3k → 30k, Tiny-L 30k, evaluations; 19 failed requests $0) | 7.90 |
| Batch E1 (Regression-S s1 to 1.1k, guard stop) | 0.61 |
| E1 recovery (Regression-S s1 1.1k → 30k, Tiny-S s1 30k, evaluations; 2 failed requests $0) | 7.97 |
| E2 (Regression-S s2 30k, Tiny-S s2 30k, evaluations; 2 failed session-B requests $0) | 8.21 |
| Final test (option T: 8 evaluations + 8 controls, one-time) | 2.21 |
| **Total spent (our sessions, ended)** | **39.78**. Broker group balance: $101.12 before the final-test quote (broker-reported at the quote; the earlier ≈ $102.0 estimate was $0.9 high); ≈ $98.9 after it (estimate until the next broker figure); $10.40 of group spend fell in windows without our sessions (probably other group members; budget/RECONCILIATION.md) |

## Proposal coverage (final; details in report/PROPOSAL_COVERAGE_CHECKLIST.md)
- **Done:**
  - data and AE (accepted with a documented deviation);
  - schedules, q_sample, t-embedding, radar encoder, tiny U-Net, zero-init and losses;
  - EMA, used for every evaluation;
  - DDIM 1/2/5/10 evaluated;
  - Tiny-S and Regression-S × 3 seeds, Tiny-L × 1, SD2 and B0;
  - radar controls, latency and memory;
  - one-time test.
- **Code only (unit-tested, never run on a trained model):** DDPM sampling, ε-parameterisation, linear schedule.
- **Not executed:**
  - temporal multi-frame (optional requirement);
  - E-SCHED, E-ELEVCOLLAPSE, Tiny-M, E-LITE, E-LOSS;
  - EMA vs raw;
  - DDIM-50 / DDPM-1000 quality;
  - DDPM sample grids.

## Decisions needed from you
1. None for the experiments: training is stopped and the one-time test is done. Remaining work is the written report: full draft in `report/` (the earlier review/REPORT_RESULTS_LIMITATIONS_DRAFT.md is superseded by it).
2. TA contact declined; no further training.
