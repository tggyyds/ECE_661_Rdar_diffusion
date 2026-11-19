# TPU budget proposal: post-test supplementary training (awaiting approval; NOTHING LAUNCHED)

**Status.** No paid session has been started for this work.
- Prices are from `review/COMPUTE_BUDGET.md` [M]: flex v6e-1 **$1.35/h**; at most 2 open sessions; flex only, no on-demand.
- The broker reserves rate × reserved hours at start. Whether unused hours are refunded on an early stop is **UNVERIFIED**, so the cap below is the reservation quote.

**Spend so far.** **$39.78** [M] for all project TPU sessions, including the one-time test. The TPU cap was $150 [M, 2026-11-06]. The live remaining balance was **not** queried (it will be read from the broker quote at approval time).

## Minimum paid experiment set (recommended)
| Session | Experiment | Hardware | Steps / frames | Expected runtime | Reserved h → **max cost** | Scientific purpose |
|---|---|---|---|---|---|---|
| **PT-A** | (1) Tiny-S **ε-prediction**, cosine, seed 1 | TPU v6e-1 flex | 30 000 steps, batch 32 (built-in 512-frame validation every 2 500 steps) | 2.6 h [M-based: Tiny-S s1/s2 took 2.57 h incl. validation] | | proposal B1 "compare with ε-prediction" |
| | (2) Tiny-S x₀, **linear** schedule, seed 1 | same session, after (1) | 30 000 steps | 2.6 h | **6.5 h → $8.78** | noise-schedule comparison (project description + success criteria) |
| **PT-B** | (3) **Temporal** Tiny-S K = 3 (aligned, oracle poses, dropout 0.2), seed 1 | TPU v6e-1 flex, in parallel with PT-A | 30 000 steps | **≈ 5 h [S]**: calculated per-step training compute ≈ 2.0× Tiny-S (encoder ×3), i.e. 55 vs 27 GMAC/sample | | proposal Optional Requirement |
| | (4) Latency: temporal model (DDIM-1/5, batch 1 and 32); frozen Tiny-S s0 **DDPM-1000** and DDIM-50 | same session, after (3) | 50 timed calls (DDPM: 10) | ≈ 0.3 h | **7.5 h → $10.13** | D2(e) latency for the new configurations; B2 DDPM latency |
| | **Total** | 2 sessions | | ≈ 6 h wall clock (parallel) | **$18.91 maximum** (expected ≈ $14–17) | |

**Everything else is CPU-only and free.** This covers held-out-validation evaluation of the new checkpoints, DDIM 1/2/5/10/50 and DDPM-1000 quality, the galleries, and the temporal inference ablations. The checkpoints are fetched back sha-verified at the end of each session (`FETCH_CKPTS`).

## Safeguards (all as in earlier batches)
- **Session rules.** Flex only, zones tried in order with one attempt each, no on-demand, no unrestricted retries. MAX_OPEN = 2. No duplicate purpose. The quote is checked against `QUOTE_MAX` and the session is stopped and refused if above it (`posttest_local.sh`).
- **Fresh runs only.** The launcher aborts if a run directory already has checkpoints. No retry after a guard stop. Each job runs only if enough time is left (single-frame ≥ 2.5 h; temporal ≥ 4 h), otherwise it is **skipped**, not shortened.
- **Training bound.** `--max_hours` = remaining session time − margin. If the temporal run is slower than estimated, it stops at the bound with its checkpoint saved (it is not extended), and the shortfall is reported.
- **Test split.** Never staged (the launcher aborts if a test sequence appears on the VM).
- **Memory guard v2**, plus code checksums on the VM.
- **Mock rehearsal.** `posttest_launcher_mock.sh` passes 10/10: normal run, existing-checkpoint abort, guard stop without retry, time skip, temporal + benchmark, test-leak abort, unknown-job abort.
- **Orchestrator quote-cap mock: NOT yet run.** `posttest_local.sh` = `batch_e_local.sh` + a configurable `QUOTE_MAX` and required settings. A mock with a fake `ece661` CLI was blocked by a tool safety check. Run it (or review the 2-line diff) before the first paid session.
- **CPU / XLA-CPU pre-checks.** `posttest_cpu_tests.sh`; results are in `results/posttest/cpu_tests/summary.log`.

## Options NOT in the minimum set (each would need separate approval)
| Option | Max cost | Why not recommended now |
|---|---|---|
| ε-prediction with the linear schedule (completes a 2×2) | +$4.73 (3.5 h) | not required by the proposal wording; one-factor comparisons answer both questions |
| Temporal model trained without alignment | +$10.13 | the inference-only no-alignment ablation gives a partial answer for free |
| Temporal 5-frame | ≈ +$13 [S] | the proposal allows "3 or 5"; 3 suffices |
| Second/third seed for ε, linear or temporal | +$4.73 / +$4.73 / +$10.13 each | improves the evidence, but the course discourages incremental sweeps |

## Approval needed
1. **PT-A** (ε + linear): cap **$8.78**.
2. **PT-B** (temporal + latency): cap **$10.13**.

PT-A and PT-B can run in parallel, or sequentially if you prefer one open session at a time. Total maximum **$18.91**.

## Decision (2026-11-16, user)
**APPROVED:** session PT-A (ε + linear) and session PT-B (temporal + latency).
- **Total cap: $18.91.** Per-session quote caps: PT-A $8.78 (6.5 h), PT-B $10.13 (7.5 h).
- Flex v6e-1 only, MAX_OPEN = 2, no other jobs, no retries.

## Outcome (2026-11-16): no TPU capacity, nothing trained, $0 spent
- **Pass 1** (18:26–18:50 UTC): europe-west4-a and southamerica-west1-a. **Pass 2** (18:54–19:49 UTC, user-approved): the same two zones plus us-east5-a, us-east5-b and us-central1-b.
- **Result:** 14 reservation attempts in total. Every one failed with `ZONE_RESOURCE_POOL_EXHAUSTED` (flex v6e-1).
- **Cost:** est_cost_usd 0.00 for all 14.
- **Sessions:** none is open. Both orchestrators exited. The last two refused records never received an `ended_at` from the broker, so the orchestrators logged "no ended_at after 10 min" and exited; the broker state is `failed`, cost 0.
- **Logs:** `results/posttest/tpu_pt{a,b}/orchestrator_pass1_nocapacity.log` (pass 1) and `orchestrator.log` (pass 2).
- **Status of the work:** ε-prediction, linear-schedule and temporal training remain implemented and tested but **untrained**. The approval ($18.91 cap) is unused.
- **Pass 3** (20:32–21:19 UTC, user said "retry"): the same five zones, one attempt each per session. Every attempt was refused again with `ZONE_RESOURCE_POOL_EXHAUSTED`.
- **Running total:** 24 reservation attempts across three passes, all `failed`, est_cost_usd 0.00, nothing open.
- **Logs:** `orchestrator_pass2_nocapacity.log` (pass 2) and `orchestrator.log` (pass 3).

## Bounded retry loop (user-approved 2026-11-16 "approve the retry loop"): no capacity, $0
- `radar_ldm/scripts/posttest_retry_loop.sh` ran once per session.
  - Up to 4 passes, 90 min apart, over the same five zones and the same caps.
  - Each session would stop for good after its first launch.
- The passes ran 2026-11-17 00:44–08:53 UTC. Every attempt failed with `ZONE_RESOURCE_POOL_EXHAUSTED`.
- **Overall:** 64 reservation attempts across 7 passes over 2026-11-16/17. All `failed`, est_cost_usd 0.00 in total, nothing open.
- **Logs:** `results/posttest/tpu_pt{a,b}/retry_loop.log` and `orchestrator_loop{1..4}.log`.
- **Final status:** ε-prediction, linear-schedule and temporal training were **not executed for lack of TPU capacity**. They are implemented and CPU/XLA-CPU tested. The approved $18.91 is unspent.

## Second retry round (user-approved 2026-11-17 "Retry TPU, 4 passes"; same zones, same caps)
- `posttest_retry_loop.sh` with `TAG=r2` (round-1 logs kept), both sessions, started 2026-11-18 02:56 UTC.
- Passes 1 and 2 (02:56, 05:21 UTC): all 20 attempts refused (`ZONE_RESOURCE_POOL_EXHAUSTED`), $0.
- **Pass 3 (07:46 UTC): both sessions obtained europe-west4-a on the first request.**
- **PT-A (ε + linear):** session 2dc7419c58271052, SSH_READY 07:48 UTC, both runs completed 30 000 steps (ε 2.55 h, linear 2.58 h, 0.26 s/step), checkpoints fetched and sha256-verified, session closed by the orchestrator at 13:09:51 UTC. **Charged: 5.37 h, $7.245** (quote cap $8.78).
- **PT-B (temporal + latency):** session fa8bd5cddf281420, SSH_READY 07:49 UTC, training started 07:56 UTC. It ran at **16.7 s/step** (single-frame: 0.26 s/step; no recompilation, 13 graphs), so it stopped at its time bound at **step 1 395 of 30 000** with its checkpoint (not extended, as pre-specified); checkpoint fetched and sha256-verified (e47dc0c6…). Too little time remained for the latency benchmark (needs ≥ 900 s; 450 s left), so the temporal TPU latency was **not measured**. Session closed by the orchestrator at 14:59:51 UTC. **Charged: 7.18 h, $9.6975** (quote cap $10.13).
- **Total post-test TPU spend: $16.94 of the approved $18.91.** No session open.
- Logs: `results/posttest/tpu_pt{a,b}/retry_loop.log`, `orchestrator_loopr2{1,2,3}.log`, `tpu_pt{a,b}/session/`, `tpu_pt{a,b}/runs/`.

## Proposal PT-C (2026-11-18): temporal re-run with a TPU-friendly warp: **APPROVED by the user 2026-11-18 ("Approve, cap $10.81")**
**Why.** PT-B trained at 16.7 s/step (65× the single-frame runs) and reached only 1 395 of 30 000 steps, so the optional requirement's gain over single-frame radar is still unmeasured (supp. §K.3).
**Fix (CPU work, $0, commit ce7172d).**
- **Change.** `trilinear_gather_rows` gathers whole 64-channel rows of a channels-last view (`index_select`). The old version did an element-wise gather expanded over the channels.
- **Same results.** Values and gradients are identical; tests pass in fp64 to 1e-12 and fp32 to 1e-6, and at the model level. Full suite 39/39.
- **Lowered HLO, per corner.** The old warp does 33.5 M scalar gathers and 33.5 M scalar scatters. The new one does 524 288 row gathers and scatters of 64 channels.
- **XLA-CPU timing.** Warp forward + backward at batch 32: 0.57 s instead of 1.84 s.
- **TPU speed not yet measured.** CPU timings cannot predict the TPU speed. That is why the run has a speed gate.

**Run.**
- **Job.** One flex v6e-1 session, `P_JOBS=tmpr`, run `pt_tinys_tmp3r_s1`.
- **Settings.** Identical to PT-B (seed 1, 30 000 steps, K=3, oracle-pose warp, frame dropout 0.2) except `--temporal_gather rows`.
- **Speed gate.** `P_MAX_SPS=0.7`: if the first training record at step ≥ 100 shows more than 0.7 s/step, the run is stopped immediately. The session then ends after the frozen Tiny-S DDPM-1000/DDIM-50 latency benchmark, which is still unmeasured.
- **Benchmark.** If training completes, the TPU latency of the temporal model is benchmarked.
- **Evaluation.** Afterwards on CPU, exactly as §K.3. The new model is compared with the frozen single-frame Tiny-S s1 and with its own input ablations.

**Cost.**
- **Cap.** The quote cap is $10.81 (8 h × $1.35).
- **If the gate trips.** About 0.5–0.8 h ≈ $0.70–1.10: staging, compile, 100 steps and the benchmark.
- **If it trains at 0.4–0.7 s/step.** About 4–7 h ≈ $5.40–9.50.
- **Spending so far.** Post-test spending is $16.94 of the $18.91 approved, so PT-C needs a **new approval of up to $10.81**.

**Retries.** Same bounded loop (`SESSION=ptc`, at most 4 passes, 90 min apart, five zones). The loop refuses to start unless `PTC_APPROVED` is set.
**Archive.** `radar_ldm_ce7172d.tgz` (scratchpad `archive_pt_ce7172d`), 64 files checksummed.

### PT-C outcome (2026-11-18): speed gate stopped the run, $0.45
- Session 52154bb284339068, europe-west4-a, first request of pass 1 (18:23 UTC), SSH_READY 18:27, training from 18:34.
- s/step: 133.8 (step 1, compile), 23.4 (step 10), **2.20 (step 50), 2.20 (step 100)**. That is 7.6× faster than PT-B's 16.7 s/step, but above the 0.7 s/step gate. At 2.2 s/step, 30 000 steps would need about 18 h.
- `PT_tmpr_SPEED_ABORT step=100 s_per_step=2.199 > 0.7`, train rc 143. No final checkpoint (none expected).
- **Charged: 0.33 h, $0.45.** Session closed 18:47:51 UTC, nothing open.
- **Defect.** The local orchestrator's abort pattern (`grep "ABORT"`) also matched `SPEED_ABORT`, so it closed the session before the VM launcher reached the frozen Tiny-S DDPM-1000/DDIM-50 latency benchmark. That latency therefore remains unmeasured. Fixed in `posttest_local.sh` (`(^|[^_])ABORT`); the orchestrator mock still passes.
- **Total post-test TPU spend: $17.39** (PT-A $7.25, PT-B $9.70, PT-C $0.45).

### PT-C second attempt (user 2026-11-18: "接着尝试", then chose "Align on CPU"): input-space alignment, same PT-C cap
- **Design change, approved by the user.** The past radar cubes are aligned to the current frame on the **host CPU by the data loader**, at input resolution. It is the same trilinear interpolation with zero padding (scipy `grid-constant`, tested equal to `trilinear_gather`). The data loader also supplies feature-level coverage masks for the fusion.
- **What the TPU runs.** Three encoder passes plus the softmax fusion; there is no gather or scatter on the device.
- **What stays the same.** Fusion, frame dropout, oracle poses, seed, 30 000 steps and all other settings are as in PT-B. The difference from PT-B is *where* the alignment happens: on the input instead of on the encoder features. It is therefore reported as a variant.
- **Evidence.**
  - Unit tests: 44/44. They cover equality with the gather on the input grid, coverage equality, single-frame equivalence, gradients, the absence of a device gather, and dataset items.
  - XLA-CPU 4-step training smoke run: pass (`results/posttest/cpu_tests/p6_tmpi`).
  - CPU cost: 0.22 s per sample, against 0.10 s for feature-space alignment. With **24 loader workers** on the 44-vCPU VM, about 0.3 s/step of loader capacity.
  - Memory: the earlier temporal run had at least 58.8 GB free; the extra workers are estimated at +12–20 GB, above the 20 GB floor.
- **Run.** `P_JOBS=tmpi` (run `pt_tinys_tmp3i_s1`), with the same speed gate (0.7 s/step at step 100). If training completes, it is followed by the TPU latency benchmark, which reports the CPU alignment time separately. The frozen-model DDPM-1000 latency benchmark also runs.
- **Cost.** Quote 7.5 h = $10.13. PT-C total ≤ $0.45 + $10.13 = **$10.58 ≤ $10.81 approved**. If the gate trips: about $0.5–1.
- **Retries.** `SESSION=ptd`, same bounded loop: at most 4 passes, five zones.

### PT-C second attempt outcome (2026-11-18): input-space run gated at step 100 by a narrow margin; $0.585
- Session 15c5f6470f156d34, europe-west4-a, first request (19:56 UTC). SSH_READY 19:58, training from 20:06.
- s/step by step: 227.6 (1, compile), 21.1 (10), **0.704 (50), 0.753 (100)**. The gate is 0.7, so `TRAIN_RC=143`, stopped at step 100. That is 22× faster than PT-B (16.7) and 2.9× faster than tmpr (2.2), but 2.9× the single-frame run (0.26). The cost is now on the device (3 encoder passes on full-resolution cubes); the loader has about 0.3 s/step of capacity.
- **The frozen Tiny-S s0 latency benchmark ran** (the orchestrator fix worked). Batch 1, TPU v6e: DDIM-1 **14.1 ms**, DDIM-50 **432 ms**, DDPM-1000 **9 300 ms**. File: `results/posttest/tpu_ptd/latency_tinys_s0_ddpm.json`.
- **Charged: 0.43 h, $0.585.** PT-C total so far: $1.035 of $10.81. All post-test TPU sessions: **$17.98**. Nothing is open.

### PT-E (user-approved 2026-11-18: "Run it, $9.72 max"): full input-space temporal run
- **Job.** `tmpif`, run `pt_tinys_tmp3i_full_s1`. Same model and settings as `tmpi` (input-space alignment, 24 loader workers).
- **Training-time validation** every 5 000 steps instead of 2 500. It is monitoring only; the reported evaluation is the CPU held-out run.
- **Benchmark.** No latency benchmark (P_BENCH=0). The speed gate is 0.8 s/step at step 100.
- **Session.** 7.2 h, quote $9.72, cap $9.72. PT-C family total ≤ $1.035 + $9.72 = **$10.76 ≤ $10.81**.
- **Timing.** About 6.66 h is available for training. 30 000 × 0.753 s = 6.27 h plus 6 validations. If the bound is hit, the run stops with its checkpoint (pre-specified) and the shortfall is reported.
- **Retries.** `SESSION=pte`, bounded loop (≤ 4 passes); it refuses to start unless `PTE_APPROVED` is set. Launcher mock 21/21.
- **PT-E incident (2026-11-18 ~23:45 UTC).** The local orchestrator was a child of the Claude Code process and died when Claude Code restarted. The TPU session and training were not affected: step 9 500 at 23:44, 1.04–1.11 s/step since the EMA started. It was re-attached at 23:52 UTC with `ATTACH_ID=beceb3e41ebfb25d` (detached with `setsid nohup`; log `results/posttest/tpu_pte/orchestrator_attach.log`). The broker deadline is 03:58 UTC and the local hard stop 03:52 UTC.
- **Projected shortfall.** At about 1.05 s/step instead of the 0.75 s measured at step 100, the run reaches about 22 000 of 30 000 steps by its time bound. It will stop there with its checkpoint, as pre-specified and approved.

## User decision 2026-11-18: "没有费用上限 把proposal的所有任务做完就好" (no cost cap; finish all proposal tasks)
- **Plan.** PT-E stops at its session time bound (about 22 000 steps). PT-F then **resumes the same run** (`pt_tinys_tmp3i_full_s1`) from the bucket's `ckpt_latest.pt` and trains to 30 000 steps. The arguments are identical. RNG state is restored from the checkpoint; the data-loader order after resume is not bitwise identical to an uninterrupted run (documented).
- **After training.** PT-F runs the TPU latency benchmark of the temporal model (DDIM-1/5; host-side alignment time reported separately).
- **Launcher.** New job `tmpifr`. It is the only job allowed to start from existing checkpoints and aborts without `ckpt_latest.pt`. Fresh jobs still abort on existing checkpoints. Mock 25/25 (M12–M14).
- **Resume test.** XLA-CPU resume from a sync-dir copy passes: steps 4 → 8, `resumed` event, outputs synced (scratchpad `resume_test`).
- **Session length** is set from the remaining steps at about 1.05 s/step, plus staging, two validations, the benchmark and margins. Quote = hours × $1.35. Still flex v6e-1 only, no On-Demand, bounded retry loop.

### PT-E outcome (2026-11-19): 20 100 steps, stopped by the memory guard on a post-validation transient; $8.35
- Session beceb3e41ebfb25d, europe-west4-a. **Charged: 6.18 h, $8.3475.** Run `pt_tinys_tmp3i_full_s1` trained from 20:46 UTC at 1.0–1.05 s/step.
- **Stop.** At step 20 100, the first logged step after the step-20 000 validation, available host memory read 76.97 GB. The v2 guard's decline threshold was 77.34 GB (baseline 107.34 − 30), so it raised `HOST_MEMORY_DECLINE`. The guard wrote `ckpt_latest.pt` (step 20 100) to the bucket first.
- **Diagnosis: no leak.** Between validations, available memory was flat at about 91 ± 3 GB from step 5 400 to 20 000. At the first logged step after each validation it read 80.5 (5 100), 89.8 (10 100), 78.9 (15 100) and 76.97 GB (20 100). The guard fired on the post-validation transient, not on a sustained decline.
- **Training-time validation** (monitoring only, 512 frames, DDIM-1): OR-CD 0.280 / 0.235 / 0.220 / 0.214 m at 5k / 10k / 15k / 20k.
- No `ckpt_final.pt`, as expected; the run continues in PT-F.

### PT-F sizing (2026-11-19)
- **Validation.** The resume job `tmpifr` uses `--val_every 10000`, so its only training-time validation is at step 30 000, after the last guarded step. **Guard thresholds and all training arguments are unchanged.** Mock 22/22 checks pass, M1–M14.
- **Hours.** 9 900 remaining steps × 1.05 s = 2.89 h. Add compile and baseline about 0.1 h, final validation about 0.15 h, and a 10 % margin; the training budget is 3.44 h. Add the launcher reservations (15 min deadline + 10 min + 25 min bench) and staging (about 0.12 h): **P_HOURS = 4.6, quote 4.6 × $1.35 = $6.21** (no cap, per the user's decision).
- If the time bound still hits before 30 000 steps, the run stops with its checkpoint and the reached step is reported.
- **PT-F round 1 (2026-11-19 05:14–13:22 UTC): no capacity.** Four passes over the five zones, 20 requests. All were refused: `ZONE_RESOURCE_POOL_EXHAUSTED`, plus one `INTERNAL_ERROR` in southamerica-west1-a. **Charged $0.** Each pass ended at us-central1-b with an immediate 409 refusal. The broker's failed record there never received `ended_at`, so the orchestrator stopped after 10 min (state `failed`, $0, nothing open). **Round 2** (`TAG=r2`, same settings, at most 4 passes) started at 13:24 UTC. Flex v6e-1 only, no On-Demand, no GPU substitution (it would change the hardware in the middle of the run).

### PT-F outcome (2026-11-19): run completed at 30 000 steps; temporal TPU latency measured; $4.61
- **Session.** Round 2, pass 1: session a378f0fb82825de0, europe-west4-a, SSH_READY 13:27 UTC. **Charged: 3.42 h, $4.6125.**
- **Resume.** Training resumed from the bucket's `ckpt_latest.pt` (step 20 100, sha256 af00825d…). Event `resumed`, `rng_restored: true`. It trained 20 100 → 30 000 in 3.05 h, median 1.03 s/step, `TRAIN_RC=0`.
- **Memory.** New segment baseline 109.93 GB; no guard event.
- **Final validation** (monitoring only, 512 frames, DDIM-1): OR-CD 0.208 m, OR-F 0.762.
- **Checkpoints.** `ckpt_final.pt` sha256 fb474cc4… was fetched and verified; kept steps 5k–30k are in the bucket.
- **Temporal TPU latency** (v6e-1, batch 1, median of 50, frame `ec_hallways_run0/000136`):
  - DDIM-1 **15.3 ms**, DDIM-5 **49.1 ms**, radar encoder (3 frames) 4.3 ms.
  - Batch 32: 2.9 ms/frame.
  - **Host-CPU alignment of the two past cubes: 543 ms per frame**, single process, scipy, not optimised. It is measured separately and must be added for end-to-end latency.
- **Repeat of the frozen Tiny-S s0 bench:** DDIM-1 14.0 ms, DDIM-50 428 ms, DDPM-1000 9 207 ms. This is within 1 % of the PT-D values (14.1 / 432 / 9 300 ms); the report keeps the first measurement.
- **All post-test TPU sessions: $17.98 + $8.35 (PT-E) + $4.61 (PT-F) = $30.94.**
