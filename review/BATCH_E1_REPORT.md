# Batch E1 report — seed 1 (2026-11-13)

**Approved:** Regression-S then Tiny-S, seed 1, 30k steps each; one flex v6e-1 session, ≤ 7 h, ≤ $9.45; guards unchanged; no retry.

**Outcome:**
- **Regression-S seed 1 was stopped by the host-memory guard at step 1100.** It saved a checkpoint and stopped, as the rule requires.
- **Tiny-S seed 1 was not started.** Nothing was retried.
- The session was stopped explicitly: 0.45 h, **$0.61**.
- No seed-1 result exists. The seed-0 vs seed-1 comparison you asked for cannot be made yet.

## 1. Session [M]
| UTC | Event |
|---|---|
| 15:00:01 | Request, europe-west4-a flex, 7 h, quote $9.45 (`d662207338414013`); capacity on the first request |
| 15:04:53 | SSH ready; code checksums OK (archive 5100bdb); fresh-run check OK |
| 15:12:07 | Data staged; J6 Regression-S seed 1 starts |
| ≈ 15:22:45 | Step 1001: EMA starts. One new XLA compile (13 graphs, all persistent-cache misses) |
| 15:25:47 | Guard: `HOST_MEMORY_DECLINE` at step 1100 (exit code 1). `ckpt_latest.pt` (step 1100, resumable) saved |
| 15:25:55–15:27:50 | Evaluation of the step-1100 checkpoint on the 512 frames (OR-CD 0.33 at τ 0.5: early training, uninformative) |
| 15:28:03 | Launcher done. The seed-0 Regression-S final checkpoint was copied back for the CPU evaluations (sha256 matches the D2 record) |
| 15:31:50 | Session stopped explicitly; `ended_at` recorded |

- **Budget:** total spend is now **$21.40**, with $128.60 left ($98.60 above the $30 reserve). No reservation is open.
- **Kept in the bucket:** `runs/j6_regs_s1/ckpt_latest.pt` (step 1100, written by the guard together with model/optimizer/EMA/RNG state, the same mechanism as the J6 s0 resume) and the run's XLA cache. Logs are in `results/batch_e1/`.

## 2. Why the guard fired [M]
**The guard:** stop if available host RAM falls more than 30 GB below the baseline taken at step start + 1000. Unchanged.

**What happened:**
- The baseline was taken at step 1000: 146.16 GB.
- At step 1001 EMA starts (`ema_start` 1000). That is a one-time graph change, compiled on the host. The main process grew from 8.3 to 39 GB resident, and available memory stayed at about 115.5 GB for about 3 minutes (`bd_mem.csv`).
- At step 1100 the guard read 115.44 GB, which is **30.72 GB** below the baseline: **0.72 GB over the limit**.

**The same step in the other fresh runs**, available memory relative to the step-1000 baseline:

| Run | Step 1000 | Steps 1100–1400 | Decline |
|---|---|---|---|
| Regression-S s0 (Batch D, original optimizer) | 145.64 | 117.0–117.5 | 28.2–28.6 GB (under the limit by ≈ 1.5 GB) |
| Tiny-L s0 (D2, `--opt_device_scalars`) | 145.88 | 130.5–130.8 | ≈ 15 GB |
| **Regression-S s1 (E1, `--opt_device_scalars`)** | 146.16 | 115.44 | **30.72 GB** |
| Tiny-S s0 (J4) | (memory not logged this early) | – | unknown |

**Reading:**
- For Regression-S, the post-EMA-start compile holds about 28–31 GB. The guard's 30 GB margin is the same size, so whether a fresh Regression-S run passes step 1100 is close to a coin flip.
- The baseline is taken at exactly the step before this known one-time compile, so a fresh run meets its largest compile in the first measured window.
- Tiny-S has not been measured at this point, so it is unknown whether it would pass.
- This is not a leak: nothing grows after the compile. But the guard is working as specified, and the rule is to stop and ask.

## 3. Options (each needs your approval; nothing is running)
1. **Resume Regression-S seed 1 from its step-1100 checkpoint, then run Tiny-S seed 1 fresh** (one session, ≤ 7 h, ≤ $9.45, guards unchanged).
   - Resuming is exact (RNG state included), as done for seed 0 at 6300.
   - On resume the baseline is re-taken at step 2100, after the EMA compile, so the Regression-S risk goes away.
   - **Tiny-S seed 1 starts fresh and meets the same EMA-start compile in its first guarded window.** Its size for Tiny-S (with this optimizer path) is unknown, so it may stop at 1100 too. If it does, it has a checkpoint and could be resumed in a later session.
2. **Option 1 plus a guard-timing amendment for fresh runs:** take the decline baseline after the EMA-start compile (e.g. at step `max(start + 1000, ema_start + 200)`, i.e. 1200 for a fresh run) instead of at 1000.
   - The 30 GB decline threshold, the 20 GB absolute floor and the NaN guard stay as they are.
   - This changes **when** the guard starts measuring, not how much decline it tolerates. Still, it is a change to a safety guard, so it is listed for your decision, not recommended by default.
3. **Stop the seed series here.** Claim C stays at one seed and is reported as undecided.

**My recommendation:** option 1 is the only one that keeps the guard exactly as it is. The cost of option 1 if Tiny-S also trips is about 20 minutes of TPU time and one more session.

**Also waiting on you:** approval of `review/CLAIM_C_PROTOCOL_ADDENDUM.md`, which is needed for the boundary-region and uncertainty arms of Claim C.

## 4. E1 recovery (approved 2026-11-13: option 2 + one bounded session)
### 4.1 Memory-guard timing: a post-hoc operational change
**This is a post-hoc change to the guard, made after the E1 guard stop. The guard implementation is not unchanged.**

**New flag:** `train_ldm.py --guard_baseline_after_ema`. It is off by default, so every earlier configuration behaves as before.

**Rule with the flag:** the 30 GB-decline baseline is initialised **once**, at the first logged step that satisfies all of:
- step ≥ max(start + 1000, ema_start + 200), i.e. step 1200 for a fresh run and start + 1000 for a resumed run, the same as before;
- **no new XLA compile** since the previous log (100 steps earlier);
- available host RAM moved by **≤ 2 GB** over that interval.

If those conditions are not met, the baseline waits for the next logged step, and the actual step is recorded.

**Safeguards:**
- **New stop:** if memory has not stabilised within 1000 steps of the target, the run checkpoints and stops (`GUARD_BASELINE_NOT_STABLE`).
- **Never reset:** the baseline is never reset after later compiles or validation cycles.

**Unchanged:**
- the 30 GB decline threshold;
- the **20 GB absolute floor** (checked at every logged step, also before the baseline exists);
- the NaN guard and every other check.

**Logging during initialisation:** from start + 900 until the baseline is set, `mem_init_trace` events record available RAM, parent/worker RSS, process count, the compile count and the decision. The launcher's `mem_monitor` adds parent/child RSS and PSS every 30 s. A `mem_baseline_set` event records the step, the value and the stability evidence.

**Not changed:** training objective, optimizer update, data, checkpoints, evaluation metrics. The flag is not part of the compile-cache key, so cached graphs stay valid.

### 4.2 Training-configuration differences across seeds (documented as requested)
| Run | Optimizer path | Memory-guard timing | Segments |
|---|---|---|---|
| Tiny-S s0 (J4) | non-capturable AdamW (Python scalars) throughout | no guard in segment 1 (0–15k); original timing in later segments | 0–15k, 15k–17.6k (guard stop), 17.6k–30k |
| Regression-S s0 (J6) | non-capturable 0–6300; `--opt_device_scalars` (capturable, same update rule) 6300–30k | original (baseline at start + 1000) | 0–6300 (guard stop), 6300–30k |
| Regression-S s1 | `--opt_device_scalars` throughout | original 0–1100 (guard stop); **post-hoc timing** from the resume at 1100 (baseline at 2100, i.e. start + 1000, numerically the same as the original rule) | 0–1100, 1100–30k |
| Tiny-S s1 | `--opt_device_scalars` throughout | **post-hoc timing** (baseline at ≥ 1200, after the EMA-start compile) | fresh |

**What is the same across all four:** architecture, losses, data, splits, schedule, EMA, batch, fp32, validation subset and evaluation code.
- The optimizer variants run the same AdamW algorithm; they differ by float rounding only (BATCH_D_REPORT §5).
- The guard timing does not affect training numerics.

### 4.3 CPU tests of the guard-timing change (before any paid use)
**Unit tests of `baseline_decision` (all passed):**
- With the flag off, the original rule is unchanged: wait at 999, set at 1000.
- Fresh run with E1's numbers: wait at 1000 and 1100, **set at 1200** once stable.
- Compile still running at 1200: wait, then set at 1300.
- Memory still moving more than 2 GB: wait.
- Resume at 1100: target 2100. Resume at 6300: target 7300.
- Never stable: stop at target + 1000.

**Real `train_ldm.py` on XLA-CPU** (torch / torch_xla 2.9.0, same as the TPU VM; Regression-S, batch 32, seed 1, `--opt_device_scalars --guard_baseline_after_ema`):
- **How the test works:** the trainer code is unmodified. A test wrapper shortens only the guard's step constants (warm-up 5, EMA delay 40) and sets `--ema_start 20`. This puts the real EMA-start compile (compile count 17 → 18 between steps 10 and 50) inside the guarded window within 110 steps. On this machine one step takes about 20 s, so a full-length 1 200-step run would take about 8 h.
- **T_A (real host memory):** at step 100 there was no new compile, but available RAM moved +38 GB (this host is shared, plus the step-100 memory trim). The guard correctly **waited** and did not set a baseline. Exit 0.
- **T_B (constant reported memory):** **baseline set once, at step 100**, the first stable logged step after the target (60): `compiles_prev = compiles_now = 18`, Δ RAM 0. Exactly one `mem_baseline_set` event. Exit 0.
- **T_C (reported memory rising 5 GB per reading):** never stable, so at step 100 (≥ target + max wait) it logged `GUARD_BASELINE_NOT_STABLE`, **wrote `ckpt_latest.pt`** and exited with code 1.
- **`mem_init_trace`** events were logged at every logged step during initialisation, with RAM, RSS, process count, compile count and the decision.

**Launcher (`run_batch_e.sh`, mock dry runs; all as specified):**
1. normal resume, then Tiny-S;
2. a wrong resume checkpoint aborts;
3. a final checkpoint that does not verify means Tiny-S is not started;
4. not enough time (less than 2.5 h) means Tiny-S is skipped;
5. a missing resume checkpoint aborts;
6. Regression-S stopped by a guard again means Tiny-S is not started and nothing is retried.

**Resume check:** the launcher's resume-check code was also run on a real checkpoint written by the trainer (T_C, step 100): step, RNG state, mode, width, seed, `opt_device_scalars` and capturable optimizer state were all read correctly.

## 5. E1 recovery results (session 04fe17d5, 2026-11-14)
**Session [M]:** flex v6e-1, europe-west4-a (pass 2, first zone). Requested 15:00:00, SSH 15:04:05, BD_DONE 20:53:47, stopped explicitly, `ended_at` 20:57:50 UTC. **5.90 h, $7.965** (quote $9.45). Code archive `afbfbef` (checksums verified on the VM).

**Order (as approved):**
1. Regression-S s1 resumed from `ckpt_latest` @ 1100 (sha256 `fc36112e…`; content check passed: step, RNG, mode, width, seed, `opt_device_scalars`, capturable optimizer state) and trained to 30 000 (TRAIN_RC 0, 15:12 → 17:33).
2. The final checkpoint was re-loaded from the bucket before Tiny-S: `RS_FINAL_PERSISTED` step 30 000, sha256 `1b72e6f8…`.
3. Tiny-S s1 fresh, 0 → 30 000 (TRAIN_RC 0, 17:36 → 20:11; 4.25 h were left, well above the 2.5 h minimum).
4. val512, complete validation split and zero/shuffled-radar controls for both models (all EVAL_RC 0).

Both `ckpt_final.pt` files were copied back sha-verified for the CPU analyses. Kept checkpoints: steps 5k–30k + final for both runs, in the bucket.

### 5.1 Memory stability (deliverable 1)
| | Regression-S s1 (resume) | Tiny-S s1 (fresh) |
|---|---|---|
| Baseline target | 2100 (start 1100 + 1000) | 1200 (EMA start 1000 + 200) |
| Baseline set (once) | **step 2200**, 146.2 GB | **step 1200**, 113.0 GB |
| Why that step | at 2100 RAM had moved 4.2 GB (> 2 GB) → waited one interval | 1100 → 1200: no compile, Δ 0.4 GB |
| Guard events (decline, floor, NaN, not-stable) | **none** | **none** |
| Largest decline vs baseline at logged steps | 8.7 GB (limit 30) | 0 GB (RAM rose to ≈ 145 GB from step 1500) |
| Lowest available RAM, any logged step | 137.5 GB | 94.8 GB (step 100, before the post-compile trim; floor 20 GB) |
| Lowest RAM inside a validation (`val_mem`) | 121.5 GB (first, step 2500); 136.7–138.2 GB afterwards | 91.5 GB (first, step 2500: cache build + validation compile); 133.7–138.2 GB afterwards |
| Median s/step | 0.263 | 0.258 |

**Two deviations to note:**
- **Regression-S baseline at step 2200, not step 1200.** For a resumed run the rule targets start + 1000 (§4.1), which is 2100 here, the same step as the original rule. The resume itself recompiles the EMA graph at step 1100–1200 (`post_compile_trim_diag` at 1200), so memory had recovered well before 2100.
- **Tiny-S baseline set while EMA-compile memory was still held (weaker guard).** The EMA-start compile at step 1001 kept about 32 GB in the parent process until step 1500. At 1100 → 1200 there was no new compile and RAM moved by only 0.4 GB, so the stability rule set the baseline at 113 GB, not at the ≈ 145 GB steady state. The decline guard therefore tripped only below ≈ 83 GB instead of ≈ 115 GB, which is 32 GB less sensitive. The 20 GB floor was not affected. Nothing came close to either threshold.
  - **E2 (Regression-S s2) shows the same pattern:** baseline at step 1200, 114.6 GB.
  - **Possible fix, not applied:** require RAM to recover to within 2 GB of the pre-EMA level, or allow one baseline raise after recovery. This would be another post-hoc change, so it needs your approval.

### 5.2 Seed-1 results (deliverable 2): held-out validation, 4 664 frames, τ\* = 0.70 chosen on the 512 selection frames
| Model | OR-CD (m) | OR-F | OR-IoU | OR-HD95 (m) | range MAE (m) | UPF |
|---|---|---|---|---|---|---|
| Regression-S s1 | 0.2338 | 0.7218 | 0.9114 | 0.9027 | 0.5366 | 0.3021 |
| Tiny-S s1 DDIM-1 | 0.2276 | 0.7353 | 0.9192 | 0.8998 | 0.4812 | 0.2658 |
| Tiny-S s1 DDIM-5 | 0.2336 | 0.7156 | 0.9058 | 0.8637 | 0.5759 | 0.2639 |

**Paired, Tiny-S DDIM-1 − Regression-S, seed 1:**
| Metric | Difference | 95 % CI | Reading |
|---|---|---|---|
| OR-CD (m) | −0.0061 | [−0.0128, −0.0000] | Tiny-S better (CI upper bound at 0) |
| OR-F | +0.0135 | [+0.0061, +0.0221] | Tiny-S better |
| OR-IoU | +0.0078 | [+0.0032, +0.0141] | Tiny-S better |
| OR-HD95 (m) | −0.0028 | [−0.026, +0.028] | CI includes 0 |
| range MAE (m) | −0.055 | [−0.092, −0.025] | Tiny-S better |
| UPF | −0.036 | [−0.088, −0.015] | Tiny-S better |

- **Fixed τ = 0.5:** the same pattern; OR-CD CI [−0.0122, +0.0003] (includes 0). F25 has all rules.
- **Controls (val512, τ 0.7):** zero radar and shuffled radar raise OR-CD to 0.9–2.3 m for both models (correct radar: 0.22–0.23 m). Both models use the radar input, as in seed 0.
- **Latency and size:** the architectures are identical to seed 0, so the seed-0 measurements apply (no new benchmark was run).

### 5.3 Seed 0 vs seed 1 on the same frames (deliverable 3; `figures/data/F25_seed_stability.csv`)
Seed 1 − seed 0, same model, τ\*, 4 664 held-out frames, paired sequence bootstrap:
| Model | OR-CD | OR-HD95 | range MAE | OR-F |
|---|---|---|---|---|
| Regression-S | +0.0004 [−0.0043, +0.0051] | −0.012 [−0.038, +0.009] | +0.006 [−0.006, +0.020] | −0.004 [−0.010, +0.001] |
| Tiny-S DDIM-1 | **−0.0033 [−0.0068, −0.0004]** | **−0.013 [−0.029, −0.003]** | **−0.0065 [−0.014, −0.0004]** | +0.002 [−0.003, +0.006] |
| Tiny-S DDIM-5 | **−0.0083 [−0.019, −0.001]** | **−0.040 [−0.099, −0.009]** | **−0.018 [−0.034, −0.008]** | +0.009 [−0.002, +0.025] |

**Reading:**
- **Regression-S** reproduces within the CIs.
- **Tiny-S s1 is slightly better than s0** on OR-CD, HD95 and range MAE. The differences are small (0.003 m OR-CD) but their CIs exclude 0. Seed variation is real for the diffusion model, which is why the pooled analysis includes a seed component.
- **Optimizer path:** Tiny-S s0 used the non-capturable optimizer path (§4.2), so the seed-0/1 difference cannot be attributed to the seed alone, although the two paths differ only by float rounding.

**Pooled over seeds 0 + 1 (two-stage bootstrap: sequences × seeds), Tiny-S DDIM-1 − Regression-S:**
| Metric | Difference | 95 % CI |
|---|---|---|
| OR-CD | −0.0043 | [−0.0098, +0.0007] (n.s.) |
| OR-HD95 | −0.002 | [−0.031, +0.033] (n.s.) |
| OR-F | +0.011 | [+0.006, +0.018] |
| OR-IoU | +0.007 | [+0.004, +0.012] |
| range MAE | −0.049 | [−0.081, −0.026] |
| UPF | −0.029 | [−0.068, −0.015] |

### 5.4 Claim C (deliverable 4): CPU, frozen protocol, seeds 0 + 1
Full write-up in `review/CLAIM_C_REPORT.md` (F26).

**Geometry:**
- **BR-MAE δ 0.5:** −0.050 m [−0.089, −0.017] pooled. Seed 0: −0.050; seed 1: −0.051. The same holds at δ 0.25 and δ 1.0.
- **OR-CD:** −0.0043 [−0.0091, +0.0005], p = 0.078 (n.s.).
- **OR-HD95:** n.s.

**Uncertainty:**
- ρ = 0.429 [0.406, 0.454]; AUSE ratio 0.462 [0.432, 0.497].
- 0 invalid frames.
- Seed 1 alone: ρ 0.431, AUSE ratio 0.460.

**Verdict:** **Supported, still provisional (2 of 3 seeds).** It survives Holm-3, Holm-4 and Bonferroni-4.

**The seed-0 caveats still apply:**
- The boundary gain (−7.1 % in s1) is no larger than the general range-MAE gain (−10.3 % in s1), so it is probably not boundary-specific.
- ρ shows ranking, not calibration.
- DDIM-5 is worse than regression at boundaries in both seeds (+0.058 m pooled).

### 5.5 Ledger and reconciliation (deliverables 5–6)
- **Ledger:** row added, $7.965. Our sessions now total **$29.37**.
- **E1R:** fully explained by the broker's group balance.
- **New unexplained group increase: $2.93**, between 13 Nov 18:45 and 14 Nov 15:00, a window with no sessions of ours. The unexplained total is now **$10.40**; most likely other group members (`budget/RECONCILIATION.md`).
- **Registries, status and figures (F25, F26)** are updated.

### 5.6 Seed 2 (deliverable 7)
**Recommendation was: proceed.** The pre-registered rule needs 3 seeds, seed 1 behaved like seed 0, and the training is stable with the post-hoc guard timing. You approved E2 on 2026-11-14 and asked for parallel sessions:
- **Session B** (Tiny-S s2 alone, 3.5 h, in parallel with E1R; the course cap is 2 open sessions) found no capacity in europe-west4-a or southamerica-west1-a ($0).
- **Fallback, as specified:** one 7 h session (Regression-S s2 then Tiny-S s2) started after E1R closed. It is session 75184983 in europe-west4-a, SSH 21:02 UTC, quote $9.45.
- **Code:** `e3254ad` adds only the `E_ONLY` / `E_HOURS` launcher modes; the training code is byte-identical to `afbfbef`.
