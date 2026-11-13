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
