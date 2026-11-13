# Batch D report — Regression-S and Tiny-L (2026-11-11)

**Approved:** Regression-S (J6), then Tiny-L (J8); seed 0; 30k steps each. One flex v6e-1 session, ≤ 7 h and ≤ $9.45. Guards, checkpoints and the evaluation protocol unchanged; test split locked.

**Outcome:**
- **Regression-S was stopped by the host-memory guard at step 6300.** As the guard rule requires, it saved a checkpoint and stopped, and nothing was retried.
- **Tiny-L was not started.**
- The session was stopped explicitly: 0.90 running hours, **$1.215**.
- No result in this report supports or rules out a benefit from diffusion: Regression-S reached only 6.3k of 30k steps.

## 1. Session [M]
| UTC | Event |
|---|---|
| 05:11:55 | Request, europe-west4-a flex, 7 h, quote $9.45 (session `f05a2b96977a7f0c`) |
| 05:20:18 | SSH ready. Code checksums OK, fresh-run check OK, J4 30k checkpoint copied back for the CPU diagnostic (sha OK) |
| 05:27:17 | Data staged (45 GB in 332 s); J6 starts (`max_hours` 5.97) |
| 06:04:46 | J6 stops: `HOST_MEMORY_DECLINE` at step 6300 (exit code 1) |
| 06:05–06:07 | Standalone evaluation of the step-6300 checkpoint on the 512 frames; launcher finishes (`BD_DONE`) |
| 06:08:49 | Session stopped explicitly; `ended_at` recorded |

- **Budget:** total spend is now $12.89, with $137.11 left ($107.11 above the $30 reserve). No reservation is open.
- **Kept in the bucket:** `runs/j6_regs_s0/ckpt_step5000.pt` and `ckpt_latest.pt` (step 6300, with RNG state, so a continuation would be bitwise-identical), plus logs, validation CSVs and the XLA cache.
- **Locally:** `results/batch_d/` holds the logs, `bd_mem.csv`, the bucket listing and the validation outputs.

## 2. Why the guard fired [M]
**The guard:** stop if available host RAM falls more than 30 GB below the baseline taken at step start + 1000. Here the baseline was 145.6 GB, taken at step 1000; at step 6300, 109.1 GB was available (−36.5 GB). The guard is unchanged.

**What the memory did:**
- **Steady state:** the first validation (step 2500) retained about 8 GB, the same as C2's first validation. Afterwards available memory sat at 136–138 GB, about 8–9 GB below the baseline, and stayed flat. There was no creeping leak, and the process count stayed at 33.
- **The trip:** between steps 6200 and 6300 the log shows **one new XLA compilation** (`compiles_total` 36 → 37; a new compile-cache file at step 6300).
  - During it, the main process grew from 36 to 41 GB resident (rising throughout the compile) and available memory fell to 108.5 GB, sampled every 30 s from 06:02:55 to 06:04:28 (`bd_mem.csv`).
  - The guard read 109.1 GB at the end of that compile.
- **A similar dip earlier:** around step 1100, when EMA starts and the graph changes once, available memory fell to about 117 GB for 2–3 minutes and recovered. That dip was below the guard threshold.

**Why step 6300:**
- **J4 (Tiny-S, seed 0, from scratch) also compiled exactly one new graph at step 6300**, and another at 12800. J4's first segment predates the guard, so it did not stop.
- A compile at a fixed step under the same seed and data order points to something deterministic in the training input or schedule.
- I have **not identified which tensor or graph changes**. The losses use fixed-size top-k (no dynamic shapes) and contain no branches on tensor values. The learning rate and EMA are the obvious step-dependent inputs, but nothing changes at step 6300.

**Why C2 did not trip:**
- C2 resumed at 17.6k, so its baseline was taken at 18.6k, after the post-compile trim.
- Between its validations it compiled nothing new.

**Implication:** with the guard unchanged, a fresh 30k run under seed 0 will hit the same compile at step 6300 (and probably at 12800). That is likely for Tiny-L too, since J4 shows it under the same seed and data order. The guard will then stop the run again, unless the compile's host-memory spike shrinks (for example via a compile-cache hit, which is unverified on TPU) or the graph change is removed.

## 3. Partial Regression-S results (VALIDATION; early training only) [M]
These come from the same 512 frames, EMA weights, τ 0.5 and the trainer's own validation; Tiny-S numbers are J4 at the same steps.

| Step | Regression-S OR-CD / OR-F / UPF | Tiny-S DDIM-1 OR-CD / OR-F / UPF |
|---|---|---|
| 2500 | 0.282 / 0.656 / 0.378 | 0.369 / 0.550 / 0.265 |
| 5000 | 0.243 / 0.712 / 0.340 | 0.288 / 0.651 / 0.266 |
| 6300 (standalone evaluator) | 0.235 (τ 0.5 and τ\* 0.70) | – |

- **Controls at 5k:** zero radar gives OR-CD 2.09 and shuffled radar 1.22, so the model uses the radar.
- **Early checks:** all 10 passed, including AE frozen, row mask, finite losses, and no recompilation between steps 100 and 500.

**Reading:**
- Early in training, Regression-S is ahead of Tiny-S at the same step on Chamfer and F, and behind on UPF (more points in unobserved regions).
- At 6.3k steps it is still worse than Tiny-S at 30k (0.235 vs 0.224).
- **This does not say which model is better at 30k.** Neither question (does regression close the gap? does Tiny-L improve the trade-off?) can be answered from this batch.
- F24 (the prepared comparison figure) was **not** built: it needs both models at 30k.

## 4. Options (each needs your approval; nothing is running)
1. **CPU investigation first (free, recommended):** find the graph change at step 6300 by replaying the seed-0 data order and schedule on the XLA-CPU backend with IR/metrics dumps around steps 6200–6300.
   - If it is removable without changing the model, the data or the objective (e.g. a scalar that becomes a compile-time constant), fix it and verify on CPU.
2. **Continue Regression-S from its step-6300 checkpoint** (bitwise resume with the RNG state) to 30k, then Tiny-L, with guards unchanged.
   - On resume the baseline is re-taken at 7300, after the first validation's retention, which leaves more room. A compile spike of about 28 GB at 12800 could still trip the guard.
   - Same session limits as before (≤ 7 h, ≤ $9.45).
3. **Change the guard** (for example, ignore samples taken while a compile is in progress, or require two consecutive low samples). This changes a safety guard and is listed only for completeness: it is not recommended unless you decide so.

## 5. CPU investigation of the mid-run compile [M] (approved 2026-11-11, free)
**Cause, found and reproduced on the XLA-CPU backend** (torch 2.9.0 / torch_xla 2.9.0, the same versions as the TPU VM):
- train_ldm's AdamW (non-capturable) sends Adam's per-step quantities to XLA as Python scalars: the learning rate, `1 − lr·wd`, and the step size and bias correction `sqrt(1 − 0.999^t)`.
- torch_xla gives **equal-valued scalars one shared device buffer** and bakes **0 and 1 in as constants**. Either event changes the graph's input list, which forces a compilation.
- Under this schedule that happens at exactly three steps:

| Adam step | What happens | Seen in |
|---|---|---|
| **6212** | `sqrt(1 − 0.999^t)` rounds to exactly 0.999 in float32, the same value as β₂ (also passed as a scalar) → one input fewer for one step | J4 6300, J6 6300 |
| **12779** | the same quantity coincides with `1 − lr·wd` | J4 12800 |
| **16628** | it becomes exactly 1.0 → constant from then on | J4 16700 |

**Evidence:**
- **Real trainer** (XLA-CPU, resumed at 6150/6200 from a smoke checkpoint, different and smaller data): the compile counter goes 11 → 12 between steps 6200 and 6300. So the trigger does not depend on the data.
- **IR dump plus torch_xla debug output:** for exactly one step the training graph has 1085 instead of 1086 inputs (IR otherwise identical), and the next step returns to the 1086-input graph.
- **Toy model, full 30k schedule, same optimizer/clipping/EMA logic:** compile events at **6212, 12779 and 16628** (plus start-up and the EMA start at 1001).
- `XLA_NO_SPECIAL_SCALARS=1` does not remove the event (the probe still compiled), and torch_xla 2.9 has no setting that disables the sharing.

**Fix** (`train_ldm.py --opt_device_scalars`; off by default, so every earlier configuration is unchanged):
- AdamW with `capturable=True` (torch's own code path: bias corrections computed on device from a device step tensor).
- The learning rate becomes a device tensor, updated each step by a host-to-device tensor copy.
- No per-step Python scalar is left, and the update rule is the same.
- On resume, a non-capturable optimizer state (J6 at 6300) is converted: groups set to capturable with the tensor learning rate, step counters moved to the device.

**Verification on CPU:**
- **Toy scan, 30k steps:** compile events only at start-up and the EMA start (1001); none at 6212, 12779 or 16628. Without the flag, all three appear.
- **Numerics:** real train_ldm, 20 steps from scratch, flag on vs off. Parameters agree to 1.2e-7 (max absolute), losses identical at step 1 and within 7e-6 at step 10. This is float rounding only.
- **Real trainer resumed with the flag across 6212:** no compile at 6212. Resumed at 6200 from a non-capturable checkpoint, with torch_xla debug output on: the first step runs a one-off transitional graph (the converted optimizer state); after that **one training graph executes for all 52 steps 6201–6253 without any further compile**. A second resume from the capturable checkpoint this produced (step 6284 → 6304) also runs cleanly. With the flag off, train_ldm is byte-for-byte equivalent to the previous version (identical validation CSV, parameters and EMA after a 4-step CPU run).

**Consequence for the continuation:**
- The J6 resume (6300 → 30k) and J8 (fresh) both use the flag, which avoids all three compiles.
- J6 steps 1–6300 used the original optimizer path and steps 6301–30000 the capturable one. The algorithm is the same, so the difference is float rounding only, but the run is **not bitwise-identical** to an uninterrupted original-path run.
- Tiny-S (J4) used the original path throughout. Documented as an implementation deviation, not a change to the model, data or objective.

## 6. Batch D2 — capacity attempts (approved 2026-11-11; not run) [M]
**Plan (unchanged and ready):**
- Resume J6 Regression-S from `ckpt_latest.pt` (step 6300) to 30k with `--opt_device_scalars`, then a fresh J8 Tiny-L with the same flag.
- Then the same evaluations and latency benchmarks as Batch D.
- One flex session, ≤ 7 h, ≤ $9.45, guards unchanged.
- Code: archive of commit 92682e7, `run_batch_d2.sh` via `batch_d_local.sh`.

**Attempts:** every request waited about 10 minutes for capacity and then failed with `ZONE_RESOURCE_POOL_EXHAUSTED`. Each one had `ended_at` recorded before the next request was sent, and each cost $0.

| Round | UTC | europe-west4-a | southamerica-west1-a |
|---|---|---|---|
| 1 | 18:14–18:36 | `a7b1f2ee8e0101ab` failed | `395e7a6ff6639ebd` failed |
| 2 | 19:06–19:28 | `0b88c84a1986cb58` failed | `df3df13543398b26` failed |
| 3 | 19:58–20:20 | `4a0c44e6367c8d72` failed | `a4b64146222525fc` failed |

- **Stopped there.** The bounded policy allows 3 rounds of the two zones, 30 minutes apart, flex only, and it is used up.
- **No reservation is open.** Total spend is unchanged at $12.89.
- **Logs:** `results/batch_d2/session/`.
- **Nothing has changed on the model side:** the J6 step-6300 checkpoint is untouched in the bucket, and J8 has not started.

**Options (each needs your approval):**
1. **Same plan, a later time window.** Earlier flex sessions succeeded in europe-west4-a at night US time: C3 at 8:44 PM ET and Batch D at 12:11 AM ET.
2. **Add zones** to the bounded retry, for example the other three of the five v6e flex zones tried on 9–10 Nov. This is still one session at a time, with the same limits.
3. **Pause paid work** and continue the free CPU work: B0 CFAR baseline, temporal-3 loader, report writing.

### 6.1 Extended-zone retry (approved 2026-11-11; not run)
**First pass, 5 zones (22:01–22:35 UTC):**
- europe-west4-a, us-east5-a and us-east5-b each failed for capacity after about 10 minutes, with `ended_at` recorded.
- **us-central1-b refused immediately (409).** It left a record, `9fc64318768b9ef7`: failed, $0, and `compute stop` says "already closed". **It never received an `ended_at`** (checked for more than 25 minutes).
- The orchestrator aborted there.
- **Your decision:** treat that record as closed and drop us-central1-b.
- `batch_d_local.sh` now handles an immediate 409 by closing the new record and moving to the next zone, instead of aborting.

**Then 4 zones** (europe-west4-a, us-east5-a, us-east5-b, southamerica-west1-a), 30 minutes between rounds:

| Round | UTC (12 Nov) | Result |
|---|---|---|
| 1, rest | 02:01–02:13 | southamerica-west1-a failed |
| 2 | 02:43–03:27 | all 4 failed |
| 3 | 03:57–04:41 | all 4 failed |

- Every failure was `ZONE_RESOURCE_POOL_EXHAUSTED`, with `ended_at` recorded before the next request.
- **Batch D2 summary:** 19 requests, 0 sessions, $0 in total. No reservation is open, and spend stays at $12.89.
- The retry is exhausted, so no further requests will go out without your approval.
- **Logs:** `results/batch_d2/session/`.

## 7. Batch D2 — results (session `541eb4b15f6881ff`, 12 Nov) [M]
### 7.1 Session
| UTC | Event |
|---|---|
| 15:56:45 | Request, europe-west4-a flex, 7 h, quote $9.45 (daytime retry round 1, first zone) |
| 16:01:40 | SSH ready; code checksums OK; resume checkpoint sha `033fd87a…` |
| 16:08:55 | Data staged; J6 resumes at 6300 |
| 18:04:59 | J6 reaches 30 000 (exit 0); `regs_val512` |
| 18:07:16 | J8 Tiny-L starts (`max_hours` 4.16) |
| 20:50:17 | J8 reaches 30 000 (exit 0) |
| 20:57–21:49 | Evaluations and benchmarks: `tinyl_val512`, latency/memory bench (Regression-S, Tiny-L), `valfull` and controls for both; all exit 0 |
| 21:51:50 | Session stopped explicitly; `ended_at` recorded |

- **Cost:** 5.85 running hours, **$7.90**. Total spend is now $20.79, with $129.21 left.
- **Local orchestrator:** it was killed with the previous Claude Code process at 18:34 and re-attached the same minute (new `ATTACH_ID` mode, detached). The VM launcher ran without interruption, so nothing was lost or repeated.

**Health:**
- **J6 (6300 → 30k):**
  - compile count constant at 32 from step 7600 (no compile at 12779 or 16628);
  - lowest available host memory 137.4 GB;
  - no guard event;
  - each validation retains about 0 GB.
- **J8:**
  - all 10 early checks pass;
  - compile count constant at 46 from step 2600;
  - lowest available host memory 124.0 GB;
  - no guard event.
- **Fix confirmed on TPU:** `--opt_device_scalars` removes the mid-run compiles.
- **Checkpoints** for both runs (5k–30k and final, sha256 in `session/bd.log`) are in the bucket.

### 7.2 Matched validation (F24; test locked)
- **Setup:** all models are scored on identical frames, with the same metric code and F22's threshold protocol: τ\* is selected on the 512 frames (0.70 for every model), then applied to the 4664 held-out validation frames.
- **CIs:** 95 % paired sequence-level bootstrap (8 sequences).
- **One seed per model.** Seed variability is not included.

**Held-out 4664 frames at τ\* = 0.70:**

| Model | OR-CD (m) ↓ | OR-F ↑ | OR-HD95 ↓ | UPF ↓ | range MAE (m) ↓ |
|---|---|---|---|---|---|
| SD2-Radar-Large | 0.2260 | 0.752 | 0.969 | 0.149 | 0.455 |
| Regression-S | 0.2334 | 0.726 | 0.914 | 0.287 | 0.530 |
| Tiny-S DDIM-1 | 0.2309 | 0.734 | 0.913 | 0.266 | 0.488 |
| Tiny-S DDIM-5 | 0.2419 | 0.707 | 0.904 | 0.268 | 0.594 |
| **Tiny-L DDIM-1** | **0.2098** | **0.764** | 0.844 | 0.269 | 0.456 |
| Tiny-L DDIM-5 | 0.2084 | 0.761 | 0.805 | 0.270 | 0.522 |

**Controls** (512 frames, OR-CD with zero radar / shuffled radar): Regression-S 1.56 / 1.20, Tiny-L 2.98 / 1.20. Both models use the radar.

**Q1. Does regression close the gap with Tiny-S?** On Chamfer and HD95 there is **no significant difference** (seed 0). This is not evidence of equivalence: no equivalence margin has been defined.

| Regression-S − Tiny-S DDIM-1 (held-out, τ\*) | Difference [95 % CI] |
|---|---|
| OR-CD | **+0.0025 m [−0.0009, +0.0048]** (ratio 1.011 [0.996, 1.025]) |
| OR-HD95 | **+0.001 [−0.036, +0.027]** |
| OR-F | −0.008 [−0.011, −0.005] (Tiny-S better) |
| range MAE | +0.043 m [+0.027, +0.063] (Tiny-S better, 8.8 %) |
| UPF | +0.021 [+0.016, +0.026] (Tiny-S better) |

- **No diffusion advantage on Chamfer or HD95 at seed 0.** Neither CI excludes 0, under all four threshold rules (512 at τ 0.5, 512 LOSO, held-out at τ 0.5, held-out at τ\*). **No diffusion benefit on geometry is claimed.**
- *Correction (2026-11-13):* this section first said "Claim C is not supported". That overstated it. The pre-registered rule (REVISED_RESEARCH_PLAN §1) also counts **boundary-region error** and an **uncertainty arm** (K = 8 samples: AUSE clearly below random, or Spearman ρ(std, \|err\|) ≥ 0.3), and requires 3 seeds. Neither of those has been evaluated yet, so **Claim C is undecided**, not rejected.
- **Where diffusion is ahead:** Tiny-S DDIM-1 has small but significant advantages on the secondary metrics (OR-F, range MAE, UPF). These are not Claim C metrics.
- **Regression vs DDIM-5:** Regression-S is significantly *better* than Tiny-S DDIM-5 on OR-CD (−0.0085 [−0.019, −0.001]) and OR-F.
- **Regression-S vs SD2-Radar-Large:**
  - OR-CD ratio 1.033 [0.991, 1.067];
  - ΔOR-F −0.026 [−0.043, −0.012];
  - so regression alone also falls within Criterion A's quality margins, at the same parameter count and GMAC as Tiny-S.
- **Efficiency:** Regression-S and Tiny-S DDIM-1 cost essentially the same at inference: TPU batch-1 latency 14.1 vs 14.9 ms, batch-32 2.05 vs 2.05 ms per frame. Regression's device memory peak is 0.43 GB, vs 0.92 GB for Tiny-S measured in C3.
- **Caveats:**
  - one seed;
  - validation only;
  - J6 changed optimizer path at step 6300 (same update rule, float rounding only);
  - the registered Claim C test (3 seeds, test split) has **not** been run.

**Q2. Does Tiny-L improve the quality-efficiency trade-off?**

**Quality, Tiny-L DDIM-1 vs Tiny-S DDIM-1:**
- OR-CD 0.2098 vs 0.2309, ratio **0.909 [0.898, 0.920]**, a 9.1 % improvement;
- ΔOR-F +0.031 [+0.022, +0.041];
- OR-HD95 −7.6 %;
- range MAE −6.6 %;
- UPF unchanged (+0.003);
- consistent under all four threshold rules (ratio 0.908–0.923).

**Pre-registered Tiny-L clause** (< 10 % Chamfer improvement = diminishing returns, supporting Claim A; > 20 % falsifies it):
- The point estimate (9.1 %) **supports diminishing returns**, but the CI (8.0–10.2 %) straddles the 10 % line, so this is marginal.
- With DDIM-5 the gain is 13.9 %, between the two thresholds (neither), because Tiny-S degrades with more steps and Tiny-L does not.

**Tiny-L vs SD2-Radar-Large:**
- Tiny-L DDIM-1 is **better** on OR-CD (ratio 0.928 [0.900, 0.953]), OR-F (+0.012 [+0.004, +0.023]) and OR-HD95 (−12.9 %).
- Range MAE is equal.
- UPF is worse (0.269 vs 0.149), as it is for every small model.

**Cost:**

| | Params (M) | GMAC/frame | TPU batch-1 (ms) | TPU batch-32 (ms/frame) | Device mem peak (GB) |
|---|---|---|---|---|---|
| SD2-Radar-Large | 925.5 | 101.1 | 58.6 | 7.65 | ≤ 5.86 |
| Tiny-S DDIM-1 | 3.29 | 11.0 | 14.9 | 2.05 | 0.92 |
| Tiny-L DDIM-1 | 27.0 | 15.7 | 14.7 | 2.26 | 1.63 |
| Regression-S | 3.29 | 11.0 | 14.1 | 2.05 | 0.43 |

**Reading:**
- **On a TPU at batch 1, Tiny-L's extra width costs nothing measurable** (the device is not saturated). At batch 32 it costs 10 % per frame, plus 1.4× GMAC, 8.2× parameters and 1.8× device memory.
- So on measured TPU latency Tiny-L clearly improves the trade-off: about 9 % better Chamfer than Tiny-S at the same latency, and better than SD2 at a quarter of SD2's latency.
- On the proposal's efficiency criteria it is weaker:
  - 34× fewer parameters than SD2, which **misses Criterion A's ≥ 100×**;
  - 6.4× fewer GMAC, which meets the ≥ 5× requirement.
- **Tiny-S remains the model that satisfies Criterion A as written.**
- One seed per model, validation only.

**Not done / open:**
- seeds 1–2 for Regression-S, Tiny-S and Tiny-L (the registered Claim C test uses 3 seeds);
- the test-split evaluation (locked);
- Tiny-L DDIM-5 vs DDIM-1 has no paired test (point estimates only: CD 0.2084 vs 0.2098, HD95 0.805 vs 0.844, MAE 0.522 vs 0.456).

All further paid work needs your approval.
