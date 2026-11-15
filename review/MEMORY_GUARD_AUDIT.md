# Memory-guard audit and guard v2 (infrastructure; 2026-11-15)

**Decision (user, 2026-11-15):**
- Record the guard-sensitivity defect.
- Do **not** invalidate, rerun or alter E1/E2 results because of it.
- Prepare a CPU-tested corrected guard as a new operational version for future training.
- No paid TPU validation of the revised guard without separate authorization.
- No training is planned.

## 1. Guard versions and where each was used
All versions share the same three checks, unchanged:
- **20 GB absolute floor** on MemAvailable (HOST_MEMORY_LOW);
- **NaN / inf guard**;
- **30 GB relative-decline guard** (HOST_MEMORY_DECLINE: avail < baseline − 30 GB).

Each stop writes `ckpt_latest.pt` and exits. The versions differ only in **when and how the decline baseline is set.**

| Version | Baseline rule | Used by |
|---|---|---|
| v1 (original) | once, at start + 1000 | J4 s0, Batch D/D2 (Regression-S s0, Tiny-L s0), E1 (Regression-S s1, steps 0–1100) |
| v1-ema (`--guard_baseline_after_ema`, post-hoc, approved 2026-11-13) | once, at the first logged step ≥ max(start + 1000, ema_start + 200) whose last interval had no new XLA compile and \|Δavail\| ≤ 2 GB; stop if not stable within 1000 steps | E1R (Regression-S s1 resume, Tiny-S s1), E2 (Regression-S s2, Tiny-S s2) |
| **v2** (`--guard_version v2`, new, opt-in, not yet used on TPU) | §3 | no run yet |

## 2. The defect (observed)
**What happens:**
- The XLA compile at EMA start (step 1001) keeps about 32 GB of host memory in the parent process until about step 1500, then releases it.
- Between steps 1100 and 1200 there is no new compile and RAM is flat. v1-ema's single-interval stability test therefore passes, and it sets the baseline at **113–115 GB instead of the ≈ 145 GB steady state.**
- The decline guard would then trip only below ≈ 83–85 GB instead of ≈ 115 GB, so it was **about 30–32 GB less sensitive than intended.**
- The 20 GB floor and the NaN guard were unaffected.

**Runs affected** (baseline from the training logs):

| Run | v1-ema baseline | Steady state |
|---|---|---|
| Tiny-S s1 | 112.96 GB at step 1200 | ≈ 145 GB |
| Regression-S s2 | 114.60 GB at step 1200 | ≈ 145 GB |
| Tiny-S s2 | 114.77 GB at step 1200 | ≈ 145 GB |
| Regression-S s1 (resume at 1100) | 146.2 GB at step 2200 | ≈ 146 GB (**not affected**: the resume compile had already settled) |

**Consequence for the completed runs: none.**
- None of the four E1R/E2 runs had any guard event.
- Their lowest available RAM at logged training steps after warm-up stayed ≥ 117 GB, above both the intended (≈ 115 GB) and the effective (≈ 83–85 GB) decline threshold. It was ≥ 91.5 GB even inside the first validation, far above the 20 GB floor. Replay with the intended baseline (v2, §4) gives a minimum decline margin of 19.5–20.0 GB, so they would not have stopped under a correct guard either.
- The guard only observes memory; it never changes a training update. **The completed runs stand as trained and are not rerun or altered.**

**A related defect in v1, already known:** started fresh, v1 sets its baseline at step 1000, inside the held-compile window, at about 145 GB. It then false-trips at step 1100 when the held memory appears. This is the real E1 stop: Regression-S s1, 30.72 GB decline. It is what motivated v1-ema.

**What the replay shows about v1-ema on a real event:** Batch D Regression-S s0 hit a real mid-run compile spike at step 6300 (stopped by v1). With its too-low baseline (117.4 GB at step 1200), v1-ema **would not have stopped** it: the margin stays +21.7 GB. That is the defect's practical cost.

## 3. Guard v2 (new operational version)
**Code:**
- `radar_ldm/scripts/mem_guard.py`: a pure, testable `MemGuard` class.
- `radar_ldm/scripts/train_ldm.py`: the `--guard_version {v1,v1-ema,v2}` flag.
  - `--guard_baseline_after_ema` remains an alias for v1-ema; combining it with another version is an error.
  - **The default with no flag is v1, the unchanged original behaviour.**
  - The v1 / v1-ema decision function and constants were moved verbatim into `mem_guard.py`. A test checks they are identical to the pre-v2 code (commit f1256be).

**Rule:** the threshold (30 GB), floor (20 GB), NaN guard and 2 GB stability limit are unchanged.
1. **Floor:** checked continuously at every logged step from step 1, before, during and after baseline initialisation.
2. **Target:** max(start + 1000, ema_start + 200). That is 1200 for a fresh run, 2100 for a resume at 1100, and 7300 for a resume at 6300.
3. **Wait for compilation and stability:** a **provisional baseline** is set only at the first logged step at or after the target where the **last 3 consecutive logged intervals** were all stable (no new XLA compile and |Δavail| ≤ 2 GB). Its value is the maximum available memory over those 4 readings. The decline check is active from that step on.
4. **Settling window (2000 steps):** the baseline may only **rise**, and only on a stable interval, to min(avail_prev, avail_now), a level held at two consecutive logged steps. Each rise is logged as `mem_baseline_raise` (old/new). An interval with a compile never changes it. A single-reading spike is never adopted: the real logs show recurring single +3 to +5 GB readings.
5. **Freeze:** at provisional step + 2000 the baseline is frozen (`mem_baseline_final`) and never changes again.
6. **Never repeatedly reset:** the baseline never decreases at any time, so later memory growth, which lowers available memory, can never be absorbed into it. There is exactly one provisional set and one freeze.
7. **Not stable:** if no provisional baseline exists by target + 1000, the guard logs `GUARD_BASELINE_NOT_STABLE`, writes the checkpoint and stops.
8. **Logging:**
   - `xla_compile` whenever the compile count increases between logged steps (step, delta, total, available memory before and after, main and worker RSS, process count, guard state, baseline);
   - `mem_init_trace` at every logged step from start + 900 until the provisional baseline;
   - `mem_baseline_provisional`, which includes its 4-reading window;
   - `mem_baseline_raise` and `mem_baseline_final`;
   - the existing `val_mem` events, which record validation-related allocations.
   - Stop events carry `guard: "v2"` and the guard state.

**Change from the first draft (documented):** the draft raised to max(baseline, avail) on any compile-free interval. That would adopt single-reading spikes. The adopted rule raises only to a level held across a stable interval. On real data the difference is 0.75–1.5 GB (up to 3 GB), and neither rule false-trips. The more conservative one was kept.

## 4. CPU-only verification
**Unit tests** (`radar_ldm/tests/test_mem_guard.py`, 13 tests, all pass; with `test_diffusion.py`, 26 pass under pytest). All memory traces are synthetic.

| Case | Result |
|---|---|
| Held-compile pattern | v2: provisional 113.1 at 1400 → raised at 1600 → final ≈ 145 at 3400. v1-ema reproduces the defect (≈ 113 at 1200). v1 false-trips at 1100. A validation compile at 2600 (delta 24) is logged and causes no raise. |
| **Failure:** leak after the freeze (−1 GB / 100 steps) | v2 trips at the expected step; v1-ema trips 3000–3400 steps later. |
| **Failure:** leak inside the settling window | No raise during the decline; trips against the provisional or early-raised baseline. A fast, unstable leak gets no raise. |
| **Failure:** floor | Stops at step 50 before any baseline, in all versions; also stops after the freeze. |
| **Failure:** never stable | Oscillation, isolated stable intervals, or a compile at every step → `GUARD_BASELINE_NOT_STABLE` at target + 1000. (v1-ema accepts an isolated stable interval; v2 does not.) |
| **Recovery:** transient validation dip of 18 GB | No trip. |
| **Recovery:** compile after the freeze | Logged; baseline unchanged. |
| Resumed runs (start 1100, 6300) | Targets 2100 and 7300; final at target + 2000; resume compile logged. |
| Invariants, checked in every test | Baseline non-decreasing; at most one provisional and one final; nothing changes after the freeze. |
| Default v1 path | Baseline at start + 1000; no new events. The CLI flags and the conflict error are tested. |

**Replay of every real training log** (`radar_ldm/scripts/replay_mem_guard.py` → `results/guard_v2_tests/replay.csv` and `replay_table.txt`):
- Each logged (step, avail, compiles) record is fed through v1, v1-ema and v2.
- **Fidelity check:** the replayed v1-ema baselines equal the logged `mem_baseline_set` in all 4 v1-ema segments. The replayed v1 baselines equal the baselines in the real v1 stop events.

| Run | v1 | v1-ema | **v2** (provisional → final) | v2 min decline margin | v2 stop |
|---|---|---|---|---|---|
| E1R Tiny-S s1 | false trip at 1100 | 113.0 (defect) | 113.4 → 145.1 | 19.5 GB | none |
| E2 Regression-S s2 | false trip at 1100 | 114.6 (defect) | 114.8 → 145.9 | 19.7 GB | none |
| E2 Tiny-S s2 | false trip at 1100 | 114.8 (defect) | 114.8 → 144.8 | 20.0 GB | none |
| E1R Regression-S s1 (resume 1100) | 146.2 | 146.2 | 146.2 → 146.2 | 21.3 GB | none |
| D2 Regression-S s0 (resume 6300) | 146.4 | 146.4 | 139.7 → 140.4 | 27.0 GB | none |
| D2 Tiny-L s0 | 145.9 (margin 14.6) | 130.5 | 130.8 → 144.8 | 19.2 GB | none |
| Batch D Regression-S s0 (**real spike, stopped at 6300**) | trips 6300 | **misses it** | 117.5 → 145.0 | −5.9 GB | **trips 6300** |
| J4 s0 15k–17.6k (**real leak 121 → 38 GB**) | trips 17600 | trips 17600 | 121.2 (provisional) | −53.6 GB | **trips 17600** |
| J4 s0 resume at 17600 | 147.2 | 147.5 | 147.6 → 147.6 | 20.1 GB | none |
| E1 Regression-S s1 (real v1 false stop at 1100) | trips 1100 | waiting | waiting | – | none (correct: held compile, floor margin 95 GB) |

- **No false trips:** v2 does not trip on any completed run.
- **True positives kept:** v2 stops both real memory events (6300 and 17600).
- **E1 false positive avoided:** v2 does not stop at 1100.
- **Floor margins:** ≥ 52.8 GB at warm-up and ≥ 97 GB afterwards on every completed run.
- **Known weaker case:** after the 6300 resume, recurring single-reading spikes delayed v2's provisional baseline until after the first validation. Its final baseline (140.4 GB) therefore includes the ≈ 7 GB validation cache, so v2 is about 6 GB less sensitive than v1 in that one case. This is a one-time initialisation, not a reset. Lowering K to 2 would avoid it; it is left at 3 (conservative against false baselines) and disclosed.

**Integration on XLA-CPU:** the real `train_ldm.py` was run with torch / torch_xla 2.9.0 (the TPU VM versions) on CPU, with Regression-S, batch 32 and `--opt_device_scalars --ema_start 20`.
- **Harness** (`radar_ldm/tests/xla_cpu_guard_wrapper.py`; results in `results/guard_v2_tests/integration/`): it only shortens constants (warm-up 5, EMA delay 40, window 40 steps, logging every 10 steps). It scripts the host-memory reading by step; compile counts are real.

| Run | Exit | What happened |
|---|---|---|
| H (v2, held-compile profile) | 0 | Real EMA compile logged as `xla_compile` at step 30; 7 `mem_init_trace`; provisional at 60 (113.3), raises at 80 and 100, final 144.95 at 100; validation compile at 110 logged (delta 24), baseline unchanged. |
| L (v2, then a leak after the freeze) | 1 | `HOST_MEMORY_DECLINE` at step 120 (baseline 144.95, avail 113.1); `ckpt_latest.pt` written, no `ckpt_final`. |
| DN vs DO (no flag; new vs pre-v2 code) | 0 / 0 | Identical event sequences and training records (except timing/RSS); no v2 events. |
| EN vs EO (`--guard_baseline_after_ema`; new vs old code) | 0 / 0 | Identical `mem_init_trace` and `mem_baseline_set` (100, 140.0 GB). |

For H and L, replaying the logged records through `MemGuard` offline reproduces exactly the guard events the trainer logged.

## 5. Limitations and conditions for future use
- **No TPU validation.** v2 has not run on a TPU, and no paid validation is authorised. Its first TPU use would be in a future approved training run, where it would be monitored like any guard change.
- **Cold compile cache:** `train_ldm.py` is part of the compile-cache key, so any changed trainer starts the next TPU run with a cold compile cache. `mem_guard.py` is not in the key and affects no compiled graph.
- **Launchers** must pass `--guard_version v2` and ship `scripts/mem_guard.py`. The whole `radar_ldm/` tree is already archived per session. No current launcher enables v2.
- **Integration coverage:** memory was scripted in the integration runs; real 30k-step behaviour is covered only by the replay of logged telemetry (100-step resolution). `GUARD_BASELINE_NOT_STABLE` under v2 was tested in unit tests only, not in a real trainer run.
- **Recreating the integration environment:** it used a CPU virtualenv with torch 2.9.0+cpu and torch_xla 2.9.0 in session scratch space. To repeat it, create the same versions, set `PJRT_DEVICE=CPU` (plus `LD_LIBRARY_PATH` for the Python runtime), and run `results/guard_v2_tests/run_integration.sh` and `check_integration.py`. The unit tests and the replay need only the standard environment.
