# GATE_C_REPORT.md — Gate C (J4-resume 15k→30k + J3 SD2-Radar-Large validation)

Date 2026-11-10.

**Status: PARTIAL.**
- J4 resumed 15 000 → **17 600**. The host-memory guard then stopped it as designed: checkpoint saved, clean stop.
- **J3 was not run**, because J4 did not complete successfully (Gate C rule).
- The session was stopped explicitly. Test split untouched; SD2-Radar-Large weights untouched.

Labels: [M] measured, [S] estimate.

## 1. Cost and duration [M]
### 1a. Capacity attempts (all v6e-1, 4 h)
| UTC | Zone | Mode | Session | Outcome | Running h | Cost |
|---|---|---|---|---|---|---|
| 00:15 | europe-west4-a | flex | eb552157c2eb5087 | ZONE_RESOURCE_POOL_EXHAUSTED (~11 min) | 0 | 0 |
| 00:35 | europe-west4-a | flex | 894f2bc368e9b1b6 | ZONE_RESOURCE_POOL_EXHAUSTED (~11 min) | 0 | 0 |
| 00:46 | us-east5-a | flex | 72942a069705c2ad | INTERNAL_ERROR (Google) | 0 | 0 |
| 00:56 | us-east5-b | flex | 7dcc50c5dbb5ad68 | ZONE_RESOURCE_POOL_EXHAUSTED | 0 | 0 |
| 01:08 | us-central1-b | flex | 4f2e1472c304db18 | refused immediately (409) | 0 | 0 |
| 01:50 | europe-west4-a | **on-demand** (separately approved, quote $10.80) | 92f456e2c10cf523 | ZONE_RESOURCE_POOL_EXHAUSTED (~1 min) | 0.03 | **0.09** |
| 01:57 | southamerica-west1-a | flex | 3e8da32875aad5e3 | ZONE_RESOURCE_POOL_EXHAUSTED (~10 min) | 0 | 0 |
| 02:09 | us-east5-a | flex | 770391582ab8df41 | ZONE_RESOURCE_POOL_EXHAUSTED | 0 | 0 |
| 02:20 | us-east5-b | flex | a67e529daefc9870 | ZONE_RESOURCE_POOL_EXHAUSTED | 0 | 0 |
| 02:31 | us-central1-b | flex | dfd891bf7ee9c107 | refused immediately (409) | 0 | 0 |
| **02:31** | **europe-west4-a** | **flex** | **4e41769fbb454bdf** | **running 02:35, SSH 02:35; stopped 03:04:49** | **0.48** | **0.65** |

### 1b. Spend and procedure
- **Gate C spend: $0.74.** Total project spend **$6.95**. Broker balance **$143.05** of $150.
- Before each new request, the previous request was terminal and its end was recorded by the broker, with two exceptions:
  - **Brief overlap (00:56).** The us-east5-a request's end was recorded 7 s after the next request was submitted. Neither request ever ran, and no charge resulted.
  - **No end time recorded.** The two us-central1-b requests were refused at creation and never got a reservation window (`deadline = null`). The broker reports them as `failed`/closed but never records `ended_at` for them, and they hold no money.

### 1c. Session timeline (4e41769fbb454bdf)
| UTC | Event |
|---|---|
| 02:35:39 | Script start |
| 02:43:03 | Setup + staging done (444 s; diffusers 0.32.2 OK) |
| 02:43:04 | J4 resume start |
| 02:56:39 | Validation at 17 500 |
| 03:01:47 | Guard stop at 17 600 |
| ~03:03 | J3 branch aborted by me while it was still copying SD2 weights. No evaluation ran. Artifacts persisted; checkpoint sha256 identical on VM and bucket (`dbbdd6c1…`). |
| 03:04:49 | Session ended |

## 2. Host-memory stability verification [M]
Two independent sources agree:
- trainer telemetry every 100 steps;
- `results/gate_c/gatec_mem.csv`, a separate sampler every 30 s.

| Phase | Steps | Avail. RAM (of 181 GB) | Same-cmd procs | Parent RSS | Children |
|---|---|---|---|---|---|
| Training, incl. epoch boundary at 15 922 | 15 100–16 600 | **flat, 121.2–122.4 GB** | **33, constant** | 32.6–33.8 GB | 32 (8 train workers + 24 metric pool) |
| After compile #7 | 16 700 | 104 GB (−17) | 33 | 50.5 GB (+17) | 32 |
| During validation 17 500 (4 configs) | 17 500 | 104 → 38.6 GB | 33 → 49 | 51 → 89 GB | +8 (val loader) then +8 (shuffle-radar loader) |
| Guard | 17 600 | 37.7 GB < baseline 121.1 − 30 | — | — | — |

### Conclusions
1. **The original leak is fixed (confirmed).** Crossing an epoch boundary no longer spawns workers or loses memory. That was the J4 segment-1 bug: about 10 GB per epoch from recreated persistent workers.
2. **A different memory cost appeared, and the guard correctly stopped on it.** It has two parts, both in the *parent process* or in *newly started* processes:
   - **(a) Parent RSS steps up together with XLA compilations**, by +17 GB at compile #7 and +38 GB while validation graphs compiled. This looks like host-side compile memory that is kept as a high-water mark (allocator does not return it), not a per-step leak. It is not proven, because the run stopped before a second validation could show whether it repeats. I could not identify what triggered the single training-time recompile at ~16 700 (no data-dependent branch in the training step).
   - **(b) 16 new persistent validation workers.** These are 8 for the validation loader plus 8 for the new shuffled-radar loader, forked from a ~50–90 GB parent. They cost roughly 25–30 GB.
3. **Why segment 1 survived its first validations:** the trainer process there was smaller, and it had no shuffled-radar loader. The remaining 38 GB headroom might have been enough to finish. But "keeps declining" cannot be ruled out from a single validation cycle, and the pre-registered rule is to stop. I did not change the threshold.
4. TPU device memory is not a concern: 1.6–2.6 GB used, 2.6 GB peak. Step time 0.227 s (unchanged).

### Proposed fix (CPU-implementable; **needs your approval before any TPU use**)
None of these raises a memory limit.
- **Validation loaders:** `num_workers=2`, non-persistent (512 frames; not throughput-critical). The shuffled-radar control reuses the main validation loader: the donor radar is fetched in the same worker instead of a second 8-worker loader. Expected saving ≈ 25 GB.
- **Persist the XLA compilation cache to the bucket and restore it on resume.** Graphs then load from cache instead of being recompiled, which avoids the compile high-water mark.
- **`malloc_trim(0)` after each validation**, with RSS logged before and after. This is a diagnostic: it shows whether the parent growth is reclaimable allocator memory.
- **Guard:** keep the absolute floor (20 GB) and the 30 GB decline rule. Additionally log a per-cycle comparison: available RAM just before each validation vs. the previous cycle. A true leak shows up as repeated decline across cycles; a one-time compile cost does not. Changing the guard baseline would itself need your approval; I have not done it.

## 3. Tiny-S learning curve (to 17.5k) [M] — F09 updated
Fixed 512-frame validation subset, EMA, τ = 0.5, OR metrics:

| Step | DDIM-1 OR-CD | OR-F@0.25 | OR-IoU | range MAE | UPF | DDIM-5 OR-CD | zero-radar OR-CD | shuffled-radar OR-CD / OR-F |
|---|---|---|---|---|---|---|---|---|
| 12 500 | 0.2386 | 0.719 | 0.933 | 0.477 | 0.267 | 0.2564 | 2.45 | — |
| 15 000 | 0.2320 | 0.729 | 0.935 | 0.471 | 0.268 | 0.2510 | 2.71 | — |
| **17 500** | **0.2303** | **0.731** | **0.934** | **0.472** | 0.269 | 0.2457 | 2.86 | **1.21 / 0.136** |

- 15k → 17.5k: OR-CD −0.7 %, compared with −2.8 % over 12.5k → 15k. Improvement is flattening.
- The resumed segment is non-bitwise: the 15k checkpoint predated RNG saving, so data order and noise differ from an uninterrupted run.
- **New control:** with radar from another sequence, OR-CD is 1.21 m vs 0.23 m. The model uses frame-specific radar content, not just a generic prior.

## 4. 15k vs 30k convergence decision — **not decidable yet**
The pre-registered rule compares 15k with **30k**, and the run reached 17.6k. I do not apply the rule to 17.5k.
- Observation only: the curve is flattening (−0.7 % per 2.5k). If it continues at that rate, 30k would be ≈ 3 % better than 15k, but that is an extrapolation [S].
- Default for later runs stays 15k at matched steps until the rule can be applied.

## 5. DDIM-1 vs DDIM-5 [M] (paired per frame, 512 frames, sequence-bootstrap 95 % CI)
| Step | Δ OR-CD (DDIM-5 − DDIM-1) | Δ OR-F@0.25 | Δ range MAE | Frames where DDIM-5 is worse (CD / F / MAE) |
|---|---|---|---|---|
| 15 000 | +0.019 m [0.006, 0.037] | −0.043 [−0.074, −0.022] | +0.136 m [0.100, 0.179] | 69 % / 72 % / 96 % |
| 17 500 | +0.015 m [0.004, 0.030] | −0.037 [−0.066, −0.017] | +0.126 m [0.091, 0.168] | 70 % / 73 % / 95 % |

- **DDIM-5 is significantly worse than DDIM-1 at both steps.** The gap is narrowing slowly.
- Sampler checks already done:
  - unit tests vs diffusers for DDIM and DDPM;
  - trailing timestep spacing (DDIM-1 = t 999);
  - identical initial noise per frame for both configurations (generator seed 1234);
  - same latent de-normalisation.
- Preserved as a finding. Range error is where DDIM-5 is consistently worse (95 % of frames), which suggests the intermediate re-noising steps lose range detail that the single x₀ prediction keeps.
- **Bounded diagnostic proposal** (evaluation-only, about 15 min TPU in a future session, no training):
  - per-step x₀ error of the DDIM-5 trajectory on 512 frames;
  - DDIM-2/10 on the same frames;
  - η = 0 vs η = 1;
  - DDIM-5 from the final checkpoint.

## 6. SD2-Radar-Large validation comparison — **not run** (J3 skipped by rule)
Ready: weights in the bucket with sha256 verification, CPU-parity-exact adapter, evaluation and latency scripts. The calculated compute is already available:

| Model | GMAC per frame |
|---|---|
| SD2-Radar-Large | 101.1 |
| Tiny-S, DDIM-1 | 11.05 |
| Tiny-S, DDIM-5 | 12.31 |

## 7. Remaining TPU budget
**$143.05** available; reserve $30 → **$113.05 plannable**.

## 8. Recommended next batch (each needs approval)
**C1 — J3 only (highest priority for the course comparison).** Evaluation-only, `run_j3_only.sh`:
- stages the validation split only;
- SD2-Radar-Large on the full validation set first, then latency and device memory, SD2 radar controls, and Tiny-S (17.6k checkpoint, labelled with its step) on the full validation set.
- No training; the memory issue does not apply.
- ≈ 1.5 h → flex 2 h reservation, **$2.70**.

**C2 — J4 completion 17.6k → 30k** with the memory fixes above, after CPU verification.
- ≈ 12.4k × 0.227 s + 5 validations + setup ≈ 1.4 h.
- 3 h reservation, **$4.05**.
- Can be split into two shorter resumes if capacity is scarce: checkpoints every 2.5k make every segment resumable.

**Then (unchanged plan, separate approvals):** Regression-S, Tiny-S seeds 1–2, Tiny-L, schedule/parameterisation ablations, temporal-3, elevation collapse.

---
# Addendum (2026-11-10, after the revised Gate C decision)

## A1. C1 — J3 SD2-Radar-Large standalone evaluation: **approved, prepared, not executed (no capacity)**
All requests were flex, 2 h, quote $2.70, one at a time. Each request's end was recorded by the broker before the next, except us-central1-b, which was refused at creation.

| UTC | Zone | Session | Outcome | Cost |
|---|---|---|---|---|
| 03:16 | europe-west4-a | a0b77385e56f15ee | ZONE_RESOURCE_POOL_EXHAUSTED (~10 min) | 0 |
| 03:27 | us-east5-a | b6b5f46fadf3b3a6 | ZONE_RESOURCE_POOL_EXHAUSTED (~10 min) | 0 |
| 03:38 | us-east5-b | ccac1ecf83bc2cc6 | ZONE_RESOURCE_POOL_EXHAUSTED (~10 min) | 0 |
| 03:49 | us-central1-b | 5240df8dd692f4fa | refused immediately (409) | 0 |
| 03:49 | southamerica-west1-a | 393573bae3c7fcfa | ZONE_RESOURCE_POOL_EXHAUSTED (~10 min) | 0 |

- C1 spend **$0**; balance **$143.05**.
- **Ready to launch** (commit `a417b2e`, `radar_ldm/scripts/run_j3_only.sh`), in the approved order:
  1. Integrity: SD2 sha256 and Tiny-S 17.6k checkpoint sha256 (`dbbdd6c1…`). Then **SD2 inference correctness**: TPU vs a CPU reference on 8 fixed validation frames (`sd2_parity_check.py`; reference `results/sd2_radar_large/parity_ref_cpu_8frames.npz`, also in the bucket).
  2. **Both models on the identical fixed 512-frame validation subset** (the training-validation subset), same obsmask_v1 metric code, τ grid 0.30–0.70.
  3. TPU latency and device memory.
  4. Complete validation split for both models.
  5. Zero/shuffled radar controls for both models (same donors as training validation).
- **τ protocol (fixed before any C1 result):** for each model and sampler, τ* = argmax mean OR-F@0.25 on the 512-frame validation subset; the same τ* is used for the complete split; τ = 0.5 is also reported. Validation is used for both selection and reporting; this is disclosed, and the test split stays locked.
- **Comparison figure F22** (`figures/scripts/F22_tinys_vs_sd2_validation.py`):
  - verifies the frame sets are identical before pairing;
  - per-metric 95 % sequence-bootstrap CIs; paired per-frame data;
  - quality vs measured latency, with GMAC and params.
  
  The pipeline was smoke-tested on CPU data, and those outputs were deleted, so no F22 output exists until C1 runs.

## A2. C2 — J4 memory fixes: **implemented and CPU-tested** (commit `4796e51`; no paid training)
| Fix | Test (CPU) | Result |
|---|---|---|
| Fixed 512-frame validation subset read once in the main process (0 workers, ≈ 1.4 GB constant) and reused by every config; shuffled radar is taken from the same cached tensors with the same donors | Old (`a417b2e`) vs new trainer, identical settings, validation CSV at step 4 | **Identical: 64/64 rows, 0 differing cells**, all 4 configs incl. shuffled radar. Process count during validation constant (no new workers). |
| Per-phase validation memory log (start, after each config, after host metrics, before/after cleanup); per-cycle "retained" and "pre-validation drift vs previous cycle" diagnostics | Logged on CPU and XLA-CPU runs | Works |
| `gc.collect()` + `malloc_trim(0)` after validation, and every 500 steps; one-time before/after measurement at the first telemetry after resume (is compile memory reclaimable?) | Runs | Works. The answer on TPU will come from the next run. |
| Persistent XLA compile cache in the bucket, keyed by torch/torch_xla/libtpu versions + code hashes + graph-affecting args; restore only on exact manifest match; atomic per-file save after every checkpoint; hit/miss/deserialize counters logged | XLA-CPU: run 1 saved 48 graphs (59.7 MB) → run 2 restored 48 under the same key; changed width → new key, old ignored; tampered version → "manifest mismatch (invalidated)" | Works. The CPU backend cannot load cached executables (counted as `PersistentCacheDeserializeFailure`), so **actual cache hits can only be confirmed on TPU**. |
| Guards | — | **Unchanged**: 20 GB floor, 30 GB decline rule from baseline at resume + 1000 steps, NaN guard. |

Model, data, objectives, checkpoint and training protocol are unchanged. Unit tests 14/14.

**What the fixes do and do not address:**
- They remove the 16 extra validation worker processes (≈ 25–30 GB in Gate C).
- They do **not** remove parent growth during *first-time* XLA compilation of the validation graphs (+38 GB in Gate C). The first C2 session starts with an empty compile cache, because the Gate C VM's cache was lost with the VM. So the 30 GB decline guard **may fire again at the first validation (step 20 000)**.
- If it does, the run stops safely with a checkpoint at about $1.0 spent. The trim diagnostic and the per-phase log will then show whether that memory is reclaimable or retained.

## A3. Revised J4 continuation plan (needs approval)
- **Code:** `4796e51`. Resume from bucket `ckpt_latest` (step 17 600, sha256 `dbbdd6c1…`) to 30 000 with identical training arguments. Guards unchanged.
- **Time [S]:**
  - setup + staging ≈ 8 min;
  - 12.4k steps × 0.227 s ≈ 47 min;
  - 5 validations (no worker start-up; host metrics unchanged) ≈ 30 min.
  - **Total ≈ 1.5 h → flex 2.5 h reservation, ≈ $3.4.**
  - Can be split at any 2.5k checkpoint if capacity only allows short sessions.
- **Stop rules:** unchanged guards. If the decline guard fires at the first validation, stop, report the per-phase memory log, and ask before any further attempt.
- **Order:** run C1 first (the SD2 comparison is the course priority). Then C2. The C1 evaluation-only run also measures compile-time host memory for the sampling graphs without training.
- **Capacity:** every allowed zone failed between 03:16 and 04:00 UTC; flex is the only approved mode. Suggest retrying at a different time of day.

---

# Addendum B (2026-11-10, C1 executed; C2 conditionally approved)

## B1. C1 — SD2-Radar-Large vs Tiny-S evaluation [M]: **done**
**Session:** `f35cec2a51733e96`, flex, europe-west4-a.
- Requested 15:00:58 UTC; running from 15:02:58; stopped explicitly; broker `ended_at` 16:15:49.
- 1.20 h billed, **$1.62**, against the $2.70 quote. This was the first of the two authorized attempts, so southamerica-west1-a was not needed.
- **Idle time:** about 16 min (~$0.36) were idle before launch. My state watcher keyed on a field the broker does not return, so it never reported SSH as ready. Fixed for C2: the watcher now tests SSH directly.

**Code.** The approved C1 archive `a417b2e` was used unchanged, with two operational differences:
1. **Deadline.** The launcher's wall-clock deadline was pinned to 16:55 UTC, 15 min before the reservation ended. This is a time bound only.
2. **Environment fix and continuation.**
   - On the VM, SD2 failed to load: diffusers 0.32.2 relies on another package having imported `safetensors.torch`. The local reference environment gets this from `accelerate`; the VM had no `accelerate`.
   - Fix: installed `accelerate==1.14.0` (the same version as the local reference environment) with `--no-deps`, plus `psutil` and `pyyaml`. torch, torch_xla, diffusers and safetensors were unchanged (`results/c1/session/`).
   - The original launcher had already run Tiny-S val512 correctly. After that, a continuation script (`results/c1/session/j3_continue.sh`) re-ran the remaining steps with **identical command lines, in the approved order**: parity, SD2 val512, latency, full split, controls.
   - The failed SD2 attempt is kept in `j3_stdout.log`, and its empty output directory was replaced.

### B1.1 Integrity and inference correctness
- **Checksums.** Tiny-S checkpoint sha256 `dbbdd6c1…` (step 17 600). SD2 weights match `SHA256SUMS_ALL`. SD2 weights were read-only.
- **SD2 TPU vs CPU reference (8 fixed validation frames): PASS.**
  - Mask agreement at τ 0.5: 0.99962 (bar ≥ 0.995).
  - Mean |Δrange|: 7.2e-4 normalized (bar < 5e-3).
  - Mean |Δprob|: 4.5e-4; max |Δprob|: 0.110, on single pixels near the threshold.
- **Cross-check, Tiny-S.** The standalone Tiny-S evaluation (DDIM-1, τ 0.5, the 512 frames) gives OR-CD 0.2301. The trainer's own validation at 17.5k gave 0.2303.
- **Cross-check, SD2 (indicative).** The unmasked Chamfer of SD2 on the full validation split is 0.2329 m at τ 0.5, against its prior GPU number of 0.233 m (G4, within 5 %). This is indicative only: the frame set and τ of the old number differ.

### B1.2 Threshold protocol, as run
- **Selection frames.** τ was selected on the 512-frame subset only (every 10th validation frame, all 8 sequences; list in `figures/data/F22_tau_selection_frames.csv`).
- **Rule.** Maximise mean OR-F@0.25 over the registered grid 0.30–0.70.
- **Result: τ\* = 0.70 for every model and every leave-one-sequence-out fold.** This is the edge of the grid. I did not extend the grid after seeing results.
- **Sensitivity is small.** Between τ 0.5 and 0.7, OR-F changes by ≤ 0.003 and OR-CD by ≤ 0.002 for every model.
- The tables below therefore report:
  - the selection-free τ = 0.5;
  - the 4664 held-out frames (validation frames not used for selection) at τ\*.

### B1.3 Quality on identical frames (VALIDATION; test locked) — F22
Values are means, with sequence-bootstrap 95 % CIs for OR-CD. HD95 is the observed-region 95th-percentile Hausdorff distance. Fail = fraction of frames with an empty prediction in the observed region. The empty rate was 0 for every correct-radar run.

**The 512 paired frames, τ = 0.5 (no selection):**

| Model | Frames | OR-CD (m) | OR-F@0.25 | OR-IoU (micro) | OR-HD95 (m) | Range MAE (m) | UPF | Fail |
|---|---|---|---|---|---|---|---|---|
| SD2-Radar-Large (1 step) | 512 | 0.221 [0.168, 0.285] | 0.757 | 0.907 | 0.942 | 0.447 | 0.160 | 0 |
| Tiny-S DDIM-1 | 512 | 0.230 [0.174, 0.293] | 0.731 | 0.934 | 0.921 | 0.471 | 0.269 | 0 |
| Tiny-S DDIM-5 | 512 | 0.245 [0.190, 0.306] | 0.695 | 0.918 | 0.891 | 0.597 | 0.271 | 0 |

**The 4664 held-out validation frames (not used for selection), τ\* = 0.70 from the 512:**

| Model | Frames | OR-CD (m) | OR-F@0.25 | OR-IoU (micro) | OR-HD95 (m) | Range MAE (m) | UPF | Fail |
|---|---|---|---|---|---|---|---|---|
| SD2-Radar-Large | 4664 | 0.226 [0.173, 0.288] | 0.752 | 0.889 | 0.969 | 0.455 | 0.149 | 0 |
| Tiny-S DDIM-1 | 4664 | 0.236 [0.178, 0.301] | 0.727 | 0.930 | 0.943 | 0.483 | 0.264 | 0 |
| Tiny-S DDIM-5 | 4664 | 0.251 [0.194, 0.315] | 0.691 | 0.916 | 0.919 | 0.609 | 0.266 | 0 |

The complete split (5176 frames, τ 0.5) is in `figures/data/F22_tinys_vs_sd2_summary.csv`, along with the leave-one-sequence-out and in-sample rows.

**Paired differences, Tiny-S DDIM-1 − SD2.** Same frames; 95 % CI by resampling sequences.

| Metric | 512 frames, τ 0.5 | 4664 held-out frames, τ\* |
|---|---|---|
| OR-CD | +0.009 m [+0.002, +0.018]; ratio 1.040 [1.007, 1.076] | +0.010 m [+0.005, +0.017]; ratio 1.046 [1.022, 1.067] |
| OR-F@0.25 | −0.025 [−0.040, −0.014] | −0.025 [−0.041, −0.013] |
| OR-IoU (per-frame) | +0.029 [+0.020, +0.038] (Tiny better) | +0.043 [+0.027, +0.057] |
| OR-HD95 | −0.021 [−0.085, +0.020] | −0.025 [−0.043, −0.013] (Tiny better) |
| Range MAE | +0.024 m [+0.005, +0.047] (ratio 1.054) | +0.028 m [+0.013, +0.047] (ratio 1.061) |
| UPF | +0.109 [+0.088, +0.132] | +0.114 [+0.093, +0.136] |

Tiny-S DDIM-1 has the lower OR-CD on 40 % of frames (512) and 39 % (held-out).

**Pre-registered criterion A** (REVISED_RESEARCH_PLAN §A; written for test and applied here to validation). It asks for Chamfer ≤ 1.15 × SD2 **and** F@0.25 ≥ SD2 − 0.05, with ≥ 5× fewer GMAC and ≥ 100× fewer parameters.

| Configuration | OR-CD ratio | ΔOR-F | GMAC ratio | Params ratio | Verdict |
|---|---|---|---|---|---|
| Tiny-S DDIM-1 | 1.04–1.05 | −0.025 | 101.1 / 11.0 = 9.1× | 925.5 / 3.29 = 281× | **meets criterion A** on every row |
| Tiny-S DDIM-5 | 1.11 | −0.06 | — | — | **fails the F margin** (< SD2 − 0.05) |

**Radar-use criterion** (Chamfer(radar) ≤ 0.5 × zero and ≤ 0.5 × shuffle; 512 frames, τ 0.5): met by both models.
- **SD2:** 0.221 vs zero 1.153 and shuffle 1.247.
- **Tiny-S:** 0.230 vs zero 2.866 and shuffle 1.209. Zero radar makes Tiny-S produce empty observed-region predictions on 2.0 % of frames.

**Interpretation and caveats:**
- **Validation, not test.** Tiny-S is the 17.6k checkpoint of a planned 30k, not converged by the registered rule.
- **Different provenance.** SD2 was trained earlier on GPU in fp16, with its own (old) LiDAR autoencoder and **unmasked** supervision.
  - On the unmasked metric SD2 is far better: orig-CD 0.233 vs Tiny-S 0.880 on the complete split at τ 0.5. Tiny-S was trained to predict only the observed region.
  - The pre-registered primary metric is the observed-region (OR) metric. Both views are reported.
- **Where the gap lies.** Tiny-S DDIM-1 is slightly worse on OR-CD, OR-F and range MAE, better on OR-IoU and HD95, and clearly worse on UPF: 0.27 vs 0.15–0.16 (Tiny-S predicts more points with no LiDAR support in the observed region).
- **Sequence spread.** Sequence-level spread dominates the marginal CIs, so the paired differences are the informative comparison.
- **DDIM-5** is worse than DDIM-1 on everything except HD95, consistent with §5.

### B1.4 TPU inference efficiency [M]: **measurement invalid; not reported as a result**
`bench_latency.py` (C1) and the J0 probe (F15) both discarded the model outputs before the XLA sync. torch_xla only executes tensors that are still referenced at `mark_step`, so these were traced on the host but **never executed on the TPU**:
- SD2-Radar-Large: C1 "37.2 ms"; J0 "37.6 ms";
- the Tiny-S AE decode in every e2e run;
- C1's standalone Tiny-S component timings.

**Evidence:**
- SD2's first call, which should include compiling an 868 M-param U-Net, took 101 ms.
- SD2 batch 32 took the same time as batch 1 (37.23 vs 37.22 ms).
- A local XLA-CPU test shows 0 executions for discarded outputs and 5/5 for kept ones.

**What is valid:**
- C1 Tiny-S e2e times do include the radar encoder and the DDIM steps, which were held and synced per step, but not the decode: DDIM-1 10.1 ms; DDIM-5 42.2 ms; per extra step ≈ 8.0 ms, including per-step sync.
- The J0 component timings kept their outputs alive and are valid (random weights).

**Fix:** `bench_latency.py` now returns and holds all outputs, copies the final images to host, and records XLA executions per call, flagging 0 as invalid. Tested on XLA CPU (see B3).

F22 shows calculated GMAC only, and F15's SD2 bar is marked invalid. **A valid TPU latency needs about 10 TPU-minutes and has not been approved** (see B4).

The C1 device memory for SD2 (4.58 GB) reflects only the weights and is not an inference peak.

## B2. C2 — J4 continuation 17.6k → 30k [M]: **done, no memory-guard event**
**Pre-launch checks:**
- The C2 CPU tests (`radar_ldm/scripts/c2_cpu_tests.sh`; log in `results/c2_cpu_tests/`) were re-run on 2026-11-10 and all passed:
  - **T1:** validation per-frame CSV identical to the pre-fix code (64/64 rows, 0 differing cells), with no new processes during validation;
  - **T2:** compile cache saved 48 graphs and restored them under the same key;
  - **T3:** a width change produces a new key, and a tampered manifest is refused.
- The launcher `run_j4_c2.sh` (archive `0c41e23`, which includes the `4796e51` fixes; `train_ldm.py` unchanged since) verified `CODE_SHA256SUMS` and the presence of the fix markers.
- It also verified that the bucket `ckpt_latest.pt` is the step-17 600 file (sha256 `dbbdd6c1…`).

**Session:** `cfea935bfbfd51eb`, flex, europe-west4-a. This was the first attempt.
- Requested 16:22:20 UTC; running from 16:24:56; training started 16:34:29 and ended 17:33:39.
- Stopped explicitly; `ended_at` 17:37:49. 1.20 h, **$1.62** (quote $3.38).

**Run:**
- `TRAIN_RC=0`; reached 30 000 steps in 0.98 h at a median 0.228 s/step.
- Resumed at 17 600 with RNG state restored (bitwise resume from here; the 15k resume was not bitwise).
- Arguments identical to the earlier segments except `--max_hours`.
- Checkpoints `ckpt_step20000/25000/30000.pt` are kept in the bucket; sha256 values are in `results/c2/session/bucket_ckpts.txt`.

### B2.1 Memory behaviour (guards unchanged: 20 GB floor, 30 GB decline)
| Point | Available host RAM (GB) | Main RSS (GB) | Processes | Notes |
|---|---|---|---|---|
| Start, after first compiles (step ~17 700) | 121.1 → **147.2** after trim | 32.7 → **6.1** | 33 | `post_compile_trim_diag`: malloc_trim returned ~26 GB of compile heap |
| Validation 20k (first; compiles 33 graphs) | 148.2 → low 93.8 → 140.6 | 6.2 → 56.8 → 10.0 | 33 throughout | transient −54.5 GB, retained 7.7 GB (incl. 1.5 GB validation cache) |
| Validation 22.5k / 25k / 27.5k / 30k | ~139–140 → low ~137 → ~139 | ≤ 10.5 | 33 | transient 1.7–3.0 GB, retained ≤ 0.6 GB, drift between cycles −0.4 to +1.0 GB |
| Training telemetry 17.7k–30k | min 137.7, max 151.7 | max 10.5 | 33 | no `HOST_MEMORY_*` event |

- **Workers:** the 16 per-validation workers of the old code are gone. Validation used 0 extra processes and took 35 s, down from 278 s on the first, compiling, cycle.
- **Compile heap:** compiling the validation graphs costs about 50 GB of parent heap once. `gc` + `malloc_trim` after each validation returns it to the OS. Without the trim, this is what pushed the previous session over the decline guard.
- **Compile cache:** 39 misses and 0 hits (empty for this code key). 39 graphs are now stored in the bucket under key `68c2cb8b8586e87e`, so a future session with identical code and versions should hit. TPU hits are still unverified.
- **Margin:** the decline guard measures at training telemetry, not inside validation. The 54 GB transient dip at the first validation would have exceeded the 30 GB margin had it been sampled. It was recovered before the next telemetry point, and the guard was not modified.

### B2.2 Learning curve and the pre-registered 15k-vs-30k rule (F09)
In-training validation: 512 frames, DDIM-1, τ 0.5, EMA.

| Step | 15k | 17.5k | 20k | 22.5k | 25k | 27.5k | 30k |
|---|---|---|---|---|---|---|---|
| OR-CD (m) | 0.2320 | 0.2303 | 0.2293 | 0.2267 | 0.2236 | 0.2246 | 0.2241 |
| OR-F@0.25 | 0.729 | 0.731 | 0.732 | 0.735 | 0.738 | 0.738 | 0.738 |

**Rule (MASTER_PLAN, threshold unchanged):**
- 15k is **3.5 %** above 30k (> 2 %), so **later runs use 30k**. The sequence-bootstrap CI of the relative difference is [1.4 %, 6.5 %] (context only).
- Output: `results/runs/j4_tinys_x0cos_s0/convergence_rule_15k_vs_30k.json`.
- The curve is flat from 25k to 30k (within ±0.001 m).

**DDIM-5 vs DDIM-1 at 30k (paired):**
- ΔOR-CD +0.012 [+0.004, +0.023];
- ΔOR-F −0.027 [−0.050, −0.012];
- Δrange MAE +0.105 m [+0.075, +0.143]; DDIM-5 is worse on 93 % of frames.

DDIM-5 is still significantly worse than DDIM-1, though the gap narrowed. The sampler was not modified.

### B2.3 Tiny-S at 30k vs SD2-Radar-Large (same 512 frames, fixed τ 0.5) [M]
**Source:** the trainer's own 30k validation. It uses the same frames and the same `_host_metrics` code as the C1 evaluator, which reproduces it (17.5k in-training vs 17.6k standalone: per-frame OR-CD r = 0.9998; ratio to SD2 1.041 vs 1.040).
- Paired against SD2's C1 per-frame results at τ 0.5. File: `results/c2/tiny30k_vs_sd2_val512_tau05_from_training_val.json`; F22 diamonds.
- **Not done at 30k:** the full split and the τ\* variants. These need a TPU evaluation (B4).

| Tiny-S 30k − SD2 | OR-CD ratio | ΔOR-F@0.25 | ΔOR-IoU | Δrange MAE (m) | ΔHD95 (m) | ΔUPF | Criterion A |
|---|---|---|---|---|---|---|---|
| DDIM-1 | **1.013 [0.968, 1.058]** | −0.019 [−0.033, −0.008] | +0.029 | +0.028 | −0.046 | +0.111 | **meets** |
| DDIM-5 | 1.066 [1.023, 1.110] | −0.046 [−0.068, −0.027] | +0.016 | +0.134 | −0.074 | +0.112 | meets on point estimate; the F CI crosses the margin |

## B3. Unpaid work this round
- **F22** separates τ selection from scoring:
  - fixed τ 0.5;
  - leave-one-sequence-out τ;
  - held-out full-split frames at τ\*;
  - a file listing the selection frames;
  - pre-registered criterion A applied in code.
- **F15 corrected:** the never-executed SD2 J0 timing was removed, and the e2e numbers are labelled as encoder + steps.
- **F09** was updated to 30k with the rule result in its caption.
- **`bench_latency.py` fixed** (B1.4). An XLA-CPU smoke run shows every timed call executing: e2e DDIM-N runs N + 3 executions, and SD2 has a real first-call compile. File: `results/c1/bench_fix_test/` (not TPU numbers).
- **Ledger fix:** the J2 row had an unquoted comma that shifted its cost column, so tools summed $1.43 instead of $1.935. Quoted; the total now sums correctly.
- **TA message:** never sent; the draft was deleted on 2026-11-11 at your decision (no TA contact).

## B4. Cost, budget, recommendations
- **Today:**
  - C1 $1.62 + C2 $1.62 = $3.24;
  - capacity attempts before C1: $0 (5 flex failures, overnight).
- **Totals:** project total $10.19 of $150; **$139.81 left**, or $109.81 above the $30 reserve.
- **J4: complete.** Use 30k for later runs, per the rule.

**Open items, each needs your approval:**
1. **Valid TPU latency and device memory** (≈ 10–15 TPU-min on flex, ≈ $0.35–0.70 including setup). Run the fixed `bench_latency.py` for Tiny-S 30k and SD2-Radar-Large.
   - Without it, the efficiency comparison stays at calculated GMAC: 9.1× fewer GMAC/frame and 281× fewer parameters for Tiny-S DDIM-1.
2. **Full C1 protocol at 30k** (≈ 30 TPU-min, ≈ $0.7–1.4; can share the session with 1). Tiny-S 30k on the complete validation split, plus the τ\* variants and controls, to replace the 17.6k rows of F22.
3. **The DDIM bounded diagnostic** proposed earlier (evaluation only).

## B5. C3 — approved short evaluation session: **done on the bounded retry (round 1, first zone)** — results in B6
**Approved 2026-11-10:** one short TPU session for valid latency and device memory of Tiny-S 30k and SD2-Radar-Large, plus Tiny-S 30k on the 512 frames, the complete validation split and the controls.

**Prepared:**
- Launcher `radar_ldm/scripts/run_c3.sh`, commit `32dd553`, with C1's environment fix built in.
- F22 switches to the 30k evaluation and the validated TPU latency automatically, and accepts latency only from a file whose device is "TPU v6e-1" (commit `f17e3b3`).

**Attempts** (flex, 1.5 h, $2.03 quote; one at a time; each closed before the next):

| UTC | Zone | Session | Outcome |
|---|---|---|---|
| 18:22:05 | europe-west4-a | 9baeae37978abc7e | `ZONE_RESOURCE_POOL_EXHAUSTED` after the ~10 min wait |
| 18:32:53 | southamerica-west1-a | 8736cd8a379f5ba6 | `ZONE_RESOURCE_POOL_EXHAUSTED` after the ~10 min wait |

- **Cost:** $0. No session is open. Total spend is unchanged at $10.19 ($139.81 left).
- **Stopped** after the two planned attempts. No other zones and no on-demand were tried.
- **Status:** C3 remains approved but unexecuted. Latency stays "no valid measurement", and the 30k comparison rests on the in-training validation (B2.3).

**Retry after "go ahead"** (same plan; 5:07–5:29 PM ET):

| UTC | Zone | Session | Outcome |
|---|---|---|---|
| 22:07:23 | europe-west4-a | 0958ca2507df2d93 | `ZONE_RESOURCE_POOL_EXHAUSTED` after the ~10 min wait |
| 22:18:14 | southamerica-west1-a | 9c976094855b1c69 | `ZONE_RESOURCE_POOL_EXHAUSTED` after the ~10 min wait; `ended_at` 22:28:49 |

- **Cost:** $0. No session is open; spend is still $10.19.
- **Procedure lapse:** I submitted the southamerica request after the europe request showed `failed` and the stop reply said "already closed", but before the broker recorded its `ended_at` (22:18:49, 35 s later). Two holds coexisted for ~35 s, and the quote showed $135.76 instead of $137.77. The failed request never had a TPU allocated. From now on, I wait for `ended_at` before any new request.
- **Capacity summary for C3:** 0 of 4 attempts got a TPU, at about 1:30 PM ET and about 5:10 PM ET. Today's working sessions were at 10–11:30 AM ET.


**Bounded retry** (approved 2026-11-10 evening: flex v6e-1 only, 1.5 h, quote ≤ $2.03; europe-west4-a then southamerica-west1-a; ≤ 3 rounds 30 min apart; one reservation at a time, gated on `ended_at`). Orchestrator `radar_ldm/scripts/c3_retry_local.sh` (commit `975e399`):

| UTC (11 Nov) | Zone | Session | Outcome |
|---|---|---|---|
| 01:44:41 | europe-west4-a | 52b3c7a6cf301c9d | **running**; SSH ready 01:49:02 (~4.5 min); C3 launched 01:49:09 |

- The first request succeeded, so no other zone or round was tried.
- C3_DONE 02:52:35 (3810 s; all steps RC 0; 692 s margin to the internal deadline). Results were copied back, then the session was **stopped explicitly**; `ended_at` 02:54:49.
- **Cost:** 1.10 running hours, **$1.485**. Total spend is now **$11.68**, with **$138.32 left** ($108.32 above the $30 reserve). No session is open.

## B6. C3 results [M] (VALIDATION only; test locked)
**Integrity.** Same frames, metric code and protocol as C1.
- The Tiny-S checkpoint sha256 was verified (`779f7f3c…`, step 30000) and SD2 SHA256SUMS_ALL passed.
- The standalone evaluator reproduces the trainer's 30k validation exactly on the 512 frames (DDIM-1 OR-CD 0.2241, OR-F 0.738).
- The controls reproduce as well: zero radar OR-CD 3.15, shuffled radar 1.21, against 3.14 and 1.21 in training.
- SD2 quality was **not** re-run. Its weights, frames and metric code are unchanged and its inference is deterministic, so its rows come from C1.
- No errors in the log; host memory ≥ 41 GB free throughout; no swap.

### B6.1 Tiny-S 30k vs SD2-Radar-Large on identical frames — F22 (now 30k throughout)
The table gives paired differences, Tiny-S − SD2, with sequence-bootstrap 95 % CIs (8 sequences). "Held-out" means the 4664 validation frames not used for τ selection; τ\* = 0.70 for both models, chosen on the 512 frames (grid edge, as in C1).

| Tiny-S | Frames, τ rule | OR-CD ratio | ΔOR-F@0.25 | Criterion A (Tiny-S vs SD2 part) |
|---|---|---|---|---|
| DDIM-1 | 512, LOSO τ | 1.008 [0.955, 1.059] | −0.019 [−0.033, −0.007] | met |
| DDIM-1 | held-out, τ\* | **1.022 [0.985, 1.055]** | **−0.019 [−0.035, −0.005]** | **met; CIs inside both margins** |
| DDIM-1 | held-out, τ 0.5 | 1.020 [0.980, 1.055] | −0.019 [−0.035, −0.005] | met |
| DDIM-5 | held-out, τ\* | 1.070 [1.026, 1.105] | −0.045 [−0.065, −0.028] | met on the point estimate only; the ΔF CI extends past −0.05 |

- **Efficiency side of criterion A:** 9.1× fewer GMAC/frame (11.0 vs 101.1) and 281× fewer parameters (3.29 M vs 925.5 M). Both conditions hold.
- **Not tested:** the Tiny-L clause of criterion A, because no Tiny-M/L run exists.
- **Other metrics on held-out frames at τ\*, DDIM-1:**
  - Tiny-S is better on OR-IoU (+0.045 [0.029, 0.058]) and OR-HD95 (−0.056 m [−0.090, −0.031]).
  - Tiny-S is worse on range MAE (ratio 1.07 [1.04, 1.10]) and **clearly worse on UPF** (0.266 vs 0.149; +0.117 [0.096, 0.139]). UPF counts predicted points in unobserved regions, so Tiny-S hallucinates more points outside the observed region.
- **17.6k → 30k:** the held-out OR-CD ratio moved from 1.046 to 1.022. DDIM-5 moved from failing the F margin to meeting it on the point estimate, and it remains worse than DDIM-1.

### B6.2 TPU latency and device memory [M] — **valid**
Fixed `bench_latency.py`; TPU v6e-1, fp32, one process, median of 50 reps (DDIM-50: 10; batch 32: 20 or 10). Every timed call executed (`xla_executions_per_call` ≥ 1, `valid: true`). End-to-end time includes radar encoding or conditioning, the denoiser/UNet, the LiDAR decoder and the copy to host.

| | Batch-1 median (p95), ms | Batch-32 per frame, ms | Peak device memory |
|---|---|---|---|
| SD2-Radar-Large (1 step) | 58.6 (58.8) | 7.65 | ≤ 5.86 GB\* |
| Tiny-S DDIM-1 | **14.9 (15.1)** | **2.05** | 0.92 GB |
| Tiny-S DDIM-2 / 5 / 10 / 50 | 22.8 / 47.5 / 90.8 / 430 | – | 0.92 GB |

- **Components:**
  - Tiny-S: radar encoder 2.16 ms, one denoiser call 7.60 ms, AE decoder 2.83 ms.
  - SD2: radar conditioner 4.56 ms, so the UNet plus decode take ≈ 54 ms.
- **Speed-up:** Tiny-S DDIM-1 is 3.9× faster at batch 1 and 3.7× at batch 32. That is well below the 9.1× GMAC ratio: at this size the TPU time of the 1.6 M-parameter denoiser is dominated by per-call overhead, not arithmetic.
  - Each extra DDIM step costs about 8.5 ms (≈ 6 ms fixed + 8.5 ms per step). Tiny-S would match SD2's single-step latency at about 6 steps; at DDIM-5 it is still 1.2× faster.
  - All configurations except DDIM-50 fit the 200 ms (5 Hz) radar budget.
- \*SD2 memory was read after Tiny-S in the same process without freeing Tiny-S, so 5.86 GB is an upper bound for SD2 alone. Its lower bound is 4.94 GB, which is still ≥ 5.4× Tiny-S.
- **F15** still shows J0's preliminary untrained-weight decomposition. These C3 numbers supersede it for any efficiency claim.

### B6.3 DDIM step diagnostic [M] — F23
**Setup:** 512 frames, 30k EMA, identical initial noise per frame, τ 0.5, sampler unmodified.

Paired change against DDIM-1 (sequence-bootstrap 95 % CI):

| Config | OR-CD (m) | ΔOR-CD | ΔOR-F | Final x0 MSE (all rows) |
|---|---|---|---|---|
| DDIM-1, η 0 | 0.2241 | – | – | 1.62 |
| DDIM-2, η 0 | 0.2244 | +0.0002 [−0.005, +0.007] | −0.008 [−0.023, +0.003] | 1.47 |
| DDIM-5, η 0 | 0.2360 | +0.012 [+0.004, +0.023] | −0.027 [−0.051, −0.011] | 1.19 |
| DDIM-10, η 0 | 0.2441 | +0.020 [+0.010, +0.035] | −0.040 [−0.068, −0.021] | 0.99 |
| DDIM-5, η 1 | 0.2387 | +0.015 [+0.007, +0.026] | −0.030 [−0.053, −0.014] | 1.18 |
| DDIM-10, η 1 | 0.2496 | +0.026 [+0.014, +0.043] | −0.050 [−0.084, −0.027] | 0.97 |

**What it shows:**
- Geometry gets monotonically worse with more steps: DDIM-2 is indistinguishable from DDIM-1, while DDIM-5 and DDIM-10 are significantly worse.
- Stochastic sampling (η 1) does not help and is slightly worse.
- The whole-latent x0 MSE falls steadily over the steps. **Superseded by B6.3a:** this fall comes entirely from the unsupervised rows; on the supervised rows the error rises.

**Caveat — the MSE is not the training loss:** `ddim_diag.py` averages over all 16 latent rows. Training supervises only the 6 rows inside the radar elevation band (rows 6–11, `lat_w`), so the MSE is dominated by unsupervised rows and cannot be split after the fact.

**Interpretation (hypothesis, not tested):**
- The x0 model is trained with a decoded-geometry loss on its one-shot prediction, so the first-step prediction from t = 999 is already what that loss optimises.
- Later steps re-predict from partially re-noised latents and drift toward sharper latents that score worse after decoding.
- A row-masked (in-band) x0 MSE would test this: done on CPU in B6.3a.

**Conclusion for the report:** use DDIM-1 for Tiny-S. More DDIM steps cost about 8–9 ms each on TPU and make the geometry worse.

### B6.3a CPU follow-up: error on the supervised latent rows [M] (approved 2026-11-11, CPU only)
**Setup:**
- `ddim_diag.py --row_split` (commit `753b623`). Without the flag its output is byte-identical to the C3 version.
- Same 30k checkpoint (sha `779f7f3c…`, copied from the bucket during the Batch D session), AE, 512 frames, initial noise and six configurations; CPU.
- The TPU results in `results/c3/` are untouched. The new output is `results/c3_cpu/tiny30000_ddim_diag_rowsplit/` (command, environment and input sha256 saved).
- "In-band" = latent rows 6–11, exactly the rows train_ldm's `lat_w` supervises. "Out-of-band" = the other 10 rows.

**Reproduction of the TPU run:**
- η 0: mean OR-CD differs by ≤ 0.0001 m and mean OR-F by ≤ 0.0003; the largest per-frame all-row MSE difference is ≤ 0.0074 (float arithmetic).
- η 1: differences are larger (mean OR-F up to 0.0035), because the extra per-step noise comes from different CPU and XLA random streams.
- Table: `figures/data/F23_cpu_tpu_consistency.csv`.

**Result** (x0 MSE of the final prediction, normalised latent; paired change vs DDIM-1, sequence-bootstrap 95 % CI):

| Config | Supervised rows 6–11 | Δ vs DDIM-1 | Frames worse | Other 10 rows |
|---|---|---|---|---|
| DDIM-1 | **0.546** | – | – | 2.27 |
| DDIM-2 | 0.629 | +0.083 [+0.059, +0.114] | 97 % | 1.97 |
| DDIM-5 | 0.743 | +0.198 [+0.146, +0.262] | 99.6 % | 1.45 |
| DDIM-10 | 0.802 | +0.256 [+0.193, +0.332] | 99.8 % | 1.10 |
| DDIM-5, η 1 | 0.729 | +0.184 [+0.135, +0.243] | 99 % | 1.45 |
| DDIM-10, η 1 | 0.792 | +0.247 [+0.186, +0.319] | 99.6 % | 1.08 |

**What it shows:**
- On the rows the model is trained on, every additional DDIM step moves the x0 prediction **away** from the ground-truth latent, in almost every frame. This matches the worse decoded geometry (B6.3).
- The falling all-row MSE in B6.3 came entirely from the 10 unsupervised rows. Those rows are free in training and outside the elevation band the metrics score, so their improvement does not help.
- The first-step prediction from t = 999 is the best estimate the sampler produces. This supports the hypothesis that the x0 model is effectively a one-shot predictor and that re-noising and re-predicting only adds error.
- **Limit:** per frame, the increase in supervised-row error correlates only weakly with the increase in OR-Chamfer (Spearman 0.09 for DDIM-5, 0.12 for DDIM-10). The latent error explains the direction on average, not which frames get worse.

F23 now has four panels: the all-row error (TPU), the supervised/other-row split (CPU), and the two paired metric changes.

### B6.4 Files
- `results/c3/tiny30000_val512/`, `tiny30000_valfull/`, `tiny30000_val512_controls/`: per-frame CSVs, summaries and galleries.
- `results/c3/tiny30000_ddim_diag/`: per-frame CSVs with per-step x0 MSE, `summary.json` and `diag_meta.json`.
- `results/c3/session/`: `c3.log`, `c3_mem.csv`, `latency_fixed.json` and the launcher output.
- Bucket copies are in `runs/gate_c3/`.
- Plotting data: `figures/data/F22_*` and `figures/data/F23_*`.
- Source: `radar_ldm/scripts/{run_c3.sh, bench_latency.py, ddim_diag.py, c3_retry_local.sh}` at `975e399`, plus the F22/F23 scripts.
