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
