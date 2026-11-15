# Batch E2 report — seed 2 (Regression-S s2, Tiny-S s2)

Approved 2026-11-14 ("Start E2 now"): second flex session, Regression-S s2 then Tiny-S s2, 30k steps each, same configuration, ≤ 7 h, quote ≤ $9.45, europe-west4-a then southamerica-west1-a as the only fallback, no On-Demand, no retry loops. Validation only; test split locked.

## 1. Sessions
| Session | Purpose | Zone | Outcome | Hours | Cost |
|---|---|---|---|---|---|
| 317a9729 | B: Tiny-S s2 alone, 3.5 h, in parallel with E1R (course cap: 2 open sessions) | europe-west4-a | no capacity (ZONE_RESOURCE_POOL_EXHAUSTED) | 0 | $0 |
| af4254f3 | B fallback zone | southamerica-west1-a | no capacity | 0 | $0 |
| **75184983** | **C: approved one-session fallback, both models** | europe-west4-a | **completed** | **6.08** | **$8.21** (quote $9.45) |

**Timeline of session C (UTC):**
- Requested 20:58:20, 14 Nov, after the E1R session's ended_at was recorded. SSH ready at 21:02:07.
- Regression-S s2 trained 21:10:47 → 23:42:59 (TRAIN_RC 0).
- Tiny-S s2 trained 23:45:31 → 02:20:08 on 15 Nov (TRAIN_RC 0).
- The six evaluations ran until 03:01:57: val512, valfull and val512 controls for both models, all EVAL_RC 0.
- BD_DONE at 03:02:10. Both `ckpt_final` files were fetched and sha-verified against the bucket. The session was stopped explicitly, and ended_at was recorded at 03:06:50.
- Code: `e3254ad`. Its training code is byte-identical to `afbfbef` (E1R); the change adds only launcher modes. Arguments are identical to seed 1 except `--seed 2`.

**Parallelism used:**
- **Session B:** tried while E1R was running.
- **CPU work during session C:** Claim C and the CPU cross-check evaluations for Regression-S s2 ran on CPU while Tiny-S s2 trained on the TPU.
- **Tiny-S s2 Claim C:** both CPU runs (DDIM-1 K=8 and DDIM-5) started in parallel as soon as its checkpoint arrived, while the TPU evaluations were still running.

## 2. Memory stability (same guard rule as E1R: `--guard_baseline_after_ema`)
| | Regression-S s2 | Tiny-S s2 |
|---|---|---|
| Baseline set (once) | step 1200, 114.6 GB | step 1200, 114.8 GB |
| Guard events (decline, floor, NaN, not-stable) | **none** | **none** |
| Largest decline vs baseline | 0.0 GB (RAM rose to ≈ 145 GB from step 1500) | 0.5 GB |
| Lowest available RAM, any logged step | 93.4 GB (step 50, before the post-compile trim; floor 20 GB) | 92.8 GB (step 50) |
| Lowest RAM inside a validation | 120.1 GB (first, step 2500); 135.3–139.8 GB afterwards | 97.4 GB (first, step 2500); 133.8–138.2 GB afterwards |
| Median s/step | 0.266 | 0.258 |

- **Known limitation repeated:** both baselines were set while the EMA-compile memory was still held. This is the same pattern as Tiny-S s1 (BATCH_E1_REPORT §5.1), so the decline guard was about 32 GB less sensitive than intended. Nothing came close to any threshold.
- **No fix applied.** A fix would be another post-hoc change and needs your approval.

## 3. Seed-2 results: held-out validation, 4 664 frames, τ\* = 0.70 (chosen on the 512 selection frames; same τ\* for every model and seed)
| Model | OR-CD (m) | OR-F | OR-IoU | OR-HD95 (m) | range MAE (m) | UPF |
|---|---|---|---|---|---|---|
| Regression-S s2 | 0.2309 | 0.7266 | 0.9131 | 0.8894 | 0.5307 | 0.2783 |
| Tiny-S s2 DDIM-1 | 0.2235 | 0.7399 | 0.9199 | 0.8843 | 0.4753 | 0.2666 |
| Tiny-S s2 DDIM-5 | 0.2239 | 0.7343 | 0.9106 | 0.8532 | 0.5537 | 0.2812 |

**Paired, Tiny-S DDIM-1 − Regression-S, seed 2 (sequence bootstrap):**
| Metric | Difference | 95 % CI | Reading |
|---|---|---|---|
| OR-CD (m) | −0.0075 | [−0.0133, −0.0016] | Tiny-S better |
| OR-F | +0.0134 | [+0.0072, +0.0217] | Tiny-S better |
| OR-IoU | +0.0069 | [+0.0037, +0.0122] | Tiny-S better |
| OR-HD95 (m) | −0.0051 | [−0.035, +0.032] | CI includes 0 |
| range MAE (m) | −0.055 | [−0.083, −0.033] | Tiny-S better |
| UPF | −0.012 | [−0.016, −0.008] | Tiny-S better |

- **DDIM-5, seed 2:** OR-CD and OR-F are not significantly different from Regression-S. OR-HD95 is better (−0.036 [−0.077, −0.002]) and range MAE is worse (+0.023 [+0.010, +0.038]).
- **Controls (val512, τ 0.7):** zero radar raises OR-CD to 3.75 m (Regression-S) and 1.27 m (Tiny-S); shuffled radar raises it to 1.21 m for both models, against 0.22–0.23 m with the correct radar. Both models use the radar input, as in seeds 0 and 1.
- **CPU cross-check (Regression-S s2):** CPU and TPU per-frame means agree within 1.8 × 10⁻³ (val512 and valfull). The largest gaps are in max- and tail-type metrics (range_err_max, HD95), about 0.1 % relative; OR-CD agrees more closely. This gap is larger than for seed 1 (2 × 10⁻⁴) but too small to matter. All reported numbers are from the TPU evaluations.
- **Latency and size:** the architectures are identical to seed 0, so the seed-0 measurements apply. No new benchmark was run.

### 3.1 Seed stability (seed s − seed 0, same model, paired; `figures/data/F25_seed_stability.csv`)
| Model | Seed | OR-CD | OR-HD95 | range MAE | OR-F |
|---|---|---|---|---|---|
| Regression-S | 1 | +0.0004 [−0.0043, +0.0051] | −0.012 [−0.038, +0.009] | +0.006 [−0.006, +0.020] | −0.004 [−0.010, +0.001] |
| Regression-S | 2 | −0.0024 [−0.0063, +0.0008] | **−0.025 [−0.052, −0.004]** | +0.000 [−0.005, +0.009] | +0.001 [−0.004, +0.004] |
| Tiny-S DDIM-1 | 1 | **−0.0033 [−0.0068, −0.0004]** | **−0.013 [−0.029, −0.003]** | **−0.007 [−0.014, −0.000]** | +0.002 [−0.003, +0.006] |
| Tiny-S DDIM-1 | 2 | **−0.0075 [−0.0131, −0.0025]** | **−0.029 [−0.061, −0.006]** | **−0.012 [−0.019, −0.007]** | **+0.006 [+0.002, +0.011]** |
| Tiny-S DDIM-5 | 1 | **−0.0083 [−0.019, −0.001]** | **−0.040 [−0.099, −0.009]** | **−0.018 [−0.034, −0.008]** | +0.009 [−0.002, +0.025] |
| Tiny-S DDIM-5 | 2 | **−0.018 [−0.026, −0.011]** | **−0.051 [−0.088, −0.021]** | **−0.040 [−0.056, −0.027]** | **+0.027 [+0.018, +0.039]** |

- **Regression-S reproduces** across seeds. Its only significant difference is a slightly better HD95 in s2.
- **Tiny-S seed 0 is the weakest of the three Tiny-S seeds.** Seeds 1 and 2 are both better than seed 0, and the gap is larger for DDIM-5.
- **Possible confound in seed 0:** it used the non-capturable optimizer path (BATCH_E1_REPORT §4.2). With s1 and s2 on the same path and close to each other, part of the s0 gap may come from that path, not from the seed. This cannot be separated with these runs. The update rule is the same, and the difference is disclosed, not controlled.
- **Effect on the pooled CIs:** the larger between-seed spread of Tiny-S widens them. That is why OR-CD is significant in seeds 1 and 2 individually but not pooled.

### 3.2 Pooled over seeds 0 + 1 + 2 (two-stage bootstrap: sequences × seeds), Tiny-S DDIM-1 − Regression-S
| Metric | τ\* (primary) | Fixed τ 0.5 |
|---|---|---|
| OR-CD (m) | −0.0054 [−0.0119, +0.0004] (n.s.; not equivalence) | −0.0050 [−0.0112, +0.0005] (n.s.) |
| OR-HD95 (m) | −0.003 [−0.038, +0.033] (n.s.) | −0.008 [−0.041, +0.027] (n.s.) |
| OR-F | **+0.0115 [+0.0060, +0.0197]** | **+0.0105 [+0.0049, +0.0183]** |
| OR-IoU | **+0.0071 [+0.0034, +0.0119]** | **+0.0089 [+0.0052, +0.0138]** |
| range MAE (m) | **−0.051 [−0.081, −0.028]** | **−0.051 [−0.081, −0.028]** |
| UPF | **−0.023 [−0.049, −0.012]** | **−0.026 [−0.057, −0.011]** |

- **Pooled DDIM-5 − Regression-S:** OR-CD +0.0004 [−0.012, +0.013] (n.s.), range MAE **+0.042 [+0.017, +0.067]** (worse), UPF −0.018 [−0.041, −0.001].
- **Conclusion:** DDIM-1 remains the only sampler to use.

## 4. Claim C (CPU, frozen protocol; full detail in `review/CLAIM_C_REPORT.md`, F26)
**Verdict: Supported (3 of 3 seeds; no longer provisional).**
- **BR-MAE:** pooled −0.055 m [−0.091, −0.023], p 0.0005. Tiny-S is better in every seed (−0.050, −0.051, −0.065) and in 8 of 8 sequences in s2.
- **Uncertainty:** ρ 0.429 [0.406, 0.455]; AUSE ratio 0.462 [0.432, 0.496]; 0 invalid frames in every seed.
- **Multiplicity:** the verdict is robust to Holm (3 or 4 tests) and Bonferroni-4.
- **No pooled advantage on OR-CD or OR-HD95.** The OR-CD CI includes 0 (p 0.073). This is not evidence of equivalence.
- **Probably not boundary-specific:** the boundary gain (−9.1 % in s2) is no larger than the full-image range-MAE gain (−10.4 % in s2), as in seeds 0 and 1.

## 5. Ledger and reconciliation
- **Ledger:** session C added at $8.2125. The ledger total, our sessions only, is now **$37.58**. The B requests are recorded at $0.
- **Broker balance:** $100.78 after the E2 quote. If there was no other group spend, it is now ≈ **$102.0**. There is no balance command, so the next quote will confirm this (budget/RECONCILIATION.md).
- **Unexplained group spend:** still $10.40, unchanged.
- **Cleanup:** no sessions are open, and all four E1R/E2 records have ended_at.

## 6. What is not claimed / open items
- **Not claimed:** no test-set result, no convergence claim, and no claim of equivalence on Chamfer or HD95.
- **Guard-timing limitation (§2):** documented but not fixed; changing it needs your approval.
- **No further paid jobs are planned.** Any new paid work needs your approval.

## 7. Reproduce
```
# TPU (paid; already done): E_SEED=2 bash radar_ldm/scripts/run_batch_e.sh  via radar_ldm/scripts/batch_e_local.sh
bash results/claim_c/run_s2.sh                      # CPU Claim C (Tiny-S runs may be launched in parallel: run_s2_tinys_parallel.sh)
bash results/batch_e2_cpu/run_regs_s2_cpu.sh        # CPU cross-check of the Regression-S s2 evaluations
python figures/regenerate_all.py --only F25,F26 --build
```
Session logs: `results/batch_e2/session/` (VM `bd.log`, `bd_mem.csv`, local orchestrator log, bucket listing).
