# GATE_C_REPORT.md — Gate C (J4-resume 15k→30k + J3 SD2-Radar-Large validation)

Date 2026-11-10. **Status: NOT EXECUTED — no TPU capacity in any approved zone (5 flex + 1 approved on-demand attempt).** No training or evaluation ran, so this report has no new results. Sections that need TPU output are marked *pending* and keep their planned content, so the report can be completed unchanged once a session runs.

## 1. TPU capacity attempts and spend [M]
All requests were TPU v6e-1 **flex** ($1.35/h), 4 h, quote $5.40. No on-demand request was made, and no zone outside the approved list was tried.

| # | UTC request | Zone | Session id | Outcome | Running h | Cost |
|---|---|---|---|---|---|---|
| 0 (original Gate C) | 00:15:38 | europe-west4-a | eb552157c2eb5087 | ZONE_RESOURCE_POOL_EXHAUSTED after ~11 min wait | 0 | $0.00 |
| 1/4 (retry approval) | 00:35:02 | europe-west4-a | 894f2bc368e9b1b6 | ZONE_RESOURCE_POOL_EXHAUSTED after ~11 min | 0 | $0.00 |
| 2/4 | 00:46:04 | us-east5-a | 72942a069705c2ad | INTERNAL_ERROR (Google, code 8330875173807841611) after ~10 min | 0 | $0.00 |
| 3/4 | 00:56:42 | us-east5-b | 7dcc50c5dbb5ad68 | ZONE_RESOURCE_POOL_EXHAUSTED after ~10 min | 0 | $0.00 |
| 4/4 | 01:08:03 | us-central1-b | 4f2e1472c304db18 | refused immediately (409 ZONE_RESOURCE_POOL_EXHAUSTED) | 0 | $0.00 |
| On-demand (separate approval; quote $10.80 = $2.70/h × 4 h) | 01:50:52 | europe-west4-a | 92f456e2c10cf523 | state `created`, then ZONE_RESOURCE_POOL_EXHAUSTED at ~01:52 (no VM, no SSH); stopped, ended 01:52:49 | 0.03 | **$0.09** |

- **Gate C spend: $0.09** (on-demand attempt only; all flex attempts $0). Total project spend **$6.30**. Broker balance: **$143.71** of $150 (quote at 01:53 UTC). Before the on-demand request I confirmed that no earlier record was non-terminal and that the balance was $143.79. No automatic retries, no other zones.
- **Single-reservation rule — one brief overlap (disclosed).** For attempt 2, `compute stop` replied "already closed", but the broker recorded `ended_at` = 00:56:49, 7 s *after* request 3 was submitted (00:56:42). For those 7 s the broker counted two reservations: the quote showed $133.00 left, and later $138.19 with one reservation held. Both requests were already failed or pending and never running, nothing was charged, and the balance went back to $143.79. From attempt 3 on, I waited until the broker recorded `ended_at` before the next request.
- Attempt 4's broker record still shows `ended_at = None` after an explicit `compute stop`. Google refused it at creation, its state is `failed`, and the full balance is available, so it holds no reservation.
- Capacity history: before tonight, europe-west4-a flex had succeeded 3/3 times (J0, J2, J4). Tonight it failed twice, along with every other approved zone.

## 2. Preparation completed on CPU (ready to launch unchanged), commit `55b9352`
| Item | Status |
|---|---|
| Resume fidelity | Model, optimizer, EMA and step restored. The LR schedule is a pure function of step and max_steps, which are unchanged. RNG state is now saved in checkpoints, but the 15k checkpoint predates this, so this resume will be **non-bitwise** (data order and noise draws differ). Original `run_meta.json`/`early_checks.json` are preserved; resume writes `*_resume15000.json`. |
| Memory-fix verification instrumentation | Trainer logs host available RAM, process count, parent and worker RSS, TPU memory used/peak, compile count and s/step every 100 steps. Guards: stop with checkpoint if RAM < 20 GB, or if it falls 30 GB below the level measured at resume + 1000 steps. Independent `mem_monitor.py` samples every 30 s to the bucket. |
| Validation controls | ddim1, ddim5, ddim1_zero_radar, **ddim1_shuffle_radar** (donor from another validation sequence, fixed seed 0), all with matched initial noise (seed 1234). |
| J3 assets | SD2-Radar-Large checkpoint (3.45 GiB) in the bucket. CRC32C verified against local, sha256 manifest `results/sd2_radar_large/SHA256SUMS_ALL`, re-checked on the VM before use. Minimal code copy is CPU-parity-exact (max abs diff 0.0) vs the original repo. diffusers 0.32.2 pinned as in the parity environment. Weights read-only. |
| Evaluation | Chunked metric computation (bounded host RAM); τ sweep 0.30–0.70 step 0.05; per-frame CSVs; galleries. CPU smoke test passed for SD2 (correct/zero/shuffle) and Tiny-S (DDIM-1/5). |
| Latency | `bench_latency.py`: batch-1 end-to-end + component timing (median, p95, compile excluded), batch-32 throughput, device memory. CPU smoke test passed. |
| Calculated GMAC (CPU FlopCounter, batch 1) [M] | Tiny-S: encoder 4.68 + 0.314/denoiser step + AE decoder 6.05 → **11.05 (DDIM-1), 12.31 (DDIM-5)**. SD2-Radar-Large: conditioner 8.74 + UNet 86.27 + old AE decoder 6.05 → **101.07**. File: `results/gmac_calculated.json`. |
| Orchestration | `run_gatec.sh`: J3 runs only if J4 ends within 3 h. Every J3 step is time-boxed to a hard compute deadline at start + 3 h 40 min. The test split is never staged. |
| Tests | 14/14 unit tests pass; CPU fresh→resume train test passes (final validation reused, resume metadata separate). |

## 3. Host-memory fix validation — *pending* (needs the TPU run)
## 4. Tiny-S 30k learning curve — *pending*. Current data: 15k (GATE_B_REPORT.md §4–7, F09).
## 5. 15k vs 30k decision — *pending*
Pre-registered rule, unchanged: if DDIM-1 OR-Chamfer at 30k is within 2 % of 15k (0.232 m), later runs use 15k; otherwise 30k. Until it is decided, later runs default to 15k at matched steps.
## 6. DDIM-1 vs DDIM-5 — *pending*. At 15k DDIM-5 is worse (OR-CD 0.251 vs 0.232 m). Sampler math checks that need no new data are done (unit tests vs diffusers; trailing spacing; matched noise).
## 7. SD2-Radar-Large validation — *pending* (J3 not run). No old-protocol numbers are used.

## 8. Budget and recommendation
- Available **$143.71**; reserve $30 → **$113.71 plannable**. The P0 estimate (GATE_B_REPORT §12, ≈ $32–58) is unchanged.
- **Schedule risk:** about 1 h of capacity waiting tonight with no session. Each failed flex attempt costs $0 but ~10 min.
- **Request (needs your approval):** retry Gate C at a different time of day. On 2026-11-10 between 00:15 and 01:53 UTC, every approved zone and pricing mode failed on Google-side capacity. Failed flex attempts cost $0; a failed on-demand attempt costs ≈ $0.04–0.14. All Gate C code is ready and needs no further CPU work.
