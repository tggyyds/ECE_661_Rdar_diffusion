# PROJECT_STATUS.md

Last update: 2026-11-12 04:45 UTC (Batch D2 not run: 19 flex requests over europe-west4-a, us-east5-a, us-east5-b, southamerica-west1-a and us-central1-b, all capacity failures, $0. See BATCH_D_REPORT.md §6–6.1).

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
- Nothing. No TPU reservation open: the last Batch D2 request `6d1acf85e48b297d` failed for capacity, `ended_at` 2026-11-12 04:40:50 UTC. (The us-central1-b 409 record `9fc64318768b9ef7` never received an `ended_at`; treated as closed by your decision.)

## Latest results (validation only; test locked)
- **J4 Tiny-S: complete (30 000 steps).**
  - Pre-registered 15k-vs-30k rule: 15k is 3.5 % worse than 30k (> 2 %), so later runs use 30k.
  - At 30k (512 frames, DDIM-1, τ 0.5): OR-CD 0.2241 m, OR-F 0.738.
  - Controls: zero radar OR-CD 3.14, shuffled radar 1.21.
  - DDIM-5 is still significantly worse than DDIM-1.
- **Tiny-S 30k vs SD2-Radar-Large on identical validation frames** (F22; SD2 from C1, Tiny-S 30k from C3):
  - On the 4664 held-out frames at τ\* = 0.70, Tiny-S DDIM-1 has an OR-CD ratio of **1.022 [0.985, 1.055]** and ΔOR-F of **−0.019 [−0.035, −0.005]**.
  - **Criterion A (Tiny-S vs SD2 part) is met**, with both CIs inside the margins, 9.1× fewer GMAC and 281× fewer parameters. The Tiny-L clause is untested.
  - DDIM-5 meets it on the point estimate only (ΔF −0.045, CI to −0.065).
  - **Tiny-S is clearly worse on UPF** (0.27 vs 0.15) and on range MAE (×1.07); it is better on OR-IoU and OR-HD95.
- **TPU latency (valid, C3; fp32, batch 1, end to end):**
  - Tiny-S DDIM-1 **14.9 ms** vs SD2-Radar-Large **58.6 ms** (3.9×); batch-32 per frame 2.05 vs 7.65 ms (3.7×).
  - Peak device memory 0.92 GB vs ≤ 5.86 GB (an upper bound for SD2, measured in the same process).
  - Each extra DDIM step adds ≈ 8.5 ms.
- **DDIM diagnostic (F23):** more steps make geometry monotonically worse (DDIM-10: OR-CD +0.020 m, ΔF −0.040), and η 1 does not help. Use DDIM-1.
  - CPU follow-up: on the 6 supervised latent rows, the x0 error rises with every step (0.546 → 0.743 at DDIM-5); the earlier falling all-row error came from unsupervised rows.
- **Batch D (Regression-S, partial, 6.3k of 30k steps):** stopped by the memory guard.
  - At matched early steps Regression-S is ahead of Tiny-S DDIM-1 (5k: OR-CD 0.243 vs 0.288) with worse UPF.
  - **No conclusion about diffusion vs regression at 30k; no diffusion benefit is claimed.** Tiny-L not run.
- **Step-6300 recompile (CPU investigation, free):** caused by AdamW's per-step Python scalars (torch_xla scalar sharing / constant 1.0) at Adam steps 6212, 12779 and 16628. Fixed by `train_ldm.py --opt_device_scalars` (capturable AdamW, device-tensor lr; same update rule), CPU-verified.
- **Batch D2 (resume Regression-S 6300 → 30k, then Tiny-L): not run.** All 19 flex requests (11 Nov 18:14 UTC to 12 Nov 04:41 UTC; europe-west4-a, us-east5-a, us-east5-b, southamerica-west1-a, plus one immediate 409 in us-central1-b) failed with ZONE_RESOURCE_POOL_EXHAUSTED; $0.
- **C2 memory fixes verified on TPU:**
  - no memory-guard event;
  - 33 processes constant;
  - validation after the first: < 3 GB transient, ~0 retained.
- **J2 AE-v1** (GATE_A_REPORT.md): accepted with a documented deviation (hole-sensitivity criterion failed, 23.6 % > 5 %).

## Next (no paid work without approval)
1. Batch D2 is ready to launch unchanged (archive at 92682e7, `run_batch_d2.sh`); a new capacity attempt needs your approval (BATCH_D_REPORT §6.1).
2. CPU work (free): B0 CFAR baseline, temporal-3 loader, report writing.

## Blockers / risks
- **Flex capacity is uneven:**
  - overnight 9–10 Nov, 16 requests across all 5 zones gave 1 session;
  - daytime 10 Nov, 2 of 2 succeeded in europe-west4-a at 10–11:30 AM ET, then 0 of 4 at about 1:30 PM and 5:10 PM ET (europe-west4-a, southamerica-west1-a);
  - evening 10 Nov, 8:44 PM ET: europe-west4-a succeeded on the first request (C3);
  - 11 Nov, 12:11 AM ET: europe-west4-a succeeded on the first request (Batch D);
  - 11 Nov 1:14 PM ET to 11:41 PM ET: 0 of 19 (4 zones plus us-central1-b; Batch D2);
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
| **Total spent** | **12.89** — available **137.11** (107.11 above the $30 reserve) |

## Proposal coverage (see COURSE_REQUIREMENTS_MATRIX.md)
Data ✅ · AE ✅ trained (acceptance pending) · schedules/q_sample/t-embedding/DDPM/DDIM ✅ code + tests · radar encoder + tiny U-Net + zero-init ✅ code · losses ✅ · EMA ✅ code · diffusion training: code ready, not run · evaluation suite / temporal / ablations: pending.

## Decisions needed from you
1. Batch D2 capacity: both bounded retries (2 zones, then 4–5 zones) are exhausted (19 requests, 0 sessions), so nothing more will be requested without your approval. TA contact declined (draft deleted 2026-11-11).
