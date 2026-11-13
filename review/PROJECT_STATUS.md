# PROJECT_STATUS.md

Last update: 2026-11-13 19:10 UTC (E1 recovery approved: guard-timing change implemented and CPU-tested; pass 1 (europe-west4-a, southamerica-west1-a) no capacity, $0; pass 2 scheduled 2026-11-14 15:00 UTC. Claim C seed 0 (CPU, frozen protocol): Supported, provisional 1/3 seeds).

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
- E1 recovery orchestrator (detached, local) sleeps until 2026-11-14 15:00 UTC, then pass 2: europe-west4-a, then southamerica-west1-a once each; then stops. No TPU reservation open now.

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
- **Claim C, seed 0 (CPU, frozen protocol; review/CLAIM_C_REPORT.md, F26): Supported — PROVISIONAL (1 of 3 seeds).** BR-MAE Tiny-S DDIM-1 − Regression-S −0.050 m [−0.089, −0.017] (≈ the general range-MAE gain, so probably not boundary-specific); uncertainty ρ 0.427, AUSE ratio 0.463 (7-draw diagnostic 0.417 / 0.474); OR-CD / OR-HD95 n.s. (not equivalence). Robust to Holm / Bonferroni.
- **Batch D2 (F24, validation, 1 seed each; BATCH_D_REPORT §7):**
  - **Regression-S vs Tiny-S: no significant difference on Chamfer or HD95 (not evidence of equivalence; no equivalence margin defined).** Held-out OR-CD 0.2334 vs 0.2309, diff +0.0025 [−0.0009, +0.0048]; HD95 diff +0.001 [−0.036, +0.027]. **No diffusion advantage on Chamfer/HD95 at seed 0; no diffusion benefit is claimed. Claim C is still undecided** (its boundary-region and uncertainty arms and seeds 1–2 are pending). Tiny-S DDIM-1 is slightly better on OR-F (+0.008), range MAE (−8 %) and UPF.
  - **Tiny-L DDIM-1 improves on Tiny-S by 9.1 % OR-CD** (ratio 0.909 [0.898, 0.920]; pre-registered < 10 % → diminishing returns, marginal) and beats SD2-Radar-Large (OR-CD ratio 0.928 [0.900, 0.953], ΔF +0.012).
  - Same TPU batch-1 latency as Tiny-S (14.7 vs 14.9 ms), but 27.0 M params (34× fewer than SD2, which misses Criterion A's ≥ 100×), 15.7 GMAC, 1.63 GB.
  - Recompile fix (`--opt_device_scalars`) confirmed on TPU: no mid-run compile, no guard event in either run.
- **C2 memory fixes verified on TPU:**
  - no memory-guard event;
  - 33 processes constant;
  - validation after the first: < 3 GB transient, ~0 retained.
- **J2 AE-v1** (GATE_A_REPORT.md): accepted with a documented deviation (hole-sensitivity criterion failed, 23.6 % > 5 %).

## Next (no paid work without approval)
1. Batch E1 ended with a guard stop (Regression-S s1 at step 1100; checkpoint kept). Next paid step needs your approval (BATCH_E1_REPORT §3). E2 (seed 2) prepared, not authorized.
2. CPU (free): F25 multi-seed analysis ready; Claim C boundary/uncertainty evaluation ready (`claim_c_cpu.py`), waiting for addendum approval.
3. CPU work (free): temporal-3 loader, report writing. (B0 CFAR done 2026-11-13: held-out OR-CD 0.694, OR-F 0.306; review/B0_REPORT.md.)

## Blockers / risks
- **Flex capacity is uneven:**
  - overnight 9–10 Nov, 16 requests across all 5 zones gave 1 session;
  - daytime 10 Nov, 2 of 2 succeeded in europe-west4-a at 10–11:30 AM ET, then 0 of 4 at about 1:30 PM and 5:10 PM ET (europe-west4-a, southamerica-west1-a);
  - evening 10 Nov, 8:44 PM ET: europe-west4-a succeeded on the first request (C3);
  - 11 Nov, 12:11 AM ET: europe-west4-a succeeded on the first request (Batch D);
  - 11 Nov 1:14 PM ET to 11:41 PM ET: 0 of 19 (4 zones plus us-central1-b; Batch D2);
  - 12 Nov 10:56 AM ET: europe-west4-a succeeded on the first request (Batch D2);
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
| Batch D2 (Regression-S 6.3k → 30k, Tiny-L 30k, evaluations; 19 failed requests $0) | 7.90 |
| Batch E1 (Regression-S s1 to 1.1k, guard stop) | 0.61 |
| **Total spent (our sessions)** | **21.40**. Group balance per broker is lower: ≈ $121.1 left before the next request (≈ $7.47 of group spend in windows without our sessions, probably other group members; see budget/RECONCILIATION.md) |

## Proposal coverage (see COURSE_REQUIREMENTS_MATRIX.md)
Data ✅ · AE ✅ trained (acceptance pending) · schedules/q_sample/t-embedding/DDPM/DDIM ✅ code + tests · radar encoder + tiny U-Net + zero-init ✅ code · losses ✅ · EMA ✅ code · diffusion training: code ready, not run · evaluation suite / temporal / ablations: pending.

## Decisions needed from you
1. Batch E1 follow-up: resume Regression-S s1 from step 1100 then Tiny-S s1 (recommended), with or without a guard-timing amendment, or stop the seed series (BATCH_E1_REPORT §3).
2. Approve or amend `review/CLAIM_C_PROTOCOL_ADDENDUM.md` (boundary-region error and uncertainty-arm definitions; needed for the pre-registered Claim C verdict). Nothing on those arms is computed until you approve.
3. After E1 completes: whether to run E2 (seed 2). TA contact declined.
