# PROJECT_STATUS.md

Last update: 2026-11-11 03:10 UTC (C1, C2 and C3 done. C3 ran on the first request of the approved bounded retry, europe-west4-a flex, $1.485: valid TPU latency/memory, Tiny-S 30k on the complete validation split, DDIM diagnostic. See GATE_C_REPORT.md B5–B6).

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
- **Batch D** (approved 2026-11-11: Regression-S then Tiny-L, seed 0, 30k each; one flex session ≤ 7 h / $9.45): session `f05a2b96977a7f0c`, europe-west4-a flex, quote $9.45, SSH ready 05:20 UTC, launcher `run_batch_d.sh` at `753b623`. Broker deadline 12:21:55 UTC.
- CPU only: in-band (supervised-row) DDIM latent-error diagnostic on the C3 checkpoint → `results/c3_cpu/`.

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
- **C2 memory fixes verified on TPU:**
  - no memory-guard event;
  - 33 processes constant;
  - validation after the first: < 3 GB transient, ~0 retained.
- **J2 AE-v1** (GATE_A_REPORT.md): accepted with a documented deviation (hole-sensitivity criterion failed, 23.6 % > 5 %).

## Next (no paid work without approval)
1. CPU work (free): B0 CFAR baseline, temporal-3 loader, report writing; optionally an in-band (row-masked) x0 MSE recompute for the DDIM diagnostic.
2. Any further paid work (e.g. Tiny-M/L for the remaining criterion-A clause, ablations) needs your approval.

## Blockers / risks
- **Flex capacity is uneven:**
  - overnight 9–10 Nov, 16 requests across all 5 zones gave 1 session;
  - daytime 10 Nov, 2 of 2 succeeded in europe-west4-a at 10–11:30 AM ET, then 0 of 4 at about 1:30 PM and 5:10 PM ET (europe-west4-a, southamerica-west1-a);
  - evening 10 Nov, 8:44 PM ET: europe-west4-a succeeded on the first request (C3);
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
| **Total spent** | **11.68** — available **138.32** (108.32 above the $30 reserve) |

## Proposal coverage (see COURSE_REQUIREMENTS_MATRIX.md)
Data ✅ · AE ✅ trained (acceptance pending) · schedules/q_sample/t-embedding/DDPM/DDIM ✅ code + tests · radar encoder + tiny U-Net + zero-init ✅ code · losses ✅ · EMA ✅ code · diffusion training: code ready, not run · evaluation suite / temporal / ablations: pending.

## Decisions needed from you
1. None open. TA contact declined (draft deleted 2026-11-11). Any paid work beyond the approved Regression-S + Tiny-L batch needs approval.
