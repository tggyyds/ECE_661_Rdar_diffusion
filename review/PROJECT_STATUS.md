# PROJECT_STATUS.md

Last update: 2026-11-10 18:45 UTC (C1 and C2 done; J4 complete at 30k; approved C3 short session found no capacity in europe-west4-a or southamerica-west1-a, $0; see GATE_C_REPORT.md addendum B).

## Completed
- Proposal review, master plan, data protocol (obsmask_v1: generated, validated on 42 710 frames, uploaded).
- FoV/elevation audit; Radar-Diffusion audit (NO-GO, related work only); SD2-Radar-Large naming.
- J0 TPU feasibility (europe-west4-a flex, $1.64); batch ≥ 32 rule.
- Dataset (52 GB) uploaded to the bucket (476 s).
- `radar_ldm/`: data loader (duplicate exclusion, test lock, hole-filled AE input), masked geometry losses, AE training with provenance / atomic checkpoints / bucket sync / resume, diffusion schedules + DDPM + DDIM samplers — **13/13 CPU unit tests pass** (vs diffusers).
- Figure infrastructure (`figures/`):
  - F02, F04, F06, F08, F09 (to 30k) and F22 (Tiny-S vs SD2) are final.
  - F15 is preliminary: J0 latency with untrained weights; the never-executed SD2 timing was removed.
- J4 Tiny-S main run complete (30k); C1 SD2-Radar-Large vs Tiny-S evaluation complete (latency pending a valid re-measurement).
- radar_ldm: models.py (params verified), train_ldm.py (diffusion/regression/elev-collapse, CPU-tested), metrics.py, ae_oracle_diag.py.

## Running
- Nothing. No TPU session open: C1 `f35cec2a51733e96` ended 16:15:49 UTC; C2 `cfea935bfbfd51eb` ended 17:37:49 UTC.

## Latest results (validation only; test locked)
- **J4 Tiny-S: complete (30 000 steps).**
  - Pre-registered 15k-vs-30k rule: 15k is 3.5 % worse than 30k (> 2 %), so later runs use 30k.
  - At 30k (512 frames, DDIM-1, τ 0.5): OR-CD 0.2241 m, OR-F 0.738.
  - Controls: zero radar OR-CD 3.14, shuffled radar 1.21.
  - DDIM-5 is still significantly worse than DDIM-1.
- **C1, SD2-Radar-Large vs Tiny-S on identical frames** (F22):
  - SD2 TPU-vs-CPU parity passes.
  - On the 512 frames at τ 0.5, SD2 scores OR-CD 0.221 and OR-F 0.757.
  - Tiny-S DDIM-1 (paired ratios to SD2):

    | Checkpoint | OR-CD ratio | ΔOR-F |
    |---|---|---|
    | 17.6k | 1.04 | −0.025 |
    | 30k | 1.013 [0.968, 1.058] | −0.019 |

  - **Tiny-S meets the pre-registered criterion A** (≤ 1.15× Chamfer, F within 0.05) with 9.1× fewer GMAC and 281× fewer parameters.
  - **Tiny-S is clearly worse on UPF** (0.27 vs 0.15–0.16) and better on OR-IoU.
- **C2 memory fixes verified on TPU:**
  - no memory-guard event;
  - 33 processes constant;
  - validation after the first: < 3 GB transient, ~0 retained.
- **TPU latency: no valid measurement yet.** The C1 benchmark discarded outputs before the XLA sync (SD2 and the Tiny-S decode were never executed). The script is fixed; re-measurement needs approval.
- **J2 AE-v1** (GATE_A_REPORT.md): accepted with a documented deviation (hole-sensitivity criterion failed, 23.6 % > 5 %).

## Next (no paid work without approval)
1. C3 (approved, `run_c3.sh` ready): valid TPU latency and device memory for Tiny-S 30k vs SD2, plus Tiny-S 30k on the 512 frames, the complete split and the controls. Four attempts failed for capacity (18:22 and 18:33 UTC; 22:07 and 22:18 UTC; $0); retry needs a time from you.
3. DDIM bounded diagnostic (evaluation only).
4. CPU work: B0 CFAR, temporal-3 loader, report writing.

## Blockers / risks
- **Flex capacity is uneven:**
  - overnight 9–10 Nov, 16 requests across all 5 zones gave 1 session;
  - daytime 10 Nov, 2 of 2 succeeded in europe-west4-a at 10–11:30 AM ET, then 0 of 4 at about 1:30 PM and 5:10 PM ET (europe-west4-a, southamerica-west1-a);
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
| **Total spent** | **10.19** — available **139.81** (109.81 above the $30 reserve) |

## Proposal coverage (see COURSE_REQUIREMENTS_MATRIX.md)
Data ✅ · AE ✅ trained (acceptance pending) · schedules/q_sample/t-embedding/DDPM/DDIM ✅ code + tests · radar encoder + tiny U-Net + zero-init ✅ code · losses ✅ · EMA ✅ code · diffusion training: code ready, not run · evaluation suite / temporal / ablations: pending.

## Decisions needed from you
1. When to retry the approved C3 session (0 of 4 attempts at about 1:30 PM and 5:10 PM ET; the only daytime successes were at 10–11:30 AM ET).
2. TA message draft (review/TA_MESSAGE_DRAFT.md): send or discard.
