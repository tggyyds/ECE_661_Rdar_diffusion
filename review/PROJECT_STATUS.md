# PROJECT_STATUS.md

Last update: 2026-11-10 (Gate C approved, prepared, NOT executed: no flex capacity in any approved zone; see GATE_C_REPORT.md). Source of truth for priorities: MASTER_PLAN.md. Runs: EXPERIMENT_REGISTRY.csv. Figures: FIGURE_REGISTRY.csv. Money: ../budget/ledger.csv.

## Completed
- Proposal review, master plan, data protocol (obsmask_v1: generated, validated on 42 710 frames, uploaded).
- FoV/elevation audit; Radar-Diffusion audit (NO-GO, related work only); SD2-Radar-Large naming.
- J0 TPU feasibility (europe-west4-a flex, $1.64); batch ≥ 32 rule.
- Dataset (52 GB) uploaded to the bucket (476 s).
- `radar_ldm/`: data loader (duplicate exclusion, test lock, hole-filled AE input), masked geometry losses, AE training with provenance / atomic checkpoints / bucket sync / resume, diffusion schedules + DDPM + DDIM samplers — **13/13 CPU unit tests pass** (vs diffusers).
- Figure infrastructure (`figures/`): F02, F04, F06, F08 final; F15 preliminary (J0 latency, untrained weights).
- radar_ldm: models.py (params verified), train_ldm.py (diffusion/regression/elev-collapse, CPU-tested), metrics.py, ae_oracle_diag.py.

## Running
- Nothing (no TPU session open). Gate C: 5 flex requests (europe-west4-a ×2, us-east5-a, us-east5-b, us-central1-b) and 1 on-demand (europe-west4-a) all failed on capacity; $0.09 total.

## Latest results
- **J4 Tiny-S** (GATE_B_REPORT.md): 15 000/30 000 steps (host-OOM kill, fixed in faefa97).
  - Validation at 15k, DDIM-1: OR-CD 0.232 m, OR-F@0.25 0.729, OR-IoU 0.935, range MAE 0.47 m, UPF 0.27.
  - Zero radar: OR-CD 2.71 m (radar used strongly).
  - DDIM-5 is worse than DDIM-1. Still improving at 15k.
- **J2 AE-v1** (GATE_A_REPORT.md): accepted with a documented deviation (hole-sensitivity criterion failed, 23.6 % > 5 %).

## Next (no paid work without approval)
1. Gate C is ready to launch (commit 55b9352: run_gatec.sh, SD2 assets in the bucket, sha256-verified). Needs approval for another capacity attempt.
2. CPU meanwhile: SD2-Radar-Large TPU adapter (J3), full evaluation suite (per-frame OR metrics, τ selection on val, TEST_LOCK), B0 CFAR, temporal-3 loader + pose warp, zero/shuffle validation in train_ldm.

## Blockers / risks
- Flex capacity: europe-west4-a worked 3/3 before 2026-11-10, then failed twice; all approved zones failed on 2026-11-10; us-east5 on-demand failed 3 times (charged $0.14 and $0.11).
- Cross-region egress for europe sessions: billing UNVERIFIED.

## TPU spend
| | $ |
|---|---|
| Spent before J2 | 1.79 |
| J2 (incl. failed us-east5-b attempt) | 2.04 |
| J4 | 2.39 |
| Gate C attempts (all failed) | 0.09 |
| **Total spent** | **6.30** — available **143.71** |
| Available after J0 | 148.21 |

## Proposal coverage (see COURSE_REQUIREMENTS_MATRIX.md)
Data ✅ · AE ✅ trained (acceptance pending) · schedules/q_sample/t-embedding/DDPM/DDIM ✅ code + tests · radar encoder + tiny U-Net + zero-init ✅ code · losses ✅ · EMA ✅ code · diffusion training: code ready, not run · evaluation suite / temporal / ablations: pending.

## Decisions needed from you
1. Gate C retry: approve another bounded pass of the same four flex zones (optionally one on-demand attempt). See GATE_C_REPORT.md §8.
