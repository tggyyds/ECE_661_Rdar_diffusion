# PROJECT_STATUS.md

Last update: 2026-11-09 (J4 partial at 15k; Gate B report written; Gate C request pending). Source of truth for priorities: MASTER_PLAN.md. Runs: EXPERIMENT_REGISTRY.csv. Figures: FIGURE_REGISTRY.csv. Money: ../budget/ledger.csv.

## Completed
- Proposal review, master plan, data protocol (obsmask_v1: generated, validated on 42 710 frames, uploaded).
- FoV/elevation audit; Radar-Diffusion audit (NO-GO, related work only); SD2-Radar-Large naming.
- J0 TPU feasibility (europe-west4-a flex, $1.64); batch ≥ 32 rule.
- Dataset (52 GB) uploaded to the bucket (476 s).
- `radar_ldm/`: data loader (duplicate exclusion, test lock, hole-filled AE input), masked geometry losses, AE training with provenance / atomic checkpoints / bucket sync / resume, diffusion schedules + DDPM + DDIM samplers — **13/13 CPU unit tests pass** (vs diffusers).
- Figure infrastructure (`figures/`): F02, F04, F06, F08 final; F15 preliminary (J0 latency, untrained weights).
- radar_ldm: models.py (params verified), train_ldm.py (diffusion/regression/elev-collapse, CPU-tested), metrics.py, ae_oracle_diag.py.

## Running
- Nothing (no TPU session open).

## Latest result — J2 (GATE_A_REPORT.md)
- AE-v1: validation OR-IoU 0.9991, range MAE 0.0786 m (G2 pass); subset OR-CD 0.045 m, OR-F@0.25 0.987.
- 52 % of raw AE occupancy falls outside the LiDAR band (removed by the static crop at inference).
- Latent criterion "hole sensitivity < 5 %" failed (23.6 %) → acceptance decision needed.
- New engineering facts: strided-conv input-gradient SIGSEGV (exact workaround in xla_compat.py); bf16 autocast diverged → fp32.

## Next (no paid work without approval)
1. Await Gate A decisions (AE-v1 acceptance; J4 approval).
2. CPU meanwhile: SD2-Radar-Large TPU adapter (J3), full evaluation suite (per-frame OR metrics, τ selection on val, TEST_LOCK), B0 CFAR, temporal-3 loader + pose warp, zero/shuffle validation in train_ldm.

## Blockers / risks
- Flex capacity: only europe-west4-a has worked (twice); us-east5 on-demand failed 3 times (charged $0.14 and $0.11).
- Cross-region egress for europe sessions: billing UNVERIFIED.

## TPU spend
| | $ |
|---|---|
| Spent before J2 | 1.79 |
| J2 (incl. failed us-east5-b attempt) | 2.04 |
| J4 | 2.39 |
| **Total spent** | **6.21** — available **143.79** |
| Available after J0 | 148.21 |

## Proposal coverage (see COURSE_REQUIREMENTS_MATRIX.md)
Data ✅ · AE ✅ trained (acceptance pending) · schedules/q_sample/t-embedding/DDPM/DDIM ✅ code + tests · radar encoder + tiny U-Net + zero-init ✅ code · losses ✅ · EMA ✅ code · diffusion training: code ready, not run · evaluation suite / temporal / ablations: pending.

## Decisions needed from you
1. Gate C: approve one europe-west4-a flex session ≤ 4 h / ≤ $5.40 for J4-resume (15k→30k) + J3 (SD2-Radar-Large validation eval). See GATE_B_REPORT.md.
