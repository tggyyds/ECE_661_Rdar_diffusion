# PROJECT_STATUS.md

Last update: 2026-11-07 (J2 running). Source of truth for priorities: MASTER_PLAN.md. Runs: EXPERIMENT_REGISTRY.csv. Figures: FIGURE_REGISTRY.csv. Money: ../budget/ledger.csv.

## Completed
- Proposal review, master plan, data protocol (obsmask_v1: generated, validated on 42 710 frames, uploaded).
- FoV/elevation audit; Radar-Diffusion audit (NO-GO, related work only); SD2-Radar-Large naming.
- J0 TPU feasibility (europe-west4-a flex, $1.64); batch ≥ 32 rule.
- Dataset (52 GB) uploaded to the bucket (476 s).
- `radar_ldm/`: data loader (duplicate exclusion, test lock, hole-filled AE input), masked geometry losses, AE training with provenance / atomic checkpoints / bucket sync / resume, diffusion schedules + DDPM + DDIM samplers — **13/13 CPU unit tests pass** (vs diffusers).
- Figure infrastructure (`figures/`): F02, F04, F08 final; F15 preliminary (J0 latency, untrained weights).

## Running
- **J2 AE-v1** — `j2_ae_v1_s0`, session `42728da5a85004cb`, europe-west4-a flex (quote $4.05, 3 h reserved, watchdog hard stop 23:42:42Z). Cap: 20 k steps or 1.9 h of training.

## Next (no paid work without approval)
1. J2 → Gate A report (AE quality on V, latent re-check per DATA_PROTOCOL §7, cost).
2. CPU: Tiny-S/Regression-S model + diffusion training script + evaluation suite + B0 CFAR + temporal loader.
3. Gate A request: J3 (SD2-Radar-Large eval) + J4 (Tiny-S 30 k with val curve).

## Blockers / risks
- Flex capacity: only europe-west4-a has worked (twice); us-east5 on-demand failed 3 times (charged $0.14 and $0.11).
- Cross-region egress for europe sessions: billing UNVERIFIED.

## TPU spend
| | $ |
|---|---|
| Spent before J2 | 1.79 |
| J2 attempts so far | 0.11 (us-east5-b on-demand failure) + J2 running |
| Available after J0 | 148.21 |

## Proposal coverage (see COURSE_REQUIREMENTS_MATRIX.md)
Data ✅ · AE ⏳ (J2) · schedules/q_sample/embeddings/samplers ✅ code + tests · radar encoder / tiny U-Net: prototype · losses ✅ code · EMA: pending · training / eval / temporal / ablations: pending.

## Decisions needed from you
None right now (J2 is within its approved limits). The Gate A request will follow J2.
