# EXECUTION_PLAN.md

Window: 2026-11-06 → 2026-12-03 (report deadline per user; **course deadline/page limit UNVERIFIED — check Canvas**).
Hardware rule: training + full evaluation on TPU v6e-1 only; local machine = code, static checks, tiny CPU unit tests.
Job IDs (J0–J19) and costs refer to COMPUTE_BUDGET.md.

## 1. Dependency graph

```
 local code + CPU unit tests ──┐
 data repack + bucket upload ──┼─► J0 probe ─► G1 ──┬─► J2 AE retrain ─► G2 ──┬─► J4 Tiny-S seed0 ─► G3, G5 ─┬─► J5 Tiny-S seeds1,2
                               │                    │                         │                             ├─► J6 Regression-S ×3
                               │                    │                         │                             ├─► J7 Tiny-M, J8 Tiny-L
                               │                    │                         │                             ├─► J9 sched/param ×3
                               │                    │                         │                             └─► J10 temporal 3-frame
                               │                    └─► J3 SD2-Radar-Large/v2 eval (needs only data + old AE) ─► G4
                               │
 all P0 checkpoints ─► J11 eval suite (val selection ─► TEST_LOCK ─► one test pass) ─► figures ─► report
 P1/P2 jobs slot in only after J11 val pass shows budget headroom
```

Jobs that **share a checkpoint** (no retraining): from each trained model → DDIM {1,2,5,10,50}, DDPM-1000, EMA vs raw, zero/shuffle, K=8 diversity, profiling, error-vs-distance, gallery. From E-TEMP3 → inference with dropped frames (dropout robustness), streaming vs recompute timing.
Jobs that **require independent training**: every row of the experiment matrix (seeds, widths, schedules/params, regression, temporal variants, lite encoder, loss ablation, B2).

## 2. Checkpoint strategy
- `/mnt/group/runs/<run_id>/` with `config.yaml`, `git_sha.txt`, `ckpt_{step}.pt` (model, EMA, optimizer, RNG, data-loader position) every 2 k steps and `final.pt`; keep last 2 + final.
- Every training script resumes from the latest checkpoint automatically (machines are deleted at session expiry).
- `run_id = <exp>_<width>_<param>-<sched>_s<seed>`; one config file per run in `configs/`; results JSON written next to the checkpoint and mirrored to `results/` locally after each session.
- The AE checkpoint and latent statistics are versioned (`ae_v1`); every diffusion run records which AE it used.

## 3. Job queue order (TPU)
Session S1 (≈1.5 h, needs your approval): J0 probe (+ staging test of 1 shard).
Session S2a (≈3 h): J2 AE ‖ Session S2b (≈2 h, parallel): J3 SD2-Radar-Large eval (val first; test only after TEST_LOCK — its τ chosen on val now).
Session S3 (≈6 h): J4 Tiny-S s0 → quick val eval (G3/G5) → J6 Regression-S s0 → J8 Tiny-L.
Session S4 (≈6 h, parallel with S3 once G3 passes): J9 ×3 → J7 Tiny-M.
Session S5 (≈6 h): J5 seeds → J6 seeds 1,2.
Session S6 (≈4 h): J10 temporal → P1 queue (J14 lite encoder first, then J12, …) while budget allows.
Session S7 (≈5 h): J11 val pass → TEST_LOCK → test pass → profiling.
Each session: copy shards → run queue → push results → `ece661 compute stop`.

## 4. Four-week schedule with go/no-go

### Week 1 (Thu 11/06 – Wed 11/12): foundations
Local: repo `radar_ldm/`; data loader (port + causal temporal loader); AE/encoder/U-Net/schedules/samplers; CPU unit tests (schedule values, q_sample moments, x₀↔ε conversion round-trip, DDPM/DDIM vs `diffusers` schedulers, shapes, zero-init gives identity at step 0, masked Chamfer = brute force on small sets); metrics port + test on saved old predictions; B0 CFAR on CPU for a few frames; repack shards; upload to bucket.
TPU: S1 probe → S2a AE → S2b SD2-Radar-Large val.
**Go/no-go 11/12**: G1 (probe) and G2 (AE) pass, SD2-Radar-Large val reproduced (G4) or explicitly scheduled for fallback. No-go on G1 → spend ≤ 1 day on Conv2D-fold fallback; if still failing, escalate to the TA (TPU-only rule cannot be relaxed by us).

### Week 2 (Thu 11/13 – Wed 11/19): core runs
J4 first; G3 (radar use) and G5 (sampler sanity) checked within the same session. Then J6 s0, J8, J9, J7.
Figures drafted from real logs: F6, F8 (analytic), F9.
**Go/no-go 11/19**: Tiny-S, Regression-S s0, Tiny-L and the 3 schedule/param runs finished; Tiny-S val Chamfer ≤ 1.5 × SD2-Radar-Large val (else Fallback 1 in REVISED_RESEARCH_PLAN §2); B′ diversity check run on 256 val frames.

### Week 3 (Thu 11/20 – Wed 11/26; Thanksgiving 11/26): seeds, temporal, evaluation
J5, J6 seeds, J10; P1 by priority if spend < $75 at 11/22.
J11 val pass for all models; freeze choices in `TEST_LOCK.json`; one test pass; profiling (latency/memory/components).
Draft all P0 figures (F10–F19, F21) and Tables 1–2.
**Go/no-go 11/26**: all P0 test numbers exist. Any missing P0 cell → week 4 day 1 only for that; P1 that has not started is cancelled.

### Week 4 (Thu 11/27 – Wed 12/03): writing
Report (6 pages, structure in §6), README with hyperparameters + commands (proposal D3), appendix figures, presentation figures. No new training after 11/29 except a failed P0 rerun.
**Final check 12/02**: every figure regenerates from `results/` by one command; every number in the PDF traceable to a JSON.

## 5. Protection rules
- Scaling (Tiny-S/M/L) and Regression-S seeds are P0 and run **before** any temporal variant beyond the single 3-frame run.
- P1 order if budget allows: **J14 (lite encoder) first**, immediately after the P0 scaling runs (J7, J8) → J12 (5-frame + no-align) → J13 (Regression-L) → J15 (loss) → J16 (Tiny-L seeds). P2 only if spend < $90 at 11/26.
- Approval rule (from user, 2026-11-06): each TPU job group needs explicit approval; J0 approved (≤ 2 h, ≈ $3); J2 and later **not** approved yet.
- Ledger reconciled after every session; stop rule: if total spend ≥ $120, only J11 remainder may run.

## 6. Report structure and page budget (6 pages, refs excluded — UNVERIFIED)
1. Introduction & contributions (0.6 p) — three claims, honest framing of 5 Hz deadline.
2. Related work (0.4 p) — RadarHD, Radar-Diffusion, RaLD, R3D, R2LDM with representation/sensor table in text (no cross-protocol numbers), LDM/DDPM/DDIM/Lotus/ControlNet.
3. Method (1.0 p) — Fig. 1.
4. Setup & baselines (0.7 p) — protocol summary, baseline definitions incl. what SD2-Radar-Large is and is not.
5. Accuracy–efficiency results (1.9 p) — Fig. 2 (Pareto + params), Fig. 3 (steps), Fig. 4 (latency decomposition + efficiency), Table 1.
6. Ablations, temporal, limitations, conclusion (1.4 p) — Fig. 5 (gallery), Fig. 6 (radar ablation + distance + Claim C panel), Fig. 7 (temporal), Table 2; limitations: oracle poses, no motion compensation, 7.6 m range, TPU-only latency, single seed where applicable.
