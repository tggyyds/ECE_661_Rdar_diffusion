# COMPUTE_BUDGET.md

Status date 2026-11-06. Three kinds of numbers appear below and are always labeled:
**[M] measured** (observed today) · **[C] calculated** (arithmetic / FLOP counter, no accelerator) · **[S] speculative** (estimate to be replaced by the TPU probe).

## 1. Money and limits

| Item | Value | Kind | Source |
|---|---|---|---|
| Group Google credit | $250, split between Gemini API and TPU in $10 steps; split changeable until **2026-12-20 23:59 ET** | [M] | course site `#/docs/groups` (config.js) |
| Current TPU cap | **$150** (implies $100 Gemini) | [M] | `/v1/quote` → `group_cap_usd: 150.0` |
| TPU spent/reserved so far | $0 (quote of $1.35 leaves $148.65) | [M] | `/v1/quote` |
| v6e-1 flex (FLEX_START) | $1.35 /h | [M] | `/v1/quote` |
| v6e-1 on-demand (STANDARD) | $2.70 /h | [M] | `/v1/quote` |
| v6e-4 flex | $5.40 /h, quote admitted (docs say v6e-1 only — contradiction, not tested) | [M] | `/v1/quote` |
| GPU (Nebius) | unavailable: HTTP 503 "Ask a TA" — and course rule for us is TPU only | [M] | `/v1/quote` |
| Concurrent sessions | max 2 open | [M] | course site `#/docs/tpu` |
| Session length | 1–168 h; machine **deleted** at expiry; disk not persistent | [M] | site + CLI source |
| Idle shutdown | 30 min (15 min boot grace); `touch /tmp/ece661-busy` keeps alive | [M] | CLI source |
| Persistent storage | group bucket `gs://ece661-grp-…` (US-EAST5) mounted at `/mnt/group` | [M] | `ece661 --json bucket` |
| Reservation accounting | each start reserves rate × hours against the cap until the session ends | [M] | site; **whether unused reserved hours are refunded on early stop is UNVERIFIED** → always request short sessions (≤ 6 h) |
| Personal caps | not returned by quote | UNVERIFIED |
| Flex preemption / queue delay | unknown | UNVERIFIED |

**Planning cap: $150 → usable $120 for planned work, $30 (20 %) protected buffer.**
At $1.35/h: usable ≈ **89 TPU-h**, buffer ≈ 22 TPU-h.
Option (group decision, not assumed): moving Gemini → TPU up to $250 total would add ≈ 74 TPU-h. Nothing in P0 depends on this.

## 2. Software stack on the TPU VM

**UNVERIFIED.** The CLI, course site and public endpoints do not name the image, PyTorch/XLA vs JAX vs "TorchTPU", or versions. The only stack hint is the HW4 laptop environment (Python 3.12, torch 2.9.0 CPU), which says nothing about the VM.
→ First paid action must be the probe (`review/tools/tpu_probe.py`), which records versions, op support, recompilation, throughput, memory, disk, CPU count, and npz decode rate.

## 3. Calculated model cost ([C], CPU FLOP counter, batch 1; `review/tools/arch_profile_output.json`)

| Component | Params | GMAC |
|---|---|---|
| Radar encoder, standard (16,32,64) | 0.50 M | 4.68 |
| Radar encoder, lite (8,16,32) | 0.31 M | 1.22 |
| Denoiser w32 / w64 / w128 / w192 | 1.61 / 6.36 / 25.3 / 56.9 M | 0.31 / 1.24 / 4.94 / 11.09 per step |
| LiDAR AE (enc+dec) | 2.36 M (enc 1.17 M) | enc 3.36, **dec 6.05** |
| SD2 U-Net (SD2-Radar-Large) at 4×16×64 | 867.6 M | 86.3 per step |
| SD2-Radar-Large radar conditioner | 55.4 M | not counted |

End-to-end GMAC per frame (encoder + N·denoiser + decoder) [C]:

| Model | 1 step | 5 | 10 | 50 | 1000 (DDPM) |
|---|---|---|---|---|---|
| Tiny-S (w32) | 11.0 | 12.3 | 13.9 | 26.4 | 325 |
| Tiny-M (w64) | 12.0 | 16.9 | 23.1 | 72.8 | 1 253 |
| Tiny-L (w128) | 15.7 | 35.4 | 60.1 | 258 | 4 948 |
| SD2-Radar-Large (1 step, + conditioner 2-D convs not counted) | ≥ 97 | — | — | — | — |

Consequence: for Tiny-S at ≤ 5 steps, > 85 % of MACs are in the fixed encoder + decoder. Shrinking the denoiser further buys almost nothing; the lite encoder (−3.5 GMAC) is the next lever (P1 experiment E-LITE).

## 4. Local measurements (not TPU) [M]

| What | Value | Note |
|---|---|---|
| npz decode (page-cached, this workstation) | 85 frames/s (1 worker), 666 (8), 1 037 (16), 1 250 (32) | **Local CPU, not the TPU host.** Indicates ≥ 8 decode workers needed for ≥ 300 frames/s. |
| Dataset size | 52 GB (`range_image_pairs`, zlib npz, ~0.83 MB/frame) | `radar_mask` is all-ones → can be dropped when repacking |

## 5. Per-job estimates

Assumptions [S]: 30 k steps, batch 32 (≈ 32 epochs over 29.5 k train frames); step time 60–200 ms on v6e-1 (Conv3D with 2–16 channels maps poorly onto the 256×256 MXU, so utilization will be low); + 0.3 h per session for data staging (52 GB bucket → local disk) and compilation. **Replace after the probe.**

**Budget formula used after the probe** (replaces the speculative column):
`run_hours = steps × t_step_full / 3600 + t_compile + t_stage + t_eval_periodic`,
where `t_step_full` is the **measured** wall time of one complete training step at batch 32: data loading (overlapped or not, whichever is the bottleneck) + forward + backward + all geometry losses (Tversky, masked Huber, spherical normal, truncated Chamfer) + AdamW + EMA + device sync. Note on the old G1 threshold: 400 ms/step × 30 k steps = 3.33 h per run before overhead, which ≈ $4.5 per run and ≈ $60–70 for the 14 P0 training runs alone — so 400 ms is a *hard ceiling*, not a target; the real gate is the recomputed P0 total ≤ $96.

| ID | Job | Pri | TPU-h [S] (likely / pessimistic 2×) |
|---|---|---|---|
| J0 | Probe: env, ops, recompilation, throughput, latency, decode, data staging test | P0 | 1.5 / 2 |
| J1 | Data repack + upload (local CPU + upload; TPU only for staging test) | P0 | 0 / 0.5 |
| J2 | AE retrain on TPU (20 k steps) + oracle eval val/test | P0 | 2 / 4 |
| J3 | SD2-Radar-Large + v2 inference on val + test (radar/zero/shuffle) + latency/memory | P0 | 2 / 4 |
| J4 | Tiny-S x₀-cosine, seed 0 (main) | P0 | 1.5 / 3 |
| J5 | Tiny-S x₀-cosine, seeds 1, 2 | P0 | 3 / 6 |
| J6 | Regression-S, seeds 0, 1, 2 | P0 | 4 / 8 |
| J7 | Tiny-M x₀-cosine (w64) | P0 | 1.5 / 3 |
| J8 | Tiny-L x₀-cosine (w128) | P0 | 2 / 4 |
| J9 | Tiny-S ε-cosine, ε-linear, x₀-linear | P0 | 4.5 / 9 |
| J10 | Temporal 3-frame causal aligned (Tiny-S) | P0 | 2.5 / 5 |
| J10b | E-ELEVCOLLAPSE: Tiny-S on elevation-averaged radar (FoV audit control) | P0 | 1.5 / 3 |
| J1b | Validity-mask sidecars — **DONE on local CPU** (user decision): 756 s, 106 MB, uploaded to bucket | P0 | 0 (measured) |
| J11 | Eval suite: every P0 model × DDIM {1,2,5,10,50} + DDPM-1000 (full test, batched) + EMA/raw + zero/shuffle + K=8 subset + profiling | P0 | 5 / 10 |
| | **P0 subtotal** | | **30 / 59 h → $41 / $80** |
| J14 | **Lite radar encoder (Tiny-S + enc (8,16,32)) — first P1, judged on measured end-to-end latency + quality** | P1 (1st) | 1.5 / 3 |
| J12 | Temporal 5-frame causal; 3-frame no-alignment | P1 | 5 / 10 |
| J13 | Regression-L (w128) — does Claim C hold at scale? | P1 | 2 / 4 |
| J15 | Loss ablation: latent-only Tiny-S | P1 | 1.5 / 3 |
| J16 | Seeds 1, 2 for Tiny-L | P1 | 4 / 8 |
| | **P1 subtotal** | | **14 / 28 h → $19 / $38** |
| J17 | RadarHD-inspired 2-D U-Net (adapted, our I/O) | P2 | 2 / 4 |
| J18 | Radar-Diffusion released weights, cross-sensor reference on overlap sequences only | P2 | 1.5 / 3 |
| J19 | Temporal 3-frame without frame dropout | P2 | 2.5 / 5 |
| | **P2 subtotal** | | **6 / 12 h → $8 / $16** |
| | **Total planned** | | **50 / 99 h → $68 / $134** |

Budget check: likely case $68 of $120 usable; pessimistic case $134 exceeds usable by $14 → in the pessimistic case P2 is dropped entirely and P1 is cut to J14 (lite encoder) + J12 (5-frame only) → total ≈ $103. **P0 fits even at 2× pessimistic ($80 ≤ $120).** No P0 item is at risk from budget alone; the risk is wall-clock (see EXECUTION_PLAN).

## 5b. J0 attempt log (measured)

| Time (ET, 2026-11-06) | Zone | Outcome | Charged |
|---|---|---|---|
| ~15:20 | us-east5-a (default) | pending → failed: `ZONE_RESOURCE_POOL_EXHAUSTED` | $0 (reservation released) |
| ~15:40 | us-east5-b | pending → failed: same | $0 |
| ~16:40 | us-central1-b | refused immediately (HTTP 409): same | $0 |
| ~17:00 | us-east5 (default zone us-east5-a), **on-demand** (quote $5.40 / 2 h, STANDARD) | refused immediately (HTTP 409): `ZONE_RESOURCE_POOL_EXHAUSTED` | $0 |

Group TPU balance after all attempts: $150.00 of $150 (a $1.35 quote leaves $148.65). No other zone tried (user rule).
Allowed zones per broker: us-east5-a, us-east5-b, us-central1-b, europe-west4-a, southamerica-west1-a.
**Implication:** flex-start v6e-1 capacity is the binding constraint, not money. The 4-week schedule needs a capacity strategy — retry windows, an on-demand quote at $2.70/h, or other zones — and that is a user decision.
J0 bundle ready: `review/tools/` + `obs_mask_io.py` (vendor) + one-sequence data shard sent over SSH (not the bucket) + masks for that sequence.

| 21:05Z | us-east5-b on-demand ($5.40 quote) | accepted, "running" without IP ~3 min, then failed: same | **$0.14** |
| 21:16Z | **europe-west4-a flex** ($2.70 quote) | **ran J0**, 1.22 h, stopped 22:33Z | **$1.64** |

**J0 measured (supersedes the [S] step-time assumptions in §5; details in J0_TPU_FEASIBILITY_REPORT.md):**
- Full training step at bs 32: **0.607 s** (Tiny-S) / 0.624 s (Tiny-L); compile ≈ 6 min per process.
- 30 k-step P0 plan ≈ $105 flex (fails the $96 gate); 15 k steps ≈ $58 flex.
- Spent to date: $1.79; available $148.21.

## 6. Session strategy (protects the budget)
- Short sessions (≤ 6 h) with a job queue file in the bucket; a session exits when its queue is empty (`ece661 compute stop` from inside, or let idle shutdown fire — 30 min of idle costs $0.68 each time, so stop explicitly).
- Two concurrent sessions only when both have queued work ≥ 2 h.
- Checkpoints every 2 k steps + at end to `/mnt/group/runs/<run_id>/`; resume is mandatory for every training script (machine deletion at expiry).
- Data: one-time repack into ~50 sequence shards; each session copies shards to local disk once (staging cost measured by J0). If local disk < 60 GB (UNVERIFIED), stream shards from `/mnt/group` with prefetch.
- Spend log: `budget/ledger.csv` (session id, start, stop, hours, $), reconciled against `ece661 compute list` after every session.

## 7. Fallbacks tied to compute

| Trigger | Action |
|---|---|
| Probe: step time > 2× pessimistic (> 400 ms) | Cut steps to 15 k (check val curve flattening on J4 first), batch 64 if memory allows, drop J16/J17/J19 |
| Probe: Conv3D unsupported / recompiles every step | Fallback encoder: reshape cube to 2-D (fold elevation into channels: 64 ch × 128 range × 128 az) + Conv2D; document as engineering change; or JAX port of encoder only if torch_xla is the problem |
| Data staging > 30 min/session | Keep long-lived sessions (6 h) and pack more jobs per session |
| Spend reaches $90 before week 3 ends | Freeze P1, run only J11 remaining items |
