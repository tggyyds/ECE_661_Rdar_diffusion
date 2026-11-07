# J0_TPU_FEASIBILITY_REPORT.md

Date 2026-11-06. Scope: J0 feasibility probe only. No AE, diffusion or baseline training was run.
Raw results: `review/j0_results/` (local copy) and `gs://<group-bucket>/probe/j0_20261106_212355/` (bucket copy).
Labels: **[M]** measured on the TPU in this session · **[C]** calculated · **[S]** estimate.

## 1. Capacity recovery and cost

| # | Zone / mode | Quote | Outcome | Cost [M] |
|---|---|---|---|---|
| — | us-east5-a flex (earlier today) | $2.70 | failed `ZONE_RESOURCE_POOL_EXHAUSTED` | $0 |
| — | us-east5-b flex (earlier) | $2.70 | failed, same | $0 |
| — | us-central1-b flex (earlier) | $2.70 | HTTP 409, same | $0 |
| 1 | us-east5-a on-demand | $5.40 | HTTP 409, same (tried before this sequence; not retried) | $0 |
| 2 | us-east5-b on-demand | $5.40 | accepted → "running" with no IP for ~3 min → failed `ZONE_RESOURCE_POOL_EXHAUSTED` | **$0.14** |
| 3 | **europe-west4-a flex** | $2.70 | **running at 21:19:58Z** (SSH ready ≈ 3 min after request) | **$1.64** (1.22 h, ended 22:33:48Z) |
| 4 | southamerica-west1-a flex | $2.70 | not needed | — |

**Total TPU spend: $1.79.** Group TPU balance: $148.21 of $150 [M, broker quote].
Safeguards that were in place:
- a local watchdog with a hard stop at creation + 105 min (not triggered)
- a 95-min `timeout` on the probe
- an explicit `compute stop` right after the last measurement
- all results written to the bucket before shutdown

**Cost not in the quote:** GCS cross-region traffic (bucket in us-east5 ↔ VM in europe-west4) for ≈ 0.3 GB, and the 381 MB SSH upload. Ingress is free. Egress pricing for the course project is **UNVERIFIED** [S: < $0.05 for this session].

## 2. Runtime and software [M]

| Item | Value |
|---|---|
| Machine | `ct6e-standard-1t` (GCE VM with an attached TPU), 1 × TPU v6e chip (`/dev/vfio/0`), AMD EPYC 9B14, 44 vCPU, 172 GB RAM, 97 GB boot disk |
| Image | **bare Ubuntu 22.04, Python 3.10.12; no PyTorch/JAX preinstalled** |
| Installed by us (venv, ~1.5 min) | torch **2.9.0+cpu**, torch_xla **2.9.0**, libtpu **0.0.21**, numpy 2.2.6, scipy 1.15.3, diffusers 0.41.0 (`pip_freeze.txt`) |
| Required workaround | torch_xla expects TPU-VM metadata (`tpu-env`), which this GCE-attached TPU lacks. Fix: `TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v6e-1 TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_WORKER_ID=0 PJRT_DEVICE=TPU` (`tpu_env.sh`); `TPU_WORKER_HOSTNAMES=localhost` silences a libtpu warning |
| Device | `xla:0`, HBM limit **33.55 GB**; `xm.get_memory_info` reports `peak_bytes_used` |
| Bucket | gcsfuse at `/mnt/group`, appeared ≈ 1 min after boot; **`chmod` not permitted**, so use `shutil.copyfile`, not `copy` |
| JAX | not installed (not needed) |

## 3. Operator compatibility [M]

| Operation | Status |
|---|---|
| Conv3D fwd+bwd bf16 (2→16 ch, stride 2, on 2×128×32×128), range-collapse Conv3D (16,1,1) | ✅ |
| Conv2D, GroupNorm, SiLU, nearest upsample | ✅ |
| SDPA attention fwd+bwd | ✅ |
| AdamW + grad-clip, EMA via `torch._foreach_lerp_` | ✅ |
| Masked geometry losses (BCE, Tversky, masked Huber, spherical normals, **fixed-size top-k + cdist truncated Chamfer**) fwd+bwd | ✅ (isolated test recompiled on repeat because it creates new leaf tensors; **0 recompiles inside the real training loop**, see §5) |
| 5-D `grid_sample` fwd+bwd (temporal pose warp) | ✅ (no recompile on repeat) |
| Dynamic boolean-mask indexing | runs (1 compile); not used in our code |
| Recompilation | t as a tensor value: 0 new compiles; batch-size change: recompile (expected) |
| **Training graph at batch 8** | ❌ **SIGSEGV STACK OVERFLOW in native code, reproducible (2/2 runs, fresh process)**. Batch 32 and 64 are fine; batch-1 inference graphs are fine. Root cause not investigated. Rule: train at batch ≥ 32 only |
| SD2 U-Net (diffusers 0.41, random weights) batch-1 inference | ✅ |

## 4. DataLoader and obsmask_v1 [M]
- Loader returns radar `[B,2,128,32,128]`, lidar, lidar_mask and valid `[B,1,128,512]`, transferred to the device via `MpDeviceLoader`.
- On-device check: **0** occupied pixels outside V; valid fraction 0.200 vs occupied 0.185 (indoor shard); masked vs unmasked BCE differ (1.384 vs 1.394), so the masks reach the loss.
- Host cost incl. mask decode: 17.8 ms/frame/worker.
- Throughput, 320-file shard:

| Source | 4 workers | 8 workers | 16 workers |
|---|---|---|---|
| Local disk | 207 fps | 411 fps | 2 321 fps (page-cache-inflated) |
| Bucket, cross-region (us-east5 → europe-west4), first read | — | 154 fps | 2 389 fps (cached, not meaningful) |

- **Bucket write, cross-region, 128 small files: 1.0 MB/s.** The checkpoint write (1 file, 34 MB) ran at ≈ 10 MB/s.
- Training consumes ≈ 53 samples/s (§5), so 8 local-disk workers are sufficient.

## 5. Compilation, step time, memory [M] (full training step = data loading + AE-encode (no-grad) + radar encoder + denoiser + AE-decode + all masked geometry losses + latent loss + AdamW + clip + EMA + sync)

| Config | Compile (3 warm-up steps) | Device-only s/step | **End-to-end s/step** | Samples/s (e2e) | Recompiles in timed steps | Peak HBM |
|---|---|---|---|---|---|---|
| Tiny-S w32, bs 32 | 362 s (10 graphs) | 0.532 | **0.607** | 52.7 | 0 | 2.54 GB |
| Tiny-L w128, bs 32 | 372 s (8) | 0.549 | **0.624** | 51.3 | 0 | 3.99 GB |
| Tiny-S w32, bs 64 | 318 s (10) | 0.949 | **1.200** | 53.3 | 0 | 4.91 GB |

Breakdown (Tiny-S, bs 32, synthetic device batch):
- encoder + denoiser + latent loss + AdamW: **0.171 s**
- AE decode + geometry losses: **0.205 s**
- remainder of the full step (AE encode, EMA, larger fused graph): ≈ 0.16 s

**Width does not matter** (w32 ≈ w128). The step is dominated by fixed 3-D/full-resolution work, consistent with the calculated GMAC (encoder 4.7, AE encode 3.4, decode 6.1). Compilation of ≈ 6 min per fresh process is a real cost.

## 6. Checkpoint save / resume [M] (Tiny-S, bs 32; model + EMA + AdamW state + RNG)
- Save to bucket (cross-region): **3.4 s**, 34.1 MB. Load from bucket: **22.0 s**.
- Local save 0.11 s / load 0.04 s.
- Resume into fresh modules: **max |Δparam| = 0, max |ΔAdam exp_avg| = 0**; the resumed training step has a finite loss.
- Batch 8 cannot be used for this test (see §3).

## 7. Inference latency, batch 1, bf16 [M] (sampler as implemented: one compiled denoiser graph, `mark_step` per step; median ms; 0 recompiles)

| | Radar enc | Denoiser call | AE decoder | 1 step | 2 | 5 | 10 | 50 |
|---|---|---|---|---|---|---|---|---|
| Tiny-S w32 | 2.2 | 8.2 | 3.0 | **11.7** | 20.1 | 45.3 | 87.0 | 417.6 |
| Tiny-M w64 | 2.2 | 8.5 | 3.1 | 12.0 | 20.7 | 46.5 | 89.0 | 429.2 |
| Tiny-L w128 | 2.3 | 8.6 | 3.1 | 12.1 | 20.8 | 46.7 | 89.8 | 432.4 |
| SD2 U-Net only (SD2-Radar-Large core, random weights) | — | **37.6** | — | — | — | — | — | — |

- Per-step cost (~8.3 ms) is nearly width-independent at batch 1, i.e. dominated by per-step dispatch.
- **DDIM-50 (≈ 420 ms) misses the 200 ms radar period; ≤ 10 steps meets it.**
- Accuracy is unknown until training.
- TPU-only numbers; no GPU/embedded claim.

## 8. Revised compute estimates (from measured step time; flex $1.35/h, on-demand $2.70/h)

Per diffusion/regression run at bs 32: `steps × 0.61 s + 0.1 h compile + staging`.

| Plan | Per run | P0 training (AE + 13 runs incl. temporal ≈ 1.3× cost) | + eval/profiling [S ≈ 6 h] | Flex $ | On-demand $ |
|---|---|---|---|---|---|
| **As planned: 30 k steps** | 5.2 h | ≈ 72 h | ≈ 78 h | **$105** | $210 |
| 15 k steps | 2.6 h | ≈ 37 h | ≈ 43 h | **$58** | $116 |
| J4 at 30 k (to obtain the learning curve), others at 15 k if the val curve justifies it | — | ≈ 40 h | ≈ 46 h | **$62** | $124 |
| Same + cached AE latents [S: −0.05 to −0.1 s/step] | — | ≈ 35 h | ≈ 41 h | $55 | $111 |

- The AE step time is not measured; [S] ≈ 0.3 s/step → J2 20 k steps ≈ 1.7 h.
- **Gate check (≤ $96 for P0):** fails at 30 k steps on any pricing; passes at 15 k steps on flex only.
- P1 (lite encoder first, then 5-frame, Regression-L, …) adds ≈ $3.5 per run at 15 k flex.
- **The binding constraint is flex capacity**: obtained only in europe-west4-a today.

## 9. Required implementation changes (no architecture or objective change)
1. **VM setup script**: venv + torch 2.9.0+cpu + torch_xla[tpu] 2.9.0 + env vars (§2); ≈ 2 min per session.
2. **Training batch ≥ 32** only (batch-8 SIGSEGV). Evaluation uses batch 32 for throughput and batch 1 only for latency (verified OK).
3. **Data staging**: the 52 GB dataset is not yet in the bucket.
   - Proposed: one upload from this machine to the us-east5 bucket (masks went at 89 MiB/s → ≈ 10 min [S]).
   - Each session then copies it to local disk (97 GB available). From europe at ≈ 127 MB/s [M, first-read rate] that is ≈ 7 min [S], plus cross-region egress whose billing is UNVERIFIED.
4. **Persistent XLA compilation cache** on local disk (save ≈ 6 min per process); to be verified in J2.
5. **Cache frozen-AE latents** z₀ once per frame (exact, no objective change) to drop AE-encode from every step. Recommended; needs approval.
6. Use `shutil.copyfile` and few large files on gcsfuse; checkpoint every 2 k steps (3.4 s each).
7. Latency reporting: also measure a fused N-step sampler graph next to the per-step loop, labelled separately, since per-step dispatch dominates at batch 1.

## 10. Recommendation

**J2 (LiDAR AE training): CONDITIONAL GO.** Every operator, the masked losses, the mask-aware loader, memory (≤ 5 GB of 33.5 GB), checkpoint/resume and throughput are verified on the real TPU. Conditions before launching J2:
1. You approve the AE recipe in DATA_PROTOCOL §7 (hole-filled encoder input, V-masked reconstruction loss, latent loss restricted to band rows) and its acceptance check.
2. You approve the one-time 52 GB dataset upload to the bucket and per-session staging, and accept that cross-region egress cost is unverified if the session is in europe-west4.
3. Batch ≥ 32, the setup script and a compile cache are in place.
4. J2 budget: ≤ 3 h session, ≈ $4 flex / $8 on-demand. AE step time is measured in the first 10 min, and J2 is stopped if the projection exceeds the approved hours.

**Tiny Diffusion (J4 onward): NO-GO for now.** It requires J2 passing G2 and the latent re-check (DATA_PROTOCOL §7). It also requires your choice of step budget: the measured 0.61 s/step makes the 30 k-step plan exceed the $96 gate. The table in §8 recommends J4 at 30 k with a validation curve, then 15 k for the remaining runs if justified.
