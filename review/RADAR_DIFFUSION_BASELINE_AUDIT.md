# RADAR_DIFFUSION_BASELINE_AUDIT.md

Date 2026-11-06. Scope: can the published Radar-Diffusion (Zhang et al., IEEE RA-L 2024; arXiv 2403.08460) be an external baseline for our project?
No training, no TPU. Evidence comes from:
- the local checkout `~/Radar-Diffusion` (commit `74763919`, 2026-05-20, MIT license), read-only
- an adapter smoke test, `review/radar_diffusion_audit/rd_cpu_smoke.py` → `out/rd_cpu_smoke.json`
- our dataset metadata
- the earlier paper/repo verification (agent report, 2026-11-06)

Labels: **[V]** verified in code/files · **[M]** measured here · **[P]** paper/README statement · **[A]** assumption · **[S]** speculative estimate.

## 1. Executive summary

Radar-Diffusion is a real, runnable, permissively licensed ColoRadar method with released weights, but **it solves a different problem**:
- Sensor: single-chip AWR1843, not our cascade radar.
- Input: 2-D range–azimuth image.
- Output: a 2-D polar BEV occupancy image with z = 0, after ground and ceiling removal, out to 16 m.

Our task is cascade cube → 3-D range image within 7.59 m. **No 3-D comparison is possible.** A BEV comparison is possible but changes the radar sensor at the same time as the method, so it cannot isolate the method.

The released checkpoint was retrained after the originals were lost [P, README L92]. Its training split is documented only by the shipped config. Under that config **2 of our 8 test sequences (25.5 % of test frames) are in its training set**.

Our CPU sanity check gives CD_sum ≈ 1.01 m on 24 validation frames, versus the paper's Aspen CD of 0.52 m. It also exposed an inference-vs-training attention-head configuration mismatch in the released scripts.

**Decision: NO-GO as a quantitative baseline; keep it in Related Work** (§11). Optionally, if time remains after all P0 work, add a clearly labelled *cross-sensor qualitative reference* (§11b).

## 2. Verified implementation details

| Item | Finding | Source |
|---|---|---|
| Radar sensor | **Single-chip** AWR1843: `.../single_chip/adc_samples/data/frame_*.bin`, 3 TX × 4 RX, 128 samples, 128 chirps | [V] `Coloradar_pre_processing/dataset_generation_coloradar.py:63`, `config/1843_coloradar.yml` |
| Radar input | grayscale PNG **range–azimuth heatmap** (`range_azimuth_heatmap/`), loaded `.convert('L')`, `Resize((128,128))`, `ToTensor` → [1,128,128] in [0,1]; elevation not used | [V] `cm/radarloader_coloradar_benchmark.py:10-30`, `scripts/image_sample_radar.py:135-140` |
| Conditioning | radar image passed as `y` and concatenated with the noisy target inside the U-Net; `in_ch=2, out_ch=1` | [V] `image_sample_radar.py:124-126,203`, launch scripts |
| LiDAR target | points filtered to x > 0, range ≤ max_range, elevation within `angles_DOA_ele = [-20,20]`; **ground removed (Patchwork++)**; **ceiling removed** (percentile heuristic); rasterised to a **polar image** (0.1 m range bins × 100 azimuth bins over ±90°); then resized to 128×128 | [V] `dataset_generation_coloradar.py:125-194, 288-319`, `1843_coloradar.yml` |
| Output → points | thresholded `> 64` (uint8), polar → Cartesian with `MAX_RANGE = 16.0`, **z = 0** for every point | [V] `image_sample_radar.py:42,82-109` |
| Output dimensionality | **2-D** (BEV). No height information anywhere in the output path | [V] same |
| Coordinate frame | single-chip sensor frame (x forward); our cascade frame differs by the `base_to_single_chip` vs `base_to_cascade` extrinsics | [V] calib files; [A] exact offset not computed here |
| Model | OpenAI consistency-models U-Net: `num_channels 64`, `channel_mult (1,1,2,3,4)`, 3 res-blocks/level, attention at 32,16,8, scale-shift norm | [V] launch scripts, `cm/script_util_cond.py:132-139` |
| Size / compute | **33.99 M params**, **26.5 GMAC per network evaluation** (batch 1, 128²) | [M] |
| EDM | Karras σ ∈ [0.002, 80], ρ = 7, `sigma_data 0.5`, c_skip/c_out/c_in preconditioning; Heun 40 steps (= 79 NFE) in `inference_edm.sh` | [V] `cm/karras_diffusion.py:33-80,378-460`, `launch/inference_edm.sh` |
| Consistency distillation | `train_cd.sh`: teacher = EDM 280 k ckpt, 40 scales, l2 loss, EMA 0.95; inference `sampler onestep` = one call at σ_max | [V] `launch/train_cd.sh`, `karras_diffusion.py:700-711` |
| Losses | EDM: 0.8·MSE + 0.2·LPIPS (piq VGG) [P]; `KarrasDenoiser` always builds LPIPS | [V] `karras_diffusion.py:50-56,101` |
| Checkpoints | `consistency_distillation_140K_Step.pt`, `edm_280K_Step.pt` (136.2 MB each); both load **strictly** (0 missing / 0 unexpected) | [M] |
| Provenance | "original checkpoints were lost … the checkpoints provided … are the ones we retrained, so the quantitative results are different from those in the paper" | [P] `README.md:92` |
| License | MIT (repo). piq (Apache-2.0); LPIPS VGG weights fetched at runtime [A] | [V] `LICENSE` |
| Paper hardware claim | 181.6 ms one-step on Jetson Orin NX [P] | agent report |

### Reproducibility defects found in the released code
1. **Attention-head mismatch.** The training scripts use `--num_head_channels 64`; the inference scripts use `--num_heads 4` (num_head_channels = −1). The weight shapes are identical, but the computation differs: max |Δoutput| = 0.69 on the [−1,1] scale [M]. On 24 frames the metrics barely changed (CD_sum 1.013 vs 1.042) [M]. Which configuration produced the released weights cannot be verified.
2. **`evaluate.py` skips empty frames but counts them in the denominator** (`continue` at the empty check; division by `len(pred_pc_list)`). This biases CD/HD **downward** when predictions are empty [V `scripts/evaluate.py:60-80`].
3. `evaluate.py` reads `/pcl_np/`, but `image_sample_radar.py` writes `pre_pcl_np/`, so the paths must be edited by hand [V].
4. `KarrasDenoiser.__init__` calls `self.lpips_loss.cuda()` unconditionally, even for inference [V `karras_diffusion.py:55-56`]. Disclosure: our "CPU" smoke test therefore placed the LPIPS VGG module (unused at inference) on a local GPU during construction. All model computation ran on CPU.
5. F@0.1 m sits below the output grid pitch (16 m / 128 = 0.125 m in range after resize), so it effectively measures exact-cell agreement [V arithmetic].

## 3. Sensor and representation comparison

| | **Our Tiny Latent Diffusion** | **Published Radar-Diffusion** | **RD adapted to our data (hypothetical)** |
|---|---|---|---|
| Radar | ColoRadar **cascade** (12×16 MIMO), 5.0 Hz | ColoRadar **single-chip** AWR1843 (3×4) | cascade |
| Radar input | 3-D cube [2,128 R,32 E,128 A] power + power·Doppler | 2-D RA image [1,128,128] | 2-D RA image from cube (max/mean over elevation) — information discarded |
| Target | 3-D range image 1×128×512 (+ obs. mask), FoV ±78.3° az, LiDAR band ≈ −16…+18° el (far) | 2-D polar BEV occupancy 128×128, ±90°, 16 m, ground+ceiling removed | BEV from our LiDAR within 7.59 m (needs ground removal) |
| Range | 7.59 m | 16 m | 7.59 m |
| Output dims | 3-D points (r, az, el) | 2-D points, z = 0 | 2-D |
| Generative model | latent DDPM (T = 1000), x₀/ε, DDIM 1–50 | pixel-space EDM (79 NFE) → CD (1 NFE) | same as RD |
| Size | Tiny-S ≈ 3.3 M total [C] | 34.0 M [M] | 34.0 M |
| GMAC / frame | Tiny-S ≈ 11 at 1 step [C] | 26.5 at 1 step; ≈ 2 094 for EDM-Heun-40 [M ×79] | same |
| Split | ours (36/8/8 sequences) | run0–2 of each scene train, rest test (21/30) | ours |
| TPU status | probe pending | static analysis only (§7) | needs port + training |

## 4. Dataset-overlap matrix (our test split vs the RD shipped config)

RD train/test lists come from `config/data_loading_config_train_test.yml` (21 train / 30 test sequences). Our split comes from `splits.json` (seed 42). Frame counts are cascade frames.

| Our test sequence | Frames | RD role (shipped config) | Class |
|---|---|---|---|
| 12_21_2020_arpg_lab_run1 | 590 | **train** | **Contaminated** |
| 12_21_2020_ec_hallways_run2 | 1 421 | **train** | **Contaminated** |
| 12_21_2020_ec_hallways_run3 | 1 252 | test | Safe* |
| 2_22_2021_longboard_run4 | 987 | test | Safe* |
| 2_22_2021_longboard_run5 | 1 188 | not used (≈ 210 s of single-chip radar missing [P]; only 302 single-chip frames exist locally) | Safe* but mostly unavailable to RD |
| 2_22_2021_longboard_run7 | 1 309 | test | Safe* |
| 2_24_2021_aspen_run8 | 516 | test | Safe* |
| 2_28_2021_outdoors_run5 | 619 | test | Safe* |

\* "Safe" is **conditional**. The released checkpoint was retrained, and its split is documented only by the shipped config; there are no logs or hashes. **Strictly, the provenance of every sequence is UNVERIFIED.**

Totals: contaminated 2 011 frames (25.5 % of our test); safe* 4 683 (+ the partial longboard_run5).
Scene-level overlap: every one of the 7 scenes appears in both RD's and our training sets, recorded in different runs of the same physical environments. Held-out evaluation is therefore sequence-level for **both** methods, never scene-level. This is not specific to RD, but it must be stated.

## 5. Checkpoint and license verification
- Both checkpoints load strictly in the released architecture (33.99 M) [M]. MIT license permits use and modification [V].
- The weights are not the paper's weights [P README L92]. The paper's numbers cannot be reproduced with them by design.
- Sanity check on 24 frames of `2_24_2021_aspen_run5` (RD test ∩ **our validation**, never our test), one-step CD, using the repo's own metric definitions [M]:
  - CD_sum 1.013 m, HD 4.64 m, F@0.1 0.486 (inference-script heads)
  - 1.042 m, HD 4.92 m, F@0.1 0.487 (training-script heads)
  - Paper, Aspen, Proposed-CD [P]: CD 0.521, HD 3.449, F 0.547.
  - Possible causes of the ~2× CD gap, none verified:
    - the retrained weights
    - our locally reproduced RD-format data (`~/Lotus/scripts/preprocess_coloradar_dataset.py`, not the officially released processed dataset)
    - the head configuration
    - sequence/sample size
- **Conclusion: the released pipeline has not been reproduced to its published numbers.** Using it as a baseline would first require a reproduction effort on their own protocol and data.

## 6. Evaluation-protocol compatibility

| Option | Required transformations | Information lost | Fairness limits | Complexity / time [S] | Retraining |
|---|---|---|---|---|---|
| **A. Common BEV** | Map our 3-D predictions + GT to RD's frame (cascade→single-chip extrinsics); crop both to our 7.59 m / ±78.3°; remove ground/ceiling from **our predictions** with the same Patchwork++ + percentile rule (or apply an identical height band to both); rasterise to RD's polar grid; match frames through the shared LiDAR scan index (radar timestamps differ: single-chip vs cascade); score both with one metric implementation (mean-CD, HD, HD95, F@0.25) | All height (z) of our method; elevation evaluation impossible; RD's 7.6–16 m range discarded | Different radar sensor → differences mix **sensor and method**; Patchwork++ on generated point clouds behaves differently than on real LiDAR; RD trained on its own GT definition; grid pitch 0.125 m; only 5 safe* sequences | 2–4 days engineering + TPU inference port (§7) | No |
| **B. Common polar 2-D** | Same as A, but compare in RD's native polar (range × azimuth) grid; our side = nearest non-ground range per azimuth column | Same as A + all but the nearest return per azimuth | Same as A; a "nearest return" image ≠ RD's occupancy image (RD marks all non-ground cells) | Similar to A | No |
| **C. Native 3-D** | Impossible without inventing heights for RD's z = 0 points (forbidden) | — | — | — | — |
| **D. Literature only** | Describe sensor/representation/metric differences in text; no numbers in our tables | — | Honest | ~1 h | No |

Projecting our 3-D output to 2-D does **not** make the comparison fair, because the sensor difference remains. The only clean way to isolate the method would be Strategy B (retrain on cascade input), and that changes the method itself.

## 7. TPU compatibility findings (static + CPU; not run on TPU)

| Item | Finding | Change needed |
|---|---|---|
| Model ops | Conv2d, GroupNorm32 (fp32 cast), SiLU, QKV attention via einsum/softmax, nearest/avg-pool up/down; static 128² shapes | none expected [A] — unverified until run on TPU |
| `cm/dist_util.py` | imports **mpi4py**, nccl/gloo process group, `th.cuda` device selection, MPI chunked broadcast in `load_state_dict` | replace with a stub (device = XLA, plain `torch.load`) in the adapter |
| `KarrasDenoiser.__init__` | `LPIPS(...).cuda()` unconditionally | subclass/monkey-patch in the adapter to skip LPIPS for inference |
| `image_sample_radar.py` | `th.cuda.Event` timing, `th.cuda.synchronize`, `CUDA_VISIBLE_DEVICES`, open3d + cv2 file round-trips | write our own inference loop (adapter) with `xm.wait_device_ops()` timing; keep point conversion on host |
| One-step sampler | single forward at σ = 80; static shapes → one XLA graph [A] | none |
| EDM Heun-40 | Python loop over σ; each step same shapes → cached graph [A] | mark_step per step |
| Checkpoint | plain state_dict, loads on CPU [M] | `.to(xla)` |
| Custom CUDA kernels | none found (flash-attn commented out in `setup.py`) [V] | — |
| Training on TPU (Strategy B) | LPIPS-VGG on XLA, MPI-free trainer, EMA, 420 k steps | 3–5 days engineering [S] |

Minimum for TPU **inference** (Strategy A): an adapter directory with about 150 lines, plus about 0.5 day. That estimate is unverified until a TPU session runs it; J0 does not include it.

## 8. Three-strategy comparison

| Dimension | **A: released ckpt, inference only** | **B: retrain RD on our data** | **C: Related work only** |
|---|---|---|---|
| Scientific validity | Low–medium: cross-sensor, BEV only, safe* subset (59 % of test), unreproduced checkpoint (§5) | Medium for 2-D: same sensor and split, but becomes a **"Radar-Diffusion-inspired adaptation"** (new input sensor and GT definition, elevation collapsed) — not a reproduction; still no 3-D | Honest; no numbers |
| Engineering | Adapter + BEV/polar evaluation path + Patchwork++ on our outputs + frame matching: 3–5 days [S] | Data pipeline (cascade→RA image; LiDAR→BEV GT), MPI/LPIPS removal, TPU trainer, EDM + CD: 5–8 days [S] | ~1 h |
| TPU compatibility | Likely with patches [A] | Likely, but LPIPS-VGG and long training add risk [A] | n/a |
| Training | None | EDM 280 k + CD 140 k steps (paper schedule) | None |
| Compute | ≈ 1–2 TPU-h for inference on safe* sequences [S] (26.5 GMAC/frame) | EDM: 280 k steps × 32 × ~80 GMAC (fwd+bwd) ≈ 7×10¹⁷ MAC. At an unknown v6e efficiency this is likely 15–40 TPU-h for EDM + 10–25 h for CD → **$34–$88** [S]; it would consume most of the remaining budget | 0 |
| Calendar | ~1 week of a 4-week project | ~1.5–2 weeks | 0 |
| Reproducibility | Medium (released weights, but head-config and provenance ambiguity) | Medium (our code) | n/a |
| Course value | Low: does not test any proposal claim; risks a misleading table | Low–medium: a 2-D baseline for a 3-D project; competes with P0 work | Adequate: the proposal does not require external baselines; SD2-Radar-Large already serves as the large-model anchor |

## 9. Estimated compute and engineering cost (summary)
- A: 1–2 TPU-h ($1.4–2.7) + 3–5 engineering days [S].
- B: 25–65 TPU-h ($34–88) + 5–8 days [S].
- C: 0.
- Current plan, for reference: P0 ≈ $41 likely / $80 pessimistic (COMPUTE_BUDGET.md). B would endanger P1 (lite encoder, temporal-5) and possibly P0 seeds.

## 10. Risks and limitations
- Released weights ≠ paper weights; split provenance unverified; head-config ambiguity; CD gap of ~2× in our sanity check.
- Every common space throws away our method's main contribution (3-D / elevation) and confounds sensor with method.
- Patchwork++ ground removal on generated point clouds is not well-defined. Applying it to our predictions changes what is scored.
- RD's metric code has an empty-frame bias. Any comparison must use one shared metric implementation (ours, with the all-frame penalty rule).
- Engineering time spent here directly competes with proposal requirements (temporal conditioning, seeds, elevation control).

## 11. Recommendation

### Go/no-go criteria check
| # | Criterion | Status |
|---|---|---|
| 1 | Released weights and training provenance verified | **Fails**: weights retrained; split only assumed |
| 2 | Meaningful uncontaminated subset | Partially: 5 safe* sequences (4 683 frames), conditional on (1) |
| 3 | Scientifically defensible common representation | **Fails** for 3-D; BEV/polar confounds sensor with method |
| 4 | TPU inference without major rewrites | Likely (adapter), unverified |
| 5 | Does not delay DDPM/DDIM/temporal requirements | A: ~1 week of effort → would delay; B: certainly delays |
| 6 | Cost justified by value | No: it tests none of the proposal's claims |

### **NO-GO — Keep Radar-Diffusion in Related Work only.**

The released model is real and loads correctly, but a quantitative comparison would mean either:
- (A) a cross-sensor, 2-D, provenance-ambiguous, unreproduced checkpoint scored on 59 % of our test set, or
- (B) an adapted re-implementation that is no longer Radar-Diffusion and still cannot evaluate 3-D.

Neither tests our proposal's claims (lightweight 3-D latent diffusion, sampling efficiency, diffusion vs regression, temporal). Both compete for the time those claims need. Our external large-model anchor stays **SD2-Radar-Large**: same sensor, same split, same 3-D target.

### 11b. Optional, bounded extra (only after every P0 item has test results, and only with your approval)
A **qualitative cross-sensor figure** (appendix only, no metrics table):
- RD-CD one-step BEV output next to the BEV projection of our 3-D prediction
- 4 frames from the safe* sequences of **our validation split** (classroom_run3, aspen_run5/9, outdoors_run7), never test
- caption stating sensor, range, ground-removal and provenance differences

Prerequisites: P0 complete and spend < $90. Cost: ≤ 1 day, CPU-only rendering is enough for 4 frames, since it is not an evaluation. Stopping rule: if the adapter takes > 0.5 day, drop it.

### Text for Related Work (draft)
> Radar-Diffusion [Zhang et al., RA-L 2024] maps single-chip AWR1843 range–azimuth heatmaps from ColoRadar to ground-removed 2-D BEV LiDAR occupancy with an EDM model distilled to one-step consistency sampling (34 M parameters). Our setting differs in sensor (cascade MIMO), input (3-D range–elevation–azimuth cube), target (3-D range image within 7.6 m) and metric conventions (their Chamfer sums the two directions). We therefore do not report their numbers alongside ours.
