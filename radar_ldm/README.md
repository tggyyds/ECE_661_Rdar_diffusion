# radar_ldm — training and sampling documentation

This documentation covers proposal Basic Deliverable 3: the hyperparameters used and the commands that run training and sampling.

- Every value below comes from the run metadata (`results/**/run_meta.json`, `results/runs/j2_ae_v1_s0/config.json`), the launch scripts in `scripts/`, or the script defaults.
- Paths are placeholders: `<DATA>` is the paired ColoRadar dataset (`coloradar_cascade_full_power_doppler_sync60ms`) and `<MASKS>` is the observed-region labels (`coloradar_cascade_obsmask_v1`).
- Training and TPU evaluation ran on one Cloud TPU v6e chip (`--device xla`).
- CPU runs (`--device cpu`) were used for the unit tests, Claim C, B0 and some re-evaluations.

## Package layout
| File | Content |
|---|---|
| `radar_ldm/data.py` | Paired radar/LiDAR loader. It builds the radar tensor (P, P·D) of shape 2×128×32×128, the hole-filled AE input, the GT range and occupancy, and the observed-region mask. The test split is blocked unless `TEST_LOCK.json` exists. |
| `radar_ldm/obs_mask_io.py` | OCCUPIED / FREE / UNKNOWN labels, the static LiDAR band and hole masks. |
| `radar_ldm/lidar_ae.py` | LiDAR autoencoder: 2×128×512 → 4×16×64 latent (tanh). |
| `radar_ldm/models.py` | Conv3D radar encoder with learned range collapse; tiny U-Net with FiLM timestep conditioning and zero-initialised radar injection. |
| `radar_ldm/diffusion.py` | Linear and cosine schedules, `q_sample`, x₀/ε conversion, DDPM ancestral sampler, DDIM sampler (trailing spacing), sinusoidal embedding. |
| `radar_ldm/losses.py` | Masked BCE, Tversky, range Huber, normal and truncated fixed-size Chamfer losses. |
| `radar_ldm/metrics.py` | Observed-region metrics (OR-Chamfer, HD, HD95, F@0.25 m, IoU), UPF, range MAE, original unmasked metrics. |
| `radar_ldm/geometry.py` | Range-image grid geometry and back-projection to 3-D points. |
| `radar_ldm/sd2_radar_large.py` | Inference wrapper for the fixed SD2-Radar-Large reference (evaluation only). |

## Hyperparameters
| Component | Value |
|---|---|
| **LiDAR AE (AE-v1)** | Base width 32, latent 4×16×64 (tanh). AdamW, lr 2e-4, weight decay 0.01, 500 warm-up steps, cosine decay. Batch 32, 20 000 steps, fp32, seed 0. Loss: BCE + Tversky (α 0.3, β 0.7) on V; range Huber (β 0.05, ×5) and normal (×0.2) on OCCUPIED. Hole-filled encoder input. Latent statistics from 2 048 training frames. |
| **Diffusion** | T = 1000. Cosine schedule (s = 0.008) for every trained model; the linear schedule (β 1e-4 → 0.02) is implemented but was not trained. x₀-parameterisation; ε is implemented but was not trained. t ~ U{0..999}. |
| **Denoiser** | Width w = 32 (Tiny-S) or w = 128 (Tiny-L). Levels 16×64 / 8×32 / 4×16 with w / 2w / 2w channels. 2 ResBlocks down and 3 up. Attention at 4×16 only (4 heads). FiLM timestep embedding (w → 4w → 4w). |
| **Radar encoder** | Conv3D stages with 16 / 32 / 64 channels; learned range collapse (kernel 16×1×1); Conv2D pyramid of 64×16×64, 128×8×32 and 128×4×16. |
| **Loss weights** | Latent MSE on latent rows 6–11 (λ 1), BCE 1, Tversky 1, range Huber 5, normal 0.2, truncated Chamfer 0.1 (2 048 + 2 048 points, 1 m truncation). |
| **Optimiser** | AdamW, lr 2e-4 (all models including Tiny-L), weight decay 0.01, 1 000 warm-up steps, cosine decay to 0.1 × lr, gradient clip 1.0. |
| **Training** | Batch 32, 30 000 steps, fp32, EMA 0.999 from step 1 000. Checkpoints every 2 500 steps; validation every 2 500 steps on 512 frames. |
| **Sampling** | DDIM, η = 0, trailing spacing. The deployed model uses 1 step. Noise comes from `torch.Generator().manual_seed(1234)` in batch order. EMA weights. |
| **Threshold** | τ* = argmax of mean OR-F on the 512 validation selection frames over {0.30, 0.35, …, 0.70}. This gave 0.70 for every model. |

## Commands
```bash
# 0. CPU unit tests (schedules, q_sample moments, x0/eps round trip, DDPM and DDIM steps vs diffusers, DDIM-1 = x0)
python -m pytest radar_ldm/tests/test_diffusion.py

# 1. LiDAR autoencoder (TPU; scripts/run_j2.sh). Writes ae_v1_frozen.pt with latent statistics.
python radar_ldm/scripts/train_ae.py --data <DATA> --masks <MASKS> --out runs/j2_ae_v1_s0 \
  --device xla --batch 32 --max_steps 20000 --ckpt_every 1000 --val_every 2000 --workers 8

# 2. Latent cache of the training targets (hole-filled AE input, frozen AE)
python radar_ldm/scripts/build_latent_cache.py --ae ae_v1_frozen.pt --out latent_cache_ae_v1

# 3. Diffusion / regression training (TPU; scripts/run_j4.sh, run_batch_d2.sh, run_batch_e.sh)
python radar_ldm/scripts/train_ldm.py --data <DATA> --masks <MASKS> \
  --ae ae_v1_frozen.pt --latent_cache latent_cache_ae_v1 --out runs/<run_id> \
  --device xla --mode diffusion --width 32 --schedule cosine --param x0 --batch 32 --precision fp32 \
  --max_steps 30000 --ckpt_every 2500 --keep_every 5000 --val_every 2500 --val_subset 512 \
  --workers 8 --host_procs 24 --seed <0|1|2> --opt_device_scalars
#   Regression-S: --mode regression ;  Tiny-L: --width 128
#   Tiny-S seed 0 (run_j4.sh) was trained without --opt_device_scalars (non-capturable AdamW path).

# 4. Sampling + evaluation (per-frame metrics; optional saved range images with --gallery)
python radar_ldm/scripts/evaluate.py --model tiny --ckpt <ckpt> --ae ae_v1_frozen.pt \
  --latent_cache latent_cache_ae_v1 --data <DATA> --masks <MASKS> --out <out_dir> \
  --split validation --configs ddim1,ddim5 --radar correct,zero,shuffle --taus 0.5,0.7 [--subset 512]
#   --configs also accepts ddim<k> and ddpm1000 (implemented; DDPM-1000 was not run on a trained model)
#   --model sd2 evaluates SD2-Radar-Large; --configs regression for Regression-S checkpoints

# 5. Latency (TPU, end to end, compile excluded) and calculated parameters / GMAC
python radar_ldm/scripts/bench_latency.py --tiny_ckpt <ckpt> --ae ae_v1_frozen.pt \
  --radar_npz <one validation frame .npz> --ddim_steps 1,2,5,10,50 --out latency.json
python radar_ldm/scripts/count_gmac.py --ae ae_v1_frozen.pt --widths 32,128 --out gmac.json

# 6. Claim C (boundary MAE, K = 8 uncertainty; CPU) and the classical baseline B0
python radar_ldm/scripts/claim_c_cpu.py ...   # exact arguments: scripts/run_final_test_cpu.sh
python radar_ldm/scripts/b0_cfar.py --data <DATA> --masks <MASKS> --out b0 --procs 48

# 7. Figures from saved outputs (no inference) and the freeze integrity check
python figures/regenerate_all.py --build
python radar_ldm/scripts/test_freeze.py verify
```

## Not covered by these commands
- **Temporal multi-frame conditioning** (the proposal's optional requirement). There is no code path for it in this package.
- **ε-prediction and linear-schedule training.** The flags `--param eps` and `--schedule linear` exist, but no model was trained with them.
- **DDPM-1000 evaluation of a trained model.** The `ddpm1000` config exists, but it was never run on a trained model.
