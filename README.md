# ECE 661 — Radar-Conditioned Latent Diffusion

Lightweight radar-to-LiDAR point-cloud enhancement using a radar-conditioned latent diffusion model. Tiny-S uses a Conv3D radar encoder with learned range collapse and predicts the LiDAR autoencoder latent in one DDIM step. The repository also contains training and evaluation code, figure sources, the final report, and the poster.

**Project repository:** [github.com/tggyyds/ECE_661_Rdar_diffusion](https://github.com/tggyyds/ECE_661_Rdar_diffusion)

## Deliverables

- [Final report](report/ECE661_Final_Report.pdf) — six pages of main content; references begin on page 7.
- [Supplementary report](report/ECE661_Supplementary.pdf).
- [Poster PDF](report/poster/ECE661_Poster.pdf) and [editable PowerPoint](report/poster/ECE661_Poster.pptx).

## Repository layout

- `radar_ldm/`: model, diffusion, data loading, training, evaluation, and tests.
- `figures/`: figure scripts and data derived from saved experimental outputs.
- `report/`: LaTeX sources, tables, report PDFs, and poster source/assets.
- `results/`: experiment outputs and summary data; raw data and checkpoints are not included.

## Environment and data

Python dependencies are listed in `radar_ldm/requirements.txt`. Training and TPU evaluation used PyTorch/XLA on a Cloud TPU v6e; CPU is sufficient for small checks and figure regeneration. Dataset and mask paths are supplied by the user through command-line flags:

- `<DATA>`: paired ColoRadar data (`coloradar_cascade_full_power_doppler_sync60ms`).
- `<MASKS>`: LiDAR observed-region labels (`coloradar_cascade_obsmask_v1`).
- A frozen LiDAR autoencoder checkpoint and latent cache are also required for model training/evaluation.

The dataset, checkpoints, and third-party model weights are not included. Check the applicable data and model terms before distributing derived data or weights. This repository currently has no `LICENSE` file.

## Model configuration

- Radar input: power and power-weighted Doppler, shaped `2×128×32×128`.
- Radar encoder: three Conv3D stages, preserving 16 range slices, followed by a learned range-collapse convolution and a three-scale elevation–azimuth feature pyramid.
- LiDAR autoencoder latent: `4×16×64`.
- Tiny-S denoiser: width 32, cosine schedule, `x₀` prediction, EMA weights.
- Deployed inference: DDIM, `η=0`, trailing timestep spacing, one step. The radar condition is encoded once per frame.

## Commands

Run commands from the repository root. Replace the placeholders with local paths.

### Tests

```bash
python -m pytest radar_ldm/tests
```

### Train

```bash
# LiDAR autoencoder
python radar_ldm/scripts/train_ae.py --data <DATA> --masks <MASKS> \
  --out runs/ae_v1 --device xla --batch 32 --max_steps 20000

# Build cached target latents
python radar_ldm/scripts/build_latent_cache.py \
  --ae <AE_CHECKPOINT> --out <LATENT_CACHE>

# Tiny-S latent diffusion model
python radar_ldm/scripts/train_ldm.py --data <DATA> --masks <MASKS> \
  --ae <AE_CHECKPOINT> --latent_cache <LATENT_CACHE> --out runs/tiny_s \
  --device xla --mode diffusion --width 32 --schedule cosine --param x0 \
  --batch 32 --precision fp32 --max_steps 30000 --seed 0
```

For exact run settings, use the launch scripts in `radar_ldm/scripts/` and the metadata saved with each run.

### Evaluate with deployed DDIM-1 inference

```bash
python radar_ldm/scripts/evaluate.py --model tiny --ckpt <MODEL_CHECKPOINT> \
  --ae <AE_CHECKPOINT> --latent_cache <LATENT_CACHE> --data <DATA> \
  --masks <MASKS> --out <OUTPUT_DIR> --split validation --configs ddim1 \
  --radar correct --taus 0.5,0.7
```

Test-split evaluation is locked and requires the repository's test-freeze procedure. Do not bypass that lock.

### Rebuild figures, report, and poster

```bash
# Figures from saved results (add --build to refresh their plotting data)
python figures/regenerate_all.py

# Final report and supplementary PDF
bash report/build_neurips.sh

# Poster PDF, PNG, and editable PPTX
conda run -n poster python report/poster/build_poster.py
```

The report build uses the `report` and `lotus2` Conda environments; the poster build uses `poster`.
