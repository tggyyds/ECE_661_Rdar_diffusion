---
author: \[Group member names\]
bibliography: references.bib
date: Draft of 2026-11-15
link-citations: true
subtitle: "ECE 661 Final Project Report (Project 7: Lightweight
  Diffusion Models for Radar Point Cloud Enhancement)"
title: Lightweight Latent Diffusion for Radar-to-LiDAR Reconstruction on
  ColoRadar
---

# Abstract

Millimetre-wave radar keeps working in smoke and darkness, but its
measurements are coarse and noisy. We study whether a *small*
radar-conditioned latent diffusion model can turn one frame of a
cascaded-radar power/Doppler heatmap from the ColoRadar dataset into a
dense LiDAR-like range image, with accuracy close to a large
Stable-Diffusion-2-initialized reference model. Our model, Tiny-S, has
3.3 M parameters. It encodes the 3-D radar cube with a Conv3D encoder
and a learned range collapse, denoises a 4×16×64 LiDAR-autoencoder
latent with a tiny U-Net, and samples with a single DDIM step.
Evaluation is restricted to LiDAR-observed directions (observed-region
metrics), because about 65 % of the target image can never be observed
by the LiDAR.

On a test split that was used exactly once, after every checkpoint,
threshold and statistic had been frozen on validation, Tiny-S reaches an
observed-region Chamfer distance of 0.299 m. The 925 M-parameter
SD2-Radar-Large reference reaches 0.289 m (ratio 1.033, 95 % CI \[0.992,
1.061\]). Tiny-S does so with 281× fewer parameters, 9.1× fewer
multiply-accumulates and a 3.9× lower measured TPU latency (14.9 ms vs
58.6 ms at batch 1), which meets our pre-registered lightweight
criterion. A matched deterministic regression model with the same
architecture and losses is as accurate on Chamfer and HD95. Diffusion’s
measurable benefits are a lower range error near depth discontinuities
(−0.060 m, CI \[−0.085, −0.034\]) and a sample spread that ranks
per-pixel errors (Spearman ρ = 0.425; AUSE 0.49 of random). These
benefits are not boundary-specific, and the spread is not calibrated.
Under the original unmasked protocol, the large reference remains far
better, because our models predict surfaces in directions the LiDAR
never observes.

# 1 Introduction

Robots that must operate in smoke, dust or darkness benefit from
millimetre-wave (mmWave) radar, which is far less affected by these
conditions than cameras or LiDAR ([Lu et al. 2020](#ref-lu2020smoke);
[Prabhakara et al. 2023](#ref-prabhakara2023radarhd)). Radar data,
however, are coarse in angle and contain clutter and multipath returns.
A common remedy is to learn, from co-located LiDAR, a mapping from radar
to a denser LiDAR-like representation ([Prabhakara et al.
2023](#ref-prabhakara2023radarhd); [Lu et al. 2020](#ref-lu2020smoke);
[Luan et al. 2024](#ref-luan2024diffusion); [Zhang et al.
2024](#ref-zhang2024radardiffusion)).

Diffusion models ([Ho et al. 2020](#ref-ho2020ddpm); [Song et al.
2021](#ref-song2021ddim); [Rombach et al. 2022](#ref-rombach2022ldm))
are a natural choice for such cross-modal generation. Recent
dense-prediction work fine-tunes large pretrained image diffusion
models, such as Stable Diffusion, and predicts the target in a single
step ([He et al. 2025](#ref-he2025lotus)). These models are accurate but
heavy: the Stable Diffusion 2 U-Net alone has 867.6 M parameters by our
count. On-board perception, by contrast, needs a model that is small and
fast.

This project asks a narrow question. **Can a lightweight
radar-conditioned latent diffusion model, trained from scratch, retain
the reconstruction quality of a large SD2-initialized radar model while
using a small fraction of its parameters, compute and latency?** We also
ask whether the diffusion formulation itself helps, compared with a
deterministic regressor of identical architecture.

**Task.** The input is one frame of the ColoRadar cascaded-radar heatmap
([Kramer et al. 2022](#ref-kramer2022coloradar)): power and Doppler on a
128 (range) × 32 (elevation) × 128 (azimuth) grid. The output is the
time-synchronized LiDAR scan, expressed as a 128 × 512 spherical range
image (occupancy and range) in the radar frame, within the radar’s 7.59
m range. Back-projecting the occupied pixels gives a 3-D point cloud.

**Contributions.**

1.  A complete radar-conditioned latent diffusion pipeline, built and
    run on a single TPU v6e chip. It comprises:
    - a LiDAR autoencoder;
    - linear and cosine noise schedules;
    - x₀- and ε-parameterisations;
    - a Conv3D radar encoder with a learned range collapse;
    - a tiny U-Net with zero-initialised radar injection;
    - geometry-aware losses;
    - EMA weights;
    - DDPM and DDIM samplers, unit-tested against the `diffusers`
      reference schedulers.
2.  An evaluation protocol that only scores what the LiDAR can verify
    (observed-region metrics). Unverifiable predictions are reported
    separately (UPF), and the original unmasked metrics are kept as the
    opposite bound.
3.  A pre-registered comparison against SD2-Radar-Large, a 925
    M-parameter SD2-initialized single-step radar model. Every choice
    was frozen on validation and the test split was evaluated exactly
    once.
4.  A three-seed, architecture-matched test of whether diffusion is
    useful compared with regression (Claim C), including a
    sampling-based uncertainty analysis.

**Summary of findings.**

- **Lightweight criterion.** Tiny-S meets the pre-registered criterion
  on test: Chamfer within 15 % and F-score within 0.05 of
  SD2-Radar-Large, with at least 100× fewer parameters and at least 5×
  fewer operations.
- **Scaling.** Scaling the same family up to Tiny-L (27 M) improves
  Chamfer by only 5 %.
- **Sampling steps.** More DDIM steps make the geometry *worse*, so the
  deployed sampler uses one step.
- **Diffusion vs regression.** Diffusion gives no Chamfer or HD95
  advantage over a matched regressor. It does give lower range errors
  near boundaries and a usable uncertainty ranking.
- **Scope.** All quality statements hold only for the observed-region
  protocol. Our models over-predict into unobserved directions much more
  than the large reference.

# 2 Related Work

**Radar densification with LiDAR supervision.**

- **2-D outputs.** RadarHD ([Prabhakara et al.
  2023](#ref-prabhakara2023radarhd)) trains a 2-D U-Net that turns
  single-chip radar heatmaps into high-resolution polar LiDAR-like
  images. Lu et al. ([Lu et al. 2020](#ref-lu2020smoke)) build indoor
  occupancy maps from low-cost radar for smoke-filled environments.
- **Diffusion models.**
  - Luan et al. ([Luan et al. 2024](#ref-luan2024diffusion)) apply a
    diffusion model to radar point-cloud super-resolution.
  - Radar-Diffusion ([Zhang et al. 2024](#ref-zhang2024radardiffusion))
    maps ColoRadar *single-chip* range–azimuth heatmaps to
    ground-removed 2-D bird’s-eye-view LiDAR images, with an EDM model
    distilled to one-step consistency sampling.
  - RaLD ([Zhang et al. 2026](#ref-rald)) conditions a latent diffusion
    model on the ColoRadar radar spectrum and decodes dense 3-D point
    clouds.
  - R³D ([Li et al. 2026](#ref-r3d)), an arXiv preprint, is a residual
    diffusion model from ColoRadar single-chip radar bird’s-eye-view
    images to LiDAR bird’s-eye-view images.
  - R2LDM ([Zheng et al. 2025](#ref-r2ldm)) super-resolves 4-D radar
    point clouds with latent voxel diffusion on other datasets.
- **Why we compare with none of them numerically.** None of these
  methods uses the ColoRadar cascaded radar or a 3-D LiDAR range-image
  target. Their Chamfer conventions also differ: some sum the two
  directional means where we average them. For both reasons we discuss
  them in prose only and do not place their published numbers next to
  ours.

**Diffusion models and fast sampling.**

- **Foundations.** DDPM ([Ho et al. 2020](#ref-ho2020ddpm)) defines the
  forward noising process and ancestral sampling. Improved DDPM ([Nichol
  and Dhariwal 2021](#ref-nichol2021improved)) introduces the cosine
  schedule. DDIM ([Song et al. 2021](#ref-song2021ddim)) gives a
  deterministic, non-Markovian sampler that needs far fewer steps.
- **Timestep spacing.** We use “trailing” spacing, so a one-step sampler
  starts at the last timestep ([Lin et al. 2024](#ref-lin2024flawed)).
- **Latent diffusion.** Latent diffusion ([Rombach et al.
  2022](#ref-rombach2022ldm)) moves diffusion into an autoencoder
  latent.
- **Dense prediction from pretrained models.** Lotus ([He et al.
  2025](#ref-he2025lotus)) fine-tunes Stable Diffusion for dense
  prediction with x₀-prediction at a single fixed timestep. ControlNet
  ([Zhang et al. 2023](#ref-zhang2023controlnet)) attaches new
  conditions through zero-initialised branches.
- **One-step generation.** Consistency models ([Song et al.
  2023](#ref-song2023consistency)) are another route to one-step
  generation.
- **Our recipe.** We train a small latent diffusion model from scratch,
  with ControlNet-style zero-initialised radar injection and
  x₀-prediction, so that one DDIM step equals a direct x₀ prediction
  from pure noise.

**Losses, metrics and uncertainty.**

- Tversky loss ([Salehi et al. 2017](#ref-salehi2017tversky)) for the
  occupancy imbalance.
- Chamfer distance ([Fan et al. 2017](#ref-fan2017psgn)) and
  Hausdorff-type distances for point sets.
- The sparsification-error curve (AUSE) ([Ilg et al.
  2018](#ref-ilg2018uncertainty)) to test whether predicted uncertainty
  ranks actual errors.
- Cluster (sequence-level) bootstrap ([Efron and Tibshirani
  1993](#ref-efron1993bootstrap); [Field and Welsh
  2007](#ref-field2007clustered)) for confidence intervals.
- Holm’s procedure ([Holm 1979](#ref-holm1979)) for multiple
  comparisons.

# 3 Method

## 3.1 Task and representations

**Radar input.** Each frame uses a preprocessed cascaded-radar heatmap,
inherited unchanged from an earlier project on the same data:

- **Grid:** angle-resampled log power $`P\in[0,1]`$ and Doppler
  $`D\in[-1,1]`$ on a range × elevation × azimuth grid of 128 × 32 ×
  128, covering 0–7.59 m in range, ±78.3° in azimuth and ±73° in
  elevation.
- **Network input:** the two-channel tensor $`(P,\;P\cdot D)`$ of shape
  2 × 128 × 32 × 128. The Doppler channel is weighted by power, so empty
  cells carry no Doppler.
- **Elevation resolution:** the 32 elevation bins are interpolated far
  beyond the radar’s physical elevation resolution. We calculated it as
  about 16.6° (FOV_AUDIT.md).
- **Not a point cloud:** despite the proposal’s title, the input is a
  dense heatmap, not a radar point list. The classical baseline B0
  (§4.3) provides the sparse-point reference.

**LiDAR target.** The paired LiDAR scan comes from a 64-beam sensor with
a −16.2° to +17.1° vertical field of view. It is projected into the
radar frame as a spherical range image of 128 × 512 pixels.

- **Grid:** rows are linear in elevation over ±73° (1.15° per row);
  columns cover ±78.3° in azimuth (0.307° per column).
- **Pixel values:** each pixel keeps the nearest return within 7.59 m.
  It stores occupancy $`O\in\{0,1\}`$ and range normalised by 7.5897 m.
- **Synchronisation:** radar and LiDAR are paired by nearest timestamp:
  median \|Δt\| 23 ms, maximum 50 ms, no motion compensation. The radar
  runs at 5.0 Hz (measured), so the real-time deadline is 200 ms.

## 3.2 Observed-region supervision and evaluation

The LiDAR’s vertical field of view is much narrower than the radar’s
±73°. Only a band of 46 of the 128 rows (34.8 % of pixels) can ever
contain a LiDAR return. Within that band, an empty pixel may mean four
different things: free space beyond 7.59 m, no return at all, a sampling
hole between beams, or occlusion.

Treating every empty pixel as “free” would therefore train and score
models against labels that the LiDAR never measured. We instead label
every pixel of every frame as one of three classes (DATA_PROTOCOL.md):

- **OCCUPIED:** a LiDAR return within 7.59 m (13.4 % of training
  pixels).
- **FREE:** a return *beyond* 7.59 m that also passes a parallax check,
  because the LiDAR and radar origins are 0.22 m apart (5.0 %).
- **UNKNOWN:** everything else (81.7 %). Missing returns are never
  treated as free.

The **observed region** is $`V = \text{OCCUPIED}\cup\text{FREE}`$, about
20 % of the image.

**Use in training:**

- Occupancy losses are computed on $`V`$ only.
- Range and surface-normal losses are computed on OCCUPIED pixels only.
- On the prediction side, the Chamfer loss counts only predicted points
  inside $`V`$.

**Use at inference:** only a *static*, calibration-derived band mask is
applied to predictions. It is identical for every frame and every model.
Per-frame labels are never model inputs.

**Use in evaluation:**

- *Observed-region* (OR-) metrics compare GT OCCUPIED points with
  predicted points inside $`V`$.
- Next to them we always report the **unverifiable prediction fraction
  (UPF)**: the share of in-band predicted points that fall in UNKNOWN
  pixels.
- We also report the *original-protocol* metrics, which count every
  non-occupied pixel as empty.

These two diagnostics bound the OR-metrics from opposite sides.
OR-metrics ignore over-prediction into unobserved space; the original
metrics penalise it even where the prediction may be correct.

## 3.3 LiDAR autoencoder and latent

**Architecture.** The LiDAR autoencoder (AE-v1, 2.36 M parameters) is a
convolutional encoder–decoder with base width 32 and GroupNorm + SiLU
blocks.

- **Encoder:** a 2 × 128 × 512 input (occupancy, normalised range)
  passes through three stride-2 stages to a `tanh`-bounded latent
  $`z\in[-1,1]^{4\times16\times64}`$, 32× fewer values than the image.
- **Decoder:** bilinear up-sampling to occupancy logits and a sigmoid
  range map, 1.18 M parameters and 6.05 GMAC.

**Training.** We trained the AE once, on the training split, for 20 k
steps (batch 32, AdamW at 2 × 10⁻⁴, fp32). Its loss uses the masked
recipe above:

- binary cross-entropy + Tversky (α = 0.3, β = 0.7) on $`V`$;
- range Huber (×5) and normal loss (×0.2) on OCCUPIED pixels.

**Hole filling.** The encoder input is hole-filled: sampling holes with
an occupied 8-neighbour receive the mean neighbour range. This keeps the
fixed beam pattern of the sensor out of the latent target. Hole filling
is used on the ground-truth side only.

**Validation quality.** The AE reconstructs observed geometry almost
perfectly: OR-IoU 0.999 and range MAE 0.079 m over the full validation
split.

**Frozen.** After this, the AE is frozen. Latents are standardised per
channel with training-set statistics.

**Accepted deviation.** A pre-registered latent-robustness check failed:
filling holes changes the latent by 23.6 %, against a 5 % target. It was
accepted as a documented deviation, because training targets are always
encoded from the hole-filled input (GATE_A_REPORT.md).

## 3.4 Radar encoder and tiny U-Net denoiser

Figure 1 shows the pipeline; all details are from the code
(`radar_ldm/models.py`).

<figure>
<img src="../figures/out/F01_architecture.png" style="width:100.0%"
alt="Figure 1. Radar-to-LiDAR latent diffusion pipeline (schematic). Solid arrows: inference with one DDIM step. Dashed arrows: training only. Regression-S is the same network with a zero latent input and a fixed timestep." />
<figcaption aria-hidden="true"><strong>Figure 1.</strong> Radar-to-LiDAR
latent diffusion pipeline (schematic). Solid arrows: inference with one
DDIM step. Dashed arrows: training only. Regression-S is the same
network with a zero latent input and a fixed timestep.</figcaption>
</figure>

**Radar encoder (0.50 M parameters, 4.68 GMAC).**

1.  Three Conv3D stages with 16, 32 and 64 channels. Each stage has two
    3×3×3 convolutions with GroupNorm and SiLU. The first convolution of
    each stage has stride (2,2,2), (2,1,1) and (2,1,1) over (range,
    elevation, azimuth), giving 64 × 16 × 16 × 64.
2.  A **learned range collapse**: a Conv3D whose kernel spans all 16
    remaining range bins, producing a 64 × 16 × 64 elevation–azimuth map
    aligned with the latent grid.
3.  Two stride-2 Conv2D layers that complete a three-level pyramid (64 ×
    16 × 64, 128 × 8 × 32, 128 × 4 × 16).

The encoder runs once per frame, and its features are reused at every
sampling step.

**Denoiser.** A U-Net ([Ronneberger et al.
2015](#ref-ronneberger2015unet)) of width $`w`$ operates on the 4 × 16 ×
64 latent.

- **Levels:** 16 × 64 ($`w`$), 8 × 32 ($`2w`$) and 4 × 16 ($`2w`$)
  channels.
- **Blocks:** two ResBlocks per level on the way down and three on the
  way up, with GroupNorm ([Wu and He 2018](#ref-wu2018groupnorm)) and
  SiLU throughout.
- **Middle:** ResBlock, 4-head self-attention ([Vaswani et al.
  2017](#ref-vaswani2017attention)) over the 64 tokens at 4 × 16,
  ResBlock.
- **Timestep:** the timestep $`t`$ is embedded sinusoidally (dimension
  $`w`$) and passed through an MLP ($`w\to4w\to4w`$). It modulates every
  ResBlock by FiLM-style scale and shift ([Perez et al.
  2018](#ref-perez2018film)).
- **Radar injection:** after each encoder level, the radar feature of
  matching resolution is added through a **zero-initialised 1×1
  convolution** ([Zhang et al. 2023](#ref-zhang2023controlnet)), so the
  radar has no effect at initialisation.

**Sizes.** Tiny-S uses $`w=32`$ (1.61 M denoiser parameters, 0.31 GMAC
per step) and Tiny-L uses $`w=128`$ (25.3 M). Total inference parameters
(encoder + denoiser + AE decoder) are 3.29 M for Tiny-S and 27.0 M for
Tiny-L.

## 3.5 Diffusion objective, noise schedule and sampling

**Forward process.** Gaussian diffusion acts on the standardised latent
$`z_0`$ with $`T=1000`$:
``` math
q(z_t\mid z_0)=\mathcal N\!\big(\sqrt{\bar\alpha_t}\,z_0,\;(1-\bar\alpha_t)\,I\big).
```
We implemented the linear schedule ($`\beta_t\in[10^{-4},0.02]`$) ([Ho
et al. 2020](#ref-ho2020ddpm)) and the cosine schedule ($`s=0.008`$,
$`\beta_t\le0.999`$) ([Nichol and Dhariwal
2021](#ref-nichol2021improved)). Every trained model uses the **cosine**
schedule.

**Parameterisation.** The denoiser predicts the clean latent,
$`\hat z_0=f_\theta(z_t,t,\text{radar})`$ (x₀-parameterisation).
ε-prediction is implemented but was not trained (§7).

**Training loss.** Timesteps are drawn uniformly,
$`t\sim\mathcal U\{0,\dots,999\}`$. The loss is
``` math
\mathcal L=\lambda_{\text{lat}}\,\|\hat z_0-z_0\|^2_{\text{band rows}}+\mathcal L_{\text{BCE}}+\mathcal L_{\text{Tversky}}+5\,\mathcal L_{\text{Huber}}+0.2\,\mathcal L_{\text{normal}}+0.1\,\mathcal L_{\text{Chamfer}},
```
with $`\lambda_{\text{lat}}=1`$.

- **Latent term:** restricted to the 6 latent rows that overlap the
  static LiDAR band. The other rows encode only unobservable image
  regions.
- **Geometry terms:** computed on the frozen AE decoder’s output for
  $`\hat z_0`$, with the masks of §3.2.
- **Truncated Chamfer:** uses fixed-size sets of 2 048 predicted and 2
  048 GT points, truncated at 1 m. The fixed size keeps tensor shapes
  static, as XLA requires.

**Sampling.** We implemented DDPM ancestral sampling, which uses the
posterior $`q(z_{t-1}\mid z_t,\hat z_0)`$ with fixed-small variance, and
DDIM with η = 0 and “trailing” timestep spacing ([Song et al.
2021](#ref-song2021ddim); [Lin et al. 2024](#ref-lin2024flawed)). Both
were unit-tested against the `diffusers` schedulers (13 of 13 CPU tests
pass).

With trailing spacing, a 1-step DDIM budget evaluates the network once,
at $`t=999`$ on pure noise $`z_T\sim\mathcal N(0,I)`$. Because the model
is x₀-parameterised, this one step returns $`\hat z_0`$ directly. The
deployed sampler is therefore one network call, followed by
un-standardisation, the AE decoder, the static band mask, the occupancy
threshold τ\* and back-projection to 3-D points.

**Source of randomness.** Different initial noise $`z_T`$ gives
different samples. We use that spread as an uncertainty estimate (§4.5).

## 3.6 Regression-S: an architecture-matched deterministic baseline

Regression-S isolates the effect of the diffusion formulation. It shares
with Tiny-S:

- the code path, encoder, $`w=32`$ U-Net and frozen AE decoder;
- the losses and their weights;
- the optimiser, steps, EMA and data.

It differs only in its inputs: the latent input is always zero and the
timestep is fixed at $`t=999`$. The network is therefore a deterministic
radar-to-$`z_0`$ regressor. Its parameter count and per-frame compute
are identical to Tiny-S DDIM-1. The only differences are the training
inputs (noisy $`z_t`$ at random $`t`$ versus none) and the stochastic
test-time input.

# 4 Experimental Setup

## 4.1 Dataset and splits

We use the cascaded-radar sequences of ColoRadar ([Kramer et al.
2022](#ref-kramer2022coloradar)):

- **Size:** 52 sequences from 7 environments (named arpg_lab,
  ec_hallways, edgar_army, edgar_classroom, aspen, outdoors and
  longboard in the dataset), 42 710 synchronized frames.
- **Splits:** the sequence-level split from the earlier project is kept
  unchanged, because SD2-Radar-Large was trained on it: 36 / 8 / 8
  sequences for train / validation / test.
- **Duplicate exclusion:** blocks of duplicated radar frames are
  excluded (634 frames in total). This leaves **29 532 / 5 176 / 7 368**
  frames (29 633 / 5 195 / 7 882 before exclusion).

**Use of the validation split.**

- The 512-frame *selection subset* (every ⌊N/512⌋-th frame) is used to
  choose thresholds.
- The other **4 664** frames are the *held-out validation* set for model
  comparisons.

**Imbalance.** Validation contains no longboard sequence. Test contains
three (longboard runs 4, 5, 7), together with arpg_lab run 1,
ec_hallways runs 2–3, aspen run 8 and outdoors run 5.

## 4.2 Models

| Model | What it is | Parameters \[C\] | GMAC/frame \[C\] | Seeds |
|----|----|----|----|----|
| **Tiny-S** (main) | latent diffusion, $`w=32`$, x₀, cosine; DDIM-1 deployed, DDIM-5 secondary | 3.29 M | 11.05 (DDIM-1) | 3 |
| **Regression-S** | same network, zero input, fixed $`t`$ | 3.29 M | 11.05 | 3 |
| **Tiny-L** | latent diffusion, $`w=128`$ | 27.0 M | 15.67 (DDIM-1) | 1 |
| **SD2-Radar-Large** | SD2-initialized single-step radar predictor (reference) | 925.5 M | 101.07 | 1 (fixed weights) |
| **B0 CFAR** | classical detector on the same heatmap | – | – | – |

**Table 1.** Models compared. \[C\] = calculated with a FLOP counter at
batch 1 (MAC = FLOP/2); not measured on hardware.

**SD2-Radar-Large** is a previously trained model from an earlier
project, used here for evaluation only, with its weights unmodified.

- **Components:** the Stable Diffusion 2 base U-Net (867.6 M parameters)
  ([Rombach et al. 2022](#ref-rombach2022ldm); [Stability AI
  2022](#ref-sd2base)), fine-tuned for radar; a 55.4 M range-token
  Conv3D radar conditioner with ControlNet-style residuals; and its own
  older LiDAR autoencoder, trained on *unmasked* labels.
- **Training:** fine-tuned on GPU on the same `splits.json` before this
  course, with a Lotus-style recipe ([He et al. 2025](#ref-he2025lotus))
  at a **fixed timestep $`t=999`$ and a single forward pass**.
- **What it is not:** a multi-step diffusion sampler. Step budgets do
  not apply to it.
- **How it was evaluated:** we re-evaluated it on TPU under our
  protocol. No earlier numbers are reused.

**Tiny-M** ($`w=64`$) was planned but never trained.

## 4.3 Classical baseline (B0)

B0 is an ordered-statistic CFAR detector ([Rohling
1983](#ref-rohling1983cfar)) applied along range on the same heatmap,
followed by azimuth peak picking.

- **Detector:** 8 training and 2 guard cells on each side of the cell
  under test; threshold = the 12th smallest of the 16 training values +
  α in the log domain.
- **Selection:** α = 0.08, minimum range 0.5 m, chosen from 60 settings
  by maximum OR-F on the 512 selection frames.

B0 is a geometric reference (“what the radar gives”) and not a lower
bound.

## 4.4 Training

Every diffusion and regression model was trained on one TPU v6e chip
with the same settings:

- **Optimiser:** AdamW ([Loshchilov and Hutter
  2019](#ref-loshchilov2019adamw)) at learning rate 2 × 10⁻⁴, weight
  decay 0.01.
- **Schedule:** 1 000 warm-up steps, then cosine decay to 10 % of the
  peak learning rate.
- **Length:** batch 32 for 30 000 steps, about 32.5 epochs.
- **Numerics and stability:** fp32, gradient clipping at 1.0.
- **EMA:** decay 0.999, started at step 1 000. **EMA weights are used
  for every evaluation.**

The AE latents of the training targets are cached. Tiny-S trains at
about 0.23 s per step (measured).

**Deviations from the plan.**

- The plan set Tiny-L’s learning rate to 1 × 10⁻⁴; Tiny-L was trained at
  2 × 10⁻⁴, like the other models.
- bf16 was planned but replaced by fp32 after bf16 diverged during AE
  training.

**Seeds.** Seeds 0–2 were trained for Tiny-S and Regression-S, seed 0
for Tiny-L. Tiny-S seed 0 used a different, non-capturable AdamW
implementation path. The update rule is the same, and the paths differ
in floating-point rounding only. Seeds 1–2 of Tiny-S and all
Regression-S training (seed 0 from its step-6 300 resume onward) used
the capturable path (§7).

## 4.5 Metrics

All metrics are computed per frame, then averaged.

**Primary, observed-region metrics (all frames).** GT points are the
OCCUPIED pixels. Predicted points are pixels with occupancy probability
≥ τ inside $`V`$, back-projected with their predicted range.

- **OR-Chamfer:**
  $`\tfrac12\big(\overline{d(p,G)}+\overline{d(g,P)}\big)`$, unsquared
  Euclidean, in metres.
- **OR-HD95:** the larger of the two directed 95th percentiles.
- **OR-F@0.25 m:** $`2PR/(P+R)`$.
- **OR-IoU:** on $`V`$.
- **Range MAE:** on all GT-occupied pixels, using the predicted range
  regardless of predicted occupancy.
- **Empty predictions:** a frame with no predicted point receives a
  penalty of 7.59 m and F = 0. No such frame occurred for any learned
  model.

**Diagnostics.** UPF and the original-protocol metrics (unmasked Chamfer
etc.).

**Claim C metrics** (CLAIM_C_PROTOCOL_ADDENDUM.md):

- **BR-MAE**, the range MAE over boundary pixels. Boundary pixels are
  GT-occupied pixels within a 5 × 5 dilation of GT range jumps \> δ =
  0.5 m or of occupied/FREE edges. The masks are identical for every
  model, and the metric is τ-free.
- **Uncertainty**, from $`K=8`$ DDIM-1 draws per frame with different
  $`z_T`$. For each frame we compute the per-pixel standard deviation of
  predicted range and compare it with the deployed draw’s absolute range
  error:
  - Spearman ρ;
  - the AUSE ratio, i.e. the area under the sparsification-error curve
    divided by that of random removal (1 = random, 0 = oracle) ([Ilg et
    al. 2018](#ref-ilg2018uncertainty)).

**Threshold.** For each model, sampler and seed, τ\* maximises mean OR-F
on the 512 selection frames over a grid from 0.30 to 0.70. The result
was τ\* = 0.70 for every entry; it is applied unchanged to held-out
validation, test and the radar controls.

**Radar controls.** We replace the radar with zeros, or with a radar
frame from another sequence (“shuffled”). On test, the controls use a
fixed 960-frame subset.

## 4.6 Statistics

**Unit of variation.** The independent units are the 8 sequences of a
split and the training seeds. Frames and pixels are never treated as
independent.

**Confidence intervals** use a percentile sequence-cluster bootstrap
with 2 000 resamples:

- **Per seed:** a paired bootstrap on identical frames.
- **Pooled over seeds:** a two-stage bootstrap. Sequences are resampled
  and shared by both models; seeds are resampled independently per
  model.

**Decision rules.**

- **Criterion A** is met only if every clause’s 95 % CI lies entirely on
  the passing side.
- **Claim C** is “Supported” if either (a) at least one of OR-Chamfer,
  OR-HD95 and BR-MAE has a pooled CI entirely in Tiny-S’s favour, or (b)
  the uncertainty is informative: mean ρ ≥ 0.3, the ρ CI excludes 0, and
  the upper CI bound of the AUSE ratio is \< 0.8.
- **Multiplicity:** we report Holm adjustment over the three geometry
  tests and Holm/Bonferroni adjustment over all four success paths
  ([Holm 1979](#ref-holm1979)).
- **Non-significance is not equivalence.** A CI that contains 0 is never
  read as equivalence, because no equivalence margin was defined.

## 4.7 Locked one-time test procedure

The test split was blocked in code until a lock file existed. Before any
test frame was read:

- **Freeze:** checkpoints, AE, sampler (DDIM-1, η = 0, trailing, EMA,
  noise seed 1234), τ\*, metric code and decision rules were frozen in a
  machine-readable file with SHA-256 hashes of 40 local files
  (`review/FINAL_TEST_FREEZE.json`).
- **Lock:** after explicit approval, a lock file bound to the freeze
  hash was committed (`TEST_LOCK.json`).

**Execution.** The test then ran once, on 2026-11-15:

- one TPU v6e-1 session of 1.63 h, with 16/16 evaluation and control
  runs exiting cleanly;
- a local CPU pass for Claim C, B0 and the analysis.

Every checkpoint hash was verified on the TPU before use, and no test
output was opened until all runs had finished. **Nothing was selected,
tuned or re-run on test.**

## 4.8 Latency measurement

Latency was measured end to end in fp32 on one TPU v6e chip at batch 1.
The measurement covers radar encoding, all denoiser calls, AE decoding
and the copy to the host. Compilation was excluded. Each figure is the
median of 50 timed calls after 5 warm-up calls; batch 32 used 20 timed
calls.

Latency does not depend on the data split, so it was measured on a
validation frame and not re-measured on test. Throughout, \[M\] marks
measured numbers and \[C\] calculated ones; no estimated latency appears
in any table.

# 5 Results

## 5.1 Main test results

| Model | OR-CD (m) ↓ | OR-F@0.25 ↑ | OR-IoU ↑ | OR-HD95 (m) ↓ | Range MAE (m) ↓ | UPF ↓ | Unmasked CD (m) ↓ |
|----|----|----|----|----|----|----|----|
| B0 CFAR (classical) | 0.999 | 0.206 | 0.038 | 2.69 | – | 0.51 | 1.34 |
| Regression-S (3 seeds) | 0.297 (0.293–0.301) | 0.669 | 0.847 | 1.230 | 0.675 | 0.32 | 1.06 |
| **Tiny-S DDIM-1** (3 seeds, deployed) | 0.299 (0.297–0.302) | 0.673 | 0.850 | 1.234 | 0.614 | 0.28 | 1.08 |
| Tiny-S DDIM-5 (3 seeds) | 0.314 (0.308–0.326) | 0.651 | 0.830 | 1.288 | 0.746 | 0.29 | 1.05 |
| Tiny-L DDIM-1 (1 seed) | **0.284** | 0.692 | **0.855** | **1.184** | 0.597 | 0.28 | 1.06 |
| SD2-Radar-Large (1 step) | 0.289 | **0.695** | 0.810 | 1.256 | **0.574** | **0.17** | **0.30** |

**Table 2.** One-time test results on 7 368 frames from 8 sequences.
Each model is scored at its frozen τ\* = 0.70. Three-seed rows show seed
means, with the seed range for OR-CD in parentheses. 95 %
sequence-bootstrap CIs per row are in
`figures/data/F27T_final_table.csv`; they are wide (about ±0.05 m for
OR-CD) because sequences differ, which is why models are compared with
*paired* tests (§5.2–5.4). The empty-prediction rate was 0 for every
model. OR = observed region.

**Radar is used.** Every learned model reconstructs observed geometry
about 3.4× better than the CFAR detector applied to the same heatmap
(OR-Chamfer 0.28–0.30 m vs 1.00 m).

The radar controls (Table 3) confirm that every model depends on its
radar input:

- **Zero radar:** OR-Chamfer rises to 1.02–4.15 m.
- **Shuffled radar:** OR-Chamfer rises to 1.32–1.38 m.
- **Proposal criterion:** radar Chamfer ≤ 0.5 × control Chamfer holds
  for every model and seed. With correct radar, the full-test Chamfer is
  0.28–0.30 m.

| Model                      | Zero radar         | Shuffled radar     |
|----------------------------|--------------------|--------------------|
| Regression-S s0 / s1 / s2  | 1.62 / 2.46 / 4.15 | 1.32 / 1.32 / 1.33 |
| Tiny-S DDIM-1 s0 / s1 / s2 | 3.37 / 1.02 / 1.71 | 1.35 / 1.35 / 1.35 |
| Tiny-L DDIM-1              | 2.98               | 1.34               |
| SD2-Radar-Large            | 1.26               | 1.38               |

**Table 3.** Radar controls on test: OR-Chamfer (m) at τ\* = 0.70 on the
fixed 960-frame test subset. Zero-radar inputs produce a few empty
frames (up to 5.6 %), which receive the 7.59 m penalty.

**Test is harder than validation.** OR-Chamfer is 0.06–0.07 m higher
than on held-out validation for every learned model (Appendix B). The
model ordering is essentially unchanged. The likely cause is the three
longboard sequences, which exist only in the test split.

## 5.2 Criterion A: Tiny-S versus SD2-Radar-Large

<figure>
<img src="../figures/out/F28T_criterion_a_test.png" style="width:100.0%"
alt="Figure 2. Pre-registered criterion A on the test split. A1: OR-Chamfer ratio and OR-F difference of Tiny-S (DDIM-1) against SD2-Radar-Large, per seed (paired sequence bootstrap) and pooled over 3 seeds (two-stage bootstrap). A3: Chamfer improvement of Tiny-L over Tiny-S. Dashed lines: pass thresholds and falsification thresholds. A clause is met only if its 95 % CI lies entirely on the passing side." />
<figcaption aria-hidden="true"><strong>Figure 2.</strong> Pre-registered
criterion A on the test split. A1: OR-Chamfer ratio and OR-F difference
of Tiny-S (DDIM-1) against SD2-Radar-Large, per seed (paired sequence
bootstrap) and pooled over 3 seeds (two-stage bootstrap). A3: Chamfer
improvement of Tiny-L over Tiny-S. Dashed lines: pass thresholds and
falsification thresholds. A clause is met only if its 95 % CI lies
entirely on the passing side.</figcaption>
</figure>

| Clause | Quantity | Test \[95 % CI\] | Threshold | Verdict | Validation |
|----|----|----|----|----|----|
| A1 | OR-CD ratio Tiny-S / SD2 | 1.033 \[0.992, 1.061\] | ≤ 1.15 | met | 1.006 \[0.968, 1.041\] |
| A1 | OR-F difference Tiny-S − SD2 | −0.022 \[−0.039, −0.005\] | ≥ −0.05 | met | −0.016 \[−0.030, −0.005\] |
| A2 | GMAC ratio SD2 / Tiny-S \[C\] | 9.1× | ≥ 5× | met | same |
| A2 | Parameter ratio SD2 / Tiny-S \[C\] | 281× | ≥ 100× | met | same |
| A3 | Chamfer improvement Tiny-L over Tiny-S | 5.0 % \[3.3, 6.7\] | \< 10 % | met | 7.7 % \[5.4, 9.5\] |

**Table 4.** Criterion A (REVISED_RESEARCH_PLAN §1; decision rule frozen
before test access). Tiny-S is the 3-seed mean.

**All three clauses are met on test (Figure 2, Table 4).**

- **A1, per seed:** the Chamfer ratio is 1.027, 1.029 and 1.043, and
  every per-seed F-score difference has a CI inside the −0.05 margin.
- **Interpretation:** the 3.3 M-parameter model is close to the 925 M
  reference on observed geometry, but it is not better. SD2’s F-score
  advantage of 0.022 is significant, although inside the pre-registered
  margin.
- **Margin narrowed on test:** Tiny-S is somewhat further behind SD2 on
  test than on validation (ratio 1.033 vs 1.006).

**Qualifications for A3:**

- Tiny-L has one seed, so its own seed variation is not in the A3
  interval.
- Tiny-L is the most accurate model on most observed-region metrics, but
  it is only 34× smaller than SD2, so by A2 it is not a lightweight
  model. The criterion is passed by Tiny-S, not by Tiny-L.
- Tiny-M was not trained, so the scaling curve has only two points.

## 5.3 Efficiency and the quality–latency trade-off

| Model | Params (M) \[C\] | GMAC/frame \[C\] | Batch-1 latency, median / p95 (ms) \[M\] | Batch-32 per frame (ms) \[M\] | Peak device memory (GB) \[M\] |
|----|----|----|----|----|----|
| Regression-S | 3.29 | 11.05 | 14.1 / 14.3 | 2.05 | 0.43 |
| **Tiny-S DDIM-1** | 3.29 | 11.05 | **14.9 / 15.1** | **2.05** | 0.92 |
| Tiny-S DDIM-5 | 3.29 | 12.31 | 47.5 / 47.7 | – | 0.92 |
| Tiny-L DDIM-1 | 27.0 | 15.67 | 14.7 / 14.8 | 2.26 | 1.63 |
| Tiny-L DDIM-5 | 27.0 | 35.42 | 47.2 / 47.4 | – | 1.63 |
| SD2-Radar-Large | 925.5 | 101.07 | 58.6 / 58.8 | 7.65 | ≤ 5.86\* |

**Table 5.** Efficiency on one TPU v6e chip (fp32, end to end, compile
excluded). \[M\] = measured; \[C\] = calculated. \*SD2’s peak memory was
measured after Tiny-S in the same process and is an upper bound. B0 runs
on the CPU and was not timed.

**Latency against the deadline and against SD2.**

- **Deadline:** every model runs far inside the 200 ms radar period.
- **Speed-up:** Tiny-S DDIM-1 is 3.9× faster than SD2 at batch 1 and
  3.7× faster at batch 32 \[M\].
- **Why the speed-up is smaller than the compute ratio:** this is well
  below the 9.1× GMAC ratio. At this model size, per-call overhead
  rather than arithmetic dominates TPU time. Measured Tiny-S components
  are 2.16 ms for the radar encoder, 7.60 ms for one denoiser call and
  2.83 ms for the AE decoder.
- **Cost of extra steps:** each additional DDIM step adds about 8.5 ms.
  This is derived from the DDIM-1 and DDIM-5 measurements. Further
  measured end-to-end latencies for Tiny-S are 22.8 ms (DDIM-2), 90.8 ms
  (DDIM-10) and 430 ms (DDIM-50); DDPM-1000 was not timed.

**Sub-millisecond differences are not meaningful.** At batch 1,
Regression-S, Tiny-S and Tiny-L all take 14.1–14.9 ms despite a 1.4×
compute difference.

<figure>
<img src="../figures/out/F27T_final_test_pareto.png"
style="width:100.0%"
alt="Figure 3. Test quality versus measured TPU v6e-1 latency at batch 1 (left) and calculated GMAC per frame (right). Filled markers are Pareto-optimal in that panel; three-seed models show the seed mean with min–max bars. SD2-Radar-Large is dominated in both panels. Latency differences among Regression-S, Tiny-S DDIM-1 and Tiny-L DDIM-1 (14.1–14.9 ms) are not meaningful at batch 1." />
<figcaption aria-hidden="true"><strong>Figure 3.</strong> Test quality
versus measured TPU v6e-1 latency at batch 1 (left) and calculated GMAC
per frame (right). Filled markers are Pareto-optimal in that panel;
three-seed models show the seed mean with min–max bars. SD2-Radar-Large
is dominated in both panels. Latency differences among Regression-S,
Tiny-S DDIM-1 and Tiny-L DDIM-1 (14.1–14.9 ms) are not meaningful at
batch 1.</figcaption>
</figure>

**Pareto front (Figure 3).**

- SD2-Radar-Large is dominated in both views.
- Against compute, Regression-S/Tiny-S (11 GMAC) and Tiny-L (16 GMAC)
  form the front.
- Tiny-L DDIM-1 has the best quality on the front, at a modest extra
  compute cost.
- Five DDIM steps cost about 3× the latency and give *worse* geometry.

## 5.4 Claim C: is the diffusion formulation useful?

| Test (Tiny-S DDIM-1 − Regression-S, pooled over 3 + 3 seeds) | Difference \[95 % CI\] | p | Result | Validation |
|----|----|----|----|----|
| OR-Chamfer (τ\*) | +0.0015 \[−0.0085, +0.0155\] m | 0.83 | no established difference | −0.0054 \[−0.0118, +0.0005\] m |
| OR-HD95 (τ\*) | +0.003 \[−0.034, +0.046\] m | 0.87 | no established difference | n.s. |
| Boundary range MAE, δ = 0.5 m | **−0.060 \[−0.085, −0.034\] m** | 0.0005 | Tiny-S better | −0.055 \[−0.091, −0.023\] m |
| Uncertainty: Spearman ρ(std, abs. error) | **0.425 \[0.385, 0.457\]** | 0.0005 (one-sided) | informative (≥ 0.3) | 0.429 \[0.406, 0.455\] |
| Uncertainty: AUSE / random | **0.489 \[0.446, 0.537\]** | 0.0005 | informative (upper bound \< 0.8) | 0.462 \[0.432, 0.496\] |

**Table 6.** Claim C on test (frozen addendum; two-stage bootstrap over
sequences and seeds; p-values are bootstrap p-values with a floor of
1/2000). BR-MAE uses the 7 360 test frames with a non-empty boundary
region.

**Verdict on test: Supported.** It was also supported on validation.

**Overall geometry.**

- Tiny-S and Regression-S are not distinguishable on OR-Chamfer or
  OR-HD95.
- Individually, seed 0 of Tiny-S has a *higher* HD95 than seed 0 of
  Regression-S (+0.018 m, CI \[+0.004, +0.037\]). The other seeds and
  the pooled estimate are not significant.
- Pooled over seeds, Tiny-S has a lower whole-image range MAE (−0.060 m,
  CI \[−0.082, −0.038\]) and a lower UPF (−0.044, CI \[−0.113, −0.010\])
  (Appendix Figure C1).

**Boundary error.**

- Tiny-S’s range error near depth discontinuities and occupied/free
  edges is lower in every seed (−0.058, −0.064 and −0.057 m) and in all
  24 sequence–seed pairs.
- The result also holds with δ = 0.25 m and δ = 1 m (sensitivity
  analyses).
- **It is not boundary-specific.** The relative boundary gain (7.1–7.8
  %) is no larger than Tiny-S’s whole-image range-MAE gain (8.1–10.4 %).
  We attribute it to generally better range prediction.
- With 5 DDIM steps, the boundary result reverses: +0.081 m \[+0.046,
  +0.130\], worse than regression.

**Uncertainty.**

- **Ranking:** the per-pixel spread of 8 one-step samples ranks the
  deployed sample’s range errors well above chance. Mean ρ is 0.425, and
  removing the most uncertain pixels first reduces the error about
  halfway towards the oracle ordering (AUSE ratio 0.49).
- **Consistency:** this holds in every sequence and seed (per-pair ρ
  0.30–0.50, worst AUSE ratio 0.64).
- **Diagnostic:** using only the 7 non-deployed draws gives ρ = 0.416.
- **Invalid frames:** only 3 of the 22 104 frame–seed pairs are invalid
  under the frozen degeneracy rule.
- **Ranking, not calibration:** we did not test whether the spread is
  calibrated in metres. Regression-S, being deterministic, has no such
  signal.

**Multiplicity.** Holm over the three geometry tests rejects only the
boundary test (adjusted p 0.0015). Holm and Bonferroni over all four
success paths reject the boundary and uncertainty tests (adjusted p
0.002 each). The verdict is the same under every correction.

<figure>
<img src="../figures/out/F26T_claim_c_full_test.png"
style="width:100.0%"
alt="Figure 4. Claim C on the test split. Left: Tiny-S DDIM-1 minus Regression-S per seed and pooled (diamonds) for OR-Chamfer, OR-HD95 and boundary range MAE (δ = 0.5 m primary; starred δ values are sensitivity analyses). Middle: per-frame Spearman ρ between sample spread and deployed-draw error, and AUSE ratio (filled: K = 8; outline: 7 non-deployed draws). Right: per-sequence means. Dashed lines: frozen criteria." />
<figcaption aria-hidden="true"><strong>Figure 4.</strong> Claim C on the
test split. Left: Tiny-S DDIM-1 minus Regression-S per seed and pooled
(diamonds) for OR-Chamfer, OR-HD95 and boundary range MAE (δ = 0.5 m
primary; starred δ values are sensitivity analyses). Middle: per-frame
Spearman ρ between sample spread and deployed-draw error, and AUSE ratio
(filled: K = 8; outline: 7 non-deployed draws). Right: per-sequence
means. Dashed lines: frozen criteria.</figcaption>
</figure>

## 5.5 Sampling steps

**Test.** More DDIM steps hurt on test for both Tiny-S and Tiny-L (Table
2):

- **Tiny-S:** DDIM-5 is worse than DDIM-1 on OR-Chamfer (+0.016 m), OR-F
  (−0.022) and range MAE (+0.13 m).
- **Tiny-L:** DDIM-5 is worse than DDIM-1 on OR-Chamfer (+0.009 m).

**Validation diagnostic** (Appendix C, Figure C2; Tiny-S seed 0, 512
frames):

- Quality falls monotonically from DDIM-1 to DDIM-10 (OR-Chamfer +0.020
  m at 10 steps), and stochastic sampling (η = 1) does not recover it.
- The x₀-prediction error on the 6 supervised latent rows *rises* with
  every additional step (0.546 → 0.743 → 0.802 for DDIM-1/5/10).
- A plausible explanation is that the model is most accurate at
  $`t=999`$. At that timestep it has learned a near-deterministic
  mapping from radar to latent; at intermediate timesteps its own
  earlier predictions feed back as inputs. We did not test this
  explanation further.

**Not tested.** DDPM-1000 and DDIM-50 quality were never run. The
pre-registered sampler comparison (Claim B) is therefore only partly
tested.

## 5.6 Qualitative examples (validation only)

<figure>
<img src="../figures/out/F29_validation_gallery.png"
style="width:100.0%"
alt="Figure 5. Range images on pre-listed validation frames (no test data), cropped to the 46-row LiDAR band, at τ* = 0.70. In each block the top strip is the LiDAR ground truth; the others are Regression-S, Tiny-S DDIM-1, Tiny-L and SD2-Radar-Large. White background = LiDAR-observed and scored; light grey = never observed by the LiDAR (not scored, counted in UPF). The frames are the first listed frame of each scene in a gallery list fixed before any result existed; all 8 listed frames are in Appendix Figure C3." />
<figcaption aria-hidden="true"><strong>Figure 5.</strong> Range images
on pre-listed <em>validation</em> frames (no test data), cropped to the
46-row LiDAR band, at τ* = 0.70. In each block the top strip is the
LiDAR ground truth; the others are Regression-S, Tiny-S DDIM-1, Tiny-L
and SD2-Radar-Large. White background = LiDAR-observed and scored; light
grey = never observed by the LiDAR (not scored, counted in UPF). The
frames are the first listed frame of each scene in a gallery list fixed
before any result existed; all 8 listed frames are in Appendix Figure
C3.</figcaption>
</figure>

The test predictions were not rendered, because qualitative test figures
would require reading test labels again. Figure 5 therefore uses the
eight validation “gallery” frames whose raw outputs were saved during
the frozen validation evaluations. The gallery list was fixed in the
launch scripts before any result existed: every 64th frame of the
selection subset.

Three patterns are visible:

1.  **Similar observed geometry.** All learned models recover the
    observed walls, floors and openings at similar ranges, with
    per-frame OR-Chamfer within a few centimetres of each other.
2.  **Over-prediction into unobserved directions.** Our models fill
    large unobserved regions (light grey), for example the left part of
    the classroom frame, with smooth, plausible surfaces.
    SD2-Radar-Large predicts far less there and reproduces the LiDAR’s
    beam and hole pattern. This is the UPF gap of Table 2, and it is why
    SD2 is much better under the unmasked protocol.
3.  **Smoothing.** Fine structures, such as thin poles in the aspen
    frame, are smoothed by every model.

# 6 Discussion

**A small model is enough on observed geometry, not overall.**

- **Observed geometry:** with a radar-specific encoder and a
  task-specific 4 × 16 × 64 latent, a 3.3 M-parameter model gets within
  about 3 % of a 925 M SD2-initialized model on observed-region Chamfer.
  It does so at a fraction of the parameters, compute and memory, and at
  3.9× lower measured latency.
- **Supporting evidence:** this supports the proposal’s hypothesis that
  a LiDAR range image is largely determined by the radar measurement and
  does not need a billion-parameter image prior. Scaling the same family
  up 8× (Tiny-L) buys only 5 % more accuracy.
- **Caveat:** the conclusion holds only inside the observed region.
  SD2-Radar-Large leaves unobserved directions much emptier, and its
  unmasked Chamfer is about 3.5× lower. Our masked training removes the
  penalty for over-prediction into unobserved space, and the models use
  that freedom.
- **Implication:** which behaviour is preferable depends on the
  application. A planner that treats predicted surfaces as obstacles
  would see many unverified obstacles from our models.

**What diffusion contributes.**

- **Not more accurate:** a deterministic regressor with the same
  network, losses and compute matches Tiny-S on Chamfer and HD95. We
  therefore do not claim that diffusion is generally better than
  regression, even for this task.
- **Two measurable benefits.** First, Tiny-S has a lower range error,
  near boundaries and over the whole image. Second, the noise input
  gives, at almost no implementation cost, a sample spread that ranks
  errors. Pixels with the most spread can be down-weighted or rejected.
- **The cost:** the uncertainty needs several network calls. The 8 draws
  used here would cost about 8 denoiser calls, which we did not
  benchmark as a batch.
- **How the model behaves:** with one DDIM step, Tiny-S is effectively a
  regressor that was trained on noisy inputs at all timesteps and
  conditioned on random noise at test time. The training procedure,
  rather than iterative refinement, appears to be what helps. More steps
  hurt.

**Why more steps hurt.** The proposal expected a classic
accuracy–latency trade-off over DDIM budgets. We found the opposite:
geometry degrades monotonically with more steps, and the error on the
supervised latent rows increases with every step. A strongly conditioned
task with a near-deterministic posterior may simply not benefit from
iterative refinement. Distillation-style one-step objectives ([Song et
al. 2023](#ref-song2023consistency)) or step-aware training could change
this, but we did not test them.

# 7 Limitations

**Evaluation scope.**

- **Observed region versus unmasked reconstruction.** OR-metrics score
  only LiDAR-observed directions within 7.59 m: about 20 % of the image,
  a vertical band of about 33–50°.
  - Our models place 27–38 % of their in-band points in directions the
    LiDAR never observed (UPF), against 17 % for SD2 on test.
  - Under the original unmasked protocol, SD2-Radar-Large is far better:
    Chamfer 0.30 m vs 1.02–1.12 m on test, and 0.23 vs 0.78–0.84 m on
    validation.
  - Regression-S seed 1 has an unusually high test UPF (0.38).
  - Every quality conclusion in this report is conditional on the
    observed-region protocol.
- **Unverifiable predictions.** We cannot tell whether predictions in
  UNKNOWN regions are correct, because no ground truth exists there. The
  qualitative figure shows that they are dense and smooth.
- **Threshold at the grid edge.** τ\* = 0.70 sits at the upper edge of
  the pre-registered grid for every model. We did not extend the grid
  after seeing results.

**Statistical power and implementation.**

- **Few independent units.** There are 8 test sequences and 8 validation
  sequences, 3 seeds for Tiny-S and Regression-S, and 1 for Tiny-L and
  SD2. Non-significant differences are not evidence of equivalence.
  Tiny-L’s seed variability is not in any interval.
- **Seed-0 optimizer implementation.** Tiny-S seed 0 used a
  non-capturable AdamW path; the other seeds used a capturable one. The
  update rule is identical. The seed effect cannot be separated from
  this difference, and seed 0 is the weakest Tiny-S seed on validation.
- **Partly post-hoc Claim C definitions.** Claim C and its thresholds
  were pre-registered. Its operational definitions (boundary region,
  BR-MAE, degeneracy rule, multiplicity analysis) were written after the
  seed-0 validation Chamfer/HD95 results were known. They were, however,
  frozen before any boundary or uncertainty result was computed, and the
  test confirms them under unchanged definitions.
- **Uncertainty ranking versus calibration.** The sampling spread ranks
  errors. Its calibration (for example, coverage of predicted intervals)
  was not evaluated.
- **Boundary improvements are not boundary-specific.** The boundary gain
  is no larger than the whole-image range gain.

**Sampling and baselines.**

- **DDIM-5 is worse than DDIM-1** on test and validation. DDIM-50 and
  DDPM-1000 quality were not evaluated, so the sampler study (Claim B)
  is incomplete.
- **Baselines.**
  - SD2-Radar-Large is a single, previously trained reference. It uses
    an older AE trained on unmasked labels and was not retrained under
    our protocol.
  - B0 is one CFAR configuration.
  - No published method could be compared numerically (§2).

**Data and timing.**

- **Data.** Radar and LiDAR are paired by nearest timestamp (up to 50
  ms) without motion compensation, so fast longboard motion can approach
  the 0.25 m F-score tolerance. The radar elevation resolution is coarse
  (about 2–3 resolution cells across the LiDAR band). The test split
  contains a scene type absent from validation.
- **Timing.** Latency is measured on a TPU v6e only, in fp32, at batch 1
  and 32. No embedded-hardware or bf16 timing was done.

**Proposed experiments that were not run.**

- The optional temporal multi-frame conditioning: 3 or 5 frames, pose
  alignment, learned fusion weights, frame dropout.
- The schedule and parameterisation ablations: linear schedule,
  ε-prediction.
- The elevation-collapse control.
- Tiny-M.
- The lite encoder and loss ablations.
- EMA versus raw weights.
- DDPM-1000 and DDIM-50 quality.
- DDPM sample grids.

The DDPM and ε code paths exist and are unit-tested, but no trained
model uses them. The full status is in the proposal-coverage checklist
(`report/PROPOSAL_COVERAGE_CHECKLIST.md`).

# 8 Conclusion

**Main finding.** A 3.3 M-parameter radar-conditioned latent diffusion
model, trained from scratch and sampled with a single DDIM step,
reconstructs LiDAR-observed geometry from one cascaded-radar frame
within the pre-registered margin of a 925 M SD2-initialized reference.

- **Accuracy:** OR-Chamfer 0.299 vs 0.289 m on a once-used test split.
- **Cost:** 281× fewer parameters, 9.1× fewer operations and 3.9× lower
  measured TPU latency.

**What diffusion adds.** Diffusion does not beat an architecture-matched
regressor on Chamfer or HD95. Its benefits are modest but consistent:
lower range errors, including near boundaries, and a sampling spread
that ranks errors. More sampling steps hurt.

**What limits the result.** The main limitation is the evaluation
domain. Outside LiDAR-observed directions our models over-predict, and
the large reference is far better under the unmasked protocol.

**Future work.**

- Supervision that penalises unverified surfaces, for example weak
  negatives from LiDAR beams without returns.
- The untested temporal conditioning.
- Calibrated uncertainty.

# References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-efron1993bootstrap" class="csl-entry">

Efron, Bradley, and Robert J. Tibshirani. 1993. *An Introduction to the
Bootstrap*. Vol. 57. Monographs on Statistics and Applied Probability.
Chapman & Hall.

</div>

<div id="ref-fan2017psgn" class="csl-entry">

Fan, Haoqiang, Hao Su, and Leonidas J. Guibas. 2017. “A Point Set
Generation Network for 3D Object Reconstruction from a Single Image.”
*IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*,
2463–71. <https://doi.org/10.1109/CVPR.2017.264>.

</div>

<div id="ref-field2007clustered" class="csl-entry">

Field, C. A., and A. H. Welsh. 2007. “Bootstrapping Clustered Data.”
*Journal of the Royal Statistical Society: Series B (Statistical
Methodology)* 69 (3): 369–90.
<https://doi.org/10.1111/j.1467-9868.2007.00593.x>.

</div>

<div id="ref-he2025lotus" class="csl-entry">

He, Jing, Haodong Li, Wei Yin, et al. 2025. “Lotus: Diffusion-Based
Visual Foundation Model for High-Quality Dense Prediction.”
*International Conference on Learning Representations (ICLR)*.

</div>

<div id="ref-ho2020ddpm" class="csl-entry">

Ho, Jonathan, Ajay Jain, and Pieter Abbeel. 2020. “Denoising Diffusion
Probabilistic Models.” *Advances in Neural Information Processing
Systems* 33: 6840–51.

</div>

<div id="ref-holm1979" class="csl-entry">

Holm, Sture. 1979. “A Simple Sequentially Rejective Multiple Test
Procedure.” *Scandinavian Journal of Statistics* 6 (2): 65–70.

</div>

<div id="ref-ilg2018uncertainty" class="csl-entry">

Ilg, Eddy, Özgün Çiçek, Silvio Galesso, et al. 2018. “Uncertainty
Estimates and Multi-Hypotheses Networks for Optical Flow.” *European
Conference on Computer Vision (ECCV)*, Lecture notes in computer
science, vol. 11211: 677–93.
<https://doi.org/10.1007/978-3-030-01234-2_40>.

</div>

<div id="ref-kramer2022coloradar" class="csl-entry">

Kramer, Andrew, Kyle Harlow, Christopher Williams, and Christoffer
Heckman. 2022. “ColoRadar: The Direct 3D Millimeter Wave Radar Dataset.”
*The International Journal of Robotics Research* 41 (4): 351–60.
<https://doi.org/10.1177/02783649211068535>.

</div>

<div id="ref-r3d" class="csl-entry">

Li, Hao, Xinqi Liu, and Yaoqing Jin. 2026. *R$`^3`$D: Regional-Guided
Residual Radar Diffusion*. arXiv preprint arXiv:2601.06465.

</div>

<div id="ref-lin2024flawed" class="csl-entry">

Lin, Shanchuan, Bingchen Liu, Jiashi Li, and Xiao Yang. 2024. “Common
Diffusion Noise Schedules and Sample Steps Are Flawed.” *Proceedings of
the IEEE/CVF Winter Conference on Applications of Computer Vision
(WACV)*, 5404–11. <https://doi.org/10.1109/WACV57701.2024.00532>.

</div>

<div id="ref-loshchilov2019adamw" class="csl-entry">

Loshchilov, Ilya, and Frank Hutter. 2019. “Decoupled Weight Decay
Regularization.” *International Conference on Learning Representations
(ICLR)*.

</div>

<div id="ref-lu2020smoke" class="csl-entry">

Lu, Chris Xiaoxuan, Stefano Rosa, Peijun Zhao, et al. 2020. “See through
Smoke: Robust Indoor Mapping with Low-Cost
<span class="nocase">mmWave</span> Radar.” *Proceedings of the 18th
International Conference on Mobile Systems, Applications, and Services
(MobiSys)*, 14–27. <https://doi.org/10.1145/3386901.3388945>.

</div>

<div id="ref-luan2024diffusion" class="csl-entry">

Luan, Kai, Chenghao Shi, Neng Wang, Yuwei Cheng, Huimin Lu, and
Xieyuanli Chen. 2024. “Diffusion-Based Point Cloud Super-Resolution for
<span class="nocase">mmWave</span> Radar Data.” *IEEE International
Conference on Robotics and Automation (ICRA)*, 11171–77.
<https://doi.org/10.1109/ICRA57147.2024.10611026>.

</div>

<div id="ref-nichol2021improved" class="csl-entry">

Nichol, Alexander Quinn, and Prafulla Dhariwal. 2021. “Improved
Denoising Diffusion Probabilistic Models.” *Proceedings of the 38th
International Conference on Machine Learning (ICML)*, Proceedings of
machine learning research, vol. 139: 8162–71.

</div>

<div id="ref-perez2018film" class="csl-entry">

Perez, Ethan, Florian Strub, Harm de Vries, Vincent Dumoulin, and Aaron
Courville. 2018. “FiLM: Visual Reasoning with a General Conditioning
Layer.” *Proceedings of the AAAI Conference on Artificial Intelligence*
32. <https://doi.org/10.1609/aaai.v32i1.11671>.

</div>

<div id="ref-prabhakara2023radarhd" class="csl-entry">

Prabhakara, Akarsh, Tao Jin, Arnav Das, et al. 2023. “High Resolution
Point Clouds from <span class="nocase">mmWave</span> Radar.” *IEEE
International Conference on Robotics and Automation (ICRA)*, 4135–42.
<https://doi.org/10.1109/ICRA48891.2023.10161429>.

</div>

<div id="ref-rohling1983cfar" class="csl-entry">

Rohling, Hermann. 1983. “Radar CFAR Thresholding in Clutter and Multiple
Target Situations.” *IEEE Transactions on Aerospace and Electronic
Systems* AES-19 (4): 608–21. <https://doi.org/10.1109/TAES.1983.309350>.

</div>

<div id="ref-rombach2022ldm" class="csl-entry">

Rombach, Robin, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and
Björn Ommer. 2022. “High-Resolution Image Synthesis with Latent
Diffusion Models.” *Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition (CVPR)*, 10684–95.
<https://doi.org/10.1109/CVPR52688.2022.01042>.

</div>

<div id="ref-ronneberger2015unet" class="csl-entry">

Ronneberger, Olaf, Philipp Fischer, and Thomas Brox. 2015. “U-Net:
Convolutional Networks for Biomedical Image Segmentation.” *Medical
Image Computing and Computer-Assisted Intervention (MICCAI)*, Lecture
notes in computer science, vol. 9351: 234–41.
<https://doi.org/10.1007/978-3-319-24574-4_28>.

</div>

<div id="ref-salehi2017tversky" class="csl-entry">

Salehi, Seyed Sadegh Mohseni, Deniz Erdogmus, and Ali Gholipour. 2017.
“Tversky Loss Function for Image Segmentation Using 3D Fully
Convolutional Deep Networks.” *Machine Learning in Medical Imaging
(MLMI)*, Lecture notes in computer science, vol. 10541: 379–87.
<https://doi.org/10.1007/978-3-319-67389-9_44>.

</div>

<div id="ref-song2021ddim" class="csl-entry">

Song, Jiaming, Chenlin Meng, and Stefano Ermon. 2021. “Denoising
Diffusion Implicit Models.” *International Conference on Learning
Representations (ICLR)*.

</div>

<div id="ref-song2023consistency" class="csl-entry">

Song, Yang, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. 2023.
“Consistency Models.” *Proceedings of the 40th International Conference
on Machine Learning (ICML)*, Proceedings of machine learning research,
vol. 202: 32211–52.

</div>

<div id="ref-sd2base" class="csl-entry">

Stability AI. 2022. *Stable Diffusion V2-Base Model Card
(Stabilityai/Stable-Diffusion-2-Base)*.
<a href="https://huggingface.co/stabilityai/stable-diffusion-2-base"
class="uri">Https://huggingface.co/stabilityai/stable-diffusion-2-base</a>.

</div>

<div id="ref-vaswani2017attention" class="csl-entry">

Vaswani, Ashish, Noam Shazeer, Niki Parmar, et al. 2017. “Attention Is
All You Need.” *Advances in Neural Information Processing Systems* 30.

</div>

<div id="ref-wu2018groupnorm" class="csl-entry">

Wu, Yuxin, and Kaiming He. 2018. “Group Normalization.” *European
Conference on Computer Vision (ECCV)*, Lecture notes in computer
science, vol. 11217: 3–19.
<https://doi.org/10.1007/978-3-030-01261-8_1>.

</div>

<div id="ref-zhang2023controlnet" class="csl-entry">

Zhang, Lvmin, Anyi Rao, and Maneesh Agrawala. 2023. “Adding Conditional
Control to Text-to-Image Diffusion Models.” *Proceedings of the IEEE/CVF
International Conference on Computer Vision (ICCV)*, 3836–47.
<https://doi.org/10.1109/ICCV51070.2023.00355>.

</div>

<div id="ref-zhang2024radardiffusion" class="csl-entry">

Zhang, Ruibin, Donglai Xue, Yuhan Wang, Ruixu Geng, and Fei Gao. 2024.
“Towards Dense and Accurate Radar Perception via Efficient Cross-Modal
Diffusion Model.” *IEEE Robotics and Automation Letters* 9 (9): 7429–36.
<https://doi.org/10.1109/LRA.2024.3426389>.

</div>

<div id="ref-rald" class="csl-entry">

Zhang, Ruijie, Bixin Zeng, Shengpeng Wang, Fuhui Zhou, and Wei Wang.
2026. “RaLD: Generating High-Resolution 3D Radar Point Clouds with
Latent Diffusion.” *Proceedings of the AAAI Conference on Artificial
Intelligence* 40: 18773–81. <https://doi.org/10.1609/aaai.v40i22.38946>.

</div>

<div id="ref-r2ldm" class="csl-entry">

Zheng, Boyuan, Shouyi Lu, Renbo Huang, et al. 2025. “R2LDM: An Efficient
4D Radar Super-Resolution Framework Leveraging Diffusion Model.”
*IEEE/RSJ International Conference on Intelligent Robots and Systems
(IROS)*, 769–76. <https://doi.org/10.1109/IROS60139.2025.11246739>.

</div>

</div>

# Appendix A — Hyperparameters and commands

| Component | Setting (source: run metadata `results/**/run_meta.json`) |
|----|----|
| AE-v1 | base 32, latent 4 × 16 × 64 (tanh); 20 k steps, batch 32, AdamW 2e-4, 500 warm-up, cosine; fp32; BCE + Tversky (α 0.3, β 0.7) on V, Huber (β 0.05, ×5) + normal (×0.2) on OCCUPIED; hole-filled encoder input |
| Latent standardisation | per channel, 2 048 training frames: mean (0.014, 0.027, −0.009, −0.035), std (0.214, 0.177, 0.208, 0.166) |
| Diffusion | T = 1000, cosine (s = 0.008), x₀-param., t ~ U{0..999}; latent MSE on latent rows 6–11, λ_lat = 1 |
| Geometry loss weights | BCE 1, Tversky 1, range Huber 5, normal 0.2, truncated Chamfer 0.1 (2 048 + 2 048 points, 1 m truncation) |
| Optimiser | AdamW, lr 2e-4 (all Tiny/Regression models incl. Tiny-L), wd 0.01, 1 k warm-up, cosine to 0.1 × lr, grad-clip 1.0 |
| Training | batch 32, 30 000 steps, fp32, EMA 0.999 from step 1 000 |
| Sampling | DDIM, η = 0, trailing spacing; deployed 1 step; noise `torch.Generator().manual_seed(1234)` in batch order |
| Threshold | τ\* = argmax mean OR-F on 512 validation frames over {0.30, 0.35, …, 0.70} → 0.70 for all |
| Statistics | sequence-cluster bootstrap, 2 000 resamples, percentile 95 % CI; two-stage for seeds |

**Table A1.** Hyperparameters of the trained models.

Commands, from the repository root. Training ran on TPU VMs through the
launch scripts named below; the exact command lines, including all
flags, are in the run metadata and launch scripts.

``` bash
# LiDAR autoencoder (TPU): radar_ldm/scripts/run_j2.sh -> train_ae.py
# Diffusion / regression training (TPU), e.g. Tiny-S seed 1:
python radar_ldm/scripts/train_ldm.py --data <dataset> --masks <obsmask_v1> \
  --ae ae_v1_frozen.pt --latent_cache <cache> --out runs/j4_tinys_x0cos_s1 \
  --device xla --mode diffusion --width 32 --schedule cosine --param x0 \
  --batch 32 --precision fp32 --max_steps 30000 --seed 1 --opt_device_scalars
#   (Regression-S: --mode regression; Tiny-L: --width 128)
# Sampling and evaluation (per-frame metrics, DDIM-1/5, controls, optional gallery):
python radar_ldm/scripts/evaluate.py --model tiny --ckpt <ckpt> --ae ae_v1_frozen.pt \
  --data <dataset> --masks <obsmask_v1> --out <out_dir> --split validation \
  --configs ddim1,ddim5 --radar correct,zero,shuffle --taus 0.5,0.7
# Latency: radar_ldm/scripts/bench_latency.py ; GMAC: radar_ldm/scripts/count_gmac.py
# Claim C (CPU): radar_ldm/scripts/claim_c_cpu.py ; B0: radar_ldm/scripts/b0_cfar.py
# All figures from saved outputs (no inference):
python figures/regenerate_all.py --build
# Test-split analysis re-run from the committed per-frame test outputs (no model is run):
ECE661_SPLIT=test python figures/run_final_test_analysis.py
# Freeze integrity check:
python radar_ldm/scripts/test_freeze.py verify
```

# Appendix B — Validation results (frozen before the test)

| Model | OR-CD (m) | OR-F@0.25 | OR-IoU | OR-HD95 (m) | Range MAE (m) | UPF | Unmasked CD (m) |
|----|----|----|----|----|----|----|----|
| B0 CFAR | 0.694 | 0.306 | 0.042 | 2.08 | – | 0.46 | 1.07 |
| Regression-S (3 seeds) | 0.233 ± 0.002 | 0.725 | 0.912 | 0.902 | 0.533 | 0.29 | 0.78 |
| Tiny-S DDIM-1 (3 seeds) | 0.227 ± 0.004 | 0.736 | 0.919 | 0.899 | 0.481 | 0.27 | 0.84 |
| Tiny-S DDIM-5 (3 seeds) | 0.233 ± 0.009 | 0.719 | 0.908 | 0.874 | 0.575 | 0.27 | – |
| Tiny-L DDIM-1 | 0.210 | 0.764 | 0.924 | 0.844 | 0.456 | 0.27 | 0.81 |
| SD2-Radar-Large | 0.226 | 0.752 | 0.872 | 0.969 | 0.455 | 0.15 | 0.23 |

**Table B1.** Held-out validation (4 664 frames, τ\* = 0.70; mean ± SD
across seeds). Source: review/FINAL_VALIDATION_SUMMARY.md.

On validation, the pooled Tiny-S − Regression-S differences are:

- **Better for Tiny-S:** OR-F +0.012, OR-IoU +0.007, range MAE −0.051 m
  and UPF −0.023, all with CIs excluding 0.
- **No established difference:** OR-Chamfer and HD95.

On test, the OR-F and OR-IoU differences are no longer significant,
while range MAE (−0.060 m \[−0.082, −0.038\]) and UPF (−0.044 \[−0.113,
−0.010\]) remain in Tiny-S’s favour (Appendix Figure C1).

# Appendix C — Additional figures

<figure>
<img src="../figures/out/F25T_claim_c_seeds_test.png"
style="width:100.0%"
alt="Figure C1. Regression-S vs Tiny-S on the test split, per seed and pooled, at the frozen τ* (middle) and at fixed τ = 0.5 (bottom)." />
<figcaption aria-hidden="true"><strong>Figure C1.</strong> Regression-S
vs Tiny-S on the test split, per seed and pooled, at the frozen τ*
(middle) and at fixed τ = 0.5 (bottom).</figcaption>
</figure>

<figure>
<img src="../figures/out/F23_ddim_step_diagnostic.png"
style="width:100.0%"
alt="Figure C2. DDIM step diagnostic (validation, Tiny-S seed 0, 512 frames). Left: x₀ error by sampler timestep, over all 16 latent rows and split into supervised and unsupervised rows. Right: OR-Chamfer and OR-F change relative to DDIM-1." />
<figcaption aria-hidden="true"><strong>Figure C2.</strong> DDIM step
diagnostic (validation, Tiny-S seed 0, 512 frames). Left: x₀ error by
sampler timestep, over all 16 latent rows and split into supervised and
unsupervised rows. Right: OR-Chamfer and OR-F change relative to
DDIM-1.</figcaption>
</figure>

<figure>
<img src="../figures/out/F29A_validation_gallery.png"
style="width:100.0%"
alt="Figure C3. All 8 pre-listed validation gallery frames (same layout as Figure 5)." />
<figcaption aria-hidden="true"><strong>Figure C3.</strong> All 8
pre-listed validation gallery frames (same layout as Figure
5).</figcaption>
</figure>

<figure>
<img src="../figures/out/F06_ae_training.png" style="width:100.0%"
alt="Figure C5. Training and validation curves of the LiDAR autoencoder AE-v1 (training loss terms; validation OR-IoU and UPF on a fixed 1 024-frame validation subset; UPF here without the static band crop)." />
<figcaption aria-hidden="true"><strong>Figure C5.</strong> Training and
validation curves of the LiDAR autoencoder AE-v1 (training loss terms;
validation OR-IoU and UPF on a fixed 1 024-frame validation subset; UPF
here without the static band crop).</figcaption>
</figure>

<figure>
<img src="../figures/out/F09_tinys_learning_curve.png"
style="width:100.0%"
alt="Figure C6. Tiny-S (seed 0) learning curve: training loss terms and validation OR-Chamfer, OR-F and UPF every 2 500 steps on the 512-frame selection subset (EMA weights, τ = 0.5), with zero- and shuffled-radar controls. Training ran in three segments (0–15k, 15k–17.6k, 17.6k–30k); see the figure caption file for the resume details." />
<figcaption aria-hidden="true"><strong>Figure C6.</strong> Tiny-S (seed
0) learning curve: training loss terms and validation OR-Chamfer, OR-F
and UPF every 2 500 steps on the 512-frame selection subset (EMA
weights, τ = 0.5), with zero- and shuffled-radar controls. Training ran
in three segments (0–15k, 15k–17.6k, 17.6k–30k); see the figure caption
file for the resume details.</figcaption>
</figure>

<figure>
<img src="../figures/out/F02_tiny_vs_large_arch.png"
style="width:100.0%"
alt="Figure C4. Parameters and GMAC per component (calculated). Tiny-M is shown for reference only; it was never trained. SD2-Radar-Large’s old-AE decoder is excluded from the bars." />
<figcaption aria-hidden="true"><strong>Figure C4.</strong> Parameters
and GMAC per component (calculated). Tiny-M is shown for reference only;
it was never trained. SD2-Radar-Large’s old-AE decoder is excluded from
the bars.</figcaption>
</figure>

# Appendix D — Reproducibility and freeze integrity

**Frozen inputs.** `review/FINAL_TEST_FREEZE.json` lists every
checkpoint, the AE, the SD2 weights, the τ\* values, the sampler, the
decision rules and the SHA-256 of 40 local code and metadata files.
`TEST_LOCK.json` binds the test approval to that file’s hash.

**Outputs.** Per-frame test outputs are committed under
`results/final_test/`; figure data and manifests are under `figures/`.

**Post-freeze presentation change.** After the one-time analysis, the
y-axis label of the F27T plot (Figure 3) was found to read “held-out
validation”, hard-coded in
`figures/scripts/F27_final_validation_pareto.py`.

- **What changed:** the label was made split-aware and only the plotting
  step was re-run. The F27T data files are byte-identical before and
  after.
- **Consequence:** `test_freeze.py verify` now reports exactly one
  intended hash mismatch, for that script.
- **Freeze file unchanged:** the freeze file was deliberately left as it
  was, as the record of what ran.

**Figures added after the test.** Figure 1 (schematic) and Figure 5/C3
(validation gallery) were produced while writing this report. They use
only code and saved validation outputs, and they read no test data.

**Compute.** All TPU sessions of the project, including failed attempts,
cost \$39.78 \[M, broker per-session costs\]. The final test session
cost \$2.21.
