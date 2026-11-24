---
author: \[Group member names\]
bibliography: references.bib
date: Revised draft, 2026-11-16
link-citations: true
subtitle: "ECE 661 Final Project Report (Project 7: Lightweight
  Diffusion Models for Radar Point Cloud Enhancement)"
title: Lightweight Radar-Conditioned Latent Diffusion for LiDAR-like
  Reconstruction from Cascaded mmWave Radar
---

# Abstract

Millimetre-wave radar keeps working in smoke and darkness, but its
measurements are coarse and noisy. Learning a mapping from radar to
LiDAR-like geometry is therefore useful. Recent approaches build on
billion-parameter pretrained image diffusion models, which are too heavy
for on-board use. We ask two questions:

- Can a *lightweight* radar-conditioned latent model reconstruct useful
  LiDAR geometry at a much lower cost than such a reference?
- What, if anything, does the diffusion formulation add over
  deterministic regression?

**Method.** Our model, Tiny-S, has 3.3 M parameters. It encodes the full
3-D power/Doppler cube of the ColoRadar cascaded radar with a Conv3D
encoder and a learned range collapse. A tiny U-Net with zero-initialised
radar injection denoises a 4×16×64 LiDAR-autoencoder latent, and
inference uses a single DDIM step. Because about 65 % of the target
range image can never be observed by the LiDAR, we supervise and
evaluate only in LiDAR-observed directions (observed-region, “OR”,
metrics).

**Test results.** The test split was evaluated once, after every model
choice had been frozen on validation.

- **Lightweight criterion.** Tiny-S reaches an OR-Chamfer distance of
  0.299 m, against 0.289 m for a 925 M-parameter SD2-initialized
  reference (ratio 1.033, 95 % CI \[0.992, 1.061\]). It does so with
  281× fewer parameters, 9.1× fewer multiply-accumulates and 3.9× lower
  measured TPU latency (14.9 vs 58.6 ms). This meets our pre-registered
  lightweight criterion.
- **Diffusion vs regression.** An architecture-matched deterministic
  regressor is as accurate on Chamfer and HD95 (no established
  difference over three seeds). Diffusion lowers the range error near
  depth discontinuities (−0.060 m \[−0.085, −0.034\]), although not
  specifically there. Its sample spread ranks per-pixel errors (Spearman
  ρ = 0.425; AUSE 0.49 of random), but it is not calibrated.
- **Sampling steps.** More DDIM steps make the geometry worse.
- **Limitation.** Under the original unmasked protocol, the large
  reference remains far better, because our models predict surfaces in
  directions the LiDAR never observes.

# 1 Introduction

**Motivation.** Robots that must operate in smoke, dust or darkness
benefit from mmWave radar, which is far less affected by these
conditions than cameras or LiDAR ([Lu et al. 2020](#ref-lu2020smoke);
[Prabhakara et al. 2023](#ref-prabhakara2023radarhd)). Radar is,
however, coarse in angle and contains clutter and multipath returns. A
common remedy uses a co-located LiDAR as supervision to learn a denser,
LiDAR-like representation from radar ([Prabhakara et al.
2023](#ref-prabhakara2023radarhd); [Lu et al. 2020](#ref-lu2020smoke);
[Luan et al. 2024](#ref-luan2024diffusion); [Zhang et al.
2024](#ref-zhang2024radardiffusion)).

**The cost problem.** Diffusion models ([Ho et al.
2020](#ref-ho2020ddpm); [Song et al. 2021](#ref-song2021ddim); [Rombach
et al. 2022](#ref-rombach2022ldm)) are a natural fit for this
cross-modal generation. Strong dense-prediction results, however, come
from fine-tuning large pretrained image models such as Stable Diffusion
([He et al. 2025](#ref-he2025lotus)); the SD2 U-Net alone has 867.6 M
parameters by our count. On-board perception has a latency budget set by
the sensor; our radar runs at 5 Hz, a 200 ms frame period. It also has
limited memory and compute.

**Research question.** *Can a lightweight radar-conditioned latent model
reconstruct useful LiDAR geometry at substantially lower computational
cost than a large pretrained reference, and what additional benefits, if
any, does diffusion provide over deterministic regression?*

**Approach.** We train a 3.3 M-parameter latent diffusion model from
scratch on one TPU v6e chip and compare it with:

- a 925 M-parameter SD2-initialized radar model, the reference;
- a deterministic regressor with identical architecture, losses and
  compute;
- a larger variant of our model;
- a classical CFAR detector.

Every comparison is pre-registered: models, thresholds and decision
rules were frozen on validation, and the test split was evaluated
exactly once.

**Contributions.**

1.  **Lightweight radar-to-LiDAR reconstruction (system).** An
    end-to-end radar-conditioned latent diffusion pipeline. A 3-D radar
    encoder feeds a tiny U-Net through zero-initialised residual
    injection, and a single DDIM step produces the output. On observed
    geometry it reaches the pre-registered margin of a 925 M
    SD2-initialized reference, at 281× fewer parameters and 3.9× lower
    measured latency (§5.2–5.3). The components follow established
    designs ([Rombach et al. 2022](#ref-rombach2022ldm); [Zhang et al.
    2023](#ref-zhang2023controlnet); [He et al.
    2025](#ref-he2025lotus)). We claim the combination for this task and
    its measured cost, not architectural novelty.
2.  **A controlled quality–efficiency evaluation (evidence).** Tiny-S,
    Tiny-L, Regression-S, SD2-Radar-Large and a CFAR baseline are
    compared under one protocol. The protocol has three parts:
    - an *observed-region* metric definition that scores only what the
      LiDAR can verify, alongside the unverifiable-prediction fraction
      (UPF) and the original unmasked metrics;
    - measured TPU latency and memory, and calculated parameters and
      compute;
    - sequence- and seed-aware confidence intervals (§3.2, §4).
3.  **The value and the limits of diffusion (main additional
    exploration).** A three-seed, architecture-matched
    diffusion-versus-regression study (§5.4). Diffusion gives **no**
    established Chamfer or HD95 advantage. It does lower range errors,
    including near boundaries, though not boundary-specifically. It also
    provides a sample-spread uncertainty that ranks errors. Two further
    negative results: more DDIM steps hurt (§5.5), and an 8× larger
    model gains only 5 %.

**Scope.** Every quality statement holds for the observed-region
protocol only (§8). The proposal’s optional requirement, temporal
multi-frame conditioning, was **not** carried out. Several proposed
ablations, namely the noise-schedule comparison, ε-prediction and DDPM
sampling of trained models, are also incomplete. §6 lists the coverage
of every requirement.

# 2 Related Work

**Radar densification with LiDAR supervision.**

- **2-D outputs.** RadarHD ([Prabhakara et al.
  2023](#ref-prabhakara2023radarhd)) maps single-chip radar heatmaps to
  high-resolution 2-D polar LiDAR-like images with a U-Net. Lu et al.
  ([Lu et al. 2020](#ref-lu2020smoke)) build indoor occupancy maps with
  low-cost radar.
- **Diffusion-based methods.**
  - Luan et al. ([Luan et al. 2024](#ref-luan2024diffusion))
    super-resolve radar point clouds with diffusion.
  - Radar-Diffusion ([Zhang et al. 2024](#ref-zhang2024radardiffusion))
    maps ColoRadar single-chip range–azimuth heatmaps to bird’s-eye-view
    LiDAR images and distils to one-step consistency sampling.
  - RaLD ([Zhang et al. 2026](#ref-rald)) conditions a latent diffusion
    model on the ColoRadar radar spectrum to produce dense 3-D point
    clouds.
  - R³D ([Li et al. 2026](#ref-r3d)) (preprint) applies residual
    diffusion to single-chip bird’s-eye-view images.
  - R2LDM ([Zheng et al. 2025](#ref-r2ldm)) super-resolves 4-D radar
    point clouds.
- **No numerical comparison.** None of these uses the ColoRadar
  *cascaded* radar with a 3-D LiDAR range-image target, and their
  Chamfer conventions differ. We therefore do not place their numbers
  next to ours.

**Diffusion and fast sampling.**

- **Foundations.** DDPM ([Ho et al. 2020](#ref-ho2020ddpm)) defines the
  noising process and ancestral sampling. Improved DDPM ([Nichol and
  Dhariwal 2021](#ref-nichol2021improved)) introduces the cosine
  schedule. DDIM ([Song et al. 2021](#ref-song2021ddim)) gives a
  deterministic few-step sampler, and “trailing” timestep spacing makes
  a one-step sampler start at the final timestep ([Lin et al.
  2024](#ref-lin2024flawed)).
- **Latent and dense-prediction models.** Latent diffusion ([Rombach et
  al. 2022](#ref-rombach2022ldm)) moves the process into an autoencoder
  latent. Lotus ([He et al. 2025](#ref-he2025lotus)) fine-tunes Stable
  Diffusion for single-step dense prediction with x₀-prediction.
  ControlNet ([Zhang et al. 2023](#ref-zhang2023controlnet)) attaches
  new conditions through zero-initialised branches. Consistency models
  ([Song et al. 2023](#ref-song2023consistency)) are an alternative
  route to one-step generation.

**Losses, metrics and uncertainty.** We use:

- the Tversky loss ([Salehi et al. 2017](#ref-salehi2017tversky)) for
  the occupancy imbalance;
- the Chamfer distance ([Fan et al. 2017](#ref-fan2017psgn));
- sparsification curves (AUSE) ([Ilg et al.
  2018](#ref-ilg2018uncertainty)) to test whether an uncertainty ranks
  errors;
- cluster bootstrap ([Efron and Tibshirani
  1993](#ref-efron1993bootstrap); [Field and Welsh
  2007](#ref-field2007clustered)) for confidence intervals;
- Holm’s procedure ([Holm 1979](#ref-holm1979)) for multiple
  comparisons.

# 3 Method

## 3.1 Task, data and representations

**Input.** One frame of the ColoRadar cascaded-radar heatmap ([Kramer et
al. 2022](#ref-kramer2022coloradar)), inherited preprocessed from an
earlier project.

- **Content:** log power $`P\in[0,1]`$ and Doppler $`D\in[-1,1]`$ on a
  range × elevation × azimuth grid of 128 × 32 × 128, covering 0–7.59 m,
  ±73° and ±78.3°.
- **Network input:** the tensor
  $`r=(P,\,P\!\cdot\!D)\in\mathbb R^{2\times128\times32\times128}`$.
  Weighting Doppler by power silences empty cells.
- **Elevation resolution:** physically about 16.6° (calculated from the
  virtual array), so the 32 elevation bins are strongly interpolated.
- **Not a point cloud:** despite the project title, the input is a dense
  heatmap, not a radar point list.

**Output.** The time-synchronised LiDAR scan (64 beams, vertical field
of view −16.2° to +17.1°), projected into the radar frame as a spherical
range image $`x\in\mathbb R^{2\times128\times512}`$.

- **Grid:** rows linear in elevation over ±73° (1.15° per row); columns
  over ±78.3° (0.307° per column).
- **Channels:** occupancy $`O\in\{0,1\}`$ and range normalised by
  7.5897 m. Each pixel keeps the nearest return within 7.59 m.
- **Synchronisation:** radar and LiDAR are paired by nearest timestamp
  (median \|Δt\| 23 ms, maximum 50 ms), and duplicated radar frames are
  excluded.
- **3-D points:** occupied pixels are back-projected,
  $`p_{ij}=\rho_{ij}\,u(\phi_i,\theta_j)`$, with $`u`$ the unit ray of
  pixel $`(i,j)`$.

## 3.2 Observed-region supervision: why FREE and UNKNOWN must be distinguished

The LiDAR’s vertical field of view is much narrower than the radar’s
±73°. Only 46 of the 128 rows (34.8 % of the pixels) can ever contain a
return. Inside this band, an empty pixel can mean four different things:
free space beyond 7.59 m, a beam that returned nothing, a sampling hole
between beams, or occlusion.

Treating every empty pixel as “free”, as the original protocol does,
trains and scores models against labels that were never measured. We
therefore assign every pixel one of three labels:

- **OCCUPIED:** a LiDAR return within 7.59 m (13.4 % of training
  pixels).
- **FREE:** a return *beyond* 7.59 m that passes a parallax check,
  because the two sensor origins are 0.22 m apart (5.0 %).
- **UNKNOWN:** everything else (81.7 %). A missing return is never
  counted as free.

The **observed region** is $`V=\text{OCCUPIED}\cup\text{FREE}`$, about
20 % of the image. These labels are used as follows:

- **Training.** Occupancy losses use $`V`$. Range and normal losses use
  OCCUPIED pixels. The Chamfer loss counts only predicted points inside
  $`V`$.
- **Inference.** Only a *static* band mask is applied to predictions; it
  is derived from the calibration and is the same for every frame and
  model. Per-frame labels are never model inputs.
- **Evaluation.** Observed-region (OR) metrics compare ground-truth
  OCCUPIED points with predicted points inside $`V`$. They are always
  reported with two diagnostics that bound them from opposite sides:
  - the **unverifiable prediction fraction (UPF)**: the share of in-band
    predicted points that fall on UNKNOWN pixels;
  - the **original unmasked metrics**, which treat every non-occupied
    pixel as empty.

OR metrics ignore over-prediction into unobserved space; the unmasked
metrics penalise it even where it may be correct.

## 3.3 LiDAR autoencoder and latent space

**Architecture.** The LiDAR autoencoder (AE-v1, 2.36 M parameters, base
width 32, GroupNorm + SiLU) maps $`x`$ through three stride-2 stages to
a bounded latent $`z=\tanh(E(x))\in[-1,1]^{4\times16\times64}`$. That is
32× fewer values than the image. The decoder $`\mathcal D`$ (1.18 M
parameters, 6.05 GMAC) up-samples bilinearly to occupancy logits and a
sigmoid range map.

**Training.** The AE was retrained for this project on the training
split for 20 k steps with the masked loss of §3.2:

- binary cross-entropy + Tversky (α 0.3, β 0.7) on $`V`$;
- range Huber (×5) and normal loss (×0.2) on OCCUPIED pixels.

**Hole filling.** The encoder input is hole-filled: sampling holes with
an occupied 8-neighbour take the mean neighbour range. This keeps the
LiDAR’s fixed beam pattern out of the latent target.

**Use after training.**

- **Quality:** on validation, the AE reconstructs observed geometry
  almost perfectly (OR-IoU 0.999, range MAE 0.079 m).
- **Frozen:** the AE is frozen afterwards.
- **Standardisation:** latents are standardised per channel with
  training statistics, $`z_0=(z-\mu)/\sigma`$.

## 3.4 Radar encoder and tiny U-Net denoiser

<figure>
<img src="../figures/out/F01_architecture.png" style="width:100.0%"
alt="Figure 1. Pipeline. A Conv3D radar encoder (left) produces a three-level feature pyramid that enters the tiny U-Net through zero-initialised 1×1 convolutions. At inference (solid arrows) one network call maps noise z_T and the radar features to \hat z_0, which the frozen AE decoder turns into occupancy and range. The static band mask and threshold τ* follow, and occupied pixels are back-projected to 3-D points. Dashed arrows: training only. Regression-S is the same network with a zero latent input and a fixed timestep." />
<figcaption aria-hidden="true"><strong>Figure 1.</strong> Pipeline. A
Conv3D radar encoder (left) produces a three-level feature pyramid that
enters the tiny U-Net through zero-initialised 1×1 convolutions. At
inference (solid arrows) one network call maps noise
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>z</mi><mi>T</mi></msub><annotation encoding="application/x-tex">z_T</annotation></semantics></math>
and the radar features to
<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi>z</mi><mo accent="true">̂</mo></mover><mn>0</mn></msub><annotation encoding="application/x-tex">\hat z_0</annotation></semantics></math>,
which the frozen AE decoder turns into occupancy and range. The static
band mask and threshold τ* follow, and occupied pixels are
back-projected to 3-D points. Dashed arrows: training only. Regression-S
is the same network with a zero latent input and a fixed
timestep.</figcaption>
</figure>

**Radar encoder** (0.50 M parameters, 4.68 GMAC; `radar_ldm/models.py`).

1.  Three Conv3D stages with 16, 32 and 64 channels. Each stage has two
    3×3×3 convolutions with GroupNorm and SiLU. The first convolution
    has stride (2,2,2), (2,1,1) and (2,1,1) over (range, elevation,
    azimuth), giving 64 × 16 × 16 × 64.
2.  A **learned range collapse**: a Conv3D whose kernel spans the 16
    remaining range bins, producing a 64 × 16 × 64 elevation–azimuth map
    aligned with the latent grid.
3.  Two stride-2 Conv2D layers that complete a pyramid with features at
    16 × 64, 8 × 32 and 4 × 16.

The encoder runs once per frame.

**Denoiser** $`f_\theta(z_t,t,r)`$: a U-Net ([Ronneberger et al.
2015](#ref-ronneberger2015unet)) of width $`w`$.

- **Levels:** 16 × 64, 8 × 32 and 4 × 16, with $`w`$, $`2w`$ and $`2w`$
  channels.
- **Blocks:** two ResBlocks per level going down and three going up,
  with GroupNorm ([Wu and He 2018](#ref-wu2018groupnorm)) and SiLU.
- **Middle:** a ResBlock, 4-head self-attention ([Vaswani et al.
  2017](#ref-vaswani2017attention)) over the 64 tokens at 4 × 16, and
  another ResBlock.
- **Timestep conditioning:** the timestep gets a sinusoidal embedding of
  dimension $`w`$ and an MLP ($`w\to4w\to4w`$). It modulates every
  ResBlock by FiLM scale and shift ([Perez et al.
  2018](#ref-perez2018film)).
- **Radar injection:** after each encoder level $`\ell`$, the radar
  feature $`c_\ell`$ of matching resolution is added as
  $`h_\ell\leftarrow h_\ell+\mathrm{Conv}_{1\times1}^{(0)}(c_\ell)`$,
  where the convolution is zero-initialised ([Zhang et al.
  2023](#ref-zhang2023controlnet)). The radar therefore has no effect at
  initialisation.

## 3.5 Diffusion objective, noise schedule and one-step inference

**Forward process.** The forward process acts on the standardised latent
with $`T=1000`$:
``` math
q(z_t\mid z_0)=\mathcal N\!\big(\sqrt{\bar\alpha_t}\,z_0,\,(1-\bar\alpha_t)I\big),\qquad \bar\alpha_t=\prod_{s\le t}(1-\beta_s).
```
We implemented the linear schedule ($`\beta_t\in[10^{-4},0.02]`$) ([Ho
et al. 2020](#ref-ho2020ddpm)) and the cosine schedule ($`s=0.008`$)
([Nichol and Dhariwal 2021](#ref-nichol2021improved)). All trained
models use the cosine schedule.

**Parameterisation and loss.** The denoiser predicts the clean latent,
$`\hat z_0=f_\theta(z_t,t,r)`$ (x₀-parameterisation). ε-prediction is
implemented but was not trained. With
$`t\sim\mathcal U\{0,\dots,999\}`$, the loss is
``` math
\mathcal L=\big\|M_{\text{band}}\odot(\hat z_0-z_0)\big\|^2+\mathcal L_{\text{BCE}}+\mathcal L_{\text{Tversky}}+5\,\mathcal L_{\text{Huber}}+0.2\,\mathcal L_{\text{normal}}+0.1\,\mathcal L_{\text{Chamfer}}.
```

- **Latent term:** restricted ($`M_{\text{band}}`$) to the 6 latent rows
  that overlap the LiDAR band; the other rows encode only unobservable
  regions.
- **Geometry terms:** computed on $`\mathcal D(\hat z_0)`$ with the
  masks of §3.2.
- **Truncated Chamfer:** uses fixed-size sets of 2 048 predicted and 2
  048 ground-truth points, truncated at 1 m, so that tensor shapes stay
  static under XLA.

**Samplers.** Both samplers are unit-tested against the `diffusers`
schedulers.

- **DDPM:** ancestral sampling with the posterior
  $`q(z_{t-1}\mid z_t,\hat z_0)`$.
- **DDIM:** with $`\eta=0`$ and trailing spacing ([Song et al.
  2021](#ref-song2021ddim); [Lin et al. 2024](#ref-lin2024flawed)).

**One-step inference.** With trailing spacing, a one-step DDIM evaluates
the network once, at $`t=999`$ on $`z_T\sim\mathcal N(0,I)`$. Under
x₀-parameterisation this returns $`\hat z_0`$ directly. The deployed
inference is therefore

``` math
\hat x=\mathcal D\!\big(\sigma\odot f_\theta(z_T,999,r)+\mu\big),\qquad \hat O=\mathbb 1[\hat p\ge\tau^*]\wedge M_{\text{static}}.
```

That is one denoiser call, the AE decoder, the static band mask, the
threshold τ\* and back-projection. Different noise draws $`z_T`$ give
different samples; §4.3 uses their spread as an uncertainty.

## 3.6 Regression-S, Tiny-L and SD2-Radar-Large

| Model | Trained by us | Denoiser / predictor | Latent space / AE | Inference | Params \[C\] | GMAC/ frame \[C\] | Seeds |
|----|----|----|----|----|----|----|----|
| **Tiny-S** (main) | yes, from scratch | tiny U-Net, $`w=32`$ (1.61 M) | AE-v1 (masked) | DDIM-1 (DDIM-5 secondary) | 3.29 M | 11.05 | 3 |
| **Regression-S** | yes, from scratch | same network, input $`z_t\equiv0`$, fixed $`t=999`$ | AE-v1 | one deterministic call | 3.29 M | 11.05 | 3 |
| **Tiny-L** | yes, from scratch | tiny U-Net, $`w=128`$ (25.3 M) | AE-v1 | DDIM-1 (DDIM-5 secondary) | 27.0 M | 15.67 | 1 |
| **SD2-Radar-Large** | no (earlier project; evaluated only) | SD2-base U-Net (867.6 M) fine-tuned for radar, 55.4 M Conv3D conditioner | older AE trained on *unmasked* labels | fixed $`t=999`$, one call (Lotus-style) | 925.5 M | 101.07 | 1 |
| **B0 CFAR** | – | ordered-statistic CFAR along range + azimuth peak picking | – | classical | – | – | – |

**Table 1.** Models compared. \[C\] = calculated with a FLOP counter at
batch 1 (MAC = FLOP/2), not measured on hardware. The total parameter
count includes the radar encoder (0.50 M) and the AE decoder (1.18 M).

**Regression-S** isolates the diffusion formulation. It shares the code
path, encoder, $`w=32`$ U-Net, frozen AE decoder, losses, optimiser,
steps, EMA and data with Tiny-S. Only its inputs differ: no noisy latent
and no random timestep. Its parameters and per-frame compute equal those
of Tiny-S with one DDIM step.

**Tiny-L** tests whether capacity limits Tiny-S.

**SD2-Radar-Large** ([Rombach et al. 2022](#ref-rombach2022ldm);
[Stability AI 2022](#ref-sd2base); [He et al. 2025](#ref-he2025lotus))
is the large reference.

- **Origin:** trained on GPU before this course on the same sequence
  split. We re-evaluated it under our protocol on TPU, with its weights
  unchanged.
- **What it is:** a pretrained-diffusion-*initialized* single-step
  predictor, not a multi-step sampler, so step budgets do not apply to
  it.
- **Why it differs:** it differs from our models in four ways (backbone,
  pretraining, autoencoder and unmasked training labels). Its comparison
  with Tiny-S is therefore a *system*-level comparison.

**B0** ([Rohling 1983](#ref-rohling1983cfar)) is a radar-only geometric
reference. Its threshold offset was chosen from 60 settings on
validation.

# 4 Experimental Setup

## 4.1 Dataset, splits and training

**Data.** We use 52 ColoRadar cascaded-radar sequences from 7
environments, with the inherited sequence-level split of 36 / 8 / 8
sequences. This split is the one SD2-Radar-Large was trained on. After
duplicate exclusion it gives 29 532 / 5 176 / 7 368 frames.

**Validation split.**

- **Selection subset:** 512 frames (every ⌊N/512⌋-th frame), used to
  choose τ.
- **Held-out validation:** the other 4 664 frames, used for model
  comparison.

**Distribution shift.** The test split contains three longboard
sequences, a scene type absent from validation.

**Training.** Every model was trained on one TPU v6e chip with the same
settings:

- AdamW ([Loshchilov and Hutter 2019](#ref-loshchilov2019adamw)) at 2 ×
  10⁻⁴, weight decay 0.01;
- 1 000 warm-up steps, then cosine decay to 10 %;
- batch 32 for 30 000 steps (about 32.5 epochs);
- fp32, gradient clipping at 1.0;
- EMA with decay 0.999, used for every evaluation.

**Deviations from the plan.**

- Tiny-L was planned at a learning rate of 1 × 10⁻⁴ and was trained at 2
  × 10⁻⁴.
- Tiny-S seed 0 used a non-capturable AdamW implementation; all later
  training used the capturable one. The update rule is the same, and the
  two paths differ only in floating-point rounding.

**No hyperparameter search.** The only selections were the threshold τ
(9 values) and B0’s offset (60 settings).

## 4.2 Metrics

All metrics are computed per frame and then averaged.

- **Ground-truth points:** OCCUPIED pixels.
- **Predicted points:** pixels in $`V`$ with occupancy probability ≥ τ,
  back-projected with their predicted range.

**Primary (observed-region) metrics.**

- **OR-Chamfer**
  $`=\tfrac12\big(\overline{d(p,G)}+\overline{d(g,P)}\big)`$, unsquared,
  in metres.
- **OR-HD95:** the larger of the two directed 95th percentiles.
- **OR-F@0.25 m** and **OR-IoU** on $`V`$.
- **Range MAE** on all ground-truth OCCUPIED pixels. It is independent
  of τ.
- **Empty predictions:** a frame without predicted points would receive
  7.59 m and F = 0. This never happened for any learned model on correct
  radar.

**Diagnostics.** UPF (§3.2) and the original unmasked metrics.

**Threshold.** For each model and seed, τ\* maximises mean OR-F on the
512 selection frames over {0.30, …, 0.70}. It came out at 0.70 for every
model.

## 4.3 Claim C metrics: boundary error and sampling uncertainty

**Boundary range MAE (BR-MAE).**

- **Region:** the range MAE over ground-truth OCCUPIED pixels within a 5
  × 5 dilation of range jumps greater than δ = 0.5 m, or of
  OCCUPIED/FREE edges.
- **Properties:** the mask is identical for every model and the metric
  is τ-free.
- **Sensitivity:** δ = 0.25 m and δ = 1 m.

**Uncertainty.** For each frame we draw $`K=8`$ one-step samples with
different $`z_T`$ and take the per-pixel standard deviation $`s_{ij}`$
of predicted range. We then measure how well it ranks the deployed
draw’s absolute range error $`e_{ij}`$:

- the per-frame Spearman $`\rho(s,e)`$;
- the AUSE ratio ([Ilg et al. 2018](#ref-ilg2018uncertainty)): the area
  between the sparsification curve (removing pixels in order of
  decreasing $`s`$) and the oracle curve (removing in order of
  decreasing $`e`$), divided by the same area for random removal. A
  ratio of 1 means random and 0 means oracle.

## 4.4 Statistics and pre-registered decision rules

**Independent units.** The independent units are the 8 sequences of a
split and the training seeds; frames are never treated as independent.

**Confidence intervals** are 95 % percentile sequence-cluster bootstrap
intervals with 2 000 resamples:

- **Per seed:** paired across models.
- **Pooled over seeds:** a two-stage bootstrap that resamples sequences
  (shared by both models) and, independently, each model’s seeds.

**Decision rules**, frozen before test access:

- **Criterion A** is met if every clause’s CI lies entirely on the
  passing side:
  - A1: Chamfer ratio ≤ 1.15 and F difference ≥ −0.05;
  - A2: at least 100× fewer parameters and at least 5× fewer GMAC;
  - A3: Tiny-L improves Chamfer over Tiny-S by less than 10 %.
- **Claim C** is “Supported” if either:
  - 1)  at least one of OR-Chamfer, OR-HD95 and BR-MAE has a pooled CI
        entirely favouring Tiny-S; or
  - \(b\) the uncertainty is informative: mean ρ ≥ 0.3, ρ CI excluding
    0, and AUSE-ratio upper bound \< 0.8.
- **Multiplicity:** Holm over the three geometry tests, and
  Holm/Bonferroni over all four success paths ([Holm
  1979](#ref-holm1979)).

A CI that contains 0 is never read as equivalence.

**Timing of the Claim C definitions.** The claim and its thresholds were
pre-registered. Its *operational* definitions (boundary region, BR-MAE,
degeneracy rule, multiplicity) were written after the seed-0 validation
Chamfer/HD95 comparison was known. They were fixed before any boundary
or uncertainty result existed and before test access.

## 4.5 One-time test and latency measurement

**Test lock.** The test split was blocked in code until a lock file
existed. Before any test frame was read, the following were frozen with
SHA-256 hashes: checkpoints, the AE, the sampler (DDIM-1, η = 0,
trailing, EMA, noise seed 1234), τ\*, the metric code and the decision
rules. The test then ran once on 2026-11-15, and nothing was tuned or
re-run on it.

**Latency.**

- **What is measured:** end to end on one TPU v6e chip in fp32: radar
  encoding, every denoiser call, AE decoding and the host copy.
  Compilation is excluded.
- **Repetitions:** the median of 50 timed calls after 5 warm-up calls at
  batch 1, and 20 calls at batch 32.
- **Input:** latency does not depend on the split, so it was measured on
  one validation frame.

\[M\] marks measured and \[C\] calculated quantities. No estimated value
appears in any table.

# 5 Results

## 5.1 Main test comparison

| Model | OR-CD (m) ↓ | OR-F@0.25 ↑ | OR-IoU ↑ | OR-HD95 (m) ↓ | Range MAE (m) ↓ | UPF ↓ | Unmasked CD (m) ↓ |
|----|----|----|----|----|----|----|----|
| B0 CFAR (classical) | 0.999 | 0.206 | 0.038 | 2.69 | – | 0.51 | 1.34 |
| Regression-S (3 seeds) | 0.297 (0.293–0.301) | 0.669 | 0.847 | 1.230 | 0.675 | 0.32 | 1.06 |
| **Tiny-S DDIM-1** (3 seeds, deployed) | 0.299 (0.297–0.302) | 0.673 | 0.850 | 1.234 | 0.614 | 0.28 | 1.08 |
| Tiny-S DDIM-5 (3 seeds) | 0.314 (0.308–0.326) | 0.651 | 0.830 | 1.288 | 0.746 | 0.29 | 1.05 |
| Tiny-L DDIM-1 (1 seed) | **0.284** | 0.692 | **0.855** | **1.184** | 0.597 | 0.28 | 1.06 |
| SD2-Radar-Large (1 step) | 0.289 | **0.695** | 0.810 | 1.256 | **0.574** | **0.17** | **0.30** |

**Table 2.** One-time test results (7 368 frames, 8 sequences, frozen
τ\* = 0.70). All quality columns except the last two are
*observed-region* measurements. Three-seed rows give seed means, with
the seed range of OR-CD in parentheses. Per-row 95 % sequence-bootstrap
CIs are wide (about ±0.05 m for OR-CD) because sequences differ, which
is why models are compared with paired tests in §5.2–5.4.

**What the table shows.**

- **The models use the radar.** Every learned model reconstructs
  observed geometry about 3.4× better than CFAR on the same heatmap
  (0.28–0.30 m vs 1.00 m), and replacing the radar destroys the result
  (Table 3).
- **The learned models are close on observed geometry:** 0.284–0.299 m.
  They differ outside the observed region: our three model families have
  about 3.5× higher **unmasked** Chamfer than SD2-Radar-Large (1.05–1.08
  vs 0.30 m), and their UPF is 0.28–0.32 against 0.17. SD2 is not better
  on observed geometry, but our models place many more points in
  directions the LiDAR never observed (§5.6, §8).
- **Test is harder than validation.** OR-Chamfer is 0.06–0.07 m higher
  than on held-out validation for every learned model (Appendix B),
  while the model ranking is essentially unchanged. The longboard
  sequences, present only in test, are the likely cause.

| Model                      | Zero radar         | Shuffled radar     |
|----------------------------|--------------------|--------------------|
| Regression-S s0 / s1 / s2  | 1.62 / 2.46 / 4.15 | 1.32 / 1.32 / 1.33 |
| Tiny-S DDIM-1 s0 / s1 / s2 | 3.37 / 1.02 / 1.71 | 1.35 / 1.35 / 1.35 |
| Tiny-L DDIM-1              | 2.98               | 1.34               |
| SD2-Radar-Large            | 1.26               | 1.38               |

**Table 3.** Radar controls on test: OR-Chamfer (m) at τ\* on a fixed
960-frame subset. With the correct radar the values are 0.28–0.30 m, so
every model and seed meets the proposal’s criterion of being clearly
better than zero or shuffled radar. Zero-radar inputs produce a few
empty frames (up to 5.6 %), which receive the 7.59 m penalty.

## 5.2 Criterion A: does the lightweight model approach the large reference?

<figure>
<img src="../figures/out/F28T_criterion_a_test.png" style="width:100.0%"
alt="Figure 2. Criterion A on the test split. A1: OR-Chamfer ratio and OR-F difference of Tiny-S (DDIM-1) vs SD2-Radar-Large, per seed (paired sequence bootstrap) and pooled over three seeds (two-stage bootstrap); bars are 95 % CIs. A3: Chamfer improvement of Tiny-L over Tiny-S. Dashed lines mark the pass thresholds. A clause passes only if its whole CI lies on the passing side, which holds for every clause." />
<figcaption aria-hidden="true"><strong>Figure 2.</strong> Criterion A on
the test split. A1: OR-Chamfer ratio and OR-F difference of Tiny-S
(DDIM-1) vs SD2-Radar-Large, per seed (paired sequence bootstrap) and
pooled over three seeds (two-stage bootstrap); bars are 95 % CIs. A3:
Chamfer improvement of Tiny-L over Tiny-S. Dashed lines mark the pass
thresholds. A clause passes only if its whole CI lies on the passing
side, which holds for every clause.</figcaption>
</figure>

| Clause | Quantity | Test \[95 % CI\] | Threshold | Verdict | Validation |
|----|----|----|----|----|----|
| A1 | OR-CD ratio Tiny-S / SD2 | 1.033 \[0.992, 1.061\] | ≤ 1.15 | met | 1.006 \[0.968, 1.041\] |
| A1 | OR-F difference Tiny-S − SD2 | −0.022 \[−0.039, −0.005\] | ≥ −0.05 | met | −0.016 \[−0.030, −0.005\] |
| A2 | Parameter ratio SD2 / Tiny-S \[C\] | 281× | ≥ 100× | met | same |
| A2 | GMAC ratio SD2 / Tiny-S \[C\] | 9.1× | ≥ 5× | met | same |
| A3 | Chamfer improvement Tiny-L over Tiny-S | 5.0 % \[3.3, 6.7\] | \< 10 % | met | 7.7 % \[5.4, 9.5\] |

**Table 4.** Criterion A (decision rule frozen before test access).
Tiny-S = mean of three seeds.

**Which model meets the criterion: Tiny-S.**

- **A1, per seed.** Its Chamfer ratio to SD2 is 1.027, 1.029 and 1.043,
  and every per-seed F difference has its CI inside the −0.05 margin.
- **Close, but not better.** SD2’s F-score advantage (0.022) is
  statistically significant, although inside the pre-registered margin.
  The gap also widened slightly from validation to test (ratio 1.006 →
  1.033).
- **Why Tiny-L does not satisfy A2.** Tiny-L is the most accurate model
  on most observed-region metrics, but SD2 has only 34× more parameters
  than Tiny-L (925.5 / 27.0 M), short of the required 100×.
- **What A3 shows.** Increasing capacity 8× buys 5 %, so capacity is not
  the main bottleneck. A3 is qualified: Tiny-L has one seed, so its seed
  variation is not in the interval, and Tiny-M was not trained.

## 5.3 Efficiency and the quality–latency trade-off

| Model | Params (M) \[C\] | GMAC/frame \[C\] | Batch-1 latency, median / p95 (ms) \[M\] | Batch-32 per frame (ms) \[M\] | Peak device memory (GB) \[M\] |
|----|----|----|----|----|----|
| Regression-S | 3.29 | 11.05 | 14.1 / 14.3 | 2.05 | 0.43 |
| **Tiny-S DDIM-1** | 3.29 | 11.05 | **14.9 / 15.1** | **2.05** | 0.92 |
| Tiny-S DDIM-5 | 3.29 | 12.31 | 47.5 / 47.7 | – | 0.92 |
| Tiny-L DDIM-1 | 27.0 | 15.67 | 14.7 / 14.8 | 2.26 | 1.63 |
| Tiny-L DDIM-5 | 27.0 | 35.42 | 47.2 / 47.4 | – | 1.63 |
| SD2-Radar-Large | 925.5 | 101.07 | 58.6 / 58.8 | 7.65 | ≤ 5.86\* |

**Table 5.** Efficiency on one TPU v6e chip (fp32, end to end,
compilation excluded). \*SD2’s peak memory was measured after Tiny-S in
the same process and is therefore an upper bound.

<figure>
<img src="../figures/out/F27T_final_test_pareto.png"
style="width:100.0%"
alt="Figure 3. Test OR-Chamfer versus measured TPU latency at batch 1 (left) and calculated GMAC per frame (right). Filled markers are Pareto-optimal within each panel; three-seed models show the seed mean with min–max bars. SD2-Radar-Large is dominated in both panels. The 14.1–14.9 ms differences among Regression-S, Tiny-S DDIM-1 and Tiny-L DDIM-1 are within per-call overhead and should not be ranked." />
<figcaption aria-hidden="true"><strong>Figure 3.</strong> Test
OR-Chamfer versus measured TPU latency at batch 1 (left) and calculated
GMAC per frame (right). Filled markers are Pareto-optimal within each
panel; three-seed models show the seed mean with min–max bars.
SD2-Radar-Large is dominated in both panels. The 14.1–14.9 ms
differences among Regression-S, Tiny-S DDIM-1 and Tiny-L DDIM-1 are
within per-call overhead and should not be ranked.</figcaption>
</figure>

**Speed.** Every model runs far inside the 200 ms radar period. Tiny-S
DDIM-1 is 3.9× faster than SD2 at batch 1 and 3.7× at batch 32.

**Why the speed-up is smaller than the compute ratio (9.1×).** At this
model size, fixed per-call overhead dominates TPU time. Measured
components are 2.16 ms for the radar encoder, 7.60 ms per denoiser call
and 2.83 ms for the AE decoder. For the same reason, the 8× larger
Tiny-L costs no measurable batch-1 latency.

**Cost of steps.** Each extra DDIM step adds about 8.5 ms; this is
derived from the DDIM-1 and DDIM-5 measurements. Measured Tiny-S
latencies are 22.8, 90.8 and 430 ms for 2, 10 and 50 steps.

**Pareto front (Figure 3).**

- Regression-S, Tiny-S DDIM-1 and Tiny-L DDIM-1 form the front.
- SD2 is dominated.
- Five DDIM steps cost 3× the latency and give *worse* geometry.

## 5.4 Claim C: what does diffusion add over regression?

| Test (Tiny-S DDIM-1 − Regression-S, pooled over 3 + 3 seeds) | Difference \[95 % CI\] | p | Result | Validation |
|----|----|----|----|----|
| OR-Chamfer (τ\*) | +0.0015 \[−0.0085, +0.0155\] m | 0.83 | no established difference | −0.0054 \[−0.0118, +0.0005\] m |
| OR-HD95 (τ\*) | +0.003 \[−0.034, +0.046\] m | 0.87 | no established difference | not significant |
| Boundary range MAE, δ = 0.5 m | **−0.060 \[−0.085, −0.034\] m** | 0.0005 | Tiny-S lower | −0.055 \[−0.091, −0.023\] m |
| Uncertainty: Spearman ρ(spread, error) | **0.425 \[0.385, 0.457\]** | 0.0005 (one-sided) | informative (≥ 0.3) | 0.429 \[0.406, 0.455\] |
| Uncertainty: AUSE / random | **0.489 \[0.446, 0.537\]** | 0.0005 | informative (upper bound \< 0.8) | 0.462 \[0.432, 0.496\] |

**Table 6.** Claim C on test: frozen addendum, two-stage bootstrap over
sequences and seeds, bootstrap p-values with a floor of 1/2000. BR-MAE
uses the 7 360 test frames that have a boundary region. **Verdict:
Supported** on test and on validation, through the boundary path and the
uncertainty path. It is not supported through Chamfer or HD95.

<figure>
<img src="../figures/out/F26T_claim_c_full_test.png"
style="width:100.0%"
alt="Figure 4. Claim C on the test split. Left: Tiny-S DDIM-1 minus Regression-S per seed and pooled (diamonds), with 95 % CIs, for OR-Chamfer, OR-HD95 and boundary range MAE (δ = 0.5 m primary; starred δ values are sensitivity analyses). Negative values favour diffusion. Middle: per-frame Spearman ρ between the 8-sample spread and the deployed draw’s error, and the AUSE ratio (filled: K = 8; outline: the 7 non-deployed draws only). Right: per-sequence means. Dashed lines: frozen criteria." />
<figcaption aria-hidden="true"><strong>Figure 4.</strong> Claim C on the
test split. Left: Tiny-S DDIM-1 minus Regression-S per seed and pooled
(diamonds), with 95 % CIs, for OR-Chamfer, OR-HD95 and boundary range
MAE (δ = 0.5 m primary; starred δ values are sensitivity analyses).
Negative values favour diffusion. Middle: per-frame Spearman ρ between
the 8-sample spread and the deployed draw’s error, and the AUSE ratio
(filled: K = 8; outline: the 7 non-deployed draws only). Right:
per-sequence means. Dashed lines: frozen criteria.</figcaption>
</figure>

**Global geometry: no advantage.**

- Pooled over seeds, Tiny-S and Regression-S are not distinguishable on
  OR-Chamfer or OR-HD95. This is not evidence of equivalence: no
  equivalence margin was defined.
- Seed 0 of Tiny-S even has a slightly *higher* HD95 than seed 0 of
  Regression-S (+0.018 m \[+0.004, +0.037\]).
- On test, OR-F and OR-IoU also show no established difference, whereas
  on validation they favoured Tiny-S (Appendix B).

**Range error: lower, but not specifically at boundaries.**

- Tiny-S’s boundary range error is lower in every seed (−0.058, −0.064
  and −0.057 m), in all 24 sequence–seed pairs, and for δ = 0.25 m and 1
  m.
- The whole-image range MAE is also lower (−0.060 m \[−0.082, −0.038\]),
  as is UPF (−0.044 \[−0.113, −0.010\]).
- The relative boundary gain (7.1–7.8 %) is no larger than the
  whole-image range-MAE gain (8.1–10.4 %). The improvement is therefore
  general, not boundary-specific.
- With five DDIM steps the boundary result reverses: +0.081 m \[+0.046,
  +0.130\], worse than regression.

**Uncertainty that ranks errors.**

- **Ranking.** The spread of eight one-step samples ranks the deployed
  sample’s range errors well above chance. Removing the most uncertain
  pixels first gets about halfway to the oracle ordering.
- **Consistency.** This holds in every sequence and seed: per-pair ρ is
  0.30–0.50 and the worst AUSE ratio is 0.64.
- **No self-correlation artefact.** Using only the 7 non-deployed draws
  gives ρ = 0.416, so the result does not depend on the deployed draw
  being among the samples.
- **Cost.** The deterministic regressor has no such signal. Obtaining it
  costs eight network calls, which we did not benchmark as a batch.
- **Not calibrated.** The spread ranks errors but is not a calibrated
  interval in metres; calibration was not tested.

**Multiplicity.**

- Holm over the three geometry tests rejects only the boundary test
  (adjusted p 0.0015).
- Holm and Bonferroni over all four success paths reject the boundary
  and uncertainty tests (adjusted p 0.002).
- The verdict is the same under every correction.

## 5.5 Ablations: sampling steps and model scale

| Setting | Split, frames, τ | OR-CD (m) | ΔOR-CD vs DDIM-1 | ΔOR-F | ΔRange MAE (m) | ΔOR-HD95 (m) | Latency \[M\] |
|----|----|----|----|----|----|----|----|
| Tiny-S s0 DDIM-1 | val, 512, 0.5 | 0.224 | – | – | – | – | 14.9 ms |
| Tiny-S s0 DDIM-2 | val, 512, 0.5 | 0.224 | +0.000 \[−0.005, +0.006\] | −0.008 \[−0.023, +0.002\] | +0.041 \[+0.028, +0.059\] | −0.055 \[−0.101, −0.027\] | 22.8 ms |
| Tiny-S s0 DDIM-5 | val, 512, 0.5 | 0.236 | +0.012 \[+0.004, +0.023\] | −0.027 \[−0.051, −0.011\] | +0.105 \[+0.077, +0.142\] | −0.028 \[−0.059, −0.008\] | 47.5 ms |
| Tiny-S s0 DDIM-10 | val, 512, 0.5 | 0.244 | +0.020 \[+0.010, +0.035\] | −0.039 \[−0.068, −0.021\] | +0.144 \[+0.107, +0.192\] | +0.003 \[−0.038, +0.038\] | 90.8 ms |
| Tiny-S DDIM-50 / DDPM-1000 | – | not evaluated | – | – | – | – | 430 ms / not timed |
| Tiny-S DDIM-5, 3 seeds | **test**, 7 368, 0.70 | 0.314 | +0.016 | −0.022 | +0.13 | +0.05 | 47.5 ms |
| Tiny-L DDIM-1 (scale 8×) | **test**, 7 368, 0.70 | 0.284 | −0.015 (−5.0 % \[3.3, 6.7\]) | +0.019 | −0.017 | −0.050 | 14.7 ms |

**Table 7.** Ablations. Upper block: validation step diagnostic (Tiny-S
seed 0, fixed 512-frame subset, identical noise per frame, τ = 0.5;
differences are paired, with 95 % sequence-bootstrap CIs). Lower block:
test differences from seed means relative to Tiny-S DDIM-1 (Table 2);
the Tiny-L percentage CI is from criterion A3.

**More DDIM steps do not help.**

- **Validation (seed 0).** OR-Chamfer, OR-F, IoU and range MAE degrade
  monotonically from 1 to 10 steps, and stochastic sampling (η = 1) does
  not recover them (Appendix Figure C2). Only HD95 improves slightly at
  2–5 steps.
- **Test.** DDIM-5 is worse than DDIM-1 for both Tiny-S and Tiny-L
  (Tiny-L: +0.009 m OR-Chamfer).
- **Diagnostic.** The x₀-prediction error on the six *supervised* latent
  rows rises with every additional step (0.546 → 0.743 → 0.802 for
  1/5/10 steps).
- **A plausible explanation (not tested further).** The model is most
  accurate at $`t=999`$, where it has learned a near-deterministic
  radar-to-latent map. At intermediate timesteps its own earlier
  predictions become inputs.
- **Untested budgets.** DDIM-50 and DDPM-1000 quality were not
  evaluated, so the proposal’s full step-budget comparison is
  incomplete.

**Scale.** Tiny-L is better than Tiny-S on observed geometry. The gain
is modest (5 %) and costs no measurable batch-1 latency, but it comes
from a single seed.

## 5.6 Qualitative results (validation only)

<figure>
<img src="../figures/out/F30_sample_grid.png" style="width:100.0%"
alt="Figure 5. Radar input, LiDAR ground truth and Tiny-S point clouds with 1 and 5 DDIM steps, top-down view with forward pointing up, on pre-listed validation frames (no test data; frames fixed before any result existed). Radar: input power, maximum over elevation. Points: black = inside the LiDAR-observed region (scored); orange = UNKNOWN direction (unverifiable, counted in UPF). Labels: per-frame OR-Chamfer. The predictions recover the observed walls and floor rings. They add surfaces in unobserved directions (orange) and become noisier with five steps. All panels come from outputs saved during the frozen validation evaluation; no new inference was run." />
<figcaption aria-hidden="true"><strong>Figure 5.</strong> Radar input,
LiDAR ground truth and Tiny-S point clouds with 1 and 5 DDIM steps,
top-down view with forward pointing up, on pre-listed
<em>validation</em> frames (no test data; frames fixed before any result
existed). Radar: input power, maximum over elevation. Points: black =
inside the LiDAR-observed region (scored); orange = UNKNOWN direction
(unverifiable, counted in UPF). Labels: per-frame OR-Chamfer. The
predictions recover the observed walls and floor rings. They add
surfaces in unobserved directions (orange) and become noisier with five
steps. All panels come from outputs saved during the frozen validation
evaluation; no new inference was run.</figcaption>
</figure>

We did not render test predictions, because doing so would require
reading test labels again. Figure 5 and Appendix Figure C3, which shows
range images of all four learned models, use the validation gallery
frames listed in the launch scripts before any results existed.

Three patterns are consistent with the metrics:

1.  **Observed structure is similar across models.** Walls, floors and
    openings are recovered at similar ranges, and per-frame OR-Chamfer
    differs by a few centimetres between models.
2.  **Our models over-predict into unobserved directions.** They fill
    unobserved directions with smooth, plausible surfaces.
    SD2-Radar-Large leaves them mostly empty and reproduces the LiDAR’s
    beam pattern (Figure C3). This is the UPF and unmasked-Chamfer gap
    of Table 2.
3.  **Thin structures are lost.** Every model smooths thin structures
    such as poles.

# 6 Coverage of the Project Requirements

| Requirement (proposal) | Status | Evidence in this report |
|----|----|----|
| **B1** Paired radar/LiDAR data, duplicate exclusion, synchronisation | complete; target **modified** to observed-region supervision | §3.1–3.2 |
| **B1** LiDAR AE → 4×16×64 latent | complete | §3.3; Appendix Figure C5 |
| **B1** Forward noising, ≥ 2 schedules, noised-latent utility, timestep MLP | complete in code and unit-tested; **only cosine trained** (no schedule comparison) | §3.5 |
| **B1** Conv3D radar encoder, range collapse, zero-init multi-scale injection | complete | §3.4, Table 3 |
| **B1** x₀-prediction **compared with ε-prediction** | **partial**: ε implemented and tested, **not trained** | §3.5, §8 |
| **B1** Latent + Tversky + Huber + normal + truncated Chamfer losses; EMA | complete (masked variants) | §3.5, §4.1 |
| **B2** DDPM ancestral sampling, decode, back-project, EMA | **partial**: implemented and unit-tested against `diffusers`; **never run on a trained model** | §3.5, §8 |
| **B3** DDIM with budgets 1–50 and accuracy–latency trade-off | **partial**: quality for 1/2/5/10, latency for 1/2/5/10/50; DDIM-50 quality not run | §5.3, §5.5 |
| **D1** Training logs and loss curves | complete | Appendix Figures C5, C6 |
| **D2** Sample grids with DDPM (a) and with DDIM budgets (b) | \(a\) **not completed**; (b) partial (DDIM-1/5, validation) | Figure 5, Figure C3 |
| **D2** IoU, Chamfer, Hausdorff, F@0.25 m; radar ablation; params, latency | complete (observed-region versions + unmasked diagnostics) | Tables 2–5 |
| **D3** Hyperparameters and commands | complete | Appendix A; `radar_ldm/README.md` |
| **Optional:** temporal multi-frame conditioning | **not completed** | §8 |
| Additional exploration: diffusion vs regression (3 seeds), boundary error, sampling uncertainty | complete, test-confirmed | §5.4 |

**Table 8.** Coverage of the proposal’s Basic Requirements (B1–B3),
Basic Deliverables (D1–D3) and Optional Requirement. A full audit with
code references is in `report/REQUIREMENTS_COVERAGE.md`.

# 7 Discussion

**Why the lightweight model works on observed geometry.**

- **Smaller task.** The proposal’s hypothesis was that a LiDAR range
  image is largely determined by the radar measurement and does not need
  a billion-parameter image prior. The evidence is consistent with it.
  Three design choices make the task small:
  - a task-specific 4 × 16 × 64 latent;
  - an encoder that keeps the full range–elevation–azimuth cube until a
    *learned* range collapse;
  - losses restricted to what the LiDAR measured.
- **Capacity is not the bottleneck.** An 8× larger denoiser gains only 5
  %.
- **One step is enough.** With x₀-prediction and trailing spacing, a
  single network call is the best sampler, so inference costs one
  encoder pass, one denoiser pass and one decoder pass.

**Where it fails.**

- **Unobserved directions.** The same observed-region training that
  makes the task tractable removes every penalty for predicting surfaces
  where the LiDAR has no measurement. Our models use that freedom: 27–38
  % of their in-band points lie in unobserved directions, against 17 %
  for SD2. Under the unmasked protocol, SD2’s Chamfer is about 3.5×
  lower.
- **Implication for use.** Whether the extra surfaces are correct cannot
  be verified with this data. A planner that treats predicted surfaces
  as obstacles would see many unverified obstacles. The observed-region
  result is therefore *not* evidence of complete 3-D scene
  reconstruction.

**What diffusion adds, and what it does not.**

- **Not more accurate.** A deterministic regressor with the same
  network, losses and compute matches Tiny-S on Chamfer and HD95. We
  therefore make no claim that diffusion is generally more accurate than
  regression for this task.
- **Two measurable benefits.**
  - Lower range errors, which is a training effect, because the deployed
    sampler is a single call.
  - A per-pixel uncertainty that ranks errors and is available simply by
    drawing more noise samples.
- **Interpretation.** One-step Tiny-S behaves like a regressor that was
  trained on noisy inputs at all timesteps and receives random noise at
  test time. Iterative refinement does not help: more steps hurt on
  every metric except HD95 at 2–5 steps on validation.
- **Possible remedies (not tested).** Distillation-style one-step
  objectives ([Song et al. 2023](#ref-song2023consistency)) or
  step-aware training might change this.

| Claim | Evidence | Strength |
|----|----|----|
| Tiny-S approaches SD2-Radar-Large on observed geometry at far lower cost | Table 4: A1 ratio 1.033 \[0.992, 1.061\], F diff −0.022 \[−0.039, −0.005\]; A2 281× params, 9.1× GMAC; 3.9× latency \[M\] | Strong for the observed region (pre-registered, 3 seeds, one-time test); does **not** extend to unmasked reconstruction |
| More capacity helps little | A3: 5.0 % \[3.3, 6.7\] | Moderate (Tiny-L: 1 seed) |
| Diffusion improves global geometry over regression | OR-CD +0.0015 \[−0.0085, +0.0155\]; HD95 +0.003 \[−0.034, +0.046\] | **Not supported** (no established difference; not equivalence) |
| Diffusion lowers range error, including near boundaries | BR-MAE −0.060 \[−0.085, −0.034\]; whole-image −0.060 \[−0.082, −0.038\]; 24/24 sequence–seed pairs | Strong; **not boundary-specific** |
| Sample spread ranks errors | ρ 0.425 \[0.385, 0.457\]; AUSE ratio 0.489 \[0.446, 0.537\] | Strong for ranking; calibration untested |
| One step is the best sampler | DDIM-5 worse on test (Table 2); DDIM 1→10 monotone on validation (Table 7) | Moderate (DDIM-50/DDPM not evaluated) |

**Table 9.** Claims and the evidence supporting them.

# 8 Limitations

**Evaluation scope.**

- **Observed region only.** OR metrics cover about 20 % of the image, a
  vertical band of about 33–50°.
  - Under the original unmasked protocol, SD2-Radar-Large is far better
    on test (Chamfer 0.30 m vs 1.02–1.12 m for our models).
  - Our models produce many more points in unobserved directions (UPF
    0.27–0.38 vs 0.17 on test), and their correctness cannot be checked.
  - Observed-region quality does not establish complete 3-D
    reconstruction quality.
- **Distribution shift.** The test split is harder than validation
  (+0.06–0.07 m OR-Chamfer for every learned model) and contains
  longboard sequences that do not occur in validation.
- **Threshold at the grid edge.** τ\* = 0.70 lies at the upper edge of
  the pre-registered grid for every model. The grid was not extended
  after the results were seen.

**Statistical power.**

- **Few independent units.** There are 8 test sequences. Tiny-S and
  Regression-S have 3 seeds; **Tiny-L has 1 seed** and SD2 one fixed set
  of weights. Tiny-L’s seed variability is not in any interval, and
  non-significant differences are not evidence of equivalence.
- **Seed-0 optimiser path.** Tiny-S seed 0 used a non-capturable AdamW
  implementation; the later seeds used a capturable one. The update rule
  is identical, but this cannot be separated from the seed effect. Seed
  0 is the weakest Tiny-S seed on validation.

**Claim C.**

- **Definitions partly post hoc.** The operational definitions were
  written after the seed-0 validation Chamfer/HD95 comparison was known,
  though before any boundary or uncertainty result and before test
  access.
- **No global geometry gain.** Diffusion shows no global Chamfer or HD95
  advantage over regression.
- **Not boundary-specific.** The boundary gain is no larger than the
  whole-image range gain.
- **Uncertainty is a ranking.** It is informative for ordering errors
  but is not calibrated in metres.

**Sampling.**

- DDIM-5 is worse than DDIM-1 on Chamfer, F-score, range MAE and
  boundary error.
- DDIM-50 and DDPM-1000 quality were not evaluated.

**Baselines and timing.**

- SD2-Radar-Large is a single, previously trained system with a
  different backbone, autoencoder and *unmasked* training labels, so the
  comparison is system-level, not controlled.
- B0 is one CFAR configuration.
- Latency is measured on a TPU v6e in fp32 only; there is no
  embedded-hardware or bf16 timing.

**Data.**

- Nearest-timestamp pairing without motion compensation (up to 50 ms).
- Coarse radar elevation resolution.
- 7.59 m maximum range.

**Proposed but not executed.** These experiments were planned but not
run, and are not presented as results:

- temporal multi-frame conditioning (the proposal’s optional
  requirement);
- the noise-schedule comparison (linear schedule) and ε-prediction
  training;
- DDPM sampling of trained models and the DDPM sample grids;
- DDIM-50 quality;
- the elevation-collapse control;
- Tiny-M;
- EMA versus raw weights.

# 9 Conclusion

We asked whether a lightweight radar-conditioned latent model can
reconstruct useful LiDAR geometry at much lower cost than a large
pretrained reference, and what diffusion adds over regression.

**Lightweight model.** On LiDAR-observed directions, a 3.3 M-parameter
model trained from scratch and sampled with one DDIM step meets a
pre-registered margin of a 925 M SD2-initialized model on a once-used
test split. Its OR-Chamfer is 0.299 vs 0.289 m, with 281× fewer
parameters, 9.1× fewer operations and 3.9× lower measured latency.

**Diffusion versus regression.** Diffusion does not beat an
architecture-matched regressor on Chamfer or HD95. Its benefits are
lower range errors and a sample spread that ranks errors, and more
sampling steps hurt.

**Main limitation.** Our models over-predict in directions the LiDAR
never observes, so the large reference remains far better under unmasked
evaluation.

**Future work.**

- Supervision that penalises unverified surfaces, for example weak
  negatives from LiDAR beams without returns.
- The unexecuted temporal conditioning.
- A calibrated uncertainty.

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
| AE-v1 | base 32, latent 4 × 16 × 64 (tanh); 20 k steps, batch 32, AdamW 2e-4, 500 warm-up steps, cosine; fp32; BCE + Tversky (α 0.3, β 0.7) on V, Huber (β 0.05, ×5) + normal (×0.2) on OCCUPIED; hole-filled encoder input |
| Latent standardisation | per channel, 2 048 training frames: mean (0.014, 0.027, −0.009, −0.035), std (0.214, 0.177, 0.208, 0.166) |
| Diffusion | T = 1000, cosine (s = 0.008), x₀-parameterisation, t ~ U{0..999}; latent MSE on latent rows 6–11, λ_lat = 1 |
| Geometry loss weights | BCE 1, Tversky 1, range Huber 5, normal 0.2, truncated Chamfer 0.1 (2 048 + 2 048 points, 1 m truncation) |
| Optimiser | AdamW, lr 2e-4 (all models incl. Tiny-L), weight decay 0.01, 1 k warm-up steps, cosine to 0.1 × lr, gradient clipping 1.0 |
| Training | batch 32, 30 000 steps, fp32, EMA 0.999 from step 1 000 |
| Sampling | DDIM, η = 0, trailing spacing; deployed 1 step; noise `torch.Generator().manual_seed(1234)` in batch order |
| Threshold | τ\* = argmax mean OR-F on 512 validation frames over {0.30, 0.35, …, 0.70} → 0.70 for all |
| Statistics | sequence-cluster bootstrap, 2 000 resamples, percentile 95 % CI; two-stage for seeds |

**Table A1.** Hyperparameters.

The full command list (unit tests, AE training, latent cache, diffusion
and regression training, evaluation, latency, GMAC, Claim C, B0, figures
and the freeze check) is in `radar_ldm/README.md`. The core commands:

``` bash
python radar_ldm/scripts/train_ldm.py --data <DATA> --masks <MASKS> \
  --ae ae_v1_frozen.pt --latent_cache latent_cache_ae_v1 --out runs/<id> \
  --device xla --mode diffusion --width 32 --schedule cosine --param x0 \
  --batch 32 --precision fp32 --max_steps 30000 --seed 1 --opt_device_scalars
#   Regression-S: --mode regression ; Tiny-L: --width 128
python radar_ldm/scripts/evaluate.py --model tiny --ckpt <ckpt> --ae ae_v1_frozen.pt \
  --data <DATA> --masks <MASKS> --out <out_dir> --split validation \
  --configs ddim1,ddim5 --radar correct,zero,shuffle --taus 0.5,0.7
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
across seeds).

On validation, the pooled Tiny-S − Regression-S differences are:

- **in Tiny-S’s favour:** OR-F +0.012, OR-IoU +0.007, range MAE −0.051 m
  and UPF −0.023, all with CIs excluding 0;
- **not established:** OR-Chamfer and HD95.

On test, only the range-MAE and UPF advantages remain (Appendix Figure
C1).

# Appendix C — Additional figures

<figure>
<img src="../figures/out/F25T_claim_c_seeds_test.png"
style="width:100.0%"
alt="Figure C1. Regression-S vs Tiny-S on the test split, per seed and pooled, for every metric, at the frozen τ* (middle row) and at fixed τ = 0.5 (bottom row); 95 % CIs. Only range MAE and UPF favour Tiny-S with CIs excluding 0." />
<figcaption aria-hidden="true"><strong>Figure C1.</strong> Regression-S
vs Tiny-S on the test split, per seed and pooled, for every metric, at
the frozen τ* (middle row) and at fixed τ = 0.5 (bottom row); 95 % CIs.
Only range MAE and UPF favour Tiny-S with CIs excluding 0.</figcaption>
</figure>

<figure>
<img src="../figures/out/F23_ddim_step_diagnostic.png"
style="width:100.0%"
alt="Figure C2. DDIM step diagnostic (validation, Tiny-S seed 0, 512 frames, τ = 0.5). Left: x₀ error by sampler step, over all 16 latent rows and split into the 6 supervised and 10 unsupervised rows; the supervised-row error rises with every step. Right: OR-Chamfer and OR-F change relative to DDIM-1, with 95 % sequence-bootstrap CIs." />
<figcaption aria-hidden="true"><strong>Figure C2.</strong> DDIM step
diagnostic (validation, Tiny-S seed 0, 512 frames, τ = 0.5). Left: x₀
error by sampler step, over all 16 latent rows and split into the 6
supervised and 10 unsupervised rows; the supervised-row error rises with
every step. Right: OR-Chamfer and OR-F change relative to DDIM-1, with
95 % sequence-bootstrap CIs.</figcaption>
</figure>

<figure>
<img src="../figures/out/F29_validation_gallery.png"
style="width:100.0%"
alt="Figure C3. Range images on the same validation frames, cropped to the 46-row LiDAR band, at τ* = 0.70. In each block, the top strip is the ground truth, followed by Regression-S, Tiny-S DDIM-1, Tiny-L and SD2-Radar-Large. Light grey = never observed by the LiDAR (not scored, counted in UPF). SD2-Radar-Large leaves unobserved regions mostly empty; our models fill them." />
<figcaption aria-hidden="true"><strong>Figure C3.</strong> Range images
on the same validation frames, cropped to the 46-row LiDAR band, at τ* =
0.70. In each block, the top strip is the ground truth, followed by
Regression-S, Tiny-S DDIM-1, Tiny-L and SD2-Radar-Large. Light grey =
never observed by the LiDAR (not scored, counted in UPF).
SD2-Radar-Large leaves unobserved regions mostly empty; our models fill
them.</figcaption>
</figure>

<figure>
<img src="../figures/out/F02_tiny_vs_large_arch.png"
style="width:100.0%"
alt="Figure C4. Parameters and GMAC per component (calculated). Tiny-M is shown for reference only; it was never trained." />
<figcaption aria-hidden="true"><strong>Figure C4.</strong> Parameters
and GMAC per component (calculated). Tiny-M is shown for reference only;
it was never trained.</figcaption>
</figure>

<figure>
<img src="../figures/out/F06_ae_training.png" style="width:100.0%"
alt="Figure C5. Training and validation curves of the LiDAR autoencoder AE-v1 (proposal deliverable 1)." />
<figcaption aria-hidden="true"><strong>Figure C5.</strong> Training and
validation curves of the LiDAR autoencoder AE-v1 (proposal deliverable
1).</figcaption>
</figure>

<figure>
<img src="../figures/out/F09_tinys_learning_curve.png"
style="width:100.0%"
alt="Figure C6. Tiny-S (seed 0) learning curve: training loss terms, and validation OR-Chamfer, OR-F and UPF every 2 500 steps (512 frames, EMA, τ = 0.5), with zero- and shuffled-radar controls (proposal deliverable 1)." />
<figcaption aria-hidden="true"><strong>Figure C6.</strong> Tiny-S (seed
0) learning curve: training loss terms, and validation OR-Chamfer, OR-F
and UPF every 2 500 steps (512 frames, EMA, τ = 0.5), with zero- and
shuffled-radar controls (proposal deliverable 1).</figcaption>
</figure>

# Appendix D — Reproducibility and freeze integrity

**Frozen test inputs.** `review/FINAL_TEST_FREEZE.json` lists every
checkpoint, the AE, the SD2 weights, τ\*, the sampler, the decision
rules and the SHA-256 of 40 local files. `TEST_LOCK.json` binds the test
approval to that file’s hash. Per-frame test outputs are committed under
`results/final_test/`.

**One post-freeze presentation change.** After the one-time analysis,
the y-axis label of the F27T plot (Figure 3) was found to read “held-out
validation”, because the label was hard-coded in the plotting script.

- **What changed:** the label was made split-aware and only the plot was
  regenerated. The F27T data files are byte-identical before and after.
- **Consequence:** `test_freeze.py verify` reports exactly one intended
  hash mismatch, for that script.
- **Freeze file unchanged:** the freeze file was left as the record of
  what ran.

**Figures added after the test.** Figure 1 (schematic) and Figures 5 and
C3 (validation samples) were made while writing this report. They use
only code and saved validation outputs and read no test data.

**Compute.** All TPU sessions of the project, including failed attempts,
cost \$39.78 (measured per-session costs); the test session cost \$2.21.
