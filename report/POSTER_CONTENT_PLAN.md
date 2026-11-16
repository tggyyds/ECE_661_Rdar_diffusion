# Poster content plan, to be finalised in the official "ECE661 Poster Template"

## Status: the template is required before the poster can be finalised
- The official **ECE661 Poster Template was not found** in the repository, the home directory or system paths (searched for poster/template files, .pptx, .potx and .tex).
- Its dimensions, orientation, fonts, colour scheme, logo and section boxes are therefore **unknown**. No editable poster or poster PDF has been produced, and nothing here claims template compliance.
- **To finalise:** put the template file (for example `.pptx` or `.tex`) in `report/poster/`. The content below can then be placed into its boxes, and an editable source and PDF exported.

Below, the content is organised by the six sections the course requires. Sizes are given as *fractions of the poster area*, so they can be mapped onto any template.

---

## Header
- **Title:** Lightweight Radar-Conditioned Latent Diffusion for LiDAR-like Reconstruction
- **Subtitle:** ECE 661 Project 7: 3.3 M parameters, one DDIM step, ColoRadar cascaded radar
- **Authors:** [Group member names]. *Open:* the proposal lists three placeholders.

## 1. Introduction and motivation, with highlighted contributions (≈ 15 %)
**Motivation** (3 bullets, ≤ 12 words each):
- mmWave radar works in smoke and darkness, but its data are coarse and noisy.
- Large pretrained diffusion models densify well, but are too heavy for robots.
- Question: can a *small* model match a large one, and does diffusion help?

**Research question** (boxed, one sentence): Can a lightweight radar-conditioned latent model reconstruct LiDAR geometry at far lower cost than a large pretrained reference, and what does diffusion add over regression?

**Contributions** (3 numbered, highlighted boxes):
1. **Lightweight reconstruction:** 3.3 M parameters, 1 step, within the pre-registered margin of a 925 M SD2 model on observed geometry.
2. **Controlled evaluation:** five systems, observed-region metrics, measured TPU latency, sequence/seed-aware CIs, test used once.
3. **Diffusion vs regression (3 seeds):** no Chamfer gain; lower range and boundary error; uncertainty that ranks errors.

## 2. Methodology (≈ 25 %, central)
- **Large figure:** F01 pipeline (`figures/out/F01_architecture.pdf`), at least 40 % of the poster width.
- **Side panel "What is supervised":** a small graphic of the three labels (OCCUPIED / FREE / UNKNOWN) with the sentence "65 % of the target is never observable, so we train and score only where the LiDAR measured". This needs a simple re-drawn graphic, or a crop of `review/fov_audit/out/V1_obs_mask_samples.pdf` (train/validation data only).
- **Key equations (2):**
  - the one-step inference $\hat x=\mathcal D(\sigma f_\theta(z_T,999,r)+\mu)$;
  - the loss $\mathcal L$ (latent on band rows + BCE + Tversky + 5 Huber + 0.2 normal + 0.1 Chamfer).
- **Model box** (mini Table 1): Tiny-S 3.29 M / Tiny-L 27.0 M / Regression-S 3.29 M / SD2-Radar-Large 925.5 M / CFAR.

## 3. Experimental evaluation supporting the claims (≈ 30 %)
- **Table (main, test, observed region):**

  | Model | OR-CD (m) | OR-F | UPF | Unmasked CD (m) | Params | Latency |
  |---|---|---|---|---|---|---|
  | CFAR | 0.999 | 0.206 | 0.51 | 1.34 | – | – |
  | Regression-S | 0.297 | 0.669 | 0.32 | 1.06 | 3.29 M | 14.1 ms |
  | **Tiny-S (1 step)** | **0.299** | 0.673 | 0.28 | 1.08 | **3.29 M** | **14.9 ms** |
  | Tiny-L | 0.284 | 0.692 | 0.28 | 1.06 | 27.0 M | 14.7 ms |
  | SD2-Radar-Large | 0.289 | 0.695 | 0.17 | 0.30 | 925.5 M | 58.6 ms |

- **Figure:** F27T Pareto (quality vs latency and vs GMAC).
- **Criterion A call-out:**
  - ratio 1.033 [0.992, 1.061] ≤ 1.15 ✓;
  - F difference −0.022 [−0.039, −0.005] ≥ −0.05 ✓;
  - 281× fewer parameters ✓, 9.1× fewer GMAC ✓;
  - Tiny-L gain 5.0 % < 10 % ✓.
  - Note: "Tiny-L is not lightweight: only 34× smaller than SD2."
- **Claim C panel** (reduced Table 6 or a crop of F26T, left and middle panels):
  - CD and HD95: no established difference (CI includes 0);
  - boundary MAE −0.060 [−0.085, −0.034] m;
  - ρ 0.425, AUSE 0.49 of random.
- **Radar controls:** one line, "zero/shuffled radar → OR-CD 1.0–4.2 m (vs 0.28–0.30 m)".

## 4. Discussion and ablations (optional section, ≈ 15 %)
- **Sample grid:** F30 (radar / GT / DDIM-1 / DDIM-5, top-down), labelled **VALIDATION**.
- **Ablation bullets:**
  - More DDIM steps hurt (test DDIM-5: +0.016 m OR-CD).
  - 8× capacity → +5 %.
  - Diffusion's gain is in range error, not boundary-specific.
- **Honest limits** (red-bordered box):
  - SD2 is far better unmasked (0.30 vs ≈ 1.06 m).
  - We over-predict into unobserved directions.
  - The test split is harder (longboard).
  - Tiny-L has one seed.
  - The uncertainty is not calibrated.
  - Not executed: temporal conditioning (the optional requirement), schedule and ε ablations, DDPM sampling.

## 5. Conclusion (≈ 8 %)
- **Main result:** a 3.3 M model with one step matches the margin of a 925 M model on observed geometry, 3.9× faster.
- **Diffusion vs regression:** diffusion ≈ regression on Chamfer; better range error; free error ranking.
- **Next:** penalise unverified surfaces; temporal fusion; calibrated uncertainty.

## 6. Selected references (≈ 4 %, optional)
ColoRadar [Kramer 2022], DDPM [Ho 2020], DDIM [Song 2021], LDM [Rombach 2022], Lotus [He 2025], ControlNet [Zhang 2023], RadarHD [Prabhakara 2023]. Full entries are in `report/references.bib`.

---

## Layout sketch (for a landscape template; adapt to the real template's boxes)
```
+-----------------------------------------------------------------------------------+
| TITLE · authors · ECE 661                                                         |
+--------------------+-------------------------------------+------------------------+
| 1 Motivation       | 2 Method: F01 pipeline (large)       | 3 Results: main table  |
|   question (box)   |   OCC/FREE/UNKNOWN panel + 2 eqs     |   F27T Pareto          |
|   3 contributions  |   model box                          |   Criterion A call-out |
+--------------------+-------------------------------------+------------------------+
| 3 (cont.) Claim C panel     | 4 F30 sample grid (VALIDATION)  | 5 Conclusion          |
|   + radar controls          |   ablation bullets · limits box | 6 References          |
+-----------------------------+---------------------------------+-----------------------+
```

## Asset list (all exist except the label graphic)
| Asset | File | Notes |
|---|---|---|
| Pipeline | `figures/out/F01_architecture.pdf` / `.svg` | vector |
| Pareto | `figures/out/F27T_final_test_pareto.pdf` | enlarge fonts for poster distance (check readability at 1 m) |
| Criterion A | `figures/out/F28T_criterion_a_test.pdf` | optional |
| Claim C | `figures/out/F26T_claim_c_full_test.pdf` | small fonts; consider a 2-panel crop |
| Sample grid | `figures/out/F30_sample_grid.pdf` | validation |
| Label graphic | to be drawn | conceptual; train/validation example only |

## Open items before finalising
1. Get the official template; check size, orientation, mandatory logos, font sizes and section boxes.
2. Author names.
3. Decide how to word the Optional Requirement status. Recommended: state "temporal conditioning (optional requirement) not completed" in the limits box; see `REQUIREMENTS_COVERAGE.md` §5.
4. Poster-scale versions of F26T and F27T (larger fonts). This is plotting only and can be done from the existing data files.
