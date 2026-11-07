# FOV_AUDIT.md — Field-of-view and elevation-supervision audit

Date 2026-11-06. CPU only, real ColoRadar data, no training. Script: `review/fov_audit/fov_audit.py`; numbers: `review/fov_audit/out/audit_stats.json`; figures: `review/fov_audit/out/A1–A7`.
Statistics use **train + validation only** (1 416 frames, every 25th frame of each sequence); the test split was not used for any decision.
Labels: [C] calculated from calibration · [M] measured on data · [P] paper / user statement, not re-verified here.

## 1. Radar: heatmap bins vs physical resolution (A1, A7)

| Quantity | Azimuth | Elevation | Kind |
|---|---|---|---|
| Heatmap bins (ColoRadar `heatmap_cfg.txt`) | 128 over ±78.3° | 32 over ±73.0° (uniform in sin, Δsin = 0.0617 ≈ 3.5° at boresight) | [M] |
| Our preprocessed cube | resampled to uniform spherical centres, same spans | same | [M] |
| Virtual array (`antenna_cfg.txt`, 12 TX × 16 RX) | 86 unique positions, aperture 86·λ/2 | **4 unique positions {0, 1, 4, 6}·λ/2**, i.e. 86 / 16 / 16 / 16 elements | [C] |
| Rayleigh resolution at boresight (2/aperture in sin-space) | **1.33°** | **16.6°** | [C] |
| Uniform-weight array-factor HPBW, all virtual elements | 1.15° | 52.9°, peak sidelobe −2.2 dB (sparse, unbalanced aperture) | [C] |
| Measured spread of strong heatmap peaks (FWHM in log-power, 1 200 peaks / 30 frames) | — | **median 23.5°** (IQR 14.1–51.8°) | [M] |
| ColoRadar paper | — | 22.5° | [P] |
| Mean radar power vs elevation | — | varies by only 0.8 % across all 32 bins; main lobe at 0°, grating-lobe-like bumps near ±35° | [M] |

**Conclusion:** the 32 elevation bins are ≈ 4.6× interpolated beyond the physical resolution. In the range–elevation projection of a real frame (A4, bottom middle panel), every range shell is almost constant across elevation. In azimuth the radar is ~1.3°, comparable to LiDAR columns (0.35°) within a factor of 4.

## 2. LiDAR FoV and Radar–LiDAR overlap (A2, A3)

| Quantity | Value | Kind |
|---|---|---|
| LiDAR scan | organised 64 × 1 024 = 65 536 points/scan; no-return points stored as (0,0,0) (≈18 k per scan on average) | [M] |
| LiDAR vertical FoV (own frame) | **−16.2° … +17.1°**, 64 beams, median spacing 0.55° | [M] (consistent with an OS1-64; model name not in calib) |
| LiDAR column step | 0.352° (360°/1024) vs our pixel pitch 0.307° → about 1 in 8 columns per beam row is empty | [C] |
| Extrinsics | both sensors rotated only about z (no pitch/roll); LiDAR origin in radar frame = (−0.140, +0.105, +0.126) m | [C] |
| Range-image grid | rows linear in elevation −73.0°→+73.0° (row 0 = bottom, 1.15°/row); columns −78.3°→+78.3° (0.307°/col) | [M] from code |
| Overlap band in radar elevation at 7.59 m | −15.5° … +17.8° (rows 50–79, **30 of 128 rows**) | [C] |
| at 1 m / 0.5 m (parallax) | −10.9° … +25.9° / −7.5° … +36.2° | [C] |
| Union over 0.5–7.59 m | 46 rows; 34.5 % of image pixels | [C] |
| Rows that ever contain a return (sample) | rows 50–93 | [M] |

**Conclusion:** about **65 % of the 128 × 512 target can never be observed by the LiDAR.** Only ≈ 30–46 rows (≈ 33–50° of elevation) carry supervision. Inside that band the radar offers about **2–3 physical elevation resolution cells**.

## 3. What does mask = 0 mean today?

The preprocessing (`project_lidar_points_to_range_image`, reproduced exactly: 0 mismatched pixels on 3 frames, max range diff 1.9 mm) sets `lidar_mask = 1` only where a LiDAR point lies within FoV and ≤ 7.59 m. **`mask = 0` merges five different situations** (mean pixel fractions, train+val, A5/A6):

| Category | Meaning | Share of all pixels | Share inside the LiDAR band |
|---|---|---|---|
| POS | return ≤ 7.59 m (mask = 1) | 13.6 % | 39.4 % |
| FAR | return beyond 7.59 m → **observed free** up to the range limit | 6.0 % | 17.2 % |
| HOLE | no point in pixel but a neighbour has one → sampling gap (1024-column LiDAR on 0.307° grid) | 3.5 % | 10.3 % |
| NORET | inside band, no return (sky, glass, absorber, or near-range-only part of the band) | 11.4 % | 33.1 % |
| OUTFOV | outside the LiDAR vertical band → **never observed** | 65.5 % | — |

So mask = 0 is "observed empty" for only 6.0 % of pixels (FAR). It is unobserved for 65.5 % (OUTFOV) and ambiguous for 15.0 % (HOLE + NORET). The original protocol labels **86.4 % of pixels empty, and 93 % of those empty labels are not verified empty.**

## 4. Do current losses/metrics treat unobserved directions as empty?

| Term (prior code / J0 prototype) | Uses mask = 0 as "empty"? | Effect |
|---|---|---|
| Occupancy BCE + Tversky (Tversky FP term) | **Yes, on all 65 536 pixels** | Learns a static band prior (cheap), and learns to **reproduce sampling holes** (fixed column pattern) and to suppress surfaces in NORET regions |
| Masked range Huber | No (GT-valid pixels only) | OK |
| Spherical normal | No (GT-valid neighbourhoods) | OK |
| Truncated Chamfer (pred→GT side) | **Yes**: predicted points in HOLE/NORET/OUTFOV are counted as false | Penalises plausible completions |
| AE reconstruction loss | **Yes** | Spends capacity reproducing holes/zeros |
| Eval occupancy IoU (TP/(TP+FP+FN)) | Predictions in unobserved pixels count as FP | Biased against completion; hole-filling looks like error |
| Eval Chamfer/HD/F (pred points) | Same | Same |
| Old AE-oracle IoU 0.904 | Scored on the same flawed labels | Must be recomputed |

## 5. Protocol comparison (fractions of the 65 536-pixel image, train+val)

| Protocol | Supervised (occupancy) pixels | Positive | Empty labels | Empty labels that are unverified |
|---|---|---|---|---|
| **Original**: mask = 0 → empty, all pixels | 100 % | 13.6 % | 86.4 % | 80.4 pp (OUTFOV 65.5 + HOLE/NORET 15.0) |
| **Full FoV + observation-validity mask** (V = POS ∪ FAR; HOLE/NORET/OUTFOV ignored) | 19.6 % | 13.6 % | 6.0 % | 0 |
| **Overlap FoV + validity mask** (crop to the band) | same 19.6 % set | same | same | 0 — the supervised pixels are identical; only the evaluated/displayed region and the tensor height change |

Within the supervised set, positives become the majority (70 %) instead of 16 %. The Tversky α/β and BCE pos-weight therefore need re-checking on **validation**.

## 6. Elevation-wise evaluation design (separates radar-elevation limits from supervision gaps)

All on observed pixels V only, same rules for every model and for correct/zero/shuffled radar:
1. **Per-band metrics**: split the overlap band into 6 elevation bands of ≈ 8 rows (≈ 9°). Per band report occupancy F1/IoU on V, range MAE on POS, and F@0.25 using GT points in the band and predicted points in the band ∩ V.
2. **Supervision density per band**: fraction of V and of POS per band, plotted next to the errors (A6 already shows it varies 5–70 %).
3. **Prior baseline** (no radar): per-pixel train-set occupancy frequency + median range. This shows how much elevation structure is explained by scene priors alone.
4. **Elevation-collapsed radar control** (one extra training run, same shapes): replace each radar elevation column with its mean over elevation (broadcast back to 32 bins) for train and test.
   - If the 3-D model ≈ collapsed model in every band, the radar's elevation content is not being used.
   - If the 3-D model is better where V is dense, the radar contributes elevation information.
5. **Inference-only elevation flip** of the radar cube (cheap, out-of-distribution — supporting evidence only).
6. **AE oracle per band**: the decoder ceiling per band.
7. Interpretation rule:
   - High error in bands with dense V **and** collapsed ≈ 3-D → radar elevation limit.
   - High error only in bands with sparse V → supervision limit.
   - Report both cases; do not claim 3-D elevation recovery beyond what the control shows.

## 7. Recommendation (safest configuration for the submitted 3-D proposal)

1. **Keep all shapes**: radar `[2,128,32,128]`, LiDAR target `1×128×512` + mask, latent `4×16×64` (proposal §1; SD2-Radar-Large reference compatible). Cropping to the band changes data, AE and baseline compatibility for no gain in supervised pixels.
2. **Add an observation-validity mask V = POS ∪ FAR**, computed once from the raw LiDAR scans as a **sidecar file per sequence** (existing npz files untouched).
   - Occupancy BCE/Tversky, the AE loss and the Chamfer pred-side use only V.
   - Range/normal stay on POS.
   - HOLE, NORET and OUTFOV contribute no loss.
   - V is a training/evaluation label only; **it is never a model input**.
3. **Inference output** is limited by a **static geometric overlap mask** (46-row union band from calibration, identical for every model and frame; not GT-derived) before back-projection.
4. **Evaluation**:
   - Primary metrics on V (IoU over V, Chamfer/HD/F with predicted points restricted to V).
   - Plus "unverifiable prediction fraction" (predicted points in HOLE/NORET/OUTFOV) as a diagnostic.
   - Plus per-band metrics (§6).
   - The original-protocol numbers go to the appendix for continuity.
   - The empty-prediction rule from REVISED_RESEARCH_PLAN §6.9 is unchanged (computed on V).
5. **Report framing**:
   - The target is a 3-D range image within a ≈ 33° (far) to 50° (near) vertical band.
   - The radar resolves ≈ 2–3 elevation cells there.
   - Elevation detail beyond that is a learned prior unless the collapsed-radar control says otherwise.
6. **Add the elevation-collapsed control as P0** (≈ 1.5 TPU-h [S]). It directly tests whether the project's "3-D radar" claim is supported.

Not done here and not needed now: recovering per-beam "fired, no return" directions from the organised scan index, to split NORET into sky vs gaps. This is a possible refinement; it does not change the recommendation.
