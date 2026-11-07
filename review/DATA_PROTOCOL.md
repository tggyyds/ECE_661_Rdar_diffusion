# DATA_PROTOCOL.md — Supervision and evaluation domain (obsmask_v1)

Date 2026-11-06. Applies to every model in the project (Tiny-S/M/L, Regression, SD2-Radar-Large evaluation, controls).
Basis: FOV_AUDIT.md. Generator: `review/fov_audit/make_obs_masks.py`. Reader: `review/fov_audit/obs_mask_io.py`. Validation: `review/fov_audit/validate_obs_masks.py` → `out/obs_mask_validation.json`, `out/V1_obs_mask_samples.png`.

## 1. Data that is unchanged
- Original dataset `coloradar_cascade_full_power_doppler_sync60ms` is untouched: frame ids, timestamps, pairing, `splits.json` (36/8/8 sequences), duplicate exclusion.
- Shapes are unchanged: radar `[2,128,32,128]`, LiDAR range + mask `1×128×512`, latent `4×16×64`.

## 2. Observation masks (new, separate files)

| Item | Value |
|---|---|
| Local | `~/datasets/zjufast/coloradar_cascade_obsmask_v1/` (106 MB) |
| Bucket | `gs://<group-bucket>/datasets/coloradar_cascade_obsmask_v1/` (54 objects, 105.5 MiB, CRC32C spot-checked) + `validation/` |
| Per sequence | `<sequence>.npz`: `frame_ids`, `radar_ts`, `lidar_ts`, `occ_bits`, `free_bits`, `far_bits` (unverified FAR, diagnostic), `hole_bits` (diagnostic); bit planes = `np.packbits(bool[128,512])`, row 0 = −73° el, col 0 = −78.3° az |
| Static | `static_fov.npz`: `band_any` (LiDAR-observable at any range 0.5–100 m; 46 rows, 34.8 % of pixels), `band_far` (at 7.59 m; 30 rows) — calibration-derived, frame-independent |
| Provenance | `obs_mask_manifest.json`: sha256 of script, audit module, manifest, splits, both extrinsic files; constants; change log |
| Generation | local CPU, 48 processes, 756 s, deterministic (no randomness) |

### Classes
| Class | Rule | Train share | Val share |
|---|---|---|---|
| OCCUPIED (1) | LiDAR return ≤ 7.5897 m in the pixel (== stored `lidar_mask`; 0 mismatched pixels over all 42 710 frames) | 13.4 % | 15.1 % |
| FREE (2) | return beyond 7.5897 m in the pixel **and** passes the parallax check (below) | 5.0 % | 3.9 % |
| UNKNOWN (0) | everything else: no return, sampling holes, FAR failing the check, outside the LiDAR band | 81.7 % | 81.1 % |

**Missing returns are never FREE.**

**FREE verification (parallax check).** The LiDAR origin is 0.216 m from the radar origin. A LiDAR beam to a far point P therefore certifies the radar pixel ray only to within s(d) = 0.216·(1 − d/|P|) m at range d. FREE is kept only if no observed LiDAR return lies within s(d) + d·0.0104 (half pixel diagonal) + 0.02 m of the radar ray for every d ∈ [0.3, 7.59] m.
- 19.0 % of FAR pixels are rejected. By scene: arpg_lab 44 %, ec_hallways 30 %, classroom 24 %, aspen 22 %, army 19 %, longboard 17 %, outdoors 15 %.
- Rejected pixels lie at object edges and next to surfaces just inside 7.59 m, i.e. genuinely mixed pixels (V1 figure).

### Validation results (all frames)
- Manifest coverage: 42 710 / 42 710 frames.
- Frame ids and both timestamps match `manifest.json`.
- OCCUPIED ≡ stored `lidar_mask` (0 pixels differ); OCCUPIED ∩ FREE = ∅; FREE ⊆ FAR.
- OCCUPIED outside `band_any` = 0. FREE outside `band_any` = 1 148 pixels over the whole dataset (≈ 0.03 per frame, row rounding at the band edge).

Statistics for the test split were computed by the full-coverage validation but **were not used for any decision**.

## 3. Use in training (V = OCCUPIED ∪ FREE)

| Term | Pixels used |
|---|---|
| Occupancy BCE + Tversky (TP/FP/FN) | V only |
| Masked range Huber | OCCUPIED only (unchanged) |
| Spherical normal | OCCUPIED neighbourhoods only (unchanged) |
| Truncated Chamfer | GT side = OCCUPIED points; prediction side = predicted occupancy × V (predictions in UNKNOWN are not scored) |
| AE reconstruction | occupancy on V, range on OCCUPIED |
| Latent loss (diffusion) | unmasked: the target is the frozen AE's encoding of the stored GT. Documented limitation — the latent target still encodes zeros in UNKNOWN regions; decoded-space losses above carry the masking |
| Model inputs | radar cube (+ timestep, + past radar frames for temporal). **V, OCCUPIED, FREE are never inputs.** |

The prototype is `review/tools/probe_losses.py::geometry_losses(..., valid=V)`. `valid=None` reproduces the original protocol exactly (checked on CPU).

## 4. Use at inference
Only the **static** `band_any` mask (calibration-derived, identical for all frames and models) is applied to predictions before back-projection. No per-frame GT-derived mask is used.

## 5. Evaluation — naming and metrics

**Primary = observed-region metrics** (prefix "OR-"), computed on V:
- **OR-IoU**: TP = pred ∧ OCCUPIED, FP = pred ∧ FREE, FN = ¬pred ∧ OCCUPIED.
- **OR-Chamfer / OR-HD / OR-HD95 / OR-F@0.25**: GT points = OCCUPIED; predicted points = predicted-occupied pixels inside V.
- All-frame empty-prediction penalty (c = 7.5897 m) and failure rate, as in REVISED_RESEARCH_PLAN §6.9.
- Per elevation band (FOV_AUDIT §6) and per range bin.

**Mandatory diagnostics, always next to the OR- numbers:**
- **UPF (unverifiable prediction fraction)** = predicted-occupied pixels in UNKNOWN ∩ `band_any` / all predicted-occupied pixels in `band_any`. Also report it split into HOLE / no-return / rejected-FAR.
- **UPF reference**: the same quantity for the GT-free baseline "occupy all of `band_any`" and for the AE oracle. This shows what over-prediction looks like.
- **Original-protocol metrics** (mask = 0 → empty, full 128×512, as in the prior project): a pessimistic bound, reported in the appendix.

**Wording rule:** OR-metrics measure reconstruction quality *in LiDAR-observed directions within 7.59 m*, i.e. ≈ 20 % of the image and a ≈ 33–50° vertical band. They are **not** "full-scene 3-D reconstruction quality". Every table/figure caption using them says "observed region". Claims about unobserved regions are limited to UPF diagnostics and qualitative figures.

## 6. Known limitation of masked supervision
Indoors almost every in-band direction hits a surface within 7.59 m, so verified FREE is scarce. Examples: one arpg_lab frame has 0.2 % FREE; the validation split overall has 3.9 %. Over-prediction into UNKNOWN regions is therefore weakly penalised by training and invisible to OR-metrics.

Safeguards:
1. UPF diagnostics in every result table.
2. Original-protocol metrics as the opposite bound.
3. Qualitative figures show the UNKNOWN areas.
4. If UPF on **validation** is much larger than the AE oracle's UPF, the following is proposed for approval before use — never tuned on test: a weak-negative class from the organised scan (beam fired, no return; the ≈ 18 k zero points per scan whose beam/column index gives the direction) with a small loss weight chosen on validation.

## 7. AE latent audit: does the latent encode UNKNOWN-region patterns? (2026-11-06, CPU, no training)
Script: `review/fov_audit/ae_unknown_probe.py` → `out/ae_unknown_probe.json`, `out/V2_ae_unknown.png`.
Setup:
- Instrument: the existing AE (`lidar_autoencoder_50k`, same architecture as planned, trained earlier on unmasked labels), used for analysis only.
- Data: 240 validation frames (30 per validation sequence, seeded). No test data.

| Measurement | Result | Meaning |
|---|---|---|
| Decoded occupancy at OCCUPIED / FREE / HOLE pixels | 0.960 / 0.001 / **0.246** (0.300 at hole pixels with an occupied neighbour) | The AE partly reproduces sampling holes, so the latent carries them |
| Relative latent change when only HOLE pixels are filled (3.0 % of pixels) | **38 %** of ‖z‖ | The diffusion target z₀ is strongly shaped by an unobservable sensor pattern |
| Where the change lands | largest in latent rows 4–5 (image rows 32–47, **below** the LiDAR band), then rows 11–12 | The encoder's receptive field moves band-edge/hole information into out-of-band latent cells |
| Across-frame latent std, out-of-band vs in-band rows | 0.117 vs 0.256 | Out-of-band latent cells are not constant: they carry frame-dependent content that no loss in V can verify |
| HOLE frequency map | ≈ 0.6 on the band's top and bottom edge rows; weak column stripes; a fixed patch near −40° az | Mostly a **fixed geometric sampling pattern** (beam/row quantisation at the band edges), not scene content |

**Conclusion:** yes. With the original AE recipe, the latent target encodes UNKNOWN-region structure (holes, band edges). A diffusion model trained with an unmasked latent loss would be pushed to predict these sensor artefacts, which the radar cannot explain.

**Proposed AE recipe for J2 (needs approval with J2; no change to shapes or the proposal):**
1. **Hole-filled encoder input.** Before encoding, HOLE pixels with ≥ 1 occupied 8-neighbour get the mean neighbour range (deterministic, no learning). This is GT-side only: the AE encoder is never used at inference.
2. **Masked AE reconstruction loss**: occupancy on V, range on OCCUPIED (as in §3). Holes stay UNKNOWN in the loss, so the decoder learns to inpaint them rather than reproduce them.
3. **Latent loss restricted to latent cells that touch the static band** (latent rows 6–11 for `band_any`; calibration-derived, not per-frame GT). Decoded-space losses remain masked by V.
4. **Acceptance check after J2 (validation):**
   - re-run this probe on the new AE; expect decoded occupancy at fillable HOLE pixels close to the OCCUPIED level, and a relative latent change from hole filling < 5 %
   - OR-IoU / range MAE of the AE oracle on V must meet G2

   If the check fails, AE training is not accepted.

## 8. Change log
- 2026-11-06 obsmask_v1 generated (local CPU); static band widened to 0.5–100 m (per-frame labels unchanged); uploaded and validated.
