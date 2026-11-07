"""FoV / elevation-supervision audit (CPU only, reads real ColoRadar data; no training).

Outputs (review/fov_audit/out/):
  audit_stats.json          all numbers quoted in FOV_AUDIT.md
  A1_radar_array.png/pdf    cascade virtual array + elevation/azimuth beam patterns
  A2_lidar_beams.png/pdf    LiDAR beam elevations (sensor frame) vs radar range-image rows
  A3_overlap_geometry.png   LiDAR-observable band in radar coordinates vs range (parallax)
  A4_frame_categories_*.png per-frame label categories + radar projections (real frames)
  A5_coverage_maps.png      category frequency maps over a frame sample
  A6_row_profiles.png       category fraction vs elevation row
  A7_radar_elevation_psf.png measured radar elevation spread of strong reflectors

Pixel categories (radar range-image grid, 128 el x 512 az, el in [-73.0, 73.0] deg, az in [-78.3, 78.3] deg):
  POS     LiDAR return with range <= 7.5897 m (current mask = 1)
  FAR     LiDAR return in this direction but range > 7.5897 m -> observed free space up to the range limit
  HOLE    no return in pixel, inside LiDAR band, but a neighbour within +-1 px has a return (sampling gap)
  NORET   no return, inside the LiDAR geometric band, no neighbour return (sky/glass/absorber/max-range)
  OUTFOV  outside the LiDAR geometric band (never observable)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LOTUS = Path.home() / "Lotus-range-aware-v2"
sys.path.insert(0, str(LOTUS))
sys.path.insert(0, str(LOTUS / "scripts"))
from inspect_coloradar_pair import (coloradar_sensor_to_sensor, load_base_to_sensor,  # noqa: E402
                                    load_lidar)
from radar_lidar.projection import LiDARProjectionConfig, project_lidar_points_to_range_image  # noqa: E402

ROOT = Path.home() / "datasets/zjufast/coloradar_dataset/coloradar_dataset"
CALIB = ROOT / "calib"
DATA = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
H, W = 128, 512
RMAX = 7.5896825790464
AZMIN, AZMAX = -1.3669834137, 1.3669834137
ELMIN, ELMAX = -1.27362585068, 1.27362585068
CAT = {"POS": 0, "FAR": 1, "HOLE": 2, "NORET": 3, "OUTFOV": 4}
CAT_COLORS = ["#d62728", "#2ca02c", "#ff7f0e", "#7f7f7f", "#ffffff"]
STATS: dict = {}

R_L, T_L, _ = load_base_to_sensor(CALIB / "transforms/base_to_lidar.txt")
R_C, T_C, _ = load_base_to_sensor(CALIB / "transforms/base_to_cascade.txt")
row_el = ELMIN + np.arange(H) / (H - 1) * (ELMAX - ELMIN)  # row 0 = -73 deg (bottom)
col_az = AZMIN + np.arange(W) / (W - 1) * (AZMAX - AZMIN)


def savefig(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 1. radar array / resolution
def radar_array():
    rx, tx = [], []
    for line in open(CALIB / "cascade/antenna_cfg.txt"):
        p = line.split()
        if p and p[0] in ("rx", "tx"):
            (rx if p[0] == "rx" else tx).append((float(p[2]), float(p[3])))
    rx, tx = np.array(rx), np.array(tx)
    virt = (tx[:, None] + rx[None]).reshape(-1, 2)  # half-wavelength units: (az, el)
    uniq = np.unique(virt, axis=0)
    el_pos = np.unique(uniq[:, 1])
    az_pos = np.unique(uniq[:, 0])
    # array factor (uniform weights, unique elements) along each axis at broadside
    s = np.linspace(-1, 1, 4001)
    def af(pos):
        a = np.abs(np.exp(1j * np.pi * pos[:, None] * s[None]).sum(0))
        return a / a.max()
    af_el = af(np.repeat(el_pos, [int((uniq[:, 1] == e).sum()) for e in el_pos]))
    af_az = af(uniq[uniq[:, 1] == 0, 0])
    def hpbw(a):
        above = s[a >= 1 / np.sqrt(2)]
        inner = above[np.abs(above) < 0.5]
        return float(np.degrees(np.arcsin(inner.max()) - np.arcsin(inner.min())))
    def first_null_rayleigh(pos):
        L = pos.max() - pos.min() + 1  # aperture in lambda/2
        return float(np.degrees(np.arcsin(min(2.0 / L, 1.0))))
    # strongest sidelobe of elevation pattern outside main lobe
    main = np.abs(s) < (2.0 / (el_pos.max() - el_pos.min() + 1))
    STATS["radar"] = {
        "virtual_elements": int(len(virt)), "unique_virtual_elements": int(len(uniq)),
        "unique_azimuth_positions": int(len(az_pos)), "unique_elevation_positions": el_pos.tolist(),
        "elements_per_elevation_position": {str(e): int((uniq[:, 1] == e).sum()) for e in el_pos},
        "azimuth_rayleigh_deg_broadside": first_null_rayleigh(az_pos),
        "elevation_rayleigh_deg_broadside": first_null_rayleigh(el_pos),
        "azimuth_hpbw_deg_broadside": hpbw(af_az), "elevation_hpbw_deg_broadside": hpbw(af_el),
        "elevation_peak_sidelobe_db": float(20 * np.log10(af_el[~main].max())),
        "heatmap_bins": {"elevation": 32, "azimuth": 128, "range": 128,
                         "elevation_span_deg": [-73.0, 73.0], "azimuth_span_deg": [-78.3, 78.3],
                         "elevation_bin_spacing": "uniform in sin(el), dsin=0.0617 (~3.5 deg at broadside)",
                         "range_bin_m": 0.0592943951488, "max_range_m": RMAX},
    }
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    ax[0].scatter(uniq[:, 0], uniq[:, 1], s=8)
    ax[0].set(xlabel="azimuth position (λ/2)", ylabel="elevation position (λ/2)", title="Cascade virtual array (unique)")
    ang = np.degrees(np.arcsin(s))
    ax[1].plot(ang, 20 * np.log10(af_az + 1e-6))
    ax[1].set(xlim=(-30, 30), ylim=(-40, 1), xlabel="azimuth (deg)", ylabel="dB", title=f"Azimuth array factor, HPBW {hpbw(af_az):.1f}°")
    ax[2].plot(ang, 20 * np.log10(af_el + 1e-6))
    ax[2].set(xlim=(-90, 90), ylim=(-40, 1), xlabel="elevation (deg)", ylabel="dB", title=f"Elevation array factor, HPBW {hpbw(af_el):.1f}°")
    for a in ax[1:]:
        a.grid(alpha=.3)
    fig.suptitle("Calculated from calib/cascade/antenna_cfg.txt (uniform weights, broadside, no element pattern)", fontsize=8)
    savefig(fig, "A1_radar_array")


# ------------------------------------------------------------------ 2. LiDAR beams
def lidar_beams(sample_bins):
    pts = np.concatenate([load_lidar(Path(b)) for b in sample_bins])
    r = np.linalg.norm(pts, axis=1)
    pts = pts[r > 0.3]
    el = np.degrees(np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])))
    hist, edges = np.histogram(el, bins=np.arange(-30, 30, 0.05))
    peaks = edges[:-1][(hist > hist.max() * 0.02) & (hist >= np.roll(hist, 1)) & (hist >= np.roll(hist, -1))] + 0.025
    raw = load_lidar(Path(sample_bins[0]))
    STATS["lidar_sensor_frame"] = {
        "points_per_scan": int(len(raw)), "zero_points_in_first_scan": int((np.linalg.norm(raw, axis=1) == 0).sum()),
        "elevation_min_deg": float(np.percentile(el, 0.05)), "elevation_max_deg": float(np.percentile(el, 99.95)),
        "beam_peaks_detected": int(len(peaks)), "beam_spacing_median_deg": float(np.median(np.diff(peaks))) if len(peaks) > 1 else None,
    }
    az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    STATS["lidar_sensor_frame"]["azimuth_unique_step_deg_est"] = float(360.0 / (len(raw) / 64))
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(edges[:-1], hist)
    for e in (np.degrees(ELMIN), np.degrees(ELMAX)):
        ax.axvline(e, color="r", ls="--")
    ax.set(xlabel="elevation in LiDAR frame (deg)", ylabel="points", title="Raw LiDAR elevation histogram (beam structure)", xlim=(-30, 30))
    ax.text(0.01, 0.9, f"band {STATS['lidar_sensor_frame']['elevation_min_deg']:.1f}° … {STATS['lidar_sensor_frame']['elevation_max_deg']:.1f}°",
            transform=ax.transAxes)
    savefig(fig, "A2_lidar_beams")
    return STATS["lidar_sensor_frame"]["elevation_min_deg"], STATS["lidar_sensor_frame"]["elevation_max_deg"]


# ------------------------------------------------------------------ 3. geometric overlap
def lidar_band_in_radar(el_lo, el_hi):
    """For each radar pixel direction and a set of ranges, is the 3-D point inside the LiDAR vertical FoV?"""
    az, el = np.meshgrid(col_az, row_el)
    dirs = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), -1)  # radar frame
    out = {}
    for d in (0.5, 1.0, 2.0, 4.0, RMAX):
        p = (dirs * d).reshape(-1, 3)
        q = coloradar_sensor_to_sensor(p, R_C, T_C, R_L, T_L)  # radar -> lidar frame
        e = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))).reshape(H, W)
        out[d] = (e >= el_lo) & (e <= el_hi)
    band_any = np.zeros((H, W), bool)
    for v in out.values():
        band_any |= v
    rows = {f"{d:g}m": [int(np.where(v.any(1))[0].min()), int(np.where(v.any(1))[0].max())] for d, v in out.items()}
    STATS["overlap"] = {
        "lidar_origin_in_radar_frame_m": coloradar_sensor_to_sensor(np.zeros((1, 3)), R_L, T_L, R_C, T_C)[0].round(4).tolist(),
        "band_rows_by_range": rows,
        "band_rows_by_range_deg": {k: [round(float(np.degrees(row_el[a])), 2), round(float(np.degrees(row_el[b])), 2)] for k, (a, b) in rows.items()},
        "rows_in_band_any_range": int(band_any.any(1).sum()), "pixels_in_band_any_range_frac": float(band_any.mean()),
        "rows_in_band_at_rmax": int(out[RMAX].any(1).sum()),
    }
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ds = np.linspace(0.3, RMAX, 200)
    lo, hi = [], []
    for d in ds:
        q = coloradar_sensor_to_sensor(np.array([[d, 0, 0]]), R_C, T_C, R_L, T_L)[0]
        dz = q[2] - d * 0  # height of a point straight ahead in lidar frame
        # radar elevation angles that hit lidar band edges at distance d (straight ahead)
        ee = np.radians(np.linspace(-85, 85, 6801))
        p = np.stack((d * np.cos(ee), np.zeros_like(ee), d * np.sin(ee)), 1)
        q = coloradar_sensor_to_sensor(p, R_C, T_C, R_L, T_L)
        le = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])))
        ok = (le >= el_lo) & (le <= el_hi)
        lo.append(np.degrees(ee[ok]).min())
        hi.append(np.degrees(ee[ok]).max())
    ax.fill_between(ds, lo, hi, alpha=.3, label="LiDAR-observable (radar elevation)")
    ax.axhspan(np.degrees(ELMIN), np.degrees(ELMAX), color="0.9", zorder=-1, label="range-image rows (±73°)")
    res = STATS["radar"]["elevation_rayleigh_deg_broadside"]
    ax.axhspan(-res / 2, res / 2, color="tab:red", alpha=.15, label=f"one radar elevation resolution cell ({res:.1f}°)")
    ax.set(xlabel="range from radar (m), boresight azimuth", ylabel="elevation in radar frame (deg)", ylim=(-75, 75),
           title="Radar–LiDAR vertical overlap (calculated from extrinsics + measured LiDAR band)")
    ax.legend(fontsize=7, loc="upper right")
    savefig(fig, "A3_overlap_geometry")
    return band_any


# ------------------------------------------------------------------ 4. per-frame categories
def categorize(lidar_bin, band):
    pts = load_lidar(Path(lidar_bin))
    q = coloradar_sensor_to_sensor(pts, R_L, T_L, R_C, T_C)
    r = np.linalg.norm(q, axis=1)
    az = np.arctan2(q[:, 1], q[:, 0])
    el = np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))
    fov = (az >= AZMIN) & (az <= AZMAX) & (el >= ELMIN) & (el <= ELMAX) & (r > 0) & np.isfinite(r)
    w = np.clip(np.rint((az - AZMIN) / (AZMAX - AZMIN) * (W - 1)).astype(int), 0, W - 1)
    h = np.clip(np.rint((el - ELMIN) / (ELMAX - ELMIN) * (H - 1)).astype(int), 0, H - 1)
    near = fov & (r <= RMAX)
    far = fov & (r > RMAX)
    rng = np.full((H, W), np.inf)
    np.minimum.at(rng, (h[near], w[near]), r[near])
    pos = np.isfinite(rng)
    farhit = np.zeros((H, W), bool)
    farhit[h[far], w[far]] = True
    anyhit = pos | farhit
    nb = np.zeros_like(anyhit)
    for dh in (-1, 0, 1):
        for dw in (-1, 0, 1):
            nb |= np.roll(np.roll(anyhit, dh, 0), dw, 1)
    cat = np.full((H, W), CAT["OUTFOV"], np.uint8)
    cat[band] = CAT["NORET"]
    cat[band & ~anyhit & nb] = CAT["HOLE"]
    cat[farhit & ~pos] = CAT["FAR"]
    cat[pos] = CAT["POS"]
    zero_pts = int((np.linalg.norm(pts, axis=1) == 0).sum())
    return cat, np.where(pos, rng, 0.0), zero_pts


def verify_reproduction(entries, band):
    res = []
    cfg = LiDARProjectionConfig()
    cfg.range_max, cfg.azimuth_min, cfg.azimuth_max, cfg.elevation_min, cfg.elevation_max = RMAX, AZMIN, AZMAX, ELMIN, ELMAX
    for e in entries:
        z = np.load(e["output"])
        cat, rng, _ = categorize(e["lidar_source"], band)
        stored = z["lidar_mask"][0].astype(bool)
        ours = cat == CAT["POS"]
        ref_img, ref_mask = project_lidar_points_to_range_image(
            coloradar_sensor_to_sensor(load_lidar(Path(e["lidar_source"])), R_L, T_L, R_C, T_C), cfg)
        res.append({"sample": e["output"].split("sync60ms/")[1], "stored_valid": int(stored.sum()),
                    "audit_pos": int(ours.sum()), "mismatch_vs_stored": int((stored ^ ours).sum()),
                    "mismatch_repo_fn_vs_stored": int((stored ^ ref_mask[0].astype(bool)).sum()),
                    "max_abs_range_diff_m": float(np.abs(z["lidar"][0].astype(np.float32) * RMAX - rng)[stored & ours].max())})
    STATS["reproduction_check"] = res


def radar_projections(npz):
    z = np.load(npz)
    p = z["radar_power"].astype(np.float32)  # R,E,A
    return p.max(1), p.max(2), (p * z["radar_doppler"].astype(np.float32)).max(1)


def frame_figure(entry, band, tag):
    cat, rng, _ = categorize(entry["lidar_source"], band)
    ra, re, rd = radar_projections(entry["output"])
    from matplotlib.colors import ListedColormap
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05])
    ext_img = [np.degrees(AZMIN), np.degrees(AZMAX), np.degrees(ELMIN), np.degrees(ELMAX)]
    a = fig.add_subplot(gs[0, :])
    a.imshow(cat, origin="lower", cmap=ListedColormap(CAT_COLORS), vmin=-.5, vmax=4.5, extent=ext_img, aspect="auto", interpolation="nearest")
    a.set(title=f"{tag}: label categories  red=POS  green=FAR(>7.59 m, observed free)  orange=HOLE(sampling gap)  grey=NORET(in band, no return)  white=OUTFOV",
          ylabel="elevation (deg)")
    a.title.set_fontsize(8)
    b = fig.add_subplot(gs[1, :])
    m = np.ma.masked_where(rng == 0, rng)
    b.imshow(m, origin="lower", cmap="viridis", vmin=0, vmax=RMAX, extent=ext_img, aspect="auto", interpolation="nearest")
    b.set(title="stored target: LiDAR range where mask=1 (m)", ylabel="elevation (deg)", xlabel="azimuth (deg)")
    b.title.set_fontsize(8)
    c = fig.add_subplot(gs[2, 0])
    c.imshow(ra, origin="lower", aspect="auto", extent=[np.degrees(AZMIN), np.degrees(AZMAX), 0, RMAX], cmap="magma")
    c.set(title="radar power max over elevation (range–az)", xlabel="az (deg)", ylabel="range (m)")
    d = fig.add_subplot(gs[2, 1])
    d.imshow(re.T, origin="lower", aspect="auto", extent=[0, RMAX, np.degrees(ELMIN), np.degrees(ELMAX)], cmap="magma")
    d.set(title="radar power max over azimuth (range–el)", xlabel="range (m)", ylabel="el (deg)")
    e2 = fig.add_subplot(gs[2, 2])
    e2.imshow(rd, origin="lower", aspect="auto", extent=[np.degrees(AZMIN), np.degrees(AZMAX), 0, RMAX], cmap="RdBu_r", vmin=-.3, vmax=.3)
    e2.set(title="power×Doppler max over el (range–az)", xlabel="az (deg)", ylabel="range (m)")
    for ax in (c, d, e2):
        ax.title.set_fontsize(8)
    fig.tight_layout()
    savefig(fig, f"A4_frame_categories_{tag}")
    return {k: float((cat == v).mean()) for k, v in CAT.items()}


# ------------------------------------------------------------------ 5/6. coverage over a sample
def coverage(entries, band):
    counts = np.zeros((len(CAT), H, W))
    per_split = {}
    zero_points = []
    for e in entries:
        cat, _, zp = categorize(e["lidar_source"], band)
        zero_points.append(zp)
        for k, v in CAT.items():
            counts[v] += cat == v
        sp = e["_split"]
        d = per_split.setdefault(sp, np.zeros(len(CAT)))
        d += np.bincount(cat.ravel(), minlength=len(CAT)) / cat.size
    n = len(entries)
    freq = counts / n
    STATS["coverage"] = {
        "frames": n,
        "mean_fraction_all_pixels": {k: float(freq[v].mean()) for k, v in CAT.items()},
        "mean_fraction_by_split": {sp: {k: float(v[i] / sum(1 for e in entries if e["_split"] == sp)) for k, i in CAT.items()}
                                   for sp, v in per_split.items()},
        "inside_band_fraction_of_pixels": float(band.mean()),
        "mean_fraction_inside_band": {k: float(freq[v][band].mean()) for k, v in CAT.items() if k != "OUTFOV"},
        "pos_pixels_outside_band": float(freq[CAT["POS"]][~band].sum()),
        "rows_with_any_pos_over_sample": [int(np.where(freq[CAT["POS"]].any(1))[0].min()), int(np.where(freq[CAT["POS"]].any(1))[0].max())],
        "raw_zero_points_per_scan_mean": float(np.mean(zero_points)),
    }
    # supervision protocol comparison (fractions of the 65 536-pixel image)
    f = STATS["coverage"]["mean_fraction_all_pixels"]
    STATS["protocols"] = {
        "original (mask=0 -> empty, all pixels)": {
            "supervised_pixels": 1.0, "positive": f["POS"], "labeled_empty": 1 - f["POS"],
            "labeled_empty_that_is_observed_free (FAR)": f["FAR"],
            "labeled_empty_that_is_unobserved (OUTFOV)": f["OUTFOV"],
            "labeled_empty_that_is_ambiguous (NORET+HOLE)": f["NORET"] + f["HOLE"]},
        "full FoV + validity mask (POS+FAR supervised)": {
            "supervised_pixels": f["POS"] + f["FAR"], "positive": f["POS"], "labeled_empty": f["FAR"]},
        "overlap FoV + validity mask": {
            "rows_kept": int(band.any(1).sum()), "supervised_pixels_of_cropped": None,
            "note": "same supervised set as full-FoV masking; only the evaluated/visualised region shrinks"},
    }
    titles = ["P(POS)", "P(FAR: observed free)", "P(HOLE)", "P(NORET)", "P(OUTFOV)"]
    fig, axes = plt.subplots(5, 1, figsize=(9, 11))
    ext = [np.degrees(AZMIN), np.degrees(AZMAX), np.degrees(ELMIN), np.degrees(ELMAX)]
    for i, ax in enumerate(axes):
        im = ax.imshow(freq[i], origin="lower", vmin=0, vmax=1, cmap="viridis", extent=ext, aspect="auto", interpolation="nearest")
        ax.set(title=f"{titles[i]} over {n} sampled frames (train/val/test)", ylabel="el (deg)")
        ax.title.set_fontsize(8)
        fig.colorbar(im, ax=ax, fraction=.02)
    axes[-1].set_xlabel("azimuth (deg)")
    fig.tight_layout()
    savefig(fig, "A5_coverage_maps")
    # row profiles
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, k in enumerate(CAT):
        ax.plot(freq[i].mean(1), np.degrees(row_el), label=k, color=CAT_COLORS[i] if k != "OUTFOV" else "k")
    ax.set(xlabel="fraction of pixels in row (mean over frames)", ylabel="elevation (deg)", title="Label category vs elevation row")
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
    savefig(fig, "A6_row_profiles")
    return freq


# ------------------------------------------------------------------ 7. radar elevation spread
def radar_elevation_psf(entries, top=40):
    """FWHM along elevation of the strongest local peaks (measured on the resampled heatmap)."""
    widths, profiles = [], []
    sin_grid = np.sin(row_el)  # not used; heatmap el grid below
    el_bins = np.linspace(ELMIN, ELMAX, 32)  # resampled heatmap: uniform spherical bin centres
    for e in entries:
        p = np.load(e["output"])["radar_power"].astype(np.float32)  # R,E,A
        profiles.append(p.mean((0, 2)))
        flat = np.argsort(p.ravel())[::-1][:top * 20]
        seen = 0
        for idx in flat:
            r, el, a = np.unravel_index(idx, p.shape)
            col = p[r, :, a]
            if col[el] < col.max():
                continue
            half = col[el] - 0.5 * (col[el] - np.median(col))
            lo = el
            while lo > 0 and col[lo - 1] >= half:
                lo -= 1
            hi = el
            while hi < 31 and col[hi + 1] >= half:
                hi += 1
            widths.append(np.degrees(el_bins[min(hi + 1, 31)] - el_bins[max(lo, 0)]) if hi > lo else np.degrees(el_bins[1] - el_bins[0]))
            seen += 1
            if seen >= top:
                break
    widths = np.array(widths)
    STATS["radar_elevation_spread_measured"] = {
        "frames": len(entries), "peaks": int(len(widths)),
        "fwhm_deg_median": float(np.median(widths)), "fwhm_deg_p25": float(np.percentile(widths, 25)),
        "fwhm_deg_p75": float(np.percentile(widths, 75)),
        "note": "FWHM of log-power columns (power is normalised log-power, so FWHM in log domain is wider than linear)"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].hist(widths, bins=30)
    ax[0].set(xlabel="elevation spread of strong peaks, FWHM (deg)", ylabel="count", title="Measured radar elevation spread")
    ax[1].plot(np.degrees(el_bins), np.mean(profiles, 0))
    ax[1].set(xlabel="elevation bin (deg)", ylabel="mean normalised power", title="Mean radar power vs elevation")
    savefig(fig, "A7_radar_elevation_psf")


def main():
    m = json.load(open(DATA / "manifest.json"))
    splits = json.load(open(DATA / "splits.json"))["sequences"]
    seq_split = {s: k for k, v in splits.items() for s in v}
    for e in m:
        e["_split"] = seq_split.get(e["sequence"], "?")
    rng = np.random.default_rng(0)
    radar_array()
    lo, hi = lidar_beams([m[i]["lidar_source"] for i in rng.choice(len(m), 6, replace=False) if m[i]["_split"] != "test"]
                         or [m[0]["lidar_source"]])
    band = lidar_band_in_radar(lo, hi)
    verify_reproduction([e for e in (m[i] for i in rng.choice(len(m), 12, replace=False)) if e["_split"] != "test"][:3], band)
    # stratified sample: every 25th frame of every sequence
    # train + validation only: the test split is not used for any design decision
    sample = [e for e in m if int(e["output"][-10:-4]) % 25 == 0 and e["_split"] in ("train", "validation")]
    coverage(sample, band)
    trval = [e for e in m if e["_split"] in ("train", "validation")]
    radar_elevation_psf([trval[i] for i in rng.choice(len(trval), 30, replace=False)])
    shown = {}
    for scene in ("arpg_lab", "ec_hallways", "longboard", "outdoors"):
        cands = [e for e in m if scene in e["sequence"] and e["_split"] in ("validation", "train")]
        e = cands[len(cands) // 2]
        shown[scene] = {"sample": e["output"].split("sync60ms/")[1], "split": e["_split"],
                        "fractions": frame_figure(e, band, scene)}
    STATS["example_frames"] = shown
    (OUT / "audit_stats.json").write_text(json.dumps(STATS, indent=2))
    print(json.dumps({k: v for k, v in STATS.items() if k not in ("example_frames",)}, indent=1)[:6000])


if __name__ == "__main__":
    main()
