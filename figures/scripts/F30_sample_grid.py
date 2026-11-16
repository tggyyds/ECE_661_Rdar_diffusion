"""F30 — Radar / prediction / LiDAR sample grid with two DDIM budgets (VALIDATION only; existing saved outputs).

Proposal basic deliverable 2(b): "range-image and point-cloud grids (radar / prediction / LiDAR ground truth)
generated with DDIM at several step budgets". Only the budgets that were saved with --gallery exist: DDIM-1 and
DDIM-5 (Tiny-S seed 0, step 30000, EMA, noise seed 1234). DDPM (2a) was never run, so no DDPM row exists.
No inference: the predictions are the raw occupancy probability / range maps saved by evaluate.py --gallery during
the frozen validation evaluation (results/c3/tiny30000_val512). Frames: same rule as F29 (first listed frame of
each scene in the gallery list fixed in the launch scripts before any result existed).
Panels per frame:
  radar  : bird's-eye view of the input power cube (max over the 32 elevation bins), range x azimuth -> x, y
  GT / DDIM-1 / DDIM-5 : bird's-eye view of the 3-D point cloud back-projected from the range image
           (GT = OCCUPIED pixels; predictions = pixels in the static LiDAR band with p >= tau* = 0.70;
            black = in the LiDAR-observed region V, orange = UNKNOWN, i.e. unverifiable).
Azimuth convention (radar_ldm/geometry.py): column/bin 0 = -78.3 deg; x forward, y left. The radar cube uses the
same azimuth span (FOV_AUDIT.md §1); the ordering is assumed identical (strongest-return check vs LiDAR on the 8 gallery
frames: 4 agree, 1 disagrees, 3 ambiguous). It affects only the radar panel, not the point clouds or any metric.
build(): reads the validation npz, obsmask_v1 labels and the gallery npz -> figures/data/F30_sample_grid.npz
plot():  reads only that data file.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

RUN = common.ROOT / "results/c3/tiny30000_val512"
FIG = {"id": "F30", "slug": "sample_grid", "title": "Radar / prediction / LiDAR sample grid, DDIM-1 vs DDIM-5 (validation)",
       "kind": "measured", "status": "final",
       "sources": [str(RUN / "gallery_ddim1_correct.npz"), str(RUN / "gallery_ddim5_correct.npz"),
                   str(RUN / "per_frame_ddim1_correct.csv"), str(RUN / "per_frame_ddim5_correct.csv"),
                   "coloradar_cascade_full_power_doppler_sync60ms (validation npz)", "coloradar_cascade_obsmask_v1"]}
DATA = common.DATA / "F30_sample_grid.npz"
DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MK = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
TAU = 0.70
RMAX = 7.5896825790464
AZ = 1.3669834137  # +-78.3 deg
EL = 1.27362585068  # +-73.0 deg
H, W = 128, 512
CONFIGS = [("ddim1", "Tiny-S DDIM-1 (deployed)"), ("ddim5", "Tiny-S DDIM-5")]


def _scene(seq):
    return seq.split("_", 3)[3].rsplit("_run", 1)[0]


def _xy(rng_m, sel):
    el = -EL + np.arange(H) / (H - 1) * 2 * EL
    az = -AZ + np.arange(W) / (W - 1) * 2 * AZ
    e, a = np.meshgrid(el, az, indexing="ij")
    r = rng_m[sel]
    return np.stack((r * np.cos(e[sel]) * np.cos(a[sel]), r * np.cos(e[sel]) * np.sin(a[sel])), 1).astype(np.float32)


def build():
    common.require(*FIG["sources"][:4], DS, MK)
    sys.path.insert(0, str(common.ROOT / "radar_ldm"))
    from radar_ldm.obs_mask_io import ObsMaskStore
    meta = json.load(open(RUN / "eval_meta.json"))
    frames = (meta["args"]["gallery"] if "args" in meta else meta["gallery"]).split(",")
    seen, idx = set(), []
    for i, f in enumerate(frames):
        s = _scene(f.split("/")[0])
        if s not in seen:
            seen.add(s), idx.append(i)
    frames = [frames[i] for i in idx]
    store = ObsMaskStore(MK)
    band = store.static_band_any
    out = {"frames": np.array(frames)}
    for i, fr in enumerate(frames):
        seq, fid = fr.split("/")
        z = np.load(DS / seq / "range_image_pairs" / f"{fid}.npz")
        out[f"radar_bev_{i}"] = z["radar_power"].astype(np.float32).max(axis=1)  # [range 128, azimuth 128]
        lab = store.label(seq, fid)
        gt = lab == 1
        out[f"gt_xy_{i}"] = _xy(z["lidar"][0].astype(np.float32) * RMAX, gt)
        for key, _ in CONFIGS:
            g = np.load(RUN / f"gallery_{key}_correct.npz")
            k = fr.replace("/", "__")
            prob, rng = g[k + "__prob"].astype(np.float32), g[k + "__range_m"].astype(np.float32)
            occ = (prob >= TAU) & band
            out[f"{key}_xy_obs_{i}"] = _xy(rng, occ & (lab > 0))
            out[f"{key}_xy_unk_{i}"] = _xy(rng, occ & (lab == 0))
            with open(RUN / f"per_frame_{key}_correct.csv") as fh:
                for r in csv.DictReader(fh):
                    name = f"{r['sequence']}/{r['frame']}" if "sequence" in r else r["frame"]
                    if abs(float(r["tau"]) - TAU) < 1e-6 and (name == fr or name == fid):
                        out[f"{key}_orcd_{i}"] = np.float32(float(r["OR_CD"]))
    common.DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA, **out)


def _hv(x, y):
    """Top-down view with the sensor's forward axis pointing up: horizontal = -y (right), vertical = x."""
    return -y, x


def _bev_axes(ax):
    ax.set_xlim(-RMAX, RMAX), ax.set_ylim(0, RMAX)
    ax.set_aspect("equal"), ax.grid(False)
    ax.tick_params(labelsize=5, length=2, pad=1)
    ax.set_xticks([-6, -3, 0, 3, 6]), ax.set_yticks([0, 3, 6])
    th = np.linspace(-AZ, AZ, 50)
    ax.plot(*_hv(RMAX * np.cos(th), RMAX * np.sin(th)), lw=0.4, color="0.6")
    for s in (-1, 1):
        ax.plot(*_hv(np.array([0, RMAX * np.cos(AZ)]), np.array([0, s * RMAX * np.sin(AZ)])), lw=0.4, color="0.6")


def plot():
    common.require(DATA)
    d = np.load(DATA)
    frames = [str(f) for f in d["frames"]]
    style.apply()
    cols = ["Radar input (BEV, max over elevation)", "LiDAR ground truth"] + [c[1] for c in CONFIGS]
    fig, axes = plt.subplots(len(frames), len(cols), figsize=(style.FULL_W, 1.0 * len(frames) + 0.55), squeeze=False)
    rb = (np.arange(129)) / 128 * RMAX
    ab = -AZ + np.arange(129) / 128 * 2 * AZ
    R, A = np.meshgrid(rb, ab, indexing="ij")
    for i, fr in enumerate(frames):
        seq, fid = fr.split("/")
        ax = axes[i, 0]
        ax.pcolormesh(*_hv(R * np.cos(A), R * np.sin(A)), d[f"radar_bev_{i}"], cmap="magma", shading="flat",
                      rasterized=True, vmin=0, vmax=1)
        _bev_axes(ax)
        ax.set_ylabel(f"{_scene(seq)}\n({seq.split('_')[-1]}, fr. {int(fid)})\nx (m)", fontsize=5.5)
        ax = axes[i, 1]
        p = d[f"gt_xy_{i}"]
        ax.scatter(*_hv(p[:, 0], p[:, 1]), s=0.15, c="k", lw=0, rasterized=True)
        _bev_axes(ax)
        for j, (key, _) in enumerate(CONFIGS):
            ax = axes[i, 2 + j]
            po, pu = d[f"{key}_xy_obs_{i}"], d[f"{key}_xy_unk_{i}"]
            ax.scatter(*_hv(pu[:, 0], pu[:, 1]), s=0.15, c="#E08214", lw=0, rasterized=True)
            ax.scatter(*_hv(po[:, 0], po[:, 1]), s=0.15, c="k", lw=0, rasterized=True)
            _bev_axes(ax)
            k = f"{key}_orcd_{i}"
            if k in d.files:
                ax.text(0.02, 0.97, f"OR-CD {float(d[k]):.2f} m", transform=ax.transAxes, ha="left", va="top",
                        fontsize=5.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.8})
        for j in range(len(cols)):
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=6.5, pad=3)
            if i == len(frames) - 1:
                axes[i, j].set_xlabel("lateral (m, right +)", fontsize=6)
            if j > 0:
                axes[i, j].set_yticklabels([])
    fig.text(0.5, 0.005, "Points: black = inside the LiDAR-observed region (scored); orange = UNKNOWN direction "
             "(never observed by the LiDAR, unverifiable). Top-down view, forward = up. Grey: radar field of view (+-78.3 deg, 7.59 m).",
             ha="center", va="bottom", fontsize=6)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.3, w_pad=0.4)
    cap = ("VALIDATION frames only (no test data); no inference: saved outputs of the frozen validation evaluation "
           "of Tiny-S seed 0 (step 30000, EMA, noise seed 1234). Columns: radar input power (max over the 32 "
           "elevation bins) in a top-down view; LiDAR ground-truth points (OCCUPIED pixels back-projected); "
           "Tiny-S point clouds with 1 and 5 DDIM steps at the frozen tau* = 0.70 inside the static LiDAR band "
           "(black = in the observed region V and scored; orange = UNKNOWN, counted in UPF). Labels: per-frame "
           "OR-Chamfer from the saved evaluation. Frames: first listed frame of each scene in the gallery list "
           "fixed before any result (as F29). DDPM samples do not exist (never run on a trained model); other "
           "DDIM budgets were not saved as galleries.")
    man = common.export(fig, FIG, [DATA], cap)
    plt.close(fig)
    return man


if __name__ == "__main__":
    build()
    plot()
