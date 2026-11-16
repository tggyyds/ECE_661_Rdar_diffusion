"""F29 — Qualitative range-image gallery on VALIDATION frames (existing saved outputs; no inference, no test data).

Frames: the gallery list fixed in the launch scripts before any result existed (run_c3.sh / run_batch_d2.sh:
every 64th frame of the 512-frame validation selection list, first 8). F29 shows the first gallery frame of each of
the four scenes in that list (rule fixed when this script was written, 2026-11-15); F29A shows all 8.
Models: frozen checkpoints (Regression-S s0 final, Tiny-S s0 step 30000 DDIM-1, Tiny-L s0 final DDIM-1,
SD2-Radar-Large), raw occupancy probability and range saved by evaluate.py --gallery.
build(): GT (dataset npz + obsmask_v1 labels) and predictions, cropped to the static LiDAR band rows -> data npz.
plot():  reads only figures/data/F29_validation_gallery.npz.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

FIG = {"id": "F29", "slug": "validation_gallery", "title": "Qualitative range images on pre-listed validation frames",
       "kind": "measured", "status": "final",
       "sources": ["results/c3/tiny30000_val512/gallery_ddim1_correct.npz",
                   "results/batch_d2/regs_val512/gallery_regression_correct.npz",
                   "results/batch_d2/tinyl_val512/gallery_ddim1_correct.npz",
                   "results/c1/sd2_val512/gallery_single_correct.npz",
                   "coloradar_cascade_full_power_doppler_sync60ms (validation npz)", "coloradar_cascade_obsmask_v1"]}
FIG_A = dict(FIG, id="F29A", title="Qualitative range images on all 8 pre-listed validation frames")
DATA = common.DATA / "F29_validation_gallery.npz"
DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MK = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
R = common.ROOT / "results"
MODELS = [  # key, label, gallery file, per-frame csv
    ("regs", "Regression-S (s0)", R / "batch_d2/regs_val512/gallery_regression_correct.npz",
     R / "batch_d2/regs_val512/per_frame_regression_correct.csv"),
    ("tinys", "Tiny-S DDIM-1 (s0)", R / "c3/tiny30000_val512/gallery_ddim1_correct.npz",
     R / "c3/tiny30000_val512/per_frame_ddim1_correct.csv"),
    ("tinyl", "Tiny-L DDIM-1", R / "batch_d2/tinyl_val512/gallery_ddim1_correct.npz",
     R / "batch_d2/tinyl_val512/per_frame_ddim1_correct.csv"),
    ("sd2", "SD2-Radar-Large", R / "c1/sd2_val512/gallery_single_correct.npz",
     R / "c1/sd2_val512/per_frame_single_correct.csv"),
]
TAU = 0.70  # frozen tau* (identical for every model; FINAL_TEST_FREEZE.json)
RMAX = style.RANGE_VMAX_M


def _scene(seq):
    return seq.split("_", 3)[3].rsplit("_run", 1)[0]


def build():
    common.require(*[m[2] for m in MODELS], *[m[3] for m in MODELS], DS, MK)
    sys.path.insert(0, str(common.ROOT / "radar_ldm"))
    from radar_ldm.obs_mask_io import ObsMaskStore
    meta = json.load(open(R / "c3/tiny30000_val512/eval_meta.json"))
    frames = meta["args"]["gallery"].split(",") if "args" in meta else meta["gallery"].split(",")
    store = ObsMaskStore(MK)
    band = store.static_band_any
    rows = np.where(band.any(1))[0]
    r0, r1 = rows.min(), rows.max() + 1
    out = {"frames": np.array(frames), "rows": np.array([r0, r1]), "band": band[r0:r1]}
    for i, fr in enumerate(frames):
        seq, fid = fr.split("/")
        z = np.load(DS / seq / "range_image_pairs" / f"{fid}.npz")
        out[f"gt_range_{i}"] = (z["lidar"][0].astype(np.float32) * RMAX)[r0:r1]
        out[f"gt_label_{i}"] = store.label(seq, fid)[r0:r1]
    for key, _, gal, pf in MODELS:
        g = np.load(gal)
        cd = {}
        with open(pf) as fh:
            for r in csv.DictReader(fh):
                if abs(float(r["tau"]) - TAU) < 1e-6:
                    cd[f"{r['sequence']}/{r['frame']}" if "sequence" in r else r["frame"]] = float(r["OR_CD"])
        for i, fr in enumerate(frames):
            k = fr.replace("/", "__")
            out[f"{key}_prob_{i}"] = g[k + "__prob"].astype(np.float32)[r0:r1]
            out[f"{key}_range_{i}"] = g[k + "__range_m"].astype(np.float32)[r0:r1]
            out[f"{key}_orcd_{i}"] = np.float32(cd.get(fr, cd.get(fr.split("/")[1], np.nan)))
    common.DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA, **out)


def _panel(ax, rng, occ, label, band, title):
    bg = np.where(label == 0, 1, 0)  # 1 = UNKNOWN (not observed by the LiDAR), 0 = observed (OCCUPIED or FREE)
    bg = np.where(band, bg, 2)
    ax.imshow(bg, cmap=ListedColormap(["#FFFFFF", "#D9D9D9", "#9E9E9E"]), vmin=0, vmax=2, origin="lower",
              aspect="auto", interpolation="nearest")
    ax.imshow(np.ma.masked_where(~occ, rng), cmap=style.RANGE_CMAP, vmin=0, vmax=RMAX, origin="lower",
              aspect="auto", interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True), s.set_linewidth(0.4)
    ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=6)


def _figure(d, idx, ncols):
    frames = [str(f) for f in d["frames"]]
    band = d["band"]
    nblk = int(np.ceil(len(idx) / ncols))
    per = 1 + len(MODELS)
    heights = []
    for b in range(nblk):
        heights += [1] * per + ([0.55] if b < nblk - 1 else [])
    fig = plt.figure(figsize=(style.FULL_W, 0.36 * len(heights) + 0.75))
    gs = fig.add_gridspec(len(heights) + 1, ncols, height_ratios=heights + [0.18], hspace=0.12, wspace=0.04)
    row0 = lambda b: b * (per + 1)  # noqa: E731
    for j, i in enumerate(idx):
        b, c = divmod(j, ncols)
        lab = d[f"gt_label_{i}"]
        a0 = fig.add_subplot(gs[row0(b), c])
        _panel(a0, d[f"gt_range_{i}"], lab == 1, lab, band, "LiDAR GT" if c == 0 else "")
        seq, fid = frames[i].split("/")
        a0.set_title(f"{_scene(seq)} ({seq.split('_')[-1]}, frame {int(fid)})", fontsize=7, pad=2)
        for m, (key, lbl, _, _) in enumerate(MODELS):
            occ = (d[f"{key}_prob_{i}"] >= TAU) & band
            ax = fig.add_subplot(gs[row0(b) + 1 + m, c])
            _panel(ax, d[f"{key}_range_{i}"], occ, lab, band, lbl if c == 0 else "")
            v = float(d[f"{key}_orcd_{i}"])
            if np.isfinite(v):
                ax.text(0.995, 0.92, f"OR-CD {v:.2f} m", transform=ax.transAxes, ha="right", va="top", fontsize=5.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.8})
    cax = fig.add_subplot(gs[-1, :])
    sm = plt.cm.ScalarMappable(cmap=style.RANGE_CMAP, norm=plt.Normalize(0, RMAX))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("range (m).  Background: white = LiDAR-observed (scored); light grey = never observed (not scored);\n"
                 "dark grey = outside the static band", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    return fig


CAPTION = ("VALIDATION frames only (no test data). Range images cropped to the 46 rows of the static LiDAR band "
           "(elevation increases upwards; azimuth -78.3 to +78.3 deg left to right). Top strip of each block: LiDAR "
           "ground truth (colour = range of OCCUPIED pixels; white = verified FREE; light grey = UNKNOWN). Other "
           "strips: predicted occupancy at the frozen tau* = 0.70 inside the static band, coloured by predicted "
           "range, from the frozen checkpoints (Regression-S seed 0, Tiny-S seed 0 with one DDIM step, Tiny-L, "
           "SD2-Radar-Large). Predicted pixels on light grey are unverifiable (they count in UPF, not in the OR "
           "metrics). Labels: per-frame observed-region Chamfer at tau 0.70 from the saved per-frame evaluation. "
           "Frames: the gallery list fixed in the launch scripts before any result (every 64th frame of the "
           "512-frame validation selection list, first 8); {sel}")


def plot():
    common.require(DATA)
    d = np.load(DATA)
    frames = [str(f) for f in d["frames"]]
    seen, first = set(), []
    for i, f in enumerate(frames):
        s = _scene(f.split("/")[0])
        if s not in seen:
            seen.add(s), first.append(i)
    style.apply()
    fig = _figure(d, first, 2)
    man = common.export(fig, FIG, [DATA], CAPTION.format(
        sel="this figure shows the first listed frame of each of the four scenes; all 8 are in F29A."))
    plt.close(fig)
    fig = _figure(d, list(range(len(frames))), 2)
    common.export(fig, FIG_A, [DATA], CAPTION.format(sel="all 8 listed frames."))
    plt.close(fig)
    return man


if __name__ == "__main__":
    build()
    plot()
