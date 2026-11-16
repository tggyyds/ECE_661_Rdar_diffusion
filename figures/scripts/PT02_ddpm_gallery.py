"""PT02 — POST-TEST SUPPLEMENTARY (validation only): radar / LiDAR GT / Tiny-S DDIM-1 / DDIM-5 / DDIM-50 / DDPM-1000
on ALL 8 pre-listed gallery frames (list fixed in the launch scripts before any result; no selection).
Proposal deliverable 2(a) (DDPM, full budget, EMA) and 2(b) (DDIM, several budgets): range images (a) and top-down
point clouds (b). Predictions: saved by posttest_sampling_eval.py --gallery (frozen Tiny-S seed 0, same z_T for every
sampler; DDPM step noise seeded per batch). No new inference here.
Outputs: report/figures/supp_pt02a_ddpm_range.pdf, supp_pt02b_ddpm_bev.pdf (+png), figures/data/PT02_gallery.npz
"""
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures"))
sys.path.insert(0, str(ROOT / "figures/scripts"))
RUN = ROOT / "results/posttest/sampling_s0"
DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MK = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
OUTF = ROOT / "report/figures"
DATA = ROOT / "figures/data/PT02_gallery.npz"
CFGS = [("ddim1", "DDIM-1"), ("ddim5", "DDIM-5"), ("ddim50", "DDIM-50"), ("ddpm1000", "DDPM-1000")]
TAU = 0.70
RMAX = 7.5896825790464


def build():
    sys.path.insert(0, str(ROOT / "radar_ldm"))
    from radar_ldm.obs_mask_io import ObsMaskStore
    import F30_sample_grid as F30
    frames = json.load(open(ROOT / "results/c3/tiny30000_val512/eval_meta.json"))["args"]["gallery"].split(",")
    store = ObsMaskStore(MK)
    band = store.static_band_any
    rows = np.where(band.any(1))[0]
    r0, r1 = rows.min(), rows.max() + 1
    out = {"frames": np.array(frames), "band": band[r0:r1]}
    orcd = {}
    for c, _ in CFGS:
        for f in glob.glob(str(RUN / f"per_frame_{c}_shard*.csv")):
            for r in csv.DictReader(open(f)):
                if abs(float(r["tau"]) - TAU) < 1e-6:
                    orcd[(c, f"{r['sequence']}/{r['frame']}")] = float(r["OR_CD"])
    gal = {}
    for c, _ in CFGS:
        for f in glob.glob(str(RUN / f"gallery_{c}_shard*.npz")):
            g = np.load(f)
            for k in g.files:
                gal[(c, k)] = g[k]
    for i, fr in enumerate(frames):
        seq, fid = fr.split("/")
        z = np.load(DS / seq / "range_image_pairs" / f"{fid}.npz")
        lab = store.label(seq, fid)
        rng_gt = z["lidar"][0].astype(np.float32) * RMAX
        out[f"radar_bev_{i}"] = z["radar_power"].astype(np.float32).max(axis=1)
        out[f"gt_range_{i}"], out[f"gt_label_{i}"] = rng_gt[r0:r1], lab[r0:r1]
        out[f"gt_xy_{i}"] = F30._xy(rng_gt, lab == 1)
        for c, _ in CFGS:
            k = fr.replace("/", "__")
            prob = gal[(c, k + "__prob")].astype(np.float32)
            rg = gal[(c, k + "__range_m")].astype(np.float32)
            occ = (prob >= TAU) & band
            out[f"{c}_prob_{i}"], out[f"{c}_range_{i}"] = prob[r0:r1], rg[r0:r1]
            out[f"{c}_xy_obs_{i}"] = F30._xy(rg, occ & (lab > 0))
            out[f"{c}_xy_unk_{i}"] = F30._xy(rg, occ & (lab == 0))
            out[f"{c}_orcd_{i}"] = np.float32(orcd.get((c, fr), np.nan))
    np.savez_compressed(DATA, **out)


def plot():
    import matplotlib.pyplot as plt
    import style
    import F29_validation_gallery as F29
    import F30_sample_grid as F30
    d = np.load(DATA)
    frames = [str(f) for f in d["frames"]]
    style.apply()
    # (a) range images
    n = len(frames)
    fig, axs = plt.subplots(n, 1 + len(CFGS), figsize=(7.0, 0.42 * n + 0.6), squeeze=False)
    for i, fr in enumerate(frames):
        lab = d[f"gt_label_{i}"]
        F29._panel(axs[i, 0], d[f"gt_range_{i}"], lab == 1, lab, d["band"], F29._scene(fr.split("/")[0]) + f"\n{fr.split('/')[1]}")
        for j, (c, name) in enumerate(CFGS):
            occ = (d[f"{c}_prob_{i}"] >= TAU) & d["band"]
            F29._panel(axs[i, j + 1], d[f"{c}_range_{i}"], occ, lab, d["band"], "")
            v = float(d[f"{c}_orcd_{i}"])
            axs[i, j + 1].text(0.99, 0.9, f"{v:.2f}", transform=axs[i, j + 1].transAxes, ha="right", va="top", fontsize=5,
                               bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.8})
        if i == 0:
            for j, t in enumerate(["LiDAR GT"] + [x[1] for x in CFGS]):
                axs[0, j].set_title(t, fontsize=6.5, pad=2)
    fig.suptitle("POST-TEST SUPPLEMENTARY, validation only: Tiny-S seed 0 (frozen), range images in the LiDAR band, "
                 r"$\tau^*$=0.70; label = per-frame OR-Chamfer (m)", fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.1, w_pad=0.2)
    fig.savefig(OUTF / "supp_pt02a_ddpm_range.pdf", bbox_inches="tight")
    fig.savefig(OUTF / "supp_pt02a_ddpm_range.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    # (b) top-down point clouds
    cols = ["radar (BEV)", "LiDAR GT"] + [x[1] for x in CFGS]
    fig, axs = plt.subplots(n, len(cols), figsize=(7.0, 0.62 * n + 0.5), squeeze=False)
    rb = np.arange(129) / 128 * RMAX
    ab = -F30.AZ + np.arange(129) / 128 * 2 * F30.AZ
    Rg, Ag = np.meshgrid(rb, ab, indexing="ij")
    for i, fr in enumerate(frames):
        ax = axs[i, 0]
        ax.pcolormesh(*F30._hv(Rg * np.cos(Ag), Rg * np.sin(Ag)), d[f"radar_bev_{i}"], cmap="magma", shading="flat",
                      rasterized=True, vmin=0, vmax=1)
        p = d[f"gt_xy_{i}"]
        axs[i, 1].scatter(*F30._hv(p[:, 0], p[:, 1]), s=0.08, c="k", lw=0, rasterized=True)
        for j, (c, _) in enumerate(CFGS):
            a = axs[i, j + 2]
            pu, po = d[f"{c}_xy_unk_{i}"], d[f"{c}_xy_obs_{i}"]
            a.scatter(*F30._hv(pu[:, 0], pu[:, 1]), s=0.08, c="#E08214", lw=0, rasterized=True)
            a.scatter(*F30._hv(po[:, 0], po[:, 1]), s=0.08, c="k", lw=0, rasterized=True)
        for j in range(len(cols)):
            F30._bev_axes(axs[i, j])
            axs[i, j].set_xticks([]), axs[i, j].set_yticks([])
            if i == 0:
                axs[i, j].set_title(cols[j], fontsize=6.5, pad=2)
        sc = F29._scene(fr.split("/")[0]).replace("edgar_classroom", "classroom").replace("ec_hallways", "hallways")
        axs[i, 0].set_ylabel(sc, fontsize=5.5)
    fig.suptitle("POST-TEST SUPPLEMENTARY, validation only: top-down point clouds (forward = up); black = observed "
                 "region, orange = UNKNOWN (unverifiable)", fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.1, w_pad=0.1)
    fig.savefig(OUTF / "supp_pt02b_ddpm_bev.pdf", bbox_inches="tight")
    fig.savefig(OUTF / "supp_pt02b_ddpm_bev.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    build()
    plot()
