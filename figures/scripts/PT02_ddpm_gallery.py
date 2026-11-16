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
    """Drawn in the shared paper style (paper_style.py) at the supplement text width (5.5 in)."""
    import matplotlib.pyplot as plt
    import paper_style as S
    import F29_validation_gallery as F29
    import F30_sample_grid as F30
    S.apply(6.5)
    C = S.C
    W = 5.5
    TAG = "post-test supplementary · validation only · frozen Tiny-S seed 0"
    d = np.load(DATA)
    frames = [str(f) for f in d["frames"]]
    n = len(frames)

    def short(fr):
        s = F29._scene(fr.split("/")[0]).replace("edgar_classroom", "classroom").replace("ec_hallways", "hallways")
        return f"{s}\n{fr.split('/')[1]}"

    from matplotlib.colors import ListedColormap
    CMAP = ListedColormap(plt.get_cmap("magma")(np.linspace(0.0, 0.86, 256)))  # no pale end: far stays visible on the light background

    def rimg(ax, rng, mask):
        ax.imshow(np.where(mask, rng, np.nan), cmap=CMAP, vmin=0, vmax=RMAX, aspect="auto", origin="lower",
                  interpolation="nearest")
        ax.set_facecolor(C["nanbg"])
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True), s.set_color("#BBBBBB"), s.set_linewidth(0.4)

    # (a) range images
    fig, axs = plt.subplots(n, 1 + len(CFGS), figsize=(W, 0.36 * n + 0.35), squeeze=False)
    for i, fr in enumerate(frames):
        lab = d[f"gt_label_{i}"]
        rimg(axs[i, 0], d[f"gt_range_{i}"], lab == 1)
        axs[i, 0].set_ylabel(short(fr), fontsize=5.6, rotation=0, ha="right", va="center", labelpad=3)
        for j, (c, name) in enumerate(CFGS):
            a = axs[i, j + 1]
            rimg(a, d[f"{c}_range_{i}"], (d[f"{c}_prob_{i}"] >= TAU) & d["band"])
            a.text(0.98, 0.06, f"{float(d[f'{c}_orcd_{i}']):.2f}", transform=a.transAxes, ha="right", va="bottom",
                   fontsize=5.6, color="#222222", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
    for j, t in enumerate(["LiDAR (reference)"] + [x[1] for x in CFGS]):
        axs[0, j].set_title(t, fontsize=6.8, pad=3)
    fig.text(0.995, 0.997, TAG, ha="right", va="top", fontsize=5.4, color=C["muted"])
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=0.15, w_pad=0.25)
    fig.savefig(OUTF / "supp_pt02a_ddpm_range.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTF / "supp_pt02a_ddpm_range.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)

    # (b) top-down point clouds
    cols = ["Radar input", "LiDAR (reference)"] + [x[1] for x in CFGS]
    fig, axs = plt.subplots(n, len(cols), figsize=(W, 0.5 * n + 0.35), squeeze=False)
    rb = np.arange(129) / 128 * RMAX
    ab = -F30.AZ + np.arange(129) / 128 * 2 * F30.AZ
    Rg, Ag = np.meshgrid(rb, ab, indexing="ij")
    th = np.linspace(-F30.AZ, F30.AZ, 80)
    fov = F30._hv(np.r_[0, RMAX * np.cos(th), 0], np.r_[0, RMAX * np.sin(th), 0])
    for i, fr in enumerate(frames):
        bev = d[f"radar_bev_{i}"]
        axs[i, 0].pcolormesh(*F30._hv(Rg * np.cos(Ag), Rg * np.sin(Ag)), bev, cmap="magma", shading="flat", rasterized=True,
                             vmin=np.percentile(bev, 40), vmax=np.percentile(bev, 99.7))
        p = d[f"gt_xy_{i}"]
        axs[i, 1].scatter(*F30._hv(p[:, 0], p[:, 1]), s=0.06, c="#2F4B7C", lw=0, rasterized=True)
        for j, (c, _) in enumerate(CFGS):
            a = axs[i, j + 2]
            pu, po = d[f"{c}_xy_unk_{i}"], d[f"{c}_xy_obs_{i}"]
            a.scatter(*F30._hv(pu[:, 0], pu[:, 1]), s=0.06, c="#F0A35E", lw=0, rasterized=True)
            a.scatter(*F30._hv(po[:, 0], po[:, 1]), s=0.06, c="#2F4B7C", lw=0, rasterized=True)
        for j in range(len(cols)):
            a = axs[i, j]
            if j > 0:
                a.plot(*fov, color="#C8C8C8", lw=0.45)
            a.set_xlim(-RMAX, RMAX), a.set_ylim(-0.2, RMAX), a.set_aspect("equal")
            a.set_xticks([]), a.set_yticks([]), a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
        axs[i, 0].set_ylabel(short(fr), fontsize=5.6, rotation=0, ha="right", va="center", labelpad=3)
    for j, t in enumerate(cols):
        axs[0, j].set_title(t, fontsize=6.8, pad=3)
    fig.text(0.995, 0.997, TAG + " · dark blue: observed region, orange: unobserved (unverifiable)", ha="right", va="top",
             fontsize=5.4, color=C["muted"])
    fig.tight_layout(rect=(0, 0, 1, 0.978), h_pad=0.1, w_pad=0.15)
    fig.savefig(OUTF / "supp_pt02b_ddpm_bev.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTF / "supp_pt02b_ddpm_bev.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        build()
    plot()
