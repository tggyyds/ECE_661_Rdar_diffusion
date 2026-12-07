"""Overview (Fig. 1) and pipeline (Fig. 2) figures for the 6-page report, drawn with real VALIDATION-frame thumbnails.

build(): one validation frame = the FIRST entry of the gallery list fixed in the launch scripts before any result
(12_21_2020_arpg_lab_run2/000000; not selected by appearance). Runs the frozen Tiny-S seed-0 checkpoint on CPU:
K = 8 one-step DDIM samples with different z_T (seed 1234 stream) -> deployed sample (draw 0), per-pixel range std
(uncertainty), plus z_T / z0_hat latents for the diagram. No test data. Saves figures/data/paper_overview.npz.
plot(): report/figures/fig_overview.pdf and fig_pipeline2.pdf (+png).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures/data/paper_overview.npz"
OUT = ROOT / "report/figures"
DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MK = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
CK = ROOT / "results/c3_cpu/inputs/ckpt_step30000.pt"
AE = ROOT / "results/runs/j2_ae_v1_s0/ae_v1_frozen.pt"
RMAX = 7.5896825790464
AZ, EL = 1.3669834137, 1.27362585068
K = 8


def build():
    import torch
    sys.path.insert(0, str(ROOT / "radar_ldm"))
    from radar_ldm import diffusion as D
    from radar_ldm.data import radar_tensor
    from radar_ldm.lidar_ae import LidarAutoencoder
    from radar_ldm.models import RadarLatentDenoiser
    from radar_ldm.obs_mask_io import ObsMaskStore
    fr = json.load(open(ROOT / "results/c3/tiny30000_val512/eval_meta.json"))["args"]["gallery"].split(",")[0]
    seq, fid = fr.split("/")
    assert seq in json.load(open(DS / "splits.json"))["sequences"]["validation"]
    z = np.load(DS / seq / "range_image_pairs" / f"{fid}.npz")
    st = torch.load(CK, map_location="cpu", weights_only=False)
    m = RadarLatentDenoiser(width=32)
    for p, e in zip(m.parameters(), st["ema"]):
        p.data.copy_(e)
    m.eval()
    pay = torch.load(AE, map_location="cpu", weights_only=False)
    ae = LidarAutoencoder.load(str(AE)).eval()
    mu = torch.tensor(pay["latent_stats"]["mean"]).view(1, 4, 1, 1)
    sd = torch.tensor(pay["latent_stats"]["std"]).view(1, 4, 1, 1)
    sched = D.make_schedule("cosine", 1000)
    r = radar_tensor(z)[None].float()
    g = torch.Generator().manual_seed(1234)
    zt = torch.randn((K, 4, 16, 64), generator=g)
    with torch.no_grad():
        f = m.encode_radar(r.expand(K, -1, -1, -1, -1))
        z0 = D.ddim_sample(lambda x, t: m.denoise(x, t, f), sched, (K, 4, 16, 64), "x0", "cpu", 1, noise=zt)
        lo, rg = ae.decode(z0 * sd + mu)
    prob = torch.sigmoid(lo)[:, 0].numpy()
    rng = rg.clamp(0, 1)[:, 0].numpy() * RMAX
    store = ObsMaskStore(MK)
    band = store.static_band_any
    rows = np.where(band.any(1))[0]
    lab = store.label(seq, fid)
    np.savez_compressed(DATA, frame=fr, radar_bev=z["radar_power"].astype(np.float32).max(axis=1),
                        radar_re=z["radar_power"].astype(np.float32).max(axis=2), gt_range=z["lidar"][0].astype(np.float32) * RMAX,
                        label=lab, band=band, rows=np.array([rows.min(), rows.max() + 1]), prob=prob, rng=rng,
                        zt=zt.numpy(), z0=z0.numpy())
    print("built", fr)


# ----------------------------------------------------------------------------------------------- drawing helpers
PANEL = {"in": ("#FBE9DD", "#E8A87C"), "model": ("#F6E1E1", "#C98B8B"), "enc": ("#E3ECF7", "#6F95C6"),
         "out": ("#E5F0DC", "#8DB86B")}
BLOCK = "#E5B9B9"; BLOCK_E = "#B76E6E"


def panel(ax, x, y, w, h, kind, label=None):
    fc, ec = PANEL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=1.2, zorder=0))
    if label:
        ax.text(x + 0.08, y + 0.08, label, fontsize=8, ha="left", va="bottom", color="#333333", zorder=5)


def trap(ax, cx, cy, h1, h2, w, fc=BLOCK, ec=BLOCK_E):
    """trapezoid with left height h1 and right height h2 (encoder: h1 > h2)."""
    ax.add_patch(Polygon([(cx - w / 2, cy - h1 / 2), (cx + w / 2, cy - h2 / 2), (cx + w / 2, cy + h2 / 2), (cx - w / 2, cy + h1 / 2)],
                         closed=True, fc=fc, ec=ec, lw=0.9, zorder=3))


def arrow(ax, p, q, color="#222222", lw=1.1, ms=8, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, zorder=6, **kw))


def fat_arrow(ax, p, q, color="#BDBDBD"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="simple,head_width=0.9,head_length=0.7,tail_width=0.35",
                                 mutation_scale=12, color=color, lw=0, zorder=2))


def img(fig, ax_main, x, y, w, h, arr, cmap, vmin=None, vmax=None, border="#555555", origin="lower"):
    """place an image in data coordinates of ax_main."""
    tr = ax_main.transData.transform
    inv = fig.transFigure.inverted().transform
    (x0, y0), (x1, y1) = inv(tr((x, y))), inv(tr((x + w, y + h)))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    a.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin=origin, interpolation="nearest")
    a.set_xticks([]), a.set_yticks([])
    for s in a.spines.values():
        s.set_color(border), s.set_linewidth(0.6)
    return a


def fan(fig, ax_main, x, y, w, h, bev):
    tr = ax_main.transData.transform
    inv = fig.transFigure.inverted().transform
    (x0, y0), (x1, y1) = inv(tr((x, y))), inv(tr((x + w, y + h)))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    rb, ab = np.arange(129) / 128 * RMAX, -AZ + np.arange(129) / 128 * 2 * AZ
    R, A = np.meshgrid(rb, ab, indexing="ij")
    a.pcolormesh(-R * np.sin(A), R * np.cos(A), bev, cmap="magma", shading="flat", rasterized=True, vmin=0, vmax=1)
    a.set_xlim(-RMAX, RMAX), a.set_ylim(-0.2, RMAX), a.set_aspect("equal"), a.axis("off")
    return a


def cloud(fig, ax_main, x, y, w, h, rng_img, occ, color_by_range=True):
    tr = ax_main.transData.transform
    inv = fig.transFigure.inverted().transform
    (x0, y0), (x1, y1) = inv(tr((x, y))), inv(tr((x + w, y + h)))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    H, W = rng_img.shape
    el = -EL + np.arange(H) / (H - 1) * 2 * EL
    az = -AZ + np.arange(W) / (W - 1) * 2 * AZ
    E, A = np.meshgrid(el, az, indexing="ij")
    r = rng_img[occ]
    px, py = r * np.cos(E[occ]) * np.cos(A[occ]), r * np.cos(E[occ]) * np.sin(A[occ])
    a.scatter(-py, px, s=0.12, c=r, cmap="viridis", vmin=0, vmax=RMAX, lw=0, rasterized=True)
    th = np.linspace(-AZ, AZ, 60)
    a.plot(-RMAX * np.sin(th), RMAX * np.cos(th), color="0.6", lw=0.5)
    a.set_xlim(-RMAX, RMAX), a.set_ylim(-0.2, RMAX), a.set_aspect("equal"), a.axis("off")
    a.set_facecolor("white")
    return a


def cube(ax, x, y, s, n=5, depth=0.45, fc="#EAF2FB", ec="#5B87C5"):
    """isometric grid cube (radar volume)."""
    dx, dy = depth * s, depth * s * 0.6
    front = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
    top = [(x, y + s), (x + s, y + s), (x + s + dx, y + s + dy), (x + dx, y + s + dy)]
    side = [(x + s, y), (x + s + dx, y + dy), (x + s + dx, y + s + dy), (x + s, y + s)]
    for poly, c in ((front, fc), (top, "#D6E4F5"), (side, "#C6D8EF")):
        ax.add_patch(Polygon(poly, closed=True, fc=c, ec=ec, lw=0.8, zorder=3))
    for i in range(1, n):
        t = i / n
        ax.plot([x + t * s, x + t * s], [y, y + s], color=ec, lw=0.4, zorder=4)
        ax.plot([x, x + s], [y + t * s, y + t * s], color=ec, lw=0.4, zorder=4)
        ax.plot([x + t * s, x + t * s + dx], [y + s, y + s + dy], color=ec, lw=0.4, zorder=4)
        ax.plot([x + t * dx, x + s + t * dx], [y + s + t * dy, y + s + t * dy], color=ec, lw=0.4, zorder=4)
        ax.plot([x + s, x + s + dx], [y + t * s, y + t * s + dy], color=ec, lw=0.4, zorder=4)
        ax.plot([x + s + t * dx, x + s + t * dx], [y + t * dy, y + s + t * dy], color=ec, lw=0.4, zorder=4)


def _assets():
    d = np.load(DATA)
    r0, r1 = d["rows"]
    band = d["band"]
    lab = d["label"]
    rng0, prob0 = d["rng"][0], d["prob"][0]
    occ = (prob0 >= 0.70) & band
    std = d["rng"].std(0)
    std_img = np.where(occ, std, np.nan)[r0:r1]
    pred_img = np.where(occ, rng0, np.nan)[r0:r1]
    gt_img = np.where(lab == 1, d["gt_range"], np.nan)[r0:r1]
    return d, r0, r1, occ, pred_img, gt_img, std_img


def _style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans", "font.size": 8})


# ------------------------------------------------------------------------------------------------------- overview
NAN_BG = "#E6E6E6"


def _img_bg(a, color=NAN_BG):
    a.set_facecolor(color)
    return a


def overview():
    _style()
    d, r0, r1, occ, pred_img, gt_img, std_img = _assets()
    fig = plt.figure(figsize=(5.5, 2.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 11), ax.set_ylim(0, 4.3), ax.axis("off")
    # (a) input
    panel(ax, 0.05, 0.05, 2.7, 4.2, "in")
    ax.text(0.15, 4.08, "(a)", fontsize=7.5, ha="left", va="center", weight="bold")
    ax.text(1.5, 4.08, "mmWave radar", fontsize=7.5, ha="center", va="center")
    fan(fig, ax, 0.22, 2.0, 2.4, 1.75, d["radar_bev"])
    ax.text(1.4, 1.82, "cascaded radar cube\n(power, Doppler)\n128 rng × 32 el × 128 az", fontsize=6.2, ha="center", va="top", color="#444444")
    ax.text(1.4, 0.55, "works in smoke and dark,\nbut coarse and noisy", fontsize=6.2, ha="center", va="center", style="italic", color="#7A4A2A")
    fat_arrow(ax, (2.78, 2.2), (3.22, 2.2))
    # (b) method
    panel(ax, 3.27, 0.05, 4.1, 4.2, "enc")
    ax.text(3.37, 4.08, "(b)", fontsize=7.5, ha="left", va="center", weight="bold")
    ax.text(5.4, 4.08, "lightweight latent diffusion (3.3 M)", fontsize=7.5, ha="center", va="center")
    cy = 2.95
    _img_bg(img(fig, ax, 3.45, cy - 0.3, 0.8, 0.6, d["zt"][0, 0], "gray"))
    ax.text(3.85, cy - 0.4, "noise $z_T$", fontsize=6.2, ha="center", va="top")
    arrow(ax, (4.28, cy), (4.48, cy))
    cx = 5.42
    for i, (h1, h2) in enumerate([(1.25, 1.0), (1.0, 0.75)]):
        trap(ax, cx - 0.75 + i * 0.32, cy, h1, h2, 0.24)
    ax.add_patch(FancyBboxPatch((cx - 0.13, cy - 0.3), 0.26, 0.6, boxstyle="round,pad=0,rounding_size=0.04", fc=BLOCK, ec=BLOCK_E, lw=0.9, zorder=3))
    for i, (h1, h2) in enumerate([(0.75, 1.0), (1.0, 1.25)]):
        trap(ax, cx + 0.43 + i * 0.32, cy, h1, h2, 0.24)
    ax.text(cx, cy + 0.82, "tiny U-Net, 1 DDIM step", fontsize=6.3, ha="center", va="center")
    arrow(ax, (6.32, cy), (6.48, cy))
    _img_bg(img(fig, ax, 6.5, cy - 0.3, 0.75, 0.6, d["z0"][0, 0], "gray"))
    ax.text(6.87, cy - 0.4, r"latent $\hat z_0$", fontsize=6.2, ha="center", va="top")
    cube(ax, 3.55, 0.45, 0.62, n=4)
    ax.text(4.55, 0.95, "Conv3D encoder\n+ learned\nrange collapse", fontsize=6.0, ha="left", va="center")
    ax.annotate("", xy=(cx, cy - 0.66), xytext=(4.0, 1.2), arrowprops=dict(arrowstyle="-|>", color="#3A6EA5", lw=1.0,
                connectionstyle="angle,angleA=90,angleB=0,rad=0", linestyle="--"), zorder=6)
    ax.text(cx + 0.1, 1.72, "zero-init\nradar features", fontsize=6.0, ha="left", va="center", color="#3A6EA5")
    fat_arrow(ax, (7.4, 2.2), (7.82, 2.2))
    ax.text(7.61, 2.52, "AE\ndecoder", fontsize=5.6, ha="center", va="bottom")
    # (c) outputs
    panel(ax, 7.87, 0.05, 3.08, 4.2, "out")
    ax.text(7.97, 4.08, "(c)", fontsize=7.5, ha="left", va="center", weight="bold")
    ax.text(9.45, 4.08, "outputs", fontsize=7.5, ha="center", va="center")
    _img_bg(img(fig, ax, 8.02, 3.0, 2.8, 0.62, pred_img, "viridis", 0, RMAX))
    ax.text(8.04, 3.66, "LiDAR-like range image", fontsize=6.2, ha="left", va="bottom")
    _img_bg(img(fig, ax, 8.02, 1.98, 2.8, 0.62, std_img, "turbo", 0, 1.0), "#1B2A5A")
    ax.text(8.04, 2.64, "sample spread = uncertainty", fontsize=6.2, ha="left", va="bottom")
    cloud(fig, ax, 8.05, 0.42, 1.3, 1.0, d["rng"][0], occ)
    ax.text(8.7, 0.36, "predicted 3-D points", fontsize=5.8, ha="center", va="top")
    cloud(fig, ax, 9.5, 0.42, 1.3, 1.0, d["gt_range"], d["label"] == 1)
    ax.text(10.15, 0.36, "LiDAR (reference)", fontsize=5.8, ha="center", va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_overview.pdf", dpi=300)
    fig.savefig(OUT / "fig_overview.png", dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- pipeline
def pipeline():
    _style()
    d, r0, r1, occ, pred_img, gt_img, std_img = _assets()
    fig = plt.figure(figsize=(5.5, 2.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 11), ax.set_ylim(0, 5.0), ax.axis("off")
    # radar branch (bottom, blue)
    panel(ax, 0.05, 0.05, 6.6, 2.0, "enc")
    ax.text(0.15, 1.85, "multi-range radar map encoding (0.50 M; once per frame)", fontsize=6.8, ha="left", va="center")
    cube(ax, 0.35, 0.62, 0.72, n=5)
    ax.text(0.78, 0.52, "radar cube $(P, PD)$\n2×128×32×128", fontsize=5.8, ha="center", va="top")
    fat_arrow(ax, (1.62, 0.85), (1.98, 0.85))
    for x0, txt in ((2.0, "3× Conv3D\npreserve 16 ranges"), (3.5, "learned range\ncollapse 16 → 1")):
        ax.add_patch(FancyBboxPatch((x0, 0.47), 1.2, 0.76, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#E6F4F6", ec="#5AA9B5", lw=1, zorder=3))
        ax.text(x0 + 0.6, 0.85, txt, fontsize=6.2, ha="center", va="center")
    fat_arrow(ax, (3.22, 0.85), (3.48, 0.85))
    fat_arrow(ax, (4.72, 0.85), (5.0, 0.85))
    for i, h in enumerate([0.42, 0.3, 0.2]):
        x = 5.1 + i * 0.36
        ax.add_patch(Polygon([(x, 0.85 - h), (x + 0.18, 0.85 - h + 0.08), (x + 0.18, 0.85 + h + 0.08), (x, 0.85 + h)],
                             closed=True, fc="#C9DCF2", ec="#5B87C5", lw=0.8, zorder=3))
    ax.text(5.45, 0.32, r"multi-scale elevation–azimuth maps $c_\ell$", fontsize=5.8, ha="center", va="top")
    # diffusion model (top, red)
    panel(ax, 0.05, 2.2, 6.6, 2.75, "model")
    ax.text(0.15, 4.75, r"tiny U-Net denoiser $f_\theta(z_t,t,c)$ (1.61 M): $x_0$-prediction, FiLM($t$)", fontsize=6.8, ha="left", va="center")
    cy = 3.55
    _img_bg(img(fig, ax, 0.25, cy - 0.3, 0.95, 0.6, d["zt"][0, 0], "gray"))
    ax.text(0.72, cy - 0.38, r"$z_T\sim\mathcal{N}(0,I)$", fontsize=6.0, ha="center", va="top")
    arrow(ax, (1.25, cy), (1.6, cy))
    enc_x = [1.9, 2.4, 2.9]
    for x, (h1, h2) in zip(enc_x, [(1.3, 1.0), (1.0, 0.78), (0.78, 0.58)]):
        trap(ax, x, cy, h1, h2, 0.34)
    ax.add_patch(FancyBboxPatch((3.25, cy - 0.28), 0.36, 0.56, boxstyle="round,pad=0,rounding_size=0.04", fc="#D9A6A6", ec=BLOCK_E, lw=0.9, zorder=3))
    ax.text(3.43, cy + 0.38, "attn", fontsize=5.6, ha="center")
    for x, (h1, h2) in zip([3.95, 4.45, 4.95], [(0.58, 0.78), (0.78, 1.0), (1.0, 1.3)]):
        trap(ax, x, cy, h1, h2, 0.34)
    # radar features: from the pyramid up to every encoder level (zero-init 1x1 conv, added)
    yb = 2.12
    ax.plot([5.55, 5.55], [1.4, yb], color="#3A6EA5", lw=0.9, ls="--", zorder=5)
    ax.plot([enc_x[0], 5.55], [yb, yb], color="#3A6EA5", lw=0.9, ls="--", zorder=5)
    for x, h in zip(enc_x, [1.15, 0.89, 0.68]):
        arrow(ax, (x, yb), (x, cy - h / 2 - 0.02), color="#3A6EA5", lw=0.9, ms=7)
        ax.text(x + 0.06, cy - h / 2 - 0.2, "⊕", fontsize=7.5, color="#3A6EA5", ha="left", va="center", zorder=7)
    ax.text(3.45, 2.42, "radar features added via zero-init 1×1 convs", fontsize=5.8, color="#3A6EA5", ha="left", va="center")
    arrow(ax, (5.2, cy), (5.5, cy))
    _img_bg(img(fig, ax, 5.55, cy - 0.3, 0.95, 0.6, d["z0"][0, 0], "gray"))
    ax.text(6.02, cy - 0.38, "$\\hat z_0$ (one call,\n$t$ = 999)", fontsize=5.8, ha="center", va="top")
    # outputs (right, green)
    panel(ax, 6.8, 0.05, 4.15, 4.9, "out")
    ax.text(8.875, 4.75, "frozen AE decoder → occupancy, range", fontsize=6.8, ha="center", va="center")
    arrow(ax, (6.55, cy + 0.35), (7.0, 4.05), connectionstyle="arc3,rad=-0.25")
    _img_bg(img(fig, ax, 7.0, 3.62, 3.8, 0.75, pred_img, "viridis", 0, RMAX))
    ax.text(7.02, 3.55, r"range image (LiDAR band, $\hat p\geq\tau^*$)", fontsize=5.9, ha="left", va="top")
    ax.text(8.9, 3.05, "repeat with K = 8 noise draws", fontsize=6.0, ha="center", va="center")
    ax.annotate("", xy=(8.9, 2.5), xytext=(8.9, 2.9), arrowprops=dict(arrowstyle="simple,head_width=0.8,head_length=0.6,tail_width=0.3",
                fc="#7CB342", ec="none"))
    ax.text(9.05, 2.7, "per-pixel std", fontsize=6.0, ha="left", va="center")
    _img_bg(img(fig, ax, 7.0, 1.68, 3.8, 0.75, std_img, "turbo", 0, 1.0), "#1B2A5A")
    ax.text(7.02, 1.61, "uncertainty map (ranks errors)", fontsize=5.9, ha="left", va="top")
    cloud(fig, ax, 7.1, 0.12, 1.6, 1.15, d["rng"][0], occ)
    ax.text(8.85, 0.68, "back-project\n→ 3-D points", fontsize=6.0, ha="left", va="center")
    fig.savefig(OUT / "fig_pipeline2.pdf", dpi=300)
    fig.savefig(OUT / "fig_pipeline2.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        build()
    overview()
    pipeline()
