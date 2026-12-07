"""Overview (Fig. 1) and architecture (Fig. 2) for the report, drawn at the final print width (6.0 in) with real
VALIDATION thumbnails (first pre-listed gallery frame; frozen Tiny-S seed 0; data from paper_overview.npz built by
paper_overview.py build()). No test data. Output: report/figures/fig_overview.pdf, fig_pipeline2.pdf (+png).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures/data/paper_overview.npz"
OUT = ROOT / "report/figures"
DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
RMAX, AZ, EL = 7.5896825790464, 1.3669834137, 1.27362585068
C = S.C


class Canvas:
    """Figure whose data coordinates are inches; helpers place images / 3-D renders by inch boxes."""

    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w), self.ax.set_ylim(0, h), self.ax.axis("off")
        self.w, self.h = w, h

    def rect(self, x, y, w, h):
        return [x / self.w, y / self.h, w / self.w, h / self.h]

    def panel(self, x, y, w, h, fc, ec, label=None):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", fc=fc, ec=ec, lw=0.8, zorder=0))
        if label:
            self.ax.text(x + 0.06, y + 0.06, label, fontsize=7, ha="left", va="bottom", color=C["ink"], zorder=9)

    def text(self, x, y, s, size=7, **kw):
        kw.setdefault("ha", "center"), kw.setdefault("va", "center"), kw.setdefault("color", C["ink"])
        self.ax.text(x, y, s, fontsize=size, zorder=9, **kw)

    def title2(self, xc, y, bold, rest, size=7.0):
        """One centred line: bold `bold` + muted `rest` (same baseline)."""
        r = self.fig.canvas.get_renderer()
        t1 = self.ax.text(0, y, bold, fontsize=size, weight="bold", color=C["ink"], ha="left", va="center", zorder=9)
        t2 = self.ax.text(0, y, rest, fontsize=size - 0.5, color=C["muted"], ha="left", va="center", zorder=9)
        inv = self.ax.transData.inverted()
        w1 = np.ptp(inv.transform(t1.get_window_extent(r).get_points())[:, 0])
        w2 = np.ptp(inv.transform(t2.get_window_extent(r).get_points())[:, 0])
        x0 = xc - (w1 + w2) / 2
        t1.set_x(x0), t2.set_x(x0 + w1)

    def image(self, x, y, w, h, arr, cmap, vmin=None, vmax=None, bg=None, label=None, label_color="white"):
        a = self.fig.add_axes(self.rect(x, y, w, h))
        a.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower", interpolation="nearest")
        a.set_xticks([]), a.set_yticks([])
        if bg:
            a.set_facecolor(bg)
        for s in a.spines.values():
            s.set_visible(True), s.set_color("#777777"), s.set_linewidth(0.5)
        if label:
            a.text(0.02, 0.06, label, transform=a.transAxes, fontsize=6.5, color=label_color, ha="left", va="bottom",
                   bbox={"facecolor": "black" if label_color == "white" else "white", "alpha": 0.35, "pad": 1.2, "edgecolor": "none"})
        return a

    def cloud3d(self, x, y, w, h, pts, c, cmap, vmin, vmax, s=0.3, elev=18, azim=-165, zoom=1.3):
        a = self.fig.add_axes(self.rect(x, y, w, h), projection="3d")
        a.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=c, cmap=cmap, vmin=vmin, vmax=vmax, s=s, lw=0, depthshade=False, rasterized=True)
        a.view_init(elev=elev, azim=azim)
        a.set_box_aspect((1.0, 1.6, 0.5), zoom=zoom)
        a.set_axis_off()
        a.set_xlim(0, 7.6), a.set_ylim(-7.6, 7.6), a.set_zlim(-1.5, 2.0)
        a.patch.set_alpha(0)
        return a

    def fan(self, x, y, w, h, bev):
        a = self.fig.add_axes(self.rect(x, y, w, h))
        rb, ab = np.arange(129) / 128 * RMAX, -AZ + np.arange(129) / 128 * 2 * AZ
        R, Aa = np.meshgrid(rb, ab, indexing="ij")
        a.pcolormesh(-R * np.sin(Aa), R * np.cos(Aa), bev, cmap="magma", vmin=np.percentile(bev, 40),
                     vmax=np.percentile(bev, 99.7), shading="flat", rasterized=True)
        a.set_xlim(-RMAX, RMAX), a.set_ylim(-0.1, RMAX), a.set_aspect("equal"), a.axis("off")
        return a

    def oplus(self, x, y, r=0.045, color=None):
        from matplotlib.patches import Circle
        col = color or C["cond"]
        self.ax.add_patch(Circle((x, y), r, fc="white", ec=col, lw=0.8, zorder=9))
        self.ax.plot([x - r * 0.65, x + r * 0.65], [y, y], color=col, lw=0.8, zorder=10)
        self.ax.plot([x, x], [y - r * 0.65, y + r * 0.65], color=col, lw=0.8, zorder=10)

    def arrow(self, p, q, color=None, lw=0.9, ms=7, ls="-", **kw):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color or C["ink"],
                                          linestyle=ls, zorder=8, **kw))

    def fat(self, p, q, color=None):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="simple,head_width=1.0,head_length=0.8,tail_width=0.42",
                                          mutation_scale=11, color=color or "#BDBDBD", lw=0, zorder=2))

    def plate(self, cx, cy, h1, h2, w=0.075):
        self.ax.add_patch(Polygon([(cx - w / 2, cy - h1 / 2), (cx + w / 2, cy - h2 / 2), (cx + w / 2, cy + h2 / 2), (cx - w / 2, cy + h1 / 2)],
                                  closed=True, fc=C["net"], ec=C["net_e"], lw=0.7, zorder=4))

    def grid_prism(self, x, y, w, h, d, nx, ny, fc="#EAF0FA", ec="#5B7FBF"):
        dx, dy = d, d * 0.55
        for poly, col in (([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc),
                          ([(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)], "#DCE6F6"),
                          ([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)], "#CBD9F0")):
            self.ax.add_patch(Polygon(poly, closed=True, fc=col, ec=ec, lw=0.6, zorder=4))
        nd = 3
        for i in range(1, nx):
            t = x + i * w / nx
            self.ax.plot([t, t], [y, y + h], color=ec, lw=0.3, zorder=5)
            self.ax.plot([t, t + dx], [y + h, y + h + dy], color=ec, lw=0.3, zorder=5)
        for j in range(1, ny):
            t = y + j * h / ny
            self.ax.plot([x, x + w], [t, t], color=ec, lw=0.3, zorder=5)
            self.ax.plot([x + w, x + w + dx], [t, t + dy], color=ec, lw=0.3, zorder=5)
        for k in range(1, nd):
            f = k / nd
            self.ax.plot([x + f * dx, x + w + f * dx], [y + h + f * dy, y + h + f * dy], color=ec, lw=0.3, zorder=5)
            self.ax.plot([x + w + f * dx, x + w + f * dx], [y + f * dy, y + h + f * dy], color=ec, lw=0.3, zorder=5)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT / f"{name}.pdf")
        self.fig.savefig(OUT / f"{name}.png", dpi=250)
        plt.close(self.fig)


def assets():
    d = np.load(DATA)
    fr = str(d["frame"])
    seq, fid = fr.split("/")
    z = np.load(DS / seq / "range_image_pairs" / f"{fid}.npz")
    pw = z["radar_power"].astype(np.float32)  # [R, E, A]
    r = np.arange(128) * RMAX / 128
    e = -EL + (np.arange(32) + 0.5) / 32 * 2 * EL
    a = -AZ + (np.arange(128) + 0.5) / 128 * 2 * AZ
    R, E, A = np.meshgrid(r, e, a, indexing="ij")
    m = (R > 0.6) & (np.abs(E) < np.radians(40))
    thr = np.quantile(pw[m], 0.985)
    sel = m & (pw >= thr)
    radar_pts = np.stack([R[sel] * np.cos(E[sel]) * np.cos(A[sel]), R[sel] * np.cos(E[sel]) * np.sin(A[sel]), R[sel] * np.sin(E[sel])], 1)
    radar_c = pw[sel]
    r0, r1 = d["rows"]
    band, lab = d["band"], d["label"]
    prob, rng = d["prob"][0], d["rng"][0]
    occ = (prob >= 0.70) & band
    std = d["rng"].std(0)
    H, W = rng.shape
    el = -EL + np.arange(H) / (H - 1) * 2 * EL
    az = -AZ + np.arange(W) / (W - 1) * 2 * AZ
    EE, AA = np.meshgrid(el, az, indexing="ij")

    def pts(rr, mask):
        q = rr[mask]
        return np.stack([q * np.cos(EE[mask]) * np.cos(AA[mask]), q * np.cos(EE[mask]) * np.sin(AA[mask]), q * np.sin(EE[mask])], 1)
    # crop the band to the rows that contain any prediction / GT, keep the full azimuth
    rows = np.where((occ | (lab == 1)).any(1))[0]
    a0, a1 = rows.min(), rows.max() + 1
    bev = pw.max(axis=1)
    return {"radar_bev": bev, "radar_pts": radar_pts, "radar_c": radar_c, "zt": d["zt"][0, 0], "z0": d["z0"][0, 0],
            "pred_img": np.where(occ, rng, np.nan)[a0:a1], "gt_img": np.where(lab == 1, d["gt_range"], np.nan)[a0:a1],
            "std_img": np.where(occ, std, np.nan)[a0:a1], "pred_pts": pts(rng, occ), "gt_pts": pts(d["gt_range"], lab == 1),
            "frame": fr}


def _imgs(A):
    rng = np.where(np.isnan(A["pred_img"]), RMAX, A["pred_img"])  # empty pixel = no return within 7.59 m (far)
    gt = np.where(np.isnan(A["gt_img"]), RMAX, A["gt_img"])
    std = np.nan_to_num(A["std_img"], nan=0.0)
    return rng, gt, std, float(np.nanpercentile(A["std_img"], 98))


def overview():
    S.apply(7)
    A = assets()
    rng, gt, std, smax = _imgs(A)
    cv = Canvas(S.TEXTWIDTH, 2.25)
    # (a) input
    cv.panel(0.03, 0.03, 1.5, 2.19, C["p_in"], C["p_in_e"], "(a)")
    cv.text(0.78, 2.05, "mmWave radar frame", 7.5)
    cv.fan(0.08, 0.9, 1.4, 1.0, A["radar_bev"])
    cv.text(0.78, 0.82, "power + Doppler cube\n128 range × 32 elev. × 128 azim.", 6.2, color=C["muted"], va="top")
    cv.text(0.78, 0.3, "robust to smoke and dark,\nbut coarse and cluttered", 6.2, color="#8A5A2B", style="italic")
    cv.fat((1.55, 1.15), (1.73, 1.15))
    # (b) method
    cv.panel(1.75, 0.03, 2.38, 2.19, C["p_mid"], C["p_mid_e"], "(b)")
    cv.text(2.94, 2.05, "Lightweight latent diffusion (3.3 M)", 7.5)
    cv.ax.add_patch(FancyBboxPatch((2.42, 1.66), 1.04, 0.2, boxstyle="round,pad=0.01,rounding_size=0.05", fc="white", ec=C["cond"], lw=0.7, zorder=4))
    cv.text(2.94, 1.76, "Conv3D radar encoder", 6.3, color=C["cond"])
    cy = 1.12
    cv.image(1.86, cy - 0.17, 0.34, 0.34, A["zt"][:, :16], "gray")
    cv.text(2.03, cy - 0.24, r"noise $z_T$", 6.3, va="top")
    cv.arrow((2.22, cy), (2.34, cy), lw=0.8, ms=6)
    for x, (h1, h2) in zip([2.43, 2.55, 2.69, 2.8], [(0.62, 0.52), (0.52, 0.44), (0.42, 0.34), (0.34, 0.28)]):
        cv.plate(x, cy, h1, h2)
    cv.ax.add_patch(Rectangle((2.9, cy - 0.11), 0.08, 0.22, fc="#B7AEE0", ec=C["net_e"], lw=0.7, zorder=4))
    for x, (h1, h2) in zip([3.08, 3.19, 3.33, 3.45], [(0.28, 0.34), (0.34, 0.42), (0.44, 0.52), (0.52, 0.62)]):
        cv.plate(x, cy, h1, h2)
    for x0, x1 in ((2.8, 3.08), (2.55, 3.33)):
        cv.ax.plot([x0 + 0.04, x1 - 0.04], [cy, cy], color=C["net_e"], lw=0.6, zorder=3)
    cv.arrow((2.94, 1.65), (2.94, cy + 0.13), color=C["cond"], ls=(0, (2, 1.5)), lw=0.8, ms=6)
    cv.text(2.99, 1.47, "zero-init conditioning", 5.9, color=C["cond"], ha="left")
    cv.arrow((3.52, cy), (3.64, cy), lw=0.8, ms=6)
    cv.image(3.66, cy - 0.17, 0.34, 0.34, A["z0"][:, :16], "gray")
    cv.text(3.83, cy - 0.24, r"latent $\hat z_0$", 6.3, va="top")
    cv.text(2.94, 0.68, "tiny U-Net, one DDIM step", 6.5)
    # one-step strip
    cv.image(2.0, 0.16, 0.44, 0.34, A["zt"], "gray")
    cv.arrow((2.47, 0.33), (2.57, 0.33), color=C["muted"], lw=0.7, ms=5)
    cv.image(2.6, 0.16, 0.44, 0.34, A["z0"], "gray")
    cv.arrow((3.07, 0.33), (3.17, 0.33), color=C["muted"], lw=0.7, ms=5)
    cv.image(3.2, 0.16, 0.84, 0.34, rng, "magma", 0, RMAX)
    cv.fat((4.15, 1.15), (4.33, 1.15))
    # (c) outputs
    cv.panel(4.35, 0.03, 1.62, 2.19, C["p_out"], C["p_out_e"], "(c)")
    cv.text(5.16, 2.05, "Decoded outputs", 7.5)
    cv.image(4.43, 1.4, 1.46, 0.5, rng, "magma", 0, RMAX, label="Range image")
    cv.image(4.43, 0.84, 1.46, 0.5, std, "turbo", 0, smax, label="Uncertainty")
    pts = A["pred_pts"]
    cv.cloud3d(4.36, 0.02, 1.6, 0.82, pts, np.linalg.norm(pts, axis=1), "viridis", 0, 7, s=0.3, zoom=1.7)
    cv.text(5.9, 0.13, "3-D points", 6.5, ha="right")
    cv.save("fig_overview")


def teaser():
    """Fig. 1 (dense teaser): one-line pipeline + real results for the first pre-listed VALIDATION frame of each of the
    four scenes (same rule as supp. Fig. F30): radar input, Tiny-S seed-0 DDIM-1 (frozen) 3-D points, LiDAR reference.
    Data: figures/data/F29_validation_gallery.npz (frozen validation outputs) + the validation radar cubes. No test data."""
    S.apply(7)
    d = np.load(ROOT / "figures/data/F29_validation_gallery.npz")
    frames = [str(f) for f in d["frames"]]
    seen, idx = [], []
    for i, f in enumerate(frames):
        sc = f.split("/")[0].split("_", 3)[3].rsplit("_run", 1)[0]
        if sc not in seen:
            seen.append(sc), idx.append(i)
    scene_name = {"arpg_lab": "lab", "ec_hallways": "hallway", "edgar_classroom": "classroom", "aspen": "outdoor"}
    r0, r1 = d["rows"]
    el = (-EL + np.arange(128) / 127 * 2 * EL)[r0:r1]
    az = -AZ + np.arange(512) / 511 * 2 * AZ
    E, A = np.meshgrid(el, az, indexing="ij")

    def xyz(rg, m):
        r = rg[m]
        return np.stack([r * np.cos(E[m]) * np.cos(A[m]), r * np.cos(E[m]) * np.sin(A[m]), r * np.sin(E[m])], 1)

    W, H = S.TEXTWIDTH, 1.76
    cv = Canvas(W, H)
    # ---- pipeline band ----
    yb, hb = H - 0.36, 0.33
    boxes = [("radar cube", "2×128×32×128", C["p_in"], C["p_in_e"], 0.95),
             ("Multi-range encoding", "16 ranges → learned map", C["p_mid"], C["p_mid_e"], 1.30),
             ("tiny U-Net, 1 DDIM step", r"$z_T \rightarrow \hat z_0$, 1.61 M", C["p_red"], C["p_red_e"], 1.25),
             ("frozen AE decoder", "latent → range image", C["p_out"], C["p_out_e"], 1.08),
             ("3-D points", "+ spread over 8 draws", C["p_out"], C["p_out_e"], 1.0)]
    gap = (W - 0.02 - sum(b[4] for b in boxes)) / (len(boxes) - 1)
    x = 0.01
    for k, (t1, t2, fc, ec, w) in enumerate(boxes):
        cv.ax.add_patch(FancyBboxPatch((x, yb), w, hb, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.7, zorder=3))
        cv.text(x + w / 2, yb + hb * 0.66, t1, 7, weight="bold")
        cv.text(x + w / 2, yb + hb * 0.27, t2, 6.3, color=C["muted"])
        if k < len(boxes) - 1:
            cv.arrow((x + w + 0.025, yb + hb / 2), (x + w + gap - 0.025, yb + hb / 2), color=C["arrow"], lw=0.9, ms=7)
        x += w + gap
    cv.text(W / 2, yb - 0.11, "3.3 M parameters in total  ·  14.9 ms per frame on one TPU v6e chip  ·  281× fewer parameters "
            "than the SD2-initialised reference", 6.5, color=C["ink"])
    # ---- results: 2 rows × 2 scenes × (radar | ours | LiDAR) ----
    lab_w, sgap, pgap = 0.16, 0.1, 0.03
    pw = (W - 2 * lab_w - sgap - 4 * pgap) / 6
    ph = pw * 0.52
    top = yb - 0.25
    heads = ["radar input", "ours (1 step)", "LiDAR reference"]
    for n, i in enumerate(idx[:4]):
        rr, cc = divmod(n, 2)
        x0 = cc * (lab_w + 3 * pw + 2 * pgap + sgap) + lab_w
        y0 = top - 0.12 - (rr + 1) * ph - rr * 0.05
        seq, fid = frames[i].split("/")
        sc = seq.split("_", 3)[3].rsplit("_run", 1)[0]
        cv.text(x0 - 0.05, y0 + ph / 2, scene_name.get(sc, sc), 6.5, rotation=90, color=C["ink"])
        bev = np.load(DS / seq / "range_image_pairs" / f"{fid}.npz")["radar_power"].astype(np.float32).max(axis=1)
        cv.fan(x0, y0, pw, ph, bev)
        lab = d[f"gt_label_{i}"]
        occ = (d[f"tinys_prob_{i}"] >= 0.70) & d["band"]
        for j, (pts, m) in enumerate(((d[f"tinys_range_{i}"], occ), (d[f"gt_range_{i}"], lab == 1))):
            q = xyz(pts, m)
            q = q[np.argsort(q[:, 0])[::-1]]  # far first, near points drawn on top
            a = cv.fig.add_axes(cv.rect(x0 + (j + 1) * (pw + pgap), y0, pw, ph))
            # oblique view from behind and above the sensor: lateral -> x, forward*0.62 + height*0.85 -> y
            a.scatter(-q[:, 1], 0.62 * q[:, 0] + 0.85 * q[:, 2], c=q[:, 2], cmap="viridis", vmin=-1.2, vmax=1.6, s=0.25, lw=0,
                      rasterized=True)
            th = np.linspace(-AZ, AZ, 60)
            a.plot(-RMAX * np.sin(th), 0.62 * RMAX * np.cos(th) - 0.85 * 0.35, color="#CCCCCC", lw=0.4, zorder=0)
            a.set_xlim(-RMAX, RMAX), a.set_ylim(-1.3, -1.3 + 2 * RMAX * ph / pw), a.axis("off")
        if rr == 0:
            for j, h in enumerate(heads):
                cv.text(x0 + j * (pw + pgap) + pw / 2, top - 0.06, h, 6.8)
    cv.save("fig_overview")


def pipeline():
    S.apply(7)
    A = assets()
    rng, gt, std, smax = _imgs(A)
    cv = Canvas(S.TEXTWIDTH, 2.4)
    # top-left: input
    cv.panel(0.03, 1.26, 1.22, 1.11, C["p_in"], C["p_in_e"])
    cv.text(0.64, 2.25, "Radar input", 7.0, weight="bold")
    cv.fan(0.1, 1.42, 1.08, 0.72, A["radar_bev"])
    cv.text(0.64, 1.34, "2×128×32×128 cube", 6.3, color=C["muted"])
    # bottom-left: radar encoder (blue)
    cv.panel(0.03, 0.03, 3.85, 1.16, C["p_mid"], C["p_mid_e"])
    cv.title2(1.955, 1.04, "Multi-range radar map encoding", "   0.50 M · once per frame")
    cv.grid_prism(0.16, 0.32, 0.28, 0.32, 0.10, 4, 4)
    cv.text(0.34, 0.14, "radar cube", 6.0, color=C["muted"])
    cv.arrow((0.59, 0.49), (0.72, 0.49), color="#54748F", lw=1.1, ms=7)
    cv.ax.add_patch(FancyBboxPatch((0.76, 0.32), 0.46, 0.34, boxstyle="round,pad=0.01,rounding_size=0.045", fc="white", ec="#7193AF", lw=0.8))
    cv.text(0.99, 0.49, "3×\nConv3D", 6.3)
    cv.arrow((1.25, 0.49), (1.38, 0.49), color="#54748F", lw=1.1, ms=7)
    for i, col in enumerate(["#DAE7F3", "#B8D0E5", "#90B4D3", "#6795BF"]):
        cv.ax.add_patch(Rectangle((1.43 + i * 0.055, 0.31 + i * 0.02), 0.24, 0.36, fc=col, ec="white", lw=0.7, zorder=4+i))
    cv.text(1.65, 0.14, "16 range slices", 6.0, color=C["ink"], weight="bold")
    cv.arrow((1.88, 0.49), (2.01, 0.49), color="#54748F", lw=1.1, ms=7)
    cv.ax.add_patch(FancyBboxPatch((2.05, 0.32), 0.68, 0.34, boxstyle="round,pad=0.01,rounding_size=0.045", fc="white", ec="#7193AF", lw=0.8))
    cv.text(2.39, 0.49, "learned range\naggregation", 6.1)
    cv.arrow((2.77, 0.49), (2.91, 0.49), color="#54748F", lw=1.1, ms=7)
    for i, (w, h) in enumerate([(0.11, 0.43), (0.09, 0.32), (0.07, 0.23)]):
        cv.grid_prism(3.00 + i * 0.22, 0.49 - h / 2, w, h, 0.05, 1, 4)
    cv.text(3.25, 0.14, "multi-scale EA maps", 6.0, color=C["muted"])
    cv.arrow((0.5, 1.3), (0.5, 0.84), color=C["arrow"], lw=0.9, ms=7)
    # top-middle: denoiser (red)
    cv.panel(1.33, 1.26, 2.55, 1.11, C["p_red"], C["p_red_e"])
    cv.title2(2.6, 2.25, "Tiny U-Net denoiser", "   1.61 M · FiLM time embedding")
    cy = 1.78
    cv.image(1.42, cy - 0.16, 0.32, 0.32, A["zt"][:, :16], "gray")
    cv.text(1.58, cy - 0.23, r"$z_T$", 6.5, va="top")
    xs = [2.0, 2.13, 2.3, 2.43]
    for x, (h1, h2) in zip(xs, [(0.6, 0.5), (0.5, 0.42), (0.4, 0.33), (0.33, 0.26)]):
        cv.plate(x, cy, h1, h2, w=0.09)
    cv.ax.add_patch(Rectangle((2.56, cy - 0.1), 0.1, 0.2, fc="#B7AEE0", ec=C["net_e"], lw=0.7, zorder=4))
    cv.text(2.61, cy + 0.19, "attn", 6.3, color=C["net_e"])
    for x, (h1, h2) in zip([2.79, 2.92, 3.09, 3.22], [(0.26, 0.33), (0.33, 0.4), (0.42, 0.5), (0.5, 0.6)]):
        cv.plate(x, cy, h1, h2, w=0.09)
    for x0, x1 in ((2.43, 2.79), (2.13, 3.09)):
        cv.ax.plot([x0 + 0.05, x1 - 0.05], [cy, cy], color=C["net_e"], lw=0.6, zorder=3)
    cv.arrow((1.77, cy), (1.92, cy), lw=0.8, ms=6)
    cv.arrow((3.29, cy), (3.43, cy), lw=0.8, ms=6)
    cv.image(3.46, cy - 0.16, 0.32, 0.32, A["z0"][:, :16], "gray")
    cv.text(3.62, cy - 0.23, r"$\hat z_0$", 6.5, va="top")
    # radar injection
    yb = 1.34
    cv.ax.plot([3.34, 3.34], [0.83, yb], color=C["cond"], lw=0.8, ls=(0, (2, 1.5)), zorder=6)
    cv.ax.plot([2.0, 3.34], [yb, yb], color=C["cond"], lw=0.8, ls=(0, (2, 1.5)), zorder=6)
    for x, h in ((2.0, 0.55), (2.3, 0.37), (2.61, 0.2)):
        cv.arrow((x, yb + 0.05), (x, cy - h / 2 - 0.02), color=C["cond"], lw=0.8, ms=6)
        cv.oplus(x, yb)
    cv.text(3.4, 1.0, "zero-init\n1×1 conv", 6.3, color=C["cond"], ha="left")
    # right: outputs (green)
    cv.panel(3.96, 0.03, 2.01, 2.34, C["p_out"], C["p_out_e"])
    cv.title2(4.96, 2.25, "Frozen AE decoder", "   → outputs")
    cv.arrow((3.8, 1.97), (4.05, 1.95), connectionstyle="arc3,rad=-0.3", lw=0.9)
    cv.image(4.05, 1.58, 1.83, 0.52, rng, "magma", 0, RMAX, label=r"range image, $\hat p$ ≥ τ*")
    cv.text(4.96, 1.43, "K = 8 noise draws", 6.3)
    cv.fat((4.96, 1.35), (4.96, 1.2), color="#7CB342")
    cv.text(5.06, 1.27, "std. dev.", 6.3, ha="left")
    cv.image(4.05, 0.67, 1.83, 0.52, std, "turbo", 0, smax, label="uncertainty map")
    pts = A["pred_pts"]
    cv.cloud3d(3.97, 0.02, 1.45, 0.66, pts, np.linalg.norm(pts, axis=1), "viridis", 0, 7, s=0.2, zoom=1.7)
    cv.text(5.42, 0.34, "back-project\n→ 3-D points", 6.3, ha="left", multialignment="left")
    cv.save("fig_pipeline2")




def labels():
    """Observed-region labels on the Fig. 1 validation frame: full 128x512 range-image grid (left: LiDAR band inside
    the radar field of view) with OCCUPIED / FREE / UNKNOWN / outside-band. Poster + optional paper figure."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    S.apply(7)
    d = np.load(DATA)
    lab, band = d["label"].astype(int), d["band"]
    img = np.where(band, lab, 3)  # 0 UNKNOWN, 1 OCCUPIED, 2 FREE, 3 outside the static LiDAR band
    cols = ["#E4E1DA", "#D9534F", "#5BA05B", "#5E5E5E"]
    names = ["UNKNOWN (never measured)", "OCCUPIED (return < 7.59 m)", "FREE (return beyond 7.59 m)", "outside the LiDAR's vertical FOV"]
    frac = [np.mean(img == k) for k in range(4)]
    fig = plt.figure(figsize=(S.TEXTWIDTH, 1.55))
    ax = fig.add_axes([0.075, 0.2, 0.53, 0.68])
    ax.imshow(img, cmap=ListedColormap(cols), vmin=-0.5, vmax=3.5, aspect="auto", origin="lower", interpolation="nearest")
    ax.set_xticks([0, 255.5, 511]), ax.set_xticklabels(["−78°", "0°", "+78°"])
    ax.set_yticks([0, 63.5, 127]), ax.set_yticklabels(["−73°", "0°", "+73°"])
    ax.tick_params(length=2, labelsize=6.2, pad=1.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True), s.set_color("#888888"), s.set_linewidth(0.5)
    ax.set_xlabel("azimuth", fontsize=6.5, labelpad=1), ax.set_ylabel("elevation", fontsize=6.5, labelpad=1)
    ax.set_title("LiDAR target on the radar's 128 × 512 grid (validation frame)", fontsize=7, pad=3)
    lg = fig.add_axes([0.63, 0.12, 0.36, 0.8])
    lg.axis("off")
    order = [1, 2, 0, 3]
    lg.legend(handles=[Patch(fc=cols[k], ec="#888888", lw=0.4, label=f"{names[k]}  {100 * frac[k]:.0f} %") for k in order],
              loc="upper left", fontsize=6.5, frameon=False, handlelength=1.4, handleheight=1.1, borderaxespad=0.2)
    lg.text(0.03, 0.47, "Supervised and scored: OCCUPIED and FREE only.\nUNKNOWN pixels are neither trained on\nnor counted as errors.",
            fontsize=6.5, va="top", color=C["ink"])
    fig.savefig(OUT / "fig_labels.pdf")
    fig.savefig(OUT / "fig_labels.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    teaser()
    pipeline()
    labels()
