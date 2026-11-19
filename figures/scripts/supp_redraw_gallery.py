"""Presentation-only redraw of the supplement galleries F30 (BEV sample grid) and F29/F29A (range-image gallery).

Same content as the frozen F30_sample_grid.py / F29_validation_gallery.py plot() (same frames, models, tau* = 0.70,
saved per-frame OR-CD values), drawn in the paper style (paper_style.py) at the final 5.5-in supplement width, with the point
colours, radar colormap and sector outline of the main-paper qualitative figure (paper_plots.qualitative).
Reads ONLY the frozen VALIDATION data files figures/data/F30_sample_grid.npz and F29_validation_gallery.npz (no
inference, no test data). Writes ONLY report/figures/supp_F30.*, supp_F29.*, supp_F29A.* (frozen figures/out,
scripts, data and manifests are untouched).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as P  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
W = P.SUPPWIDTH
RM = 7.5896825790464  # max range (m)
AZ = 1.3669834137  # +-78.3 deg
TAU = 0.70  # frozen tau*
OBS, UNK, SECTOR = "#2F4B7C", "#F0A35E", "#BBBBBB"  # as in the main-paper qualitative figure
BG = ["#FFFFFF", "#DCDCDC", "#A3A3A3"]  # observed / never observed / outside the static band
plt.colormaps.register(ListedColormap(plt.get_cmap("magma")(np.linspace(0.0, 0.86, 256)), name="magma_t"), force=True)
RCMAP = "magma_t"


def _scene(seq):
    return seq.split("_", 3)[3].rsplit("_run", 1)[0]


def _rowlabel(fr):
    seq, fid = fr.split("/")
    return f"{_scene(seq)}\n{seq.split('_')[-1].replace('run', 'run ')}, frame {int(fid)}"


def _note(ax, text, corner="br"):
    x, ha = (0.985, "right") if corner[1] == "r" else (0.015, "left")
    y, va = (0.03, "bottom") if corner[0] == "b" else (0.95, "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=6, color="#222222", zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.85})


# ------------------------------------------------------------------ F30: top-down point clouds (radar, GT, DDIM-1/5)
def _hv(x, y):  # top-down, forward = up: horizontal = -y (right +), vertical = x
    return -y, x


def _sector(ax):
    th = np.linspace(-AZ, AZ, 80)
    ax.plot(-RM * np.sin(th), RM * np.cos(th), color=SECTOR, lw=0.5, zorder=1)
    for s in (-1, 1):
        ax.plot([0, -s * RM * np.sin(AZ)], [0, RM * np.cos(AZ)], color=SECTOR, lw=0.5, zorder=1)


def f30():
    P.apply(7)
    d = np.load(DATA / "F30_sample_grid.npz")
    frames = [str(f) for f in d["frames"]]
    cols = [("radar", "Radar input (max over elevation)"), ("gt", "LiDAR ground truth"),
            ("ddim1", "Tiny-S, DDIM-1 (deployed)"), ("ddim5", "Tiny-S, DDIM-5")]
    n = len(frames)
    left, gap, vgap, top, bot = 0.9, 0.06, 0.1, 0.2, 0.22
    fw = W
    pw = (fw - left - 3 * gap) / 4  # panel width (in); height follows the sector aspect
    ph = pw * (RM + 0.2) / (2 * RM)
    fh = top + n * ph + (n - 1) * vgap + bot
    fig = plt.figure(figsize=(fw, fh))
    rb, ab = np.arange(129) / 128 * RM, -AZ + np.arange(129) / 128 * 2 * AZ
    R, A = np.meshgrid(rb, ab, indexing="ij")
    axes = []
    for i, fr in enumerate(frames):
        y0 = fh - top - (i + 1) * ph - i * vgap
        row = []
        for j, (k, name) in enumerate(cols):
            ax = fig.add_axes([(left + j * (pw + gap)) / fw, y0 / fh, pw / fw, ph / fh])
            if k == "radar":
                b = d[f"radar_bev_{i}"]
                ax.pcolormesh(*_hv(R * np.cos(A), R * np.sin(A)), b, cmap="magma", vmin=np.percentile(b, 40),
                              vmax=np.percentile(b, 99.7), shading="flat", rasterized=True)
            else:
                _sector(ax)
                if k == "gt":
                    p = d[f"gt_xy_{i}"]
                    ax.scatter(*_hv(p[:, 0], p[:, 1]), s=0.12, c=OBS, lw=0, rasterized=True, zorder=2)
                else:
                    pu, po = d[f"{k}_xy_unk_{i}"], d[f"{k}_xy_obs_{i}"]
                    ax.scatter(*_hv(pu[:, 0], pu[:, 1]), s=0.12, c=UNK, lw=0, rasterized=True, zorder=2)
                    ax.scatter(*_hv(po[:, 0], po[:, 1]), s=0.12, c=OBS, lw=0, rasterized=True, zorder=3)
                    _note(ax, f"OR-CD {float(d[f'{k}_orcd_{i}']):.2f} m", "br")
            ax.set_xlim(-RM, RM), ax.set_ylim(-0.2, RM), ax.set_aspect("equal"), ax.axis("off")
            if i == 0:
                ax.set_title(name, fontsize=7, pad=3)
            row.append(ax)
        axes.append(row)
        fig.text((left - 0.08) / fw, (y0 + ph / 2) / fh, _rowlabel(fr), ha="right", va="center", fontsize=6.5,
                 linespacing=1.25)
    # one scale reference: 2 m bar in the empty bottom-left corner of the last GT panel
    ax = axes[-1][1]
    ax.plot([-RM + 0.3, -RM + 2.3], [0.0, 0.0], color="#333333", lw=1.0, solid_capstyle="butt")
    ax.text(-RM + 2.55, 0.0, "2 m", ha="left", va="center", fontsize=6, color="#333333")
    h = [Line2D([], [], ls="none", marker="o", ms=3.2, color=OBS), Line2D([], [], ls="none", marker="o", ms=3.2, color=UNK),
         Line2D([], [], color=SECTOR, lw=0.8)]
    lg = P.legend_below(fig, h, ["LiDAR-observed direction (scored)", "never observed by the LiDAR (unverifiable)",
                                 "radar field of view (\u00b178.3\u00b0, 7.59 m)"], y=(bot - 0.04) / fh)
    lg.set_bbox_to_anchor(((left + (fw - left) / 2) / fw, (bot - 0.04) / fh), transform=fig.transFigure)
    P.save(fig, "supp_F30")


# ------------------------------------------------------------------ F29 / F29A: range-image strips
MODELS = [("regs", "Regression-S (s0)"), ("tinys", "Tiny-S DDIM-1 (s0)"), ("tinyl", "Tiny-L DDIM-1"),
          ("sd2", "SD2-Radar-Large")]


def _strip(ax, rng, occ, label, band):
    bg = np.where(band, np.where(label == 0, 1, 0), 2)
    ax.imshow(bg, cmap=ListedColormap(BG), vmin=0, vmax=2, origin="lower", aspect="auto", interpolation="nearest")
    ax.imshow(np.ma.masked_where(~occ, rng), cmap=RCMAP, vmin=0, vmax=RM, origin="lower", aspect="auto",
              interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True), s.set_linewidth(0.4), s.set_color("#555555")


def _gallery(d, idx, name):
    P.apply(7)
    frames = [str(f) for f in d["frames"]]
    band = d["band"]
    ncols = 2
    nblk = int(np.ceil(len(idx) / ncols))
    per = 1 + len(MODELS)
    left, right = 1.0, 0.02
    gap = 0.08  # between the two columns
    sh = 0.27  # strip height (in)
    sg = 0.035  # gap between strips
    title_h = 0.2  # frame header above each block
    bgap = 0.1  # extra gap between blocks
    sw = (W - left - right - gap) / ncols
    blk_h = title_h + per * sh + (per - 1) * sg
    fh = nblk * blk_h + (nblk - 1) * bgap + 0.56  # bottom 0.56 in: colour bar + background legend
    fig = plt.figure(figsize=(W, fh))
    for j, i in enumerate(idx):
        b, c = divmod(j, ncols)
        x0 = left + c * (sw + gap)
        ytop = fh - b * (blk_h + bgap) - title_h
        lab = d[f"gt_label_{i}"]
        seq, fid = frames[i].split("/")
        for r in range(per):
            y0 = ytop - (r + 1) * sh - r * sg
            ax = fig.add_axes([x0 / W, y0 / fh, sw / W, sh / fh])
            if r == 0:
                _strip(ax, d[f"gt_range_{i}"], lab == 1, lab, band)
                ax.set_title(f"{_scene(seq)}  ·  {seq.split('_')[-1].replace('run', 'run ')}, frame {int(fid)}",
                             fontsize=7, pad=2.5)
                rl = "LiDAR GT"
            else:
                key, rl = MODELS[r - 1]
                occ = (d[f"{key}_prob_{i}"] >= TAU) & band
                _strip(ax, d[f"{key}_range_{i}"], occ, lab, band)
                v = float(d[f"{key}_orcd_{i}"])
                if np.isfinite(v):
                    _note(ax, f"{v:.2f} m", "tr")
            if c == 0:
                fig.text((left - 0.07) / W, (y0 + sh / 2) / fh, rl, ha="right", va="center", fontsize=6.5)
    # colour bar (full strip width) + background legend, on one aligned bottom row
    cax = fig.add_axes([left / W, 0.3 / fh, (W - left - right) / W, 0.07 / fh])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=RCMAP, norm=plt.Normalize(0, RM)), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    fig.text((left - 0.07) / W, 0.335 / fh, "range (m)", ha="right", va="center", fontsize=6.5)
    h = [Patch(facecolor=BG[0], edgecolor="#555555", lw=0.4), Patch(facecolor=BG[1], edgecolor="#555555", lw=0.4),
         Patch(facecolor=BG[2], edgecolor="#555555", lw=0.4)]
    lg = fig.legend(h, ["LiDAR-observed (scored)", "never observed (not scored)", "outside the static LiDAR band"],
                    loc="upper center", ncol=3, frameon=False, handlelength=1.4, columnspacing=1.6, borderaxespad=0,
                    bbox_to_anchor=((left + (W - left - right) / 2) / W, 0.2 / fh), fontsize=6.5)
    fig.text((left - 0.07) / W, 0.13 / fh, "background", ha="right", va="center", fontsize=6.5)
    P.save(fig, name)


def f29():
    d = np.load(DATA / "F29_validation_gallery.npz")
    frames = [str(f) for f in d["frames"]]
    seen, first = set(), []
    for i, f in enumerate(frames):
        s = _scene(f.split("/")[0])
        if s not in seen:
            seen.add(s), first.append(i)
    _gallery(d, first, "supp_F29")
    _gallery(d, list(range(len(frames))), "supp_F29A")


if __name__ == "__main__":
    f30()
    f29()
    print("wrote report/figures/supp_F30, supp_F29, supp_F29A (.pdf/.png)")
