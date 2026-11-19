"""Presentation-only redraw of supplement figures F02, F06, F09, F23 in the shared paper style (paper_style.py).

Reads ONLY the frozen data files that the frozen plot() functions use (figures/data/F02_*, F06_*, F09_*, F23_*);
same quantities and panels as F02_tiny_vs_large_arch.py, F06_ae_training.py, F09_tinys_learning_curve.py and
F23_ddim_step_diagnostic.py. Writes only report/figures/supp_F02|F06|F09|F23.pdf/.png. No frozen script, figure,
data file or manifest is touched; no result directory is read.
    python supp_redraw_train.py
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as P  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
C = P.C
W = P.SUPPWIDTH
PURPLE, SKY = "#8E6BB0", "#7FA7D9"
# one colour per loss term, shared by F06 and F09
TERM = {"loss": ("total", C["ink"]), "latent": ("latent", C["tiny_s"]), "bce": ("BCE", C["sd2"]),
        "tversky": ("Tversky", C["regs"]), "range_huber": ("range Huber", C["tiny_l"]), "normal": ("normal", PURPLE),
        "chamfer": ("Chamfer", SKY)}
KFMT = FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1000:g}k")


def group_legend(fig, axs, handles, labels, ncol, y, title=None):
    """Legend centred under the span of `axs` (top edge at figure-fraction y), left-aligned title."""
    x0 = min(a.get_position().x0 for a in axs)
    x1 = max(a.get_position().x1 for a in axs)
    lg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=((x0 + x1) / 2, y), ncol=ncol, frameon=False,
                    handlelength=1.8, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.0, title=title,
                    title_fontsize=6.5, fontsize=6.5)
    lg._legend_box.align = "left"
    return lg


def f02():
    P.apply(7)
    d = list(csv.DictReader(open(DATA / "F02_tiny_vs_large_arch.csv")))
    lab = {"tiny_s": "Tiny-S", "tiny_m": "Tiny-M", "tiny_l": "Tiny-L", "sd2_radar_large": "SD2-Radar-Large"}
    f = lambda r, k: 0.0 if r[k] in ("nan", "") else float(r[k])  # noqa: E731
    y = np.arange(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(0.9 * W, 1.55), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(left=0.15, right=0.98, top=0.88, bottom=0.30)
    parts = [("enc_params_M", "radar encoder", C["cfar"]), ("conditioner_params_M", "SD2 radar conditioner", PURPLE),
             ("denoiser_params_M", "denoiser", C["tiny_s"]), ("decoder_params_M", "AE decoder", C["regs"])]
    left = np.zeros(len(d))
    for col, _, c in parts:
        v = np.array([f(r, col) for r in d])
        ax[0].barh(y, v, left=np.maximum(left, 1e-9) if col != "enc_params_M" else None, height=0.62, color=c, lw=0)
        left += v
    for i, t in enumerate(left):
        ax[0].text(t * 1.12, i, f"{t:.1f} M" if t < 100 else f"{t:.0f} M", va="center", ha="left", fontsize=6.5)
    ax[0].set(xscale="log", xlim=(0.1, 1e4), yticks=y, yticklabels=[lab[r["model"]] for r in d], ylim=(len(d) - 0.5, -0.5))
    ax[0].set_title("parameters (M, log scale)")
    left = np.zeros(len(d))
    for col, c in (("enc_GMAC", C["cfar"]), ("denoiser_GMAC_per_step", C["tiny_s"]), ("decoder_GMAC", C["regs"])):
        v = np.array([f(r, col) for r in d])
        ax[1].barh(y, v, left=left, height=0.62, color=c, lw=0)
        left += v
    for i, (r, t) in enumerate(zip(d, left)):
        if r["model"] == "sd2_radar_large":  # SD2 encoder/decoder GMAC were not counted: label inside the bar
            ax[1].text(2.0, i, f"{t:.1f}  (denoiser only; enc./dec. not counted)", va="center",
                       ha="left", fontsize=6, color="white")
        else:
            ax[1].text(t + 1.2, i, f"{t:.1f}", va="center", ha="left", fontsize=6.5)
    ax[1].set(xlim=(0, 100))
    ax[1].set_title("GMAC per frame, 1 sampling step")
    for a in ax:
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    h = [Patch(color=c) for _, _, c in parts]
    group_legend(fig, ax, h, [p[1] for p in parts], ncol=4, y=0.16)
    P.save(fig, "supp_F02")


def f06():
    P.apply(7)
    tr = np.genfromtxt(DATA / "F06_ae_training_train.csv", delimiter=",", names=True)
    va = np.atleast_1d(np.genfromtxt(DATA / "F06_ae_training_val.csv", delimiter=",", names=True))
    fig, ax = plt.subplots(1, 3, figsize=(W, 1.75), gridspec_kw={"wspace": 0.38})
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.30)
    for k in ("loss", "bce", "tversky", "range_huber", "normal"):
        ax[0].plot(tr["step"], tr[k], color=TERM[k][1], lw=0.8, label=TERM[k][0])
    ax[0].set_yscale("log")
    ax[0].set_title("training loss per term (log)")
    ax[1].plot(va["step"], va["OR_IoU"], "o-", color=C["tiny_s"], ms=3, label="OR-IoU (on V)")
    ax[1].plot(va["step"], va["orig_protocol_IoU"], "s--", color=C["cfar"], ms=3, label="original-protocol IoU")
    ax[1].plot(va["step"], va["UPF_pred_in_unknown_frac"], "^:", color=PURPLE, ms=3, label="UPF")
    ax[1].set(ylim=(0, 1.12))
    for k, txt, dy, col in (("OR_IoU", "OR-IoU (on V)", -0.09, C["tiny_s"]),
                            ("UPF_pred_in_unknown_frac", "UPF", None, PURPLE),
                            ("orig_protocol_IoU", "original-protocol IoU", -0.09, C["cfar"])):
        if dy is None:  # UPF: label above the first point
            ax[1].text(va["step"][0], va[k][0] + 0.12, txt, ha="left", va="center", fontsize=6.5, color=col)
        else:
            ax[1].text(va["step"][-1], va[k][-1] + dy, txt, ha="right", va="center", fontsize=6.5, color=col)
    ax[1].set_title("validation: IoU and UPF (fraction)")
    ax[2].plot(va["step"], va["range_MAE_m_on_occupied"], "o-", color=C["sd2"], ms=3)
    ax[2].set_title("validation: range MAE on OCCUPIED (m)")
    for a in ax:
        a.set_xlim(-600, 20600)
        a.xaxis.set_major_locator(MultipleLocator(5000))
        a.xaxis.set_major_formatter(KFMT)
        a.set_xlabel("training step")
    fig.align_xlabels(ax)
    h0, l0 = ax[0].get_legend_handles_labels()
    group_legend(fig, ax, h0, l0, ncol=5, y=0.075, title=None)
    fig.legends[-1].set_title("training loss terms (left panel):", prop={"size": 6.5})
    fig.legends[-1]._legend_box.align = "left"
    P.save(fig, "supp_F06")


def f09():
    P.apply(7)
    tr = np.genfromtxt(DATA / "F09_tinys_learning_curve_train.csv", delimiter=",", names=True)
    va = np.genfromtxt(DATA / "F09_tinys_learning_curve_val.csv", delimiter=",", names=True, dtype=None, encoding=None)
    fig, ax = plt.subplots(1, 4, figsize=(W, 1.85), gridspec_kw={"wspace": 0.36})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.36)
    for k in ("loss", "latent", "bce", "tversky", "range_huber", "normal", "chamfer"):
        ax[0].plot(tr["step"], tr[k], color=TERM[k][1], lw=0.7, label=TERM[k][0])
    ax[0].set_yscale("log")
    ax[0].set_title("training loss per term (log)")
    cfg = {"ddim1": ("DDIM-1", C["tiny_s"], "o", "-"), "ddim5": ("DDIM-5", C["tiny_l"], "^", "-"),
           "ddim1_zero_radar": ("DDIM-1, zero radar", C["cfar"], "x", ":"),
           "ddim1_shuffle_radar": ("DDIM-1, shuffled radar", C["sd2"], "s", ":")}
    for a, (k, t) in zip(ax[1:], (("OR_CD", "OR-Chamfer (m, log)"), ("OR_F", "OR-F@0.25"), ("UPF", "UPF (in band)"))):
        for c, (name, col, mk, ls) in cfg.items():
            sel = va["config"] == c
            s = va["step"][sel]
            o = np.argsort(s)
            a.fill_between(s[o], va[k + "_seq_bootstrap_lo"][sel][o], va[k + "_seq_bootstrap_hi"][sel][o], color=col,
                           alpha=0.15, lw=0)
            a.plot(s[o], va[k + "_mean"][sel][o], color=col, marker=mk, ls=ls, ms=2.8, lw=0.9, label=name)
        a.set_title(t)
    ax[1].set_yscale("log")
    ax[1].set_yticks([0.2, 0.3, 0.5, 1, 2, 3])
    ax[1].set_yticklabels(["0.2", "0.3", "0.5", "1", "2", "3"])
    ax[1].minorticks_off()
    for a in ax:
        a.set_xlim(-1000, 31000)
        a.xaxis.set_major_locator(MultipleLocator(10000))
        a.xaxis.set_major_formatter(KFMT)
        a.set_xlabel("training step")
    fig.align_xlabels(ax)
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    group_legend(fig, ax[:2], h0, l0, ncol=4, y=0.13, title="training loss terms")
    group_legend(fig, ax[2:], h1, l1, ncol=2, y=0.13, title="validation configuration (shaded: 95 % CI)")
    P.save(fig, "supp_F09")


def f23():
    P.apply(7)
    S = list(csv.DictReader(open(DATA / "F23_ddim_diag_summary.csv")))
    T = list(csv.DictReader(open(DATA / "F23_ddim_diag_x0_mse_by_step.csv")))
    split = list(csv.DictReader(open(DATA / "F23_ddim_diag_inband_by_step.csv")))
    sty = {"ddim1": (C["tiny_s"], "o", "-"), "ddim2": (SKY, "s", "-"), "ddim5": (C["tiny_l"], "^", "-"),
           "ddim10": (C["regs"], "D", "-"), "ddim5_eta1": (C["tiny_l"], "^", "--"), "ddim10_eta1": (C["regs"], "D", "--")}
    name = lambda c: c.replace("ddim", "DDIM-").replace("_eta1", ", η 1") + ("" if "eta1" in c else ", η 0")  # noqa: E731
    fig, ax = plt.subplots(1, 4, figsize=(W, 1.9), gridspec_kw={"wspace": 0.42})
    fig.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.36)
    for c, (col, mk, ls) in sty.items():
        rr = [r for r in T if r["config"] == c]
        ax[0].plot([int(r["timestep"]) for r in rr], [float(r["x0_mse_all_rows_mean"]) for r in rr], color=col, marker=mk,
                   ls=ls, ms=2.8, lw=0.9, label=name(c))
        for part, lw, alpha, ms in (("inband", 0.9, 1.0, 2.6), ("outband", 0.6, 0.4, 1.6)):
            rr = [r for r in split if r["config"] == c and r["rows"] == part]
            ax[1].plot([int(r["timestep"]) for r in rr], [float(r["x0_mse_mean"]) for r in rr], color=col, marker=mk,
                       ls=ls, ms=ms, lw=lw, alpha=alpha)
    ax[0].set_title("x₀ MSE, all 16 rows (TPU)")
    ax[1].set_title("x₀ MSE by row group (CPU, log)")
    ax[1].set_yscale("log")
    ax[1].set_yticks([0.5, 0.7, 1, 1.5, 2])
    ax[1].set_yticklabels(["0.5", "0.7", "1", "1.5", "2"])
    ax[1].minorticks_off()
    ax[1].text(0.04, 0.66, "10 unsupervised\nrows (faint)", transform=ax[1].transAxes, ha="left", va="center",
               fontsize=6, color=C["muted"])
    ax[1].text(0.04, 0.42, "6 supervised\nrows (bold)", transform=ax[1].transAxes, ha="left", va="center", fontsize=6,
               color=C["ink"])
    for a in ax[:2]:
        a.set_xlim(1040, -40)
        a.set_xticks([1000, 750, 500, 250, 0])
        a.set_xlabel("sampler timestep t")
    for a, (m, t) in zip(ax[2:], (("OR_CD", "Δ OR-Chamfer (m) ↓"), ("OR_F", "Δ OR-F@0.25 ↑"))):
        a.axhline(0, color=C["muted"], lw=0.6)
        for eta, ls, off, col, mk in (("0.0", "-", 0.0, C["ink"], "o"), ("1.0", "--", 0.08, C["cfar"], "s")):
            rr = sorted([r for r in S if r["eta"] == eta], key=lambda r: int(r["steps"]))
            n = np.array([int(r["steps"]) for r in rr], float) * (1 + off)
            y = np.array([float(r[m + "_diff_vs_ddim1"]) for r in rr])
            lo = y - np.array([float(r[m + "_diff_lo"]) for r in rr])
            hi = np.array([float(r[m + "_diff_hi"]) for r in rr]) - y
            a.errorbar(n, y, yerr=[lo, hi], color=col, ls=ls, marker=mk, ms=2.8, lw=0.9, capsize=1.8, elinewidth=0.7,
                       label="η 0 (used elsewhere)" if eta == "0.0" else "η 1")
        a.set_xscale("log")
        a.set_xticks([1, 2, 5, 10])
        a.set_xticklabels(["1", "2", "5", "10"])
        a.minorticks_off()
        a.set_xlim(0.8, 13)
        a.set_xlabel("DDIM steps")
        a.set_title(t)
    fig.align_xlabels(ax)
    h0, l0 = ax[0].get_legend_handles_labels()
    h2, l2 = ax[2].get_legend_handles_labels()
    group_legend(fig, ax[:2], h0, l0, ncol=3, y=0.13, title="sampler configuration")
    group_legend(fig, ax[2:], h2, l2, ncol=2, y=0.13, title="change vs DDIM-1, 95 % sequence-bootstrap CI")
    P.save(fig, "supp_F23")


if __name__ == "__main__":
    for fn in (f02, f06, f09, f23):
        fn()
        print("wrote", fn.__name__)
