"""Paper-width (NeurIPS text width 5.5 in) versions of the main-text figures for the 6-page course report.

No inference and no new numbers: every value is read from the frozen data files that the registered figures use
(figures/data/F27T_pareto.csv, F26T_tests.csv, F26T_per_sequence.csv, F26T_verdict.json) or, for the pipeline
schematic, from the same code-derived facts as F01. The frozen plotting scripts (F26/F27/F28, listed in
review/FINAL_TEST_FREEZE.json) are NOT modified; this script only re-draws their data at a legible size.

Outputs: report/figures/fig_pipeline.pdf, fig_pareto.pdf, fig_claimc.pdf (+ .png previews).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures"))
import style  # noqa: E402

DATA = ROOT / "figures/data"
OUT = ROOT / "report/figures"
W = 5.5  # NeurIPS \textwidth in inches
C = style.OKABE_ITO
FS = 7.5


def _rc():
    style.apply()
    plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": 6.8,
                         "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "font.family": "serif",
                         "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix"})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- pipeline (conceptual; facts as in F01)
def pipeline():
    _rc()
    fig, ax = plt.subplots(figsize=(W, 2.35))
    fs = 6.6
    boxes = {  # x, y, w, h, text, colour, dashed
        "radar": (0.0, 3.3, 2.35, 1.05, "Radar cube $(P,\\,P{\\cdot}D)$\n$2{\\times}128{\\times}32{\\times}128$", "grey", 0),
        "enc": (2.75, 3.3, 2.45, 1.05, "Conv3D encoder\n3 stages (16/32/64 ch)", "sky", 0),
        "col": (5.6, 3.3, 2.45, 1.05, "Learned range collapse\nConv3D $(16,1,1)$", "sky", 0),
        "feat": (8.45, 3.3, 2.5, 1.05, "Radar pyramid $c_\\ell$\n$16{\\times}64, 8{\\times}32, 4{\\times}16$", "sky", 0),
        "noise": (0.0, 1.65, 2.35, 1.05, "$z_T\\sim\\mathcal{N}(0,I)$\n$4{\\times}16{\\times}64$\n(Regression-S: $0$)", "grey", 0),
        "unet": (2.75, 1.65, 2.45, 1.05, "Tiny U-Net $f_\\theta(z_t,t,r)$\nwidth $w$, FiLM($t$),\nattention at $4{\\times}16$", "blue", 0),
        "x0": (5.6, 1.65, 1.55, 1.05, "$\\hat z_0$\none call\n$t{=}999$", "blue", 0),
        "dec": (7.55, 1.65, 1.75, 1.05, "Frozen AE\ndecoder\n$128{\\times}512$", "orange", 0),
        "post": (9.7, 1.65, 2.6, 1.05, "Band mask, $\\hat p\\geq\\tau^*$\n$\\rightarrow$ 3-D points", "green", 0),
        "gt": (0.0, 0.0, 2.35, 1.05, "LiDAR range image\n(hole-filled)", "grey", 0),
        "aeenc": (2.75, 0.0, 2.45, 1.05, "Frozen AE encoder\n$z_0$; $q(z_t\\,|\\,z_0)$, cosine", "orange", 0),
        "loss": (5.6, 0.0, 6.7, 1.05, "Loss: latent MSE (in-band rows) + BCE + Tversky on $V$\n"
                 "+ 5 Huber + 0.2 normal (OCCUPIED) + 0.1 trunc. Chamfer", "vermillion", 1),
    }
    for k, (x, y, w, h, t, col, dashed) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.1", fc=C[col] + "30",
                                    ec=C[col], lw=0.9, ls="--" if dashed else "-"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.15)

    def arr(p, q, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333", **kw))

    def right(k):
        x, y, w, h = boxes[k][:4]
        return (x + w, y + h / 2)

    def left(k):
        x, y, w, h = boxes[k][:4]
        return (x, y + h / 2)

    for a, b in [("radar", "enc"), ("enc", "col"), ("col", "feat"), ("noise", "unet"), ("unet", "x0"), ("x0", "dec"),
                 ("dec", "post"), ("gt", "aeenc")]:
        arr(right(a), left(b))
    xf, yf, wf, hf = boxes["feat"][:4]
    xu, yu, wu, hu = boxes["unet"][:4]
    arr((xf + wf * 0.35, yf), (xu + wu * 0.75, yu + hu), connectionstyle="arc3,rad=0.12")
    ax.text(7.35, 2.93, "zero-init $1{\\times}1$ conv per level", fontsize=fs - 0.4, style="italic", ha="center",
            va="center")
    xa, ya, wa, ha = boxes["aeenc"][:4]
    arr((xa + wa * 0.5, ya + ha), (xu + wu * 0.5, yu), ls="--")
    ax.text(xa + wa * 0.5 + 0.1, 1.33, "$z_t$ (train)", fontsize=fs - 0.4, style="italic", ha="left", va="center")
    xx, yx, wx, hx = boxes["x0"][:4]
    xl, yl, wl, hl = boxes["loss"][:4]
    arr((xx + wx / 2, yx), (xx + wx / 2, yl + hl), ls="--")
    xd, yd, wd, hd = boxes["dec"][:4]
    arr((xd + wd / 2, yd), (xd + wd / 2, yl + hl), ls="--")
    ax.text(12.35, 3.82, "solid:\ninference\ndashed:\ntraining", fontsize=fs - 0.6, ha="right", va="center")
    ax.set_xlim(-0.05, 12.35)
    ax.set_ylim(-0.08, 4.4)
    ax.axis("off")
    _save(fig, "fig_pipeline")


# ---------------------------------------------------------------- quality vs cost (F27T data)
def pareto():
    _rc()
    rows = list(csv.DictReader(open(DATA / "F27T_pareto.csv")))
    key = {"regs": "regression_s", "tiny_ddim1": "tiny_s", "tiny_ddim5": "tiny_s", "tinyl_ddim1": "tiny_l",
           "tinyl_ddim5": "tiny_l", "sd2": "sd2_radar_large"}
    short = {"regs": "Regression-S", "tiny_ddim1": "Tiny-S (1 step)", "tiny_ddim5": "Tiny-S (5 steps)",
             "tinyl_ddim1": "Tiny-L (1 step)", "tinyl_ddim5": "Tiny-L (5 steps)", "sd2": "SD2-Radar-Large"}
    off = {  # label offsets (points) per panel
        "lat": {"regs": (-4, -12), "tiny_ddim1": (5, 4), "tiny_ddim5": (6, 2), "tinyl_ddim1": (5, -9),
                "tinyl_ddim5": (5, 4), "sd2": (4, -11)},
        "gmac": {"regs": (-50, -11), "tiny_ddim1": (5, 4), "tiny_ddim5": (6, 2), "tinyl_ddim1": (5, -9),
                 "tinyl_ddim5": (5, 4), "sd2": (-40, -12)}}
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
    for ax, xk, pk, xl, pan in [(axs[0], "latency_b1_median_ms", "pareto_latency", "measured TPU latency, batch 1 (ms)", "lat"),
                                (axs[1], "GMAC_per_frame", "pareto_gmac", "calculated GMAC per frame", "gmac")]:
        for r in rows:
            _, col, mk, _ = style.MODEL_STYLE[key[r["model"]]]
            x, y = float(r[xk]), float(r["OR_CD_mean"])
            lo, hi = float(r["OR_CD_min"]), float(r["OR_CD_max"])
            filled = r[pk] == "True"
            if int(r["n_seeds"]) > 1:
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=col, lw=0.8, capsize=1.5, zorder=2)
            ax.plot(x, y, marker=mk, ms=5.5, color=col, mfc=col if filled else "white", mew=1.0, ls="none", zorder=3)
            ax.annotate(short[r["model"]], (x, y), xytext=off[pan][r["model"]], textcoords="offset points",
                        fontsize=6.3, color="#222222")
        ax.set_xscale("log")
        ax.set_xlabel(xl)
    axs[0].axvline(200, color="0.5", lw=0.7, ls=":")
    axs[0].text(185, 0.312, "200 ms\nradar period", fontsize=6, ha="right", va="center", color="0.35")
    axs[0].set_xlim(9, 260)
    axs[1].set_xlim(7, 160)
    axs[0].set_ylabel("test OR-Chamfer (m) $\\downarrow$")
    axs[0].set_ylim(0.279, 0.33)
    fig.tight_layout(w_pad=0.6)
    _save(fig, "fig_pareto")


# ---------------------------------------------------------------- Claim C (F26T data)
def claimc():
    _rc()
    tests = list(csv.DictReader(open(DATA / "F26T_tests.csv")))
    seq = list(csv.DictReader(open(DATA / "F26T_per_sequence.csv")))
    verdict = json.load(open(DATA / "F26T_verdict.json"))
    fig = plt.figure(figsize=(W, 1.95))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.35], wspace=0.55)
    panels = [("OR_CD", "tau_star_from_val512:heldout", "OR-Chamfer (m)"),
              ("OR_HD95", "tau_star_from_val512:heldout", "OR-HD95 (m)"),
              ("BR_MAE_d0.5", None, "boundary range MAE (m)")]
    scopes = ["seed 0", "seed 1", "seed 2", "pooled"]
    for i, (met, rule, lab) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        for j, sc in enumerate(scopes):
            r = [t for t in tests if t["metric"] == met and t["compared"] == "tinys_ddim1" and t["scope"] == sc
                 and (rule is None or t.get("rule") == rule)][0]
            d, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
            sig = lo > 0 or hi < 0
            col = C["blue"] if sig and hi < 0 else (C["vermillion"] if sig else "0.35")
            y = len(scopes) - 1 - j
            ax.plot([lo, hi], [y, y], color=col, lw=1.1)
            ax.plot(d, y, marker="D" if sc == "pooled" else "o", ms=4.2 if sc == "pooled" else 3.2, color=col)
        ax.axvline(0, color="0.4", lw=0.7, ls="--")
        ax.set_yticks(range(len(scopes)))
        ax.set_yticklabels(scopes[::-1] if i == 0 else [])
        ax.set_ylim(-0.6, len(scopes) - 0.4)
        ax.set_title(lab, fontsize=6.9, pad=3)
        ax.grid(axis="y", visible=False)
        ax.locator_params(axis="x", nbins=3)
        if i == 1:
            ax.set_xlabel("Tiny-S $-$ Regression-S (negative favours diffusion)", fontsize=6.8)
    ax = fig.add_subplot(gs[0, 3])
    rho = np.array([float(r["rho_mean"]) for r in seq])
    au = np.array([float(r["ause_ratio_mean"]) for r in seq])
    sd = np.array([int(r["seed"]) for r in seq])
    for s, mk in zip((0, 1, 2), ("o", "s", "^")):
        m = sd == s
        ax.plot(rho[m], au[m], marker=mk, ls="none", ms=3.0, color=C["blue"], mfc="white", mew=0.8,
                label=f"seed {s}")
    u = verdict["uncertainty"]
    ax.errorbar(u["rho"]["point"], u["ause_ratio"]["point"],
                xerr=[[u["rho"]["point"] - u["rho"]["lo"]], [u["rho"]["hi"] - u["rho"]["point"]]],
                yerr=[[u["ause_ratio"]["point"] - u["ause_ratio"]["lo"]], [u["ause_ratio"]["hi"] - u["ause_ratio"]["point"]]],
                marker="D", ms=4.5, color="k", lw=1.0, capsize=1.5, label="pooled (95% CI)")
    ax.axvline(0.3, color="0.4", lw=0.7, ls="--")
    ax.axhline(0.8, color="0.4", lw=0.7, ls="--")
    ax.text(0.305, 0.97, "criteria", fontsize=6, color="0.35", va="top")
    ax.set_xlim(0.0, 0.6)
    ax.set_ylim(0.2, 1.05)
    ax.set_xlabel("Spearman $\\rho$(spread, error) $\\uparrow$")
    ax.set_ylabel("AUSE / random $\\downarrow$")
    ax.set_title("uncertainty (per sequence $\\times$ seed)", fontsize=6.9, pad=3)
    ax.legend(loc="lower left", fontsize=5.8, handlelength=1.0, borderpad=0.3, labelspacing=0.2, frameon=False)
    _save(fig, "fig_claimc")


if __name__ == "__main__":
    pipeline()
    pareto()
    claimc()


# ---------------------------------------------------------------- qualitative (validation only; F29 frozen-eval outputs)
def qualitative():
    """Top-down point clouds on the first listed validation gallery frame of the first two scenes (rule fixed before
    results, as F29/F30): radar | LiDAR | Regression-S | Tiny-S (1 step) | SD2-Radar-Large. Black: in the LiDAR-observed
    region; orange: UNKNOWN (unverifiable). Data: figures/data/F29_validation_gallery.npz (+ radar from the val npz)."""
    _rc()
    d = np.load(DATA / "F29_validation_gallery.npz")
    frames = [str(f) for f in d["frames"]]
    r0, r1 = d["rows"]
    seen, idx = [], []
    for i, f in enumerate(frames):
        s = f.split("/")[0].split("_", 3)[3].rsplit("_run", 1)[0]
        if s not in seen:
            seen.append(s), idx.append(i)
    idx = idx[:2]
    AZ, EL, RM = 1.3669834137, 1.27362585068, 7.5896825790464
    el = (-EL + np.arange(128) / 127 * 2 * EL)[r0:r1]
    az = -AZ + np.arange(512) / 511 * 2 * AZ
    E, A = np.meshgrid(el, az, indexing="ij")
    ds = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
    cols = [("radar", "radar input"), ("gt", "LiDAR (GT)"), ("regs", "Regression-S"), ("tinys", "Tiny-S (ours)"), ("sd2", "SD2-Radar-Large")]
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(W, 0.62 * len(idx) + 0.22), squeeze=False)
    rb, ab = np.arange(129) / 128 * RM, -AZ + np.arange(129) / 128 * 2 * AZ
    Rg, Ag = np.meshgrid(rb, ab, indexing="ij")
    for row, i in enumerate(idx):
        seq, fid = frames[i].split("/")
        lab = d[f"gt_label_{i}"]
        for j, (k, name) in enumerate(cols):
            ax = axs[row, j]
            if k == "radar":
                bev = np.load(ds / seq / "range_image_pairs" / f"{fid}.npz")["radar_power"].astype(np.float32).max(axis=1)
                ax.pcolormesh(-Rg * np.sin(Ag), Rg * np.cos(Ag), bev, cmap="magma", shading="flat", rasterized=True, vmin=0, vmax=1)
            else:
                if k == "gt":
                    occ, rg = lab == 1, d[f"gt_range_{i}"]
                else:
                    occ, rg = (d[f"{k}_prob_{i}"] >= 0.70) & d["band"], d[f"{k}_range_{i}"]
                for sel, col in ((occ & (lab == 0), "#E08214"), (occ & (lab > 0), "k")):
                    r = rg[sel]
                    ax.scatter(-r * np.cos(E[sel]) * np.sin(A[sel]), r * np.cos(E[sel]) * np.cos(A[sel]), s=0.1, c=col, lw=0, rasterized=True)
                if k not in ("gt",):
                    v = float(d[f"{k}_orcd_{i}"])
                    ax.text(0.02, 0.98, f"OR-CD {v:.2f}", transform=ax.transAxes, fontsize=5.6, va="top")
            th = np.linspace(-AZ, AZ, 60)
            ax.plot(-RM * np.sin(th), RM * np.cos(th), color="0.6", lw=0.4)
            ax.set_xlim(-RM, RM), ax.set_ylim(-0.2, RM), ax.set_aspect("equal"), ax.axis("off")
            if row == 0:
                ax.set_title(name, fontsize=6.8, pad=2)
    fig.tight_layout(pad=0.1, w_pad=0.15, h_pad=0.1)
    _save(fig, "fig_qualitative")


if __name__ == "__main__" and "qualitative" in sys.argv:
    qualitative()
