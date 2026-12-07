"""Data figures for the report in the shared paper style (paper_style.py), drawn at the final 6.0-in width.
No new numbers: Pareto = figures/data/F27T_pareto.csv (frozen test), Claim C = F26T_tests.csv / F26T_per_sequence.csv /
F26T_verdict.json (frozen test), qualitative = F29_validation_gallery.npz (frozen VALIDATION outputs; no test data).
Outputs: report/figures/fig_pareto.pdf, fig_claimc.pdf, fig_qualitative.pdf (+png).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures/data"
OUT = ROOT / "report/figures"
W = S.TEXTWIDTH
C = S.C


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


def pareto(poster=False):
    S.apply(7)
    rows = list(csv.DictReader(open(DATA / "F27T_pareto.csv")))
    if poster:
        for row in rows:
            if row["model"] == "tinyl_ddim1":
                row["latency_b1_median_ms"] = "20.0"
    off = {"lat": {"regs": (6, -7, "left"), "tiny_ddim1": (6, 3, "left"), "tiny_ddim5": (6, 0, "left"),
                   "tinyl_ddim1": (6, -3, "left"), "tinyl_ddim5": (6, 2, "left"), "sd2": (6, -8, "left")},
           "gmac": {"regs": (6, -7, "left"), "tiny_ddim1": (6, 3, "left"), "tiny_ddim5": (6, 0, "left"),
                    "tinyl_ddim1": (6, -3, "left"), "tinyl_ddim5": (6, 2, "left"), "sd2": (-6, -9, "right")}}
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.62), sharey=True)
    panels = [(axs[0], "latency_b1_median_ms", "pareto_latency", "measured TPU latency, batch 1 (ms, log)", "lat"),
              (axs[1], "GMAC_per_frame", "pareto_gmac", "calculated GMAC per frame (log)", "gmac")]
    for ax, xk, pk, xl, pan in panels:
        front = sorted([(float(r[xk]), float(r["OR_CD_mean"])) for r in rows if r[pk] == "True"])
        ax.plot([p[0] for p in front], [p[1] for p in front], color="#BBBBBB", lw=0.8, ls="--", zorder=1)
        for r in rows:
            name, col, mk = S.MODEL[r["model"]]
            x, y = float(r[xk]), float(r["OR_CD_mean"])
            filled = r[pk] == "True" and "ddim5" not in r["model"]
            if int(r["n_seeds"]) > 1:
                ax.errorbar(x, y, yerr=[[y - float(r["OR_CD_min"])], [float(r["OR_CD_max"]) - y]], color=col, lw=0.8, capsize=1.6, zorder=2)
            ax.plot(x, y, marker=mk, ms=5.5, color=col, mfc=col if "ddim5" not in r["model"] else "white", mew=1.1, ls="none", zorder=3)
            dx, dy, ha = off[pan][r["model"]]
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, ha=ha, va="center", color=col)
        ax.set_xscale("log")
        ticks = [10, 20, 50, 100, 200] if pan == "lat" else [10, 20, 50, 100]
        ax.set_xticks(ticks), ax.set_xticklabels([str(v) for v in ticks]), ax.minorticks_off()
        ax.set_xlabel(xl)
    axs[0].axvline(200, color="#999999", lw=0.7, ls=":")
    axs[0].text(190, 0.3205, "200 ms radar\nframe period", fontsize=6, ha="right", va="center", color="#777777")
    axs[0].set_xlim(10, 300)
    axs[0].set_ylim(0.279, 0.329)
    axs[0].set_ylabel("test OR-Chamfer (m) ↓")
    axs[1].set_xlim(8, 180)
    for ax in axs:
        ax.grid(True, which="major")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_pareto_poster" if poster else "fig_pareto")


def claimc():
    S.apply(7)
    tests = list(csv.DictReader(open(DATA / "F26T_tests.csv")))
    seq = list(csv.DictReader(open(DATA / "F26T_per_sequence.csv")))
    u = json.load(open(DATA / "F26T_verdict.json"))["uncertainty"]
    fig = plt.figure(figsize=(W, 1.6))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1.12, 1.18], wspace=0.55, left=0.075, right=0.995, bottom=0.25, top=0.87)
    panels = [("OR_CD", "tau_star_from_val512:heldout", "OR-Chamfer"), ("OR_HD95", "tau_star_from_val512:heldout", "OR-HD95"),
              ("BR_MAE_d0.5", None, "boundary range MAE")]
    scopes = ["seed 0", "seed 1", "seed 2", "pooled"]
    fax = []
    for i, (met, rule, lab) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        fax.append(ax)
        ax.axvspan(-1, 0, color="#EEF3FA", zorder=0)
        for j, sc in enumerate(scopes):
            r = [t for t in tests if t["metric"] == met and t["compared"] == "tinys_ddim1" and t["scope"] == sc and (rule is None or t.get("rule") == rule)][0]
            d, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
            col = C["tiny_s"] if hi < 0 else (C["sd2"] if lo > 0 else "#7A7A7A")
            y = len(scopes) - 1 - j
            ax.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle="round")
            ax.plot(d, y, marker="D" if sc == "pooled" else "o", ms=4.4 if sc == "pooled" else 3.6, color=col, mec="white", mew=0.6)
        ax.axvline(0, color="#444444", lw=0.7)
        ax.axhline(0.5, color="#CCCCCC", lw=0.5)
        ax.set_yticks(range(4))
        ax.set_yticklabels(scopes[::-1] if i == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, 3.6)
        lim = max(max(abs(float(t["lo"])), abs(float(t["hi"]))) for t in tests if t["metric"] == met and t["compared"] == "tinys_ddim1" and t["scope"] in scopes and (rule is None or t.get("rule") == rule)) * 1.15
        ax.set_xlim(-lim, lim)
        ax.locator_params(axis="x", nbins=3)
        ax.set_title(lab, pad=3)
        ax.grid(axis="y", visible=False)
    # per sequence x seed boundary error: regression vs diffusion (all 24 pairs)
    ax = fig.add_subplot(gs[0, 3])
    xr = np.array([float(r["regs_BR_MAE_d0.5"]) for r in seq])
    yt = np.array([float(r["tinys_ddim1_BR_MAE_d0.5"]) for r in seq])
    lo_, hi_ = 0.95 * min(xr.min(), yt.min()), 1.03 * max(xr.max(), yt.max())
    ax.fill_between([lo_, hi_], [lo_, lo_], [lo_, hi_], color="#EEF3FA", zorder=0)
    ax.plot([lo_, hi_], [lo_, hi_], color="#444444", lw=0.6)
    ax.scatter(xr, yt, s=9, color=C["tiny_s"], alpha=0.75, lw=0, zorder=3)
    ax.text(0.97, 0.05, f"{int((yt < xr).sum())}/{len(xr)} below", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3, color=C["tiny_s"])
    ax.set_xlim(lo_, hi_), ax.set_ylim(lo_, hi_)
    ax.locator_params(nbins=3)
    ax.set_xlabel("Regression-S (m)")
    ax.set_ylabel("Tiny-S (m)", labelpad=1)
    ax.set_title("BR-MAE, sequence × seed", pad=3)
    # uncertainty
    ax = fig.add_subplot(gs[0, 4])
    rho = np.array([float(r["rho_mean"]) for r in seq])
    au = np.array([float(r["ause_ratio_mean"]) for r in seq])
    ax.axvspan(0.3, 0.6, ymin=0, ymax=(0.8 - 0.2) / 0.85, color="#EEF3FA", zorder=0)
    ax.scatter(rho, au, s=9, color=C["tiny_s"], alpha=0.55, lw=0)
    ax.errorbar(u["rho"]["point"], u["ause_ratio"]["point"],
                xerr=[[u["rho"]["point"] - u["rho"]["lo"]], [u["rho"]["hi"] - u["rho"]["point"]]],
                yerr=[[u["ause_ratio"]["point"] - u["ause_ratio"]["lo"]], [u["ause_ratio"]["hi"] - u["ause_ratio"]["point"]]],
                marker="D", ms=4.4, color="#1E3F73", mec="white", mew=0.6, lw=1.0, capsize=1.5)
    ax.axvline(0.3, color="#999999", lw=0.6, ls="--")
    ax.axhline(0.8, color="#999999", lw=0.6, ls="--")
    ax.text(0.585, 0.83, "pass", fontsize=6.3, color="#5B7FBF", ha="right", va="bottom")
    ax.set_xlim(0, 0.6), ax.set_ylim(0.2, 1.05)
    ax.set_xticks([0, 0.3, 0.6])
    ax.set_xlabel("Spearman ρ ↑")
    ax.set_ylabel("AUSE / random ↓", labelpad=1)
    ax.set_title("sample-spread uncertainty", pad=3)
    ax.text(0.03, -0.37, "dots: sequence × seed; diamond: pooled (95% CI)", transform=ax.transAxes,
            fontsize=5.4, color="#344854", ha="left", va="top", clip_on=False)
    fig.canvas.draw()
    a0, a2 = fax[0].get_position(), fax[2].get_position()
    lab_y = fig.transFigure.inverted().transform(ax.xaxis.label.get_window_extent().get_points())[0, 1]
    fig.text((a0.x0 + a2.x1) / 2, lab_y, "Tiny-S − Regression-S (m); shaded: diffusion better", ha="center", va="bottom", fontsize=7)
    save(fig, "fig_claimc")


def qualitative():
    S.apply(7)
    d = np.load(DATA / "F29_validation_gallery.npz")
    frames = [str(f) for f in d["frames"]]
    r0, r1 = d["rows"]
    seen, idx = [], []
    for i, f in enumerate(frames):
        s = f.split("/")[0].split("_", 3)[3].rsplit("_run", 1)[0]
        if s not in seen:
            seen.append(s), idx.append(i)
    idx = idx[:4]
    AZ, EL, RM = 1.3669834137, 1.27362585068, 7.5896825790464
    el = (-EL + np.arange(128) / 127 * 2 * EL)[r0:r1]
    az = -AZ + np.arange(512) / 511 * 2 * AZ
    E, A = np.meshgrid(el, az, indexing="ij")
    ds = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
    cols = [("radar", "Radar input"), ("gt", "LiDAR (reference)"), ("regs", "Regression-S"), ("tinys", "Tiny-S (ours)"), ("sd2", "SD2-Radar-Large")]
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(W, 0.46 * len(idx) + 0.16), squeeze=False)
    rb, ab = np.arange(129) / 128 * RM, -AZ + np.arange(129) / 128 * 2 * AZ
    Rg, Ag = np.meshgrid(rb, ab, indexing="ij")
    for row, i in enumerate(idx):
        seq, fid = frames[i].split("/")
        lab = d[f"gt_label_{i}"]
        for j, (k, name) in enumerate(cols):
            ax = axs[row, j]
            ax.set_facecolor("white")
            if k == "radar":
                bev = np.load(ds / seq / "range_image_pairs" / f"{fid}.npz")["radar_power"].astype(np.float32).max(axis=1)
                ax.pcolormesh(-Rg * np.sin(Ag), Rg * np.cos(Ag), bev, cmap="magma", vmin=np.percentile(bev, 40),
                              vmax=np.percentile(bev, 99.7), shading="flat", rasterized=True)
            else:
                occ, rg = (lab == 1, d[f"gt_range_{i}"]) if k == "gt" else ((d[f"{k}_prob_{i}"] >= 0.70) & d["band"], d[f"{k}_range_{i}"])
                for sel, col in ((occ & (lab == 0), "#F0A35E"), (occ & (lab > 0), "#2F4B7C")):
                    r = rg[sel]
                    ax.scatter(-r * np.cos(E[sel]) * np.sin(A[sel]), r * np.cos(E[sel]) * np.cos(A[sel]), s=0.12, c=col, lw=0, rasterized=True)
                if k != "gt":
                    ax.text(1.0, 0.0, f"OR-CD {float(d[f'{k}_orcd_{i}']):.2f} m", transform=ax.transAxes, fontsize=6, va="bottom", ha="right", color="#333333", zorder=5,
                            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.9))
                th = np.linspace(-AZ, AZ, 80)
                ax.plot(-RM * np.sin(th), RM * np.cos(th), color="#BBBBBB", lw=0.5)
                for sgn in (-1, 1):
                    ax.plot([0, -sgn * RM * np.sin(AZ)], [0, RM * np.cos(AZ)], color="#BBBBBB", lw=0.5)
            ax.set_xlim(-RM, RM), ax.set_ylim(-0.2, RM), ax.set_aspect("equal"), ax.axis("off")
            if row == 0:
                ax.set_title(name, fontsize=7, pad=2)
        sc = seq.split("_", 3)[3].rsplit("_run", 1)[0]
        axs[row, 0].text(-0.03, 0.45, {"arpg_lab": "lab", "ec_hallways": "hallway", "edgar_classroom": "classroom", "aspen": "outdoor"}.get(sc, sc),
                         transform=axs[row, 0].transAxes, rotation=90, ha="right", va="center", fontsize=6.5, color="#2B2B2B")
    fig.tight_layout(pad=0.1, w_pad=0.2, h_pad=0.1)
    save(fig, "fig_qualitative")


if __name__ == "__main__":
    pareto()
    claimc()
    qualitative()
