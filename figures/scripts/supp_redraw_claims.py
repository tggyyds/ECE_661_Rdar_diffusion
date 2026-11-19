"""Presentation-only redraw of the supplement's frozen TEST claim figures (S-F25T, S-F26T, S-F28T) in the paper style.

Reads ONLY the frozen, committed data files that the frozen plot() functions read in split=test mode:
  F25T_per_seed.csv, F25T_paired_diff.csv                          (F25_claim_c_seeds_validation.plot)
  F26T_tests.csv, F26T_per_sequence.csv, F26T_verdict.json, F26T_unc_frames.npz   (F26_claim_c_full_validation.plot)
  F28T_criterion_a.csv                                             (F28_criterion_a.plot)
Same quantities, CIs, thresholds and verdict text; only layout/typography differ. No test-split access, no build(),
no evaluation. Writes only report/figures/supp_F25T|F26T|F28T.pdf/.png; frozen scripts, figures/out and manifests are
untouched.
Run: $HOME/miniforge3/envs/lotus2/bin/python figures/scripts/supp_redraw_claims.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as P  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
C = P.C
W = P.SUPPWIDTH
POOL = "#2B2B2B"
SKY = "#7FA7D9"
RED = C["sd2"]
GREY = "#9A9A9A"
SCOPES = ["seed 0", "seed 1", "seed 2", "pooled"]
ROWLAB = {"seed 0": "seed 0", "seed 1": "seed 1", "seed 2": "seed 2", "pooled": "pooled"}


def fmt(v, _=None):
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "0", "") else s.replace("-", "−")


def forest(a, items, labels=True, xloc=3):
    """items: list of (scope, point, lo, hi) in SCOPES order; pooled = dark diamond, seeds = blue circles."""
    n = len(SCOPES)
    for sc, pt, lo, hi in items:
        y = n - 1 - SCOPES.index(sc)
        pooled = sc == "pooled"
        a.errorbar(pt, y, xerr=[[pt - lo], [hi - pt]], fmt="D" if pooled else "o", ms=3.4 if pooled else 3.0,
                   color=POOL if pooled else C["tiny_s"], capsize=1.6, lw=0.9, capthick=0.8, zorder=3)
    a.axhline(0.5, color="#D0D0D0", lw=0.5, zorder=1)  # separates pooled from seeds
    a.set_ylim(-0.6, n - 0.4)
    a.set_yticks(range(n))
    a.set_yticklabels([ROWLAB[s] for s in SCOPES[::-1]] if labels else [])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.grid(axis="y", visible=False)
    lo = min(i[2] for i in items)
    hi = max(i[3] for i in items)
    pad = 0.08 * (hi - lo)
    a.set_xlim(lo - pad, hi + pad)
    a.xaxis.set_major_locator(MaxNLocator(nbins=xloc, min_n_ticks=2 if xloc < 3 else 3))
    a.xaxis.set_major_formatter(FuncFormatter(fmt))


# ------------------------------------------------------------------ F28T: criterion A
def f28t():
    P.apply(7)
    T = list(csv.DictReader(open(DATA / "F28T_criterion_a.csv")))
    spec = [("OR-CD ratio Tiny-S DDIM-1 / SD2", "A1 (Chamfer)", "OR-Chamfer ratio, Tiny-S / SD2",
             [(1.15, "pass ≤ 1.15"), (1.30, "falsified > 1.30")]),
            ("OR-F difference Tiny-S DDIM-1 - SD2", "A1 (F-score)", "ΔOR-F@0.25, Tiny-S − SD2",
             [(-0.05, "pass ≥ −0.05")]),
            ("Chamfer improvement of Tiny-L DDIM-1 over Tiny-S DDIM-1 (1 - L/S)", "A3 (capacity)",
             "Chamfer gain, Tiny-L vs Tiny-S", [(0.10, "pass < 10 %"), (0.20, "trade-off > 20 %")])]
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.95))
    for j, (a, (q, title, xl, lines)) in enumerate(zip(axs, spec)):
        r = next(x for x in T if x["quantity"] == q and x["point"] != "")
        items = []
        for ps in [x for x in r["per_seed"].split("; ") if x]:
            lab, rest = ps.split(" ", 1)
            pt, ci = rest.split(" [")
            lo_, hi_ = ci.rstrip("]").split(", ")
            items.append((f"seed {lab[1:]}", float(pt), float(lo_), float(hi_)))
        items.append(("pooled", float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"])))
        forest(a, items, labels=(j == 0))
        lo = min(min(i[2] for i in items), min(x for x, _ in lines))
        hi = max(max(i[3] for i in items), max(x for x, _ in lines))
        pad = 0.12 * (hi - lo)
        a.set_xlim(lo - pad, hi + pad)
        a.set_ylim(-0.6, len(SCOPES) + 0.75)  # headroom for the threshold labels
        span = a.get_xlim()[1] - a.get_xlim()[0]
        for k, (x, lab) in enumerate(lines):
            a.axvline(x, color=RED if k == 0 else GREY, lw=0.7, ls="--", zorder=2)
            right = "\u2265" in lab  # label sits on the passing side of a pass line, outside of a fail line
            a.text(x + (0.015 if right else -0.015) * span, len(SCOPES) - 0.35 + 0.55 * k, lab, fontsize=6,
                   color=RED if k == 0 else C["muted"], ha="left" if right else "right", va="center")
        if q.startswith("Chamfer improvement"):
            a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f} %"))
        a.set_xlabel(xl)
        a.set_title(f"{title}: {r['verdict']}")
    fig.tight_layout(w_pad=1.2)
    fig.align_xlabels(axs)
    P.save(fig, "supp_F28T")


# ------------------------------------------------------------------ F25T: Claim C per seed, all metrics
METRICS = ["OR_CD", "OR_F", "OR_IoU", "OR_HD95", "range_MAE_m", "UPF"]
MLAB = {"OR_CD": "OR-Chamfer (m) ↓", "OR_F": "OR-F@0.25 ↑", "OR_IoU": "OR-IoU ↑",
        "OR_HD95": "OR-HD95 (m) ↓", "range_MAE_m": "range MAE (m) ↓", "UPF": "UPF ↓"}
F25COL = {"regs": C["regs"], "tiny_ddim1": C["tiny_s"], "tiny_ddim5": SKY}
F25LAB = {"regs": "Regression-S", "tiny_ddim1": "Tiny-S DDIM-1", "tiny_ddim5": "Tiny-S DDIM-5"}


def f25t():
    P.apply(7)
    S = list(csv.DictReader(open(DATA / "F25T_per_seed.csv")))
    D = list(csv.DictReader(open(DATA / "F25T_paired_diff.csv")))
    main_rule, fixed_rule = "tau_star_from_val512:heldout", "tau_0.5_fixed:heldout"
    fig = plt.figure(figsize=(W, 3.85))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.15, 1, 1], hspace=0.38, wspace=0.42,
                          left=0.095, right=0.995, top=0.95, bottom=0.135)
    axs = np.empty((3, 6), dtype=object)
    for j, k in enumerate(METRICS):
        a = axs[0, j] = fig.add_subplot(gs[0, j])
        for i, m in enumerate(F25LAB):
            v = [float(r[k]) for r in S if r["model"] == m and r["rule"] == main_rule]
            xs = i + np.linspace(-0.17, 0.17, len(v))
            a.scatter(xs, v, s=9, color=F25COL[m], zorder=3, linewidths=0)
            a.hlines(np.mean(v), i - 0.3, i + 0.3, color=F25COL[m], lw=1.3, zorder=2)
        a.set_xlim(-0.6, 2.6)
        a.set_xticks([])
        a.grid(axis="x", visible=False)
        a.yaxis.set_major_locator(MaxNLocator(nbins=3))
        a.set_title(MLAB[k])
        for row, rule in ((1, main_rule), (2, fixed_rule)):
            a = axs[row, j] = fig.add_subplot(gs[row, j], sharex=axs[1, j] if row == 2 else None)
            rr = [d for d in D if d["rule"] == rule and d["metric"] == k and d["compared"] == "tiny_ddim1"]
            forest(a, [(d["scope"], float(d["diff_cmp_minus_ref"]), float(d["ci_lo"]), float(d["ci_hi"])) for d in rr],
                   labels=(j == 0), xloc=2)
            a.axvline(0, color="#555555", lw=0.7, zorder=2)
            if row == 1:
                a.tick_params(axis="x", labelbottom=False)
    # symmetric-ish shared limits per column (rows 1 and 2 already share x); make sure 0 is inside
    for j in range(6):
        rr = [d for d in D if d["rule"] in (main_rule, fixed_rule) and d["metric"] == METRICS[j]
              and d["compared"] == "tiny_ddim1"]
        lo = min(0, min(float(d["ci_lo"]) for d in rr))
        hi = max(0, max(float(d["ci_hi"]) for d in rr))
        pad = 0.1 * (hi - lo)
        axs[1, j].set_xlim(lo - pad, hi + pad)
    axs[0, 0].set_ylabel("value per seed (dots)\nand seed mean (bar)")
    axs[1, 0].set_ylabel("Δ at frozen τ*")
    axs[2, 0].set_ylabel("Δ at fixed τ = 0.5")
    fig.align_ylabels(axs[:, 0])
    # one shared x label under the forest rows, centred on the axes block
    x0, x1 = axs[2, 0].get_position().x0, axs[2, 5].get_position().x1
    fig.text((x0 + x1) / 2, 0.062, "paired difference, Tiny-S DDIM-1 − Regression-S (metric units; "
             "< 0 favours Tiny-S for ↓ metrics, > 0 for ↑ metrics)", ha="center", va="center")
    h = [Line2D([], [], marker="o", ls="-", color=F25COL[m], ms=3.5, lw=1.3) for m in F25LAB]
    h += [Line2D([], [], marker="o", ls="none", color=C["tiny_s"], ms=3.2),
          Line2D([], [], marker="D", ls="none", color=POOL, ms=3.4)]
    fig.legend(h, list(F25LAB.values()) + ["per seed, 95 % CI", "pooled (3 seeds), 95 % CI"], loc="lower center",
               bbox_to_anchor=((x0 + x1) / 2, -0.005), bbox_transform=fig.transFigure, ncol=5, frameon=False,
               handlelength=1.6, columnspacing=1.3, fontsize=6.5)
    P.save(fig, "supp_F25T")


# ------------------------------------------------------------------ F26T: Claim C full (boundary + uncertainty)
def f26t():
    P.apply(7)
    T = list(csv.DictReader(open(DATA / "F26T_tests.csv")))
    V = json.loads((DATA / "F26T_verdict.json").read_text())
    Q = list(csv.DictReader(open(DATA / "F26T_per_sequence.csv")))
    U = np.load(DATA / "F26T_unc_frames.npz")
    primary = V["primary_rule"]
    items = [("OR_CD", primary, "OR-CD (τ*)"), ("OR_HD95", primary, "OR-HD95 (τ*)"),
             ("BR_MAE_d0.5", None, "BR-MAE, δ = 0.5 m"), ("BR_MAE_d0.25", None, "BR-MAE, δ = 0.25 m*"),
             ("BR_MAE_d1", None, "BR-MAE, δ = 1.0 m*")]
    fig = plt.figure(figsize=(W, 3.95))
    gtop = fig.add_gridspec(1, 5, left=0.075, right=0.995, top=0.94, bottom=0.66, wspace=0.38)
    gbot = fig.add_gridspec(1, 3, left=0.075, right=0.995, top=0.47, bottom=0.17, wspace=0.36)
    top = [fig.add_subplot(gtop[0, j]) for j in range(5)]
    for j, (a, (metric, rule, lab)) in enumerate(zip(top, items)):
        rr = [t for t in T if t["metric"] == metric and t["compared"] == "tinys_ddim1"
              and (rule is None or t.get("rule") == rule)]  # same filter as the frozen plot()
        forest(a, [(t["scope"], float(t["diff"]), float(t["lo"]), float(t["hi"])) for t in rr], labels=(j == 0))
        lo, hi = a.get_xlim()
        lo, hi = min(lo, -0.06 * (hi - lo)), max(hi, 0.06 * (hi - lo))
        a.axvspan(lo, 0, color="#EEF2F9", zorder=0, lw=0)
        a.set_xlim(lo, hi)
        a.axvline(0, color="#555555", lw=0.7, zorder=2)
        a.set_title(lab)
    x0, x1 = top[0].get_position().x0, top[-1].get_position().x1
    fig.text((x0 + x1) / 2, 0.575, "Tiny-S DDIM-1 − Regression-S (m); shaded: Tiny-S better;  "
             "* sensitivity threshold, not used for the claim", ha="center", va="center")

    bot = [fig.add_subplot(gbot[0, j]) for j in range(3)]
    seeds = V["seeds"]
    for a, (key, thr, xl) in zip(bot[:2], (("unc_rho", 0.3, "Spearman ρ(std, |error|) per frame"),
                                           ("unc_ause_ratio", 0.8, "AUSE / AUSE$_{random}$ per frame"))):
        v = np.concatenate([U[f"{key}_s{s}"] for s in seeds])
        v7 = np.concatenate([U[f"{key}_7_s{s}"] for s in seeds])
        bins = np.linspace(np.nanmin([v, v7]), np.nanmax([v, v7]), 40)
        a.hist(v[np.isfinite(v)], bins=bins, color=C["tiny_s"], alpha=0.75, lw=0)
        a.hist(v7[np.isfinite(v7)], bins=bins, histtype="step", color=POOL, lw=0.8)
        a.axvline(thr, color=RED, lw=0.8, ls="--")
        a.set_xlabel(xl)
        a.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    bot[0].set_ylabel("frames (3 seeds)")
    for b, t in zip(bot, ("rank correlation, per frame", "AUSE ratio, per frame", "per-sequence means")):
        b.set_title(t)
    a = bot[2]
    a.axvspan(0.3, 1.0, ymin=0, ymax=1, color="#EEF2F9", zorder=0, lw=0)
    for s in seeds:
        qq = [q for q in Q if int(q["seed"]) == s]
        a.scatter([float(q["rho_mean"]) for q in qq], [float(q["ause_ratio_mean"]) for q in qq], s=9,
                  color=C["tiny_s"], linewidths=0, zorder=3)
    a.axvline(0.3, color=RED, lw=0.7, ls="--")
    a.axhline(0.8, color=RED, lw=0.7, ls="--")
    xs = [float(q["rho_mean"]) for q in Q]
    ys = [float(q["ause_ratio_mean"]) for q in Q]
    a.set_xlim(min(0.27, min(xs) - 0.02), max(xs) + 0.02)
    a.set_ylim(min(ys) - 0.04, 0.85)
    a.text(a.get_xlim()[1] - 0.005, 0.81, "pass: \u03c1 \u2265 0.3 and ratio < 0.8", ha="right", va="bottom",
           fontsize=6, color=RED)
    a.set_xlabel("mean ρ per sequence")
    a.set_ylabel("mean AUSE ratio per sequence")
    for b in bot:
        b.xaxis.set_major_formatter(FuncFormatter(fmt))
    fig.align_xlabels(bot)
    fig.align_ylabels([top[0], bot[0]])
    h = [Patch(color=C["tiny_s"], alpha=0.75, lw=0), Patch(facecolor="none", edgecolor=POOL, lw=0.8),
         Line2D([], [], color=RED, ls="--", lw=0.8), Line2D([], [], marker="o", ls="none", color=C["tiny_s"], ms=3.2)]
    fig.legend(h, ["K = 8 draws (primary)", "7 non-deployed draws", "frozen criterion (ρ ≥ 0.3; AUSE ratio < 0.8)",
                   "one sequence × seed"], loc="lower center", bbox_to_anchor=((x0 + x1) / 2, 0.0),
               bbox_transform=fig.transFigure, ncol=4, frameon=False, handlelength=1.6, columnspacing=1.3, fontsize=6.5)
    P.save(fig, "supp_F26T")


if __name__ == "__main__":
    f28t()
    f25t()
    f26t()
    print("wrote report/figures/supp_F28T, supp_F25T, supp_F26T (.pdf/.png)")
