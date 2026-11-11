"""F23 — Why more DDIM steps do not help Tiny-S (x0-parameterised): bounded diagnostic from C3 (measured, validation).

Source: results/c3/tiny30000_ddim_diag/ (radar_ldm/scripts/ddim_diag.py on TPU v6e-1, final 30k checkpoint, EMA weights,
fixed 512-frame validation subset, same initial noise per frame for every configuration, tau 0.5, obsmask_v1 OR metrics).
Configurations: DDIM-1/2/5/10 with eta 0 (the sampler used everywhere else) and DDIM-5/10 with eta 1. Sampler unmodified.
x0 MSE caveat: ddim_diag.py averages the squared error over ALL 16 latent rows; training supervises only the 6 rows
inside the radar elevation band (rows 6-11, lat_w), so this MSE is NOT the training latent loss and is dominated by
unsupervised rows. It is reported as recorded; it cannot be split into in-band / out-of-band rows after the fact.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

SRC = common.ROOT / "results/c3/tiny30000_ddim_diag"
FIG = {"id": "F23", "slug": "ddim_step_diagnostic", "title": "DDIM step-count diagnostic for Tiny-S (x0 parameterisation)",
       "kind": "measured", "status": "final", "sources": ["results/c3/tiny30000_ddim_diag/per_frame_*.csv",
                                                          "results/c3/tiny30000_ddim_diag/diag_meta.json"]}
CFGS = ["ddim1", "ddim2", "ddim5", "ddim10", "ddim5_eta1", "ddim10_eta1"]
DATA_SUM = common.DATA / "F23_ddim_diag_summary.csv"
DATA_STEP = common.DATA / "F23_ddim_diag_x0_mse_by_step.csv"
METRICS = ["OR_CD", "OR_F", "OR_IoU", "range_MAE_m", "OR_HD95", "UPF"]


def _load(cfg):
    return list(csv.DictReader(open(SRC / f"per_frame_{cfg}.csv")))


def _boot(by_seq_vals, n=2000):
    """95 % CI of the frame mean, resampling whole validation sequences (seed 0)."""
    seqs = list(by_seq_vals)
    rng = np.random.default_rng(0)
    st = [np.concatenate([by_seq_vals[seqs[i]] for i in rng.choice(len(seqs), len(seqs))]).mean() for _ in range(n)]
    return float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def build():
    common.require(SRC / "diag_meta.json", *[SRC / f"per_frame_{c}.csv" for c in CFGS])
    meta = json.loads((SRC / "diag_meta.json").read_text())
    rows = {c: _load(c) for c in CFGS}
    key = lambda r: (r["sequence"], r["frame"])  # noqa: E731
    ref = {key(r): r for r in rows["ddim1"]}
    for c in CFGS:
        if {key(r) for r in rows[c]} != set(ref):
            raise RuntimeError(f"{c}: frame set differs from ddim1")
    out = []
    for c in CFGS:
        rr = rows[c]
        rec = {"config": c, "steps": meta["configs"][c]["steps"], "eta": meta["configs"][c]["eta"], "frames": len(rr),
               "model_step": meta["model_step"]}
        for m in METRICS:
            by, dby = {}, {}
            for r in rr:
                if r[m] in ("", "nan"):
                    continue
                by.setdefault(r["sequence"], []).append(float(r[m]))
                dby.setdefault(r["sequence"], []).append(float(r[m]) - float(ref[key(r)][m]))
            by = {k: np.array(v) for k, v in by.items()}
            dby = {k: np.array(v) for k, v in dby.items()}
            rec[m] = float(np.concatenate(list(by.values())).mean())
            rec[m + "_lo"], rec[m + "_hi"] = _boot(by)
            rec[m + "_diff_vs_ddim1"] = float(np.concatenate(list(dby.values())).mean())
            rec[m + "_diff_lo"], rec[m + "_diff_hi"] = _boot(dby) if c != "ddim1" else (0.0, 0.0)
        cols = [k for k in rr[0] if k.startswith("x0_mse_step")]
        rec["x0_mse_final_all_rows"] = float(np.mean([float(r[cols[-1]]) for r in rr]))
        out.append(rec)
    with open(DATA_SUM, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(DATA_STEP, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "eta", "step_index", "timestep", "x0_mse_all_rows_mean", "lo", "hi", "frames"])
        for c in CFGS:
            rr = rows[c]
            for j, t in enumerate(meta["configs"][c]["timesteps"]):
                col = f"x0_mse_step{j + 1}_t{t}"
                by = {}
                for r in rr:
                    by.setdefault(r["sequence"], []).append(float(r[col]))
                by = {k: np.array(v) for k, v in by.items()}
                lo, hi = _boot(by)
                w.writerow([c, meta["configs"][c]["eta"], j + 1, t, float(np.concatenate(list(by.values())).mean()), lo, hi, len(rr)])


def plot():
    common.require(DATA_SUM, DATA_STEP)
    S = list(csv.DictReader(open(DATA_SUM)))
    T = list(csv.DictReader(open(DATA_STEP)))
    C = style.OKABE_ITO
    sty = {"ddim1": (C["blue"], "o", "-"), "ddim2": (C["sky"], "s", "-"), "ddim5": (C["green"], "^", "-"),
           "ddim10": (C["orange"], "D", "-"), "ddim5_eta1": (C["green"], "^", "--"), "ddim10_eta1": (C["orange"], "D", "--")}
    name = lambda c: c.replace("ddim", "DDIM-").replace("_eta1", ", η 1") + ("" if "eta1" in c else ", η 0")  # noqa: E731
    fig, ax = plt.subplots(1, 3, figsize=(style.FULL_W, 2.3))
    for c in sty:
        rr = [r for r in T if r["config"] == c]
        t = [int(r["timestep"]) for r in rr]
        col, mk, ls = sty[c]
        ax[0].plot(t, [float(r["x0_mse_all_rows_mean"]) for r in rr], color=col, marker=mk, ls=ls, ms=3, lw=0.9, label=name(c))
    ax[0].invert_xaxis()
    ax[0].set(xlabel="timestep t of the sampler step", ylabel="x0 MSE, normalised latent\n(all 16 rows; 6 supervised)")
    for i, (m, yl) in enumerate((("OR_CD", "Δ OR-Chamfer vs DDIM-1 (m) ↓"), ("OR_F", "Δ OR-F@0.25 vs DDIM-1 ↑")), start=1):
        ax[i].axhline(0, color="grey", lw=0.6)
        for eta, ls, off in (("0.0", "-", 0.0), ("1.0", "--", 0.08)):
            rr = sorted([r for r in S if r["eta"] == eta], key=lambda r: int(r["steps"]))
            n = np.array([int(r["steps"]) for r in rr], float) * (1 + off)
            y = np.array([float(r[m + "_diff_vs_ddim1"]) for r in rr])
            lo = y - np.array([float(r[m + "_diff_lo"]) for r in rr])
            hi = np.array([float(r[m + "_diff_hi"]) for r in rr]) - y
            ax[i].errorbar(n, y, yerr=[lo, hi], color="black" if eta == "0.0" else C["grey"], ls=ls, marker="o" if eta == "0.0" else "s",
                           ms=3, lw=0.9, capsize=2, label=f"η {float(eta):g}" + (" (used elsewhere)" if eta == "0.0" else ""))
        ax[i].set_xscale("log")
        ax[i].set_xticks([1, 2, 5, 10])
        ax[i].set_xticklabels(["1", "2", "5", "10"])
        ax[i].minorticks_off()
        ax[i].set(xlabel="DDIM steps", ylabel=yl)
    ax[1].legend(frameon=False, fontsize=5.5, loc="upper left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=5.5, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    d = {r["config"]: r for r in S}
    man = common.export(fig, FIG, [DATA_SUM, DATA_STEP],
                        "VALIDATION diagnostic (not test), measured in C3 on TPU v6e-1: Tiny-S (x0 parameterisation, cosine "
                        "schedule, seed 0) at its final 30 000-step checkpoint, EMA weights, on the fixed 512-frame "
                        "validation subset; identical initial noise per frame for every configuration; occupancy threshold "
                        "0.5; observed-region metrics. Sampler unmodified (trailing timesteps; η 0 everywhere else in the "
                        "project). Left: mean squared error of the sampler's x0 prediction at each step against the "
                        "normalised AE-v1 latent of the ground truth. It is averaged over all 16 latent rows, of which "
                        "only the 6 inside the radar elevation band are supervised in training, so it is not the training "
                        "latent loss. Middle/right: final observed-region metrics vs number of steps "
                        f"(DDIM-1 OR-CD {float(d['ddim1']['OR_CD']):.4f} m, DDIM-10 {float(d['ddim10']['OR_CD']):.4f} m). "
                        "Whole-latent x0 MSE falls with more steps while the decoded geometry gets worse; stochastic "
                        "sampling (η 1) does not recover it. Error bars: 95 % CI of the mean paired difference from a "
                        "sequence-level bootstrap (8 sequences); absolute values with CIs are in F23_ddim_diag_summary.csv. "
                        "The DDIM-1 point in the left panel is hidden under the first point of the other lines (same "
                        "initial noise, same first step).")
    plt.close(fig)
    return man
