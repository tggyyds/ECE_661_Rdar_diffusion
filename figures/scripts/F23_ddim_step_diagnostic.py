"""F23 — Why more DDIM steps do not help Tiny-S (x0-parameterised): bounded diagnostic from C3 (measured, validation).

Source: results/c3/tiny30000_ddim_diag/ (radar_ldm/scripts/ddim_diag.py on TPU v6e-1, final 30k checkpoint, EMA weights,
fixed 512-frame validation subset, same initial noise per frame for every configuration, tau 0.5, obsmask_v1 OR metrics).
Configurations: DDIM-1/2/5/10 with eta 0 (the sampler used everywhere else) and DDIM-5/10 with eta 1. Sampler unmodified.
x0 MSE caveat: ddim_diag.py averages the squared error over ALL 16 latent rows; training supervises only the 6 rows
inside the radar elevation band (rows 6-11, lat_w), so this MSE is NOT the training latent loss and is dominated by
unsupervised rows. It is reported as recorded.
CPU follow-up (2026-11-11, approved "CPU only"): results/c3_cpu/tiny30000_ddim_diag_rowsplit/ re-runs the same script with
--row_split on the same checkpoint (sha-verified), frames, noise and configurations on CPU and records the x0 MSE over the
6 supervised rows (in-band, exactly train_ldm's lat_w) and over the other 10 rows. The TPU results are not modified; a
CPU-vs-TPU consistency table (F23_cpu_tpu_consistency.csv) shows how closely the CPU re-run reproduces them.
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
CPU = common.ROOT / "results/c3_cpu/tiny30000_ddim_diag_rowsplit"
DATA_SPLIT = common.DATA / "F23_ddim_diag_inband_by_step.csv"
DATA_CONS = common.DATA / "F23_cpu_tpu_consistency.csv"
DATA_INB = common.DATA / "F23_inband_paired_vs_ddim1.csv"
FIG = {"id": "F23", "slug": "ddim_step_diagnostic", "title": "DDIM step-count diagnostic for Tiny-S (x0 parameterisation)",
       "kind": "measured", "status": "final", "sources": ["results/c3/tiny30000_ddim_diag/per_frame_*.csv",
                                                          "results/c3/tiny30000_ddim_diag/diag_meta.json",
                                                          "results/c3_cpu/tiny30000_ddim_diag_rowsplit/*"]}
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
    _build_tpu()
    if CPU.exists():
        build_split()


def _build_tpu():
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


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def build_split():
    """CPU row-split re-run: in-band / out-of-band x0 MSE per step, paired change vs DDIM-1, CPU-vs-TPU consistency."""
    common.require(CPU / "diag_meta.json", *[CPU / f"per_frame_{c}.csv" for c in CFGS])
    meta = json.loads((CPU / "diag_meta.json").read_text())
    if meta.get("latent_rows_in_band") != [6, 7, 8, 9, 10, 11]:
        raise RuntimeError(f"unexpected in-band rows {meta.get('latent_rows_in_band')}")
    cpu = {c: list(csv.DictReader(open(CPU / f"per_frame_{c}.csv"))) for c in CFGS}
    tpu = {c: _load(c) for c in CFGS}
    key = lambda r: (r["sequence"], r["frame"])  # noqa: E731
    with open(DATA_SPLIT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "eta", "step_index", "timestep", "rows", "x0_mse_mean", "lo", "hi", "frames", "device"])
        for c in CFGS:
            for j, t in enumerate(meta["configs"][c]["timesteps"]):
                for part in ("inband", "outband"):
                    col = f"x0_mse_{part}_step{j + 1}_t{t}"
                    by = {}
                    for r in cpu[c]:
                        by.setdefault(r["sequence"], []).append(float(r[col]))
                    by = {k: np.array(v) for k, v in by.items()}
                    lo, hi = _boot(by)
                    w.writerow([c, meta["configs"][c]["eta"], j + 1, t, part, float(np.concatenate(list(by.values())).mean()),
                                lo, hi, len(cpu[c]), "cpu"])
    ref = {key(r): r for r in cpu["ddim1"]}
    fin = lambda r, part: float(r[[k for k in r if k.startswith(f"x0_mse_{part}_step")][-1]])  # noqa: E731
    with open(DATA_INB, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "inband_final_mean", "diff_vs_ddim1", "diff_lo", "diff_hi", "frac_frames_inband_worse",
                    "spearman_frame_dInband_vs_dORCD", "frames", "device"])
        for c in CFGS:
            d, dcd, by = [], [], {}
            for r in cpu[c]:
                a = ref[key(r)]
                dv = fin(r, "inband") - fin(a, "inband")
                d.append(dv)
                dcd.append(float(r["OR_CD"]) - float(a["OR_CD"]))
                by.setdefault(r["sequence"], []).append(dv)
            by = {k: np.array(v) for k, v in by.items()}
            lo, hi = _boot(by) if c != "ddim1" else (0.0, 0.0)
            rho = _spearman(np.array(d), np.array(dcd)) if c != "ddim1" else float("nan")
            w.writerow([c, float(np.mean([fin(r, "inband") for r in cpu[c]])), float(np.mean(d)), lo, hi,
                        float(np.mean(np.array(d) > 0)), rho, len(d), "cpu"])
    with open(DATA_CONS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "eta", "frames_matched", "max_abs_diff_x0_mse_all_rows_final", "mean_diff_OR_CD_cpu_minus_tpu",
                    "max_abs_diff_OR_CD", "mean_diff_OR_F_cpu_minus_tpu", "note"])
        for c in CFGS:
            tp = {key(r): r for r in tpu[c]}
            if set(tp) != {key(r) for r in cpu[c]}:
                raise RuntimeError(f"{c}: CPU and TPU frame sets differ")
            fc = [k for k in cpu[c][0] if k.startswith("x0_mse_step")][-1]
            dm = [abs(float(r[fc]) - float(tp[key(r)][fc])) for r in cpu[c]]
            dcd = [float(r["OR_CD"]) - float(tp[key(r)]["OR_CD"]) for r in cpu[c]]
            df = [float(r["OR_F"]) - float(tp[key(r)]["OR_F"]) for r in cpu[c]]
            eta = meta["configs"][c]["eta"]
            w.writerow([c, eta, len(dm), max(dm), float(np.mean(dcd)), float(np.max(np.abs(dcd))), float(np.mean(df)),
                        "eta 1: extra per-step noise comes from different device RNG streams (CPU vs XLA)" if eta else
                        "deterministic sampler; differences are float arithmetic (CPU vs TPU)"])


def plot():
    common.require(DATA_SUM, DATA_STEP)
    S = list(csv.DictReader(open(DATA_SUM)))
    T = list(csv.DictReader(open(DATA_STEP)))
    C = style.OKABE_ITO
    sty = {"ddim1": (C["blue"], "o", "-"), "ddim2": (C["sky"], "s", "-"), "ddim5": (C["green"], "^", "-"),
           "ddim10": (C["orange"], "D", "-"), "ddim5_eta1": (C["green"], "^", "--"), "ddim10_eta1": (C["orange"], "D", "--")}
    name = lambda c: c.replace("ddim", "DDIM-").replace("_eta1", ", η 1") + ("" if "eta1" in c else ", η 0")  # noqa: E731
    split = list(csv.DictReader(open(DATA_SPLIT))) if DATA_SPLIT.exists() else []
    fig, ax = plt.subplots(1, 4 if split else 3, figsize=(style.FULL_W, 2.3))
    for c in sty:
        rr = [r for r in T if r["config"] == c]
        t = [int(r["timestep"]) for r in rr]
        col, mk, ls = sty[c]
        ax[0].plot(t, [float(r["x0_mse_all_rows_mean"]) for r in rr], color=col, marker=mk, ls=ls, ms=3, lw=0.9, label=name(c))
    ax[0].invert_xaxis()
    ax[0].set(xlabel="sampler timestep t", ylabel="x0 MSE, normalised latent")
    ax[0].set_title("all 16 rows (TPU)", fontsize=6.5)
    off0 = 1
    if split:
        for c in sty:
            col, mk, ls = sty[c]
            for part, lw, alpha in (("inband", 0.9, 1.0), ("outband", 0.6, 0.45)):
                rr = [r for r in split if r["config"] == c and r["rows"] == part]
                ax[1].plot([int(r["timestep"]) for r in rr], [float(r["x0_mse_mean"]) for r in rr], color=col, marker=mk, ls=ls,
                           ms=2.5 if part == "inband" else 1.5, lw=lw, alpha=alpha)
        ax[1].invert_xaxis()
        ax[1].set_yscale("log")
        ax[1].set_yticks([0.5, 0.7, 1, 1.5, 2])
        ax[1].set_yticklabels(["0.5", "0.7", "1", "1.5", "2"])
        ax[1].minorticks_off()
        ax[1].set(xlabel="sampler timestep t", ylabel="x0 MSE (log)")
        ax[1].set_title("rows 6-11 bold, others faint (CPU)", fontsize=6.5)
        off0 = 2
    for i, (m, yl) in enumerate((("OR_CD", "Δ OR-Chamfer vs DDIM-1 (m) ↓"), ("OR_F", "Δ OR-F@0.25 vs DDIM-1 ↑")), start=off0):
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
        ax[i].set_xlabel("DDIM steps")
        ax[i].set_ylabel(yl, fontsize=6.5)
    ax[off0].legend(frameon=False, fontsize=5.5, loc="upper left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=5.5, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    d = {r["config"]: r for r in S}
    inb = {r["config"]: r for r in csv.DictReader(open(DATA_INB))} if split else {}
    man = common.export(fig, FIG, [DATA_SUM, DATA_STEP] + ([DATA_SPLIT, DATA_INB, DATA_CONS] if split else []),
                        "VALIDATION diagnostic (not test), measured in C3 on TPU v6e-1: Tiny-S (x0 parameterisation, cosine "
                        "schedule, seed 0) at its final 30 000-step checkpoint, EMA weights, on the fixed 512-frame "
                        "validation subset; identical initial noise per frame for every configuration; occupancy threshold "
                        "0.5; observed-region metrics. Sampler unmodified (trailing timesteps; η 0 everywhere else in the "
                        "project). Left: mean squared error of the sampler's x0 prediction at each step against the "
                        "normalised AE-v1 latent of the ground truth. It is averaged over all 16 latent rows, of which "
                        "only the 6 inside the radar elevation band are supervised in training, so it is not the training "
                        "latent loss. " + (
                        "Second panel (CPU re-run with --row_split, same checkpoint/frames/noise; reproduces the TPU "
                        "metrics, F23_cpu_tpu_consistency.csv): split into the 6 latent rows the training loss supervises "
                        "(bold) and the other 10 rows (faint). The supervised-row error RISES with every further step "
                        f"(DDIM-1 {float(inb['ddim1']['inband_final_mean']):.3f}, DDIM-5 {float(inb['ddim5']['inband_final_mean']):.3f}, "
                        f"DDIM-10 {float(inb['ddim10']['inband_final_mean']):.3f}); the fall of the all-row error comes "
                        "from the unsupervised rows. " if split else "") + "Right panels: final observed-region metrics vs number of steps "
                        f"(DDIM-1 OR-CD {float(d['ddim1']['OR_CD']):.4f} m, DDIM-10 {float(d['ddim10']['OR_CD']):.4f} m). "
                        "The decoded geometry gets worse with more steps, together with the supervised-row error; stochastic "
                        "sampling (η 1) does not recover it. Error bars: 95 % CI of the mean paired difference from a "
                        "sequence-level bootstrap (8 sequences); absolute values with CIs are in F23_ddim_diag_summary.csv. "
                        "The DDIM-1 point in the left panel is hidden under the first point of the other lines (same "
                        "initial noise, same first step).")
    plt.close(fig)
    return man
