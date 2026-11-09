"""F09 — Tiny-S (x0, cosine, seed 0) learning curve: training losses and validation metrics vs step (measured, J4).

Sources: results/runs/j4_tinys_x0cos_s0/train_log.jsonl and val_step*.csv (per-frame validation rows).
Validation: fixed 512-frame validation subset, EMA weights, tau 0.5, static band crop, OR metrics (DATA_PROTOCOL §5).
"""
import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

RUN = "j4_tinys_x0cos_s0"
FIG = {"id": "F09", "slug": "tinys_learning_curve", "title": "Tiny-S learning curve (training and validation)",
       "kind": "measured", "status": "final", "sources": [f"results/runs/{RUN}/train_log.jsonl", f"results/runs/{RUN}/val_step*.csv"]}
RUNDIR = common.ROOT / f"results/runs/{RUN}"
DATA_TR = common.DATA / "F09_tinys_learning_curve_train.csv"
DATA_VA = common.DATA / "F09_tinys_learning_curve_val.csv"
TERMS = ["loss", "latent", "bce", "tversky", "range_huber", "normal", "chamfer"]
VKEYS = ["OR_IoU", "OR_CD", "OR_F", "OR_HD95", "range_MAE_m", "range_err_p95_m", "UPF", "OR_failure"]


def build():
    common.require(RUNDIR / "train_log.jsonl")
    files = sorted(glob.glob(str(RUNDIR / "val_step*.csv")))
    if not files:
        raise common.MissingData("no validation CSVs yet")
    tr = [json.loads(l) for l in open(RUNDIR / "train_log.jsonl")]
    tr = [r for r in tr if "loss" in r and "event" not in r]
    with open(DATA_TR, "w") as f:
        f.write("step," + ",".join(TERMS) + ",grad_norm,s_per_step\n")
        for r in tr:
            f.write(f"{r['step']}," + ",".join(str(r[k]) for k in TERMS) + f",{r['grad_norm']},{r['s_per_step']}\n")
    rows = []
    for fn in files:
        step = int(Path(fn).stem.replace("val_step", ""))
        per = {}
        for r in csv.DictReader(open(fn)):
            per.setdefault(r["config"], []).append(r)
        for cfg, rr in per.items():
            out = {"step": step, "config": cfg, "frames": len(rr)}
            for k in VKEYS:
                v = np.array([float(r[k]) for r in rr if r.get(k) not in (None, "", "nan")])
                out[k + "_mean"] = float(v.mean()) if len(v) else float("nan")
                out[k + "_seq_bootstrap_lo"], out[k + "_seq_bootstrap_hi"] = _seq_ci(rr, k)
            tp, fp, fn_ = (sum(float(r[x]) for r in rr) for x in ("OR_IoU_tp", "OR_IoU_fp", "OR_IoU_fn"))
            out["OR_IoU_micro"] = tp / max(1, tp + fp + fn_)
            rows.append(out)
    keys = list(rows[0].keys())
    with open(DATA_VA, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _seq_ci(rr, k, n=1000):
    """95 % CI of the frame-mean, resampling whole sequences (frames within a sequence are correlated)."""
    by = {}
    for r in rr:
        if r.get(k) not in (None, "", "nan"):
            by.setdefault(r["sequence"], []).append(float(r[k]))
    seqs = list(by)
    if len(seqs) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    stats = []
    for _ in range(n):
        pick = rng.choice(len(seqs), len(seqs), replace=True)
        vals = np.concatenate([by[seqs[i]] for i in pick])
        stats.append(vals.mean())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def plot():
    common.require(DATA_TR, DATA_VA)
    tr = np.genfromtxt(DATA_TR, delimiter=",", names=True)
    va = np.genfromtxt(DATA_VA, delimiter=",", names=True, dtype=None, encoding=None)
    fig, ax = plt.subplots(1, 4, figsize=(style.FULL_W, 2.1))
    cols = dict(zip(TERMS, [style.OKABE_ITO[c] for c in ("black", "blue", "vermillion", "orange", "green", "purple", "sky")]))
    for k in TERMS:
        ax[0].plot(tr["step"], tr[k], color=cols[k], lw=0.9, label=k)
    ax[0].set(xlabel="step", ylabel="training loss", yscale="log")
    ax[0].legend(frameon=False, fontsize=5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    cfg_style = {"ddim1": ("DDIM-1", style.OKABE_ITO["blue"], "o", "-"), "ddim5": ("DDIM-5", style.OKABE_ITO["green"], "^", "-"),
                 "ddim1_zero_radar": ("DDIM-1, zero radar", style.OKABE_ITO["grey"], "x", ":")}
    for i, (k, lab) in enumerate((("OR_CD", "OR-Chamfer (m)"), ("OR_F", "OR-F@0.25"), ("UPF", "UPF (in band)")), start=1):
        for cfg, (name, c, mk, ls) in cfg_style.items():
            sel = va["config"] == cfg
            if not sel.any():
                continue
            s = va["step"][sel]
            o = np.argsort(s)
            ax[i].plot(s[o], va[k + "_mean"][sel][o], color=c, marker=mk, ls=ls, label=name)
            ax[i].fill_between(s[o], va[k + "_seq_bootstrap_lo"][sel][o], va[k + "_seq_bootstrap_hi"][sel][o], color=c, alpha=0.15, lw=0)
        ax[i].set(xlabel="step", ylabel=lab)
    ax[1].set_yscale("log")  # zero-radar control is ~10x worse; log keeps DDIM-1 vs DDIM-5 readable
    ax[1].set_yticks([0.2, 0.3, 0.5, 1, 2, 3])
    ax[1].set_yticklabels(["0.2", "0.3", "0.5", "1", "2", "3"])
    ax[1].minorticks_off()
    ax[1].legend(frameon=False, fontsize=5, loc="center right")
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA_TR, DATA_VA], "Measured during J4 (TPU v6e-1, fp32, batch 32). Validation on a "
                        "fixed 512-frame validation subset with EMA weights at occupancy threshold 0.5 and the static "
                        "band crop; observed-region metrics (not full-scene). Shaded: 95 % CI of the frame mean from a "
                        "sequence-level bootstrap (single training seed; seed variability not included).")
    plt.close(fig)
    return man
