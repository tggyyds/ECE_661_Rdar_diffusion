"""F06 — AE-v1 training curves (measured, J2). PENDING until the J2 run directory exists locally.

Source: results/runs/j2_ae_v1_s0/train_log.jsonl (copied from gs://<bucket>/runs/j2_ae_v1_s0/).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

RUN = "j2_ae_v1_s0"
FIG = {"id": "F06", "slug": "ae_training", "title": "AE-v1 training and validation curves", "kind": "measured",
       "status": "final", "sources": [f"results/runs/{RUN}/train_log.jsonl"]}
SRC = common.ROOT / f"results/runs/{RUN}/train_log.jsonl"
DATA_TR = common.DATA / "F06_ae_training_train.csv"
DATA_VA = common.DATA / "F06_ae_training_val.csv"
TERMS = ["loss", "bce", "tversky", "range_huber", "normal"]
VAL = ["OR_IoU", "range_MAE_m_on_occupied", "UPF_pred_in_unknown_frac", "orig_protocol_IoU"]


def build():
    common.require(SRC)
    tr, va = [], []
    for line in open(SRC):
        r = json.loads(line)
        if "val_subset" in r:
            va.append([r["step"]] + [r["val_subset"][k] for k in VAL])
        elif "loss" in r:
            tr.append([r["step"]] + [r[k] for k in TERMS] + [r["s_per_step"]])
    np.savetxt(DATA_TR, np.array(tr), delimiter=",", header=",".join(["step"] + TERMS + ["s_per_step"]), comments="")
    np.savetxt(DATA_VA, np.array(va), delimiter=",", header=",".join(["step"] + VAL), comments="")


def plot():
    common.require(DATA_TR, DATA_VA)
    tr = np.genfromtxt(DATA_TR, delimiter=",", names=True)
    va = np.atleast_1d(np.genfromtxt(DATA_VA, delimiter=",", names=True))
    fig, ax = plt.subplots(1, 3, figsize=(style.FULL_W, 2.2))
    cols = [style.OKABE_ITO[c] for c in ("black", "vermillion", "orange", "blue", "green")]
    for k, c in zip(TERMS, cols):
        ax[0].plot(tr["step"], tr[k], color=c, label=k, lw=1)
    ax[0].set(xlabel="step", ylabel="training loss (per term)", yscale="log")
    ax[0].legend(frameon=False, fontsize=6, loc="upper right", ncol=2)
    ax[1].plot(va["step"], va["OR_IoU"], "o-", color=style.OKABE_ITO["blue"], label="OR-IoU (on V)")
    ax[1].plot(va["step"], va["orig_protocol_IoU"], "s--", color=style.OKABE_ITO["grey"], label="original-protocol IoU")
    ax[1].plot(va["step"], va["UPF_pred_in_unknown_frac"], "^:", color=style.OKABE_ITO["purple"], label="UPF")
    ax[1].set(xlabel="step", ylabel="fraction", ylim=(0, 1))
    ax[1].legend(frameon=False, fontsize=6, loc="lower right")
    ax[2].plot(va["step"], va["range_MAE_m_on_occupied"], "o-", color=style.OKABE_ITO["vermillion"])
    ax[2].set(xlabel="step", ylabel="range MAE on OCCUPIED (m)")
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA_TR, DATA_VA], "Measured during J2 on TPU v6e-1 (batch 32). Left: training "
                        "loss terms (logged every 100 steps). Middle/right: fixed 1 024-frame validation subset, AE "
                        "oracle at occupancy threshold 0.5; OR-IoU on V = OCCUPIED ∪ verified FREE (DATA_PROTOCOL.md); "
                        "UPF = fraction of predicted-occupied pixels in UNKNOWN, computed here WITHOUT the static band crop (the crop "
                        "applied at inference removes the out-of-band share; see GATE_A_REPORT.md).")
    plt.close(fig)
    return man
