"""F08 — Linear vs cosine noise schedules (calculated from the schedule definitions in radar_ldm).

build(): evaluates beta_t, alpha_bar_t and log-SNR for both schedules (T = 1000) and saves them.
plot():  reads figures/data/F08_noise_schedules.csv only.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

FIG = {"id": "F08", "slug": "noise_schedules", "title": "Linear vs cosine noise schedules", "kind": "calculated",
       "status": "final", "sources": ["radar_ldm/radar_ldm/diffusion.py (schedule definitions)"]}
DATA = common.DATA / "F08_noise_schedules.csv"


def build():
    sys.path.insert(0, str(common.ROOT / "radar_ldm"))
    try:
        from radar_ldm.diffusion import make_schedule
    except ImportError as e:
        raise common.MissingData(f"radar_ldm.diffusion not available yet: {e}")
    t = np.arange(1000)
    cols = {"t": t}
    for name in ("linear", "cosine"):
        s = make_schedule(name, 1000)
        ab = s["alpha_bar"].numpy().astype(np.float64)
        cols[f"{name}_beta"] = s["beta"].numpy()
        cols[f"{name}_alpha_bar"] = ab
        cols[f"{name}_log_snr"] = np.log(ab / (1 - ab))
    common.DATA.mkdir(parents=True, exist_ok=True)
    np.savetxt(DATA, np.column_stack(list(cols.values())), delimiter=",", header=",".join(cols), comments="")


def plot():
    common.require(DATA)
    d = np.genfromtxt(DATA, delimiter=",", names=True)
    fig, ax = plt.subplots(1, 3, figsize=(style.FULL_W, 2.0))
    for name, col in (("linear", style.OKABE_ITO["orange"]), ("cosine", style.OKABE_ITO["blue"])):
        ax[0].plot(d["t"], d[f"{name}_beta"], color=col, label=name)
        ax[1].plot(d["t"], d[f"{name}_alpha_bar"], color=col, label=name)
        ax[2].plot(d["t"], d[f"{name}_log_snr"], color=col, label=name)
    ax[0].set(xlabel="timestep t", ylabel=r"$\beta_t$", yscale="log")
    ax[1].set(xlabel="timestep t", ylabel=r"$\bar\alpha_t$")
    ax[2].set(xlabel="timestep t", ylabel=r"log SNR $=\log\bar\alpha_t/(1-\bar\alpha_t)$")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA], "Linear (β ∈ [1e-4, 0.02], Ho et al.) and cosine (s = 0.008, β ≤ 0.999, "
                        "Nichol & Dhariwal) schedules with T = 1000, evaluated from the project's schedule code. "
                        "Calculated, not measured.")
    plt.close(fig)
    return man
