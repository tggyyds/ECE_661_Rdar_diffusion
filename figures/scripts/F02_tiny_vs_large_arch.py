"""F02 — Where lightweighting happens: parameters and GMAC per component (calculated, CPU FLOP counter).

Source: review/tools/arch_profile_output.json (produced by review/tools/arch_profile.py; batch 1).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

FIG = {"id": "F02", "slug": "tiny_vs_large_arch", "title": "Parameters and GMAC per component", "kind": "calculated",
       "status": "final", "sources": ["review/tools/arch_profile_output.json"]}
SRC = common.ROOT / "review/tools/arch_profile_output.json"
DATA = common.DATA / "F02_tiny_vs_large_arch.csv"


def build():
    common.require(SRC)
    a = json.load(open(SRC))
    enc, dec = a["radar_enc_std(16,32,64)"], a["lidar_ae"]
    dec_params = a["lidar_ae"]["params_M"] - a["lidar_ae"]["encoder_params_M"]
    rows = []
    for key, name, width in (("unet_w32", "tiny_s", 32), ("unet_w64", "tiny_m", 64), ("unet_w128", "tiny_l", 128)):
        rows.append((name, enc["params_M"], a[key]["params_M"], dec_params, 0.0,
                     enc["GMACs"], a[key]["GMACs_per_step"], dec["decoder_GMACs"]))
    rows.append(("sd2_radar_large", np.nan, a["sd2_unet"]["params_M"], np.nan, a["lotus_v2_radar_conditioner"]["params_M"],
                 np.nan, a["sd2_unet"]["GMACs_per_step_16x64"], np.nan))
    hdr = "model,enc_params_M,denoiser_params_M,decoder_params_M,conditioner_params_M,enc_GMAC,denoiser_GMAC_per_step,decoder_GMAC"
    with open(DATA, "w") as f:
        f.write(hdr + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def plot():
    common.require(DATA)
    d = np.genfromtxt(DATA, delimiter=",", names=True, dtype=None, encoding=None)
    names = [str(x) for x in d["model"]]
    labels = [style.MODEL_STYLE[n][0] for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(style.FULL_W, 2.2))
    y = np.arange(len(names))
    parts = [("enc_params_M", "radar encoder", style.OKABE_ITO["grey"]),
             ("conditioner_params_M", "SD2 radar conditioner", style.OKABE_ITO["purple"]),
             ("denoiser_params_M", "denoiser", style.OKABE_ITO["blue"]),
             ("decoder_params_M", "AE decoder", style.OKABE_ITO["orange"])]
    left = np.zeros(len(names))
    for col, lab, c in parts:
        v = np.nan_to_num(d[col].astype(float))
        ax[0].barh(y, v, left=left, color=c, label=lab)
        left += v
    ax[0].set(yticks=y, yticklabels=labels, xscale="log", xlabel="parameters (M, log)", xlim=(0.1, 2000))
    ax[0].legend(frameon=False, fontsize=6, loc="lower right")
    left = np.zeros(len(names))
    for col, lab, c in (("enc_GMAC", "radar encoder", style.OKABE_ITO["grey"]),
                        ("denoiser_GMAC_per_step", "denoiser (1 step)", style.OKABE_ITO["blue"]),
                        ("decoder_GMAC", "AE decoder", style.OKABE_ITO["orange"])):
        v = np.nan_to_num(d[col].astype(float))
        ax[1].barh(y, v, left=left, color=c, label=lab)
        left += v
    ax[1].set(yticks=y, yticklabels=[], xlabel="GMAC per frame at 1 sampling step")
    ax[1].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA], "Calculated with a CPU FLOP counter at batch 1 (not measured on hardware). "
                        "SD2-Radar-Large: SD2 U-Net (867.6 M) + radar conditioner (55.4 M); its encoder/decoder GMAC were "
                        "not counted (shown as missing, not zero) and its old AE decoder is excluded from the bar.")
    plt.close(fig)
    return man
