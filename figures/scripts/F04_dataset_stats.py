"""F04 — Dataset statistics (measured from dataset metadata; no model involved).

Sources: dataset manifest.json + splits.json, obsmask_v1 obs_mask_manifest.json.
Panels: (a) frames per sequence by split and scene; (b) OCCUPIED / FREE / UNKNOWN pixel fractions per split;
(c) |t_lidar - t_radar| distribution per split.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

FIG = {"id": "F04", "slug": "dataset_stats", "title": "Dataset statistics and supervision coverage", "kind": "measured",
       "status": "final", "sources": ["coloradar_cascade_full_power_doppler_sync60ms/manifest.json, splits.json",
                                      "coloradar_cascade_obsmask_v1/obs_mask_manifest.json"]}
DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MK = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
DATA_SEQ = common.DATA / "F04_dataset_stats_sequences.csv"
DATA_DT = common.DATA / "F04_dataset_stats_dt.csv"


def scene(seq):
    return seq.split("_", 3)[-1].rsplit("_run", 1)[0]


def build():
    man, spl, om = common.require(DS / "manifest.json", DS / "splits.json", MK / "obs_mask_manifest.json")
    m = json.load(open(man))
    split_of = {s: k for k, v in json.load(open(spl))["sequences"].items() for s in v}
    per = {r["sequence"]: r for r in json.load(open(om))["per_sequence"]}
    with open(DATA_SEQ, "w") as f:
        f.write("sequence,scene,split,frames,occupied_frac,free_frac,unknown_frac\n")
        for s in sorted(per):
            r = per[s]
            f.write(f"{s},{scene(s)},{split_of.get(s, 'unassigned')},{r['frames']},{r['occupied_frac']},"
                    f"{r['free_frac']},{r['unknown_frac']}\n")
    with open(DATA_DT, "w") as f:
        f.write("sequence,split,abs_dt_s\n")
        for e in m:
            f.write(f"{e['sequence']},{split_of.get(e['sequence'], 'unassigned')},{abs(e['timestamp_difference_s'])}\n")


def plot():
    common.require(DATA_SEQ, DATA_DT)
    d = np.genfromtxt(DATA_SEQ, delimiter=",", names=True, dtype=None, encoding=None)
    t = np.genfromtxt(DATA_DT, delimiter=",", names=True, dtype=None, encoding=None)
    splits = ["train", "validation", "test"]
    scol = {"train": style.OKABE_ITO["blue"], "validation": style.OKABE_ITO["orange"], "test": style.OKABE_ITO["green"]}
    scenes = sorted(set(d["scene"]))
    fig, ax = plt.subplots(1, 3, figsize=(style.FULL_W, 2.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    x = np.arange(len(scenes))
    bottom = np.zeros(len(scenes))
    for sp in splits:
        v = np.array([d["frames"][(d["scene"] == sc) & (d["split"] == sp)].sum() for sc in scenes])
        ax[0].bar(x, v, bottom=bottom, color=scol[sp], label=sp)
        bottom += v
    ax[0].set(xticks=x, ylabel="frames")
    ax[0].set_xticklabels(scenes, rotation=35, ha="right")
    ax[0].legend(frameon=False)
    ax[0].set_title("(a) frames per scene and split")
    w = 0.25
    for k, cat in enumerate(("occupied", "free", "unknown")):
        vals = []
        for sp in splits:
            sel = d["split"] == sp
            vals.append(np.average(d[f"{cat}_frac"][sel], weights=d["frames"][sel]))
        ax[1].bar(np.arange(3) + (k - 1) * w, np.array(vals) * 100, w,
                  color=style.LABEL_CATEGORY[cat.upper()] if cat != "unknown" else style.OKABE_ITO["grey"], label=cat.upper())
    ax[1].set(xticks=np.arange(3), xticklabels=splits, ylabel="% of 128×512 pixels")
    ax[1].legend(frameon=False, fontsize=6)
    ax[1].set_title("(b) obsmask_v1 label shares")
    for sp in splits:
        ax[2].hist(t["abs_dt_s"][t["split"] == sp] * 1e3, bins=40, histtype="step", color=scol[sp], label=sp, density=True)
    ax[2].set(xlabel="|t_LiDAR − t_radar| (ms)", ylabel="density")
    ax[2].set_title("(c) pairing offset (no motion comp.)")
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA_SEQ, DATA_DT], "Measured from dataset metadata (all 42 710 frames, before "
                        "duplicate exclusion). Splits are the frozen sequence-level splits; validation contains no "
                        "longboard sequence while test contains three. Label shares are obsmask_v1 (DATA_PROTOCOL.md).")
    plt.close(fig)
    return man
