"""Central plotting style for every project figure (edit here to restyle everything; no retraining needed).

Colours: Okabe–Ito (colour-blind safe). Each model has a fixed colour AND marker so figures also work in greyscale.
"""
from __future__ import annotations

import matplotlib as mpl

OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
             "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}

MODEL_STYLE = {  # label, colour, marker, linestyle
    "radar_raw": ("Raw radar (CFAR)", OKABE_ITO["grey"], "x", ":"),
    "regression_s": ("Regression-S", OKABE_ITO["orange"], "s", "--"),
    "tiny_s": ("Tiny-S", OKABE_ITO["blue"], "o", "-"),
    "tiny_m": ("Tiny-M", OKABE_ITO["sky"], "D", "-"),
    "tiny_l": ("Tiny-L", OKABE_ITO["green"], "^", "-"),
    "sd2_radar_large": ("SD2-Radar-Large", OKABE_ITO["vermillion"], "P", "-."),
    "ae_oracle": ("AE oracle", OKABE_ITO["black"], "*", ":"),
    "gt": ("LiDAR GT", OKABE_ITO["black"], ".", "-"),
    "temporal3": ("Tiny-S temporal-3", OKABE_ITO["purple"], "v", "-"),
    "elevcollapse": ("Tiny-S elev.-collapsed", OKABE_ITO["yellow"], "<", "--"),
}

LABEL_CATEGORY = {"OCCUPIED": OKABE_ITO["vermillion"], "FREE": OKABE_ITO["green"], "HOLE": OKABE_ITO["orange"],
                  "NORET": OKABE_ITO["grey"], "OUTFOV": "#FFFFFF", "UNKNOWN": "#E8E8E8", "FAR_REJECTED": OKABE_ITO["purple"]}

RANGE_CMAP = "viridis"  # 0 .. 7.59 m, shared by all range images and point clouds
RANGE_VMAX_M = 7.5896825790464
POINTCLOUD_VIEW = {"elev": 25, "azim": -60, "xlim": (0, 7.6), "ylim": (-7.6, 7.6), "zlim": (-2.0, 3.0)}

COLUMN_W, FULL_W = 3.35, 7.0  # inches (two-column report)

NUMBER_KIND = ("measured", "calculated", "simulated", "conceptual")


def apply():
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.2, "lines.markersize": 4,
        "savefig.dpi": 300, "figure.dpi": 150, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
