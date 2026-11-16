"""Shared visual style for the paper figures (one font, one palette, sizes at final print size)."""
import matplotlib as mpl

FONT = "Liberation Sans"  # metric-compatible with Arial
TEXTWIDTH = 6.0  # inches (main.tex text width)

C = {  # models
    "tiny_s": "#3B6FB6", "regs": "#E07B39", "tiny_l": "#3E9A5A", "sd2": "#B8445A", "cfar": "#8C8C8C",
    # diagram
    "ink": "#2B2B2B", "muted": "#6B6B6B", "arrow": "#9A9A9A",
    "p_in": "#EEEDEB", "p_in_e": "#CFCBC4",
    "p_mid": "#E4E7F3", "p_mid_e": "#AEB6D6",
    "p_out": "#E6EFE0", "p_out_e": "#B7CDA8",
    "p_red": "#F5E6E6", "p_red_e": "#D9AFAF",
    "net": "#C9C2E8", "net_e": "#6F64A8", "cond": "#3B6FB6", "nanbg": "#F3F1EC", "uncbg": "#16245A",
}
MODEL = {"regs": ("Regression-S", C["regs"], "s"), "tiny_ddim1": ("Tiny-S (1 step)", C["tiny_s"], "o"),
         "tiny_ddim5": ("Tiny-S (5 steps)", C["tiny_s"], "o"), "tinyl_ddim1": ("Tiny-L (1 step)", C["tiny_l"], "^"),
         "tinyl_ddim5": ("Tiny-L (5 steps)", C["tiny_l"], "^"), "sd2": ("SD2-Radar-Large", C["sd2"], "D")}


def apply(size=7.0):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [FONT, "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
        "font.size": size, "axes.titlesize": size, "axes.labelsize": size, "legend.fontsize": size - 0.5,
        "xtick.labelsize": size - 0.5, "ytick.labelsize": size - 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#444444",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.0, "savefig.dpi": 300, "pdf.fonttype": 42, "legend.frameon": False,
    })
