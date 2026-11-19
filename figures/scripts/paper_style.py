"""Shared visual style for the paper figures (one font, one palette, sizes at final print size)."""
import matplotlib as mpl

FONT = "Liberation Sans"  # metric-compatible with Arial
TEXTWIDTH = 6.0  # inches (main.tex text width)
SUPPWIDTH = 5.5  # inches (supplementary.tex keeps the official NeurIPS text width)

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


# ---- shared helpers for presentation-only redraws (report/figures only; frozen figures/out untouched) ----
def out_dir():
    from pathlib import Path
    d = Path(__file__).resolve().parents[2] / "report/figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, name):
    """Write report/figures/<name>.pdf and .png (tight bbox, small pad) and close the figure."""
    import matplotlib.pyplot as plt
    d = out_dir()
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(d / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


def legend_below(fig, handles, labels, ncol=None, y=0.0):
    """One frameless legend row centred under all axes (never over data)."""
    return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol or len(labels),
                      frameon=False, handlelength=1.6, columnspacing=1.4, borderaxespad=0.0)


def tag(fig, text, ax=None):
    """Small grey provenance line, left-aligned with the left edge of `ax` (default: first axes), above the figure."""
    ax = ax or fig.axes[0]
    fig.canvas.draw()
    x = ax.get_position().x0
    fig.text(x, 1.0, text, ha="left", va="bottom", fontsize=6, color=C["muted"], transform=fig.transFigure)


def shared_xlabel(fig, axs, text, pad=4.0):
    """One x-label centred under `axs`, placed `pad` points below their lowest tick label; returns the label's
    bottom edge in figure coordinates (for a legend row under it)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    y0 = min(inv.transform([[0, a.xaxis.get_tightbbox(r).y0]])[0, 1] for a in axs)
    x0, x1 = min(a.get_position().x0 for a in axs), max(a.get_position().x1 for a in axs)
    t = fig.text((x0 + x1) / 2, y0 - pad / 72 / fig.get_figheight(), text, ha="center", va="top", fontsize=mpl.rcParams["axes.labelsize"])
    fig.canvas.draw()
    return inv.transform([[0, t.get_window_extent(r).y0]])[0, 1]
