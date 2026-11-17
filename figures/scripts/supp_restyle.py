"""Re-render registered (frozen) supplement figures in the paper style WITHOUT modifying them.

For one figure script, this wrapper (1) swaps figures/style.py's apply()/palette/widths for paper_style.py,
(2) replaces common.export so the figure is written ONLY to report/figures/supp_<ID>.pdf/png (the frozen outputs in
figures/out, manifests and captions are not touched), and (3) calls the script's plot() only - never build(), so no
data file is regenerated and no result directory (validation or test) is read beyond the frozen figures/data files
plot() already uses. Run one figure per process because split_mode reads ECE661_SPLIT at import:
    python supp_restyle.py F26_claim_c_full_validation test
"""
import importlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
script, split = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "validation")
os.environ["ECE661_SPLIT"] = split
sys.path[:0] = [str(HERE), str(ROOT / "figures")]

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

import common  # noqa: E402
import paper_style as P  # noqa: E402
import style  # noqa: E402

C = P.C
remap = {"blue": C["tiny_s"], "orange": C["regs"], "green": C["tiny_l"], "vermillion": C["sd2"], "grey": C["cfar"],
         "sky": "#7FA7D9", "purple": "#8E6BB0", "black": "#2B2B2B", "yellow": "#D9B44A"}
old = dict(style.OKABE_ITO)
style.OKABE_ITO.update(remap)
style.MODEL_STYLE.update({k: (v[0], remap.get(next((n for n, c in old.items() if c == v[1]), ""), v[1]), v[2], v[3])
                          for k, v in style.MODEL_STYLE.items()})
style.LABEL_CATEGORY.update({k: remap.get(next((n for n, c in old.items() if c == v), ""), v) for k, v in style.LABEL_CATEGORY.items()})
plt.colormaps.register(ListedColormap(plt.get_cmap("magma")(np.linspace(0.0, 0.86, 256)), name="magma_t"), force=True)
style.RANGE_CMAP = "magma_t"
# original layout widths kept (7.0 / 3.35 in); LaTeX scales to the text width as for the frozen versions
style.apply = lambda: (P.apply(8), plt.rcParams.update({"lines.markersize": 3.5, "lines.linewidth": 1.1, "legend.fontsize": 7}))

OUTD = ROOT / "report/figures"
written = []


def export(fig, meta, data_files, caption, params=None):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 250})):
        p = OUTD / f"supp_{meta['id']}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02, **kw)
        written.append(p.name)
    return {"id": meta["id"], "outputs": written}


common.export = export
mod = importlib.import_module(script)
mod.plot()
print("restyled", script, split, written)
