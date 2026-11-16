"""F01 — Radar-to-LiDAR latent diffusion pipeline (conceptual schematic; shapes from radar_ldm/radar_ldm/models.py,
lidar_ae.py and scripts/train_ldm.py; no numbers from experiments).

build(): writes the (static) box/arrow specification to figures/data/F01_architecture.json.
plot():  draws it.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

FIG = {"id": "F01", "slug": "architecture", "title": "Radar-to-LiDAR latent diffusion pipeline (Tiny-S / Regression-S)",
       "kind": "conceptual", "status": "final",
       "sources": ["radar_ldm/radar_ldm/models.py", "radar_ldm/radar_ldm/lidar_ae.py", "radar_ldm/scripts/train_ldm.py",
                   "radar_ldm/scripts/evaluate.py"]}
DATA = common.DATA / "F01_architecture.json"
C = style.OKABE_ITO
SPEC = {
    "boxes": [  # id, x, y, w, h, text, colour key, style
        ["radar", 0.0, 4.2, 2.2, 1.2, "Radar heatmap cube\n(power $P$, $P\\cdot D$)\n$2\\times128_R\\times32_E\\times128_A$", "grey", "in"],
        ["enc3d", 2.7, 4.2, 2.5, 1.2, "Radar encoder (0.50 M)\n3 Conv3D stages\n(16, 32, 64 channels)\n$\\rightarrow 64\\times16\\times16\\times64$", "sky", "m"],
        ["collapse", 5.7, 4.2, 2.4, 1.2, "Learned range collapse\nConv3D kernel $(16,1,1)$\n+ Conv2D stride-2 pyramid", "sky", "m"],
        ["feats", 8.6, 4.2, 2.3, 1.2, "Radar features\n$64{\\times}16{\\times}64$, $128{\\times}8{\\times}32$,\n$128{\\times}4{\\times}16$ (once/frame)", "sky", "m"],
        ["noise", 0.0, 2.1, 2.2, 1.2, "$z_T\\sim\\mathcal{N}(0,I)$\n$4\\times16\\times64$\n(Regression-S: $z=0$)", "grey", "in"],
        ["unet", 2.7, 2.1, 3.0, 1.2, "Tiny U-Net denoiser, width $w$\n16x64 ($w$) / 8x32 ($2w$) / 4x16 ($2w$)\nFiLM from sinusoidal $t$-emb. + MLP\n1 self-attention block at 4x16", "blue", "m"],
        ["x0", 6.2, 2.1, 1.9, 1.2, "$\\hat z_0$ ($x_0$-param.)\nDDIM-1: one call\nat $t=999$", "blue", "m"],
        ["dec", 8.6, 2.1, 2.3, 1.2, "Frozen AE-v1 decoder\n(1.18 M)\n$\\rightarrow$ occupancy, range\n$128\\times512$", "orange", "m"],
        ["post", 11.4, 2.1, 2.4, 1.2, "Static LiDAR band mask\noccupancy $\\geq\\tau^*{=}0.70$\nback-project $\\rightarrow$ 3-D points", "green", "out"],
        ["gt", 0.0, 0.0, 2.2, 1.2, "LiDAR range image\n(occupancy, range)\nhole-filled (train only)", "grey", "in"],
        ["aeenc", 2.7, 0.0, 2.5, 1.2, "Frozen AE-v1 encoder\n$\\rightarrow z_0$ (standardised)\n$q(z_t|z_0)$, cosine, $T{=}1000$", "orange", "m"],
        ["loss", 5.7, 0.0, 5.2, 1.2, "Training loss: latent MSE on 6 in-band latent rows\n+ decoded geometry: BCE + Tversky on observed region $V$,\nrange Huber + normal on occupied, truncated Chamfer", "vermillion", "loss"],
    ],
    "arrows": [["radar", "enc3d", ""], ["enc3d", "collapse", ""], ["collapse", "feats", ""],
               ["noise", "unet", ""], ["unet", "x0", ""], ["x0", "dec", ""], ["dec", "post", ""],
               ["gt", "aeenc", ""]],
}


def build():
    common.DATA.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(SPEC, indent=1))


def plot():
    common.require(DATA)
    spec = json.loads(DATA.read_text())
    style.apply()
    fig, ax = plt.subplots(figsize=(style.FULL_W, 3.1))
    B = {}
    for bid, x, y, w, h, txt, col, kind in spec["boxes"]:
        fc = C[col] + "33"
        ls = "--" if kind == "loss" else "-"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=C[col],
                                    lw=1.0, ls=ls))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=5.6, linespacing=1.25)
        B[bid] = (x, y, w, h)

    def arrow(p, q, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#333333", **kw))

    for a, b, _ in spec["arrows"]:
        xa, ya, wa, ha = B[a]
        xb, yb, wb, hb = B[b]
        arrow((xa + wa, ya + ha / 2), (xb, yb + hb / 2))
    # radar features injected into the U-Net encoder levels (zero-initialised 1x1 convs)
    xf, yf, wf, hf = B["feats"]
    xu, yu, wu, hu = B["unet"]
    arrow((xf + wf / 2, yf), (xu + wu * 0.6, yu + hu), connectionstyle="arc3,rad=0.15")
    ax.text(7.2, 3.62, "added after each U-Net encoder level\nvia zero-initialised 1x1 convs", fontsize=5.4,
            ha="center", va="center", style="italic")
    # training path: z_t -> U-Net, x0_hat -> loss, decoder -> loss
    xe, ye, we, he = B["aeenc"]
    arrow((xe + we * 0.5, ye + he), (xu + wu * 0.3, yu), connectionstyle="arc3,rad=0.0", ls="--")
    ax.text(xe + we * 0.5 - 0.05, 1.62, "$z_t$ (training)", fontsize=5.2, ha="right", style="italic")
    xl, yl, wl, hl = B["loss"]
    xx, yx, wx, hx = B["x0"]
    arrow((xx + wx / 2, yx), (xx + wx / 2, yl + hl), ls="--")
    xd, yd, wd, hd = B["dec"]
    arrow((xd + wd * 0.3, yd), (xl + wl * 0.95, yl + hl), ls="--")
    ax.text(13.8, 0.6, "dashed: training only\nsolid: inference\n(Tiny-S $w{=}32$, 3.29 M total;\nTiny-L $w{=}128$, 27.0 M)",
            fontsize=5.4, ha="right", va="center")
    ax.set_xlim(-0.1, 13.9)
    ax.set_ylim(-0.15, 5.5)
    ax.axis("off")
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA], (
        "Schematic (conceptual; no data). Inference (solid): the radar cube is encoded once per frame into a 3-level "
        "feature pyramid that is added to the Tiny U-Net encoder through zero-initialised 1x1 convolutions; the "
        "U-Net predicts the clean AE latent from Gaussian noise at t = 999 (DDIM-1, x0-parameterisation); the frozen "
        "AE-v1 decoder produces occupancy and range on the 128x512 range image, which is masked to the static "
        "LiDAR band, thresholded at the frozen tau* and back-projected. Regression-S is the same network with a zero "
        "latent input and fixed t. Training (dashed): the target latent is the frozen AE encoding of the hole-filled "
        "LiDAR image; losses are a latent loss on the 6 in-band latent rows plus geometry losses on the decoded "
        "prediction, masked to LiDAR-observed pixels. Parameter counts from the code (calculated)."))
    plt.close(fig)
    return man


if __name__ == "__main__":
    build()
    plot()
