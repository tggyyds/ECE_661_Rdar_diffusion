"""F15 — Batch-1 TPU latency decomposition (measured in J0 with randomly initialised weights).

Latency depends on architecture, not weights, so J0 numbers are valid architecture-level measurements;
status stays 'preliminary' until re-measured with the final checkpoints (J11 profiling).
Source: review/j0_results/j0_latency.json, review/j0_results/j0_sd2.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

FIG = {"id": "F15", "slug": "latency_decomposition", "title": "TPU v6e-1 batch-1 latency decomposition", "kind": "measured",
       "status": "preliminary (SD2 removed: invalid timing)", "sources": ["J0 probe 2026-11-06 (review/j0_results/j0_latency.json, j0_sd2.json)"]}
SRC = [common.ROOT / "review/j0_results/j0_latency.json", common.ROOT / "review/j0_results/j0_sd2.json"]
DATA = common.DATA / "F15_latency_decomposition.csv"


def build():
    common.require(*SRC)
    lat = json.load(open(SRC[0]))["latency_b1"]
    sd2 = json.load(open(SRC[1]))["sd2_latency_b1"]
    rows = []
    for w, name in (("w32", "tiny_s"), ("w64", "tiny_m"), ("w128", "tiny_l")):
        r = lat[w]
        for n in (1, 2, 5, 10, 50):
            rows.append((name, n, r["radar_encoder"]["median_ms"], r["denoiser_single_call"]["median_ms"],
                         r["decoder"]["median_ms"], r[f"e2e_{n}steps"]["median_ms"], r[f"e2e_{n}steps"]["p95_ms"]))
    # SD2 J0 U-Net timing is NOT used: the probe discarded the U-Net output before the XLA sync, so it was never
    # executed (host tracing time only; see GATE_C_REPORT B1.4). Kept in j0_sd2.json for the record.
    del sd2
    with open(DATA, "w") as f:
        f.write("model,steps,enc_ms,denoiser_call_ms,decoder_ms,e2e_median_ms,e2e_p95_ms\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def plot():
    common.require(DATA)
    d = np.genfromtxt(DATA, delimiter=",", names=True, dtype=None, encoding=None)
    fig, ax = plt.subplots(1, 2, figsize=(style.FULL_W, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
    sel = [(m, n) for m, n in zip(d["model"], d["steps"]) if m == "tiny_s"]
    x = np.arange(len(sel))
    rows = [r for r in d if r["model"] == "tiny_s"]
    enc = np.array([r["enc_ms"] for r in rows])
    den = np.array([r["denoiser_call_ms"] * r["steps"] for r in rows])
    dec = np.array([r["decoder_ms"] for r in rows])
    tot = enc + den + dec
    ax[0].bar(x, 100 * enc / tot, color=style.OKABE_ITO["grey"], label="radar encoder")
    ax[0].bar(x, 100 * den / tot, bottom=100 * enc / tot, color=style.OKABE_ITO["blue"], label="denoiser × steps")
    ax[0].bar(x, 100 * dec / tot, bottom=100 * (enc + den) / tot, color=style.OKABE_ITO["orange"], label="AE decoder")
    for xi, r in zip(x, rows):
        ax[0].text(xi, 102, f"{r['e2e_median_ms']:.0f} ms", ha="center", fontsize=6)
    ax[0].set(xticks=x, xticklabels=[f"DDIM-{r['steps']}" for r in rows], ylabel="component share (%)",
              ylim=(0, 112), title="Tiny-S component shares (label: encoder + steps, measured)")
    ax[0].legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    for m in ("tiny_s", "tiny_m", "tiny_l"):
        rr = [r for r in d if r["model"] == m]
        lab, c, mk, ls = style.MODEL_STYLE[m]
        ax[1].plot([r["steps"] for r in rr], [r["e2e_median_ms"] for r in rr], color=c, marker=mk, ls=ls, label=lab)
    ax[1].axhline(200, color=style.OKABE_ITO["vermillion"], ls=":", lw=1, label="radar period (200 ms)")
    ax[1].set(xscale="log", yscale="log", xlabel="DDIM steps", ylabel="encoder + DDIM steps (ms)", title="Width barely matters at batch 1")
    ax[1].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA], "Measured on one TPU v6e chip (torch_xla 2.9.0, bf16, batch 1, median of 20 "
                        "runs after warm-up, 10 for 50 steps) during J0 with randomly initialised weights; latency is "
                        "architecture-dependent only. Sampler runs one compiled denoiser graph per step. Component shares use "
                        "component timings that were executed; the end-to-end labels and the right panel cover radar encoder + "
                        "DDIM steps only: the probe discarded the AE-decoder output before the XLA sync, so the decode "
                        "(executed separately: ~3 ms) was not part of those runs. The J0 SD2-Radar-Large U-Net timing was "
                        "never executed on the TPU and is not shown. PRELIMINARY until re-measured with final checkpoints. "
                        "TPU numbers do not imply GPU or embedded latency.")
    plt.close(fig)
    return man
