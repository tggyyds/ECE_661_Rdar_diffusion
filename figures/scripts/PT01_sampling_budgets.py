"""PT01 — POST-TEST SUPPLEMENTARY (validation only): DDIM 1/2/5/10/50 and DDPM-1000 with the frozen Tiny-S seeds.

Inputs: results/posttest/sampling_s{0,1,2}/per_frame_<cfg>_shard*.csv (posttest_sampling_eval.py, CPU) and, for the
reproduction gate, the frozen TPU full-validation per-frame CSVs (DDIM-1/5). Held-out frames = validation minus the
512 selection frames (frame list of the frozen val512 evaluation). Statistics: 95 % percentile bootstrap, 2 000
resamples, sequences (paired across configurations) x seeds (two-stage when pooled). No multiplicity correction
(descriptive). Latency: TPU measurements [M] from results/c3/session/latency_fixed.json (DDIM 1/2/5/10/50);
DDPM-1000 TPU latency only if results/posttest/tpu_*/latency_tinys_s0_ddpm.json exists, else "not measured".
Outputs: figures/data/PT01_*.csv/json, report/figures/supp_pt01_sampling_budgets.pdf/png.
"""
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "figures"))
R = ROOT / "results"
DATA = ROOT / "figures/data"
OUTF = ROOT / "report/figures"
CFGS = ["ddim1", "ddim2", "ddim5", "ddim10", "ddim50", "ddpm1000"]
METRICS = ["OR_CD", "OR_F", "OR_IoU", "OR_HD95", "range_MAE_m", "UPF"]
FROZEN = {0: R / "c3/tiny30000_valfull", 1: R / "batch_e1r/tinys_s1_valfull", 2: R / "batch_e2/tinys_s2_valfull"}
NB = 2000


def sel_frames():
    rows = csv.DictReader(open(R / "c3/tiny30000_val512/per_frame_ddim1_correct.csv"))
    return {(r["sequence"], r["frame"]) for r in rows}


def load(seed, cfg, tau):
    d = {}
    for f in sorted(glob.glob(str(R / f"posttest/sampling_s{seed}/per_frame_{cfg}_shard*.csv"))):
        for r in csv.DictReader(open(f)):
            if abs(float(r["tau"]) - tau) < 1e-6:
                d[(r["sequence"], r["frame"])] = {m: float(r[m]) for m in METRICS}
    return d


def frozen(seed, cfg, tau):
    d = {}
    f = FROZEN[seed] / f"per_frame_{cfg}_correct.csv"
    if f.exists():
        for r in csv.DictReader(open(f)):
            if abs(float(r["tau"]) - tau) < 1e-6:
                d[(r["sequence"], r["frame"])] = {m: float(r[m]) for m in METRICS}
    return d


def boot(values_by_seed_seq, rng, pooled):
    """values_by_seed_seq: {seed: {seq: np.array(per-frame values)}} -> point, lo, hi (frame-weighted means)."""
    seeds = sorted(values_by_seed_seq)
    seqs = sorted(values_by_seed_seq[seeds[0]])

    def stat(sd, sq):
        tot = [np.concatenate([values_by_seed_seq[s][q] for q in sq]).mean() for s in sd]
        return float(np.mean(tot))
    point = stat(seeds, seqs)
    bs = []
    for _ in range(NB):
        sq = list(rng.choice(seqs, len(seqs)))
        sd = list(rng.choice(seeds, len(seeds))) if pooled and len(seeds) > 1 else seeds
        bs.append(stat(sd, sq))
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def build():
    held_out_excl = sel_frames()
    seeds = [s for s in (0, 1, 2) if glob.glob(str(R / f"posttest/sampling_s{s}/per_frame_ddpm1000_shard*.csv"))]
    out_rows, gate = [], {}
    for tau in (0.7, 0.5):
        per = {s: {c: load(s, c, tau) for c in CFGS} for s in seeds}
        # reproduction gate (frozen DDIM-1/5, TPU) on all frames present in both
        for s in seeds:
            for c in ("ddim1", "ddim5"):
                fz = frozen(s, c, tau)
                ks = [k for k in per[s][c] if k in fz]
                dd = np.array([abs(per[s][c][k]["OR_CD"] - fz[k]["OR_CD"]) for k in ks]) if ks else np.array([np.nan])
                gate[f"s{s}|{c}|tau{tau}"] = {"frames": len(ks), "max_abs_dOR_CD_m": float(np.nanmax(dd)),
                                              "mean_abs_dOR_CD_m": float(np.nanmean(dd)),
                                              "frac_frames_within_2cm": float(np.mean(dd <= 0.02)),
                                              "pass_original_gate": bool(len(ks) > 0 and np.nanmax(dd) < 0.02 and np.nanmean(dd) < 1e-3),
                                              "pass_amendment1_gate": bool(len(ks) > 0 and np.nanmean(dd) < 1e-3 and np.mean(dd <= 0.02) >= 0.999)}
        keys = sorted(set.intersection(*[set(per[s][c]) for s in seeds for c in CFGS]) - held_out_excl)
        seqs = sorted({k[0] for k in keys})
        for c in CFGS:
            for m in METRICS:
                for scope in [f"seed {s}" for s in seeds] + (["pooled"] if len(seeds) > 1 else []):
                    ss = seeds if scope == "pooled" else [int(scope.split()[1])]
                    rng = np.random.default_rng(20261116)
                    v = {s: {q: np.array([per[s][c][k][m] for k in keys if k[0] == q]) for q in seqs} for s in ss}
                    dv = {s: {q: np.array([per[s][c][k][m] - per[s]["ddim1"][k][m] for k in keys if k[0] == q])
                              for q in seqs} for s in ss}
                    p, lo, hi = boot(v, rng, scope == "pooled")
                    rng = np.random.default_rng(20261116)
                    dp, dlo, dhi = boot(dv, rng, scope == "pooled")
                    out_rows.append({"tau": tau, "config": c, "metric": m, "scope": scope, "frames": len(keys),
                                     "mean": p, "lo": lo, "hi": hi, "diff_vs_ddim1": dp, "diff_lo": dlo, "diff_hi": dhi})
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / "PT01_sampling_budgets.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    lat = json.load(open(R / "c3/session/latency_fixed.json"))
    tiny = lat.get("tiny", lat)
    latency = {f"ddim{n}": tiny.get(f"e2e_ddim{n}", {}).get("median_ms") for n in (1, 2, 5, 10, 50)}
    ddpm = sorted(glob.glob(str(R / "posttest/tpu_*/latency_tinys_s0_ddpm.json")))
    latency["ddpm1000"] = json.load(open(ddpm[-1]))["e2e_ddpm1000"]["median_ms"] if ddpm else None
    meta = {"POST_TEST_SUPPLEMENTARY": True, "validation_only": True, "seeds": seeds, "heldout_frames": len(keys),
            "reproduction_gate": gate, "latency_ms_TPU_batch1": latency,
            "latency_source": "results/c3/session/latency_fixed.json (DDIM); DDPM-1000: " + (ddpm[-1] if ddpm else "not measured")}
    (DATA / "PT01_sampling_budgets.json").write_text(json.dumps(meta, indent=1))
    return meta


def plot():
    """Shared paper style (paper_style.py), supplement width 5.5 in."""
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_style as S
    S.apply(6.8)
    C = S.C
    rows = list(csv.DictReader(open(DATA / "PT01_sampling_budgets.csv")))
    meta = json.load(open(DATA / "PT01_sampling_budgets.json"))
    scope = "pooled" if any(r["scope"] == "pooled" for r in rows) else "seed 0"
    steps = {"ddim1": 1, "ddim2": 2, "ddim5": 5, "ddim10": 10, "ddim50": 50, "ddpm1000": 1000}
    fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.75))
    panels = [("OR_CD", "OR-Chamfer (m)", -1), ("OR_F", "OR-F@0.25", 1), ("range_MAE_m", "range MAE (m)", -1), ("OR_HD95", "OR-HD95 (m)", -1)]
    for ax, (m, lab, better) in zip(axs, panels):
        pts = []
        for c in steps:
            r = [x for x in rows if x["config"] == c and x["metric"] == m and x["scope"] == scope and float(x["tau"]) == 0.7][0]
            d, lo, hi = float(r["diff_vs_ddim1"]), float(r["diff_lo"]), float(r["diff_hi"])
            col = C["sd2"] if c == "ddpm1000" else C["tiny_s"]
            ax.plot([steps[c]] * 2, [lo, hi], color=col, lw=1.3, solid_capstyle="round", zorder=2)
            ax.plot(steps[c], d, marker="s" if c == "ddpm1000" else "o", ms=3.8, color=col, mec="white", mew=0.5, zorder=3)
            if c != "ddpm1000":
                pts.append((steps[c], d))
        ax.plot(*zip(*pts), color=C["tiny_s"], lw=0.7, alpha=0.6, zorder=1)
        ax.axhline(0, color="#444444", lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 50, 1000]), ax.minorticks_off()
        ax.set_xticklabels(["1", "2", "5", "10", "50", "DDPM"])
        ax.set_title(f"Δ {lab} {'↑' if better > 0 else '↓'}", fontsize=6.8, pad=3)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("network calls", fontsize=6.3, labelpad=1.5)
    fig.text(0.995, 0.995, f"post-test supplementary · validation only · {scope} · {meta['heldout_frames']} held-out frames · "
             "paired Δ vs DDIM-1, 95% CI", ha="right", va="top", fontsize=5.4, color=C["muted"])
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.9)
    OUTF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTF / "supp_pt01_sampling_budgets.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUTF / "supp_pt01_sampling_budgets.png", bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        print(json.dumps(build(), indent=1)[:3000])
    plot()
