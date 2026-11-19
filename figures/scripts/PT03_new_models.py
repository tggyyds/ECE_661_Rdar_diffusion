"""PT03 — POST-TEST SUPPLEMENTARY (validation only, single training seed 1): eps-prediction, linear schedule and temporal
conditioning vs the frozen Tiny-S x0/cosine seed 1 (protocol §3-§5). Paired on identical held-out frames (4 664) with the
same z_T; 95 % percentile sequence bootstrap (2 000 resamples, 8 sequences). No multiplicity correction (descriptive).
Inputs: results/posttest/eval_{eps,lin}_s1, eval_tmp3_s1_<mode>, reference results/posttest/sampling_s1 (x0-cos s1).
Selection rule (protocol §3): each model's headline budget = max mean OR-F on the 512 selection frames at tau* 0.70.
Ego-motion strata (protocol §5): translation between t-2 and t from the oracle poses; tertile cut-offs from TRAIN frames.
Outputs: figures/data/PT03_*.csv/json, report/figures/supp_pt03_*.pdf
"""
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "results/posttest"
DATA = ROOT / "figures/data"
OUTF = ROOT / "report/figures"
DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
METRICS = ["OR_CD", "OR_F", "OR_IoU", "OR_HD95", "range_MAE_m", "UPF"]
CFGS = ["ddim1", "ddim2", "ddim5", "ddim10", "ddim50", "ddpm1000"]
NB = 2000


def load(d, cfg, tau=0.7):
    out = {}
    for f in glob.glob(str(d / f"per_frame_{cfg}_shard*.csv")):
        for r in csv.DictReader(open(f)):
            if abs(float(r["tau"]) - tau) < 1e-6:
                out[(r["sequence"], r["frame"])] = {m: float(r[m]) for m in METRICS}
    return out


def sel():
    return {(r["sequence"], r["frame"]) for r in csv.DictReader(open(ROOT / "results/c3/tiny30000_val512/per_frame_ddim1_correct.csv"))}


def boot_diff(a, b, keys, m, seed=20261116):
    seqs = sorted({k[0] for k in keys})
    by = {q: np.array([a[k][m] - b[k][m] for k in keys if k[0] == q]) for q in seqs}
    point = float(np.concatenate(list(by.values())).mean())
    rng = np.random.default_rng(seed)
    bs = [np.concatenate([by[q] for q in rng.choice(seqs, len(seqs))]).mean() for _ in range(NB)]
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def motion_strata(keys):
    tr = json.load(open(DS / "splits.json"))["sequences"]["train"]
    def mot(seq, i):
        z = np.load(DS / seq / "radar_poses.npz")
        W, ok = z["world_from_radar"], z["pose_interpolation_valid"]
        return [np.linalg.norm((np.linalg.inv(W[j - 2]) @ W[j])[:3, 3]) if j >= 2 and ok[j] and ok[j - 2] else np.nan for j in i]
    train_m = []
    for s in sorted(tr):
        n = len(np.load(DS / s / "radar_poses.npz")["sample_indices"])
        train_m += mot(s, range(n))
    cuts = np.nanpercentile(train_m, [100 / 3, 200 / 3])
    cache, out = {}, {}
    for s, f in keys:
        if s not in cache:
            n = len(np.load(DS / s / "radar_poses.npz")["sample_indices"])
            cache[s] = mot(s, range(n))
        v = cache[s][int(f)]
        out[(s, f)] = None if not np.isfinite(v) else int(np.searchsorted(cuts, v))
    return cuts, out


def main():
    S = sel()
    ref = {c: load(P / "sampling_s1", c) for c in CFGS}
    rows, meta = [], {"POST_TEST_SUPPLEMENTARY": True, "validation_only": True, "single_training_seed": 1}
    # (1) eps and linear vs x0-cos s1, every budget
    for name, d in (("eps_cos", P / "eval_eps_s1"), ("x0_lin", P / "eval_lin_s1")):
        if not d.exists():
            continue
        new = {c: load(d, c) for c in CFGS}
        sel_f = {}
        for c in CFGS:
            keys = sorted((set(new[c]) & set(ref[c])) - S)
            for m in METRICS:
                p, lo, hi = boot_diff(new[c], ref[c], keys, m)
                rows.append({"comparison": f"{name} - x0_cos (s1)", "config": c, "metric": m, "frames": len(keys),
                             "new_mean": np.mean([new[c][k][m] for k in keys]), "ref_mean": np.mean([ref[c][k][m] for k in keys]),
                             "diff": p, "lo": lo, "hi": hi})
            sel_f[c] = float(np.mean([new[c][k]["OR_F"] for k in S if k in new[c]]))
        best = max(sel_f, key=sel_f.get)
        meta[f"{name}_selected_budget"] = {"rule": "max mean OR-F on 512 selection frames, tau 0.70", "selection_OR_F": sel_f, "best": best}
    sel_ref = {c: float(np.mean([ref[c][k]["OR_F"] for k in S if k in ref[c]])) for c in CFGS}
    meta["x0_cos_s1_selected_budget"] = {"selection_OR_F": sel_ref, "best": max(sel_ref, key=sel_ref.get)}
    # (2) temporal: aligned vs frozen single-frame s1, vs repeat / noalign / single (inference ablations).
    #     "temporal" = PT-B (feature-space warp, 1 395 steps); "temporal-input" = PT-E (input-space alignment, full run)
    for tag, prefix in (("temporal", "eval_tmp3_s1"), ("temporal-input", "eval_tmp3i_s1")):
        tmp = {m: {c: load(P / f"{prefix}_{m}", c) for c in ("ddim1", "ddim5")} for m in ("aligned", "repeat", "noalign", "single")
               if (P / f"{prefix}_{m}").exists()}
        if "aligned" not in tmp:
            continue
        for c in ("ddim1", "ddim5"):
            for other, b in [("single-frame Tiny-S s1 (frozen)", ref[c])] + [(f"temporal model, {m} input", tmp[m][c]) for m in tmp if m != "aligned"]:
                keys = sorted((set(tmp["aligned"][c]) & set(b)) - S)
                for m in METRICS:
                    p, lo, hi = boot_diff(tmp["aligned"][c], b, keys, m)
                    rows.append({"comparison": f"{tag} aligned - {other}", "config": c, "metric": m, "frames": len(keys),
                                 "new_mean": np.mean([tmp["aligned"][c][k][m] for k in keys]), "ref_mean": np.mean([b[k][m] for k in keys]),
                                 "diff": p, "lo": lo, "hi": hi})
        keys = sorted((set(tmp["aligned"]["ddim1"]) & set(ref["ddim1"])) - S)
        cuts, strata = motion_strata(keys)
        meta["motion_tertile_cuts_m_train"] = [float(x) for x in cuts]
        for t in (0, 1, 2):
            kk = [k for k in keys if strata.get(k) == t]
            for m in ("OR_CD", "OR_F", "range_MAE_m"):
                p, lo, hi = boot_diff(tmp["aligned"]["ddim1"], ref["ddim1"], kk, m)
                rows.append({"comparison": f"{tag} aligned - single-frame s1, ego-motion tertile {t}", "config": "ddim1",
                             "metric": m, "frames": len(kk), "new_mean": np.mean([tmp['aligned']['ddim1'][k][m] for k in kk]),
                             "ref_mean": np.mean([ref['ddim1'][k][m] for k in kk]), "diff": p, "lo": lo, "hi": hi})
    DATA.mkdir(exist_ok=True)
    with open(DATA / "PT03_new_models.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for f in sorted(glob.glob(str(P / "tpu_pt*/latency_*.json"))):
        meta[f"latency:{Path(f).parent.name}/{Path(f).name}"] = {k: v.get("median_ms") for k, v in json.load(open(f)).items() if isinstance(v, dict) and "median_ms" in v}
    for run in ("pt_tinys_eps_cos_s1", "pt_tinys_x0_lin_s1", "pt_tinys_tmp3_s1", "pt_tinys_tmp3i_full_s1"):
        fm = sorted(glob.glob(str(P / f"tpu_pt*/runs/{run}/final_metrics.json")))
        if fm:
            meta[f"train:{run}"] = json.load(open(fm[-1]))
    sp = {}  # frozen Tiny-S seed spread on the same held-out frames (context for the single-seed temporal comparison)
    for sd in ("s0", "s1", "s2"):
        for c in ("ddim1", "ddim5"):
            x = load(P / f"sampling_{sd}", c)
            k = [q for q in x if q not in S]
            sp[f"{sd}:{c}"] = {m: float(np.mean([x[q][m] for q in k])) for m in ("OR_CD", "OR_F", "range_MAE_m")}
    meta["frozen_tinys_heldout_means_by_seed"] = sp
    (DATA / "PT03_new_models.json").write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps({k: v for k, v in meta.items() if "selected" in k or "train:" in k or "motion" in k}, indent=1, default=float)[:3000])


def plot():
    """supp_pt03_eps_lin: mean metric vs network calls for x0/cosine (frozen s1), eps/cosine and x0/linear (paper style)."""
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_style as S
    S.apply(6.8)
    C = S.C
    rows = list(csv.DictReader(open(DATA / "PT03_new_models.csv")))
    steps = {"ddim1": 1, "ddim2": 2, "ddim5": 5, "ddim10": 10, "ddim50": 50, "ddpm1000": 1000}
    lines = [("ref", "x$_0$, cosine (frozen)", C["tiny_s"], "o"), ("eps_cos", "ε, cosine", C["sd2"], "s"),
             ("x0_lin", "x$_0$, linear", C["tiny_l"], "^")]
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.8))
    for ax, (m, lab, better) in zip(axs, [("OR_CD", "OR-Chamfer (m)", -1), ("OR_F", "OR-F@0.25", 1), ("range_MAE_m", "range MAE (m)", -1)]):
        for key, name, col, mk in lines:
            src = "eps_cos" if key == "ref" else key
            ys = []
            for c in steps:
                r = [x for x in rows if x["config"] == c and x["metric"] == m and x["comparison"] == f"{src} - x0_cos (s1)"][0]
                ys.append(float(r["ref_mean" if key == "ref" else "new_mean"]))
            ax.plot(list(steps.values()), ys, color=col, lw=1.0, marker=mk, ms=3.4, mec="white", mew=0.4, label=name)
        ax.set_xscale("log")
        ax.set_xticks(list(steps.values())), ax.minorticks_off()
        ax.set_xticklabels(["1", "2", "5", "10", "50", "DDPM"])
        ax.set_title(f"{lab} {'↑' if better > 0 else '↓'}", fontsize=6.8, pad=3)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("network calls", fontsize=6.3, labelpad=1.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.2, frameon=False, handlelength=1.8, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.995, 0.995, "post-test supplementary · validation only · Tiny-S training seed 1 · 4 664 held-out frames · same z$_T$ · "
             "paired CIs in Table", ha="right", va="top", fontsize=5.4, color=C["muted"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.94), w_pad=0.9)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 250})):
        fig.savefig(OUTF / f"supp_pt03_eps_lin.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        main()
    plot()
