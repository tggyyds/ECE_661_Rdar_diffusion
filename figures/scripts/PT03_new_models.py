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
    S.apply(7)
    C = S.C
    rows = list(csv.DictReader(open(DATA / "PT03_new_models.csv")))
    cfgs = ["ddim1", "ddim2", "ddim5", "ddim10", "ddim50", "ddpm1000"]
    xpos = [0, 1, 2, 3, 4, 5.6]
    lines = [("ref", "x$_0$, cosine (frozen)", C["tiny_s"], "o"), ("eps_cos", "ε, cosine", C["sd2"], "s"),
             ("x0_lin", "x$_0$, linear", C["tiny_l"], "^")]
    fig, axs = plt.subplots(1, 3, figsize=(S.SUPPWIDTH, 1.8))
    for ax, (m, lab, better) in zip(axs, [("OR_CD", "OR-Chamfer (m)", -1), ("OR_F", "OR-F@0.25", 1), ("range_MAE_m", "range MAE (m)", -1)]):
        for key, name, col, mk in lines:
            src = "eps_cos" if key == "ref" else key
            ys = []
            for c in cfgs:
                r = [x for x in rows if x["config"] == c and x["metric"] == m and x["comparison"] == f"{src} - x0_cos (s1)"][0]
                ys.append(float(r["ref_mean" if key == "ref" else "new_mean"]))
            ax.plot(xpos, ys, color=col, lw=1.0, marker=mk, ms=3.6, mec="white", mew=0.4, label=name)
        ax.set_xticks(xpos), ax.set_xticklabels(["1", "2", "5", "10", "50", "DDPM"]), ax.set_xlim(-0.4, 6.1)
        ax.set_title(f"{lab} {'↑' if better > 0 else '↓'}", pad=3)
        ax.grid(axis="x", visible=False)
        ax.locator_params(axis="y", nbins=4)
    fig.tight_layout(w_pad=1.2)
    fig.align_ylabels(axs)
    yb = S.shared_xlabel(fig, axs, "sampling steps (network calls)")
    h, l = axs[0].get_legend_handles_labels()
    S.legend_below(fig, h, l, ncol=3, y=yb - 0.02)
    S.tag(fig, "post-test supplementary · validation only · Tiny-S training seed 1 · 4 664 held-out frames · same z$_T$")
    S.save(fig, "supp_pt03_eps_lin")


def plot_temporal():
    """supp_pt04_temporal (post-test, validation only): mean OR-CD per inference input of the input-aligned temporal model
    vs the three frozen single-frame Tiny-S seeds, and the paired OR-CD change vs single-frame s1 by ego-motion tertile.
    Reads only figures/data/PT03_new_models.csv/.json."""
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_style as S
    S.apply(7)
    C = S.C
    rows = list(csv.DictReader(open(DATA / "PT03_new_models.csv")))
    meta = json.load(open(DATA / "PT03_new_models.json"))
    fz = meta["frozen_tinys_heldout_means_by_seed"]

    def row(comp, cfg, met):
        return [r for r in rows if r["comparison"] == comp and r["config"] == cfg and r["metric"] == met][0]

    fig, axs = plt.subplots(1, 2, figsize=(S.SUPPWIDTH, 1.9), gridspec_kw={"width_ratios": [1.25, 1]})
    # (left) mean OR-CD per input, DDIM-1 filled / DDIM-5 open
    ax = axs[0]
    labels = ["single-frame s0", "single-frame s1", "single-frame s2", "temporal, past unwarped", "temporal, past dropped",
              "temporal, aligned"]
    for k, cfg in enumerate(["ddim1", "ddim5"]):
        vals = [fz[f"s{i}:{cfg}"]["OR_CD"] for i in range(3)]
        vals += [float(row("temporal-input aligned - temporal model, noalign input", cfg, "OR_CD")["ref_mean"]),
                 float(row("temporal-input aligned - temporal model, single input", cfg, "OR_CD")["ref_mean"]),
                 float(row("temporal-input aligned - single-frame Tiny-S s1 (frozen)", cfg, "OR_CD")["new_mean"])]
        for j, v in enumerate(vals):
            col = C["tiny_s"] if j < 3 else ("#2B2B2B" if j == 5 else C["cfar"])
            y = len(vals) - 1 - j + (0.12 if k == 0 else -0.12)
            ax.plot(v, y, marker="o", ms=4.2, ls="none", color=col, mfc=col if k == 0 else "white", mew=1.0,
                    label=("DDIM-1" if k == 0 else "DDIM-5") if j == 5 else None)
    ax.set_yticks(range(6)), ax.set_yticklabels(labels[::-1])
    ax.axhline(2.5, color="#CCCCCC", lw=0.6)
    ax.set_xlabel("OR-Chamfer (m) ↓")
    ax.set_title("mean over 4 664 held-out frames", pad=3)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    # (right) paired change vs single-frame s1 by ego-motion tertile, DDIM-1
    ax = axs[1]
    cuts = meta["motion_tertile_cuts_m_train"]
    items = [("all frames", row("temporal-input aligned - single-frame Tiny-S s1 (frozen)", "ddim1", "OR_CD"))]
    names = [f"slow (< {cuts[0]:.2f} m)", f"medium ({cuts[0]:.2f}–{cuts[1]:.2f} m)", f"fast (> {cuts[1]:.2f} m)"]
    for t in range(3):
        items.append((names[t], row(f"temporal-input aligned - single-frame s1, ego-motion tertile {t}", "ddim1", "OR_CD")))
    for j, (name, r) in enumerate(items):
        y = len(items) - 1 - j
        d, lo, hi = float(r["diff"]), float(r["lo"]), float(r["hi"])
        col = "#2B2B2B" if j == 0 else C["tiny_s"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.3, solid_capstyle="round")
        ax.plot(d, y, marker="D" if j == 0 else "o", ms=4.2, color=col, mec="white", mew=0.5, ls="none")
    ax.axvline(0, color="#444444", lw=0.6)
    ax.axhline(2.5, color="#CCCCCC", lw=0.6)
    ax.set_yticks(range(len(items))), ax.set_yticklabels([n for n, _ in items][::-1])
    ax.set_xlim(-0.03, 0.005)
    ax.set_xlabel("Δ OR-Chamfer vs single-frame s1 (m)")
    ax.set_title("temporal (aligned) − single-frame, DDIM-1", pad=3)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    S.tag(fig, "post-test supplementary · validation only · one training seed · paired sequence-bootstrap 95 % CI")
    S.save(fig, "supp_pt04_temporal")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        main()
    plot()
    plot_temporal()
