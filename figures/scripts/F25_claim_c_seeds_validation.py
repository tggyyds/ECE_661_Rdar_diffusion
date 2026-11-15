"""F25 — Claim C, multi-seed: Regression-S vs Tiny-S (x0/cosine) on the SAME validation frames, per seed and pooled.

Request (user, 2026-11-12): for each completed seed compare Regression-S and Tiny-S on exactly matched validation frames
(OR-Chamfer, OR-F@0.25, OR-IoU, OR-HD95, range MAE, UPF); report fixed tau = 0.5 separately from tuned thresholds; after
three seeds report per-seed results, mean and variability across seeds, paired comparisons on matched frame IDs, and
uncertainty that combines sequence clusters and seeds (frames are NOT treated as independent observations).
VALIDATION only; the test split stays locked. A non-significant difference is NOT evidence of equivalence (no margin).

Sources (per seed s; a seed is used only if BOTH models have its 512-frame evaluation):
  seed 0: results/batch_d2/regs_*        (J6 s0, resumed 6300 -> 30k)    results/c3/tiny30000_*            (J4 s0, 30k)
  seed 1: results/batch_e1r/regs_s1_*    results/batch_e1r/tinys_s1_*  (E1 recovery session; results/batch_e1 = guard-stopped step-1100 run, excluded)
  seed 2: results/batch_e2_rs/regs_s2_*  results/batch_e2_ts/tinys_s2_*  (parallel split; or both in results/batch_e2)
Threshold rules (F22 protocol, unchanged): tau grid 0.30-0.70; per model AND seed
  tau_0.5_fixed            : tau = 0.5 everywhere (512 frames; held-out frames)
  tau_loso                 : 512 frames, each sequence scored at the tau maximizing mean OR-F on the other sequences
  tau_star_from_val512     : tau* = argmax mean OR-F on the 512 frames, applied to the held-out validation frames
Uncertainty:
  per seed : paired sequence-level bootstrap (resample the 8 validation sequences; 2000 resamples)
  pooled   : two-stage bootstrap — resample sequences (clusters, shared by both models: paired) AND, independently per
             model, resample its seeds with replacement; the statistic is the difference of seed-averaged frame metrics.
             Also reported: sequence-only and seed-only components. With 3 seeds the seed resampling is coarse; the
             between-seed SD is reported next to every pooled value.
Claim C (REVISED_RESEARCH_PLAN §1, pre-registered): diffusion better on >= 1 of {Chamfer, HD95, boundary-region error}
beyond seed variability (sequence-level paired bootstrap 95 % CI excludes 0) OR informative uncertainty. This figure
covers Chamfer and HD95 only; boundary-region error and the uncertainty arm are separate (CLAIM_C_PROTOCOL_ADDENDUM.md).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import split_mode as SM  # noqa: E402  (validation by default; ECE661_SPLIT=test -> frozen-threshold test analysis)
import style  # noqa: E402

_spec = importlib.util.spec_from_file_location("F22", Path(__file__).with_name("F22_tinys_vs_sd2_validation.py"))
F22 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F22)

R = common.ROOT / "results"
SEEDS = {  # seed: {model: (root, dir512, dirfull, dirctrl, cfg)}
    0: {"regs": (R / "batch_d2", "regs_val512", "regs_valfull", "regs_val512_controls", "regression"),
        "tiny_ddim1": (R / "c3", "tiny30000_val512", "tiny30000_valfull", "tiny30000_val512_controls", "ddim1"),
        "tiny_ddim5": (R / "c3", "tiny30000_val512", "tiny30000_valfull", None, "ddim5")},
}
def _root(cands, d):  # first results dir that holds eval dir d (E2 ran split: batch_e2_rs / batch_e2_ts, or one batch_e2)
    return next((R / c for c in cands if (R / c / d).exists()), R / cands[0])


for _s, _rs, _ts in ((1, ["batch_e1r"], ["batch_e1r"]), (2, ["batch_e2_rs", "batch_e2"], ["batch_e2_ts", "batch_e2"])):
    _r, _t = _root(_rs, f"regs_s{_s}_val512"), _root(_ts, f"tinys_s{_s}_val512")
    SEEDS[_s] = {"regs": (_r, f"regs_s{_s}_val512", f"regs_s{_s}_valfull", f"regs_s{_s}_val512_controls", "regression"),
                 "tiny_ddim1": (_t, f"tinys_s{_s}_val512", f"tinys_s{_s}_valfull", f"tinys_s{_s}_val512_controls", "ddim1"),
                 "tiny_ddim5": (_t, f"tinys_s{_s}_val512", f"tinys_s{_s}_valfull", None, "ddim5")}
LABEL = {"regs": "Regression-S", "tiny_ddim1": "Tiny-S DDIM-1", "tiny_ddim5": "Tiny-S DDIM-5"}
METRICS = ["OR_CD", "OR_F", "OR_IoU", "OR_HD95", "range_MAE_m", "UPF"]
MLAB = {"OR_CD": "OR-Chamfer (m) ↓", "OR_F": "OR-F@0.25 ↑", "OR_IoU": "OR-IoU ↑", "OR_HD95": "OR-HD95 (m) ↓",
        "range_MAE_m": "range MAE (m) ↓", "UPF": "UPF ↓"}
LOWER_BETTER = {"OR_CD", "OR_HD95", "range_MAE_m", "UPF"}
CLAIM_C_METRICS = ["OR_CD", "OR_HD95"]  # + boundary-region error (separate, pending addendum approval)
COMPARE = [("regs", "tiny_ddim1"), ("regs", "tiny_ddim5")]  # diff = Tiny-S - Regression-S (primary: DDIM-1)
RULES = ["tau_0.5_fixed:val512", "tau_loso:val512", "tau_0.5_fixed:heldout", "tau_star_from_val512:heldout"]
NB = 2000

FIG = {"id": SM.fig_id("F25"), "slug": "claim_c_seeds_" + SM.SPLIT,
       "title": f"Claim C, multi-seed: Regression-S vs Tiny-S on the same {SM.SPLIT} frames",
       "kind": "measured", "status": "final",
       "sources": [str(SM.RT / "eval") + "/*"] if SM.TEST else
                  ["results/batch_d2/regs_*", "results/c3/tiny30000_*", "results/batch_e1r/*", "results/batch_e2*/*"]}
DATA_SEED = SM.data("F25_per_seed.csv")
DATA_POOL = SM.data("F25_across_seeds.csv")
DATA_DIFF = SM.data("F25_paired_diff.csv")
DATA_TAU = SM.data("F25_tau.json")
DATA_STAB = SM.data("F25_seed_stability.csv")
if SM.TEST:  # one-time test outputs (FINAL_TEST_PROTOCOL.md §7): <RT>/eval/<key>/per_frame_<cfg>_correct.csv
    SEEDS = {s: {"regs": (SM.RT / "eval", None, f"regs_s{s}", None, "regression"),
                 "tiny_ddim1": (SM.RT / "eval", None, f"tinys_s{s}", None, "ddim1"),
                 "tiny_ddim5": (SM.RT / "eval", None, f"tinys_s{s}", None, "ddim5")} for s in (0, 1, 2)}
    FROZEN_KEY = {"regs": "regs_s{}", "tiny_ddim1": "tinys_s{}", "tiny_ddim5": "tinys_s{}"}


def _rows(root, d, cfg, radar="correct"):
    fn = root / d / f"per_frame_{cfg}_{radar}.csv"
    if not fn.exists():
        return None
    by = {}
    for r in csv.DictReader(open(fn)):
        by.setdefault(float(r["tau"]), {})[(r["sequence"], r["frame"])] = r
    return by


def _select_test(seed_spec):
    """Test: tau* FROZEN from validation (freeze file), every test frame scored; no selection, no LOSO."""
    out, taus, keys = {}, {}, None
    for m, (root, _d512, dfull, _, cfg) in seed_spec.items():
        full = _rows(root, dfull, cfg)
        if full is None:
            return None, None
        seed = int(dfull.rsplit("_s", 1)[1])
        t_star = SM.frozen_tau(FROZEN_KEY[m].format(seed), cfg if m != "regs" else "regression")
        if t_star not in full or 0.5 not in full:
            raise RuntimeError(f"{root / dfull}: frozen tau {t_star} or 0.5 missing from the test outputs")
        ks = set(full[0.5])
        if keys is None:
            keys = ks
        elif ks != keys:
            raise RuntimeError(f"{root / dfull}: test frame set differs from the other model")
        out[m] = {"tau_0.5_fixed:heldout": full[0.5], "tau_star_from_val512:heldout": full[t_star]}
        taus[m] = {"tau_star": t_star, "loso": {}}
    return out, taus


def _select(seed_spec):
    """-> {model: {rule: {frame_key: row}}}, tau info; raises if frame sets or tau grid differ (no silent mismatch)."""
    if SM.TEST:
        return _select_test(seed_spec)
    out, taus, sel_keys = {}, {}, None
    for m, (root, d512, dfull, _, cfg) in seed_spec.items():
        by = _rows(root, d512, cfg)
        if by is None:
            return None, None
        if sorted(by) != F22.TAU_GRID:
            raise RuntimeError(f"{root / d512}: tau grid {sorted(by)} != registered {F22.TAU_GRID}")
        ks = set(by[0.5])
        if sel_keys is None:
            sel_keys = ks
        elif ks != sel_keys:
            raise RuntimeError(f"{root / d512}: 512-frame selection set differs from the other model")
        t_star = F22._argmax_tau(by)
        loso, loso_t = F22._loso(by)
        out[m] = {"tau_0.5_fixed:val512": by[0.5], "tau_loso:val512": loso}
        taus[m] = {"tau_star": t_star, "loso": loso_t}
        full = _rows(root, dfull, cfg)
        if full is not None:
            out[m]["tau_0.5_fixed:heldout"] = {k: v for k, v in full[0.5].items() if k not in sel_keys}
            out[m]["tau_star_from_val512:heldout"] = {k: v for k, v in full[t_star].items() if k not in sel_keys}
    return out, taus


def _vec(rows, keys, metric):
    return np.array([float(rows[k][metric]) if rows[k].get(metric) not in ("", "nan", None) else np.nan for k in keys])


def _seq_sums(v, seq_idx, n_seq):
    ok = np.isfinite(v)
    return (np.bincount(seq_idx[ok], v[ok], minlength=n_seq), np.bincount(seq_idx[ok], minlength=n_seq).astype(float))


def _two_stage(T, Rg, seq_idx, n_seq, mode, rng):
    """T, Rg: [n_seed, n_frame] metric matrices on identical frames. mode: both | seq | seed. Returns bootstrap diffs."""
    nt, nr = T.shape[0], Rg.shape[0]
    d_all = []
    sT = [_seq_sums(T[i], seq_idx, n_seq) for i in range(nt)]
    sR = [_seq_sums(Rg[i], seq_idx, n_seq) for i in range(nr)]
    for _ in range(NB):
        st = rng.integers(0, nt, nt) if mode in ("both", "seed") else np.arange(nt)
        sr = rng.integers(0, nr, nr) if mode in ("both", "seed") else np.arange(nr)
        sq = rng.integers(0, n_seq, n_seq) if mode in ("both", "seq") else np.arange(n_seq)
        mt = np.mean([sT[i][0][sq].sum() / max(1.0, sT[i][1][sq].sum()) for i in st])
        mr = np.mean([sR[i][0][sq].sum() / max(1.0, sR[i][1][sq].sum()) for i in sr])
        d_all.append(mt - mr)
    return np.array(d_all)


def build():
    common.require(*([SM.RT / "eval" / "regs_s0", SM.RT / "eval" / "tinys_s0"] if SM.TEST else
                     [R / "batch_d2/regs_val512", R / "c3/tiny30000_val512"]))
    per_seed, sel, tau_info = [], {}, {}
    for s, spec in SEEDS.items():
        o, t = _select(spec)
        if o is not None:
            sel[s], tau_info[s] = o, t
    seeds = sorted(sel)
    # ---- per seed: absolute values and paired differences ---------------------------------------------------------
    diffs = []
    for s in seeds:
        for m, rules in sel[s].items():
            for rule, rows in rules.items():
                rr = list(rows.values())
                row = {"seed": s, "model": m, "label": LABEL[m], "rule": rule, "frames": len(rr), "OR_IoU_micro": F22._micro_iou(rr)}
                for k in METRICS:
                    row[k] = F22._mean(rr, k)
                    row[k + "_lo"], row[k + "_hi"] = F22._seq_ci([float(r[k]) for r in rr], [r["sequence"] for r in rr], NB)
                per_seed.append(row)
        for a, b in COMPARE:
            for rule in RULES:
                if rule not in sel[s].get(a, {}) or rule not in sel[s].get(b, {}):
                    continue
                A, B = sel[s][a][rule], sel[s][b][rule]
                keys = sorted(set(A) & set(B))
                if len(keys) != len(A) or len(keys) != len(B):
                    raise RuntimeError(f"seed {s} {rule}: frame sets differ ({len(A)} vs {len(B)})")
                for k in METRICS:
                    mean, lo, hi, _ = F22._paired_diff(A, B, keys, k, NB)
                    diffs.append({"scope": f"seed {s}", "seeds": str(s), "rule": rule, "reference": a, "compared": b, "metric": k,
                                  "frames": len(keys), "ref_mean": F22._mean([A[x] for x in keys], k),
                                  "cmp_mean": F22._mean([B[x] for x in keys], k), "diff_cmp_minus_ref": mean,
                                  "ci_lo": lo, "ci_hi": hi, "ci_method": "paired sequence bootstrap (8 sequences)"})
    # ---- across seeds -------------------------------------------------------------------------------------------
    pool = []
    for m in LABEL:
        for rule in RULES:
            vals = {k: [r[k] for r in per_seed if r["model"] == m and r["rule"] == rule] for k in METRICS}
            n = len(vals["OR_CD"])
            if not n:
                continue
            row = {"model": m, "label": LABEL[m], "rule": rule, "n_seeds": n,
                   "seeds": ",".join(str(r["seed"]) for r in per_seed if r["model"] == m and r["rule"] == rule)}
            for k in METRICS:
                v = np.array(vals[k], float)
                row[k + "_mean"], row[k + "_sd"] = float(v.mean()), float(v.std(ddof=1)) if n > 1 else float("nan")
                row[k + "_min"], row[k + "_max"] = float(v.min()), float(v.max())
            pool.append(row)
    for a, b in COMPARE:
        for rule in RULES:
            ss = [s for s in seeds if rule in sel[s].get(a, {}) and rule in sel[s].get(b, {})]
            if len(ss) < 2:
                continue
            keys = sorted(set.intersection(*[set(sel[s][a][rule]) & set(sel[s][b][rule]) for s in ss]))
            if any(len(sel[s][a][rule]) != len(keys) or len(sel[s][b][rule]) != len(keys) for s in ss):
                raise RuntimeError(f"{rule}: frame sets differ across seeds")
            seqs = sorted({k[0] for k in keys})
            seq_idx = np.array([seqs.index(k[0]) for k in keys])
            for k in METRICS:
                T = np.stack([_vec(sel[s][b][rule], keys, k) for s in ss])
                Rg = np.stack([_vec(sel[s][a][rule], keys, k) for s in ss])
                point = float(np.nanmean(T.mean(0) - Rg.mean(0))) if not np.isnan(T).any() else float(np.nanmean(T) - np.nanmean(Rg))
                per = [float(np.nanmean(T[i]) - np.nanmean(Rg[i])) for i in range(len(ss))]
                ci = {}
                for mode in ("both", "seq", "seed"):
                    bs = _two_stage(T, Rg, seq_idx, len(seqs), mode, np.random.default_rng(0))
                    ci[mode] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
                diffs.append({"scope": "pooled", "seeds": ",".join(map(str, ss)), "rule": rule, "reference": a, "compared": b,
                              "metric": k, "frames": len(keys), "ref_mean": float(np.nanmean(Rg)), "cmp_mean": float(np.nanmean(T)),
                              "diff_cmp_minus_ref": point, "ci_lo": ci["both"][0], "ci_hi": ci["both"][1],
                              "ci_method": "two-stage bootstrap: sequences (paired) x seeds (per model)",
                              "ci_seq_only_lo": ci["seq"][0], "ci_seq_only_hi": ci["seq"][1],
                              "ci_seed_only_lo": ci["seed"][0], "ci_seed_only_hi": ci["seed"][1],
                              "between_seed_sd_of_diff": float(np.std(per, ddof=1)), "per_seed_diffs": ";".join(f"{x:+.5f}" for x in per)})
    for d in diffs:
        better = (d["ci_hi"] < 0) if d["metric"] in LOWER_BETTER else (d["ci_lo"] > 0)
        worse = (d["ci_lo"] > 0) if d["metric"] in LOWER_BETTER else (d["ci_hi"] < 0)
        d["significance"] = "Tiny-S better" if better else ("Tiny-S worse" if worse else "CI includes 0 (not evidence of equivalence)")
        d["claim_c_metric"] = d["metric"] in CLAIM_C_METRICS
    # ---- seed stability: same model, seed s - seed 0, on matched frames (deliverable: seed 0 vs seed 1) ----------
    stab = []
    for s in [x for x in seeds if x != 0 and 0 in sel]:
        for m in LABEL:
            for rule in RULES:
                if rule not in sel[0].get(m, {}) or rule not in sel[s].get(m, {}):
                    continue
                A, B = sel[0][m][rule], sel[s][m][rule]
                keys = sorted(set(A) & set(B))
                if len(keys) != len(A) or len(keys) != len(B):
                    raise RuntimeError(f"{m} {rule}: seed 0 / seed {s} frame sets differ ({len(A)} vs {len(B)})")
                for k in METRICS:
                    mean, lo, hi, _ = F22._paired_diff(A, B, keys, k, NB)
                    stab.append({"model": m, "label": LABEL[m], "rule": rule, "seed_ref": 0, "seed_cmp": s, "metric": k,
                                 "frames": len(keys), "seed0_mean": F22._mean([A[x] for x in keys], k),
                                 "seed_cmp_mean": F22._mean([B[x] for x in keys], k), "diff_cmp_minus_seed0": mean,
                                 "ci_lo": lo, "ci_hi": hi, "ci_method": "paired sequence bootstrap (8 sequences)",
                                 "ci_excludes_0": bool(lo > 0 or hi < 0)})
    for fn, rows in ((DATA_SEED, per_seed), (DATA_POOL, pool), (DATA_DIFF, diffs), (DATA_STAB, stab)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    DATA_TAU.write_text(json.dumps({"tau_grid": F22.TAU_GRID, "seeds": seeds,
                                    "tau": {str(s): {m: {"tau_star": v["tau_star"], "loso": v["loso"]} for m, v in t.items()}
                                            for s, t in tau_info.items()}}, indent=2))


def plot():
    common.require(DATA_SEED, DATA_DIFF)
    S = list(csv.DictReader(open(DATA_SEED)))
    D = list(csv.DictReader(open(DATA_DIFF)))
    C = style.OKABE_ITO
    col = {"regs": C["orange"], "tiny_ddim1": C["blue"], "tiny_ddim5": C["sky"]}
    main_rule = "tau_star_from_val512:heldout" if any(r["rule"] == "tau_star_from_val512:heldout" for r in S) else "tau_loso:val512"
    fixed_rule = "tau_0.5_fixed:heldout" if main_rule.endswith("heldout") else "tau_0.5_fixed:val512"
    seeds = sorted({int(r["seed"]) for r in S})
    fig, ax = plt.subplots(3, len(METRICS), figsize=(style.FULL_W, 4.6))
    for j, k in enumerate(METRICS):
        a = ax[0, j]
        for i, m in enumerate(LABEL):
            v = [(int(r["seed"]), float(r[k])) for r in S if r["model"] == m and r["rule"] == main_rule]
            if not v:
                continue
            xs = i + np.linspace(-0.18, 0.18, max(1, len(seeds)))[: len(v)]
            a.scatter(xs, [y for _, y in v], s=9, color=col[m], zorder=3)
            a.hlines(np.mean([y for _, y in v]), i - 0.3, i + 0.3, color=col[m], lw=1.2)
        a.set_xticks(range(len(LABEL)))
        a.set_xticklabels(["Regr.-S", "DDIM-1", "DDIM-5"], fontsize=5, rotation=30)
        a.set_title(MLAB[k], fontsize=6)
        for row, rule in ((1, main_rule), (2, fixed_rule)):
            a = ax[row, j]
            rr = [d for d in D if d["rule"] == rule and d["metric"] == k and d["compared"] == "tiny_ddim1"]
            items = [d for d in rr if d["scope"] != "pooled"] + [d for d in rr if d["scope"] == "pooled"]
            for y, d in enumerate(items):
                m_, lo, hi = float(d["diff_cmp_minus_ref"]), float(d["ci_lo"]), float(d["ci_hi"])
                a.errorbar(m_, y, xerr=[[m_ - lo], [hi - m_]], fmt="D" if d["scope"] == "pooled" else "o", ms=3,
                           color="black" if d["scope"] == "pooled" else col["tiny_ddim1"], capsize=1.5, lw=0.8)
            a.axvline(0, color="grey", lw=0.6)
            a.set_yticks(range(len(items)))
            a.set_yticklabels([d["scope"] for d in items] if j == 0 else [], fontsize=5)
            a.set_ylim(-0.6, len(items) - 0.4)
            a.tick_params(axis="x", labelsize=4.5, labelrotation=35)
            a.xaxis.set_major_locator(plt.MaxNLocator(nbins=3, symmetric=False))
            if j == 0:
                a.set_ylabel(("Δ tuned τ*" if row == 1 else "Δ fixed τ 0.5") + "\nTiny-S DDIM-1 − Regr.-S", fontsize=5.5)
    ax[0, 0].set_ylabel("per seed (dots),\nmean (bar)", fontsize=5.5)
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA_SEED, DATA_POOL, DATA_DIFF, DATA_TAU], SM.caption(
                        f"VALIDATION results (not test). Seeds: {', '.join(map(str, seeds))}. Top: each model's value per training "
                        f"seed (dots) and the seed mean (bar), rule {main_rule}. Middle and bottom: paired difference Tiny-S "
                        "DDIM-1 minus Regression-S on identical frames, per seed (95 % paired sequence-level bootstrap CI, 8 "
                        "validation sequences) and pooled (diamond; two-stage bootstrap over sequences and seeds), with the tuned "
                        f"threshold ({main_rule}) and the fixed tau = 0.5 ({fixed_rule}). For lower-is-better metrics a negative "
                        "difference favours Tiny-S. A CI that includes 0 is not evidence of equivalence (no equivalence margin "
                        "was defined). Claim C also counts boundary-region error and an uncertainty arm, which are not shown.",
                        [("VALIDATION results (not test). ", ""), ("validation sequences", "test sequences"),
                         (f"tuned threshold ({main_rule})", f"threshold frozen from validation ({main_rule})")]))
    plt.close(fig)
    return man
