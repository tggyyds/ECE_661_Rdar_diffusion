"""F26 — Claim C, full rule (frozen protocol review/CLAIM_C_PROTOCOL_ADDENDUM.md, commit 4ff4b46): OR-Chamfer, OR-HD95,
boundary-region error (BR-MAE) and the uncertainty arm (Spearman rho, AUSE ratio), per seed and pooled, with
multiplicity analyses and the verdict categories of the addendum §4. VALIDATION only (held-out 4664 frames primary).

Inputs:
  results/claim_c/{regs,tinys_ddim1,tinys_ddim5}_s<seed>/per_frame_claimc.csv   (radar_ldm/scripts/claim_c_cpu.py)
  F25 frame selection / tau* (figures/scripts/F25_claim_c_seeds_validation.py) for OR-CD, OR-HD95 and BR-OccErr at tau*.
Statistics: per seed paired sequence-cluster bootstrap (8 sequences); pooled two-stage bootstrap (sequences x seeds);
2000 resamples, percentile CIs; two-sided bootstrap p = min(1, 2 min(P(<=0), P(>=0))), floor 1/2000.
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

_spec = importlib.util.spec_from_file_location("F25", Path(__file__).with_name("F25_claim_c_seeds_validation.py"))
F25 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F25)

CC = SM.RT / "claim_c" if SM.TEST else common.ROOT / "results/claim_c"
NB = 2000
DELTAS = ["0.5", "0.25", "1"]
PRIMARY_RULE = "tau_star_from_val512:heldout"
RHO_MIN, RATIO_MAX = 0.3, 0.8
FIG = {"id": SM.fig_id("F26"), "slug": "claim_c_full_" + SM.SPLIT,
       "title": "Claim C (full rule): geometry, boundary-region error and uncertainty — Tiny-S vs Regression-S",
       "kind": "measured", "status": "final", "sources": [str(CC) + "/*", "figures/data/F25T_*"] if SM.TEST else ["results/claim_c/*", "figures/data/F25_*"]}
D_SEED = SM.data("F26_per_seed.csv")
D_SEQ = SM.data("F26_per_sequence.csv")
D_TEST = SM.data("F26_tests.csv")
D_VERDICT = SM.data("F26_verdict.json")


def _load(name, seed):
    fn = CC / f"{name}_s{seed}" / "per_frame_claimc.csv"
    if not fn.exists():
        return None
    return {(r["sequence"], r["frame"]): r for r in csv.DictReader(open(fn))}


def _f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", "nan", None) else np.nan


def _seq_sums(v, seq_idx, n_seq):
    ok = np.isfinite(v)
    return np.bincount(seq_idx[ok], v[ok], minlength=n_seq), np.bincount(seq_idx[ok], minlength=n_seq).astype(float)


def _boot(T, Rg, seq_idx, n_seq, mode="both", seed=0):
    """Two-stage bootstrap of mean_seeds(T) - mean_seeds(Rg) (Rg None: single-model mean). NaNs = excluded frames."""
    rng = np.random.default_rng(seed)
    sT = [_seq_sums(T[i], seq_idx, n_seq) for i in range(T.shape[0])]
    sR = [_seq_sums(Rg[i], seq_idx, n_seq) for i in range(Rg.shape[0])] if Rg is not None else None
    out = np.empty(NB)
    for b in range(NB):
        sq = rng.integers(0, n_seq, n_seq) if mode in ("both", "seq") else np.arange(n_seq)
        st = rng.integers(0, len(sT), len(sT)) if mode in ("both", "seed") else np.arange(len(sT))
        mt = np.mean([sT[i][0][sq].sum() / max(1.0, sT[i][1][sq].sum()) for i in st])
        if sR is None:
            out[b] = mt
            continue
        sr = rng.integers(0, len(sR), len(sR)) if mode in ("both", "seed") else np.arange(len(sR))
        out[b] = mt - np.mean([sR[i][0][sq].sum() / max(1.0, sR[i][1][sq].sum()) for i in sr])
    return out


def _p2(bs):
    return float(min(1.0, max(1.0 / NB, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))


def _point(T, Rg=None):
    mt = np.mean([np.nanmean(t) for t in T])
    return float(mt if Rg is None else mt - np.mean([np.nanmean(r) for r in Rg]))


def _holm(ps):
    order = np.argsort(ps)
    m, rej, adj = len(ps), [False] * len(ps), [1.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    for i in range(m):
        rej[i] = adj[i] <= 0.05
    return adj, rej


def build():
    common.require(CC / "regs_s0/per_frame_claimc.csv", CC / "tinys_ddim1_s0/per_frame_claimc.csv")
    if SM.TEST and any(r["in_sel512"] != "0" for r in _load("regs", 0).values()):
        raise RuntimeError("test Claim C outputs flag selection frames; test mode has no selection subset")
    seeds = [s for s in F25.SEEDS if _load("regs", s) is not None and _load("tinys_ddim1", s) is not None]
    data, sel, tau = {}, {}, {}
    for s in seeds:
        data[s] = {m: _load(m, s) for m in ("regs", "tinys_ddim1", "tinys_ddim5")}
        o, t = F25._select(F25.SEEDS[s])
        sel[s], tau[s] = o, t
    # held-out frame keys (identical across models and seeds; checked)
    held = None
    for s in seeds:
        for m in ("regs", "tinys_ddim1"):
            ks = sorted(k for k, r in data[s][m].items() if r["in_sel512"] == "0")
            if held is None:
                held = ks
            elif ks != held:
                raise RuntimeError(f"held-out frame set differs (seed {s}, {m})")
    seqs = sorted({k[0] for k in held})
    seq_idx = np.array([seqs.index(k[0]) for k in held])
    per_seed, per_seq, tests = [], [], []

    def mat(model, col, ss):
        return np.stack([np.array([_f(data[s][model][k], col) for k in held]) for s in ss])

    # ---- boundary-region error ---------------------------------------------------------------------------------
    for d in DELTAS:
        col = f"BR_MAE_d{d}"
        for cmp_ in ("tinys_ddim1", "tinys_ddim5"):
            ss = [s for s in seeds if data[s].get(cmp_)]
            if not ss:
                continue
            T, Rg = mat(cmp_, col, ss), mat("regs", col, ss)
            if not np.array_equal(np.isnan(T), np.isnan(Rg)):
                raise RuntimeError("boundary masks differ between models (must be identical GT masks)")
            for s_i, s in enumerate(ss):
                bs = _boot(T[s_i:s_i + 1], Rg[s_i:s_i + 1], seq_idx, len(seqs), "seq")
                tests.append({"scope": f"seed {s}", "metric": f"BR_MAE_d{d}", "compared": cmp_, "frames": int(np.isfinite(T[s_i]).sum()),
                              "diff": _point(T[s_i:s_i + 1], Rg[s_i:s_i + 1]), "lo": float(np.percentile(bs, 2.5)),
                              "hi": float(np.percentile(bs, 97.5)), "p_two_sided": _p2(bs)})
            bs = _boot(T, Rg, seq_idx, len(seqs), "both")
            tests.append({"scope": "pooled", "seeds": ",".join(map(str, ss)), "metric": f"BR_MAE_d{d}", "compared": cmp_,
                          "frames": int(np.isfinite(T[0]).sum()), "diff": _point(T, Rg), "lo": float(np.percentile(bs, 2.5)),
                          "hi": float(np.percentile(bs, 97.5)), "p_two_sided": _p2(bs)})
    # per-seed absolute values and per-sequence boundary counts
    for s in seeds:
        for m in ("regs", "tinys_ddim1", "tinys_ddim5"):
            if not data[s].get(m):
                continue
            row = {"seed": s, "model": m, "frames": len(held)}
            for d in DELTAS:
                v = mat(m, f"BR_MAE_d{d}", [s])[0]
                lo_hi = np.percentile(_boot(v[None], None, seq_idx, len(seqs), "seq"), [2.5, 97.5])
                row[f"BR_MAE_d{d}"], row[f"BR_MAE_d{d}_lo"], row[f"BR_MAE_d{d}_hi"] = float(np.nanmean(v)), *map(float, lo_hi)
                row[f"empty_boundary_frames_d{d}"] = int(np.isnan(v).sum())
            for tname, tv in (("tau0.5", 0.5), ("taustar", tau[s][{"regs": "regs", "tinys_ddim1": "tiny_ddim1", "tinys_ddim5": "tiny_ddim5"}[m]]["tau_star"])):
                v = mat(m, f"BR_occerr_d0.5_t{tv:g}", [s])[0]
                row[f"BR_OccErr_d0.5_{tname}"], row[f"BR_OccErr_d0.5_{tname}_tau"] = float(np.nanmean(v)), tv
            per_seed.append(row)
        for qi, q in enumerate(seqs):
            msk = seq_idx == qi
            rr = [data[s]["regs"][k] for k, mm in zip(held, msk) if mm]
            row = {"seed": s, "sequence": q, "frames": int(msk.sum())}
            for d in DELTAS:
                nb = np.array([int(r[f"n_Bocc_d{d}"]) for r in rr])
                row[f"empty_boundary_frames_d{d}"] = int((nb == 0).sum())
                row[f"empty_boundary_rate_d{d}"] = float((nb == 0).mean())
                row[f"n_Bocc_sum_d{d}"], row[f"n_Bocc_mean_d{d}"] = int(nb.sum()), float(nb.mean())
                row[f"n_B_mean_d{d}"] = float(np.mean([int(r[f"n_B_d{d}"]) for r in rr]))
                for m in ("regs", "tinys_ddim1"):
                    row[f"{m}_BR_MAE_d{d}"] = float(np.nanmean(mat(m, f"BR_MAE_d{d}", [s])[0][msk]))
            tt = [data[s]["tinys_ddim1"][k] for k, mm in zip(held, msk) if mm]
            for tag in ("", "_7"):
                rv = np.array([_f(r, f"unc_rho{tag}") for r in tt])
                av = np.array([_f(r, f"unc_ause_ratio{tag}") for r in tt])
                row[f"rho{tag}_mean"], row[f"rho{tag}_invalid"] = float(np.nanmean(rv)), int(np.isnan(rv).sum())
                row[f"ause_ratio{tag}_mean"], row[f"ause_ratio{tag}_invalid"] = float(np.nanmean(av)), int(np.isnan(av).sum())
                row[f"rho{tag}_invalid_rate"], row[f"ause_ratio{tag}_invalid_rate"] = float(np.isnan(rv).mean()), float(np.isnan(av).mean())
            per_seq.append(row)
    # ---- OR-CD / OR-HD95 (F25 selection, primary rule + fixed tau) ----------------------------------------------
    for rule in (PRIMARY_RULE, "tau_0.5_fixed:heldout"):
        for metric in ("OR_CD", "OR_HD95"):
            ss = [s for s in seeds if rule in sel[s].get("regs", {}) and rule in sel[s].get("tiny_ddim1", {})]
            keys = sorted(set.intersection(*[set(sel[s]["regs"][rule]) for s in ss]))
            si = np.array([seqs.index(k[0]) for k in keys])
            T = np.stack([F25._vec(sel[s]["tiny_ddim1"][rule], keys, metric) for s in ss])
            Rg = np.stack([F25._vec(sel[s]["regs"][rule], keys, metric) for s in ss])
            for s_i, s in enumerate(ss):
                bs = _boot(T[s_i:s_i + 1], Rg[s_i:s_i + 1], si, len(seqs), "seq")
                tests.append({"scope": f"seed {s}", "rule": rule, "metric": metric, "compared": "tinys_ddim1", "frames": len(keys),
                              "diff": _point(T[s_i:s_i + 1], Rg[s_i:s_i + 1]), "lo": float(np.percentile(bs, 2.5)),
                              "hi": float(np.percentile(bs, 97.5)), "p_two_sided": _p2(bs)})
            bs = _boot(T, Rg, si, len(seqs), "both")
            tests.append({"scope": "pooled", "seeds": ",".join(map(str, ss)), "rule": rule, "metric": metric, "compared": "tinys_ddim1",
                          "frames": len(keys), "diff": _point(T, Rg), "lo": float(np.percentile(bs, 2.5)),
                          "hi": float(np.percentile(bs, 97.5)), "p_two_sided": _p2(bs)})
    # ---- uncertainty arm (Tiny-S DDIM-1, K = 8; diagnostic: 7 non-deployed draws) -------------------------------
    unc = {}
    for tag in ("", "_7"):
        for q, col, ref in (("rho", f"unc_rho{tag}", 0.0), ("ause_ratio", f"unc_ause_ratio{tag}", 1.0)):
            M = mat("tinys_ddim1", col, seeds)
            for variant, MM in (("valid_only", M), ("invalid_imputed", np.where(np.isnan(M), {"rho": 0.0, "ause_ratio": 1.0}[q], M))):
                bs = _boot(MM, None, seq_idx, len(seqs), "both")
                r = {"point": _point(MM), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                     "invalid_frames": int(np.isnan(M).sum()), "invalid_rate": float(np.isnan(M).mean()),
                     "p_one_sided": float(max(1.0 / NB, (bs <= RHO_MIN).mean() if q == "rho" else (bs >= RATIO_MAX).mean()))}
                for s_i, s in enumerate(seeds):
                    b1 = _boot(MM[s_i:s_i + 1], None, seq_idx, len(seqs), "seq")
                    r[f"seed{s}"] = [_point(MM[s_i:s_i + 1]), float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))]
                unc[f"{q}{tag}:{variant}"] = r
    # ---- verdict ------------------------------------------------------------------------------------------------
    prim = {t["metric"]: t for t in tests if t["scope"] == "pooled" and t["compared"] == "tinys_ddim1"
            and (t.get("rule") in (None, PRIMARY_RULE)) and t["metric"] in ("OR_CD", "OR_HD95", "BR_MAE_d0.5")}
    geo = ["OR_CD", "OR_HD95", "BR_MAE_d0.5"]  # all lower-is-better: Tiny-S better if diff CI < 0
    better = {m: prim[m]["hi"] < 0 for m in geo}
    worse = {m: prim[m]["lo"] > 0 for m in geo}
    rho, rat = unc["rho:valid_only"], unc["ause_ratio:valid_only"]
    informative = rho["point"] >= RHO_MIN and rho["lo"] > 0 and rat["hi"] < RATIO_MAX
    uninformative_demo = rho["hi"] < RHO_MIN and rat["lo"] >= RATIO_MAX
    p_geo = [prim[m]["p_two_sided"] for m in geo]
    p_unc = max(rho["p_one_sided"], unc["ause_ratio:valid_only"]["p_one_sided"])
    holm3, rej3 = _holm(p_geo)
    holm4, rej4 = _holm(p_geo + [p_unc])
    bonf4 = [min(1.0, 4 * p) for p in p_geo + [p_unc]]
    sup_unadj = any(better.values()) or informative
    sup_holm3 = any(rej3[i] and prim[m]["diff"] < 0 for i, m in enumerate(geo)) or informative
    sup_holm4 = any(rej4[i] and prim[m]["diff"] < 0 for i, m in enumerate(geo)) or (rej4[3] and informative)
    sup_bonf4 = any(bonf4[i] <= 0.05 and prim[m]["diff"] < 0 for i, m in enumerate(geo)) or (bonf4[3] <= 0.05 and informative)
    if sup_unadj:
        verdict = "Supported"
    elif all(worse.values()) and uninformative_demo:
        verdict = "Demonstrated negative"
    else:
        verdict = "Not supported"
    provisional = len(seeds) < 3
    out = {"seeds": seeds, "provisional": provisional, "frames_heldout": len(held), "primary_rule": PRIMARY_RULE,
           "verdict": verdict + (" (provisional: fewer than 3 seeds)" if provisional else ""),
           "geometry": {m: {k: prim[m][k] for k in ("diff", "lo", "hi", "p_two_sided")} | {"tinys_better": better[m], "regression_better": worse[m]} for m in geo},
           "uncertainty": {"informative": informative, "demonstrably_uninformative": uninformative_demo,
                           "rho": rho, "ause_ratio": rat, "rho_7draw_diagnostic": unc["rho_7:valid_only"],
                           "ause_ratio_7draw_diagnostic": unc["ause_ratio_7:valid_only"],
                           "rho_invalid_imputed": unc["rho:invalid_imputed"], "ause_ratio_invalid_imputed": unc["ause_ratio:invalid_imputed"],
                           "p_arm": p_unc},
           "multiplicity": {"tests": geo + ["uncertainty"], "p_unadjusted": p_geo + [p_unc],
                            "holm3_geometry_adjusted_p": holm3, "holm3_reject": rej3,
                            "holm4_adjusted_p": holm4, "holm4_reject": rej4, "bonferroni4_adjusted_p": bonf4,
                            "supported_unadjusted": sup_unadj, "supported_holm3_geometry": sup_holm3,
                            "supported_holm4": sup_holm4, "supported_bonferroni4": sup_bonf4},
           "notes": ["A CI containing 0 is not evidence of equivalence, non-inferiority or inferiority (no margin defined).",
                     "'Not supported' means the evidence does not establish a diffusion benefit; it is not a demonstrated negative.",
                     "Frozen protocol: review/CLAIM_C_PROTOCOL_ADDENDUM.md (commit 4ff4b46); operational definitions post-date seed-0 OR-CD/HD95 results."]}
    for fn, rows in ((D_SEED, per_seed), (D_SEQ, per_seq), (D_TEST, tests)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    D_VERDICT.write_text(json.dumps(out, indent=2, default=float))
    # per-frame values for the histogram panels (Tiny-S DDIM-1, all seeds)
    np.savez_compressed(SM.data("F26_unc_frames.npz"), **{f"{k}_s{s}": mat("tinys_ddim1", k, [s])[0]
                                                               for s in seeds for k in ("unc_rho", "unc_rho_7", "unc_ause_ratio", "unc_ause_ratio_7")})


def plot():
    common.require(D_TEST, D_VERDICT, D_SEQ)
    T = list(csv.DictReader(open(D_TEST)))
    V = json.loads(D_VERDICT.read_text())
    Q = list(csv.DictReader(open(D_SEQ)))
    U = np.load(SM.data("F26_unc_frames.npz"))
    C = style.OKABE_ITO
    fig, ax = plt.subplots(1, 4, figsize=(style.FULL_W, 2.4), gridspec_kw={"width_ratios": [1.5, 1, 1, 1.1]})
    a = ax[0]
    items = [("OR_CD", PRIMARY_RULE, "OR-CD"), ("OR_HD95", PRIMARY_RULE, "OR-HD95"),
             ("BR_MAE_d0.5", None, "BR-MAE δ0.5"), ("BR_MAE_d0.25", None, "BR-MAE δ0.25*"), ("BR_MAE_d1", None, "BR-MAE δ1.0*")]
    y = 0
    labels = []
    for metric, rule, lab in items:
        rr = [t for t in T if t["metric"] == metric and t["compared"] == "tinys_ddim1" and (rule is None or t.get("rule") == rule)]
        for t in [t for t in rr if t["scope"] != "pooled"] + [t for t in rr if t["scope"] == "pooled"]:
            m_, lo, hi = float(t["diff"]), float(t["lo"]), float(t["hi"])
            a.errorbar(m_, y, xerr=[[m_ - lo], [hi - m_]], fmt="D" if t["scope"] == "pooled" else "o", ms=3,
                       color="black" if t["scope"] == "pooled" else C["blue"], capsize=1.5, lw=0.8)
            labels.append(f"{lab} ({t['scope']})")
            y += 1
    a.axvline(0, color="grey", lw=0.6)
    a.set_yticks(range(len(labels)))
    a.set_yticklabels(labels, fontsize=4.5)
    a.set_xlabel("Tiny-S DDIM-1 − Regression-S (m)\n< 0: Tiny-S better", fontsize=5.5)
    a.tick_params(axis="x", labelsize=5)
    a.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    seeds = V["seeds"]
    for j, (key, thr, xl) in enumerate((("unc_rho", RHO_MIN, "Spearman ρ(std, |err|) per frame"),
                                        ("unc_ause_ratio", RATIO_MAX, "AUSE / AUSE_random per frame"))):
        a = ax[1 + j]
        v = np.concatenate([U[f"{key}_s{s}"] for s in seeds])
        v7 = np.concatenate([U[f"{key}_7_s{s}"] for s in seeds])
        bins = np.linspace(np.nanmin([v, v7]), np.nanmax([v, v7]), 40)
        a.hist(v[np.isfinite(v)], bins=bins, color=C["blue"], alpha=0.7, label="K=8 (primary)")
        a.hist(v7[np.isfinite(v7)], bins=bins, histtype="step", color="black", lw=0.8, label="7 non-deployed")
        a.axvline(thr, color=C["vermillion"], lw=0.8, ls="--")
        a.set_xlabel(xl, fontsize=5.5)
        a.tick_params(labelsize=5)
        a.set_ylim(0, a.get_ylim()[1] * 1.35)  # headroom so the legend does not cover the bars
        a.legend(frameon=False, fontsize=4.5, loc="upper left")
    a = ax[3]
    for s in seeds:
        qq = [q for q in Q if int(q["seed"]) == s]
        a.scatter([float(q["rho_mean"]) for q in qq], [float(q["ause_ratio_mean"]) for q in qq], s=8, color=C["blue"])
    a.axvline(RHO_MIN, color=C["vermillion"], lw=0.6, ls="--")
    a.axhline(RATIO_MAX, color=C["vermillion"], lw=0.6, ls="--")
    a.set_xlabel("mean ρ per sequence", fontsize=5.5)
    a.set_ylabel("mean AUSE ratio per sequence", fontsize=5.5)
    a.tick_params(labelsize=5)
    fig.tight_layout()
    man = common.export(fig, FIG, [D_SEED, D_SEQ, D_TEST, D_VERDICT, SM.data("F26_unc_frames.npz")], SM.caption(
                        f"VALIDATION, held-out {V['frames_heldout']} frames, seeds {seeds} ({'provisional: fewer than 3 seeds' if V['provisional'] else '3 seeds'}). "
                        "Left: Tiny-S DDIM-1 minus Regression-S per seed (95 % paired sequence-level bootstrap CI, 8 sequences) "
                        "and pooled (diamond; two-stage bootstrap over sequences and seeds); OR-CD and OR-HD95 at tau* selected on "
                        "the 512 frames; BR-MAE (boundary-region range MAE, ground-truth masks shared by both models; tau-free); "
                        "* = sensitivity thresholds, not used for the claim. Middle: per-frame Spearman rho between the per-pixel "
                        "range std over K = 8 DDIM-1 draws and the deployed draw's absolute range error, and the AUSE ratio "
                        "(1 = random, 0 = oracle); outline: diagnostic using the 7 non-deployed draws. Right: per-sequence means. "
                        "Dashed lines: frozen criteria (rho >= 0.3; AUSE-ratio CI upper bound < 0.8). Verdict per the frozen "
                        f"protocol (review/CLAIM_C_PROTOCOL_ADDENDUM.md): {V['verdict']}. A CI containing 0 is not evidence of equivalence.",
                        [("VALIDATION, held-out ", "all "), (" frames, seeds", " test frames, seeds"),
                         ("tau* selected on the 512 frames", "tau* frozen from the 512 validation selection frames")]))
    plt.close(fig)
    return man
