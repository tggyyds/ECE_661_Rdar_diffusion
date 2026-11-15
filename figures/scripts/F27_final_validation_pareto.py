"""F27 — Final validation results (all frozen models) and the quality-latency Pareto figure (measured, validation only).

Rows: B0 classical CFAR, Regression-S seeds 0-2, Tiny-S seeds 0-2 (DDIM-1 deployed; DDIM-5 secondary), Tiny-L seed 0
(DDIM-1, DDIM-5), SD2-Radar-Large reference. All on the SAME 4664 held-out validation frames (valfull minus the 512
selection frames), each model at its own tau* selected on the 512 selection frames (argmax mean OR-F@0.25, grid 0.30-0.70;
from F24_tau_star.json / F25_tau.json, never re-selected here). B0 uses its own detector selection (B0_REPORT), no tau.
The test split stays locked; nothing here touches it.

Sources (per-frame CSVs written by evaluate.py / b0_cfar.py):
  seeds 0-2 Regression-S / Tiny-S: exactly F25's SEEDS mapping (imported)
  Tiny-L s0, SD2: results/batch_d2/tinyl_*, results/c1/sd2_*   (F24's MODELS mapping, imported)
  B0: results/b0_cfar/per_frame_valfull_selected.csv
  Efficiency: figures/data/F24_efficiency.csv (MEASURED TPU v6e-1 latency only from benchmarks whose timed calls verifiably
  executed - "valid" flag checked in F22/F24 build; calculated GMAC; parameter counts)
Metrics: observed-region (OR-) metrics, UPF, empty-prediction (failure) rate and the original-protocol (unmasked) metrics
(DATA_PROTOCOL §5). CIs: sequence-level bootstrap (8 sequences, 2000 resamples, seed 0) per row; across seeds: mean, SD,
min, max of the per-seed means (3 seeds). Paired / pooled hierarchical tests are in F25 / F26, not repeated here.
Latency: only measured values are plotted; models without a measurement are listed as such, never estimated. Seeds 1-2
have the same architecture as seed 0, so the seed-0 measurement is the latency of that architecture (stated, not re-measured).
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import split_mode as SM  # noqa: E402  (validation by default; ECE661_SPLIT=test -> frozen-threshold test table)
import style  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F22 = _load("F22", "F22_tinys_vs_sd2_validation.py")
F24 = _load("F24", "F24_regression_scaling_validation.py")
F25 = _load("F25", "F25_claim_c_seeds_validation.py")

R = common.ROOT / "results"
VAL_DATA = common.ROOT / "figures" / "data"   # validation-derived inputs (tau, efficiency): never redirected
B0_FILE = SM.RT / "b0" / "per_frame_test_selected.csv" if SM.TEST else R / "b0_cfar" / "per_frame_valfull_selected.csv"
TEST_EVAL = {"tinyl_ddim1": ("tinyl_s0", "ddim1", "tinyl_s0"), "tinyl_ddim5": ("tinyl_s0", "ddim5", "tinyl_s0"),
             "sd2": ("sd2", "single", "sd2")}  # key -> (eval dir, config, freeze key)
FIG = {"id": SM.fig_id("F27"), "slug": f"final_{SM.SPLIT}_pareto",
       "title": f"Final {SM.SPLIT} results and quality-latency Pareto front (all frozen models"
                + (", all test frames)" if SM.TEST else ", held-out validation)"),
       "kind": "measured", "status": "final",
       "sources": ["results/batch_d2/*", "results/c1/sd2_*", "results/c3/tiny30000_*", "results/batch_e1r/*",
                   "results/batch_e2*/*", "results/b0_cfar/per_frame_valfull_selected.csv",
                   "figures/data/F24_efficiency.csv", "figures/data/F24_tau_star.json", "figures/data/F25_tau.json"]}
DATA_ROWS = SM.data("F27_final_table.csv")
DATA_SEEDS = SM.data("F27_across_seeds.csv")
DATA_PARETO = SM.data("F27_pareto.csv")
if SM.TEST:
    FIG["sources"] = [str(SM.RT / "eval") + "/*", str(B0_FILE), "figures/data/F24_efficiency.csv", "review/FINAL_TEST_FREEZE.json"]
METRICS = ["OR_CD", "OR_F", "OR_IoU", "OR_HD95", "range_MAE_m", "UPF", "OR_failure",
           "orig_CD", "orig_F", "orig_HD95", "orig_IoU", "orig_failure"]
CI_METRICS = ["OR_CD", "OR_F", "OR_HD95", "range_MAE_m", "UPF"]
LABEL = {"b0": "B0 CFAR (classical)", "regs": "Regression-S", "tiny_ddim1": "Tiny-S DDIM-1", "tiny_ddim5": "Tiny-S DDIM-5",
         "tinyl_ddim1": "Tiny-L DDIM-1", "tinyl_ddim5": "Tiny-L DDIM-5", "sd2": "SD2-Radar-Large (1 step)"}
EFF_KEY = {"regs": "regs", "tiny_ddim1": "tiny_ddim1", "tiny_ddim5": "tiny_ddim5", "tinyl_ddim1": "tinyl_ddim1",
           "tinyl_ddim5": "tinyl_ddim5", "sd2": "sd2"}


def _by_tau(fn, cfg=None):
    by = {}
    for r in csv.DictReader(open(fn)):
        if cfg is not None and r.get("config", cfg) != cfg:
            continue
        by.setdefault(round(float(r["tau"]), 2) if r.get("tau") not in (None, "") else None, {})[(r["sequence"], r["frame"])] = r
    return by


def _stats(rows, key, label, seed, tau, source):
    out = {"model": key, "label": label, "seed": seed, "tau": tau, "frames": len(rows), "source": source}
    seqs = [r["sequence"] for r in rows]
    for m in METRICS:
        v = [float(r[m]) if r.get(m) not in ("", "nan", None) else float("nan") for r in rows]
        a = np.array(v, float)
        out[m] = float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")
        if m in CI_METRICS:
            out[m + "_lo"], out[m + "_hi"] = F22._seq_ci(a, seqs) if np.isfinite(a).any() else (float("nan"), float("nan"))
    return out


def _rel(p):
    p = Path(p)
    return str(p.relative_to(common.ROOT)) if p.is_relative_to(common.ROOT) else str(p)


def _rows_test():
    """Test: every test frame at the FROZEN tau* (freeze file); B0 = the frozen detector. Tiny-L is skipped (reported
    as not tested) only if its outputs do not exist (FINAL_TEST_PROTOCOL.md §8, option C without the bucket fetch)."""
    rows, keys = [], None
    def add(fn, key, seed, t):
        nonlocal keys
        by = _by_tau(fn)
        if t == "":  # B0: one frozen detector, no threshold
            if len(by) != 1:
                raise RuntimeError(f"{fn}: B0 test file must hold the single frozen detector")
            rr = next(iter(by.values()))
        elif round(t, 2) not in by:
            raise RuntimeError(f"{fn}: frozen tau {t} missing")
        else:
            rr = by[round(t, 2)]
        keys = keys or set(rr)
        if set(rr) != keys:
            raise RuntimeError(f"{fn}: test frame set differs from the other models")
        rows.append(_stats(list(rr.values()), key, LABEL[key], seed, t, _rel(fn)))
    for s, spec in sorted(F25.SEEDS.items()):
        for key, (root, _d, dfull, _c, cfg) in spec.items():
            fn = root / dfull / f"per_frame_{cfg}_correct.csv"
            common.require(fn)
            add(fn, key, s, SM.frozen_tau(F25.FROZEN_KEY[key].format(s), cfg if key != "regs" else "regression"))
    for key, (d, cfg, fk) in TEST_EVAL.items():
        fn = SM.RT / "eval" / d / f"per_frame_{cfg}_correct.csv"
        if not fn.exists() and key.startswith("tinyl"):
            continue
        common.require(fn)
        add(fn, key, 0, SM.frozen_tau(fk, cfg))
    common.require(B0_FILE)
    add(B0_FILE, "b0", 0, "")
    # consistency with the test F25T per-seed table when it exists (same frames, same tau)
    f25 = SM.data("F25_per_seed.csv")
    if f25.exists():
        ref = {(r["model"], int(r["seed"])): r for r in csv.DictReader(open(f25)) if r["rule"] == "tau_star_from_val512:heldout"}
        for r in rows:
            if (r["model"], r["seed"]) in ref:
                for m in ("OR_CD", "OR_F", "OR_HD95"):
                    if abs(float(ref[(r["model"], r["seed"])][m]) - r[m]) > 1e-9:
                        raise RuntimeError(f"{r['model']} s{r['seed']} {m}: {r[m]} != F25T {ref[(r['model'], r['seed'])][m]}")
    return rows


def build():
    common.require(VAL_DATA / "F24_efficiency.csv")
    if SM.TEST:
        rows = _rows_test()
    else:
        rows = _rows_validation()
    _write(rows)


def _rows_validation():
    tau24 = json.load(open(VAL_DATA / "F24_tau_star.json"))["tau_star"]
    tau25 = json.load(open(VAL_DATA / "F25_tau.json"))["tau"]
    common.require(B0_FILE)
    rows, sel_keys = [], None
    # Regression-S / Tiny-S seeds 0-2 (F25 mapping)
    for s, spec in sorted(F25.SEEDS.items()):
        for key, (root, d512, dfull, _c, cfg) in spec.items():
            f512 = root / d512 / f"per_frame_{cfg}_correct.csv"
            ffull = root / dfull / f"per_frame_{cfg}_correct.csv"
            common.require(f512, ffull)
            ks = set(_by_tau(f512)[0.5])
            sel_keys = sel_keys or ks
            if ks != sel_keys:
                raise RuntimeError(f"seed {s} {key}: selection set differs")
            t = float(tau25[str(s)][key]["tau_star"])
            held = [v for k, v in _by_tau(ffull)[round(t, 2)].items() if k not in sel_keys]
            rows.append(_stats(held, key, LABEL[key], s, t, str(ffull.relative_to(common.ROOT))))
    # Tiny-L s0 and SD2 (F24 mapping)
    for key in ("tinyl_ddim1", "tinyl_ddim5", "sd2"):
        _d512, dfull, _c, root, cfg, _lab = F24.MODELS[key]
        ffull = root / dfull / f"per_frame_{cfg}_correct.csv"
        common.require(ffull)
        t = float(tau24[key])
        held = [v for k, v in _by_tau(ffull)[round(t, 2)].items() if k not in sel_keys]
        rows.append(_stats(held, key, LABEL[key], 0, t, str(ffull.relative_to(common.ROOT))))
    # B0 (its own selected detector; single configuration in the file)
    b0 = _by_tau(B0_FILE)
    if len(b0) != 1:
        raise RuntimeError(f"B0 file holds {len(b0)} tau values; expected the single selected detector")
    held = [v for k, v in next(iter(b0.values())).items() if k not in sel_keys]
    rows.append(_stats(held, "b0", LABEL["b0"], 0, "", str(B0_FILE.relative_to(common.ROOT))))
    if any(r["frames"] != rows[0]["frames"] for r in rows):
        raise RuntimeError("held-out frame counts differ: " + str({(r['model'], r['seed']): r['frames'] for r in rows}))
    # consistency with the published F25 / F24 numbers (same frames, same tau): must agree to rounding
    f25 = {(r["model"], int(r["seed"])): r for r in csv.DictReader(open(VAL_DATA / "F25_per_seed.csv"))
           if r["rule"] == "tau_star_from_val512:heldout"}
    f24 = {r["model"]: r for r in csv.DictReader(open(VAL_DATA / "F24_summary.csv"))
           if r["split"] == "valfull_heldout" and r["tau_rule"] == "tau_star_from_val512" and r["radar"] == "correct"}
    for r in rows:
        ref = f25.get((r["model"], r["seed"])) or (f24.get(r["model"]) if r["model"] in ("tinyl_ddim1", "tinyl_ddim5", "sd2") else None)
        if ref is not None:
            for m in ("OR_CD", "OR_F", "OR_HD95"):
                if abs(float(ref[m]) - r[m]) > 1e-9:
                    raise RuntimeError(f"{r['model']} s{r['seed']} {m}: {r[m]} != published {ref[m]}")
    return rows


def _write(rows):
    keys = list(rows[0].keys())
    with open(DATA_ROWS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # across seeds (3-seed models): mean / SD / min / max of per-seed means
    agg = []
    for key in ("regs", "tiny_ddim1", "tiny_ddim5"):
        rr = [r for r in rows if r["model"] == key]
        a = {"model": key, "label": LABEL[key], "n_seeds": len(rr), "seeds": " ".join(str(r["seed"]) for r in rr)}
        for m in METRICS:
            v = np.array([r[m] for r in rr], float)
            a.update({m + "_mean": v.mean(), m + "_sd": v.std(ddof=1), m + "_min": v.min(), m + "_max": v.max()})
        agg.append(a)
    with open(DATA_SEEDS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)
    # Pareto data: measured latency only
    E = {r["model"]: r for r in csv.DictReader(open(VAL_DATA / "F24_efficiency.csv"))}
    pts = []
    for key in ("regs", "tiny_ddim1", "tiny_ddim5", "tinyl_ddim1", "tinyl_ddim5", "sd2"):
        if not any(r["model"] == key for r in rows):  # e.g. Tiny-L not tested (test option C); never filled in
            continue
        rr = [r for r in rows if r["model"] == key]
        cd = np.array([r["OR_CD"] for r in rr])
        fs = np.array([r["OR_F"] for r in rr])
        e = E[EFF_KEY[key]]
        lat = float(e["tpu_e2e_batch1_median_ms"]) if e["tpu_e2e_batch1_median_ms"] else float("nan")
        pts.append({"model": key, "label": LABEL[key], "n_seeds": len(rr), "OR_CD_mean": cd.mean(), "OR_CD_min": cd.min(),
                    "OR_CD_max": cd.max(), "OR_F_mean": fs.mean(), "params_M": float(e["params_M"]),
                    "GMAC_per_frame": float(e["GMAC_per_frame"]), "latency_b1_median_ms": lat,
                    "latency_b1_p95_ms": float(e["tpu_e2e_batch1_p95_ms"]) if e["tpu_e2e_batch1_p95_ms"] else float("nan"),
                    "latency_kind": "measured TPU v6e-1, fp32, batch 1, end to end (seed-0 checkpoint; same architecture for all seeds)"
                    if np.isfinite(lat) else "not measured", "device_mem_peak_GB": e.get("device_mem_peak_GB", "")})
    for xk, flag in (("latency_b1_median_ms", "pareto_latency"), ("GMAC_per_frame", "pareto_gmac")):
        for p in pts:
            p[flag] = bool(np.isfinite(p[xk])) and not any(
                q is not p and np.isfinite(q[xk]) and q[xk] <= p[xk] and q["OR_CD_mean"] <= p["OR_CD_mean"]
                and (q[xk] < p[xk] or q["OR_CD_mean"] < p["OR_CD_mean"]) for q in pts)
    with open(DATA_PARETO, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pts[0].keys()))
        w.writeheader()
        w.writerows(pts)


def plot():
    common.require(DATA_ROWS, DATA_SEEDS, DATA_PARETO)
    P = list(csv.DictReader(open(DATA_PARETO)))
    rows = list(csv.DictReader(open(DATA_ROWS)))
    C = style.OKABE_ITO
    col = {"sd2": C["vermillion"], "regs": C["orange"], "tiny_ddim1": C["blue"], "tiny_ddim5": C["sky"],
           "tinyl_ddim1": C["green"], "tinyl_ddim5": C["purple"]}
    mk = {"sd2": "D", "regs": "s", "tiny_ddim1": "o", "tiny_ddim5": "o", "tinyl_ddim1": "^", "tinyl_ddim5": "^"}
    fig, ax = plt.subplots(1, 2, figsize=(style.FULL_W, 2.7), sharey=True)
    for a, (xk, flag, xl) in zip(ax, (("latency_b1_median_ms", "pareto_latency", "measured TPU v6e-1 latency, batch 1 (ms, log)"),
                                      ("GMAC_per_frame", "pareto_gmac", "calculated GMAC per frame (log)"))):
        front = sorted([p for p in P if p[flag] == "True"], key=lambda p: float(p[xk]))
        if front:
            xs = [float(p[xk]) for p in front]
            ys = [float(p["OR_CD_mean"]) for p in front]
            a.step(xs + [xs[-1] * 1.6], ys + [ys[-1]], where="post", color="0.55", lw=0.8, ls="--", zorder=1,
                   label="Pareto front")
        for p in P:
            x = float(p[xk])
            if not np.isfinite(x):
                continue
            y, lo, hi = float(p["OR_CD_mean"]), float(p["OR_CD_min"]), float(p["OR_CD_max"])
            on = p[flag] == "True"
            a.errorbar(x, y, yerr=[[y - lo], [hi - y]] if int(p["n_seeds"]) > 1 else None, fmt=mk[p["model"]],
                       color=col[p["model"]], mfc=col[p["model"]] if on else "white", ms=5, capsize=2, lw=0.9, zorder=3,
                       label=f"{p['label']} ({p['n_seeds']} seed{'s' if int(p['n_seeds']) > 1 else ''})")
        a.set_xscale("log")
        a.set_xlabel(xl)
        a.grid(True, which="both", lw=0.3, alpha=0.5)
    ax[0].axvline(200, color="0.3", lw=0.7, ls=":")
    ax[0].text(195, ax[0].get_ylim()[1], "200 ms radar period (deadline)", rotation=90, ha="right", va="top", fontsize=5.5)
    ax[0].set_xlim(8, 260)
    ax[0].set_ylabel("OR-Chamfer (m) ↓, " + ("test split" if SM.TEST else "held-out validation"))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=5.5, frameon=False, bbox_to_anchor=(0.5, -0.2))
    b0 = next(r for r in rows if r["model"] == "b0")
    cap = (f"Observed-region Chamfer on the same {rows[0]['frames']} held-out VALIDATION frames (test split locked) vs "
           "(left) measured end-to-end TPU v6e-1 latency at batch 1 (fp32, median; seed-0 checkpoints, same architecture "
           "for every seed) and (right) calculated GMAC per frame. Filled markers: Pareto-optimal in that panel (lower "
           "Chamfer and lower cost); dashed step: Pareto front. Regression-S and Tiny-S: mean of 3 seeds, bars = seed min-max; "
           "Tiny-L and SD2-Radar-Large: one seed (no bars). Regression-S, Tiny-S DDIM-1 and Tiny-L DDIM-1 all run in "
           "14.1-14.9 ms at batch 1 (dispatch-bound), so Pareto membership among these three in the left panel rests on "
           "sub-millisecond differences and is not meaningful; the right panel separates them by compute. Each model at its own tau* chosen on the 512 selection frames. "
           "Only measured latencies are plotted; DDIM budgets other than 1 and 5 were not benchmarked and are not shown. "
           f"B0 CFAR (classical, OR-Chamfer {float(b0['OR_CD']):.3f} m) has no TPU latency and is off the plotted range; it is "
           "in F27_final_table.csv. Observed region only (LiDAR-observed directions within 7.59 m); UPF, empty-prediction "
           "rate and the unmasked original-protocol metrics are in the data files.")
    cap = SM.caption(cap, [("held-out VALIDATION frames (test split locked)", "TEST frames"),
                           ("Each model at its own tau* chosen on the 512 selection frames.",
                            "Each model at its own tau* frozen from the 512 validation selection frames."),
                           ("in F27_final_table.csv", "in F27T_final_table.csv")])
    return common.export(fig, FIG, [DATA_ROWS, DATA_SEEDS, DATA_PARETO], cap)
