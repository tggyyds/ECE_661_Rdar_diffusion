"""F24 — Regression-S and Tiny-L vs Tiny-S (and SD2-Radar-Large) on the SAME validation frames (measured, Batch D).

Questions (user, 2026-11-11): (1) does deterministic regression close the gap with Tiny-S diffusion? (2) does Tiny-L improve
the quality-efficiency trade-off? Not a test result; the test split stays locked.
Sources:
  results/batch_d2/regs_val512, regs_valfull, regs_val512_controls        Regression-S (J6, seed 0), config "regression"
  results/batch_d2/tinyl_val512, tinyl_valfull, tinyl_val512_controls     Tiny-L (J8, x0/cosine, seed 0), DDIM-1 / DDIM-5
  results/batch_d2/latency_regs.json, latency_tinyl.json                  TPU v6e-1, fixed bench (used only if valid)
  results/c3/tiny30000_*, results/c3/session/latency_fixed.json          Tiny-S 30k (C3)
  results/c1/sd2_*                                                        SD2-Radar-Large (C1)
  results/gmac_calculated_widths.json, results/gmac_calculated.json       calculated GMAC
Threshold protocol and statistics: exactly F22's (imported): per model/sampler tau* = argmax mean OR-F@0.25 on the 512-frame
selection subset (grid 0.30-0.70); tau 0.5 fixed; leave-one-sequence-out tau on the 512; held-out frames at tau*; paired
sequence-level bootstrap (8 sequences, 2000 resamples, seed 0).
Pre-registered rules (REVISED_RESEARCH_PLAN §1), applied on VALIDATION with ONE seed per model (registered: 3 seeds, test):
  Claim C: diffusion is better if Tiny-S beats Regression-S on >= 1 of {OR-Chamfer, OR-HD95} with the paired CI excluding 0
           (boundary-region error and the uncertainty arm are not measured here). Seed variability is NOT covered.
  Claim A (Tiny-L clause): Tiny-L improves on Tiny-S by < 10 % Chamfer -> diminishing returns (supports "lightweight");
           > 20 % -> Tiny-L beats Tiny-S substantially (falsifies; report as a trade-off).
"""
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

_spec = importlib.util.spec_from_file_location("F22", Path(__file__).with_name("F22_tinys_vs_sd2_validation.py"))
F22 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F22)

BD = Path(os.environ.get("BD_DIR", common.ROOT / "results/batch_d2"))  # Batch D2: J6 resumed 6300->30k, J8 Tiny-L
C1, C3 = F22.C1, F22.C3
FIG = {"id": "F24", "slug": "regression_scaling_validation",
       "title": "Regression-S and Tiny-L vs Tiny-S and SD2-Radar-Large on the same validation frames",
       "kind": "measured", "status": "final",
       "sources": [str(BD.relative_to(common.ROOT)) + "/*" if BD.is_relative_to(common.ROOT) else str(BD), "results/c3/tiny30000_*", "results/c1/sd2_*", "results/gmac_calculated_widths.json"]}
DATA_SUM = common.DATA / "F24_summary.csv"
DATA_DIFF = common.DATA / "F24_paired_diff.csv"
DATA_EFF = common.DATA / "F24_efficiency.csv"
DATA_TAU = common.DATA / "F24_tau_star.json"
METRICS = F22.METRICS
# key: (dir_512, dir_full, dir_ctrl, root, cfg, label)
MODELS = {
    "sd2": ("sd2_val512", "sd2_valfull", "sd2_val512_controls", C1, "single", "SD2-Radar-Large"),
    "regs": ("regs_val512", "regs_valfull", "regs_val512_controls", BD, "regression", "Regression-S"),
    "tiny_ddim1": ("tiny30000_val512", "tiny30000_valfull", "tiny30000_val512_controls", C3, "ddim1", "Tiny-S DDIM-1"),
    "tiny_ddim5": ("tiny30000_val512", "tiny30000_valfull", None, C3, "ddim5", "Tiny-S DDIM-5"),
    "tinyl_ddim1": ("tinyl_val512", "tinyl_valfull", "tinyl_val512_controls", BD, "ddim1", "Tiny-L DDIM-1"),
    "tinyl_ddim5": ("tinyl_val512", "tinyl_valfull", None, BD, "ddim5", "Tiny-L DDIM-5"),
}
COMPARISONS = [  # (question, a = reference, b = compared; diff = b - a)
    ("Q1 regression vs diffusion", "tiny_ddim1", "regs"),
    ("Q1 regression vs diffusion", "tiny_ddim5", "regs"),
    ("Q1 regression vs SD2", "sd2", "regs"),
    ("Q2 Tiny-L vs Tiny-S", "tiny_ddim1", "tinyl_ddim1"),
    ("Q2 Tiny-L vs Tiny-S", "tiny_ddim5", "tinyl_ddim5"),
    ("Q2 Tiny-L vs SD2", "sd2", "tinyl_ddim1"),
    ("reference Tiny-S vs SD2", "sd2", "tiny_ddim1"),
]
LOWER_BETTER = {"OR_CD", "range_MAE_m", "OR_HD95", "UPF", "OR_failure"}


def _rows(root, d, cfg, radar):
    fn = root / d / f"per_frame_{cfg}_{radar}.csv"
    if not fn.exists():
        return None
    by = {}
    for r in csv.DictReader(open(fn)):
        by.setdefault(float(r["tau"]), {})[(r["sequence"], r["frame"])] = r
    return by


def build():
    common.require(BD / "regs_val512", C3 / "tiny30000_val512", C1 / "sd2_val512")
    summary, chosen, tau_star, sel_keys = [], {}, {}, None
    for key, (d512, dfull, dctrl, root, cfg, label) in MODELS.items():
        by = _rows(root, d512, cfg, "correct")
        if by is None:
            if key.startswith("tinyl"):  # Tiny-L may not exist if the session ran out of time; never substitute anything
                continue
            raise common.MissingData(f"{root / d512}/per_frame_{cfg}_correct.csv missing")
        if sorted(by) != F22.TAU_GRID:
            raise RuntimeError(f"{d512}: tau grid {sorted(by)} != registered {F22.TAU_GRID}")
        ks = set(by[0.5])
        if sel_keys is None:
            sel_keys = ks
        elif ks != sel_keys:
            raise RuntimeError(f"{key}: 512-frame selection set differs")
        tau_star[key] = F22._argmax_tau(by)
        loso, _ = F22._loso(by)
        chosen[key] = {"tau_0.5_fixed": by[0.5], "tau_loso": loso}
        summary.append(F22._row(key, label, "val512", "correct", "tau_0.5_fixed", list(by[0.5].values()), 0.5))
        summary.append(F22._row(key, label, "val512", "correct", "tau_loso", list(loso.values()), "per-sequence"))
        full = _rows(root, dfull, cfg, "correct")
        if full is not None:
            for tsel, tname in ((0.5, "tau_0.5_fixed"), (tau_star[key], "tau_star_from_val512")):
                held = {k: v for k, v in full[tsel].items() if k not in sel_keys}
                summary.append(F22._row(key, label, "valfull_heldout", "correct", tname, list(held.values()), tsel))
                chosen[key][f"valfull_heldout:{tname}"] = held
        if dctrl:
            for radar in ("zero", "shuffle"):
                src = _rows(root, dctrl, cfg, radar)
                if src and 0.5 in src:
                    summary.append(F22._row(key, label, "val512", radar, "tau_0.5_fixed", list(src[0.5].values()), 0.5))
    keys = sorted({k for r in summary for k in r}, key=lambda k: (k not in ("model", "label", "split", "radar", "tau_rule", "tau", "frames"), k))
    with open(DATA_SUM, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    with open(DATA_DIFF, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "rule", "frames", "reference", "compared", "metric", "ref_mean", "cmp_mean", "diff_cmp_minus_ref",
                    "diff_lo", "diff_hi", "ratio_cmp_over_ref", "ratio_lo", "ratio_hi", "significance", "rule_verdict"])
        for q, a, b in COMPARISONS:
            if a not in chosen or b not in chosen:
                continue
            for rule in chosen[a]:
                if rule not in chosen[b]:
                    continue
                A, B = chosen[a][rule], chosen[b][rule]
                ck = sorted(set(A) & set(B))
                if not (len(ck) == len(A) == len(B)):
                    raise RuntimeError(f"{q} {rule}: frame sets differ")
                for m in METRICS:
                    dm, lo, hi, _ = F22._paired_diff(A, B, ck, m)
                    rat = F22._ratio_ci(A, B, ck, m) if m in ("OR_CD", "range_MAE_m", "OR_HD95") else ("", "", "")
                    better = (hi < 0) if m in LOWER_BETTER else (lo > 0)
                    worse = (lo > 0) if m in LOWER_BETTER else (hi < 0)
                    sig = f"{b} better" if better else f"{b} worse" if worse else "CI includes 0"
                    verdict = ""
                    if q.startswith("Q1 regression vs diffusion") and m in ("OR_CD", "OR_HD95"):
                        verdict = ("diffusion better (Claim C arm met for this metric)" if worse else
                                   "regression better" if better else "no significant difference")
                    if q.startswith("Q2 Tiny-L vs Tiny-S") and m == "OR_CD":
                        imp = 1 - rat[0]
                        verdict = (f"Tiny-L Chamfer {100 * imp:+.1f} % better than Tiny-S (negative = worse): " +
                                   ("< 10 % -> diminishing returns (Claim A clause supported)" if imp < 0.10 else
                                    "> 20 % -> Claim A clause falsified (trade-off)" if imp > 0.20 else
                                    "between 10 % and 20 % (neither)"))
                    w.writerow([q, rule, len(ck), a, b, m, F22._mean([A[k] for k in ck], m), F22._mean([B[k] for k in ck], m),
                                dm, lo, hi, *rat, sig, verdict])
    # efficiency: calculated GMAC/params + measured TPU latency/memory (valid benchmarks only)
    gw = json.load(open(common.ROOT / "results/gmac_calculated_widths.json"))
    gs = json.load(open(common.ROOT / "results/gmac_calculated.json"))

    def lat(fn, part):
        if not fn.exists():
            return {}
        d = json.load(open(fn))
        return d.get(part, {}) if d.get("device") == "TPU v6e-1" else {}
    L = {"sd2": lat(C3 / "session/latency_fixed.json", "sd2_radar_large"), "tiny": lat(C3 / "session/latency_fixed.json", "tiny"),
         "regs": lat(BD / "latency_regs.json", "tiny"), "tinyl": lat(BD / "latency_tinyl.json", "tiny")}

    def v(d, k, f):
        e = d.get(k) or {}
        return e.get(f, "") if e.get("valid") is True else ""

    def mem(d):
        return (d.get("device_memory_after") or {}).get("peak_bytes_used_GB", "")
    ae_dec = 1.182594
    rows = [("sd2", 925.479948, gs["sd2_radar_large"]["total_GMAC_1step"], L["sd2"], "e2e_single_step", "e2e_batch32",
             "upper bound (measured after Tiny-S in the same process)"),
            ("regs", sum(gw["width32"]["params_M"].values()) + ae_dec, gw["width32"]["regression_total_GMAC"], L["regs"], "e2e_ddim1", "e2e_ddim1_batch32", ""),
            ("tiny_ddim1", sum(gw["width32"]["params_M"].values()) + ae_dec, gw["width32"]["total_GMAC_ddim"]["1"], L["tiny"], "e2e_ddim1", "e2e_ddim1_batch32", ""),
            ("tiny_ddim5", sum(gw["width32"]["params_M"].values()) + ae_dec, gw["width32"]["total_GMAC_ddim"]["5"], L["tiny"], "e2e_ddim5", None, ""),
            ("tinyl_ddim1", sum(gw["width128"]["params_M"].values()) + ae_dec, gw["width128"]["total_GMAC_ddim"]["1"], L["tinyl"], "e2e_ddim1", "e2e_ddim1_batch32", ""),
            ("tinyl_ddim5", sum(gw["width128"]["params_M"].values()) + ae_dec, gw["width128"]["total_GMAC_ddim"]["5"], L["tinyl"], "e2e_ddim5", None, "")]
    with open(DATA_EFF, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_M", "GMAC_per_frame", "tpu_e2e_batch1_median_ms", "tpu_e2e_batch1_p95_ms",
                    "tpu_per_frame_ms_batch32", "device_mem_peak_GB", "note"])
        for k, p, g, d, e1, e32, note in rows:
            w.writerow([k, p, g, v(d, e1, "median_ms"), v(d, e1, "p95_ms"), v(d, e32, "per_frame_ms") if e32 else "", mem(d), note])
    DATA_TAU.write_text(json.dumps({"tau_grid": F22.TAU_GRID, "tau_star": tau_star, "selection_frames": len(sel_keys)}, indent=2))


def plot():
    common.require(DATA_SUM, DATA_DIFF, DATA_EFF)
    S = list(csv.DictReader(open(DATA_SUM)))
    Dd = list(csv.DictReader(open(DATA_DIFF)))
    E = {r["model"]: r for r in csv.DictReader(open(DATA_EFF))}
    C = style.OKABE_ITO
    col = {"sd2": C["vermillion"], "regs": C["orange"], "tiny_ddim1": C["blue"], "tiny_ddim5": C["sky"],
           "tinyl_ddim1": C["green"], "tinyl_ddim5": C["purple"]}
    lab = {k: v[5] for k, v in MODELS.items()}
    present = [k for k in MODELS if any(r["model"] == k for r in S)]
    fig, ax = plt.subplots(1, 4, figsize=(style.FULL_W, 2.5), gridspec_kw={"width_ratios": [1.2, 1.2, 1.55, 1.5]})
    rule = {"val512": "tau_loso", "valfull_heldout": "tau_star_from_val512"}
    sel = lambda m, split: next((r for r in S if r["model"] == m and r["split"] == split and r["radar"] == "correct"  # noqa: E731
                                 and r["tau_rule"] == rule[split]), None)
    for i, (k, yl) in enumerate((("OR_CD", "OR-Chamfer (m) ↓"), ("OR_F", "OR-F@0.25 ↑"))):
        for j, m in enumerate(present):
            for split, dx, mk, fc in (("val512", -0.15, "o", col[m]), ("valfull_heldout", 0.15, "s", "white")):
                r = sel(m, split)
                if r is None:
                    continue
                y = float(r[k])
                ax[i].errorbar(j + dx, y, yerr=[[y - float(r[k + "_lo"])], [float(r[k + "_hi"]) - y]], fmt=mk, color=col[m],
                               mfc=fc, ms=3.5, capsize=2, lw=0.9)
        ax[i].set_xticks(range(len(present)))
        ax[i].set_xticklabels([lab[m] for m in present], rotation=45, ha="right", fontsize=5.5)
        ax[i].set_ylabel(yl)
    # paired differences against Tiny-S DDIM-1 (held-out frames at tau* if available, else 512 LOSO)
    a = ax[2]
    pairs = [("regs", "tiny_ddim1"), ("tinyl_ddim1", "tiny_ddim1")]
    for j, (b, ref) in enumerate(pairs):
        for mi, (m, mk) in enumerate((("OR_CD", "o"), ("OR_HD95", "^"))):
            rr = [r for r in Dd if r["compared"] == b and r["reference"] == ref and r["metric"] == m]
            r = next((x for x in rr if x["rule"] == "valfull_heldout:tau_star_from_val512"), None) or \
                next((x for x in rr if x["rule"] == "tau_loso"), None)
            if r is None:
                continue
            y = float(r["diff_cmp_minus_ref"])
            a.errorbar(j + (mi - 0.5) * 0.3, y, yerr=[[y - float(r["diff_lo"])], [float(r["diff_hi"]) - y]], fmt=mk,
                       color=col[b], mfc=col[b] if m == "OR_CD" else "white", ms=3.5, capsize=2, lw=0.9,
                       label={"OR_CD": "Δ OR-Chamfer", "OR_HD95": "Δ OR-HD95"}[m] if j == 0 else None)
    a.axhline(0, color="grey", lw=0.6)
    a.set_xticks(range(len(pairs)))
    a.set_xticklabels(["Regression-S", "Tiny-L\nDDIM-1"], fontsize=5)
    a.set_ylabel("paired difference vs Tiny-S DDIM-1 (m)\n(> 0: Tiny-S better)", fontsize=6)
    a.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, handlelength=1)
    a.set_xlim(-0.6, len(pairs) - 0.4)
    # quality vs measured latency (or GMAC if no valid latency)
    a = ax[3]
    use_lat = all(E.get(m, {}).get("tpu_e2e_batch1_median_ms") for m in present)
    for m in present:
        r = sel(m, "valfull_heldout") or sel(m, "val512")
        x = float(E[m]["tpu_e2e_batch1_median_ms"]) if use_lat else float(E[m]["GMAC_per_frame"])
        a.scatter(x, float(r["OR_CD"]), s=10 + 6 * np.log10(float(E[m]["params_M"]) * 1e3), color=col[m], edgecolor="black",
                  lw=0.4, zorder=3, label=lab[m])
    a.set_xscale("log")
    if use_lat:
        a.set_xticks([10, 20, 40, 80])
        a.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.set(xlabel="TPU v6e-1 latency, batch 1 (ms)" if use_lat else "calculated GMAC / frame", ylabel="OR-Chamfer (m) ↓")
    a.legend(frameon=False, fontsize=5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    man = common.export(fig, FIG, [DATA_SUM, DATA_DIFF, DATA_EFF, DATA_TAU],
                        "VALIDATION results (not test), one training seed per model. Regression-S (deterministic, zero "
                        "latent input, fixed t), Tiny-S and Tiny-L (x0-parameterised latent diffusion, cosine schedule) "
                        "share the radar encoder, AE-v1 decoder, losses, data and the 30 000-step schedule; they differ "
                        "only in mode/width. SD2-Radar-Large (C1) for reference. All on identical validation frames with "
                        "the same observed-region metric code and F22's threshold protocol. Left two panels: filled = 512 "
                        "selection frames scored with leave-one-sequence-out tau; open squares = held-out validation frames "
                        "at the tau selected on the 512. Third panel: paired difference against Tiny-S DDIM-1 on identical "
                        "frames (held-out frames if available); error bars: 95 % sequence-level bootstrap CI (8 sequences). "
                        "Seed variability is not included. Right: OR-Chamfer vs measured TPU latency (or calculated GMAC "
                        "where no valid latency exists); marker size grows with parameter count.")
    plt.close(fig)
    return man
