"""F22 — Tiny-S vs SD2-Radar-Large on the SAME validation frames (measured, C1 / Gate C J3). Not a test result.

Sources (results/c1/, downloaded from the C1 TPU session):
  sd2_val512/, tiny17600_val512/        per-frame OR metrics on the fixed 512-frame validation subset, tau sweep
  sd2_valfull/, tiny17600_valfull/      same on the complete validation split (if completed)
results/c3/ (C3 session): tiny30000_val512/, tiny30000_valfull/, tiny30000_val512_controls/, session/latency_fixed.json
  -> when present, Tiny-S rows use the final 30k checkpoint; latency is used only if its timed calls executed ("valid").
  *_val512_controls/                    zero / shuffled radar (if completed)
  latency_j3.json                       TPU v6e-1 batch-1 end-to-end latency + device memory
  results/gmac_calculated.json          calculated GMAC (CPU FLOP counter)
Threshold protocol (fixed before results were seen): for each model/sampler, tau* = argmax of mean OR-F@0.25 over the
512-frame validation subset (grid 0.30..0.70 step 0.05); the same tau* is used for the full split; tau = 0.5 also reported.
Selection is kept apart from scoring wherever possible (added 2026-11-10, before any C1 result exists):
  tau_0.5_fixed          no selection at all
  tau_loso               512 frames; each sequence scored at the tau selected on the other 7 sequences
  tau_star_from_val512   complete split and its held-out part (frames not in the 512 selection set)
  tau_star_in_sample     selected and scored on the same 512 frames - optimistic, transparency only
Tiny-vs-SD2 verdict: pre-registered criterion A (REVISED_RESEARCH_PLAN.md) applied to OR-Chamfer / OR-F@0.25.
The test split remains locked.
"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import style  # noqa: E402

C1 = Path(os.environ.get("C1_DIR", common.ROOT / "results/c1"))
J4_30K = common.ROOT / "results/runs/j4_tinys_x0cos_s0/val_step030000.csv"
C3 = Path(os.environ.get("C3_DIR", common.ROOT / "results/c3"))
# Tiny-S source: the final 30k checkpoint evaluated in C3 if present, else the 17.6k checkpoint from C1.
# SD2-Radar-Large always comes from C1 (weights/frames/metric code unchanged; single-step inference is deterministic).
TINY = "tiny30000" if (C3 / "tiny30000_val512").exists() else "tiny17600"
TINY_STEP = {"tiny30000": "30 000 (final)", "tiny17600": "17 600"}[TINY]
FIG = {"id": "F22", "slug": "tinys_vs_sd2_validation", "title": "Tiny-S vs SD2-Radar-Large on the same validation frames",
       "kind": "measured", "status": "final", "sources": ["results/c1/*", "results/runs/j4_tinys_x0cos_s0/val_step030000.csv", "results/gmac_calculated.json"]}
DATA_SUM = common.DATA / "F22_tinys_vs_sd2_summary.csv"
DATA_PAIR = common.DATA / "F22_tinys_vs_sd2_paired.csv"
DATA_EFF = common.DATA / "F22_tinys_vs_sd2_efficiency.csv"
METRICS = ["OR_CD", "OR_F", "OR_IoU", "range_MAE_m", "OR_HD95", "UPF", "OR_failure"]
MODELS = [("sd2", "sd2_val512", "single", "SD2-Radar-Large (1 step)"),
          ("tiny_ddim1", f"{TINY}_val512", "ddim1", "Tiny-S DDIM-1"),
          ("tiny_ddim5", f"{TINY}_val512", "ddim5", "Tiny-S DDIM-5")]
FULL = {"sd2": ("sd2_valfull", "single"), "tiny_ddim1": (f"{TINY}_valfull", "ddim1"), "tiny_ddim5": (f"{TINY}_valfull", "ddim5")}
CTRL = {"sd2": ("sd2_val512_controls", "single"), "tiny_ddim1": (f"{TINY}_val512_controls", "ddim1")}


def _dir(d):
    return (C3 if d.startswith("tiny30000") else C1) / d


def _rows(d, cfg, radar):
    fn = _dir(d) / f"per_frame_{cfg}_{radar}.csv"
    if not fn.exists():
        return None
    by = {}
    for r in csv.DictReader(open(fn)):
        by.setdefault(float(r["tau"]), {})[(r["sequence"], r["frame"])] = r
    return by


def _mean(rr, k):
    v = np.array([float(r[k]) for r in rr if r.get(k) not in ("", "nan", None)])
    return float(v.mean()) if len(v) else float("nan")


def _micro_iou(rr):
    tp, fp, fn = (sum(float(r[k]) for r in rr) for k in ("OR_IoU_tp", "OR_IoU_fp", "OR_IoU_fn"))
    return tp / max(1.0, tp + fp + fn)


def _seq_ci(vals, seqs, n=2000):
    vals, seqs = np.asarray(vals, float), np.asarray(seqs)
    ok = np.isfinite(vals)
    vals, seqs = vals[ok], seqs[ok]
    us = np.unique(seqs)
    if len(us) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(0)
    st = [np.concatenate([vals[seqs == s] for s in rng.choice(us, len(us))]).mean() for _ in range(n)]
    return float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


TAU_GRID = [round(0.30 + 0.05 * i, 2) for i in range(9)]
DATA_DIFF = common.DATA / "F22_tinys_vs_sd2_paired_diff.csv"
DATA_SEL = common.DATA / "F22_tau_selection_frames.csv"
# Pre-registered criterion A (review/REVISED_RESEARCH_PLAN.md, registered before any SD2 TPU result): Tiny-S approaches
# SD2-Radar-Large if Chamfer <= 1.15 x SD2 AND F@0.25 >= SD2 - 0.05 (with >= 5x fewer GMAC, >= 100x fewer params);
# "lightweight costs real accuracy" if Chamfer > 1.30 x SD2. Applied here to OR-Chamfer / OR-F@0.25 on VALIDATION only.
CRIT_CD_PASS, CRIT_CD_FAIL, CRIT_F_MARGIN = 1.15, 1.30, 0.05


def _argmax_tau(by, keys=None):
    f = {t: _mean([v[k] for k in (keys if keys is not None else v) if k in v], "OR_F") for t, v in by.items()}
    return max(f, key=lambda t: (f[t], -abs(t - 0.5)))


def _row(key, label, split, radar, tname, rr, tau):
    row = {"model": key, "label": label, "split": split, "radar": radar, "tau_rule": tname, "tau": tau,
           "frames": len(rr), "OR_IoU_micro": _micro_iou(rr)}
    for k in METRICS:
        row[k] = _mean(rr, k)
        row[k + "_lo"], row[k + "_hi"] = _seq_ci([float(r[k]) for r in rr], [r["sequence"] for r in rr])
    for k in ("range_err_p95_m", "range_err_max_m"):
        row[k] = _mean(rr, k) if rr and k in rr[0] else float("nan")
    return row


def _loso(by):
    """Leave-one-sequence-out: frames of sequence s are scored at the tau selected on the OTHER sequences' frames."""
    keys = sorted(set().union(*[set(v) for v in by.values()]))
    seqs = sorted({k[0] for k in keys})
    out, taus = {}, {}
    for s_ in seqs:
        t = _argmax_tau(by, [k for k in keys if k[0] != s_])
        taus[s_] = t
        out.update({k: by[t][k] for k in keys if k[0] == s_ and k in by[t]})
    return out, taus


def _paired_diff(a, b, keys, metric, n=2000):
    """mean(b - a) over identical frames, 95 % CI by resampling sequences (paired)."""
    d = np.array([float(b[k][metric]) - float(a[k][metric]) for k in keys])
    seq = np.array([k[0] for k in keys])
    ok = np.isfinite(d)
    lo, hi = _seq_ci(d[ok], seq[ok], n)
    return float(d[ok].mean()), lo, hi, float((d[ok] < 0).mean())


def _ratio_ci(a, b, keys, metric, n=2000):
    """mean(b)/mean(a) with sequence-level paired bootstrap CI."""
    seq = np.array([k[0] for k in keys])
    va = np.array([float(a[k][metric]) for k in keys])
    vb = np.array([float(b[k][metric]) for k in keys])
    us = np.unique(seq)
    rng = np.random.default_rng(0)
    st = []
    for _ in range(n):
        idx = np.concatenate([np.flatnonzero(seq == s_) for s_ in rng.choice(us, len(us))])
        st.append(np.nanmean(vb[idx]) / np.nanmean(va[idx]))
    return float(np.nanmean(vb) / np.nanmean(va)), float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def build():
    common.require(C1 / "sd2_val512", _dir(f"{TINY}_val512"))
    summary, chosen, tau_star, loso_taus = [], {}, {}, {}
    sel_keys = None
    for key, d, cfg, label in MODELS:
        by = _rows(d, cfg, "correct")
        if by is None:
            raise common.MissingData(f"{d}/per_frame_{cfg}_correct.csv missing")
        if sorted(by) != TAU_GRID:
            raise RuntimeError(f"{d}: tau grid {sorted(by)} != registered {TAU_GRID}")
        ks = set(next(iter(by.values())))
        if sel_keys is None:
            sel_keys = ks
        elif ks != sel_keys:
            raise RuntimeError(f"{d}: 512-frame selection set differs from SD2's")
        tau_star[key] = _argmax_tau(by)
        loso_rows, loso_taus[key] = _loso(by)
        # (1) tau = 0.5, fixed before any result: no selection at all
        summary.append(_row(key, label, "val512", "correct", "tau_0.5_fixed", list(by[0.5].values()), 0.5))
        # (2) leave-one-sequence-out tau on the 512 selection frames (selection frames != scored frames, per sequence)
        summary.append(_row(key, label, "val512", "correct", "tau_loso", list(loso_rows.values()), "per-sequence"))
        # (3) in-sample tau* (selected AND scored on the same 512 frames) - optimistic, reported for transparency only
        summary.append(_row(key, label, "val512", "correct", "tau_star_in_sample", list(by[tau_star[key]].values()),
                            tau_star[key]))
        chosen[key] = {"tau_0.5_fixed": by[0.5], "tau_loso": loso_rows}
        # (4) complete validation split, and its held-out part (frames NOT used for selection) at tau*
        if _dir(FULL[key][0]).exists():
            full = _rows(*FULL[key], "correct")
            if full is None:
                raise common.MissingData(f"{FULL[key][0]}/per_frame_{FULL[key][1]}_correct.csv missing")
            for tsel, tname in ((0.5, "tau_0.5_fixed"), (tau_star[key], "tau_star_from_val512")):
                rr = full[tsel]
                summary.append(_row(key, label, "valfull", "correct", tname, list(rr.values()), tsel))
                held = {k: v for k, v in rr.items() if k not in sel_keys}
                summary.append(_row(key, label, "valfull_heldout", "correct", tname, list(held.values()), tsel))
                chosen[key][f"valfull_heldout:{tname}"] = held
        if key in CTRL and _dir(CTRL[key][0]).exists():
            for radar in ("zero", "shuffle"):
                src = _rows(CTRL[key][0], CTRL[key][1], radar)
                for tsel, tname in ((0.5, "tau_0.5_fixed"), (tau_star[key], "tau_star_from_correct_radar")):
                    if src and tsel in src:
                        summary.append(_row(key, label, "val512", radar, tname, list(src[tsel].values()), tsel))
    # Tiny-S at the final 30k checkpoint: in-training validation (same 512 frames, same metric code, tau 0.5, EMA);
    # the standalone evaluator reproduces it (17.5k in-training vs 17.6k standalone: per-frame OR-CD r = 0.9998).
    if TINY == "tiny17600" and J4_30K.exists():  # only needed while the 30k checkpoint lacks a standalone evaluation
        for cfg in ("ddim1", "ddim5"):
            rr = {(r["sequence"], r["frame"]): r for r in csv.DictReader(open(J4_30K)) if r["config"] == cfg}
            if set(rr) != sel_keys:
                raise RuntimeError("30k validation frames differ from the 512 selection frames")
            summary.append(_row(f"tiny_{cfg}_30k", f"Tiny-S {cfg.upper()} (30k)", "val512", "correct", "tau_0.5_fixed",
                                list(rr.values()), 0.5))
            chosen.setdefault(f"tiny_{cfg}_30k", {})["tau_0.5_fixed"] = rr
    keys = sorted({k for r in summary for k in r}, key=lambda k: (k not in ("model", "label", "split", "radar", "tau_rule", "tau", "frames"), k))
    with open(DATA_SUM, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    with open(DATA_SEL, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "frame", "used_for_tau_selection"])
        w.writerows([k[0], k[1], 1] for k in sorted(sel_keys))
    # paired per-frame values and paired differences (Tiny - SD2) on identical frames, per selection-free/held-out rule
    gm = json.load(open(common.ROOT / "results/gmac_calculated.json"))
    with open(DATA_PAIR, "w", newline="") as fp, open(DATA_DIFF, "w", newline="") as fd:
        wp, wd = csv.writer(fp), csv.writer(fd)
        wp.writerow(["rule", "sequence", "frame", "metric", "sd2", "tiny_ddim1", "tiny_ddim5"])
        wd.writerow(["rule", "frames", "tiny", "metric", "sd2_mean", "tiny_mean", "diff_tiny_minus_sd2", "diff_lo", "diff_hi",
                     "frac_frames_tiny_lower", "ratio_tiny_over_sd2", "ratio_lo", "ratio_hi", "criterionA_metric_verdict"])
        for rule in chosen["sd2"]:
            if not all(rule in chosen[m] for m in ("tiny_ddim1", "tiny_ddim5")):
                continue
            s2, t1, t5 = chosen["sd2"][rule], chosen["tiny_ddim1"][rule], chosen["tiny_ddim5"][rule]
            ck = sorted(set(s2) & set(t1) & set(t5))
            if not (len(ck) == len(s2) == len(t1) == len(t5)):
                raise RuntimeError(f"{rule}: frame sets differ ({len(s2)}/{len(t1)}/{len(t5)}, common {len(ck)})")
            for k in ck:
                for m in METRICS:
                    wp.writerow([rule, k[0], k[1], m, s2[k][m], t1[k][m], t5[k][m]])
            for tk, tr in (("tiny_ddim1", t1), ("tiny_ddim5", t5)):
                for m in METRICS:
                    dm, lo, hi, fl = _paired_diff(s2, tr, ck, m)
                    rat = _ratio_ci(s2, tr, ck, m) if m in ("OR_CD", "range_MAE_m") else ("", "", "")
                    verdict = ""
                    if m == "OR_CD":
                        verdict = ("meets <=1.15x" if rat[0] <= CRIT_CD_PASS else
                                   "fails >1.30x" if rat[0] > CRIT_CD_FAIL else "between 1.15x and 1.30x")
                    elif m == "OR_F":
                        verdict = "meets >= SD2-0.05" if dm >= -CRIT_F_MARGIN else "fails < SD2-0.05"
                    wd.writerow([rule, len(ck), tk, m, _mean([s2[k] for k in ck], m), _mean([tr[k] for k in ck], m),
                                 dm, lo, hi, fl, *rat, verdict])
    # Latency is used ONLY from a benchmark whose timed calls verifiably executed on the TPU ("valid": true, from the
    # fixed bench_latency.py). The C1 latency_j3.json predates that fix (SD2 and the Tiny-S decode were never executed)
    # and is therefore not used; it stays in results/c1/session/ for the record.
        if "tiny_ddim1_30k" in chosen:
            s2 = chosen["sd2"]["tau_0.5_fixed"]
            ck = sorted(s2)
            for tk in ("tiny_ddim1_30k", "tiny_ddim5_30k"):
                tr = chosen[tk]["tau_0.5_fixed"]
                for m in METRICS:
                    dm, lo, hi, fl = _paired_diff(s2, tr, ck, m)
                    rat = _ratio_ci(s2, tr, ck, m) if m in ("OR_CD", "range_MAE_m") else ("", "", "")
                    verdict = ""
                    if m == "OR_CD":
                        verdict = ("meets <=1.15x" if rat[0] <= CRIT_CD_PASS else
                                   "fails >1.30x" if rat[0] > CRIT_CD_FAIL else "between 1.15x and 1.30x")
                    elif m == "OR_F":
                        verdict = "meets >= SD2-0.05" if dm >= -CRIT_F_MARGIN else "fails < SD2-0.05"
                    wd.writerow(["tau_0.5_fixed (Tiny-S 30k in-training validation)", len(ck), tk, m,
                                 _mean([s2[k] for k in ck], m), _mean([tr[k] for k in ck], m), dm, lo, hi, fl, *rat, verdict])
    lat = {}
    for cand in (C3 / "session" / "latency_fixed.json", C1 / "latency_fixed.json", C1 / "session" / "latency_fixed.json"):
        if cand.exists():
            lat = json.load(open(cand))
            if lat.get("device") != "TPU v6e-1":  # smoke runs on the XLA CPU backend are never used as TPU latency
                lat = {}
                continue
            break
    with open(DATA_EFF, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_M", "GMAC_per_frame", "tpu_e2e_batch1_median_ms", "tpu_e2e_batch1_p95_ms",
                    "tpu_per_frame_ms_batch32", "device_mem_peak_GB"])
        s = lat.get("sd2_radar_large", {})
        t = lat.get("tiny", {})
        g = lambda d_, *ks: ((d_.get(ks[0], {}) or {}).get(ks[1], "")  # noqa: E731
                             if d_ and ((d_.get(ks[0], {}) or {}).get("valid") is True or ks[0] == "device_memory_after") else "")
        w.writerow(["sd2", sum(s.get("params_M", {}).values()) if s else 925.48, gm["sd2_radar_large"]["total_GMAC_1step"],
                    g(s, "e2e_single_step", "median_ms"), g(s, "e2e_single_step", "p95_ms"), g(s, "e2e_batch32", "per_frame_ms"),
                    g(s, "device_memory_after", "peak_bytes_used_GB")])
        tp = sum(t.get("params_M", {}).values()) if t else ""
        for n in (1, 5):
            w.writerow([f"tiny_ddim{n}", tp, gm["tiny_s"]["total_GMAC_ddim"][str(n)], g(t, f"e2e_ddim{n}", "median_ms"),
                        g(t, f"e2e_ddim{n}", "p95_ms"), g(t, "e2e_ddim1_batch32", "per_frame_ms") if n == 1 else "",
                        g(t, "device_memory_after", "peak_bytes_used_GB")])
    (common.DATA / "F22_tau_star.json").write_text(json.dumps(
        {"tau_grid": TAU_GRID, "selection_frames": len(sel_keys), "selection_rule": "argmax mean OR-F@0.25 on the 512-frame "
         "validation subset (every 10th validation frame); ties -> closest to 0.5", "tau_star": tau_star,
         "tau_loso_per_sequence": loso_taus}, indent=2))


def plot():
    common.require(DATA_SUM, DATA_PAIR, DATA_EFF)
    S = list(csv.DictReader(open(DATA_SUM)))
    E = {r["model"]: r for r in csv.DictReader(open(DATA_EFF))}
    col = {"sd2": style.OKABE_ITO["vermillion"], "tiny_ddim1": style.OKABE_ITO["blue"], "tiny_ddim5": style.OKABE_ITO["green"]}
    lab = {"sd2": "SD2-Radar-Large", "tiny_ddim1": "Tiny-S DDIM-1", "tiny_ddim5": "Tiny-S DDIM-5"}
    panels = [("OR_CD", "OR-Chamfer (m) ↓"), ("OR_F", "OR-F@0.25 ↑"), ("range_MAE_m", "range MAE (m) ↓"), ("UPF", "UPF ↓")]
    fig, ax = plt.subplots(1, 5, figsize=(style.FULL_W, 2.2), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
    rule = {"val512": "tau_loso", "valfull_heldout": "tau_star_from_val512"}
    sel = lambda m, split: next((r for r in S if r["model"] == m and r["split"] == split and r["radar"] == "correct"  # noqa: E731
                                 and r["tau_rule"] == rule[split]), None)
    for i, (k, yl) in enumerate(panels):
        for j, m in enumerate(("sd2", "tiny_ddim1", "tiny_ddim5")):
            for split, mk, dx in (("val512", "o", -0.12), ("valfull_heldout", "s", 0.12)):
                r = sel(m, split)
                if r is None:
                    continue
                v, lo, hi = float(r[k]), float(r[k + "_lo"]), float(r[k + "_hi"])
                ax[i].errorbar(j + dx, v, yerr=[[v - lo], [hi - v]], fmt=mk, color=col[m], ms=3.5, capsize=1.5, lw=0.9,
                               mfc=col[m] if split == "val512" else "white")
            src = {0: "sd2", 1: "tiny_ddim1_30k", 2: "tiny_ddim5_30k"}[j]
            r30 = next((r for r in S if r["model"] == src and r["split"] == "val512" and r["radar"] == "correct"
                        and r["tau_rule"] == "tau_0.5_fixed"), None)
            if r30 is not None and TINY == "tiny17600":
                v, lo, hi = float(r30[k]), float(r30[k + "_lo"]), float(r30[k + "_hi"])
                ax[i].errorbar(j + 0.36, v, yerr=[[v - lo], [hi - v]], fmt="D", color=col[m], ms=3.2, capsize=1.5, lw=0.9,
                               mfc="black", mec=col[m])
        ax[i].set_xticks([])
        ax[i].set_xlim(-0.5, 2.7)
        ax[i].set_ylabel(yl)
    # quality vs measured latency (batch 1, TPU v6e-1), marker area ~ GMAC
    a = ax[4]
    for m in ("sd2", "tiny_ddim1", "tiny_ddim5"):
        r, e = sel(m, "val512"), E.get(m, {})
        if r is None or not e.get("tpu_e2e_batch1_median_ms"):
            continue
        x, y, gmac = float(e["tpu_e2e_batch1_median_ms"]), float(r["OR_CD"]), float(e["GMAC_per_frame"])
        a.scatter(x, y, s=12 + 1.2 * gmac, color=col[m], alpha=0.85, edgecolor="black", lw=0.4, zorder=3)
        off, ha, va = {"sd2": ((11, 0), "left", "center")}.get(m, ((6, 4), "left", "bottom"))  # keep labels apart
        a.annotate(f"{lab[m]}\n{gmac:.0f} GMAC, {float(e['params_M']):.1f} M", (x, y), textcoords="offset points",
                   xytext=off, ha=ha, va=va, fontsize=5.5, annotation_clip=False, zorder=4,
                   bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    have_lat = any(E.get(m, {}).get("tpu_e2e_batch1_median_ms") for m in E)
    if have_lat:
        from matplotlib.ticker import FuncFormatter, NullFormatter
        xs = [float(E[m]["tpu_e2e_batch1_median_ms"]) for m in E if E[m].get("tpu_e2e_batch1_median_ms")]
        a.set_xscale("log")
        a.set_xlim(min(xs + [200]) / 2.5, max(xs + [200]) * 6)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_minor_formatter(NullFormatter())
        a.margins(y=0.4)
        a.set(xlabel="TPU v6e-1 end-to-end latency, batch 1 (ms)", ylabel="OR-Chamfer (m) ↓")
        a.axvline(200, color="grey", ls=":", lw=0.8)
        a.text(200, a.get_ylim()[0], " 5 Hz radar budget", fontsize=5.5, va="bottom", color="grey")
    else:
        a.axis("off")
        a.text(0.5, 0.5, "Measured TPU latency: pending\n(C1 benchmark did not execute\nSD2 / Tiny-S decoder; see\nGATE_C_REPORT). Calculated\nGMAC/frame: " +
               ", ".join(f"{lab[m]} {float(E[m]['GMAC_per_frame']):.1f}" for m in ("sd2", "tiny_ddim1", "tiny_ddim5")),
               ha="center", va="center", fontsize=6, transform=a.transAxes, wrap=True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=col[m], ms=3.5, label=lab[m]) for m in ("sd2", "tiny_ddim1", "tiny_ddim5")]
    h += [Line2D([], [], marker="o", ls="", color="black", ms=3.5,
                label="512 paired validation frames, leave-one-sequence-out τ"),
         Line2D([], [], marker="s", ls="", color="black", mfc="white", ms=3.5,
                label="held-out validation frames (not used for τ), τ* from the 512"),
          Line2D([], [], marker="D", ls="", color="grey", mfc="black", ms=3.2,
                 label="512 frames, fixed τ 0.5: SD2 vs Tiny-S at its final 30k checkpoint")]
    if TINY != "tiny17600":
        h = h[:-1]
    fig.legend(handles=h[:3], frameon=False, fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.045))
    fig.legend(handles=h[3:], frameon=False, fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    tau = json.loads((common.DATA / "F22_tau_star.json").read_text())
    ts = ", ".join(f"{lab[k]} {v:.2f}" for k, v in tau["tau_star"].items())
    man = common.export(fig, FIG, [DATA_SUM, DATA_PAIR, DATA_DIFF, DATA_EFF, DATA_SEL, common.DATA / "F22_tau_star.json"],
                        "VALIDATION results (not test). " + (
                            "Circles/squares: Tiny-S (x0, cosine, seed 0, EMA weights) at step 17 600 "
                            "(C1 standalone evaluation); black diamonds: Tiny-S at the final 30 000-step checkpoint from the "
                            "trainer's own validation (same 512 frames, same metric code, fixed tau 0.5; the two evaluators "
                            "agree, per-frame OR-CD r = 0.9998 at 17.5k/17.6k) next to SD2 at the same tau 0.5; the complete "
                            "split was not re-evaluated at 30k. " if TINY == "tiny17600" else
                            "Tiny-S (x0, cosine, seed 0, EMA weights) at its final 30 000-step checkpoint (C3 standalone "
                            "evaluation); SD2-Radar-Large results from C1 (same frames, same metric code, deterministic "
                            "single-step inference, weights unmodified). ") + "Tiny-S vs SD2-Radar-Large (SD2-initialised radar-"
                        "conditioned single-step predictor, fixed t = 999; trained earlier with its own LiDAR autoencoder, "
                        "unmasked supervision and fp16 on GPU; weights unmodified). Both evaluated on identical validation "
                        "frames with the same obsmask_v1 observed-region metric code on TPU v6e-1. Threshold selection is "
                        "kept apart from scoring: the occupancy threshold is chosen by maximising mean OR-F@0.25 over a "
                        "0.30-0.70 grid on the 512-frame selection subset (every 10th validation frame; list in "
                        "F22_tau_selection_frames.csv). Filled circles: the 512 paired frames, each sequence scored at the "
                        "threshold selected on the other 7 sequences. Open squares: the validation frames NOT used for "
                        f"selection, scored at the threshold selected on the 512 (tau*: {ts}); these frames interleave in "
                        "time with the selection frames and are not independent of them. A fixed tau = 0.5 (no selection) is "
                        "in the data files. Error bars: 95 % CI of the frame mean from a sequence-level bootstrap (8 "
                        "sequences). " + ("Right: measured batch-1 end-to-end TPU latency (median; radar encoding/conditioning + "
                        "denoiser + LiDAR decoder + copy to host); marker area proportional to calculated GMAC per frame. Both fp32, same TPU, "
                        "same process; device memory in the data file (SD2 measured after Tiny-S without freeing it, so its "
                        "value is an upper bound)."
                        if have_lat else "Right: no validated TPU latency yet - the C1 benchmark discarded outputs before "
                        "the XLA sync, so SD2-Radar-Large and the Tiny-S decoder were never executed; calculated GMAC only."))
    plt.close(fig)
    return man
