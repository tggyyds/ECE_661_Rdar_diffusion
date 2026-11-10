"""F22 — Tiny-S vs SD2-Radar-Large on the SAME validation frames (measured, C1 / Gate C J3). Not a test result.

Sources (results/c1/, downloaded from the C1 TPU session):
  sd2_val512/, tiny17600_val512/        per-frame OR metrics on the fixed 512-frame validation subset, tau sweep
  sd2_valfull/, tiny17600_valfull/      same on the complete validation split (if completed)
  *_val512_controls/                    zero / shuffled radar (if completed)
  latency_j3.json                       TPU v6e-1 batch-1 end-to-end latency + device memory
  results/gmac_calculated.json          calculated GMAC (CPU FLOP counter)
Threshold protocol (fixed before results were seen): for each model/sampler, tau* = argmax of mean OR-F@0.25 over the
512-frame validation subset (grid 0.30..0.70 step 0.05); the same tau* is used for the full split; tau = 0.5 also reported.
Validation is used for both selection and reporting (disclosed; the test split remains locked).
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
FIG = {"id": "F22", "slug": "tinys_vs_sd2_validation", "title": "Tiny-S vs SD2-Radar-Large on the same validation frames",
       "kind": "measured", "status": "final", "sources": ["results/c1/*", "results/gmac_calculated.json"]}
DATA_SUM = common.DATA / "F22_tinys_vs_sd2_summary.csv"
DATA_PAIR = common.DATA / "F22_tinys_vs_sd2_paired.csv"
DATA_EFF = common.DATA / "F22_tinys_vs_sd2_efficiency.csv"
METRICS = ["OR_CD", "OR_F", "OR_IoU", "range_MAE_m", "OR_HD95", "UPF", "OR_failure"]
MODELS = [("sd2", "sd2_val512", "single", "SD2-Radar-Large (1 step)"),
          ("tiny_ddim1", "tiny17600_val512", "ddim1", "Tiny-S DDIM-1"),
          ("tiny_ddim5", "tiny17600_val512", "ddim5", "Tiny-S DDIM-5")]
FULL = {"sd2": ("sd2_valfull", "single"), "tiny_ddim1": ("tiny17600_valfull", "ddim1"), "tiny_ddim5": ("tiny17600_valfull", "ddim5")}
CTRL = {"sd2": ("sd2_val512_controls", "single"), "tiny_ddim1": ("tiny17600_val512_controls", "ddim1")}


def _rows(d, cfg, radar):
    fn = C1 / d / f"per_frame_{cfg}_{radar}.csv"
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


def build():
    common.require(C1 / "sd2_val512", C1 / "tiny17600_val512")
    summary, per_model_rows, tau_star = [], {}, {}
    for key, d, cfg, label in MODELS:
        by = _rows(d, cfg, "correct")
        if by is None:
            raise common.MissingData(f"{d}/per_frame_{cfg}_correct.csv missing")
        f_by_tau = {t: _mean(list(v.values()), "OR_F") for t, v in by.items()}
        tau_star[key] = max(f_by_tau, key=lambda t: (f_by_tau[t], -abs(t - 0.5)))
        for split, src in (("val512", by), ("valfull", _rows(*FULL[key], "correct") if (C1 / FULL[key][0]).exists() else None)):
            if src is None:
                continue
            for tsel, tname in ((tau_star[key], "tau_star"), (0.5, "tau_0.5")):
                if tsel not in src:
                    continue
                rr = list(src[tsel].values())
                row = {"model": key, "label": label, "split": split, "radar": "correct", "tau_rule": tname, "tau": tsel,
                       "frames": len(rr), "OR_IoU_micro": _micro_iou(rr)}
                for k in METRICS:
                    row[k] = _mean(rr, k)
                    row[k + "_lo"], row[k + "_hi"] = _seq_ci([float(r[k]) for r in rr], [r["sequence"] for r in rr])
                for k in ("range_err_p95_m", "range_err_max_m"):
                    row[k] = _mean(rr, k)
                summary.append(row)
                if split == "val512" and tname == "tau_star":
                    per_model_rows[key] = src[tsel]
        if key in CTRL and (C1 / CTRL[key][0]).exists():
            for radar in ("zero", "shuffle"):
                src = _rows(CTRL[key][0], CTRL[key][1], radar)
                if src and tau_star[key] in src:
                    rr = list(src[tau_star[key]].values())
                    row = {"model": key, "label": label, "split": "val512", "radar": radar, "tau_rule": "tau_star",
                           "tau": tau_star[key], "frames": len(rr), "OR_IoU_micro": _micro_iou(rr)}
                    for k in METRICS:
                        row[k] = _mean(rr, k)
                        row[k + "_lo"], row[k + "_hi"] = _seq_ci([float(r[k]) for r in rr], [r["sequence"] for r in rr])
                    summary.append(row)
    keys = sorted({k for r in summary for k in r}, key=lambda k: (k not in ("model", "label", "split", "radar", "tau_rule", "tau", "frames"), k))
    with open(DATA_SUM, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    # paired per-frame differences on the identical 512 frames (Tiny - SD2), each at its own tau*
    sd2 = per_model_rows["sd2"]
    with open(DATA_PAIR, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "frame", "metric", "sd2", "tiny_ddim1", "tiny_ddim5"])
        common_keys = sorted(set(sd2) & set(per_model_rows["tiny_ddim1"]) & set(per_model_rows["tiny_ddim5"]))
        if len(common_keys) != len(sd2):
            raise RuntimeError(f"frame sets differ: sd2 {len(sd2)} vs common {len(common_keys)}")
        for k in common_keys:
            for m in METRICS:
                w.writerow([k[0], k[1], m, sd2[k][m], per_model_rows["tiny_ddim1"][k][m], per_model_rows["tiny_ddim5"][k][m]])
    lat = json.load(open(C1 / "latency_j3.json")) if (C1 / "latency_j3.json").exists() else {}
    gm = json.load(open(common.ROOT / "results/gmac_calculated.json"))
    with open(DATA_EFF, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_M", "GMAC_per_frame", "tpu_e2e_batch1_median_ms", "tpu_e2e_batch1_p95_ms",
                    "tpu_per_frame_ms_batch32", "device_mem_peak_GB"])
        s = lat.get("sd2_radar_large", {})
        t = lat.get("tiny", {})
        g = lambda d_, *ks: (d_.get(ks[0], {}) or {}).get(ks[1], "") if d_ else ""  # noqa: E731
        w.writerow(["sd2", sum(s.get("params_M", {}).values()) if s else 925.48, gm["sd2_radar_large"]["total_GMAC_1step"],
                    g(s, "e2e_single_step", "median_ms"), g(s, "e2e_single_step", "p95_ms"), g(s, "e2e_batch32", "per_frame_ms"),
                    g(s, "device_memory_after", "peak_bytes_used_GB")])
        tp = sum(t.get("params_M", {}).values()) if t else ""
        for n in (1, 5):
            w.writerow([f"tiny_ddim{n}", tp, gm["tiny_s"]["total_GMAC_ddim"][str(n)], g(t, f"e2e_ddim{n}", "median_ms"),
                        g(t, f"e2e_ddim{n}", "p95_ms"), g(t, "e2e_ddim1_batch32", "per_frame_ms") if n == 1 else "",
                        g(t, "device_memory_after", "peak_bytes_used_GB")])
    (common.DATA / "F22_tau_star.json").write_text(json.dumps(tau_star, indent=2))


def plot():
    common.require(DATA_SUM, DATA_PAIR, DATA_EFF)
    S = list(csv.DictReader(open(DATA_SUM)))
    E = {r["model"]: r for r in csv.DictReader(open(DATA_EFF))}
    col = {"sd2": style.OKABE_ITO["vermillion"], "tiny_ddim1": style.OKABE_ITO["blue"], "tiny_ddim5": style.OKABE_ITO["green"]}
    lab = {"sd2": "SD2-Radar-Large", "tiny_ddim1": "Tiny-S DDIM-1", "tiny_ddim5": "Tiny-S DDIM-5"}
    panels = [("OR_CD", "OR-Chamfer (m) ↓"), ("OR_F", "OR-F@0.25 ↑"), ("range_MAE_m", "range MAE (m) ↓"), ("UPF", "UPF ↓")]
    fig, ax = plt.subplots(1, 5, figsize=(style.FULL_W, 2.2), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
    sel = lambda m, split: next((r for r in S if r["model"] == m and r["split"] == split and r["radar"] == "correct"  # noqa: E731
                                 and r["tau_rule"] == "tau_star"), None)
    for i, (k, yl) in enumerate(panels):
        for j, m in enumerate(("sd2", "tiny_ddim1", "tiny_ddim5")):
            for split, mk, dx in (("val512", "o", -0.12), ("valfull", "s", 0.12)):
                r = sel(m, split)
                if r is None:
                    continue
                v, lo, hi = float(r[k]), float(r[k + "_lo"]), float(r[k + "_hi"])
                ax[i].errorbar(j + dx, v, yerr=[[v - lo], [hi - v]], fmt=mk, color=col[m], ms=3.5, capsize=1.5, lw=0.9,
                               mfc=col[m] if split == "val512" else "white")
        ax[i].set_xticks(range(3))
        ax[i].set_xticklabels(["SD2-L", "Tiny-S\nDDIM-1", "Tiny-S\nDDIM-5"], fontsize=6)
        ax[i].set_ylabel(yl)
        ax[i].set_xlim(-0.5, 2.5)
    # quality vs measured latency (batch 1, TPU v6e-1), marker area ~ GMAC
    a = ax[4]
    for m in ("sd2", "tiny_ddim1", "tiny_ddim5"):
        r, e = sel(m, "val512"), E.get(m, {})
        if r is None or not e.get("tpu_e2e_batch1_median_ms"):
            continue
        x, y, gmac = float(e["tpu_e2e_batch1_median_ms"]), float(r["OR_CD"]), float(e["GMAC_per_frame"])
        a.scatter(x, y, s=12 + 1.2 * gmac, color=col[m], alpha=0.85, edgecolor="black", lw=0.4, zorder=3)
        a.annotate(f"{lab[m]}\n{gmac:.0f} GMAC, {float(e['params_M']):.1f} M", (x, y), textcoords="offset points",
                   xytext=(6, 4), fontsize=5.5)
    a.set_xscale("log")
    a.set(xlabel="TPU v6e-1 end-to-end latency, batch 1 (ms)", ylabel="OR-Chamfer (m) ↓")
    a.axvline(200, color="grey", ls=":", lw=0.8)
    a.text(200, a.get_ylim()[1], " 5 Hz radar\n budget", fontsize=5.5, va="top", color="grey")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color="black", ms=3.5, label="512-frame validation subset (paired frames)"),
         Line2D([], [], marker="s", ls="", color="black", mfc="white", ms=3.5, label="complete validation split")]
    fig.legend(handles=h, frameon=False, fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.4, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    tau = json.loads((common.DATA / "F22_tau_star.json").read_text())
    man = common.export(fig, FIG, [DATA_SUM, DATA_PAIR, DATA_EFF, common.DATA / "F22_tau_star.json"],
                        "VALIDATION results (not test). Tiny-S (x0, cosine, seed 0, EMA weights at step 17 600 of a planned "
                        "30 000; not yet converged by the pre-registered rule) vs SD2-Radar-Large (SD2-initialised radar-"
                        "conditioned single-step predictor; trained earlier with its own LiDAR autoencoder, unmasked "
                        "supervision and fp16 on GPU; weights unmodified). Both evaluated on identical validation frames "
                        "with the same obsmask_v1 observed-region metric code on TPU v6e-1. Thresholds: tau* = argmax mean "
                        f"OR-F@0.25 on the 512-frame validation subset per model/sampler ({tau}); the same tau* is used for "
                        "the complete split. Error bars: 95 % CI of the frame mean from a sequence-level bootstrap. Right: "
                        "measured batch-1 end-to-end latency (median; radar encoding/conditioning + denoiser + LiDAR decoder); "
                        "marker area proportional to calculated GMAC per frame.")
    plt.close(fig)
    return man
