"""F28 — Pre-registered criterion A (REVISED_RESEARCH_PLAN §1) with 3 Tiny-S seeds (measured + calculated).

  A1 quality:      Tiny-S DDIM-1 OR-Chamfer <= 1.15 x SD2-Radar-Large AND OR-F@0.25 >= SD2 - 0.05
                   ("lightweight costs real accuracy" if Chamfer > 1.30 x SD2)
  A2 efficiency:   >= 5x fewer GMAC/frame AND >= 100x fewer parameters than SD2 (calculated architecture properties)
  A3 scaling:      Tiny-L improves on Tiny-S by < 10 % Chamfer (diminishing returns); > 20 % -> report as a trade-off
Decision rule (frozen in FINAL_TEST_PROTOCOL.md §5 before any test access): each quantity is estimated on the 3-seed
mean of Tiny-S (SD2 and Tiny-L: one seed) with a two-stage bootstrap (sequences resampled and shared by all models;
Tiny-S seeds resampled), 2000 resamples, seed 0. A clause is MET if its 95 % CI lies entirely on the passing side,
NOT MET if entirely on the failing side, otherwise UNDETERMINED. Per-seed values (paired sequence bootstrap) are
reported next to the pooled value. Complete criterion A = A1 and A2 and A3. Tiny-L's own parameter ratio (vs SD2) is
reported because Tiny-L can never pass criterion A by quality alone.
Frames: validation = 4664 held-out frames at each model's tau* (selection on the 512); test (ECE661_SPLIT=test) = every
test frame at the FROZEN tau*.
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
import split_mode as SM  # noqa: E402
import style  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F22 = _load("F22", "F22_tinys_vs_sd2_validation.py")
F24 = _load("F24", "F24_regression_scaling_validation.py")
F25 = _load("F25", "F25_claim_c_seeds_validation.py")
VAL_DATA = common.ROOT / "figures" / "data"
FIG = {"id": SM.fig_id("F28"), "slug": f"criterion_a_{SM.SPLIT}",
       "title": f"Pre-registered criterion A with three Tiny-S seeds ({SM.SPLIT})", "kind": "measured", "status": "final",
       "sources": ([str(SM.RT / "eval") + "/*", "review/FINAL_TEST_FREEZE.json"] if SM.TEST else
                   ["results/batch_d2/tinyl_*", "results/c1/sd2_*", "results/c3/tiny30000_*", "results/batch_e1r/*",
                    "results/batch_e2*/*", "figures/data/F24_tau_star.json"]) + ["figures/data/F24_efficiency.csv"]}
DATA_TAB = SM.data("F28_criterion_a.csv")
DATA_VER = SM.data("F28_criterion_a.json")
CD_PASS, CD_FAIL, F_MARGIN, GMAC_MIN, PARAM_MIN, L_PASS, L_FAIL = 1.15, 1.30, 0.05, 5.0, 100.0, 0.10, 0.20
NB = 2000


def _by_tau(fn):
    by = {}
    for r in csv.DictReader(open(fn)):
        by.setdefault(round(float(r["tau"]), 2), {})[(r["sequence"], r["frame"])] = r
    return by


def _frames():
    """-> tiny {seed: {key: row}}, sd2 {key: row}, tinyl {key: row} or None, all on identical frames."""
    rule = "tau_star_from_val512:heldout"
    tiny = {s: F25._select(F25.SEEDS[s])[0]["tiny_ddim1"][rule] for s in sorted(F25.SEEDS)}
    keys = set(tiny[0])
    if SM.TEST:
        sd2 = _by_tau(SM.RT / "eval/sd2/per_frame_single_correct.csv")[round(SM.frozen_tau("sd2", "single"), 2)]
        fl = SM.RT / "eval/tinyl_s0/per_frame_ddim1_correct.csv"
        tinyl = _by_tau(fl)[round(SM.frozen_tau("tinyl_s0", "ddim1"), 2)] if fl.exists() else None
    else:
        tau24 = json.load(open(VAL_DATA / "F24_tau_star.json"))["tau_star"]
        def held(key):
            _d, dfull, _c, root, cfg, _l = F24.MODELS[key]
            by = _by_tau(root / dfull / f"per_frame_{cfg}_correct.csv")
            return {k: v for k, v in by[round(float(tau24[key]), 2)].items() if k in keys}
        sd2, tinyl = held("sd2"), held("tinyl_ddim1")
    for name, d in [("sd2", sd2), ("tinyl", tinyl)] + [(f"tiny s{s}", v) for s, v in tiny.items()]:
        if d is not None and set(d) != keys:
            raise RuntimeError(f"{name}: frame set differs ({len(d)} vs {len(keys)})")
    return tiny, sd2, tinyl, sorted(keys)


def _seqmat(rows_by_key, keys, metric, seq_idx, n_seq):
    v = np.array([float(rows_by_key[k][metric]) for k in keys])
    return np.bincount(seq_idx, v, minlength=n_seq), np.bincount(seq_idx, minlength=n_seq).astype(float)


def _two_stage(stat, tiny_sums, other_sums, n_seq):
    """stat(tiny_mean, other_mean) on seed-averaged Tiny-S; sequences resampled (shared), Tiny-S seeds resampled."""
    rng = np.random.default_rng(0)
    nt = len(tiny_sums)
    def means(sums, sq):
        return sums[0][sq].sum() / sums[1][sq].sum()
    out = []
    for _ in range(NB):
        sq = rng.integers(0, n_seq, n_seq)
        st = rng.integers(0, nt, nt)
        t = np.mean([means(tiny_sums[i], sq) for i in st])
        out.append(stat(t, means(other_sums, sq)))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def _verdict(lo, hi, pass_side, thr):
    """pass_side 'le' (pass if value <= thr) or 'ge'."""
    if pass_side == "le":
        return "met" if hi <= thr else ("not met" if lo > thr else "undetermined")
    return "met" if lo >= thr else ("not met" if hi < thr else "undetermined")


def build():
    common.require(VAL_DATA / "F24_efficiency.csv")
    tiny, sd2, tinyl, keys = _frames()
    seqs = sorted({k[0] for k in keys})
    seq_idx = np.array([seqs.index(k[0]) for k in keys])
    n = len(seqs)
    E = {r["model"]: r for r in csv.DictReader(open(VAL_DATA / "F24_efficiency.csv"))}
    rows = []
    # ---- A1 quality: ratio of OR-CD, difference of OR-F (pooled 3-seed + per seed) -----------------------------
    tsum = {m: [_seqmat(tiny[s], keys, m, seq_idx, n) for s in sorted(tiny)] for m in ("OR_CD", "OR_F")}
    ssum = {m: _seqmat(sd2, keys, m, seq_idx, n) for m in ("OR_CD", "OR_F")}
    mean = lambda d, m: float(np.mean([float(d[k][m]) for k in keys]))  # noqa: E731
    tcd = float(np.mean([mean(tiny[s], "OR_CD") for s in tiny]))
    tf = float(np.mean([mean(tiny[s], "OR_F") for s in tiny]))
    ratio = tcd / mean(sd2, "OR_CD")
    lo, hi = _two_stage(lambda t, o: t / o, tsum["OR_CD"], ssum["OR_CD"], n)
    per = []
    for s in sorted(tiny):
        r_, rlo, rhi = F22._ratio_ci(sd2, tiny[s], keys, "OR_CD", NB)
        per.append(f"s{s} {r_:.4f} [{rlo:.4f}, {rhi:.4f}]")
    v = _verdict(lo, hi, "le", CD_PASS)
    rows.append({"clause": "A1", "quantity": "OR-CD ratio Tiny-S DDIM-1 / SD2", "point": ratio, "ci_lo": lo, "ci_hi": hi,
                 "threshold": f"<= {CD_PASS} (falsified if > {CD_FAIL})", "verdict": v,
                 "falsified": bool(lo > CD_FAIL), "per_seed": "; ".join(per)})
    dF = tf - mean(sd2, "OR_F")
    lo, hi = _two_stage(lambda t, o: t - o, tsum["OR_F"], ssum["OR_F"], n)
    per = []
    for s in sorted(tiny):
        d_, dlo, dhi, _ = F22._paired_diff(sd2, tiny[s], keys, "OR_F", NB)
        per.append(f"s{s} {d_:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
    rows.append({"clause": "A1", "quantity": "OR-F difference Tiny-S DDIM-1 - SD2", "point": dF, "ci_lo": lo, "ci_hi": hi,
                 "threshold": f">= -{F_MARGIN}", "verdict": _verdict(lo, hi, "ge", -F_MARGIN), "falsified": "",
                 "per_seed": "; ".join(per)})
    # ---- A2 efficiency (calculated) ------------------------------------------------------------------------------
    g = float(E["sd2"]["GMAC_per_frame"]) / float(E["tiny_ddim1"]["GMAC_per_frame"])
    p = float(E["sd2"]["params_M"]) / float(E["tiny_ddim1"]["params_M"])
    rows.append({"clause": "A2", "quantity": "GMAC ratio SD2 / Tiny-S DDIM-1 (calculated)", "point": g, "ci_lo": "", "ci_hi": "",
                 "threshold": f">= {GMAC_MIN}", "verdict": "met" if g >= GMAC_MIN else "not met", "falsified": "", "per_seed": ""})
    rows.append({"clause": "A2", "quantity": "parameter ratio SD2 / Tiny-S (calculated)", "point": p, "ci_lo": "", "ci_hi": "",
                 "threshold": f">= {PARAM_MIN}", "verdict": "met" if p >= PARAM_MIN else "not met", "falsified": "", "per_seed": ""})
    pl = float(E["sd2"]["params_M"]) / float(E["tinyl_ddim1"]["params_M"])
    rows.append({"clause": "info", "quantity": "parameter ratio SD2 / Tiny-L (calculated; Tiny-L is not lightweight by A2)",
                 "point": pl, "ci_lo": "", "ci_hi": "", "threshold": f">= {PARAM_MIN}",
                 "verdict": "met" if pl >= PARAM_MIN else "not met", "falsified": "", "per_seed": ""})
    # ---- A3 scaling: improvement of Tiny-L over Tiny-S (3-seed mean) --------------------------------------------
    if tinyl is not None:
        lsum = _seqmat(tinyl, keys, "OR_CD", seq_idx, n)
        imp = 1 - mean(tinyl, "OR_CD") / tcd
        lo, hi = _two_stage(lambda t, o: 1 - o / t, tsum["OR_CD"], lsum, n)
        per = []
        for s in sorted(tiny):
            r_, rlo, rhi = F22._ratio_ci(tiny[s], tinyl, keys, "OR_CD", NB)
            per.append(f"s{s} {1 - r_:.4f} [{1 - rhi:.4f}, {1 - rlo:.4f}]")
        rows.append({"clause": "A3", "quantity": "Chamfer improvement of Tiny-L DDIM-1 over Tiny-S DDIM-1 (1 - L/S)",
                     "point": imp, "ci_lo": lo, "ci_hi": hi, "threshold": f"< {L_PASS} (trade-off if > {L_FAIL})",
                     "verdict": _verdict(lo, hi, "le", L_PASS), "falsified": bool(lo > L_FAIL), "per_seed": "; ".join(per)})
    else:
        rows.append({"clause": "A3", "quantity": "Chamfer improvement of Tiny-L over Tiny-S", "point": "", "ci_lo": "",
                     "ci_hi": "", "threshold": f"< {L_PASS}", "verdict": "not tested (Tiny-L not evaluated)",
                     "falsified": "", "per_seed": ""})
    with open(DATA_TAB, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    clause = {c: [r["verdict"] for r in rows if r["clause"] == c] for c in ("A1", "A2", "A3")}
    cv = {c: ("met" if all(x == "met" for x in v) else "not met" if any(x == "not met" for x in v) else
              "not tested" if any(x.startswith("not tested") for x in v) else "undetermined") for c, v in clause.items()}
    overall = "met" if all(x == "met" for x in cv.values()) else ("not met" if any(x == "not met" for x in cv.values())
                                                                 else "not established")
    DATA_VER.write_text(json.dumps({"split": SM.SPLIT, "frames": len(keys), "tiny_seeds": sorted(tiny), "clauses": cv,
                                    "criterion_A": overall, "rule": "met = 95 % CI entirely on the passing side; not met = "
                                    "entirely on the failing side; otherwise undetermined (FINAL_TEST_PROTOCOL.md §5)",
                                    "tiny_m": "not trained"}, indent=2))


def plot():
    common.require(DATA_TAB, DATA_VER)
    T = list(csv.DictReader(open(DATA_TAB)))
    V = json.load(open(DATA_VER))
    C = style.OKABE_ITO
    fig, ax = plt.subplots(1, 3, figsize=(style.FULL_W, 2.2))
    spec = [("OR-CD ratio Tiny-S DDIM-1 / SD2", ax[0], [(CD_PASS, "1.15 (pass ≤)"), (CD_FAIL, "1.30 (falsified >)")], "OR-Chamfer ratio Tiny-S / SD2"),
            ("OR-F difference Tiny-S DDIM-1 - SD2", ax[1], [(-F_MARGIN, "−0.05 (pass ≥)")], "ΔOR-F@0.25, Tiny-S − SD2"),
            ("Chamfer improvement of Tiny-L DDIM-1 over Tiny-S DDIM-1 (1 - L/S)", ax[2], [(L_PASS, "10 % (pass <)"), (L_FAIL, "20 % (trade-off >)")],
             "Chamfer improvement Tiny-L over Tiny-S")]
    for q, a, lines, xl in spec:
        r = next((x for x in T if x["quantity"] == q and x["point"] != ""), None)
        if r is None:
            a.text(0.5, 0.5, "not tested", ha="center", va="center", transform=a.transAxes)
            a.set_axis_off()
            continue
        items = []
        for ps in [x for x in r["per_seed"].split("; ") if x]:
            lab, rest = ps.split(" ", 1)
            pt, ci = rest.split(" [")
            lo_, hi_ = ci.rstrip("]").split(", ")
            items.append((f"Tiny-S {lab}", float(pt), float(lo_), float(hi_), C["blue"], "o"))
        items.append(("pooled (3 seeds)", float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"]), "black", "D"))
        for i, (lab, pt, lo_, hi_, c, mk) in enumerate(items):
            a.errorbar(pt, i, xerr=[[pt - lo_], [hi_ - pt]], fmt=mk, color=c, ms=3.5, capsize=2, lw=0.9)
        for li, (x, lab) in enumerate(lines):
            a.axvline(x, color=C["vermillion"], lw=0.7, ls="--")
            a.text(x, len(items) - 0.5 + 0.45 * li, lab, fontsize=5, color=C["vermillion"], ha="center", va="bottom",
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
        a.set_yticks(range(len(items)))
        a.set_yticklabels([x[0] for x in items], fontsize=5.5)
        a.set_ylim(-0.6, len(items) + 0.6)
        a.set_xlabel(xl, fontsize=6)
        part = {"OR-CD ratio": " (Chamfer)", "OR-F differ": " (F-score)"}.get(q[:11], "")
        a.set_title(f"{r['clause']}{part}: {r['verdict']}", fontsize=6.5)
    fig.tight_layout()
    a2 = [x for x in T if x["clause"] in ("A2", "info")]
    cap = SM.caption(
        f"Pre-registered criterion A on {V['frames']} held-out VALIDATION frames (each model at its tau* chosen on the 512 "
        "selection frames). A1: Tiny-S DDIM-1 vs SD2-Radar-Large, per Tiny-S seed (paired sequence bootstrap) and pooled "
        "over 3 seeds (two-stage bootstrap: sequences shared, Tiny-S seeds resampled); A3: Chamfer improvement of Tiny-L "
        "(1 seed) over Tiny-S. A clause is met only if its 95 % CI lies entirely on the passing side, not met if entirely on "
        "the failing side, otherwise undetermined. A2 (calculated): " + "; ".join(f"{x['quantity']} {float(x['point']):.1f}x "
        f"({x['verdict']})" for x in a2) + f". Clauses: {V['clauses']}; complete criterion A: {V['criterion_A']}. "
        "Tiny-M was not trained. Observed-region metrics.",
        [("held-out VALIDATION frames (each model at its tau* chosen on the 512 selection frames)",
          "TEST frames (each model at its tau* frozen from the 512 validation selection frames)")])
    man = common.export(fig, FIG, [DATA_TAB, DATA_VER], cap)
    plt.close(fig)
    return man
