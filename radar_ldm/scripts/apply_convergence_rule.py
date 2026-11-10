"""Apply the pre-registered J4 step decision (review/MASTER_PLAN.md):
  "if J4's val OR-Chamfer at 15 k is within 2 % of 30 k, all later runs use 15 k".

Metric: mean OR-Chamfer of the in-training validation (fixed 512-frame validation subset, DDIM-1, correct radar, tau 0.5,
EMA weights) - the metric both checkpoints were logged with. Threshold 2 % is NOT changed here. Decision uses the point
estimate as registered; a paired sequence-level bootstrap CI of the relative difference is reported as context only.
Refuses to decide unless both files exist and cover the identical frame set.
  python apply_convergence_rule.py --run results/runs/j4_tinys_x0cos_s0 --out results/runs/j4_tinys_x0cos_s0/convergence_rule.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

THRESH = 0.02


def load(fn, cfg="ddim1"):
    return {(r["sequence"], r["frame"]): float(r["OR_CD"]) for r in csv.DictReader(open(fn)) if r["config"] == cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--early", type=int, default=15000)
    ap.add_argument("--late", type=int, default=30000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fe, fl = Path(a.run) / f"val_step{a.early:06d}.csv", Path(a.run) / f"val_step{a.late:06d}.csv"
    if not fl.exists():
        raise SystemExit(f"NOT DECIDABLE: {fl} does not exist (rule compares {a.early} with {a.late})")
    e, l_ = load(fe), load(fl)
    if set(e) != set(l_):
        raise SystemExit(f"NOT DECIDABLE: frame sets differ ({len(e)} vs {len(l_)})")
    keys = sorted(e)
    ve, vl = np.array([e[k] for k in keys]), np.array([l_[k] for k in keys])
    rel = (ve.mean() - vl.mean()) / vl.mean()
    seq = np.array([k[0] for k in keys])
    us, rng, bs = np.unique(seq), np.random.default_rng(0), []
    for _ in range(2000):
        idx = np.concatenate([np.flatnonzero(seq == s) for s in rng.choice(us, len(us))])
        bs.append((ve[idx].mean() - vl[idx].mean()) / vl[idx].mean())
    res = {"rule": "val OR-Chamfer at 15k within 2 % of 30k -> later runs use 15k (MASTER_PLAN.md)",
           "metric": "mean OR_CD, 512-frame validation subset, ddim1, correct radar, tau 0.5, EMA",
           "frames": len(keys), f"OR_CD_{a.early}": float(ve.mean()), f"OR_CD_{a.late}": float(vl.mean()),
           "rel_diff_early_minus_late_over_late": float(rel), "threshold": THRESH,
           "rel_diff_95ci_sequence_bootstrap_context_only": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "decision": f"use {a.early // 1000}k for later runs" if abs(rel) <= THRESH else f"use {a.late // 1000}k for later runs"}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
