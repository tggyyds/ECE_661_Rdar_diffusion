"""B0 — classical radar points (REVISED_RESEARCH_PLAN §4, P0): OS-CFAR along range on the cascade heatmap + angular
peak picking -> points in the common FoV / range, scored with the SAME per-frame OR-metric code as every model
(train_ldm._host_metrics -> radar_ldm.metrics.frame_metrics). A geometric reference ("what the radar gives"), NOT a
metric lower bound. VALIDATION only (test locked).

Heatmap (our preprocessed cube, manifest): radar_power [R=128, E=32, A=128] = log-power / its 99.9th percentile;
range r_i = i * 0.0592944 m (ColoRadar heatmap_cfg: r = bin * width; max 7.5897 m); elevation / azimuth bin centres
uniform over +-73.0 deg / +-78.3 deg (same spans and the same radar frame as the 128 x 512 LiDAR range image).

Detector (per elevation/azimuth cell, along range; log domain, so the CFAR scale factor is an additive offset):
  OS-CFAR: 8 training + 2 guard cells on each side of the cell under test (reflect padding); threshold = k-th smallest
  training value (k = 12 of 16) + alpha. Range bins with r < rmin are ignored.
  peak: none | az (local max over azimuth +-1) | azel (local max over azimuth +-1 and elevation +-1)
Points -> nearest pixel of the 128 x 512 grid (the 32 x 128 radar cell maps to its centre pixel), nearest return per
pixel; prob = 1 on detected pixels, range = detected range. range_MAE (needs a range at every GT pixel) is not
meaningful for a sparse detector and is blanked.
Selection: (alpha, rmin, peak) maximizing mean OR-F on the 512 selection frames (the same rule used for tau);
evaluation of the selected detector on the complete validation split (held-out = not in the 512).
Test mode (--split test; refused unless TEST_LOCK.json exists): NO selection - only the frozen validation-selected
detector (--fixed alpha,rmin,peak from FINAL_TEST_FREEZE.json) on every test frame -> per_frame_test_selected.csv.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar_ldm.metrics import RANGE_MAX_M  # noqa: E402

R_BIN = RANGE_MAX_M / 128
N_TRAIN, N_GUARD, K_OS = 8, 2, 12
ALPHAS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30]
RMINS = [0.0, 0.5]
PEAKS = ["none", "az", "azel"]
H, W = 128, 512
ROW = np.round(np.linspace(0, H - 1, 32)).astype(int)   # radar elevation bin -> range-image row (uniform, same span)
COL = np.round(np.linspace(0, W - 1, 128)).astype(int)  # radar azimuth bin -> range-image column


def os_cfar(p):
    """p [R, E, A] -> (excess over threshold) [R, E, A]."""
    half = N_TRAIN + N_GUARD
    pp = np.pad(p, ((half, half), (0, 0), (0, 0)), mode="reflect")
    win = np.lib.stride_tricks.sliding_window_view(pp, 2 * half + 1, axis=0)  # [R, E, A, 2*half+1]
    train = np.concatenate([win[..., :N_TRAIN], win[..., -N_TRAIN:]], -1)
    thr = np.partition(train, K_OS - 1, axis=-1)[..., K_OS - 1]
    return p - thr


def detect(p, excess, alpha, rmin, peak):
    det = excess > alpha
    det[: int(np.ceil(rmin / R_BIN)) if rmin > 0 else 1] = False  # bin 0 (DC) always excluded
    if peak in ("az", "azel"):
        nb = [np.roll(p, s, 2) for s in (-1, 1)]
        if peak == "azel":
            nb += [np.roll(p, s, 1) for s in (-1, 1)]
        for q in nb:
            det &= p >= q
    return det


def to_image(det):
    r, e, a = np.nonzero(det)
    img_r = np.full((H, W), np.inf, np.float32)
    rr = r.astype(np.float32) * R_BIN
    np.minimum.at(img_r, (ROW[e], COL[a]), rr)  # nearest return per pixel
    occ = np.isfinite(img_r)
    img_r[~occ] = 0.0
    return occ.astype(np.float32), img_r


def frame_job(job):
    from train_ldm import _host_metrics  # same per-frame metric code as every model
    data, masks, seq, fid, configs = job
    z = np.load(Path(data) / seq / "range_image_pairs" / f"{fid}.npz")
    p = z["radar_power"].astype(np.float32)
    gr = z["lidar"][0].astype(np.float32) * RANGE_MAX_M
    go = z["lidar_mask"][0].astype(bool)
    ex = os_cfar(p)
    out = []
    for (alpha, rmin, peak) in configs:
        det = detect(p, ex, alpha, rmin, peak)
        prob, rng = to_image(det)
        m = _host_metrics((seq, fid, prob, rng, gr, go, masks, f"a{alpha}_r{rmin}_{peak}"))
        m["n_det"] = int(det.sum())
        m["alpha"], m["rmin"], m["peak"] = alpha, rmin, peak
        for k in ("range_MAE_m", "range_err_p95_m", "range_err_max_m"):
            m[k] = float("nan")  # not meaningful for a sparse detector
        out.append(m)
    return out


def run(frames, configs, data, masks, procs, fn):
    jobs = [(data, masks, s, f, configs) for s, f in frames]
    with Pool(procs) as pool:
        rows = [r for rr in pool.imap(frame_job, jobs, chunksize=2) for r in rr]
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(fn, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--latent_cache", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--fixed", default=None, help="test mode: frozen detector 'alpha,rmin,peak' (no selection)")
    a = ap.parse_args()
    from radar_ldm.data import RadarLidarLatentData  # frame lists exactly as evaluate.py (TEST_LOCK enforced)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.split == "test":
        if not (Path(__file__).resolve().parents[2] / "TEST_LOCK.json").exists():
            raise SystemExit("test split locked: write TEST_LOCK.json first (FINAL_TEST_PROTOCOL.md §7)")
        al, rm, pk = a.fixed.split(",")
        best = (float(al), float(rm), pk)
        if best not in set(itertools.product(ALPHAS, RMINS, PEAKS)):
            raise SystemExit(f"--fixed {best} is not a registered grid configuration")
        frames = RadarLidarLatentData(a.data, a.masks, "test", a.latent_cache, allow_test=True).frames
        if a.limit:
            frames = frames[: a.limit]
        rows = run(frames, [best], a.data, a.masks, a.procs, out / "per_frame_test_selected.csv")
        (out / "summary.json").write_text(json.dumps({"split": "test", "fixed": list(best), "frames": len(rows),
                                                      "seconds": time.time() - t0}, indent=2))
        return
    full = RadarLidarLatentData(a.data, a.masks, "validation", a.latent_cache).frames
    sel = RadarLidarLatentData(a.data, a.masks, "validation", a.latent_cache, subset=512).frames[:512]
    if a.limit:
        full, sel = full[: a.limit], sel[: a.limit]
    grid = list(itertools.product(ALPHAS, RMINS, PEAKS))
    rows = run(sel, grid, a.data, a.masks, a.procs, out / "per_frame_val512_grid.csv")
    score = {}
    for c in grid:
        rr = [r for r in rows if (r["alpha"], r["rmin"], r["peak"]) == c]
        score[c] = float(np.mean([r["OR_F"] for r in rr]))
    best = max(score, key=lambda c: (score[c], -abs(c[0] - 0.1)))
    print(json.dumps({"selected": best, "OR_F_val512": score[best], "s": round(time.time() - t0, 1)}), flush=True)
    full_rows = run(full, [best], a.data, a.masks, a.procs, out / "per_frame_valfull_selected.csv")
    sel_keys = set(map(tuple, sel))
    held = [r for r in full_rows if (r["sequence"], r["frame"]) not in sel_keys]
    mean = lambda rr, k: float(np.nanmean([r[k] for r in rr if k in r]))  # noqa: E731
    summ = {"selected": {"alpha": best[0], "rmin": best[1], "peak": best[2]},
            "detector": {"n_train_each_side": N_TRAIN, "n_guard_each_side": N_GUARD, "k_os": K_OS, "range_bin_m": R_BIN},
            "grid": {"alpha": ALPHAS, "rmin": RMINS, "peak": PEAKS},
            "val512_OR_F_by_config": {f"a{c[0]}_r{c[1]}_{c[2]}": v for c, v in score.items()},
            "heldout": {k: mean(held, k) for k in ("OR_CD", "OR_F", "OR_HD95", "OR_IoU", "UPF", "OR_failure", "n_det")},
            "heldout_frames": len(held), "seconds": time.time() - t0,
            "note": "B0 is a geometric reference (what the radar gives), not a metric lower bound; range MAE not defined"}
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ["heldout"]), flush=True)


if __name__ == "__main__":
    main()
