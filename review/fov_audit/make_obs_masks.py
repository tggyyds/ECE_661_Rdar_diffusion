"""Deterministic observation-mask sidecars for the cascade range-image dataset (local CPU).

For every frame of coloradar_cascade_full_power_doppler_sync60ms (original npz files are NOT modified)
this writes a 3-class label over the 128x512 radar range-image grid:

  OCCUPIED (1) LiDAR return with radar-frame range <= 7.5897 m in this pixel (== stored lidar_mask, checked)
  FREE     (2) verified observed free space:
               (a) FAR: no return <= 7.5897 m in the pixel, but >= 1 LiDAR return beyond 7.5897 m whose
                   radar-frame direction falls in the pixel, and
               (b) parallax check passed: the LiDAR beam to that far point and the radar pixel ray start at
                   origins 0.216 m apart, so the beam certifies the radar ray only up to the separation
                   s(d) = |O_L - O_R| * (1 - d/|P|) at range d. FREE is kept only if no observed LiDAR return
                   (range <= 7.5897 m + 0.2 m) lies within s(d) + pixel half-footprint + 2 cm of the radar ray
                   for any d in [0.3 m, 7.5897 m] (0.05 m steps). Otherwise the pixel is UNKNOWN.
  UNKNOWN  (0) everything else: no return at all (sky / glass / absorber / max range), sampling gaps,
               FAR pixels failing the parallax check, and directions outside the LiDAR vertical FoV.
               Missing returns are never treated as free.

Output (separate directory; the dataset directory is never written):
  <out>/static_fov.npz        band_any / band_far [128,512] bool (calibration-derived LiDAR-observable band), angle tables
  <out>/<sequence>.npz        frame_ids[N] (npz stem), radar_ts[N], lidar_ts[N],
                              occ_bits, free_bits, far_bits (unverified FAR), hole_bits : uint8 [N, 8192]
                              (np.packbits of bool[128,512] row-major; row 0 = -73.0 deg elevation)
  <out>/obs_mask_manifest.json provenance hashes, constants, validation counters, per-split/per-sequence stats
Run:  python make_obs_masks.py --out ~/datasets/zjufast/coloradar_cascade_obsmask_v1 --workers 32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fov_audit as fa  # noqa: E402  calibration, grid, LiDAR loader (verified to reproduce stored masks exactly)

VERSION = "obsmask_v1"
LIDAR_EL_LO_DEG, LIDAR_EL_HI_DEG = -16.20, 17.09  # measured LiDAR vertical FoV (FOV_AUDIT.md §2)
UNKNOWN, OCCUPIED, FREE = 0, 1, 2
RAY_D = np.arange(0.30, fa.RMAX, 0.05)  # sample ranges along each radar pixel ray
PIX_HALF_FOOTPRINT_RAD = 0.5 * np.hypot(np.radians(146.0 / 127), np.radians(156.6 / 511))  # half pixel diagonal
NOISE_M = 0.02
O_L = fa.coloradar_sensor_to_sensor(np.zeros((1, 3)), fa.R_L, fa.T_L, fa.R_C, fa.T_C)[0]  # LiDAR origin, radar frame
BASELINE = float(np.linalg.norm(O_L))
AZ, EL = np.meshgrid(fa.col_az, fa.row_el)
DIRS = np.stack((np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)), -1)  # [H,W,3] radar pixel rays


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def static_band(rmin=0.5):
    out = {}
    # band_any must also cover directions certified FREE by returns beyond 7.59 m (parallax converges with range)
    for name, ranges in (("band_any", (0.5, 1.0, 2.0, 4.0, fa.RMAX, 15.0, 30.0, 100.0)), ("band_far", (fa.RMAX,))):
        m = np.zeros((fa.H, fa.W), bool)
        for d in ranges:
            q = fa.coloradar_sensor_to_sensor((DIRS * d).reshape(-1, 3), fa.R_C, fa.T_C, fa.R_L, fa.T_L)
            e = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))).reshape(fa.H, fa.W)
            m |= (e >= LIDAR_EL_LO_DEG) & (e <= LIDAR_EL_HI_DEG)
        out[name] = m
    return out


def label_frame(lidar_bin):
    pts = fa.load_lidar(Path(lidar_bin))
    nonzero = np.linalg.norm(pts, axis=1) > 0  # (0,0,0) = Ouster "no return": carries no geometry
    q = fa.coloradar_sensor_to_sensor(pts[nonzero], fa.R_L, fa.T_L, fa.R_C, fa.T_C)
    r = np.linalg.norm(q, axis=1)
    az = np.arctan2(q[:, 1], q[:, 0])
    el = np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))
    fov = (az >= fa.AZMIN) & (az <= fa.AZMAX) & (el >= fa.ELMIN) & (el <= fa.ELMAX) & np.isfinite(r) & (r > 0)
    w = np.clip(np.rint((az - fa.AZMIN) / (fa.AZMAX - fa.AZMIN) * (fa.W - 1)).astype(int), 0, fa.W - 1)
    h = np.clip(np.rint((el - fa.ELMIN) / (fa.ELMAX - fa.ELMIN) * (fa.H - 1)).astype(int), 0, fa.H - 1)
    near, far = fov & (r <= fa.RMAX), fov & (r > fa.RMAX)
    occ = np.zeros((fa.H, fa.W), bool)
    occ[h[near], w[near]] = True
    farhit = np.zeros((fa.H, fa.W), bool)
    farhit[h[far], w[far]] = True
    # nearest far return per FAR pixel (its range |P| sets the parallax separation profile)
    far_r = np.full((fa.H, fa.W), np.inf)
    np.minimum.at(far_r, (h[far], w[far]), r[far])
    far_px = farhit & ~occ
    # parallax / occlusion check against all observed returns (any direction) within range + margin
    obs = q[r <= fa.RMAX + 0.2]
    free = far_px.copy()
    conflicts = 0
    if far_px.any() and len(obs):
        tree = cKDTree(obs)
        ii, jj = np.nonzero(far_px)
        P = far_r[ii, jj]  # [K]
        samples = DIRS[ii, jj][:, None, :] * RAY_D[None, :, None]  # [K,S,3]
        sep = BASELINE * np.clip(1 - RAY_D[None, :] / P[:, None], 0, 1)  # [K,S]
        tol = sep + RAY_D[None, :] * PIX_HALF_FOOTPRINT_RAD + NOISE_M
        dist, _ = tree.query(samples.reshape(-1, 3), k=1, distance_upper_bound=float(tol.max()))
        bad = (dist.reshape(tol.shape) < tol).any(1)
        free[ii[bad], jj[bad]] = False
        conflicts = int(bad.sum())
    anyhit = occ | farhit
    nb = np.zeros_like(anyhit)
    for dh in (-1, 0, 1):
        for dw in (-1, 0, 1):
            nb |= np.roll(np.roll(anyhit, dh, 0), dw, 1)
    hole = ~anyhit & nb
    return occ, free, far_px, hole, conflicts


def process_sequence(args):
    seq, entries, out_dir = args
    entries = sorted(entries, key=lambda e: e["output"])
    n = len(entries)
    shape = (n, fa.H * fa.W // 8)
    occ_b, free_b, far_b, hole_b = (np.zeros(shape, np.uint8) for _ in range(4))
    mismatches = conflicts = far_total = 0
    for i, e in enumerate(entries):
        occ, free, far_px, hole, c = label_frame(e["lidar_source"])
        stored = np.load(e["output"])["lidar_mask"][0].astype(bool)
        mismatches += int((stored ^ occ).sum())
        conflicts += c
        far_total += int(far_px.sum())
        assert not (occ & free).any() and not (free & ~far_px).any()
        occ_b[i], free_b[i], far_b[i], hole_b[i] = (np.packbits(x) for x in (occ, free, far_px, hole))
    np.savez_compressed(Path(out_dir) / f"{seq}.npz",
                        frame_ids=np.array([Path(e["output"]).stem for e in entries]),
                        radar_ts=np.array([e["radar_timestamp_s"] for e in entries]),
                        lidar_ts=np.array([e["lidar_timestamp_s"] for e in entries]),
                        occ_bits=occ_b, free_bits=free_b, far_bits=far_b, hole_bits=hole_b)
    frac = lambda b: float(np.unpackbits(b, axis=1).mean())  # noqa: E731
    o, f = frac(occ_b), frac(free_b)
    return {"sequence": seq, "frames": n, "occ_mismatch_pixels_vs_stored": mismatches,
            "far_pixels": far_total, "far_rejected_by_parallax_check": conflicts,
            "occupied_frac": o, "free_frac": f, "far_unverified_frac": frac(far_b), "hole_frac": frac(hole_b),
            "unknown_frac": 1 - o - f}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bands = static_band()
    np.savez_compressed(out / "static_fov.npz", **bands, row_elevation_rad=fa.row_el, col_azimuth_rad=fa.col_az)
    manifest = json.load(open(fa.DATA / "manifest.json"))
    splits = json.load(open(fa.DATA / "splits.json"))["sequences"]
    split_of = {s: k for k, v in splits.items() for s in v}
    by_seq: dict = {}
    for ent in manifest:
        by_seq.setdefault(ent["sequence"], []).append(ent)
    jobs = [(s, v, str(out)) for s, v in sorted(by_seq.items())]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(process_sequence, jobs))
    per_split: dict = {}
    for r in results:
        r["split"] = split_of.get(r["sequence"], "unassigned")
        d = per_split.setdefault(r["split"], {"frames": 0, "occupied": 0.0, "free": 0.0, "far_unverified": 0.0})
        d["frames"] += r["frames"]
        for k, src in (("occupied", "occupied_frac"), ("free", "free_frac"), ("far_unverified", "far_unverified_frac")):
            d[k] += r[src] * r["frames"]
    for d in per_split.values():
        for k in ("occupied", "free", "far_unverified"):
            d[k] /= d["frames"]
        d["unknown"] = 1 - d["occupied"] - d["free"]
    far = sum(r["far_pixels"] for r in results)
    rej = sum(r["far_rejected_by_parallax_check"] for r in results)
    meta = {
        "version": VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "runtime_s": round(time.time() - t0, 1),
        "classes": {"UNKNOWN": UNKNOWN, "OCCUPIED": OCCUPIED, "FREE": FREE},
        "label_rule": "label = OCCUPIED if occ else FREE if free else UNKNOWN",
        "storage": "per-sequence npz; *_bits = np.packbits(bool[128,512].ravel()) row-major; row 0 = -73.0 deg elevation; col 0 = -78.3 deg azimuth",
        "constants": {"range_max_m": fa.RMAX, "azimuth_rad": [fa.AZMIN, fa.AZMAX], "elevation_rad": [fa.ELMIN, fa.ELMAX],
                      "lidar_vertical_fov_deg": [LIDAR_EL_LO_DEG, LIDAR_EL_HI_DEG],
                      "radar_lidar_baseline_m": BASELINE, "ray_samples_m": [float(RAY_D[0]), float(RAY_D[-1]), 0.05],
                      "pixel_half_footprint_rad": float(PIX_HALF_FOOTPRINT_RAD), "noise_margin_m": NOISE_M},
        "provenance": {"script_sha256": sha256(__file__), "fov_audit_sha256": sha256(fa.__file__),
                       "manifest_sha256": sha256(fa.DATA / "manifest.json"), "splits_sha256": sha256(fa.DATA / "splits.json"),
                       "base_to_lidar_sha256": sha256(fa.CALIB / "transforms/base_to_lidar.txt"),
                       "base_to_cascade_sha256": sha256(fa.CALIB / "transforms/base_to_cascade.txt")},
        "static_fov": {k: {"rows": int(v.any(1).sum()), "pixel_frac": float(v.mean())} for k, v in bands.items()},
        "validation": {"total_frames": int(sum(r["frames"] for r in results)), "manifest_frames": len(manifest),
                       "occ_mismatch_pixels_vs_stored_lidar_mask": int(sum(r["occ_mismatch_pixels_vs_stored"] for r in results)),
                       "far_pixels_total": far, "far_rejected_by_parallax_check": rej,
                       "far_rejected_frac": rej / far if far else None},
        "per_split": per_split, "per_sequence": results,
    }
    (out / "obs_mask_manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "per_sequence"}, indent=1))


if __name__ == "__main__":
    main()
