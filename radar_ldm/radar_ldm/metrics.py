"""Per-frame evaluation (DATA_PROTOCOL §5). Host-side numpy; one call per frame.

Inputs (all [128,512]): prob (occupancy probability), rng_m (predicted range, metres), gt_occ, gt_rng_m,
free (verified FREE), hole (HOLE diagnostic), far (unverified FAR), band (static calibration FoV, bool).
Predictions are cropped by the STATIC band (allowed at inference). V = gt_occ | free.

OR-metrics: IoU on V; Chamfer/HD/HD95/F@0.25 between GT OCCUPIED points and predicted points inside V.
Empty prediction (no predicted point in V) -> CD = HD = HD95 = C_PENALTY, F = 0, flagged as failure.
Original protocol: whole image, mask = 0 treated as empty (continuity only).
UPF: predicted-occupied pixels in UNKNOWN ∩ band / predicted-occupied in band, split into HOLE / FAR-rejected /
no-return-in-band; plus predicted-occupied outside the band before cropping (OUTFOV rate).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

H, W = 128, 512
RANGE_MAX_M = 7.5896825790464
C_PENALTY = RANGE_MAX_M
EL = np.linspace(-1.27362585068, 1.27362585068, H)
AZ = np.linspace(-1.3669834137, 1.3669834137, W)
_EL, _AZ = np.meshgrid(EL, AZ, indexing="ij")
RAYS = np.stack((np.cos(_EL) * np.cos(_AZ), np.cos(_EL) * np.sin(_AZ), np.sin(_EL)), -1)  # [H,W,3]
RANGE_BINS = np.arange(0, 8.0, 1.0)


def points(mask, rng_m):
    return RAYS[mask] * rng_m[mask][:, None]


def chamfer_family(pred_pts, gt_pts, thr=0.25):
    if len(gt_pts) == 0:
        return None
    if len(pred_pts) == 0:
        return {"CD": C_PENALTY, "HD": C_PENALTY, "HD95": C_PENALTY, "F": 0.0, "P": 0.0, "R": 0.0, "failure": 1}
    d_pg = cKDTree(gt_pts).query(pred_pts, workers=1)[0]
    d_gp = cKDTree(pred_pts).query(gt_pts, workers=1)[0]
    p, r = float((d_pg <= thr).mean()), float((d_gp <= thr).mean())
    return {"CD": float(0.5 * (d_pg.mean() + d_gp.mean())), "HD": float(max(d_pg.max(), d_gp.max())),
            "HD95": float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))),
            "F": 2 * p * r / (p + r) if p + r > 0 else 0.0, "P": p, "R": r, "failure": 0}


def frame_metrics(prob, rng_m, gt_occ, gt_rng_m, free, hole, far, band, tau=0.5, bands_rows=None):
    pred_raw = prob >= tau
    pred = pred_raw & band
    V = gt_occ | free
    unknown = ~V
    out = {"tau": tau, "n_gt": int(gt_occ.sum()), "n_pred_band": int(pred.sum()), "n_pred_in_V": int((pred & V).sum())}
    tp, fp, fn = (pred & gt_occ).sum(), (pred & free).sum(), (~pred & gt_occ).sum()
    out["OR_IoU_tp"], out["OR_IoU_fp"], out["OR_IoU_fn"] = int(tp), int(fp), int(fn)
    out["OR_IoU"] = float(tp / max(1, tp + fp + fn))
    if gt_occ.any():
        e_occ = np.abs(rng_m - gt_rng_m)[gt_occ]
        out["range_MAE_m"], out["range_err_p95_m"], out["range_err_max_m"] = float(e_occ.mean()), float(np.percentile(e_occ, 95)), float(e_occ.max())
    else:
        out["range_MAE_m"] = out["range_err_p95_m"] = out["range_err_max_m"] = float("nan")
    cf = chamfer_family(points(pred & V, rng_m), points(gt_occ, gt_rng_m))
    if cf is not None:
        out.update({f"OR_{k}": v for k, v in cf.items()})
    # original protocol (continuity only): whole image, mask=0 -> empty, no band crop
    tpo, fpo, fno = (pred_raw & gt_occ).sum(), (pred_raw & ~gt_occ).sum(), (~pred_raw & gt_occ).sum()
    out["orig_IoU"] = float(tpo / max(1, tpo + fpo + fno))
    co = chamfer_family(points(pred_raw, rng_m), points(gt_occ, gt_rng_m))
    if co is not None:
        out.update({f"orig_{k}": v for k, v in co.items()})
    # UPF breakdown
    pb = max(1, int(pred.sum()))
    out["UPF"] = float((pred & unknown).sum() / pb)
    out["UPF_hole"] = float((pred & hole & unknown).sum() / pb)
    out["UPF_far_rejected"] = float((pred & far & ~free & unknown).sum() / pb)
    out["UPF_noreturn"] = float((pred & unknown & ~hole & ~(far & ~free)).sum() / pb)
    out["pred_outside_band_frac_of_raw"] = float((pred_raw & ~band).sum() / max(1, pred_raw.sum()))
    # range bins (GT range) — completeness/accuracy on OCCUPIED pixels
    if gt_occ.any():
        e = np.abs(rng_m - gt_rng_m)
        for lo in RANGE_BINS[:-1]:
            m = gt_occ & (gt_rng_m >= lo) & (gt_rng_m < lo + 1)
            out[f"rbin{int(lo)}_n"] = int(m.sum())
            out[f"rbin{int(lo)}_MAE"] = float(e[m].mean()) if m.any() else float("nan")
            out[f"rbin{int(lo)}_recall"] = float((pred & m).sum() / max(1, m.sum()))
    # elevation bands (rows) — occupancy F1 on V and range MAE
    if bands_rows is not None:
        for k, (r0, r1) in enumerate(bands_rows):
            sl = slice(r0, r1)
            t_, f_, n_ = (pred[sl] & gt_occ[sl]).sum(), (pred[sl] & free[sl]).sum(), (~pred[sl] & gt_occ[sl]).sum()
            out[f"eband{k}_F1"] = float(2 * t_ / max(1, 2 * t_ + f_ + n_))
            out[f"eband{k}_nV"] = int(V[sl].sum())
            out[f"eband{k}_MAE"] = float(np.abs(rng_m - gt_rng_m)[sl][gt_occ[sl]].mean()) if gt_occ[sl].any() else float("nan")
    return out


def elevation_bands(band, n=6):
    rows = np.where(band.any(1))[0]
    edges = np.linspace(rows.min(), rows.max() + 1, n + 1).round().astype(int)
    return list(zip(edges[:-1], edges[1:]))
