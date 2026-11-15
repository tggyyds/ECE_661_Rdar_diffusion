"""Claim C remaining arms on CPU (review/CLAIM_C_PROTOCOL_ADDENDUM.md; PROPOSED — run for results only after approval).

Per validation frame (full split, in evaluate.py's order, so the deployed draw reproduces the valfull evaluation noise):
  boundary region B(δ) = dilate(D(δ), 5x5) ∩ V ∩ band; D = GT-occupied pixels with an in-band 4-neighbour that is
  GT-occupied with |Δr| > δ, or verified FREE.
  BR_MAE_d<δ>              mean |r̂ − r| on B ∩ gt_occ (deployed draw; tau-independent)
  BR_occerr_d<δ>_t<τ>      (FP + FN) / |B| at occupancy threshold τ (FP in B ∩ free, FN in B ∩ gt_occ)
Diffusion checkpoints additionally (K draws, DDIM-1; draw 0 = deployed draw = evaluate.py noise, seed 1234, batch order;
draw k ≥ 1: torch.Generator().manual_seed(1_000_003 * k + frame_index)):
  unc_rho        Spearman ρ(std_k r̂, |r̂₀ − r|) over gt_occ ∩ band pixels
  unc_rho_meanerr Spearman ρ(std, |mean_k r̂ − r|)
  unc_ause, unc_ause_random, unc_ause_ratio   sparsification by std vs oracle (removal fractions 0..0.99)
Outputs: per_frame_claimc.csv, eval_meta.json (args, checkpoint sha256, frame list, selection-512 flags, timing);
optional --save_pred: deployed prob (uint8, x255) and range (float16) per frame in npz shards.
Split: validation (default; unchanged) or test. --split test is refused unless TEST_LOCK.json exists at the repo root
(same rule as evaluate.py; FINAL_TEST_PROTOCOL.md §7). On test there is no 512-frame selection subset (thresholds come
frozen from validation), so in_sel512 = 0 for every frame. The latent cache is not used by this script (only radar, GT
range/occupancy and masks); it is optional, and test frames are never cached.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation
from scipy.stats import rankdata
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.data import RadarLidarLatentData  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.metrics import RANGE_MAX_M  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser  # noqa: E402
from radar_ldm.obs_mask_io import ObsMaskStore  # noqa: E402

DELTAS = (0.5, 0.25, 1.0)  # primary 0.5 m; 0.25 / 1.0 sensitivity
TAUS = [round(0.30 + 0.05 * i, 2) for i in range(9)]
FRACS = np.arange(0.0, 1.0, 0.01)
MIN_PIX = 20          # frozen degeneracy rule (addendum §2.4): fewer pixels -> invalid
EPS_AUSE_RANDOM = 1e-6  # m; AUSE_random <= this (all errors equal) -> AUSE ratio invalid
_W = {}


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ae", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--latent_cache", default=None, help="unused by the metrics; optional (test frames are never cached)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--k", type=int, default=8, help="draws per frame for diffusion checkpoints (ignored for regression)")
    ap.add_argument("--steps", type=int, default=1, help="DDIM steps of every draw (1 = deployed sampler; 5 = secondary)")
    ap.add_argument("--limit", type=int, default=None, help="first N frames only (smoke tests)")
    ap.add_argument("--subset", type=int, default=None,
                    help="evaluate.py's --subset frames (stride len//N, first N, multiple of --batch); dry runs only")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234, help="deployed-draw noise seed (evaluate.py default)")
    ap.add_argument("--host_procs", type=int, default=24)
    ap.add_argument("--save_pred", default=None, help="directory for deployed-draw prediction shards (npz)")
    a = ap.parse_args()
    if a.split == "test" and not (Path(__file__).resolve().parents[2] / "TEST_LOCK.json").exists():
        raise SystemExit("test split locked: write TEST_LOCK.json first (FINAL_TEST_PROTOCOL.md §7)")
    return a


def discontinuity(gt_occ, gt_r, free, band, delta):
    occ = gt_occ & band
    d = np.zeros_like(occ)
    for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        n_occ = np.roll(occ, sh, ax)
        n_r = np.roll(gt_r, sh, ax)
        n_free = np.roll(free & band, sh, ax)
        valid = np.ones_like(occ)  # no wrap-around at the image border
        if ax == 0:
            valid[0 if sh == 1 else -1, :] = False
        else:
            valid[:, 0 if sh == 1 else -1] = False
        d |= occ & valid & ((n_occ & (np.abs(gt_r - n_r) > delta)) | n_free)
    return d


def ause(std, err):
    n = len(err)
    if n < MIN_PIX:
        return np.nan, np.nan
    def curve(order):
        e = err[order]
        tot, cs = e.sum(), np.concatenate(([0.0], np.cumsum(e)))
        m = (FRACS * n).astype(int)
        return (tot - cs[m]) / (n - m)
    c_std, c_or = curve(np.argsort(-std, kind="stable")), curve(np.argsort(-err, kind="stable"))
    return float(np.mean(c_std - c_or)), float(np.mean(err.mean() - c_or))


def spearman(x, y):
    if len(x) < MIN_PIX or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def host(job):
    seq, fid, fidx, prob, r_draws, gr, go, mask_root = job
    if "store" not in _W:
        _W["store"] = ObsMaskStore(mask_root)
        _W["band"] = _W["store"].static_band_any
    st, band = _W["store"], _W["band"]
    lab = st.label(seq, fid)
    free = lab == 2
    V = go | free
    r0 = r_draws[0]
    out = {"sequence": seq, "frame": fid, "frame_index": fidx,
           # reproducibility check against evaluate.py's per-frame range_MAE_m (same draw, same pixels)
           "range_MAE_m_check": float(np.abs(r0 - gr)[go].mean()) if go.any() else np.nan}
    for dl in DELTAS:
        B = binary_dilation(discontinuity(go, gr, free, band, dl), structure=np.ones((5, 5), bool)) & V & band
        bo = B & go
        tag = f"d{dl:g}"
        out[f"n_B_{tag}"], out[f"n_Bocc_{tag}"] = int(B.sum()), int(bo.sum())
        out[f"BR_MAE_{tag}"] = float(np.abs(r0 - gr)[bo].mean()) if bo.any() else np.nan
        for t in TAUS:
            pred = (prob >= t) & band
            out[f"BR_occerr_{tag}_t{t:g}"] = float(((pred & B & free).sum() + (~pred & bo).sum()) / B.sum()) if B.any() else np.nan
    if len(r_draws) > 1:
        m = go & band
        err = np.abs(r0[m] - gr[m])
        out["unc_n_pix"] = int(m.sum())
        # primary: std over all K draws (incl. the deployed draw); diagnostic "_7": std over the K-1 non-deployed draws
        for tag, dr in (("", r_draws), ("_7", r_draws[1:])):
            std = dr[:, m].std(0)
            out[f"unc_std_mean{tag}"] = float(std.mean()) if m.any() else np.nan
            rho = spearman(std, err)
            out[f"unc_rho{tag}"] = rho
            out[f"unc_rho_valid{tag}"] = int(rho == rho)
            a, ar = ause(std, err)
            ok = a == a and ar == ar and ar > EPS_AUSE_RANDOM
            out[f"unc_ause{tag}"], out[f"unc_ause_random{tag}"] = a, ar
            out[f"unc_ause_ratio{tag}"] = a / ar if ok else np.nan
            out[f"unc_ause_valid{tag}"] = int(ok)
        out["unc_rho_meanerr"] = spearman(r_draws[:, m].std(0), np.abs(r_draws[:, m].mean(0) - gr[m]))
    return out


def main():
    a = get_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    test = a.split == "test"
    ds = RadarLidarLatentData(a.data, a.masks, a.split, a.latent_cache, allow_test=test, subset=a.subset)
    if a.subset:  # identical frame list to evaluate.py --subset (dry runs of the final-test chain)
        ds.frames = ds.frames[: a.subset - a.subset % a.batch]
    if test:  # no selection subset on test: every frame is evaluated at the frozen validation thresholds
        sel_keys = set()
    else:
        sel = RadarLidarLatentData(a.data, a.masks, a.split, a.latent_cache, subset=512)
        sel_keys = set(map(tuple, sel.frames[:512]))
    if a.limit:
        ds.frames = ds.frames[: a.limit]
    payload = torch.load(a.ae, map_location="cpu", weights_only=False)
    ae = LidarAutoencoder.load(a.ae).eval()
    mu = torch.tensor(payload["latent_stats"]["mean"]).view(1, 4, 1, 1)
    sd = torch.tensor(payload["latent_stats"]["std"]).view(1, 4, 1, 1)
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = st["args"]
    model = RadarLatentDenoiser(width=targs["width"], mode=targs["mode"])
    for p, e in zip(model.parameters(), st["ema"]):  # EMA weights, as evaluate.py
        p.data.copy_(e.cpu())
    model.eval()
    sched = D.make_schedule(targs.get("schedule", "cosine"), 1000)
    regression = targs["mode"] == "regression"
    K = 1 if regression else a.k
    meta = {"args": vars(a), "ckpt_sha256": hashlib.sha256(open(a.ckpt, "rb").read()).hexdigest(),
            "ae_sha256": hashlib.sha256(open(a.ae, "rb").read()).hexdigest(), "model_step": st["step"], "train_args": targs,
            "K": K, "ddim_steps": None if regression else a.steps, "min_pix": MIN_PIX, "eps_ause_random": EPS_AUSE_RANDOM, "deltas": DELTAS, "taus": TAUS, "frames": len(ds), "frame_list": ds.frames,
            "sel512": sorted(map(list, sel_keys)), "noise": "draw 0: Generator(seed) in batch order (= evaluate.py); draw k>=1: Generator(1_000_003*k + frame_index)",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "torch": torch.__version__}
    g = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(ds, batch_size=a.batch, shuffle=False, drop_last=False, num_workers=8)
    pool = Pool(a.host_procs)
    rows, jobs, shard, shard_i = [], [], {}, 0
    pred_dir = Path(a.save_pred) if a.save_pred else None
    if pred_dir:
        pred_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for radar, lat, gr, go, va, idx in loader:
            feats = model.encode_radar(radar.float())
            n0 = torch.randn((radar.shape[0], 4, 16, 64), generator=g)
            draws_r, prob0 = [], None
            for k in range(K):
                if k == 0:
                    noise = n0
                else:
                    noise = torch.stack([torch.randn((4, 16, 64), generator=torch.Generator().manual_seed(1_000_003 * k + int(i)))
                                         for i in idx])
                if regression:
                    z = model.denoise(noise, torch.zeros(radar.shape[0], dtype=torch.long), feats)
                else:
                    z = D.ddim_sample(lambda zt, t: model.denoise(zt, t, feats), sched, tuple(noise.shape), targs["param"],
                                      torch.device("cpu"), a.steps, noise=noise)
                lo, rg = ae.decode(z * sd + mu)
                draws_r.append(rg.float().clamp(0, 1).numpy()[:, 0] * RANGE_MAX_M)
                if k == 0:
                    prob0 = torch.sigmoid(lo.float()).numpy()[:, 0]
            R = np.stack(draws_r, 1)  # [B, K, H, W]
            grn, gon = gr.numpy()[:, 0] * RANGE_MAX_M, go.numpy()[:, 0] > 0.5
            for j, i in enumerate(idx.numpy().tolist()):
                s, f = ds.frames[i]
                jobs.append((s, f, i, prob0[j], R[j], grn[j], gon[j], a.masks))
                if pred_dir:
                    shard[f"{s}__{f}__prob_u8"] = np.round(prob0[j] * 255).astype(np.uint8)
                    shard[f"{s}__{f}__range_m_f16"] = R[j, 0].astype(np.float16)
            if pred_dir and len(shard) >= 2 * 256:
                np.savez_compressed(pred_dir / f"pred_{shard_i:04d}.npz", **shard)
                shard, shard_i = {}, shard_i + 1
            if len(jobs) >= 512:
                rows += pool.map(host, jobs, chunksize=4)
                jobs = []
                print(json.dumps({"frames_done": len(rows), "s": round(time.time() - t0, 1)}), flush=True)
    rows += pool.map(host, jobs, chunksize=4)
    if pred_dir and shard:
        np.savez_compressed(pred_dir / f"pred_{shard_i:04d}.npz", **shard)
    pool.close()
    for r in rows:
        r["in_sel512"] = int((r["sequence"], r["frame"]) in sel_keys)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out / "per_frame_claimc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    meta.update(finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=time.time() - t0, rows=len(rows))
    (out / "eval_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"done": len(rows), "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
