"""Bounded DDIM diagnostic (evaluation only; GATE_C_REPORT §5 proposal, approved for C3 "if time permits").

Why is DDIM-5 worse than DDIM-1 for the x0-parameterised Tiny-S? On the fixed 512-frame validation subset, for one
checkpoint, this records for each sampler configuration:
  * the x0 prediction error at EVERY sampler step, in the normalised latent space the denoiser is trained in:
    MSE(x0_pred, (z_gt - mu) / sd), per frame and step (z_gt = cached AE-v1 latent of the ground-truth LiDAR frame);
  * the final observed-region metrics at tau 0.5 (same _host_metrics code as evaluate.py / training validation).
Configurations: DDIM-1, -2, -5, -10 with eta = 0 (the sampler used everywhere else), and DDIM-5, -10 with eta = 1.
The sampler (radar_ldm.diffusion.ddim_sample) is NOT modified; this script only reads its per-step x0 via step_hook.
Model loading, EMA weights, initial noise (torch.Generator seed 1234, one draw per batch, identical across configs)
and latent de-normalisation are exactly as in evaluate.py. eta = 1 draws its extra noise from the device RNG (seeded).
  python ddim_diag.py --data D --masks M --latent_cache C --ckpt ckpt.pt --ae ae.pt --out ~/eval/ddim_diag
--row_split (added 2026-11-11, CPU follow-up): ALSO records the x0 MSE over the latent rows the training loss supervises
(rows whose 8 image rows touch the static radar elevation band, exactly train_ldm's lat_w) and over the remaining rows,
per frame and step. The all-row columns and every other output are unchanged; without the flag the output is identical.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.data import RadarLidarLatentData  # noqa: E402
from radar_ldm.geometry import RANGE_MAX_M  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser  # noqa: E402
from train_ldm import _host_metrics  # noqa: E402  (same per-frame metric code as evaluate.py)

CONFIGS = {"ddim1": (1, 0.0), "ddim2": (2, 0.0), "ddim5": (5, 0.0), "ddim10": (10, 0.0),
           "ddim5_eta1": (5, 1.0), "ddim10_eta1": (10, 1.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--latent_cache", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--host_procs", type=int, default=24)
    ap.add_argument("--device", default="xla", choices=["xla", "cpu"])
    ap.add_argument("--row_split", action="store_true", help="also in-band (supervised) / out-of-band row MSE")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.device == "xla":
        import torch_xla.core.xla_model as xm
        dev, sync = xm.xla_device(), xm.mark_step
        seed_dev = lambda s: xm.set_rng_state(s)  # noqa: E731
    else:
        dev, sync = torch.device("cpu"), (lambda: None)
        seed_dev = torch.manual_seed
    ds = RadarLidarLatentData(a.data, a.masks, "validation", a.latent_cache, subset=a.subset)
    ds.frames = ds.frames[: a.subset - a.subset % a.batch]
    payload = torch.load(a.ae, map_location="cpu", weights_only=False)
    ae = LidarAutoencoder.load(a.ae).eval().to(dev)
    mu = torch.tensor(payload["latent_stats"]["mean"]).view(1, 4, 1, 1).to(dev)
    sd = torch.tensor(payload["latent_stats"]["std"]).view(1, 4, 1, 1).to(dev)
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = st["args"]
    model = RadarLatentDenoiser(width=targs["width"], mode=targs["mode"])
    for p, e in zip(model.parameters(), st["ema"]):  # EMA weights, as evaluate.py
        p.data.copy_(e.cpu())
    model = model.to(dev).eval()
    sched = D.make_schedule(targs.get("schedule", "cosine"), 1000)
    band = np.load(Path(a.masks) / "static_fov.npz")["band_any"]
    lat_rows = [bool(band[8 * r:8 * r + 8].any()) for r in range(16)]  # identical to train_ldm.py
    w_in = torch.tensor(lat_rows, dtype=torch.float32).view(1, 1, 16, 1).to(dev)
    meta = {"args": vars(a), "frames": len(ds), "latent_rows_in_band": [i for i, r in enumerate(lat_rows) if r], "model_step": st["step"], "train_args": targs, "configs": {},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pool = Pool(a.host_procs)
    summary = {}
    for cfg in a.configs.split(","):
        n, eta = CONFIGS[cfg]
        ts = [int(t) for t in D.ddim_timesteps(sched["T"], n)]
        meta["configs"][cfg] = {"steps": n, "eta": eta, "timesteps": ts}
        t0, jobs, mse_rows, split_rows = time.time(), [], [], []
        g = torch.Generator().manual_seed(a.seed)  # same initial noise per frame as evaluate.py
        seed_dev(a.seed)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, drop_last=False, num_workers=8)
        for radar, lat, gr, go, va, idx in loader:
            with torch.no_grad():
                gt_n = ((lat.to(dev) - mu) / sd)
                feats = model.encode_radar(radar.float().to(dev))
                noise = torch.randn((radar.shape[0], 4, 16, 64), generator=g).to(dev)
                per_step, per_in, per_out = [], [], []

                def hook(i, z, x0):
                    sq = (x0 - gt_n) ** 2
                    per_step.append(sq.mean(dim=(1, 2, 3)))
                    if a.row_split:  # mean over supervised rows / over the other rows (same as lat_w-weighted mean)
                        per_in.append((sq * w_in).sum(dim=(1, 2, 3)) / (w_in.sum() * sq.shape[1] * sq.shape[3]))
                        per_out.append((sq * (1 - w_in)).sum(dim=(1, 2, 3)) / ((1 - w_in).sum() * sq.shape[1] * sq.shape[3]))
                    sync()
                z = D.ddim_sample(lambda zt, t: model.denoise(zt, t, feats), sched, tuple(noise.shape), targs["param"],
                                  dev, n, eta=eta, noise=noise, step_hook=hook)
                lo, rg = ae.decode(z * sd + mu)
                prob = torch.sigmoid(lo.float())
                sync()
            mse = torch.stack(per_step, 1).cpu().numpy()  # [B, n]
            if a.row_split:
                m_in, m_out = torch.stack(per_in, 1).cpu().numpy(), torch.stack(per_out, 1).cpu().numpy()
            prob, rg = prob.cpu().numpy()[:, 0], rg.float().clamp(0, 1).cpu().numpy()[:, 0] * RANGE_MAX_M
            grn, gon = gr.numpy()[:, 0] * RANGE_MAX_M, go.numpy()[:, 0] > 0.5
            for k, i in enumerate(idx.numpy().tolist()):
                s, f = ds.frames[i]
                jobs.append((s, f, (prob[k] >= 0.5).astype(np.float32), rg[k], grn[k], gon[k], a.masks, f"{cfg}|correct|0.5"))
                mse_rows.append((s, f, mse[k]))
                if a.row_split:
                    split_rows.append((m_in[k], m_out[k]))
        rows = pool.map(_host_metrics, jobs, chunksize=8)
        by = {(r["sequence"], r["frame"]): r for r in rows}
        fn = out / f"per_frame_{cfg}.csv"
        keys = sorted({k for r in rows for k in r if k != "config"})
        step_cols = [f"x0_mse_step{j + 1}_t{t}" for j, t in enumerate(ts)]
        if a.row_split:
            step_cols += [f"x0_mse_inband_step{j + 1}_t{t}" for j, t in enumerate(ts)] + \
                         [f"x0_mse_outband_step{j + 1}_t{t}" for j, t in enumerate(ts)]
        with open(fn, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["config", "eta", "steps"] + keys + step_cols)
            for q, (s, f, m) in enumerate(mse_rows):
                r = by[(s, f)]
                extra = [float(x) for x in np.concatenate(split_rows[q])] if a.row_split else []
                w.writerow([cfg, eta, n] + [r.get(k, "") for k in keys] + [float(x) for x in m] + extra)
        allm = np.stack([m for _, _, m in mse_rows])
        gv = lambda k: float(np.nanmean([r[k] for r in rows if k in r]))  # noqa: E731
        summary[cfg] = {"steps": n, "eta": eta, "timesteps": ts, "frames": len(rows),
                        "x0_mse_by_step": [float(x) for x in allm.mean(0)],
                        "x0_mse_final": float(allm[:, -1].mean()),
                        "OR_CD": gv("OR_CD"), "OR_F025": gv("OR_F"), "OR_IoU": gv("OR_IoU"), "range_MAE_m": gv("range_MAE_m"),
                        "OR_HD95": gv("OR_HD95"), "UPF": gv("UPF"), "seconds": time.time() - t0}
        if a.row_split:
            ins, outs = np.stack([x for x, _ in split_rows]), np.stack([y for _, y in split_rows])
            summary[cfg].update(x0_mse_inband_by_step=[float(x) for x in ins.mean(0)], x0_mse_inband_final=float(ins[:, -1].mean()),
                                x0_mse_outband_by_step=[float(x) for x in outs.mean(0)], x0_mse_outband_final=float(outs[:, -1].mean()))
        print(json.dumps({cfg: summary[cfg]}), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "diag_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    pool.close()


if __name__ == "__main__":
    main()
