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
    meta = {"args": vars(a), "frames": len(ds), "model_step": st["step"], "train_args": targs, "configs": {},
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pool = Pool(a.host_procs)
    summary = {}
    for cfg in a.configs.split(","):
        n, eta = CONFIGS[cfg]
        ts = [int(t) for t in D.ddim_timesteps(sched["T"], n)]
        meta["configs"][cfg] = {"steps": n, "eta": eta, "timesteps": ts}
        t0, jobs, mse_rows = time.time(), [], []
        g = torch.Generator().manual_seed(a.seed)  # same initial noise per frame as evaluate.py
        seed_dev(a.seed)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, drop_last=False, num_workers=8)
        for radar, lat, gr, go, va, idx in loader:
            with torch.no_grad():
                gt_n = ((lat.to(dev) - mu) / sd)
                feats = model.encode_radar(radar.float().to(dev))
                noise = torch.randn((radar.shape[0], 4, 16, 64), generator=g).to(dev)
                per_step = []

                def hook(i, z, x0):
                    per_step.append(((x0 - gt_n) ** 2).mean(dim=(1, 2, 3)))
                    sync()
                z = D.ddim_sample(lambda zt, t: model.denoise(zt, t, feats), sched, tuple(noise.shape), targs["param"],
                                  dev, n, eta=eta, noise=noise, step_hook=hook)
                lo, rg = ae.decode(z * sd + mu)
                prob = torch.sigmoid(lo.float())
                sync()
            mse = torch.stack(per_step, 1).cpu().numpy()  # [B, n]
            prob, rg = prob.cpu().numpy()[:, 0], rg.float().clamp(0, 1).cpu().numpy()[:, 0] * RANGE_MAX_M
            grn, gon = gr.numpy()[:, 0] * RANGE_MAX_M, go.numpy()[:, 0] > 0.5
            for k, i in enumerate(idx.numpy().tolist()):
                s, f = ds.frames[i]
                jobs.append((s, f, (prob[k] >= 0.5).astype(np.float32), rg[k], grn[k], gon[k], a.masks, f"{cfg}|correct|0.5"))
                mse_rows.append((s, f, mse[k]))
        rows = pool.map(_host_metrics, jobs, chunksize=8)
        by = {(r["sequence"], r["frame"]): r for r in rows}
        fn = out / f"per_frame_{cfg}.csv"
        keys = sorted({k for r in rows for k in r if k != "config"})
        step_cols = [f"x0_mse_step{j + 1}_t{t}" for j, t in enumerate(ts)]
        with open(fn, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["config", "eta", "steps"] + keys + step_cols)
            for s, f, m in mse_rows:
                r = by[(s, f)]
                w.writerow([cfg, eta, n] + [r.get(k, "") for k in keys] + [float(x) for x in m])
        allm = np.stack([m for _, _, m in mse_rows])
        gv = lambda k: float(np.nanmean([r[k] for r in rows if k in r]))  # noqa: E731
        summary[cfg] = {"steps": n, "eta": eta, "timesteps": ts, "frames": len(rows),
                        "x0_mse_by_step": [float(x) for x in allm.mean(0)],
                        "x0_mse_final": float(allm[:, -1].mean()),
                        "OR_CD": gv("OR_CD"), "OR_F025": gv("OR_F"), "OR_IoU": gv("OR_IoU"), "range_MAE_m": gv("range_MAE_m"),
                        "OR_HD95": gv("OR_HD95"), "UPF": gv("UPF"), "seconds": time.time() - t0}
        print(json.dumps({cfg: summary[cfg]}), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "diag_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    pool.close()


if __name__ == "__main__":
    main()
