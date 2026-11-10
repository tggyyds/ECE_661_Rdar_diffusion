"""Evaluation suite (J3 / J11). Per-frame OR metrics (radar_ldm.metrics) for one model and several configurations.

  --model tiny --ckpt runs/<run>/ckpt_final.pt --ae ae_v1_frozen.pt [--latent_cache DIR]
  --model sd2  --sd2_dir .../radar2lidar_range_token_v3_15k/final --lotus_repo ~/Lotus-range-aware-v2 --prompt empty_prompt_embedding.pt
  --model ae_oracle --ae ae_v1_frozen.pt
Configs: --configs ddim1,ddim5,ddpm1000,regression (tiny) and --radar correct,zero,shuffle.
--taus: occupancy thresholds evaluated per frame (selection on validation only; test needs TEST_LOCK.json).
--gallery: frame ids ("seq/frame") whose raw prob/range are saved (npz) for figures.
Outputs in --out: per_frame_<config>_<radar>.csv, summary.json, gallery_<config>_<radar>.npz, eval_meta.json.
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
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.data import RadarLidarLatentData, frame_list  # noqa: E402
from radar_ldm.geometry import RANGE_MAX_M  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ldm import _host_metrics  # noqa: E402  (same per-frame metric code as training validation)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["tiny", "sd2", "ae_oracle"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ae", default=None)
    ap.add_argument("--latent_cache", default=None)
    ap.add_argument("--sd2_dir", default=None)
    ap.add_argument("--lotus_repo", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--configs", default="ddim1")
    ap.add_argument("--radar", default="correct")
    ap.add_argument("--taus", default="0.5")
    ap.add_argument("--gallery", default="")
    ap.add_argument("--device", default="xla")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--host_procs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--donor_seed", type=int, default=0, help="shuffle-radar donors; 0 = same donors as train_ldm validation")
    a = ap.parse_args()
    if a.split == "test" and not (Path(__file__).resolve().parents[2] / "TEST_LOCK.json").exists():
        raise SystemExit("test split locked: write TEST_LOCK.json first (MASTER_PLAN §5)")
    return a


def main():
    a = get_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.device == "xla":
        import torch_xla.core.xla_model as xm
        dev, sync = xm.xla_device(), xm.mark_step
    else:
        dev, sync = torch.device("cpu"), (lambda: None)
    ds = RadarLidarLatentData(a.data, a.masks, a.split, a.latent_cache, allow_test=a.split == "test", subset=a.subset)
    if a.subset:
        ds.frames = ds.frames[: a.subset - a.subset % a.batch]
    rng = np.random.default_rng(a.donor_seed)
    donors = None
    if "shuffle" in a.radar:  # donor from a different sequence of the same split (fixed permutation)
        seqs = np.array([s for s, _ in ds.frames])
        donors = [int(rng.choice(np.where(seqs != s)[0])) for s in seqs]
    gallery = set(a.gallery.split(",")) if a.gallery else set()
    taus = [float(x) for x in a.taus.split(",")]
    meta = {"args": vars(a), "frames": len(ds), "frame_list": ds.frames, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    if a.model in ("tiny", "ae_oracle"):
        payload = torch.load(a.ae, map_location="cpu", weights_only=False)
        ae = LidarAutoencoder.load(a.ae).eval().to(dev)
        mu = torch.tensor(payload["latent_stats"]["mean"]).view(1, 4, 1, 1).to(dev)
        sd = torch.tensor(payload["latent_stats"]["std"]).view(1, 4, 1, 1).to(dev)
    if a.model == "tiny":
        st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        targs = st["args"]
        model = RadarLatentDenoiser(width=targs["width"], mode=targs["mode"])
        for p, e in zip(model.parameters(), st["ema"]):  # EMA weights for sampling (proposal)
            p.data.copy_(e.cpu())
        model = model.to(dev).eval()
        sched = D.make_schedule(targs.get("schedule", "cosine"), 1000)
        meta.update(model_step=st["step"], train_args=targs)
    if a.model == "sd2":
        from radar_ldm.sd2_radar_large import SD2RadarLarge
        sd2 = SD2RadarLarge(a.sd2_dir, a.lotus_repo, a.prompt, device=dev)
        meta["sd2_params_M"] = sd2.params_M()

    pool = Pool(a.host_procs)
    summary = {}
    for cfg in a.configs.split(","):
        for rmode in a.radar.split(","):
            t0, jobs, gal, rows = time.time(), [], {}, []
            g = torch.Generator().manual_seed(a.seed)
            loader = DataLoader(ds, batch_size=a.batch, shuffle=False, drop_last=False, num_workers=8)
            for radar, lat, gr, go, va, idx in loader:
                if rmode == "zero":
                    radar = torch.zeros_like(radar)
                elif rmode == "shuffle":
                    radar = torch.stack([ds[donors[int(i)]][0] for i in idx])
                with torch.no_grad():
                    if a.model == "sd2":
                        # raw arrays exactly as the old pipeline (not (P*D)/P from fp16); donors/zero handled likewise
                        src = [donors[int(i)] if rmode == "shuffle" else int(i) for i in idx]
                        zz = [np.load(Path(a.data) / ds.frames[j][0] / "range_image_pairs" / f"{ds.frames[j][1]}.npz") for j in src]
                        pw = torch.from_numpy(np.stack([z["radar_power"].astype(np.float32) for z in zz]))
                        dp = torch.from_numpy(np.stack([z["radar_doppler"].astype(np.float32) for z in zz]))
                        if rmode == "zero":
                            pw, dp = torch.zeros_like(pw), torch.zeros_like(dp)
                        prob, rg = sd2.predict(pw, dp)
                    else:
                        if a.model == "ae_oracle":
                            z = ae.encode(lat[:, :1].to(dev), lat[:, 1:].to(dev)) if lat.shape[1] == 2 else lat.to(dev)
                        else:
                            feats = model.encode_radar(radar.float().to(dev))
                            noise = torch.randn((radar.shape[0], 4, 16, 64), generator=g).to(dev)
                            fn = lambda zt, t: model.denoise(zt, t, feats)  # noqa: E731
                            if cfg == "regression" or targs["mode"] == "regression":
                                z = model.denoise(noise, torch.zeros(radar.shape[0], dtype=torch.long, device=dev), feats)
                            elif cfg.startswith("ddim"):
                                z = D.ddim_sample(fn, sched, tuple(noise.shape), targs["param"], dev, int(cfg[4:]),
                                                  noise=noise, step_hook=lambda *_: sync())
                            elif cfg == "ddpm1000":
                                z = D.ddpm_sample(fn, sched, tuple(noise.shape), targs["param"], dev, noise=noise,
                                                  generator=g, step_hook=lambda *_: sync())
                            z = z * sd + mu
                        lo, rg = ae.decode(z)
                        prob = torch.sigmoid(lo.float())
                    sync()
                prob, rg = prob.cpu().numpy()[:, 0], rg.float().clamp(0, 1).cpu().numpy()[:, 0] * RANGE_MAX_M
                grn, gon = gr.numpy()[:, 0] * RANGE_MAX_M, go.numpy()[:, 0] > 0.5
                for k, i in enumerate(idx.numpy().tolist()):
                    s, f = ds.frames[i]
                    for tau in taus:
                        jobs.append((s, f, (prob[k] >= tau).astype(np.float32), rg[k], grn[k], gon[k], a.masks, f"{cfg}|{rmode}|{tau}"))
                    if f"{s}/{f}" in gallery:
                        gal[f"{s}/{f}"] = {"prob": prob[k].astype(np.float16), "range_m": rg[k].astype(np.float16)}
                if len(jobs) >= 4096:  # bound host memory (each job holds ~0.8 MB of full-resolution arrays)
                    rows += pool.map(_host_metrics, jobs, chunksize=8)
                    jobs = []
            rows += pool.map(_host_metrics, jobs, chunksize=8)
            for r in rows:
                r["config"], r["radar"], r["tau"] = r["config"].split("|")[0], r["config"].split("|")[1], float(r["config"].split("|")[2])
            fn = out / f"per_frame_{cfg}_{rmode}.csv"
            keys = sorted({k for r in rows for k in r})
            with open(fn, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            if gal:
                np.savez_compressed(out / f"gallery_{cfg}_{rmode}.npz", **{k.replace("/", "__") + "__" + kk: v
                                                                          for k, d in gal.items() for kk, v in d.items()})
            for tau in taus:
                rr = [r for r in rows if r["tau"] == tau]
                gv = lambda k: [r[k] for r in rr if k in r and r[k] == r[k]]  # noqa: E731
                tp, fp, fn_ = (sum(r[k] for r in rr) for k in ("OR_IoU_tp", "OR_IoU_fp", "OR_IoU_fn"))
                summary[f"{cfg}|{rmode}|{tau}"] = {"OR_IoU_micro": tp / max(1, tp + fp + fn_), "OR_CD": float(np.mean(gv("OR_CD"))),
                                                   "OR_F025": float(np.mean(gv("OR_F"))), "OR_HD95": float(np.mean(gv("OR_HD95"))),
                                                   "range_MAE_m": float(np.mean(gv("range_MAE_m"))), "UPF": float(np.mean(gv("UPF"))),
                                                   "empty_rate": float(np.mean(gv("OR_failure"))), "frames": len(rr),
                                                   "seconds": time.time() - t0}
            print(json.dumps({k: v for k, v in summary.items() if k.startswith(f"{cfg}|{rmode}")}), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "eval_meta.json").write_text(json.dumps(meta, indent=2))
    pool.close()


if __name__ == "__main__":
    main()
