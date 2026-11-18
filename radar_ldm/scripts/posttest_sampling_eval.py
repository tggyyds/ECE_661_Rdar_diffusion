"""POST-TEST SUPPLEMENTARY EXPERIMENT (2026-11-16; not pre-registered; VALIDATION ONLY).

Completes proposal Basic Requirements B2 (DDPM ancestral sampling on a trained model) and B3 (DDIM budgets through 50
steps) with the FROZEN Tiny-S checkpoints, on CPU. Nothing here changes any frozen result or verdict.

Design (fixed before running; see review/POST_TEST_EXPERIMENT_PROTOCOL.md):
  * split: validation only (the script refuses any other split); all 5 176 validation frames, iterated in the same
    order and batch size (32) as the frozen full-validation evaluation, so that the initial noise z_T of every frame
    is the frozen one (torch.Generator(seed 1234), one draw per batch, re-created per configuration as in
    evaluate.py). Analysis reports the 4 664 held-out frames (not in the 512 selection subset).
  * configs: ddim1, ddim2, ddim5, ddim10, ddim50 (eta 0, trailing) and ddpm1000 (ancestral, fixed-small variance).
    Every configuration starts from the SAME z_T per frame. DDPM per-step noise comes from a separate generator
    seeded 20261116 + batch index (so sharding does not change it).
  * weights: EMA (ckpt['ema']) exactly as evaluate.py; schedule/param from the checkpoint args.
  * thresholds: tau 0.5 and the frozen tau* = 0.70; metrics: the frozen per-frame code (train_ldm._host_metrics).
  * reproduction check: ddim1/ddim5 must match the frozen TPU full-validation per-frame CSVs up to float arithmetic.
Outputs (--out): per_frame_<cfg>_shard<i>.csv, gallery_<cfg>_shard<i>.npz, timing_shard<i>.json, meta_shard<i>.json.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.data import RadarLidarLatentData  # noqa: E402
from radar_ldm.geometry import RANGE_MAX_M  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser  # noqa: E402
from radar_ldm.temporal import TemporalRadarLatentDenoiser, TemporalRadarLidarLatentData  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ldm import _host_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STEP_NOISE_SEED = 20261116


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--expect_sha256", default=None, help="frozen checkpoint hash (FINAL_TEST_FREEZE.json)")
    ap.add_argument("--ae", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--latent_cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--configs", default="ddim1,ddim2,ddim5,ddim10,ddim50,ddpm1000")
    ap.add_argument("--taus", default="0.5,0.7")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max_batches", type=int, default=None, help="pilot: stop after this many batches of the shard")
    ap.add_argument("--gallery", default="")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--host_procs", type=int, default=6)
    ap.add_argument("--x0_clip", type=float, default=None, help="optional x0 clamp in the sampler (default: none, as frozen)")
    ap.add_argument("--temporal_mode", default="aligned", choices=["aligned", "noalign", "repeat", "single"],
                    help="temporal checkpoints only: inference input mode (ablations)")
    ap.add_argument("--radar", default="correct", choices=["correct", "zero"])
    a = ap.parse_args()
    if a.split != "validation":
        raise SystemExit("post-test experiments are validation-only; refusing split=" + a.split)
    torch.set_num_threads(a.threads)
    si, sn = (int(x) for x in a.shard.split("/"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck_sha = sha256(a.ckpt)
    if a.expect_sha256 and ck_sha != a.expect_sha256:
        raise SystemExit(f"checkpoint sha256 mismatch: {ck_sha} != {a.expect_sha256}")

    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = st["args"]
    K = int(targs.get("temporal_frames", 1) or 1)
    if K > 1:
        ds = TemporalRadarLidarLatentData(a.data, a.masks, "validation", a.latent_cache, K=K, mode=a.temporal_mode,
                                          frame_dropout=0.0,
                                          warp_space="input" if targs.get("temporal_gather") == "input" else "feature")
    else:
        ds = RadarLidarLatentData(a.data, a.masks, "validation", a.latent_cache, allow_test=False)
    n = len(ds)
    nb = (n + a.batch - 1) // a.batch
    mine = [b for b in range(nb) if b % sn == si]
    if a.max_batches:
        mine = mine[: a.max_batches]
    payload = torch.load(a.ae, map_location="cpu", weights_only=False)
    ae = LidarAutoencoder.load(a.ae).eval()
    mu = torch.tensor(payload["latent_stats"]["mean"]).view(1, 4, 1, 1)
    sd = torch.tensor(payload["latent_stats"]["std"]).view(1, 4, 1, 1)
    if targs["mode"] != "diffusion":
        raise SystemExit("diffusion checkpoint required")
    model = (TemporalRadarLatentDenoiser(width=targs["width"], mode=targs["mode"], K=K, gather=targs.get("temporal_gather") or "elem") if K > 1
             else RadarLatentDenoiser(width=targs["width"], mode=targs["mode"]))
    for p, e in zip(model.parameters(), st["ema"]):
        p.data.copy_(e.cpu())
    model.eval()
    sched = D.make_schedule(targs.get("schedule", "cosine"), 1000)
    gallery = set(a.gallery.split(",")) if a.gallery else set()
    taus = [float(x) for x in a.taus.split(",")]
    meta = {"POST_TEST_SUPPLEMENTARY": True, "validation_only": True, "args": vars(a), "ckpt_sha256": ck_sha,
            "model_step": st["step"], "train_args": {k: targs[k] for k in ("width", "mode", "schedule", "param", "seed", "temporal_frames")
                                                      if k in targs},
            "frames_total": n, "batches_total": nb, "my_batches": mine,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "torch": torch.__version__}
    (out / f"meta_shard{si}.json").write_text(json.dumps(meta, indent=1))

    # initial noise: identical stream to evaluate.py (one draw of shape [b,4,16,64] per batch, in batch order)
    g = torch.Generator().manual_seed(a.seed)
    noises = {}
    for b in range(nb):
        bs = min(a.batch, n - b * a.batch)
        z = torch.randn((bs, 4, 16, 64), generator=g)
        if b in mine:
            noises[b] = z
    pool = Pool(a.host_procs)
    timing = {}
    for cfg in a.configs.split(","):
        t0, jobs, rows, gal, net_s = time.time(), [], [], {}, 0.0
        for b in mine:
            idx = list(range(b * a.batch, min(n, (b + 1) * a.batch)))
            items = [ds[i] for i in idx]
            if isinstance(items[0][0], dict):
                radar = {k: torch.stack([it[0][k] for it in items]) for k in items[0][0]}
                if a.radar == "zero":
                    radar["radar"] = torch.zeros_like(radar["radar"])
                rin = {**radar, "radar": radar["radar"].float()}
            else:
                radar = torch.stack([it[0] for it in items])
                if a.radar == "zero":
                    radar = torch.zeros_like(radar)
                rin = radar.float()
            gr = torch.stack([it[2] for it in items])
            go = torch.stack([it[3] for it in items])
            noise = noises[b]
            tn = time.time()
            with torch.no_grad():
                feats = model.encode_radar(rin)
                fn = lambda zt, t: model.denoise(zt, t, feats)  # noqa: E731
                if cfg.startswith("ddim"):
                    z = D.ddim_sample(fn, sched, tuple(noise.shape), targs["param"], "cpu", int(cfg[4:]), noise=noise,
                                      clip=a.x0_clip)
                elif cfg == "ddpm1000":
                    gs = torch.Generator().manual_seed(STEP_NOISE_SEED + b)
                    z = D.ddpm_sample(fn, sched, tuple(noise.shape), targs["param"], "cpu", noise=noise, generator=gs,
                                      clip=a.x0_clip)
                else:
                    raise SystemExit(cfg)
                if not torch.isfinite(z).all():
                    raise SystemExit(f"non-finite latent in {cfg} batch {b}")
                lo, rg = ae.decode(z * sd + mu)
                prob = torch.sigmoid(lo.float())
            net_s += time.time() - tn
            prob, rg = prob.numpy()[:, 0], rg.float().clamp(0, 1).numpy()[:, 0] * RANGE_MAX_M
            grn, gon = gr.numpy()[:, 0] * RANGE_MAX_M, go.numpy()[:, 0] > 0.5
            for k, i in enumerate(idx):
                s, f = ds.frames[i]
                for tau in taus:
                    jobs.append((s, f, (prob[k] >= tau).astype(np.float32), rg[k], grn[k], gon[k], a.masks,
                                 f"{cfg}|{a.radar}|{tau}"))
                if f"{s}/{f}" in gallery:
                    gal[f"{s}/{f}"] = {"prob": prob[k].astype(np.float16), "range_m": rg[k].astype(np.float16)}
            if len(jobs) >= 2048:
                rows += pool.map(_host_metrics, jobs, chunksize=8)
                jobs = []
        rows += pool.map(_host_metrics, jobs, chunksize=8)
        for r in rows:
            c, rm, tau = r["config"].split("|")
            r["config"], r["radar"], r["tau"] = c, rm, float(tau)
        keys = sorted({k for r in rows for k in r})
        tag = cfg if a.radar == "correct" else f"{cfg}_{a.radar}"
        with open(out / f"per_frame_{tag}_shard{si}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        if gal:
            np.savez_compressed(out / f"gallery_{tag}_shard{si}.npz",
                                **{k.replace("/", "__") + "__" + kk: v for k, d in gal.items() for kk, v in d.items()})
        nfr = sum(min(n, (b + 1) * a.batch) - b * a.batch for b in mine)
        timing[cfg] = {"frames": nfr, "wall_s": time.time() - t0, "network_s": net_s,
                       "network_s_per_frame": net_s / max(1, nfr), "threads": a.threads,
                       "note": "CPU wall time (shared machine), NOT a latency benchmark"}
        print(json.dumps({"shard": si, "cfg": cfg, **timing[cfg]}), flush=True)
        (out / f"timing_shard{si}.json").write_text(json.dumps(timing, indent=1))
    pool.close()
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / f"meta_shard{si}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
