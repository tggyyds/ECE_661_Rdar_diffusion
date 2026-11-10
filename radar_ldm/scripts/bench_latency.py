"""Batch-1 (and batch-32 throughput) TPU latency + device memory for Tiny-S checkpoints and SD2-Radar-Large.

Timing: 5 warm-up + N timed runs, xm.wait_device_ops() around each, median and p95, compile excluded (reported).
Inputs are real validation radar frames (latency does not depend on values but this keeps shapes/dtypes real).
  python bench_latency.py --tiny_ckpt ckpt_final.pt --ae ae_v1_frozen.pt --sd2_dir ... --lotus_repo ... --prompt ... --out lat.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser, param_count  # noqa: E402


def timed(fn, sync, reps):
    t_first = time.perf_counter()
    fn()
    sync()
    first_ms = (time.perf_counter() - t_first) * 1e3
    for _ in range(4):
        fn()
        sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"median_ms": ts[len(ts) // 2], "p95_ms": ts[int(0.95 * (len(ts) - 1))], "first_call_ms_incl_compile": first_ms, "reps": reps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny_ckpt", default=None)
    ap.add_argument("--ae", default=None)
    ap.add_argument("--sd2_dir", default=None)
    ap.add_argument("--lotus_repo", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--radar_npz", required=True, help="one real validation frame npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--device", default="xla", choices=["xla", "cpu"], help="cpu = smoke test only")
    a = ap.parse_args()
    if a.device == "xla":
        import torch_xla.core.xla_model as xm
        dev = xm.xla_device()
        step = xm.mark_step

        def sync():
            xm.mark_step()
            xm.wait_device_ops()

        def mem():
            mi = xm.get_memory_info(dev)
            return {"bytes_used_GB": mi.get("bytes_used", 0) / 1e9, "peak_bytes_used_GB": mi.get("peak_bytes_used", 0) / 1e9}
    else:
        dev = torch.device("cpu")
        step = sync = lambda: None  # noqa: E731
        mem = lambda: {}  # noqa: E731

    z = np.load(a.radar_npz)
    pw = torch.from_numpy(z["radar_power"].astype(np.float32))[None]
    dp = torch.from_numpy(z["radar_doppler"].astype(np.float32))[None]
    radar1 = torch.stack((pw, pw * dp), 1).to(dev)
    res = {"device": "TPU v6e-1" if a.device == "xla" else "cpu (smoke)", "precision": "fp32 (XLA default matmul precision)" if a.device == "xla" else "fp32 cpu", "radar_frame": a.radar_npz}
    if a.tiny_ckpt:
        st = torch.load(a.tiny_ckpt, map_location="cpu", weights_only=False)
        model = RadarLatentDenoiser(width=st["args"]["width"], mode=st["args"]["mode"])
        for p, e in zip(model.parameters(), st["ema"]):
            p.data.copy_(e.cpu())
        model = model.to(dev).eval()
        payload = torch.load(a.ae, map_location="cpu", weights_only=False)
        ae = LidarAutoencoder.load(a.ae).eval().to(dev)
        mu = torch.tensor(payload["latent_stats"]["mean"]).view(1, 4, 1, 1).to(dev)
        sd = torch.tensor(payload["latent_stats"]["std"]).view(1, 4, 1, 1).to(dev)
        sched = D.make_schedule(st["args"]["schedule"], 1000)
        r = {"params_M": {"encoder": param_count(model.encoder) / 1e6, "denoiser": param_count(model.denoiser) / 1e6,
                          "ae_decoder": (param_count(ae) - param_count(ae.encoder)) / 1e6}, "train_step": st["step"]}
        with torch.no_grad():
            feats = model.encode_radar(radar1)
            zt = torch.randn(1, 4, 16, 64, device=dev)
            tt = torch.tensor([500], device=dev)
            r["radar_encoder"] = timed(lambda: model.encode_radar(radar1), sync, a.reps)
            r["denoiser_call"] = timed(lambda: model.denoise(zt, tt, feats), sync, a.reps)
            r["ae_decoder"] = timed(lambda: ae.decode(zt * sd + mu), sync, a.reps)
            for n in (1, 2, 5, 10, 50):
                def e2e(n=n):
                    f = model.encode_radar(radar1)
                    step()
                    zz = D.ddim_sample(lambda x, t: model.denoise(x, t, f), sched, (1, 4, 16, 64), st["args"]["param"],
                                       dev, n, noise=torch.randn(1, 4, 16, 64), step_hook=lambda *_: step())
                    ae.decode(zz * sd + mu)
                r[f"e2e_ddim{n}"] = timed(e2e, sync, max(10, a.reps // (5 if n >= 50 else 1)))
            radar32 = radar1.expand(32, -1, -1, -1, -1).contiguous()

            def e2e32():
                f = model.encode_radar(radar32)
                step()
                zz = model.denoise(torch.randn(32, 4, 16, 64, device=dev), torch.full((32,), 999, device=dev), f)
                ae.decode(zz * sd + mu)
            r["e2e_ddim1_batch32"] = timed(e2e32, sync, 20)
            r["e2e_ddim1_batch32"]["per_frame_ms"] = r["e2e_ddim1_batch32"]["median_ms"] / 32
        r["device_memory_after"] = mem()
        res["tiny"] = r
    if a.sd2_dir:
        from radar_ldm.sd2_radar_large import SD2RadarLarge
        sd2 = SD2RadarLarge(a.sd2_dir, a.lotus_repo, a.prompt, device=dev)
        r = {"params_M": sd2.params_M()}
        with torch.no_grad():
            pwd, dpd = pw.to(dev), dp.to(dev)
            r["e2e_single_step"] = timed(lambda: sd2.predict(pwd, dpd), sync, a.reps)
            r["conditioner"] = timed(lambda: sd2.cond(pwd, dpd), sync, a.reps)
            pw32, dp32 = pwd.expand(32, -1, -1, -1).contiguous(), dpd.expand(32, -1, -1, -1).contiguous()
            r["e2e_batch32"] = timed(lambda: sd2.predict(pw32, dp32), sync, 10)
            r["e2e_batch32"]["per_frame_ms"] = r["e2e_batch32"]["median_ms"] / 32
        r["device_memory_after"] = mem()
        res["sd2_radar_large"] = r
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("LATENCY", json.dumps(res)[:2000])


if __name__ == "__main__":
    main()
