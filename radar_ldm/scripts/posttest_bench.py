"""POST-TEST SUPPLEMENTARY latency benchmark (same method as bench_latency.py: 5 warm-up + N timed calls, outputs kept
alive across mark_step + wait_device_ops, median / p95, compile excluded, XLA execution self-check, end to end incl.
copy of prob/range to host). Adds what bench_latency.py cannot time:
  * DDPM-1000 ancestral sampling (any diffusion checkpoint; 10 timed calls),
  * temporal checkpoints (K frames: K encoder passes + pose warp of past features + fusion; recompute mode, i.e. no
    caching of past-frame features -> an upper bound for streaming use),
  * any --sampler list for eps / linear-schedule checkpoints (schedule/param read from the checkpoint).
Inputs: real validation frames (latency does not depend on values). Never reads the test split.
  python posttest_bench.py --ckpt ckpt_final.pt --ae ae_v1_frozen.pt --data <DATASET> --frame <val seq>/<fid> \
     --samplers ddim1,ddim5,ddpm1000 --out lat.json [--device cpu  (smoke only)]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_latency import timed  # noqa: E402
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.data import radar_tensor  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser, param_count  # noqa: E402
from radar_ldm.temporal import TemporalRadarLatentDenoiser, identity_coords, warp_coords  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ae", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--frame", required=True, help="validation frame seq/fid with >= K-1 valid past frames")
    ap.add_argument("--samplers", default="ddim1")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--batch32", action="store_true", help="also time DDIM-1 at batch 32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="xla", choices=["xla", "cpu"])
    a = ap.parse_args()
    root = Path(a.data)
    seq, fid = a.frame.split("/")
    if seq not in json.load(open(root / "splits.json"))["sequences"]["validation"]:
        raise SystemExit("benchmark frame must be a validation frame")
    if a.device == "xla":
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        dev, step = xm.xla_device(), xm.mark_step

        def sync():
            xm.mark_step()
            xm.wait_device_ops()

        devname = "TPU v6e-1" if xr.device_type() == "TPU" else f"XLA {xr.device_type()} (smoke, not a TPU measurement)"

        def mem():
            try:
                mi = xm.get_memory_info(dev)
                return {"bytes_used_GB": mi.get("bytes_used", 0) / 1e9, "peak_bytes_used_GB": mi.get("peak_bytes_used", 0) / 1e9}
            except RuntimeError as e:
                return {"error": str(e)[:200]}
    else:
        dev, devname = torch.device("cpu"), "cpu (smoke)"
        step = sync = lambda: None  # noqa: E731
        mem = lambda: {}  # noqa: E731

    st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = st["args"]
    K = int(targs.get("temporal_frames", 1) or 1)
    model = (TemporalRadarLatentDenoiser(width=targs["width"], mode=targs["mode"], K=K, gather=targs.get("temporal_gather") or "elem") if K > 1
             else RadarLatentDenoiser(width=targs["width"], mode=targs["mode"]))
    for p, e in zip(model.parameters(), st["ema"]):
        p.data.copy_(e.cpu())
    model = model.to(dev).eval()
    payload = torch.load(a.ae, map_location="cpu", weights_only=False)
    ae = LidarAutoencoder.load(a.ae).eval().to(dev)
    mu = torch.tensor(payload["latent_stats"]["mean"]).view(1, 4, 1, 1).to(dev)
    sd = torch.tensor(payload["latent_stats"]["std"]).view(1, 4, 1, 1).to(dev)
    sched = D.make_schedule(targs.get("schedule", "cosine"), 1000)

    def load(f):
        return radar_tensor(np.load(root / seq / "range_image_pairs" / f"{f}.npz")).float()

    if K > 1:
        W = np.load(root / seq / "radar_poses.npz")["world_from_radar"]
        i = int(fid)
        rs = [load(fid)] + [load(f"{i - k:06d}") for k in range(1, K)]
        if targs.get("temporal_gather") == "input":  # past cubes aligned on the host CPU: timed and reported separately
            import time as _t
            from radar_ldm.temporal import feature_coverage, warp_cube
            t0 = _t.perf_counter()
            rels = [np.linalg.inv(W[i - k]) @ W[i] for k in range(1, K)]
            rs = [rs[0]] + [warp_cube(r.half(), rel).float() for r, rel in zip(rs[1:], rels)]
            cov = [torch.ones(1, 16, 16, 64)] + [feature_coverage(rel) for rel in rels]
            cpu_align_ms = (_t.perf_counter() - t0) * 1e3
            inp1 = {"radar": torch.stack(rs)[None].to(dev), "cov": torch.stack(cov)[None].to(dev), "valid": torch.ones(1, K).to(dev)}
        else:
            cpu_align_ms = None
            cs = [identity_coords()] + [warp_coords(np.linalg.inv(W[i - k]) @ W[i]) for k in range(1, K)]
            inp1 = {"radar": torch.stack(rs)[None].to(dev), "coords": torch.from_numpy(np.stack(cs))[None].to(dev),
                    "valid": torch.ones(1, K).to(dev)}
        inp32 = {k: v.expand(32, *v.shape[1:]).contiguous() for k, v in inp1.items()}
    else:
        cpu_align_ms = None
        inp1 = load(fid)[None].to(dev)
        inp32 = inp1.expand(32, -1, -1, -1, -1).contiguous()
    res = {"POST_TEST_SUPPLEMENTARY": True, "device": devname, "frame": a.frame, "ckpt": a.ckpt, "train_step": st["step"],
           "train_args": {k: targs.get(k) for k in ("width", "mode", "schedule", "param", "temporal_frames", "temporal_gather")},
           "cpu_align_ms_per_frame": cpu_align_ms,  # input-space temporal: host-side alignment of the K-1 past cubes (add to latency)
           "params_M": {"encoder": param_count(model.encoder) / 1e6, "denoiser": param_count(model.denoiser) / 1e6,
                        "total_trainable": param_count(model) / 1e6},
           "temporal_note": "recompute mode: every call encodes all K frames" if K > 1 else None}
    with torch.no_grad():
        res["radar_encoder"] = timed(lambda: model.encode_radar(inp1), sync, a.reps)
        for s in a.samplers.split(","):
            def e2e(s=s):
                f = model.encode_radar(inp1)
                step()
                fn = lambda x, t: model.denoise(x, t, f)  # noqa: E731
                noise = torch.randn(1, 4, 16, 64).to(dev)
                if s == "ddpm1000":
                    zz = D.ddpm_sample(fn, sched, (1, 4, 16, 64), targs["param"], dev, noise=noise,
                                       step_hook=lambda *_: step())
                else:
                    zz = D.ddim_sample(fn, sched, (1, 4, 16, 64), targs["param"], dev, int(s[4:]), noise=noise,
                                       step_hook=lambda *_: step())
                lo, rg = ae.decode(zz * sd + mu)
                return torch.sigmoid(lo.float()).cpu(), rg.float().clamp(0, 1).cpu()
            reps = 10 if s == "ddpm1000" or s.startswith("ddim5") and len(s) > 5 else a.reps
            res[f"e2e_{s}"] = timed(e2e, sync, reps)
        if a.batch32:
            def e2e32():
                f = model.encode_radar(inp32)
                step()
                zz = model.denoise(torch.randn(32, 4, 16, 64).to(dev), torch.full((32,), 999, device=dev), f)
                lo, rg = ae.decode(zz * sd + mu)
                return torch.sigmoid(lo.float()).cpu(), rg.float().clamp(0, 1).cpu()
            res["e2e_ddim1_batch32"] = timed(e2e32, sync, 20)
            res["e2e_ddim1_batch32"]["per_frame_ms"] = res["e2e_ddim1_batch32"]["median_ms"] / 32
    res["device_memory_after"] = mem()
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("POSTTEST_LATENCY", json.dumps(res)[:1500])


if __name__ == "__main__":
    main()
