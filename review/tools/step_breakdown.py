"""J0 addendum: where does the Tiny-S training step spend time? (TPU, synthetic device-resident batch, bs 32)

Variants (each compiled once, 3 warm-up + 10 timed steps, fwd+bwd+AdamW):
  full        : AE encode (no-grad) + radar encoder + denoiser + AE decode + all geometry losses (= train_step)
  no_geom     : same but latent loss only (no AE decode, no geometry losses)
  enc_only    : radar encoder forward+backward with a dummy loss
  geom_only   : AE decode + geometry losses on a fixed latent (grad to latent)
  denoiser_only: denoiser fwd+bwd with cached radar features
Writes JSON to --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
from arch_profile import LidarAutoencoder, RadarEncoder, TinyUNet  # noqa: E402
from probe_losses import geometry_losses, spherical_rays, total_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--variants", default="no_geom,enc_only,geom_only,denoiser_only")
    a = ap.parse_args()
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    dev = xm.xla_device()
    bs = a.bs
    enc, net, ae = RadarEncoder().to(dev), TinyUNet(32).to(dev), LidarAutoencoder().to(dev)
    ae.requires_grad_(False)
    rays = spherical_rays(device=dev)
    radar = torch.rand(bs, 2, 128, 32, 128, device=dev)
    lidar = torch.rand(bs, 1, 128, 512, device=dev)
    mask = (torch.rand(bs, 1, 128, 512, device=dev) > 0.85).float()
    valid = torch.ones_like(mask)
    z0 = torch.randn(bs, 4, 16, 64, device=dev)
    abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000), 0).to(dev)
    out = {}

    def run(name, params, fn):
        opt = torch.optim.AdamW(params, lr=1e-4)

        def step():
            with torch.autocast("xla", dtype=torch.bfloat16):
                loss = fn()
            loss.float().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            xm.mark_step()
        c0 = met.metric_data("CompileTime")[0] if met.metric_data("CompileTime") else 0
        t0 = time.time()
        for _ in range(3):
            step()
        xm.wait_device_ops()
        warm = time.time() - t0
        t0 = time.time()
        for _ in range(10):
            step()
        xm.wait_device_ops()
        out[name] = {"s_per_step": (time.time() - t0) / 10, "warmup_s": warm,
                     "compiles": (met.metric_data("CompileTime")[0] if met.metric_data("CompileTime") else 0) - c0}
        print(name, out[name], flush=True)
        Path(a.out).write_text(json.dumps(out, indent=2))

    def noisy():
        t = torch.randint(0, 1000, (bs,), device=dev)
        s = abar[t][:, None, None, None]
        return s.sqrt() * z0 + (1 - s).sqrt() * torch.randn_like(z0), t

    v = a.variants.split(",")
    if "no_geom" in v:
        def f():
            zt, t = noisy()
            return F.mse_loss(net(zt, t, enc(radar)).float(), z0)
        run("no_geom", list(enc.parameters()) + list(net.parameters()), f)
    if "enc_only" in v:
        run("enc_only", list(enc.parameters()), lambda: sum(x.float().square().mean() for x in enc(radar)))
    if "geom_only" in v:
        zp = torch.nn.Parameter(torch.randn(bs, 4, 16, 64, device=dev))

        def g():
            occ, rng = ae.decode(zp)
            return total_loss({**geometry_losses(occ, rng, lidar, mask, rays, valid=valid), "latent": torch.zeros((), device=dev)})
        run("geom_only", [zp], g)
    if "denoiser_only" in v:
        with torch.no_grad():
            feats = [x.detach() for x in enc(radar)]

        def d():
            zt, t = noisy()
            return F.mse_loss(net(zt, t, feats).float(), z0)
        run("denoiser_only", list(net.parameters()), d)


if __name__ == "__main__":
    main()
