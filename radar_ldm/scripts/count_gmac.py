"""Calculated GMAC/frame (batch 1, CPU, torch FlopCounterMode; MAC = FLOP/2) for the project's own models.

Counts the radar encoder, one denoiser call and the AE-v1 decoder of RadarLatentDenoiser at a given width / mode.
Calculated, not measured. Width 32 must reproduce results/gmac_calculated.json "tiny_s" (checked with --check).
  python count_gmac.py --ae ae_v1_frozen.pt --widths 32,128 --out gmac.json [--check results/gmac_calculated.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser  # noqa: E402


def gmac(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 2 / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True)
    ap.add_argument("--widths", default="32,128")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    ae = LidarAutoencoder.load(a.ae).eval()
    res = {"note": "calculated with torch FlopCounterMode on CPU, batch 1 (MAC = FLOP/2); radar input [1,2,128,32,128]"}
    radar = torch.randn(1, 2, 128, 32, 128)
    z = torch.randn(1, 4, 16, 64)
    with torch.no_grad():
        dec = gmac(lambda: ae.decode(z))
        for w in [int(x) for x in a.widths.split(",")]:
            m = RadarLatentDenoiser(width=w, mode="diffusion").eval()
            enc = gmac(lambda: m.encode_radar(radar))
            f = m.encode_radar(radar)
            den = gmac(lambda: m.denoise(z, torch.tensor([500]), f))
            res[f"width{w}"] = {"encoder_GMAC": enc, "denoiser_GMAC_per_step": den, "ae_decoder_GMAC": dec,
                                "params_M": {"encoder": sum(p.numel() for p in m.encoder.parameters()) / 1e6,
                                             "denoiser": sum(p.numel() for p in m.denoiser.parameters()) / 1e6},
                                "total_GMAC_ddim": {str(n): enc + n * den + dec for n in (1, 2, 5, 10, 50)},
                                "regression_total_GMAC": enc + den + dec}
    if a.check:
        ref = json.load(open(a.check))["tiny_s"]
        mine = res["width32"]
        ok = all(abs(mine[k] - ref[k]) < 1e-6 * max(1, ref[k]) for k in ("encoder_GMAC", "denoiser_GMAC_per_step", "ae_decoder_GMAC"))
        res["check_vs_" + Path(a.check).name] = "PASS" if ok else "FAIL"
        print("CHECK", "PASS" if ok else "FAIL", {k: (mine[k], ref[k]) for k in ("encoder_GMAC", "denoiser_GMAC_per_step", "ae_decoder_GMAC")})
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1)[:1500])


if __name__ == "__main__":
    main()
