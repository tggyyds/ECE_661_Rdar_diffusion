"""Static parameter / MAC profile of candidate architectures (CPU, batch 1).

CALCULATED values only: this counts FLOPs with torch.utils.flop_counter on CPU.
It is not a latency or memory measurement on any accelerator.

Run:  python review/tools/arch_profile.py [--sd2 /path/to/stable-diffusion-2-base/unet]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
from lidar_autoencoder import LidarAutoencoder  # noqa: E402  (verbatim copy of Lotus-range-aware-v2/radar_lidar/lidar_autoencoder.py)


# ---------------------------------------------------------------- radar encoder
def block3d(i, o, stride):
    return nn.Sequential(
        nn.Conv3d(i, o, 3, stride=stride, padding=1), nn.GroupNorm(min(8, o), o), nn.SiLU(),
        nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(min(8, o), o), nn.SiLU())


class RadarEncoder(nn.Module):
    """[power, power*Doppler] (2x128x32x128) -> multi-scale 2-D features at 16x64, 8x32, 4x16."""

    def __init__(self, c3d=(16, 32, 64), out=(64, 128, 128)):
        super().__init__()
        self.enc = nn.Sequential(block3d(2, c3d[0], (2, 2, 2)), block3d(c3d[0], c3d[1], (2, 1, 1)),
                                 block3d(c3d[1], c3d[2], (2, 1, 1)))
        # learned range collapse: 16 remaining range bins -> 1
        self.collapse = nn.Sequential(nn.Conv3d(c3d[2], out[0], (16, 1, 1)), nn.GroupNorm(8, out[0]), nn.SiLU())
        self.down = nn.ModuleList()
        for a, b in zip(out[:-1], out[1:]):
            self.down.append(nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.SiLU()))

    def forward(self, x):
        f = self.collapse(self.enc(x)).squeeze(2)  # B,C,16,64
        feats = [f]
        for d in self.down:
            f = d(f)
            feats.append(f)
        return feats


# ---------------------------------------------------------------- tiny U-Net
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, i, o, temb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, padding=1)
        self.t = nn.Linear(temb, 2 * o)  # FiLM scale/shift
        self.n2, self.c2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, padding=1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(e)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b
        return self.skip(x) + self.c2(F.silu(h))


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.qkv, self.o, self.h = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads

    def forward(self, x):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, self.h, c // self.h, hh * ww).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.o(y.transpose(-1, -2).reshape(b, c, hh, ww))


def zero_conv(c_in, c_out):
    m = nn.Conv2d(c_in, c_out, 1)
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    return m


class TinyUNet(nn.Module):
    """3-level U-Net on the 4x16x64 latent. Radar features injected by zero-init 1x1 convs."""

    def __init__(self, width=64, mult=(1, 2, 2), blocks=2, attn_lowest=True, radar_ch=(64, 128, 128)):
        super().__init__()
        ch = [width * m for m in mult]
        temb = 4 * width
        self.width = width
        self.temb = nn.Sequential(nn.Linear(width, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv2d(4, ch[0], 3, padding=1)
        self.down, self.inj, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c_prev, skips = ch[0], [ch[0]]
        for lvl, c in enumerate(ch):
            blk = nn.ModuleList()
            for _ in range(blocks):
                blk.append(ResBlock(c_prev, c, temb))
                c_prev = c
                skips.append(c)
            self.down.append(blk)
            self.inj.append(zero_conv(radar_ch[lvl], c))
            self.downs.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if lvl < len(ch) - 1 else nn.Identity())
            if lvl < len(ch) - 1:
                skips.append(c)
        self.mid1, self.mid2 = ResBlock(c_prev, c_prev, temb), ResBlock(c_prev, c_prev, temb)
        self.mid_attn = Attn(c_prev) if attn_lowest else nn.Identity()
        self.up = nn.ModuleList()
        for lvl, c in reversed(list(enumerate(ch))):
            blk = nn.ModuleList()
            for _ in range(blocks + 1):
                blk.append(ResBlock(c_prev + skips.pop(), c, temb))
                c_prev = c
            self.up.append(blk)
        self.out = nn.Sequential(nn.GroupNorm(8, c_prev), nn.SiLU(), nn.Conv2d(c_prev, 4, 3, padding=1))

    def forward(self, x, t, radar_feats):
        e = self.temb(timestep_embedding(t, self.width))
        h = self.inp(x)
        hs = [h]
        for lvl, blk in enumerate(self.down):
            for b in blk:
                h = b(h, e)
                hs.append(h)
            h = h + self.inj[lvl](radar_feats[lvl])
            if lvl < len(self.down) - 1:
                h = self.downs[lvl](h)
                hs.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, e)), e)
        for i, blk in enumerate(self.up):
            for b in blk:
                h = b(torch.cat([h, hs.pop()], 1), e)
            if i < len(self.up) - 1:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.out(h)


def count(m):
    return sum(p.numel() for p in m.parameters())


def gmacs(fn):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            fn()
    return fc.get_total_flops() / 2e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd2", default=None)
    args = ap.parse_args()
    torch.manual_seed(0)
    res = {}
    radar = torch.randn(1, 2, 128, 32, 128)
    lat = torch.randn(1, 4, 16, 64)
    t = torch.tensor([500])

    for name, c3d in {"radar_enc_std(16,32,64)": (16, 32, 64), "radar_enc_lite(8,16,32)": (8, 16, 32)}.items():
        enc = RadarEncoder(c3d)
        res[name] = {"params_M": count(enc) / 1e6, "GMACs": gmacs(lambda: enc(radar))}
    enc = RadarEncoder()
    feats = enc(radar)

    for w in (32, 64, 128, 192):
        net = TinyUNet(width=w)
        res[f"unet_w{w}"] = {"params_M": count(net) / 1e6, "GMACs_per_step": gmacs(lambda: net(lat, t, feats))}

    ae = LidarAutoencoder()
    rng, msk = torch.rand(1, 1, 128, 512), (torch.rand(1, 1, 128, 512) > 0.8).float()
    res["lidar_ae"] = {"params_M": count(ae) / 1e6,
                       "encoder_params_M": count(ae.encoder) / 1e6,
                       "decoder_GMACs": gmacs(lambda: ae.decode(lat)),
                       "encoder_GMACs": gmacs(lambda: ae.encode(rng, msk))}

    if args.sd2:
        from diffusers import UNet2DConditionModel
        unet = UNet2DConditionModel.from_pretrained(args.sd2)
        res["sd2_unet"] = {"params_M": count(unet) / 1e6}
        ehs = torch.randn(1, 77, 1024)
        cls = None
        if unet.config.class_embed_type == "projection":
            cls = torch.zeros(1, unet.config.projection_class_embeddings_input_dim)
        res["sd2_unet"]["GMACs_per_step_16x64"] = gmacs(
            lambda: unet(lat, t, encoder_hidden_states=ehs, class_labels=cls))
        conditioner = Path(args.sd2).parent / "range_aware_radar_conditioner.pt"
        if conditioner.exists():
            sd = torch.load(conditioner, map_location="cpu", weights_only=True)["state_dict"]
            res["lotus_v2_radar_conditioner"] = {"params_M": sum(v.numel() for v in sd.values()) / 1e6}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
