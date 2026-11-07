"""Radar encoder + Tiny U-Net denoiser (REVISED_RESEARCH_PLAN §3; parameter counts in arch_profile_output.json).

RadarEncoder: [B,2,128(R),32(E),128(A)] -> multi-scale 2-D features at 16x64, 8x32, 4x16.
  3 Conv3D stages (16,32,64 ch; strides (2,2,2),(2,1,1),(2,1,1)) -> learned range collapse Conv3D kernel (16,1,1)
  -> Conv2D stride-2 pyramid. Computed once per frame; reused for every sampling step.
TinyUNet(width w): levels 16x64 (w) -> 8x32 (2w) -> 4x16 (2w); 2 ResBlocks down / 3 up per level; FiLM from the
  sinusoidal timestep embedding (MLP w -> 4w -> 4w); one SDPA self-attention block at 4x16; radar features added
  after each encoder level through zero-initialised 1x1 convs (ControlNet-style): at init the radar has no effect.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .diffusion import sinusoidal_embedding


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


def block3d(i, o, stride):
    return nn.Sequential(nn.Conv3d(i, o, 3, stride=stride, padding=1), _gn(o), nn.SiLU(),
                         nn.Conv3d(o, o, 3, padding=1), _gn(o), nn.SiLU())


@dataclass
class EncoderConfig:
    c3d: tuple = (16, 32, 64)
    out: tuple = (64, 128, 128)
    range_bins_after: int = 16


class RadarEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.cfg = cfg
        c = cfg.c3d
        self.enc = nn.Sequential(block3d(2, c[0], (2, 2, 2)), block3d(c[0], c[1], (2, 1, 1)), block3d(c[1], c[2], (2, 1, 1)))
        self.collapse = nn.Sequential(nn.Conv3d(c[2], cfg.out[0], (cfg.range_bins_after, 1, 1)), _gn(cfg.out[0]), nn.SiLU())
        self.down = nn.ModuleList(nn.Sequential(nn.Conv2d(a, b, 3, stride=2, padding=1), _gn(b), nn.SiLU())
                                  for a, b in zip(cfg.out[:-1], cfg.out[1:]))

    def encode3d(self, radar):
        """[B,2,R,E,A] -> [B,C,R/8,E/2,A/2] (used by the temporal model before pose warping)."""
        return self.enc(radar)

    def collapse_and_pyramid(self, f3d):
        f = self.collapse(f3d).squeeze(2)  # [B,C,16,64] — learned range collapse
        feats = [f]
        for d in self.down:
            f = d(f)
            feats.append(f)
        return feats

    def forward(self, radar):
        return self.collapse_and_pyramid(self.encode3d(radar))


class ResBlock(nn.Module):
    def __init__(self, i, o, temb):
        super().__init__()
        self.n1, self.c1 = _gn(i), nn.Conv2d(i, o, 3, padding=1)
        self.t = nn.Linear(temb, 2 * o)
        self.n2, self.c2 = _gn(o), nn.Conv2d(o, o, 3, padding=1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(e)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b
        return self.skip(x) + self.c2(F.silu(h))


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.qkv, self.o, self.h = _gn(c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads

    def forward(self, x):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, self.h, c // self.h, hh * ww).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.o(y.transpose(-1, -2).reshape(b, c, hh, ww))


def zero_conv(i, o):
    m = nn.Conv2d(i, o, 1)
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    return m


@dataclass
class UNetConfig:
    width: int = 32
    mult: tuple = (1, 2, 2)
    blocks: int = 2
    radar_ch: tuple = (64, 128, 128)
    latent_ch: int = 4


class TinyUNet(nn.Module):
    def __init__(self, cfg: UNetConfig = UNetConfig()):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        ch = [w * m for m in cfg.mult]
        temb = 4 * w
        self.temb = nn.Sequential(nn.Linear(w, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv2d(cfg.latent_ch, ch[0], 3, padding=1)
        self.down, self.inj, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c_prev, skips = ch[0], [ch[0]]
        for lvl, c in enumerate(ch):
            blk = nn.ModuleList()
            for _ in range(cfg.blocks):
                blk.append(ResBlock(c_prev, c, temb))
                c_prev = c
                skips.append(c)
            self.down.append(blk)
            self.inj.append(zero_conv(cfg.radar_ch[lvl], c))
            self.downs.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if lvl < len(ch) - 1 else nn.Identity())
            if lvl < len(ch) - 1:
                skips.append(c)
        self.mid1, self.mid_attn, self.mid2 = ResBlock(c_prev, c_prev, temb), Attn(c_prev), ResBlock(c_prev, c_prev, temb)
        self.up = nn.ModuleList()
        for lvl, c in reversed(list(enumerate(ch))):
            blk = nn.ModuleList()
            for _ in range(cfg.blocks + 1):
                blk.append(ResBlock(c_prev + skips.pop(), c, temb))
                c_prev = c
            self.up.append(blk)
        self.out = nn.Sequential(_gn(c_prev), nn.SiLU(), nn.Conv2d(c_prev, cfg.latent_ch, 3, padding=1))

    def forward(self, z, t, radar_feats):
        e = self.temb(sinusoidal_embedding(t, self.cfg.width))
        h = self.inp(z)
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


class RadarLatentDenoiser(nn.Module):
    """Encoder + denoiser. mode = 'diffusion' (input z_t, timestep t) or 'regression' (input zeros, t fixed)."""

    def __init__(self, width=32, enc_cfg: EncoderConfig = None, mode="diffusion", T=1000):
        super().__init__()
        self.encoder = RadarEncoder(enc_cfg or EncoderConfig())
        self.denoiser = TinyUNet(UNetConfig(width=width, radar_ch=(self.encoder.cfg.out)))
        self.mode, self.T = mode, T

    def encode_radar(self, radar):
        return self.encoder(radar)

    def denoise(self, z, t, feats):
        if self.mode == "regression":
            z = torch.zeros_like(z)
            t = torch.full_like(t, self.T - 1)
        return self.denoiser(z, t, feats)

    def forward(self, z, t, radar):
        return self.denoise(z, t, self.encode_radar(radar))

    def config_dict(self):
        return {"width": self.denoiser.cfg.width, "mode": self.mode, "T": self.T,
                "encoder": asdict(self.encoder.cfg), "unet": asdict(self.denoiser.cfg)}


def param_count(m):
    return sum(p.numel() for p in m.parameters())
