"""Range-image grid geometry (verified against the preprocessing: FOV_AUDIT.md §2).

Rows are linear in elevation, row 0 = -73.0 deg (bottom); columns linear in azimuth, col 0 = -78.3 deg.
Cascade sensor frame: x forward, y left, z up; azimuth = atan2(y, x), elevation = atan2(z, hypot(x, y)).
Ranges are normalised by RANGE_MAX_M.
"""
from __future__ import annotations

import torch

H, W = 128, 512
RANGE_MAX_M = 7.5896825790464
AZ_MIN, AZ_MAX = -1.3669834137, 1.3669834137
EL_MIN, EL_MAX = -1.27362585068, 1.27362585068


def pixel_angles(device=None, dtype=torch.float32):
    el = EL_MIN + torch.arange(H, device=device, dtype=dtype) / (H - 1) * (EL_MAX - EL_MIN)
    az = AZ_MIN + torch.arange(W, device=device, dtype=dtype) / (W - 1) * (AZ_MAX - AZ_MIN)
    return torch.meshgrid(el, az, indexing="ij")


def spherical_rays(device=None, dtype=torch.float32):
    """Unit ray per pixel, [3, H, W]."""
    el, az = pixel_angles(device, dtype)
    return torch.stack((torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)), 0)


def range_image_to_points(range_norm, rays):
    """range_norm [B,1,H,W] in [0,1] -> points [B,3,H,W] in metres."""
    return range_norm * RANGE_MAX_M * rays[None]
