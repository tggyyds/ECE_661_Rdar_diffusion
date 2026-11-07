"""PROTOTYPE geometry losses with static shapes (for the J0 TPU probe).

Implements the five proposal loss terms so the probe times a realistic training step:
  latent MSE, occupancy BCE + Tversky, masked range Huber, spherical normal, truncated Chamfer.
Differences from ~/Lotus-range-aware-v2/radar_lidar/range_image_loss_v3.py (documented, not yet
validated numerically against it):
  * Chamfer uses fixed-size top-k samples (k per side) + validity masks instead of variable index sets.
  * No boundary/far weighting, coverage, tail or coarse-radar terms (not in the proposal).
  * Pixel-ray convention (row 0 = +elevation, col 0 = +azimuth) is an assumption; the real module must
    reuse radar_lidar/geometry.py's convention before any training.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

RANGE_MAX_M = 7.5896825790464
AZ_MAX = 1.3669834137
EL_MAX = 1.27362585068


def spherical_rays(h=128, w=512, device=None, dtype=torch.float32):
    el = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h * (-2 * EL_MAX) + EL_MAX
    az = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w * (-2 * AZ_MAX) + AZ_MAX
    el, az = torch.meshgrid(el, az, indexing="ij")
    return torch.stack((torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)), 0)  # 3,H,W


def _normals(p):  # p: B,3,H,W
    dx = p[:, :, :-1, 1:] - p[:, :, :-1, :-1]
    dy = p[:, :, 1:, :-1] - p[:, :, :-1, :-1]
    n = torch.cross(dx, dy, dim=1)
    return n / (n.norm(dim=1, keepdim=True) + 1e-6)


def geometry_losses(occ_logits, range_pred, gt_range, gt_mask, rays, *, valid=None, k=2048, trunc=1.0,
                    tversky_alpha=0.3, tversky_beta=0.7, huber_beta=0.05):
    """All inputs B,1,H,W (range normalized to [0,1]); rays 3,H,W. Returns dict of scalar losses.

    valid (B,1,H,W, optional): observation-validity mask V = OCCUPIED ∪ verified FREE (obsmask_v1).
    When given, occupancy BCE/Tversky and the Chamfer prediction side only use V; UNKNOWN pixels carry no loss.
    Range Huber and normals always use GT-occupied pixels only. V is a label, never a model input.
    """
    b = occ_logits.shape[0]
    occ_logits, range_pred = occ_logits.float(), range_pred.float()
    v = torch.ones_like(gt_mask) if valid is None else valid.float()
    prob = torch.sigmoid(occ_logits)
    bce = F.binary_cross_entropy_with_logits(occ_logits, gt_mask, reduction="none")
    out = {"bce": (bce * v).sum() / v.sum().clamp(min=1)}
    tp = (prob * gt_mask * v).sum((1, 2, 3))
    fp = (prob * (1 - gt_mask) * v).sum((1, 2, 3))
    fn = ((1 - prob) * gt_mask * v).sum((1, 2, 3))
    out["tversky"] = (1 - (tp + 1) / (tp + tversky_alpha * fp + tversky_beta * fn + 1)).mean()
    hub = F.smooth_l1_loss(range_pred, gt_range, beta=huber_beta, reduction="none")
    out["range_huber"] = (hub * gt_mask).sum() / gt_mask.sum().clamp(min=1)

    p_pred = range_pred * RANGE_MAX_M * rays[None]
    p_gt = gt_range * RANGE_MAX_M * rays[None]
    nv = gt_mask[:, :, :-1, :-1] * gt_mask[:, :, 1:, :-1] * gt_mask[:, :, :-1, 1:]
    cos = (_normals(p_pred) * _normals(p_gt)).sum(1, keepdim=True).abs()
    out["normal"] = ((1 - cos) * nv).sum() / nv.sum().clamp(min=1)

    # truncated Chamfer on fixed-size samples (static shapes)
    flat = lambda t: t.reshape(b, t.shape[1], -1)  # noqa: E731
    gm, pp = flat(gt_mask)[:, 0], flat(prob * v)[:, 0]  # predictions in UNKNOWN pixels are not scored
    # one shared tie-break key for both sides: independent keys bias the sampled Chamfer upward
    # (a perfect prediction would otherwise score ~0.27 on synthetic data)
    key = torch.rand_like(gm)
    gt_idx = torch.topk(gm + 0.5 * key, k, dim=1).indices
    pr_idx = torch.topk(pp + 1e-3 * key, k, dim=1).indices
    gt_valid = torch.gather(gm, 1, gt_idx)
    pr_w = torch.gather(pp, 1, pr_idx)
    gpts = torch.gather(flat(p_gt), 2, gt_idx[:, None].expand(b, 3, k)).transpose(1, 2)
    ppts = torch.gather(flat(p_pred), 2, pr_idx[:, None].expand(b, 3, k)).transpose(1, 2)
    d = torch.cdist(ppts, gpts)  # B,k,k
    big = 1e4
    d_pg = (d + (1 - gt_valid)[:, None, :] * big).min(-1).values.clamp(max=trunc)
    pr_hard = (pr_w.detach() > 0.5).float()
    d_gp = (d + (1 - pr_hard)[:, :, None] * big).min(-2).values.clamp(max=trunc)
    out["chamfer"] = 0.5 * ((d_pg * pr_w).sum() / pr_w.sum().clamp(min=1)
                            + (d_gp * gt_valid).sum() / gt_valid.sum().clamp(min=1))
    return out


WEIGHTS = {"latent": 1.0, "bce": 1.0, "tversky": 1.0, "range_huber": 5.0, "normal": 0.2, "chamfer": 0.1}


def total_loss(terms):
    return sum(WEIGHTS[k] * v for k, v in terms.items())


if __name__ == "__main__":  # CPU sanity check
    torch.manual_seed(0)
    rays = spherical_rays()
    gt_mask = (torch.rand(2, 1, 128, 512) > 0.85).float()
    gt_range = torch.rand(2, 1, 128, 512) * gt_mask
    logits = torch.randn(2, 1, 128, 512, requires_grad=True)
    rng = torch.rand(2, 1, 128, 512, requires_grad=True)
    terms = geometry_losses(logits, rng, gt_range, gt_mask, rays)
    total_loss({**terms, "latent": torch.tensor(0.0)}).backward()
    print({k: round(float(v), 4) for k, v in terms.items()}, "grad ok:", logits.grad.abs().sum().item() > 0)
    # perfect prediction -> zero range / normal / chamfer (up to sampling)
    t2 = geometry_losses(torch.where(gt_mask > 0, 20.0, -20.0), gt_range, gt_range, gt_mask, rays)
    print("perfect:", {k: round(float(v), 5) for k, v in t2.items()})
    assert math.isfinite(float(total_loss({**terms, "latent": torch.tensor(0.0)})))
