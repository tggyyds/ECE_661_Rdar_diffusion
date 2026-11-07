"""Geometry losses with static shapes (XLA) and observation-validity masking (DATA_PROTOCOL.md §3).

valid (V = OCCUPIED ∪ verified FREE) only weights losses; it is never a model input.
Range Huber and normals use GT-occupied pixels only. The Chamfer prediction side is restricted to V.
Validated on CPU against the J0 prototype (review/tools/probe_losses.py) and on TPU in J0.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .geometry import RANGE_MAX_M, range_image_to_points


def _normals(p):
    dx = p[:, :, :-1, 1:] - p[:, :, :-1, :-1]
    dy = p[:, :, 1:, :-1] - p[:, :, :-1, :-1]
    ax, ay, az = dx.unbind(1)
    bx, by, bz = dy.unbind(1)
    n = torch.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), 1)  # explicit cross (no aten::cross on XLA)
    # safe normalisation: d||n||/dn is 0/0 at n = 0 under XLA (eager CPU masks it) -> NaN parameters in J2 attempt 3
    return n * torch.rsqrt((n * n).sum(1, keepdim=True) + 1e-12)


def occupancy_losses(occ_logits, gt_occ, valid, alpha=0.3, beta=0.7):
    occ_logits = occ_logits.float()
    prob = torch.sigmoid(occ_logits)
    bce = F.binary_cross_entropy_with_logits(occ_logits, gt_occ, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    tp = (prob * gt_occ * valid).sum((1, 2, 3))
    fp = (prob * (1 - gt_occ) * valid).sum((1, 2, 3))
    fn = ((1 - prob) * gt_occ * valid).sum((1, 2, 3))
    tversky = (1 - (tp + 1) / (tp + alpha * fp + beta * fn + 1)).mean()
    return bce, tversky


def range_huber(range_pred, gt_range, gt_occ, beta=0.05):
    h = F.smooth_l1_loss(range_pred.float(), gt_range, beta=beta, reduction="none")
    return (h * gt_occ).sum() / gt_occ.sum().clamp(min=1)


def normal_loss(range_pred, gt_range, gt_occ, rays):
    p, g = range_image_to_points(range_pred.float(), rays), range_image_to_points(gt_range, rays)
    nv = gt_occ[:, :, :-1, :-1] * gt_occ[:, :, 1:, :-1] * gt_occ[:, :, :-1, 1:]
    cos = (_normals(p) * _normals(g)).sum(1, keepdim=True).abs()
    return ((1 - cos) * nv).sum() / nv.sum().clamp(min=1)


def truncated_chamfer(occ_logits, range_pred, gt_range, gt_occ, valid, rays, k=2048, trunc=1.0):
    b = occ_logits.shape[0]
    prob = torch.sigmoid(occ_logits.float()) * valid
    flat = lambda t: t.reshape(b, t.shape[1], -1)  # noqa: E731
    gm, pp = flat(gt_occ)[:, 0], flat(prob)[:, 0]
    key = torch.rand_like(gm)  # one shared tie-break key (unbiased for a perfect prediction)
    gi = torch.topk(gm + 0.5 * key, k, dim=1).indices
    pi = torch.topk(pp + 1e-3 * key, k, dim=1).indices
    g_ok, p_w = torch.gather(gm, 1, gi), torch.gather(pp, 1, pi)
    gp = torch.gather(flat(range_image_to_points(gt_range, rays)), 2, gi[:, None].expand(b, 3, k)).transpose(1, 2)
    pq = torch.gather(flat(range_image_to_points(range_pred.float(), rays)), 2, pi[:, None].expand(b, 3, k)).transpose(1, 2)
    d = torch.cdist(pq, gp)
    d_pg = (d + (1 - g_ok)[:, None, :] * 1e4).min(-1).values.clamp(max=trunc)
    p_hard = (p_w.detach() > 0.5).float()
    d_gp = (d + (1 - p_hard)[:, :, None] * 1e4).min(-2).values.clamp(max=trunc)
    return 0.5 * ((d_pg * p_w).sum() / p_w.sum().clamp(min=1) + (d_gp * g_ok).sum() / g_ok.sum().clamp(min=1))


AE_WEIGHTS = {"bce": 1.0, "tversky": 1.0, "range_huber": 5.0, "normal": 0.2}


def ae_loss(occ_logits, range_pred, gt_range, gt_occ, valid, rays):
    """AE-v1 reconstruction loss (DATA_PROTOCOL §7): occupancy on V, range/normal on OCCUPIED. No Chamfer (cost)."""
    bce, tv = occupancy_losses(occ_logits, gt_occ, valid)
    terms = {"bce": bce, "tversky": tv, "range_huber": range_huber(range_pred, gt_range, gt_occ),
             "normal": normal_loss(range_pred, gt_range, gt_occ, rays)}
    return sum(AE_WEIGHTS[k] * v for k, v in terms.items()), terms


__all__ = ["occupancy_losses", "range_huber", "normal_loss", "truncated_chamfer", "ae_loss", "AE_WEIGHTS", "RANGE_MAX_M"]
