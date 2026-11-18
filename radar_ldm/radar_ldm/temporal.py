"""Temporal multi-frame radar conditioning (proposal Optional Requirement; POST-TEST SUPPLEMENTARY, 2026-11-16).

Proposal wording: "Condition the denoiser on 3 or 5 consecutive radar frames aligned to the current frame by ego-pose,
fuse them with learned per-frame weights and frame dropout, and measure the gain over single-frame radar."
Design (as planned before the test in REVISED_RESEARCH_PLAN §3 "Temporal"; implemented only now):
  * causal frames {t, t-1, t-2} (K = 3) of the SAME sequence; never future frames, never LiDAR at inference.
  * shared radar encoder (the unchanged single-frame RadarEncoder) applied to every frame up to its 3-D feature volume
    [64, 16(R), 16(E), 64(A)]; past volumes are warped into the current radar frame with the rigid transform from the
    ColoRadar ground-truth poses (ORACLE poses: world_from_radar, radar_poses.npz) by trilinear interpolation;
  * fusion: softmax over learned per-frame-offset logits, masked per voxel by frame validity and warp coverage;
  * frame dropout p (default 0.2) per past frame during training; sequence starts / invalid poses / time gaps -> the
    past frame is marked invalid (masked out), never replaced by data from another sequence;
  * the learned range collapse, pyramid and U-Net are unchanged (only K-1 extra encoder passes + 3 scalars).
Geometry of the radar cube (preprocessing, Lotus-range-aware-v2/radar_lidar/coloradar_cascade.py): range bin i is at
i * 7.5897/128 m; elevation / azimuth bins are cell-centred over [-EL, EL] / [-AZ, AZ]. A stride-s Conv (k 3, pad 1)
output j is centred on input index s*j; the encoder strides are (8, 2, 2) in (R, E, A) at the 3-D feature level.
Azimuth/elevation SIGN of the cube axes is the constant CUBE_SIGN, verified empirically on training pairs
(tests/test_temporal.py::test_warp_improves_alignment_on_real_pairs; see POST_TEST_EXPERIMENT_PROTOCOL.md).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import RadarLidarLatentData, duplicate_ids
from .models import RadarLatentDenoiser

RANGE_MAX = 7.5896825790464
EL = 1.27362585068  # +-73.0 deg
AZ = 1.3669834137   # +-78.3 deg
CUBE = (128, 32, 128)
FEAT_STRIDE = (8, 2, 2)
FEAT = tuple(c // s for c, s in zip(CUBE, FEAT_STRIDE))  # (16, 16, 64)
CUBE_SIGN = {"el": 1.0, "az": 1.0}  # set from the real-data alignment test (see module docstring)
MAX_DT_PER_STEP = 0.5  # s; radar runs at 5 Hz (0.200 s); larger gaps -> past frame invalid


def _axes(stride):
    """Physical (range m, elevation rad, azimuth rad) of the voxel centres of a grid with the given stride."""
    nr, ne, na = (c // s for c, s in zip(CUBE, stride))
    r = np.arange(nr) * stride[0] * RANGE_MAX / CUBE[0]
    e = -EL + (np.arange(ne) * stride[1] + 0.5) / CUBE[1] * 2 * EL
    a = -AZ + (np.arange(na) * stride[2] + 0.5) / CUBE[2] * 2 * AZ
    return r, e, a


def voxel_points(stride=FEAT_STRIDE):
    """[N,3] Cartesian points (radar frame: x fwd, y left, z up) of the voxel centres, N = R*E*A (C order)."""
    r, e, a = _axes(stride)
    R, E, A = np.meshgrid(r, CUBE_SIGN["el"] * e, CUBE_SIGN["az"] * a, indexing="ij")
    p = np.stack([R * np.cos(E) * np.cos(A), R * np.cos(E) * np.sin(A), R * np.sin(E)], -1)
    return p.reshape(-1, 3)


def points_to_index(p, stride=FEAT_STRIDE):
    """Cartesian points [N,3] -> fractional grid indices [N,3] (range, elev, azim) on the grid of `stride`."""
    rr = np.linalg.norm(p, axis=1)
    el = CUBE_SIGN["el"] * np.arcsin(np.clip(p[:, 2] / np.maximum(rr, 1e-9), -1, 1))
    az = CUBE_SIGN["az"] * np.arctan2(p[:, 1], p[:, 0])
    ir = rr / (stride[0] * RANGE_MAX / CUBE[0])
    ie = ((el + EL) / (2 * EL) * CUBE[1] - 0.5) / stride[1]
    ia = ((az + AZ) / (2 * AZ) * CUBE[2] - 0.5) / stride[2]
    return np.stack([ir, ie, ia], 1)


def warp_coords(cur_from_past_inv, stride=FEAT_STRIDE):
    """Fractional past-grid indices of every current-grid voxel. `cur_from_past_inv` = past_from_cur (4x4):
    maps a point in the current radar frame to the past radar frame."""
    p = voxel_points(stride)
    q = p @ cur_from_past_inv[:3, :3].T + cur_from_past_inv[:3, 3]
    shape = tuple(c // s for c, s in zip(CUBE, stride))
    return points_to_index(q, stride).reshape(*shape, 3).astype(np.float32)


def identity_coords(stride=FEAT_STRIDE):
    shape = tuple(c // s for c, s in zip(CUBE, stride))
    g = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    return np.stack(g, -1)


_P1 = {}


def warp_cube(radar, past_from_cur):
    """INPUT-SPACE alignment (warp_space="input", added 2026-11-18 for TPU speed): resample a past radar cube
    [2,128,32,128] (torch fp16) onto the current radar grid on the CPU, trilinear with zero padding - the same
    interpolation as trilinear_gather (scipy mode "grid-constant"; tested), but on the full-resolution input instead of
    the 3-D encoder features."""
    from scipy.ndimage import map_coordinates
    if "p" not in _P1:
        _P1["p"] = voxel_points((1, 1, 1)).astype(np.float32)
    R = past_from_cur.astype(np.float32)
    c = points_to_index(_P1["p"] @ R[:3, :3].T + R[:3, 3], (1, 1, 1)).astype(np.float32).T
    x = radar.float().numpy()
    out = np.stack([map_coordinates(x[k], c, order=1, mode="grid-constant", cval=0.0, prefilter=False) for k in range(x.shape[0])])
    return torch.from_numpy(out.reshape(x.shape).astype(np.float16))


def feature_coverage(past_from_cur):
    """[1,16,16,64] float32: sum of in-bounds trilinear corner weights of the feature-grid warp (same as the `cov`
    output of trilinear_gather); used to mask the fusion in input-space mode."""
    from scipy.ndimage import map_coordinates
    c = warp_coords(past_from_cur).reshape(-1, 3).T
    cov = map_coordinates(np.ones(FEAT, np.float32), c, order=1, mode="grid-constant", cval=0.0, prefilter=False)
    return torch.from_numpy(cov.reshape(1, *FEAT).astype(np.float32))


def trilinear_gather(f, coords):
    """f [B,C,D,H,W]; coords [B,D,H,W,3] fractional (d,h,w) indices into f. Returns (sampled [B,C,D,H,W],
    coverage [B,1,D,H,W] = sum of in-bounds corner weights). Out-of-bounds corners contribute 0. Gather-based so it
    lowers on XLA without grid_sample."""
    B, C, Dd, Hh, Ww = f.shape
    flat = f.reshape(B, C, -1)
    c = coords.reshape(B, -1, 3)
    i0 = torch.floor(c)
    fr = c - i0
    i0 = i0.long()
    out = torch.zeros(B, C, c.shape[1], dtype=f.dtype, device=f.device)
    cov = torch.zeros(B, 1, c.shape[1], dtype=f.dtype, device=f.device)
    dims = (Dd, Hh, Ww)
    for corner in range(8):
        off = [(corner >> k) & 1 for k in (2, 1, 0)]
        idx, w, ok = [], torch.ones_like(fr[..., 0]), torch.ones_like(fr[..., 0], dtype=torch.bool)
        for k in range(3):
            ik = i0[..., k] + off[k]
            ok = ok & (ik >= 0) & (ik < dims[k])
            w = w * (fr[..., k] if off[k] else (1 - fr[..., k]))
            idx.append(ik.clamp(0, dims[k] - 1))
        lin = (idx[0] * Hh + idx[1]) * Ww + idx[2]
        w = (w * ok.to(w.dtype)).to(f.dtype)
        out = out + torch.gather(flat, 2, lin[:, None, :].expand(B, C, -1)) * w[:, None, :]
        cov = cov + w[:, None, :]
    return out.reshape(B, C, Dd, Hh, Ww), cov.reshape(B, 1, Dd, Hh, Ww)


def trilinear_gather_rows(f, coords):
    """Same result as trilinear_gather (same products, same corner order), but gathers whole C-channel ROWS of a
    channels-last view with index_select instead of an element-wise gather whose index is expanded over C.
    Added post-test (2026-11-18) after the temporal TPU run trained at 16.7 s/step (65x the single-frame model):
    an element-wise gather with B*C*M indices (and its scatter-add backward) is slow on XLA/TPU, whereas a row
    gather (embedding-style; backward = row index_add) is the access pattern XLA handles efficiently."""
    B, C, Dd, Hh, Ww = f.shape
    N = Dd * Hh * Ww
    rows = f.permute(0, 2, 3, 4, 1).reshape(B * N, C)
    c = coords.reshape(B, -1, 3)
    M = c.shape[1]
    i0 = torch.floor(c)
    fr = c - i0
    i0 = i0.long()
    base = (torch.arange(B, device=f.device) * N).view(B, 1)
    out = torch.zeros(B, M, C, dtype=f.dtype, device=f.device)
    cov = torch.zeros(B, M, 1, dtype=f.dtype, device=f.device)
    dims = (Dd, Hh, Ww)
    for corner in range(8):
        off = [(corner >> k) & 1 for k in (2, 1, 0)]
        idx, w, ok = [], torch.ones_like(fr[..., 0]), torch.ones_like(fr[..., 0], dtype=torch.bool)
        for k in range(3):
            ik = i0[..., k] + off[k]
            ok = ok & (ik >= 0) & (ik < dims[k])
            w = w * (fr[..., k] if off[k] else (1 - fr[..., k]))
            idx.append(ik.clamp(0, dims[k] - 1))
        lin = (idx[0] * Hh + idx[1]) * Ww + idx[2] + base
        w = (w * ok.to(w.dtype)).to(f.dtype)
        out = out + rows.index_select(0, lin.reshape(-1)).view(B, M, C) * w[..., None]
        cov = cov + w[..., None]
    return (out.permute(0, 2, 1).reshape(B, C, Dd, Hh, Ww), cov.permute(0, 2, 1).reshape(B, 1, Dd, Hh, Ww))


GATHERS = {"elem": trilinear_gather, "rows": trilinear_gather_rows, "input": None}  # input: aligned by the data loader


class TemporalRadarLatentDenoiser(RadarLatentDenoiser):
    """RadarLatentDenoiser whose encode_radar takes a dict {radar [B,K,2,R,E,A], coords [B,K,16,16,64,3],
    valid [B,K]} (frame 0 = current). Single-frame behaviour is recovered when every past frame is invalid."""

    def __init__(self, width=32, mode="diffusion", K=3, gather="elem", **kw):
        super().__init__(width=width, mode=mode, **kw)
        self.K = K
        self.gather = GATHERS[gather]  # elem: 2026-11-18 run; rows: same values, TPU-friendly; input: loader-aligned
        self.frame_logits = nn.Parameter(torch.zeros(K))  # learned per-frame-offset fusion weights

    def encode_radar(self, inp):
        r, valid = inp["radar"], inp["valid"]
        coords = inp.get("coords")
        B, K = r.shape[:2]
        f = self.encoder.encode3d(r.reshape(B * K, *r.shape[2:]))
        f = f.reshape(B, K, *f.shape[1:])
        num = 0.0
        den = 0.0
        wts = torch.exp(self.frame_logits - self.frame_logits.max())
        for k in range(K):
            if k == 0:
                fk, cov = f[:, 0], torch.ones_like(f[:, 0, :1])
            elif self.gather is None:  # input-space alignment: the past cube was already warped; coverage precomputed
                fk, cov = f[:, k], inp["cov"][:, k].to(f.dtype)
            else:
                fk, cov = self.gather(f[:, k], coords[:, k])
            m = wts[k] * cov * valid[:, k].view(B, 1, 1, 1, 1).to(f.dtype)
            num = num + m * fk
            den = den + m
        fused = num / den  # den >= wts[0] > 0 (current frame always valid)
        return self.encoder.collapse_and_pyramid(fused)

    def config_dict(self):
        d = super().config_dict()
        d["temporal_K"] = self.K
        return d


class TemporalRadarLidarLatentData(RadarLidarLatentData):
    """Same items as RadarLidarLatentData but `radar` is a dict for TemporalRadarLatentDenoiser.
    Past frame k (k = 1..K-1) is sample index i-k of the same sequence; it is VALID only if it exists, is not in a
    duplicated radar block, both poses are valid, and 0 < t_cur - t_past <= k * MAX_DT_PER_STEP. Invalid past frames
    carry the current radar (any content; masked out) and identity coordinates.
    mode: 'aligned' (default) | 'noalign' (identity coords) | 'repeat' (past := current, identity) | 'single'
    (all past invalid). frame_dropout: probability of marking a valid past frame invalid (training only)."""

    def __init__(self, root, mask_root, split, cache_root=None, K=3, mode="aligned", frame_dropout=0.0,
                 allow_test=False, subset=None, warp_space="feature"):
        super().__init__(root, mask_root, split, cache_root, allow_test, subset)
        assert warp_space in ("feature", "input")
        self.warp_space = warp_space
        self.cov1 = torch.ones(1, *FEAT)
        if split == "test" and not allow_test:
            raise PermissionError("test split locked")
        self.K, self.mode, self.p_drop = K, mode, frame_dropout
        self.dups = duplicate_ids(root)
        self.poses = {}
        self.ident = identity_coords()

    def _pose(self, seq):
        if seq not in self.poses:
            z = np.load(Path(self.root) / seq / "radar_poses.npz")
            self.poses[seq] = (z["world_from_radar"], z["pose_interpolation_valid"].astype(bool),
                               z["radar_timestamps_s"])
        return self.poses[seq]

    def past_info(self, seq, fid):
        """[(k, past_fid or None, past_from_cur 4x4 or None, reason)] for k = 1..K-1."""
        T, ok, ts = self._pose(seq)
        i = int(fid)
        out = []
        for k in range(1, self.K):
            j = i - k
            if j < 0:
                out.append((k, None, None, "sequence_start"))
            elif f"{seq}/{j:06d}" in self.dups:
                out.append((k, None, None, "duplicate_block"))
            elif not (ok[i] and ok[j]):
                out.append((k, None, None, "invalid_pose"))
            elif not (0 < ts[i] - ts[j] <= k * MAX_DT_PER_STEP):
                out.append((k, None, None, "time_gap"))
            else:
                out.append((k, f"{j:06d}", np.linalg.inv(T[j]) @ T[i], "ok"))
        return out

    def __getitem__(self, i):
        radar, lat, gr, go, va, idx = super().__getitem__(i)
        seq, fid = self.frames[i]
        rs, cs, vs = [radar], [self.ident], [1.0]
        for k, pfid, rel, _ in self.past_info(seq, fid):
            valid = pfid is not None and self.mode != "single"
            if valid and self.p_drop > 0 and float(torch.rand(())) < self.p_drop:
                valid = False
            if valid and self.mode == "repeat":
                rs.append(radar), cs.append(self.ident), vs.append(1.0)
            elif valid:
                z = np.load(Path(self.root) / seq / "range_image_pairs" / f"{pfid}.npz")
                from .data import radar_tensor
                rs.append(radar_tensor(z))
                cs.append(self.ident if self.mode == "noalign" else warp_coords(rel))
                vs.append(1.0)
            else:
                rs.append(radar), cs.append(self.ident), vs.append(0.0)
        if self.warp_space == "input":  # align past cubes here (CPU) and pass feature-level coverage instead of coords
            rs2, cov = [radar], [self.cov1]
            for r, c, v, (_, _, rel, _) in zip(rs[1:], cs[1:], vs[1:], self.past_info(seq, fid)):
                if v and c is not self.ident:
                    rs2.append(warp_cube(r, rel)), cov.append(feature_coverage(rel))
                else:
                    rs2.append(r), cov.append(self.cov1)
            return ({"radar": torch.stack(rs2), "cov": torch.stack(cov), "valid": torch.tensor(vs, dtype=torch.float32)},
                    lat, gr, go, va, idx)
        inp = {"radar": torch.stack(rs), "coords": torch.from_numpy(np.stack(cs)),
               "valid": torch.tensor(vs, dtype=torch.float32)}
        return inp, lat, gr, go, va, idx


def write_temporal_manifest(ds, path):
    """Validity statistics of past frames for a dataset (no radar loaded)."""
    from collections import Counter
    c = Counter()
    for seq, fid in ds.frames:
        for k, _, _, reason in ds.past_info(seq, fid):
            c[f"k{k}:{reason}"] += 1
    Path(path).write_text(json.dumps({"frames": len(ds.frames), "K": ds.K, "counts": dict(c)}, indent=1))
    return dict(c)
