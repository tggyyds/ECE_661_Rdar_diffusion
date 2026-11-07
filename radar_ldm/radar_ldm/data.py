"""ColoRadar cascade range-image data with obsmask_v1 labels.

Splits: splits.json (unchanged). Duplicate radar blocks are excluded inclusively (same rule as the prior project).
Test frames are refused unless allow_test=True (only after TEST_LOCK).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .obs_mask_io import ObsMaskStore

H, W = 128, 512


def duplicate_ids(root):
    doc = json.load(open(Path(root) / "duplicate_radar_report.json"))
    out = set()
    for b in doc.get("blocks") or doc.get("duplicate_blocks"):
        for f in range(int(b["first_frame"]), int(b["last_frame"]) + 1):
            out.add(f"{b['sequence']}/{f:06d}")
    return out


def frame_list(root, split, allow_test=False):
    if split == "test" and not allow_test:
        raise PermissionError("test split is locked until TEST_LOCK.json exists (MASTER_PLAN §5)")
    root = Path(root)
    seqs = json.load(open(root / "splits.json"))["sequences"][split]
    dup = duplicate_ids(root)
    out = []
    for s in sorted(seqs):
        for p in sorted((root / s / "range_image_pairs").glob("*.npz")):
            if f"{s}/{p.stem}" not in dup:
                out.append((s, p.stem))
    return out


def fill_holes(rng, occ, hole):
    """GT-side AE input only (DATA_PROTOCOL §7): HOLE pixels with >= 1 occupied 8-neighbour get the mean
    neighbour range. Deterministic. Never used as a loss target and never a model input at inference."""
    s = np.zeros_like(rng)
    c = np.zeros_like(rng)
    occ_f = occ.astype(np.float32)
    for dh in (-1, 0, 1):
        for dw in (-1, 0, 1):
            if dh or dw:
                s += np.roll(np.roll(rng * occ_f, dh, 0), dw, 1)
                c += np.roll(np.roll(occ_f, dh, 0), dw, 1)
    fill = hole & (c > 0)
    r2, o2 = rng.copy(), occ.copy()
    r2[fill] = s[fill] / c[fill]
    o2[fill] = True
    return r2, o2


class LidarAEData(Dataset):
    """Returns inp_range, inp_occ (hole-filled), gt_range, gt_occ, valid — each float32 [1,128,512]."""

    def __init__(self, root, mask_root, split, allow_test=False, subset=None):
        self.root, self.mask_root = Path(root), Path(mask_root)
        self.frames = frame_list(root, split, allow_test)
        if subset:
            self.frames = self.frames[:: max(1, len(self.frames) // subset)][:subset]
        self.store = None

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        if self.store is None:  # lazily, once per DataLoader worker
            self.store = ObsMaskStore(self.mask_root)
        seq, fid = self.frames[i]
        z = np.load(self.root / seq / "range_image_pairs" / f"{fid}.npz")
        rng = z["lidar"][0].astype(np.float32)
        occ = z["lidar_mask"][0].astype(bool)
        label = self.store.label(seq, fid)
        if not np.array_equal(label == 1, occ):
            raise ValueError(f"obsmask OCCUPIED != lidar_mask at {seq}/{fid}")
        valid = label > 0
        r_in, o_in = fill_holes(rng, occ, self.store.hole(seq, fid))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None]  # noqa: E731
        return t(r_in), t(o_in), t(rng), t(occ), t(valid)
