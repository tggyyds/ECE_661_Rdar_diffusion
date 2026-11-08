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


def radar_tensor(npz, elev_collapse=False):
    """[2,128(R),32(E),128(A)] float16: (power, power*Doppler). elev_collapse: mean over elevation, broadcast back
    (E-ELEVCOLLAPSE control; same shape)."""
    p = npz["radar_power"].astype(np.float32)
    d = npz["radar_doppler"].astype(np.float32)
    r = np.stack((p, p * d))
    if elev_collapse:
        r = np.broadcast_to(r.mean(axis=2, keepdims=True), r.shape)
    return torch.from_numpy(np.ascontiguousarray(r, dtype=np.float16))


class RadarLidarData(LidarAEData):
    """Returns radar [2,128,32,128] fp16, ae_inp_range, ae_inp_occ (hole-filled, for the frozen AE target),
    gt_range, gt_occ, valid ([1,128,512] float32). Radar is the only model input."""

    def __init__(self, root, mask_root, split, allow_test=False, subset=None, elev_collapse=False):
        super().__init__(root, mask_root, split, allow_test, subset)
        self.elev_collapse = elev_collapse

    def __getitem__(self, i):
        seq, fid = self.frames[i]
        z = np.load(self.root / seq / "range_image_pairs" / f"{fid}.npz")
        return (radar_tensor(z, self.elev_collapse),) + super().__getitem__(i)


class LatentCache:
    """Reader for latent_cache_ae_v1 (raw AE-v1 latents of the hole-filled GT; see scripts/build_latent_cache.py)."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.load(open(self.root / "latent_cache_manifest.json"))
        self._seq = {}

    def get(self, seq, fid):
        if seq not in self._seq:
            z = np.load(self.root / f"{seq}.npz")
            self._seq[seq] = ({str(f): i for i, f in enumerate(z["frame_ids"])}, z["z"])
        idx, arr = self._seq[seq]
        return arr[idx[str(fid)]]


class RadarLidarLatentData(LidarAEData):
    """Returns radar fp16, z_raw [4,16,64] (cached AE-v1 latent or None->online), gt_range, gt_occ, valid, index.
    When cache_root is None it returns the hole-filled AE inputs instead of z (online encoding)."""

    def __init__(self, root, mask_root, split, cache_root=None, allow_test=False, subset=None, elev_collapse=False):
        super().__init__(root, mask_root, split, allow_test, subset)
        self.cache_root, self.cache, self.elev_collapse = cache_root, None, elev_collapse

    def __getitem__(self, i):
        seq, fid = self.frames[i]
        z = np.load(self.root / seq / "range_image_pairs" / f"{fid}.npz")
        radar = radar_tensor(z, self.elev_collapse)
        r_in, o_in, gr, go, va = super().__getitem__(i)
        if self.cache_root:
            if self.cache is None:
                self.cache = LatentCache(self.cache_root)
            lat = torch.from_numpy(np.ascontiguousarray(self.cache.get(seq, fid), dtype=np.float32))
            return radar, lat, gr, go, va, torch.tensor(i)
        return radar, torch.cat([r_in, o_in], 0), gr, go, va, torch.tensor(i)
