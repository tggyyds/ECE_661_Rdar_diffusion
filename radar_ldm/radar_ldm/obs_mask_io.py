"""Reader for obsmask_v1 sidecars (shared by training, evaluation and the J0 probe).

    masks = ObsMaskStore(root)                       # root = dir with <sequence>.npz + static_fov.npz
    label = masks.label(sequence, frame_id)          # uint8 [128,512]: 0 UNKNOWN, 1 OCCUPIED, 2 FREE
    valid = label > 0                                # supervision/evaluation domain V = OCCUPIED ∪ FREE
    band  = masks.static_band_any                    # bool [128,512] calibration-only FoV (allowed at inference)

The per-frame label is ground-truth-derived: it may weight losses and select evaluation pixels, but it must never
be passed to a model as input. Only `static_band_any` (calibration-derived, frame-independent) may be used at inference.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

H, W = 128, 512
UNKNOWN, OCCUPIED, FREE = 0, 1, 2


class ObsMaskStore:
    def __init__(self, root):
        self.root = Path(root).expanduser()
        s = np.load(self.root / "static_fov.npz")
        self.static_band_any = s["band_any"].astype(bool)
        self.static_band_far = s["band_far"].astype(bool)

    @lru_cache(maxsize=64)
    def _seq(self, sequence):
        z = np.load(self.root / f"{sequence}.npz")
        ids = z["frame_ids"]
        return {str(f): i for i, f in enumerate(ids)}, z["occ_bits"], z["free_bits"]

    @lru_cache(maxsize=64)
    def _holes(self, sequence):
        return np.load(self.root / f"{sequence}.npz")["hole_bits"]

    def hole(self, sequence, frame_id):
        """Diagnostic HOLE plane (sampling gaps; a subset of UNKNOWN). GT-side only."""
        index, _, _ = self._seq(sequence)
        return np.unpackbits(self._holes(sequence)[index[str(frame_id)]])[: H * W].reshape(H, W).astype(bool)

    def label(self, sequence, frame_id):
        index, occ_bits, free_bits = self._seq(sequence)
        i = index[str(frame_id)]
        occ = np.unpackbits(occ_bits[i])[: H * W].reshape(H, W).astype(bool)
        free = np.unpackbits(free_bits[i])[: H * W].reshape(H, W).astype(bool)
        lab = np.zeros((H, W), np.uint8)
        lab[free] = FREE
        lab[occ] = OCCUPIED
        return lab
