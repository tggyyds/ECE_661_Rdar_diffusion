"""Gate-A diagnostic: AE-oracle per-frame metrics on a fixed validation subset (CPU; diagnostic, not full eval).

The full-validation G2 numbers come from the TPU run (final_metrics.json). This adds the Chamfer family,
the UPF breakdown (HOLE / FAR-rejected / no-return) and band/range diagnostics, with and without the static band.
  python scripts/ae_oracle_diag.py --ae runs/j2_ae_v1_s0/ae_v1_frozen.pt --out results/ae_oracle/j2_ae_v1_s0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm.data import fill_holes, frame_list  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.metrics import RANGE_MAX_M, elevation_bands, frame_metrics  # noqa: E402
from radar_ldm.obs_mask_io import ObsMaskStore  # noqa: E402

DATA = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MASKS = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_seq", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    ae = LidarAutoencoder.load(a.ae).eval()
    store = ObsMaskStore(MASKS)
    band = store.static_band_any
    bands = elevation_bands(band)
    frames = frame_list(DATA, "validation")
    rng = np.random.default_rng(0)
    by = {}
    for s, f in frames:
        by.setdefault(s, []).append(f)
    pick = [(s, f) for s in sorted(by) for f in sorted(rng.choice(by[s], min(a.per_seq, len(by[s])), replace=False))]
    rows = []
    for s, f in pick:
        z = np.load(DATA / s / "range_image_pairs" / f"{f}.npz")
        gr = z["lidar"][0].astype(np.float32)
        go = z["lidar_mask"][0].astype(bool)
        lab = store.label(s, f)
        free, hole = lab == 2, store.hole(s, f)
        idx, _, _ = store._seq(s)
        far = np.unpackbits(np.load(MASKS / f"{s}.npz")["far_bits"][idx[f]])[: 128 * 512].reshape(128, 512).astype(bool)
        r_in, o_in = fill_holes(gr, go, hole)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None]  # noqa: E731
        with torch.no_grad():
            lo, rg = ae(t(r_in), t(o_in))[:2]
        prob = torch.sigmoid(lo)[0, 0].numpy()
        rng_m = rg[0, 0].numpy() * RANGE_MAX_M
        m = frame_metrics(prob, rng_m, go, gr * RANGE_MAX_M, free, hole, far, band, 0.5, bands)
        rows.append({"sequence": s, "frame": f, **m})
    keys = sorted({k for r in rows for k in r})
    with open(out / "per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    num = [k for k in keys if k not in ("sequence", "frame")]
    summ = {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in num}
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("OR_IoU_tp", "OR_IoU_fp", "OR_IoU_fn"))
    summ["OR_IoU_micro"] = tp / max(1, tp + fp + fn)
    summ["frames"] = len(rows)
    summ["subset_rule"] = f"validation, {a.per_seq} frames/sequence, numpy default_rng(0), duplicates excluded"
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summ.items()
                      if not k.startswith(("rbin", "eband"))}, indent=1))


if __name__ == "__main__":
    main()
