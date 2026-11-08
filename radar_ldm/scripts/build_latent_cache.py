"""Frozen AE-v1 latent cache (approved at Gate A; deterministic CPU preprocessing).

For every train/validation frame (duplicates excluded): z = AE-v1.encode(fill_holes(GT)) in fp32, stored RAW
(not standardised); standardisation uses the AE-v1 latent_stats recorded in the manifest and is applied by the
training script exactly as for online encoding. Test frames are never cached before TEST_LOCK.

Output: <out>/<sequence>.npz {frame_ids, split, z [N,4,16,64] float32}; <out>/latent_cache_manifest.json
  python scripts/build_latent_cache.py --ae results/runs/j2_ae_v1_s0/ae_v1_frozen.pt --out ~/datasets/zjufast/latent_cache_ae_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm.data import fill_holes, frame_list  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.obs_mask_io import ObsMaskStore  # noqa: E402

DATA = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MASKS = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
CODE_FILES = ["radar_ldm/data.py", "radar_ldm/lidar_ae.py", "radar_ldm/obs_mask_io.py", "scripts/build_latent_cache.py"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def encode_sequence(job):
    seq, frames, split, ae_path, out = job
    torch.set_num_threads(2)
    ae = LidarAutoencoder.load(ae_path).eval()
    store = ObsMaskStore(MASKS)
    zs = []
    for f in frames:
        z = np.load(DATA / seq / "range_image_pairs" / f"{f}.npz")
        gr, go = z["lidar"][0].astype(np.float32), z["lidar_mask"][0].astype(bool)
        r_in, o_in = fill_holes(gr, go, store.hole(seq, f))
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None]  # noqa: E731
        with torch.no_grad():
            zs.append(ae.encode(t(r_in), t(o_in))[0].numpy())
    np.savez_compressed(Path(out) / f"{seq}.npz", frame_ids=np.array(frames), split=split, z=np.stack(zs).astype(np.float32))
    return seq, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = []
    for split in ("train", "validation"):
        by = {}
        for s, f in frame_list(DATA, split):
            by.setdefault(s, []).append(f)
        jobs += [(s, fr, split, a.ae, str(out)) for s, fr in sorted(by.items())]
    with ProcessPoolExecutor(a.workers) as ex:
        done = list(ex.map(encode_sequence, jobs))
    root = Path(__file__).resolve().parents[1]
    payload = torch.load(a.ae, map_location="cpu", weights_only=False)
    man = {"version": "latent_cache_ae_v1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "runtime_s": round(time.time() - t0, 1), "ae_path": a.ae, "ae_sha256": sha256(a.ae),
           "latent_stats": payload["latent_stats"], "stored": "raw AE latents (NOT standardised), float32, [4,16,64]",
           "preprocessing": "fill_holes(GT range, GT occupancy, obsmask_v1 HOLE) -> AE.encode (fp32, CPU)",
           "obsmask_manifest_sha256": sha256(MASKS / "obs_mask_manifest.json"),
           "dataset_manifest_sha256": sha256(DATA / "manifest.json"), "splits_sha256": sha256(DATA / "splits.json"),
           "code_sha256": {c: sha256(root / c) for c in CODE_FILES},
           "splits": ["train", "validation"], "frames": int(sum(n for _, n in done)), "sequences": len(done),
           "invalidate_if": "any of ae_sha256 / obsmask / dataset manifest / code_sha256 changes"}
    (out / "latent_cache_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: v for k, v in man.items() if k not in ("code_sha256", "latent_stats")}, indent=1))


if __name__ == "__main__":
    main()
