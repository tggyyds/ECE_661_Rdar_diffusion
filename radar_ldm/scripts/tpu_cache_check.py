"""J4 pilot: TPU online AE-v1 encoding vs the CPU-built latent cache on 64 validation frames (fixed list)."""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm.data import RadarLidarLatentData  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402

data, masks, cache, ae_path, out = sys.argv[1:6]
import torch_xla.core.xla_model as xm  # noqa: E402
dev = xm.xla_device()
ae = LidarAutoencoder.load(ae_path).eval().to(dev)
on, ca = RadarLidarLatentData(data, masks, "validation", None, subset=64), RadarLidarLatentData(data, masks, "validation", cache, subset=64)
diffs, mags = [], []
for (b_on, b_ca) in zip(DataLoader(on, batch_size=32), DataLoader(ca, batch_size=32)):
    x = b_on[1].to(dev)
    with torch.no_grad():
        z = ae.encode(x[:, :1], x[:, 1:]).cpu()
    diffs.append(float((z - b_ca[1]).abs().max()))
    mags.append(float(b_ca[1].abs().mean()))
res = {"frames": len(on), "max_abs_diff_tpu_online_vs_cpu_cache": max(diffs), "mean_abs_latent": sum(mags) / len(mags)}
Path(out).write_text(json.dumps(res, indent=2))
print("CACHE_CHECK", json.dumps(res))
