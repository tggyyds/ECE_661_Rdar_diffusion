"""SD2-Radar-Large inference-correctness check: device output vs a CPU reference on fixed validation frames.

  CPU (local, once):  python sd2_parity_check.py --make_ref --device cpu ... --out ref.npz
  TPU (session):      python sd2_parity_check.py --ref ref.npz --device xla ... --out parity.json
Reports max/mean |Δ| of occupancy probability and range, and binary-mask agreement at tau 0.5 over the full image.
TPU uses reduced-precision matmul defaults, so exact equality is not expected; mask agreement is the meaningful check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--frames", required=True, help="comma list seq/frame")
    ap.add_argument("--sd2_dir", required=True)
    ap.add_argument("--lotus_repo", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--device", default="xla")
    ap.add_argument("--make_ref", action="store_true")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.device == "xla":
        import torch_xla.core.xla_model as xm
        dev, sync = xm.xla_device(), xm.mark_step
    else:
        dev, sync = torch.device("cpu"), (lambda: None)
    from radar_ldm.sd2_radar_large import SD2RadarLarge
    m = SD2RadarLarge(a.sd2_dir, a.lotus_repo, a.prompt, device=dev)
    frames = a.frames.split(",")
    pw, dp = [], []
    for f in frames:
        s, i = f.split("/")
        z = np.load(Path(a.data) / s / "range_image_pairs" / f"{i}.npz")
        pw.append(z["radar_power"].astype(np.float32))
        dp.append(z["radar_doppler"].astype(np.float32))
    with torch.no_grad():
        prob, rng = m.predict(torch.from_numpy(np.stack(pw)), torch.from_numpy(np.stack(dp)))
        sync()
    prob, rng = prob.cpu().numpy()[:, 0], rng.cpu().numpy()[:, 0]
    if a.make_ref:
        np.savez_compressed(a.out, frames=np.array(frames), prob=prob, range=rng)
        print("REF", a.out, prob.shape)
        return
    ref = np.load(a.ref)
    assert list(ref["frames"]) == frames, "frame list mismatch"
    agree = ((prob >= 0.5) == (ref["prob"] >= 0.5)).mean()
    res = {"frames": frames, "max_abs_dprob": float(np.abs(prob - ref["prob"]).max()),
           "mean_abs_dprob": float(np.abs(prob - ref["prob"]).mean()),
           "max_abs_drange_norm": float(np.abs(rng - ref["range"]).max()),
           "mean_abs_drange_norm": float(np.abs(rng - ref["range"]).mean()),
           "mask_agreement_tau0.5_full_image": float(agree), "device": a.device}
    res["pass"] = res["mask_agreement_tau0.5_full_image"] >= 0.995 and res["mean_abs_drange_norm"] < 5e-3
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("PARITY", json.dumps(res))


if __name__ == "__main__":
    main()
