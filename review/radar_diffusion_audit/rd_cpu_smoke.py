"""Radar-Diffusion feasibility smoke test (CPU only, original repo untouched; adapter imports it read-only).

Checks:
  1. model construction from the released launch-script arguments; parameter count; MACs (FlopCounterMode)
  2. strict loading of both released checkpoints
  3. attention-head configuration: inference script uses --num_heads 4 (num_head_channels=-1) while the training
     scripts use --num_head_channels 64. Same weight shapes, different computation -> compare outputs
  4. one-step consistency inference on a few frames of a sequence that is in Radar-Diffusion's TEST list and in
     OUR VALIDATION split (never our test split), scored with the repo's own metric definitions
     (scripts/evaluate.py: CD = sum of directional means, F-score @ 0.1 m, empty frames skipped but counted).
     This is a pipeline sanity check, not a baseline result.

Run with the radardiff env:  ~/miniforge3/envs/radardiff/bin/python rd_cpu_smoke.py --frames 24
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch as th
import torchvision.transforms as transforms
from scipy.spatial import cKDTree
from torch.utils.flop_counter import FlopCounterMode

RD = Path.home() / "Radar-Diffusion/diffusion_consistency_radar"
sys.path.insert(0, str(RD))
from cm.karras_diffusion import karras_sample  # noqa: E402
from cm.radarloader_coloradar_benchmark import load_data_coloradar  # noqa: E402
from cm.random_util import get_generator  # noqa: E402
from cm.script_util_cond import create_model_and_diffusion, model_and_diffusion_defaults  # noqa: E402

DATA = Path.home() / "datasets/zjufast/coloradar_radar_diffusion_processed"
OUT = Path(__file__).resolve().parent / "out"
MAX_RANGE = 16.0


def build(head_mode, training_mode):
    a = model_and_diffusion_defaults()
    # values from launch/inference_cd.sh (CD) / inference_edm.sh (EDM)
    a.update(dict(attention_resolutions="32,16,8", class_cond=False, image_size=128, num_channels=64,
                  num_res_blocks=3, resblock_updown=True, use_fp16=False, use_scale_shift_norm=True,
                  in_ch=2, out_ch=1, dropout=0.0 if training_mode == "cd" else 0.1,
                  weight_schedule="uniform" if training_mode == "cd" else "karras",
                  sigma_min=0.002, sigma_max=80.0))
    if head_mode == "inference_script":
        a.update(num_heads=4, num_head_channels=-1)
    else:  # training scripts
        a.update(num_heads=4, num_head_channels=64)
    keys = model_and_diffusion_defaults().keys()
    return create_model_and_diffusion(**{k: a[k] for k in keys}, distillation=(training_mode == "cd"))


def polar_to_pcl(img_u8):
    """Verbatim logic of scripts/image_sample_radar.py::polar_image_to_pcl (vectorised)."""
    width, height = img_u8.shape
    col, row = np.nonzero(img_u8 > 64)  # img[column(range), row(angle)]
    dist = (width - col) / width * MAX_RANGE
    ang = ((height - row) - height / 2) / (height / 2) * (math.pi / 2)
    return np.stack((dist * np.cos(ang), dist * np.sin(ang), np.zeros_like(dist)), 1)


def rd_metrics(gt, pred, thr=0.1):
    if len(gt) == 0 or len(pred) == 0:
        return None
    d_pg = cKDTree(gt).query(pred)[0]
    d_gp = cKDTree(pred).query(gt)[0]
    p = np.mean(d_pg <= thr)
    r = np.mean(d_gp <= thr)
    return {"cd_sum": float(d_gp.mean() + d_pg.mean()), "cd_mean": float(0.5 * (d_gp.mean() + d_pg.mean())),
            "hd": float(max(d_gp.max(), d_pg.max())), "f01": float(2 * p * r / (p + r)) if p + r > 0 else 0.0,
            "n_gt": int(len(gt)), "n_pred": int(len(pred))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--sequence", default="2_24_2021_aspen_run5")  # RD test list ∩ OUR validation
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    th.manual_seed(0)
    res = {"sequence_used": args.sequence, "note": "sanity check only; not a baseline result"}

    for mode, ck in (("cd", "consistency_distillation_140K_Step.pt"), ("edm", "edm_280K_Step.pt")):
        sd = th.load(RD / "checkpoint" / ck, map_location="cpu")
        model, diffusion = build("inference_script", mode)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        res[f"{mode}_load"] = {"missing": len(missing), "unexpected": len(unexpected),
                               "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                               "checkpoint_tensors": len(sd), "checkpoint_MB": (RD / "checkpoint" / ck).stat().st_size / 1e6}
    model, _ = build("inference_script", "cd")
    x = th.randn(1, 1, 128, 128)
    y = th.rand(1, 1, 128, 128)
    with FlopCounterMode(display=False) as fc, th.no_grad():
        model(x, th.tensor([1.0]), y=y)
    res["gmac_per_network_eval_b1"] = fc.get_total_flops() / 2e9

    # head-configuration comparison on real frames
    sd = th.load(RD / "checkpoint/consistency_distillation_140K_Step.pt", map_location="cpu")
    models = {}
    for hm in ("inference_script", "training_script"):
        mdl, diff = build(hm, "cd")
        mdl.load_state_dict(sd, strict=True)
        mdl.eval()
        models[hm] = (mdl, diff)
    radar, lidar, names = load_data_coloradar(str(DATA / args.sequence / "range_azimuth_heatmap") + "/",
                                              str(DATA / args.sequence / "lidar_pcl_bev_polar_img") + "/", args.sequence)
    tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
    idx = np.linspace(0, len(radar) - 1, args.frames).astype(int)
    rows = {hm: [] for hm in models}
    max_abs_diff = 0.0
    t_cpu = []
    for k in idx:
        b = tf(radar[k])[None]
        m = tf(lidar[k])[None]
        gt = polar_to_pcl((m[0, 0] * 255).clamp(0, 255).to(th.uint8).numpy())
        outs = {}
        for hm, (mdl, diff) in models.items():
            g = th.Generator().manual_seed(int(k))
            noise = th.randn(1, 1, 128, 128, generator=g)

            class Gen:  # fixed noise per frame, identical for both head modes
                def randn(self, *s, **kw):
                    return noise.clone()
            t0 = time.time()
            with th.no_grad():
                s = karras_sample(diff, mdl, (1, 1, 128, 128), steps=40, model_kwargs={"y": b}, device="cpu",
                                  clip_denoised=True, sampler="onestep", sigma_min=0.002, sigma_max=80.0, generator=Gen())
            t_cpu.append(time.time() - t0)
            outs[hm] = s
            pred = polar_to_pcl((s[0, 0] * 255).clamp(0, 255).to(th.uint8).numpy())
            rows[hm].append(rd_metrics(gt, pred))
        max_abs_diff = max(max_abs_diff, float((outs["inference_script"] - outs["training_script"]).abs().max()))
    res["head_config_max_abs_output_diff"] = max_abs_diff
    res["cpu_seconds_per_onestep_sample_b1_median"] = float(np.median(t_cpu))
    for hm, rr in rows.items():
        valid = [r for r in rr if r is not None]
        res[f"metrics_{hm}"] = {"frames": len(rr), "empty_skipped": len(rr) - len(valid),
                                **{k: float(np.mean([r[k] for r in valid])) for k in ("cd_sum", "cd_mean", "hd", "f01", "n_gt", "n_pred")}}
    (OUT / "rd_cpu_smoke.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
