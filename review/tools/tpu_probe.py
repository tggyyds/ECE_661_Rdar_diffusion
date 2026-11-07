"""J0 TPU v6e-1 feasibility probe, v2 (run ON the TPU VM; target < 75 min wall).

Measures, without training any real model:
  host/env + software versions · op support · compile/recompile counts ·
  host data-loading throughput (local disk and bucket mount) ·
  FULL training step (data loading + fwd + bwd + all geometry losses + AdamW + EMA + sync)
  for Tiny-S (w32) and Tiny-L (w128) · peak device memory · checkpoint save/resume ·
  batch-1 sampler latency (per-step loop, as the real sampler runs) · optional SD2 U-Net latency.

Models are randomly initialised (timing does not depend on weights). Results are appended to
--out after every section so a timeout never loses completed measurements.

    python tpu_probe.py --out /mnt/group/probe/j0.json --npz_dir ~/probe_data \
        --bucket_dir /mnt/group/probe_data --ckpt_dir /mnt/group/probe [--sd2_config DIR]
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
from arch_profile import LidarAutoencoder, RadarEncoder, TinyUNet  # noqa: E402
from probe_losses import geometry_losses, spherical_rays, total_loss  # noqa: E402

RESULT: dict = {"probe_version": 2, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
ARGS = None
AUTOCAST = os.environ.get("PROBE_AUTOCAST", "xla")  # "cpu" only for the local smoke test


def save():
    Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ARGS.out).write_text(json.dumps(RESULT, indent=2, default=str))


def section(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            print(f"== [{name}] start {time.strftime('%H:%M:%S')}", flush=True)
            try:
                RESULT[name] = {"ok": True, **(fn(*a, **k) or {})}
            except Exception as e:  # record and continue
                RESULT[name] = {"ok": False, "error": repr(e)[:500], "trace": traceback.format_exc()[-2500:]}
            RESULT[name]["wall_s"] = round(time.time() - t0, 1)
            print(f"== [{name}] ok={RESULT[name]['ok']} {RESULT[name]['wall_s']}s", flush=True)
            save()
        return run
    return deco


# ---------------------------------------------------------------------------------------- data
class NpzPairs(Dataset):
    """Returns radar [2,128,32,128] fp16, lidar range [1,128,512], lidar_mask [1,128,512], valid [1,128,512].

    valid = obsmask_v1 label > 0 (OCCUPIED or verified FREE); all-ones if no mask_dir is given.
    valid is a training/evaluation label only - never a model input.
    """
    def __init__(self, files, mask_dir=None):
        self.files = files
        self.mask_dir = mask_dir
        self.store = None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        p = z["radar_power"].astype(np.float32)
        d = z["radar_doppler"].astype(np.float32)
        radar = np.stack((p, p * d)).astype(np.float16)  # 2,128,32,128
        lidar_mask = z["lidar_mask"].astype(np.float32)
        if self.mask_dir:
            if self.store is None:  # lazily per worker process
                from obs_mask_io import ObsMaskStore
                self.store = ObsMaskStore(self.mask_dir)
            path = Path(self.files[i])
            label = self.store.label(path.parts[-3], path.stem)  # <seq>/range_image_pairs/<id>.npz
            valid = (label > 0).astype(np.float32)[None]
            if not np.array_equal(label[None] == 1, lidar_mask > 0):
                raise ValueError(f"obs mask OCCUPIED != lidar_mask for {path}")
        else:
            valid = np.ones_like(lidar_mask)
        return (torch.from_numpy(radar), torch.from_numpy(z["lidar"].astype(np.float32)),
                torch.from_numpy(lidar_mask), torch.from_numpy(valid))


def npz_files(root):
    return sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "*.npz"), recursive=True))


def make_loader(files, bs, workers, ctx=None):
    return DataLoader(NpzPairs(files, ARGS.mask_dir), batch_size=bs, shuffle=True, drop_last=True, num_workers=workers,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
                      multiprocessing_context=ctx if workers > 0 else None)


# ---------------------------------------------------------------------------------------- xla
def xla():
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    return xm, met


def sync(xm):
    xm.mark_step()
    xm.wait_device_ops()


def compiles(met):
    d = met.metric_data("CompileTime")
    return d[0] if d else 0


def mem(xm, dev):
    try:
        return {k: (int(v) if isinstance(v, (int, float)) else str(v)) for k, v in dict(xm.get_memory_info(dev)).items()}
    except Exception as e:
        return {"error": repr(e)[:200]}


# ---------------------------------------------------------------------------------------- sections
@section("host")
def host():
    du = shutil.disk_usage("/")
    run = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout  # noqa: E731
    return {"python": sys.version, "platform": platform.platform(), "nproc": os.cpu_count(),
            "disk_root_total_GB": round(du.total / 1e9, 1), "disk_root_free_GB": round(du.free / 1e9, 1),
            "free_g": run("free -g"), "df": run("df -h"), "lscpu_model": run("lscpu | grep 'Model name'"),
            "pip": [l for l in run(f"{sys.executable} -m pip list 2>/dev/null").splitlines()
                    if any(k in l.lower() for k in ("torch", "jax", "flax", "libtpu", "diffusers", "numpy", "scipy"))],
            "env_tpu": {k: v for k, v in os.environ.items() if "TPU" in k or "XLA" in k or "PJRT" in k}}


@section("jax")
def jax_check():
    import jax
    return {"version": jax.__version__, "devices": [str(d) for d in jax.devices()]}


@section("torch_xla")
def torch_xla_check():
    import torch_xla
    xm, _ = xla()
    dev = xm.xla_device()
    out = {"torch": torch.__version__, "torch_xla": torch_xla.__version__, "device": str(dev)}
    try:
        out["device_kind"] = str(xm.xla_device_hw(dev))
    except Exception:
        pass
    out["memory_at_start"] = mem(xm, dev)
    return out


@section("ops")
def ops():
    from torch.nn import functional as F
    xm, met = xla()
    dev = xm.xla_device()
    res = {}

    def trial(name, fn, repeat=2):
        try:
            counts = []
            for _ in range(repeat):  # second call must not recompile
                c0 = compiles(met)
                fn()
                sync(xm)
                counts.append(compiles(met) - c0)
            res[name] = {"ok": True, "compiles_first": counts[0], "compiles_repeat": counts[1:]}
        except Exception as e:
            res[name] = {"ok": False, "error": repr(e)[:300]}

    def conv3d():
        x = torch.randn(4, 2, 128, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(16, 2, 3, 3, 3, device=dev, dtype=torch.bfloat16, requires_grad=True)
        F.conv3d(x, w, stride=2, padding=1).float().square().mean().backward()
    trial("conv3d_fwd_bwd_bf16", conv3d)
    trial("conv3d_range_collapse_k16", lambda: F.conv3d(torch.randn(4, 64, 16, 16, 64, device=dev),
                                                         torch.randn(64, 64, 16, 1, 1, device=dev)).sum())
    gn = torch.nn.GroupNorm(8, 64).to(dev)
    trial("groupnorm", lambda: gn(torch.randn(8, 64, 16, 64, device=dev)).sum())

    def sdpa():
        q = torch.randn(8, 4, 64, 32, device=dev, requires_grad=True)
        F.scaled_dot_product_attention(q, q, q).sum().backward()
    trial("sdpa_fwd_bwd", sdpa)
    lin = torch.nn.Linear(64, 64).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)

    def adam():
        lin(torch.randn(8, 64, device=dev)).sum().backward()
        torch.nn.utils.clip_grad_norm_(lin.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    trial("adamw_clip_step", adam)
    ema = [p.detach().clone() for p in lin.parameters()]
    trial("ema_foreach_lerp", lambda: torch._foreach_lerp_(ema, [p.detach() for p in lin.parameters()], 1e-3))
    rays = spherical_rays(device=dev)

    def losses():
        logits = torch.randn(4, 1, 128, 512, device=dev, requires_grad=True)
        rng = torch.rand(4, 1, 128, 512, device=dev, requires_grad=True)
        m = (torch.rand(4, 1, 128, 512, device=dev) > 0.85).float()
        total_loss({**geometry_losses(logits, rng, torch.rand_like(rng) * m, m, rays),
                    "latent": torch.zeros((), device=dev)}).backward()
    trial("geometry_losses_fwd_bwd(topk+cdist chamfer)", losses)

    def gs5d():
        feat = torch.randn(2, 64, 16, 16, 64, device=dev, requires_grad=True)
        grid = torch.rand(2, 16, 16, 64, 3, device=dev) * 2 - 1
        F.grid_sample(feat, grid, align_corners=False).sum().backward()
    trial("grid_sample_5d_fwd_bwd", gs5d)
    trial("nearest_upsample", lambda: F.interpolate(torch.randn(4, 64, 8, 32, device=dev), scale_factor=2).sum())
    trial("dynamic_bool_mask_select(expected recompile/slow)",
          lambda: torch.randn(4096, device=dev)[torch.rand(4096, device=dev) > 0.5].sum())
    return {"results": res}


@section("recompile")
def recompile():
    xm, met = xla()
    dev = xm.xla_device()
    enc, net = RadarEncoder().to(dev), TinyUNet(width=32).to(dev)
    out = {}
    with torch.no_grad():
        for label, bs, tv in [("bs4_t10", 4, 10), ("bs4_t500", 4, 500), ("bs4_t999", 4, 999), ("bs8_t500", 8, 500)]:
            c0 = compiles(met)
            r = torch.randn(bs, 2, 128, 32, 128, device=dev)
            net(torch.randn(bs, 4, 16, 64, device=dev), torch.full((bs,), tv, device=dev), enc(r))
            sync(xm)
            out[label] = compiles(met) - c0
    out["expectation"] = "t is a tensor value -> 0 new compiles for bs4_t500/t999; new batch size -> recompile"
    return out


@section("data_loading")
def data_loading():
    """Host-side throughput of the real npz pipeline (no device), local disk vs bucket mount."""
    out = {}
    local = npz_files(ARGS.npz_dir)
    out["local_files"] = len(local)
    if ARGS.bucket_dir:  # bucket is in us-east5; this measures CROSS-REGION access from the VM's zone
        bdir = Path(ARGS.bucket_dir)
        subset = local[:ARGS.bucket_files]
        if len(npz_files(bdir)) < len(subset):
            bdir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            for f in subset:
                shutil.copyfile(f, bdir / Path(f).name)  # gcsfuse: no chmod
            dt = time.time() - t0
            out["bucket_cross_region_write_MBps"] = sum(os.path.getsize(f) for f in subset) / 1e6 / dt
        out["bucket_files"] = len(subset)
    sources = {"local_disk": local}
    if ARGS.bucket_dir:
        sources["bucket_mount_cross_region"] = npz_files(ARGS.bucket_dir)
    for name, files in sources.items():
        for w in (4, 8, 16):
            if name != "local_disk" and w == 4:
                continue
            # bucket files are copied flat (no <seq>/range_image_pairs layout) -> read without masks
            ds = NpzPairs(files, ARGS.mask_dir if name == "local_disk" else None)
            loader = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True, num_workers=w,
                                persistent_workers=True, prefetch_factor=4, multiprocessing_context="fork")
            it = iter(loader)
            next(it)  # worker start-up
            t0 = time.time()
            n = 0
            for _ in range(min(12, len(files) // 32 - 1)):
                next(it)
                n += 32
            fps = n / (time.time() - t0)
            out[f"{name}_workers{w}_frames_per_s"] = round(fps, 1)
            del it, loader
            print(name, w, round(fps, 1), flush=True)
    return out


@section("obs_mask_check")
def obs_mask_check():
    """J0: the DataLoader must deliver obsmask_v1 validity masks to the device and the masked loss must use them."""
    import torch_xla.distributed.parallel_loader as pl
    xm, met = xla()
    dev = xm.xla_device()
    files = npz_files(ARGS.npz_dir)
    t0 = time.time()
    ds = NpzPairs(files[:64], ARGS.mask_dir)
    for i in range(64):
        ds[i]
    host_ms = (time.time() - t0) / 64 * 1e3
    loader = pl.MpDeviceLoader(make_loader(files, 8, 2, ctx="spawn"), dev)
    radar, lidar, mask, valid = next(iter(loader))
    occ_outside_valid = float((mask * (1 - valid)).sum().cpu())
    valid_frac = float(valid.mean().cpu())
    occ_frac = float(mask.mean().cpu())
    rays = spherical_rays(device=dev)
    logits = torch.randn_like(mask) * 3
    torch.manual_seed(0)
    a = geometry_losses(logits, lidar, lidar, mask, rays, valid=valid)
    torch.manual_seed(0)
    b = geometry_losses(logits, lidar, lidar, mask, rays, valid=None)
    xm.mark_step()
    return {"host_ms_per_frame_with_mask": host_ms, "device_batch_shapes": [list(t.shape) for t in (radar, lidar, mask, valid)],
            "occupied_outside_valid_pixels": occ_outside_valid, "valid_frac": valid_frac, "occupied_frac": occ_frac,
            "bce_masked": float(a["bce"].cpu()), "bce_unmasked": float(b["bce"].cpu()),
            "masks_change_loss": abs(float(a["bce"].cpu()) - float(b["bce"].cpu())) > 1e-6,
            "mask_dir": ARGS.mask_dir}


def build_train(width, dev, c3d=(16, 32, 64)):
    enc, net, ae = RadarEncoder(c3d).to(dev), TinyUNet(width=width).to(dev), LidarAutoencoder().to(dev)
    ae.requires_grad_(False)
    ae.eval()
    params = list(enc.parameters()) + list(net.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    ema = [p.detach().clone() for p in params]
    return enc, net, ae, params, opt, ema


def make_step(enc, net, ae, params, opt, ema, dev, xm):
    from torch.nn import functional as F
    betas = torch.linspace(1e-4, 0.02, 1000)
    abar = torch.cumprod(1 - betas, 0).to(dev)
    rays = spherical_rays(device=dev)

    def step(radar, lidar, mask, valid):
        with torch.autocast(AUTOCAST, dtype=torch.bfloat16):
            with torch.no_grad():
                z0 = ae.encode(lidar, mask)  # frozen AE (pessimistic: latents could be cached)
            t = torch.randint(0, 1000, (radar.shape[0],), device=dev)
            a = abar[t][:, None, None, None]
            zt = a.sqrt() * z0 + (1 - a).sqrt() * torch.randn_like(z0)
            pred = net(zt, t, enc(radar))  # x0-parameterisation
            occ, rng = ae.decode(pred)
        terms = geometry_losses(occ, rng, lidar, mask, rays, valid=valid)
        terms["latent"] = F.mse_loss(pred.float(), z0.float())
        loss = total_loss(terms)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(ema, [p.detach() for p in params], 1e-3)
        xm.mark_step()
        return loss
    return step


def run_train_config(width, bs, workers, steps):
    import torch_xla.distributed.parallel_loader as pl
    xm, met = xla()
    dev = xm.xla_device()
    enc, net, ae, params, opt, ema = build_train(width, dev)
    step = make_step(enc, net, ae, params, opt, ema, dev, xm)
    files = npz_files(ARGS.npz_dir)
    res = {"width": width, "batch": bs, "workers": workers}
    # (a) device-resident batch: compute-only full step
    batch0 = [x.to(dev) for x in next(iter(make_loader(files, bs, 0)))]
    c0 = compiles(met)
    t0 = time.time()
    for _ in range(3):
        step(*batch0)
    xm.wait_device_ops()
    res["warmup_3steps_s"] = round(time.time() - t0, 2)
    res["compiles_warmup"] = compiles(met) - c0
    c0 = compiles(met)
    t0 = time.time()
    for _ in range(steps):
        loss = step(*batch0)
    xm.wait_device_ops()
    res["device_only_s_per_step"] = (time.time() - t0) / steps
    res["compiles_timed_device_only"] = compiles(met) - c0
    res["loss_finite"] = bool(torch.isfinite(loss.cpu()))
    # (b) end-to-end: real DataLoader -> MpDeviceLoader -> step (data loading included)
    loader = pl.MpDeviceLoader(make_loader(files, bs, workers, ctx="spawn"), dev)
    it = iter(loader)
    for _ in range(2):
        step(*next(it))
    xm.wait_device_ops()
    c0 = compiles(met)
    n = 0
    t0 = time.time()
    while n < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        step(*batch)
        n += 1
    xm.wait_device_ops()
    res["end_to_end_s_per_step"] = (time.time() - t0) / steps
    res["compiles_timed_end_to_end"] = compiles(met) - c0
    res["memory_after"] = mem(xm, dev)
    res["params_M_trainable"] = sum(p.numel() for p in params) / 1e6
    del loader, it, enc, net, ae, params, opt, ema, step
    gc.collect()
    return res


@section("train_step")
def train_step():
    out = {}
    for width, bs in ((32, 32), (128, 32), (32, 64)):
        key = f"w{width}_bs{bs}"
        try:
            out[key] = run_train_config(width, bs, ARGS.workers, ARGS.train_steps)
        except Exception as e:
            out[key] = {"error": repr(e)[:400], "trace": traceback.format_exc()[-1500:]}
        print(key, {k: v for k, v in out[key].items() if k != "trace"}, flush=True)
        RESULT["train_step_partial"] = out
        save()
    return out


@section("checkpoint")
def checkpoint():
    xm, met = xla()
    dev = xm.xla_device()
    enc, net, ae, params, opt, ema = build_train(32, dev)
    step = make_step(enc, net, ae, params, opt, ema, dev, xm)
    batch = [x.to(dev) for x in next(iter(make_loader(npz_files(ARGS.npz_dir), 8, 0)))]
    for _ in range(2):
        step(*batch)
    xm.wait_device_ops()
    state = {"enc": enc.state_dict(), "net": net.state_dict(), "opt": opt.state_dict(),
             "ema": ema, "step": 2, "rng_cpu": torch.get_rng_state()}
    out = {}
    for name, d in (("bucket", ARGS.ckpt_dir), ("local", "/tmp/probe_ckpt")):
        if not d:
            continue
        path = Path(d) / "ckpt_probe.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        xm.save(state, str(path))  # moves tensors to CPU
        out[f"{name}_save_s"] = round(time.time() - t0, 2)
        out[f"{name}_size_MB"] = round(path.stat().st_size / 1e6, 2)
        t0 = time.time()
        loaded = torch.load(str(path), map_location="cpu", weights_only=False)
        out[f"{name}_load_s"] = round(time.time() - t0, 2)
    # resume into fresh modules and compare exactly
    enc2, net2, ae2, params2, opt2, ema2 = build_train(32, dev)
    enc2.load_state_dict(loaded["enc"])
    net2.load_state_dict(loaded["net"])
    opt2.load_state_dict(loaded["opt"])
    ema2 = [e.to(dev) for e in loaded["ema"]]
    diff = max(float((a.detach().cpu() - b.detach().cpu()).abs().max())
               for a, b in zip(list(enc.parameters()) + list(net.parameters()), params2))
    out["max_abs_param_diff_after_resume"] = diff
    st1, st2 = opt.state_dict()["state"], opt2.state_dict()["state"]
    out["max_abs_adam_exp_avg_diff"] = max(float((st1[k]["exp_avg"].cpu() - st2[k]["exp_avg"].cpu()).abs().max())
                                           for k in st1)
    step2 = make_step(enc2, net2, ae2, params2, opt2, ema2, dev, xm)
    out["resumed_step_loss_finite"] = bool(torch.isfinite(step2(*batch).cpu()))
    return out


@section("latency_b1")
def latency_b1():
    """bf16, batch 1. Sampler runs as it will in practice: one compiled denoiser graph reused per step."""
    xm, met = xla()
    dev = xm.xla_device()
    out = {}

    def timed(fn, reps):
        for _ in range(3):
            fn()
        ts = []
        c0 = compiles(met)
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        return {"median_ms": round(ts[len(ts) // 2], 3), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 3),
                "compiles_during_timing": compiles(met) - c0}

    for w in (32, 64, 128):
        enc, net, ae = RadarEncoder().to(dev).eval(), TinyUNet(width=w).to(dev).eval(), LidarAutoencoder().to(dev).eval()
        r = torch.randn(1, 2, 128, 32, 128, device=dev)
        x = torch.randn(1, 4, 16, 64, device=dev)
        tt = torch.tensor([500], device=dev)
        with torch.no_grad(), torch.autocast(AUTOCAST, dtype=torch.bfloat16):
            feats = enc(r)
            sync(xm)
            res = {"radar_encoder": timed(lambda: (enc(r), sync(xm)), 30),
                   "denoiser_single_call": timed(lambda: (net(x, tt, feats), sync(xm)), 30),
                   "decoder": timed(lambda: (ae.decode(x), sync(xm)), 30)}

            def e2e(n):
                f = enc(r)
                xm.mark_step()
                z = torch.randn(1, 4, 16, 64, device=dev)
                for i in range(n):
                    z = net(z, torch.tensor([999 - i * (1000 // n)], device=dev), f)
                    xm.mark_step()
                ae.decode(z)
                sync(xm)
            for n in (1, 2, 5, 10, 50):
                res[f"e2e_{n}steps"] = timed(lambda n=n: e2e(n), 10 if n >= 50 else 20)
        out[f"w{w}"] = res
        print(w, res, flush=True)
        RESULT["latency_partial"] = out
        save()
    return out


@section("sd2_latency_b1")
def sd2_latency():
    from diffusers import UNet2DConditionModel
    xm, met = xla()
    dev = xm.xla_device()
    cfg = UNet2DConditionModel.load_config(ARGS.sd2_config)
    unet = UNet2DConditionModel.from_config(cfg).to(dev).eval()  # random init: latency only
    lat = torch.randn(1, 4, 16, 64, device=dev)
    ehs = torch.randn(1, 77, 1024, device=dev)
    cls = (torch.zeros(1, cfg["projection_class_embeddings_input_dim"], device=dev)
           if cfg.get("class_embed_type") == "projection" else None)
    ts = []
    with torch.no_grad(), torch.autocast(AUTOCAST, dtype=torch.bfloat16):
        for i in range(23):
            t0 = time.perf_counter()
            unet(lat, torch.tensor([999], device=dev), encoder_hidden_states=ehs, class_labels=cls)
            sync(xm)
            if i >= 3:
                ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"unet_only_median_ms": ts[10], "unet_only_p95_ms": ts[18], "memory": mem(xm, dev),
            "note": "SD2 U-Net only (no conditioner/decoder); random weights"}


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--bucket_dir", default=None)
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--sd2_config", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mask_dir", default=None, help="obsmask_v1 dir (static_fov.npz + <sequence>.npz)")
    ap.add_argument("--bucket_files", type=int, default=256)
    ap.add_argument("--train_steps", type=int, default=20)
    ap.add_argument("--only", default=None, help="comma list of sections")
    ARGS = ap.parse_args()
    order = [("host", host), ("jax", jax_check), ("torch_xla", torch_xla_check), ("data_loading", data_loading),
             ("ops", ops), ("recompile", recompile), ("obs_mask_check", obs_mask_check), ("train_step", train_step), ("checkpoint", checkpoint),
             ("latency_b1", latency_b1), ("sd2_latency_b1", sd2_latency)]
    only = set(ARGS.only.split(",")) if ARGS.only else None
    for name, fn in order:
        if only and name not in only:
            continue
        if name == "sd2_latency_b1" and not ARGS.sd2_config:
            continue
        if name not in ("host", "jax", "torch_xla", "data_loading") and not RESULT.get("torch_xla", {}).get("ok", only is not None):
            continue
        fn()
    RESULT["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print("wrote", ARGS.out)


if __name__ == "__main__":
    main()
