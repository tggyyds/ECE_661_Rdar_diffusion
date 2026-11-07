"""Train a radar-conditioned latent model (Tiny-S/M/L diffusion or Regression-S) on the frozen AE-v1 latent.

Objective (proposal §1, DATA_PROTOCOL §3/§7, REVISED_RESEARCH_PLAN §3):
  latent loss  : x0-param ||x0_hat - z0||^2 ; eps-param ||eps_hat - eps||^2 ; regression ||z_hat - z0||^2
                 restricted to latent rows that touch the static LiDAR band (calibration-derived, DATA_PROTOCOL §7)
  geometry     : decode x0_hat with the FROZEN AE-v1 decoder -> BCE + Tversky on V, masked range Huber + spherical normal
                 on OCCUPIED, truncated Chamfer (fixed-size, pred side restricted to V);
                 per-sample weight 1 (x0, regression) or min(1, SNR(t)) (eps; documented asymmetry)
  latents      : z0 = AE-v1.encode(hole-filled GT) standardised with the AE-v1 train statistics
  EMA          : decay 0.999 from --ema_start; validation and saved samplers use EMA weights
Validation every --val_every steps on a fixed validation subset: DDIM-1 (and --val_ddim) with EMA weights,
OR-IoU / range MAE / UPF at threshold 0.5. Checkpoints: latest (resume) + preserved every --keep_every steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.data import RadarLidarData  # noqa: E402
from radar_ldm.geometry import RANGE_MAX_M, spherical_rays  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.losses import normal_loss, occupancy_losses, range_huber, truncated_chamfer  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser, param_count  # noqa: E402
from radar_ldm.xla_compat import patch_strided_convs  # noqa: E402

GEOM_W = {"bce": 1.0, "tversky": 1.0, "range_huber": 5.0, "normal": 0.2, "chamfer": 0.1}


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--ae", required=True, help="ae_v1_frozen.pt (contains latent_stats)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync_dir", default=None)
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--job", default="J4")
    ap.add_argument("--git_sha", default="unknown")
    ap.add_argument("--device", default="xla")
    ap.add_argument("--mode", default="diffusion", choices=["diffusion", "regression"])
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--param", default="x0", choices=["x0", "eps"])
    ap.add_argument("--elev_collapse", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max_steps", type=int, default=30000)
    ap.add_argument("--max_hours", type=float, default=5.0)
    ap.add_argument("--lambda_latent", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema_start", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--keep_every", type=int, default=5000)
    ap.add_argument("--val_every", type=int, default=2500)
    ap.add_argument("--val_subset", type=int, default=512)
    ap.add_argument("--val_ddim", default="1,5")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile_cache", default=None)
    ap.add_argument("--limit_train", type=int, default=None)
    a = ap.parse_args()
    if a.batch < 32 and a.device == "xla":
        raise SystemExit("batch < 32 not validated on TPU")
    return a


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def persist(out, sync_dir, names):
    if not sync_dir:
        return
    d = Path(sync_dir)
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        if (Path(out) / n).exists():
            shutil.copyfile(Path(out) / n, d / (n + ".tmp"))
            os.replace(d / (n + ".tmp"), d / n)


def device_tools(kind, cache):
    if kind == "xla":
        import torch_xla.core.xla_model as xm
        import torch_xla.distributed.parallel_loader as pl
        if cache:
            try:
                import torch_xla.runtime as xr
                xr.initialize_cache(cache, readonly=False)
            except Exception as e:
                print("compile cache unavailable:", repr(e), flush=True)
        dev = xm.xla_device()
        return dev, xm.mark_step, xm.wait_device_ops, lambda dl: pl.MpDeviceLoader(dl, dev), xm.save
    noop = lambda: None  # noqa: E731
    return torch.device("cpu"), noop, noop, lambda dl: ([t for t in b] for b in dl), torch.save


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def latent_band_rows(mask_root):
    band = np.load(Path(mask_root) / "static_fov.npz")["band_any"]
    rows = np.array([band[8 * r:8 * r + 8].any() for r in range(16)], dtype=np.float32)
    return torch.from_numpy(rows).view(1, 1, 16, 1)


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev, sync, wait, wrap, save = device_tools(a.device, a.compile_cache)
    use_bf16 = a.precision == "bf16"
    autocast = lambda: torch.autocast(a.device if a.device == "xla" else "cpu", dtype=torch.bfloat16, enabled=use_bf16)  # noqa: E731

    # frozen AE-v1 + latent statistics
    ae_payload = torch.load(a.ae, map_location="cpu", weights_only=False)
    ae = LidarAutoencoder.load(a.ae)
    ae.requires_grad_(False)
    ae.eval()
    ae = ae.to(dev)
    stats = ae_payload["latent_stats"]
    mu = torch.tensor(stats["mean"]).view(1, 4, 1, 1).to(dev)
    sd = torch.tensor(stats["std"]).view(1, 4, 1, 1).to(dev)
    lat_w = latent_band_rows(a.masks).to(dev)
    rays = spherical_rays(device=dev)
    sched = D.make_schedule(a.schedule, 1000)
    abar = sched["alpha_bar"].to(dev)

    model = RadarLatentDenoiser(width=a.width, mode=a.mode)
    n_patch = patch_strided_convs(model, skip=[model.encoder.enc[0][0]]) if a.device == "xla" else 0
    model = model.to(dev)
    ema = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    train = RadarLidarData(a.data, a.masks, "train", elev_collapse=a.elev_collapse)
    if a.limit_train:
        train.frames = train.frames[: a.limit_train]
    val = RadarLidarData(a.data, a.masks, "validation", subset=a.val_subset, elev_collapse=a.elev_collapse)
    mk = lambda ds, sh: DataLoader(ds, batch_size=a.batch, shuffle=sh, drop_last=True, num_workers=a.workers,  # noqa: E731
                                   persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None,
                                   generator=torch.Generator().manual_seed(a.seed))
    run_meta = {"run_id": a.run_id or out.name, "job": a.job, "git_sha": a.git_sha, "config": vars(a),
                "env": {"python": platform.python_version(), "torch": torch.__version__, "host": platform.node(),
                        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                "params": {"encoder_M": param_count(model.encoder) / 1e6, "denoiser_M": param_count(model.denoiser) / 1e6},
                "ae": {"path": a.ae, "sha256": sha256(a.ae), "latent_stats": stats},
                "dataset_manifest_sha256": sha256(Path(a.data) / "manifest.json"),
                "obsmask_manifest_sha256": sha256(Path(a.masks) / "obs_mask_manifest.json"),
                "loss": {"lambda_latent": a.lambda_latent, "geometry": GEOM_W,
                         "eps_geometry_weight": "min(1, SNR(t))" if a.param == "eps" else "1",
                         "latent_rows": lat_w.flatten().tolist()},
                "ema": {"decay": a.ema, "start": a.ema_start}, "xla_compat_patched_layers": n_patch,
                "train_frames": len(train), "val_subset_frames": len(val), "events": []}
    (out / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    persist(out, a.sync_dir, ["run_meta.json"])

    step = 0
    ck = out / "ckpt_latest.pt"
    if not ck.exists() and a.sync_dir and (Path(a.sync_dir) / "ckpt_latest.pt").exists():
        shutil.copyfile(Path(a.sync_dir) / "ckpt_latest.pt", ck)
        if (Path(a.sync_dir) / "train_log.jsonl").exists() and not (out / "train_log.jsonl").exists():
            shutil.copyfile(Path(a.sync_dir) / "train_log.jsonl", out / "train_log.jsonl")
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        for e, v in zip(ema, st["ema"]):
            e.copy_(v.to(dev))
        step = st["step"]
        print(f"resumed from step {step}", flush=True)
    log_f = open(out / "train_log.jsonl", "a")

    def encode_target(inp_r, inp_o):
        with torch.no_grad():
            return (ae.encode(inp_r, inp_o) - mu) / sd

    def decode(z_std):
        return ae.decode(z_std * sd + mu)

    def geometry(z_std_hat, gt_r, gt_o, valid, w):
        logits, rng = decode(z_std_hat)
        lo, rg = logits.float(), rng.float()
        bce, tv = occupancy_losses(lo, gt_o, valid)
        terms = {"bce": bce, "tversky": tv, "range_huber": range_huber(rg, gt_r, gt_o),
                 "normal": normal_loss(rg, gt_r, gt_o, rays), "chamfer": truncated_chamfer(lo, rg, gt_r, gt_o, valid, rays)}
        return terms

    def checkpoint(tag):
        name = f"ckpt_{tag}.pt"
        save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step,
              "config": model.config_dict(), "args": vars(a)}, str(out / (name + ".tmp")))
        os.replace(out / (name + ".tmp"), out / name)
        persist(out, a.sync_dir, [name, "train_log.jsonl"])

    @torch.no_grad()
    def validate():
        live = [p.detach().clone() for p in model.parameters()]
        for p, e in zip(model.parameters(), ema):
            p.copy_(e)
        model.eval()
        res = {}
        budgets = [int(x) for x in a.val_ddim.split(",")] if a.mode == "diffusion" else [1]
        for n in budgets:
            acc = None
            g = torch.Generator().manual_seed(1234)
            for radar, ir, io, gr, go, va in wrap(mk(val, False)):
                with autocast():
                    feats = model.encode_radar(radar.float())
                    noise = torch.randn(radar.shape[0], 4, 16, 64, generator=g).to(dev)
                    if a.mode == "regression":
                        z = model.denoise(noise, torch.zeros(radar.shape[0], dtype=torch.long, device=dev), feats)
                    else:
                        z = D.ddim_sample(lambda zt, t: model.denoise(zt, t, feats), sched, noise.shape, a.param,
                                          dev, n, noise=noise, step_hook=lambda *_: sync())
                    lo, rg = decode(z.float())
                pred = (lo.float() > 0).float()
                err = (rg.float() - gr).abs() * RANGE_MAX_M
                v = torch.stack([(pred * go * va).sum(), (pred * (1 - go) * va).sum(), ((1 - pred) * go * va).sum(),
                                 (err * go).sum(), go.sum(), (pred * (1 - va)).sum(), pred.sum()])
                acc = v if acc is None else acc + v
                sync()
            s = acc.cpu().double().tolist()
            res[f"ddim{n}"] = {"OR_IoU": s[0] / max(1, s[0] + s[1] + s[2]), "range_MAE_m": s[3] / max(1, s[4]),
                               "UPF": s[5] / max(1, s[6])}
        for p, l in zip(model.parameters(), live):
            p.copy_(l)
        model.train()
        return res

    t0, tl, ns = time.time(), time.time(), 0
    done = step >= a.max_steps
    while not done:
        for radar, ir, io, gr, go, va in wrap(mk(train, True)):
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, a)
            z0 = encode_target(ir, io)
            b = z0.shape[0]
            with autocast():
                feats = model.encode_radar(radar.float())
                if a.mode == "regression":
                    t = torch.full((b,), 999, device=dev, dtype=torch.long)
                    z_hat = model.denoise(z0, t, feats).float()
                    lat = (((z_hat - z0) ** 2) * lat_w).mean() / lat_w.mean()
                    x0_hat, w = z_hat, None
                else:
                    t = torch.randint(0, 1000, (b,), device=dev)
                    noise = torch.randn_like(z0)
                    ab = abar[t].view(-1, 1, 1, 1)
                    zt = ab.sqrt() * z0 + (1 - ab).sqrt() * noise
                    outp = model.denoise(zt, t, feats).float()
                    target = z0 if a.param == "x0" else noise
                    lat = (((outp - target) ** 2) * lat_w).mean() / lat_w.mean()
                    x0_hat = outp if a.param == "x0" else (zt - (1 - ab).sqrt() * outp) / ab.sqrt()
                    if a.param == "eps":
                        x0_hat = x0_hat.clamp(-6, 6)  # latent std-units; guards 1/sqrt(abar) blow-up at large t
                    w = None if a.param == "x0" else torch.clamp(abar[t] / (1 - abar[t]), max=1.0)
                terms = geometry(x0_hat, gr, go, va, w)
                if w is not None:  # per-sample SNR weighting is applied to the batch-mean terms via the mean weight
                    terms = {k: v * w.mean() for k, v in terms.items()}
                loss = a.lambda_latent * lat + sum(GEOM_W[k] * v for k, v in terms.items())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                d = 0.0 if step < a.ema_start else 1 - a.ema
                if step < a.ema_start:
                    torch._foreach_copy_(ema, [p.detach() for p in model.parameters()])
                else:
                    torch._foreach_lerp_(ema, [p.detach() for p in model.parameters()], d)
            sync()
            step += 1
            ns += 1
            if step % 100 == 0 or step in (1, 10, 50):
                wait()
                now = time.time()
                rec = {"step": step, "loss": float(loss.detach().cpu()), "latent": float(lat.detach().cpu()),
                       **{k: float(v.detach().cpu()) for k, v in terms.items()}, "lr": lr_at(step, a),
                       "s_per_step": (now - tl) / ns, "elapsed_h": (now - t0) / 3600}
                tl, ns = now, 0
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(json.dumps(rec), flush=True)
                if not math.isfinite(rec["loss"]):
                    log_f.write(json.dumps({"step": step, "event": "NON_FINITE_LOSS"}) + "\n")
                    log_f.flush()
                    persist(out, a.sync_dir, ["train_log.jsonl"])
                    raise RuntimeError(f"non-finite loss at step {step}")
            if step % a.ckpt_every == 0:
                checkpoint("latest")
            if step % a.keep_every == 0:
                checkpoint(f"step{step}")
            if step % a.val_every == 0:
                r = {"step": step, "val": validate()}
                log_f.write(json.dumps(r) + "\n")
                log_f.flush()
                print(json.dumps(r), flush=True)
            if step >= a.max_steps or (time.time() - t0) / 3600 >= a.max_hours:
                done = True
                break
    checkpoint("latest")
    checkpoint("final")
    r = {"step": step, "final_val": validate(), "train_hours": (time.time() - t0) / 3600}
    log_f.write(json.dumps(r) + "\n")
    log_f.flush()
    (out / "final_metrics.json").write_text(json.dumps(r, indent=2))
    run_meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_meta["ckpt_final_sha256"] = sha256(out / "ckpt_final.pt")
    (out / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    persist(out, a.sync_dir, ["final_metrics.json", "run_meta.json", "ckpt_final.pt", "train_log.jsonl"])
    print(json.dumps({"FINAL": r}), flush=True)


if __name__ == "__main__":
    main()
