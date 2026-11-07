"""J2: train AE-v1 (LiDAR autoencoder, 2x128x512 -> 4x16x64) with the DATA_PROTOCOL §7 recipe.

  * encoder input: hole-filled GT (GT-side only)
  * loss: occupancy BCE + Tversky on V, masked range Huber + spherical normal on OCCUPIED (losses.ae_loss)
  * batch >= 32 (J0: batch-8 training graph crashes), bf16 autocast, AdamW, warmup + cosine
  * step cap AND wall-clock cap; checkpoint to --out every --ckpt_every steps; automatic resume
  * periodic validation on a fixed validation subset; final full-validation pass (G2 metrics) and
    per-channel latent statistics on a train subset (needed to standardise diffusion latents)
Train + validation splits only; the test split is never opened.

  python scripts/train_ae.py --data DIR --masks DIR --out DIR [--device xla|cpu] [--max_steps 20000] [--max_hours 2.0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm.data import LidarAEData  # noqa: E402
from radar_ldm.geometry import RANGE_MAX_M, spherical_rays  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.losses import ae_loss  # noqa: E402
from radar_ldm.xla_compat import patch_strided_convs  # noqa: E402


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="xla")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--max_hours", type=float, default=2.0, help="training wall-clock cap (excl. final eval)")
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--val_every", type=int, default=2000)
    ap.add_argument("--val_subset", type=int, default=1024)
    ap.add_argument("--stats_frames", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile_cache", default=None)
    ap.add_argument("--limit_train", type=int, default=None, help="smoke tests only")
    ap.add_argument("--sync_dir", default=None, help="persistent copy (bucket mount); also used to resume")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--git_sha", default="unknown")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"],
                    help="fp32 default: bf16 autocast diverged to NaN at step 82 on TPU (J2 debug, 2026-11-07)")
    a = ap.parse_args()
    if a.batch < 32 and a.device == "xla":
        raise SystemExit("batch < 32 is forbidden on TPU (J0 SIGSEGV at batch 8)")
    return a


def device_tools(kind, cache):
    if kind == "xla":
        import torch_xla.core.xla_model as xm
        import torch_xla.distributed.parallel_loader as pl
        if cache:
            try:
                import torch_xla.runtime as xr
                xr.initialize_cache(cache, readonly=False)
            except Exception as e:  # recorded, not fatal
                print("compile cache unavailable:", repr(e), flush=True)
        dev = xm.xla_device()
        return dev, xm.mark_step, xm.wait_device_ops, lambda dl: pl.MpDeviceLoader(dl, dev), xm.save
    dev = torch.device("cpu")
    noop = lambda: None  # noqa: E731
    return dev, noop, noop, lambda dl: ([t for t in b] for b in dl), torch.save


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def persist(out, sync_dir, names):
    """Copy files to persistent storage (gcsfuse: copyfile + rename, no chmod)."""
    if not sync_dir:
        return
    d = Path(sync_dir)
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        src = Path(out) / n
        if src.exists():
            tmp = d / (n + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, d / n)


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(ae, loader, rays, sync, autocast):
    """Device-side sums; one host transfer at the end. Threshold 0.5 (AE oracle).
    OR-IoU on V (DATA_PROTOCOL §5) and, for continuity only, the original full-image IoU."""
    acc = None
    for inp_r, inp_o, gt_r, gt_o, valid in loader:
        with autocast():
            logits, rng = ae(inp_r, inp_o)[:2]
        pred = (logits.float() > 0).float()
        err = (rng.float() - gt_r).abs() * RANGE_MAX_M
        v = torch.stack([
            (pred * gt_o * valid).sum(), (pred * (1 - gt_o) * valid).sum(), ((1 - pred) * gt_o * valid).sum(),
            (pred * gt_o).sum(), (pred * (1 - gt_o)).sum(), ((1 - pred) * gt_o).sum(),
            (err * gt_o).sum(), gt_o.sum(), ((err ** 2) * gt_o).sum(),
            (pred * (1 - valid)).sum(), pred.sum()])
        acc = v if acc is None else acc + v
        sync()
    a = acc.cpu().double().tolist()
    return {"OR_IoU": a[0] / max(1, a[0] + a[1] + a[2]), "OR_precision": a[0] / max(1, a[0] + a[1]),
            "OR_recall": a[0] / max(1, a[0] + a[2]),
            "orig_protocol_IoU": a[3] / max(1, a[3] + a[4] + a[5]),
            "range_MAE_m_on_occupied": a[6] / max(1, a[7]), "range_RMSE_m_on_occupied": math.sqrt(a[8] / max(1, a[7])),
            "UPF_pred_in_unknown_frac": a[9] / max(1, a[10])}


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev, sync, wait, wrap, save = device_tools(a.device, a.compile_cache)
    use_bf16 = a.precision == "bf16"
    autocast = (lambda: torch.autocast(a.device if a.device == "xla" else "cpu", dtype=torch.bfloat16, enabled=use_bf16))
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    env = {"python": platform.python_version(), "torch": torch.__version__, "host": platform.node(),
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import torch_xla
        env["torch_xla"] = torch_xla.__version__
    except Exception:
        pass
    run_meta = {"run_id": a.run_id or out.name, "job": "J2", "git_sha": a.git_sha, "env": env, "config": vars(a),
                "dataset": {"root": a.data, "manifest_sha256": sha256(Path(a.data) / "manifest.json"),
                            "splits_sha256": sha256(Path(a.data) / "splits.json"),
                            "duplicate_report_sha256": sha256(Path(a.data) / "duplicate_radar_report.json")},
                "obsmask": {"root": a.masks, "manifest_sha256": sha256(Path(a.masks) / "obs_mask_manifest.json")},
                "recipe": "AE-v1: hole-filled encoder input; BCE+Tversky on V; Huber(beta 0.05)x5 + normal x0.2 on OCCUPIED",
                "loss_weights": {"bce": 1.0, "tversky": 1.0, "range_huber": 5.0, "normal": 0.2},
                "optimizer": {"name": "AdamW", "lr": a.lr, "weight_decay": a.wd, "warmup": a.warmup,
                              "schedule": "linear warmup then cosine to 0.1*lr at max_steps", "grad_clip": 1.0},
                "precision": a.precision, "splits_used": ["train", "validation"], "events": []}
    (out / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    persist(out, a.sync_dir, ["config.json", "run_meta.json"])

    train = LidarAEData(a.data, a.masks, "train")
    if a.limit_train:
        train.frames = train.frames[: a.limit_train]
    val_sub = LidarAEData(a.data, a.masks, "validation", subset=a.val_subset)
    val_full = LidarAEData(a.data, a.masks, "validation")
    mk = lambda ds, shuffle: DataLoader(ds, batch_size=a.batch, shuffle=shuffle, drop_last=True,  # noqa: E731
                                        num_workers=a.workers, persistent_workers=a.workers > 0,
                                        prefetch_factor=4 if a.workers > 0 else None,
                                        generator=torch.Generator().manual_seed(a.seed))
    rays = spherical_rays(device=dev)
    ae = LidarAutoencoder()
    n_patched = patch_strided_convs(ae) if a.device == "xla" else 0  # exact; see radar_ldm/xla_compat.py
    run_meta["events"].append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "event": f"xla_compat.patch_strided_convs applied to {n_patched} layers (exact rewrite)"})
    (out / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    ae = ae.to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=a.lr, weight_decay=a.wd)
    step, log_f = 0, open(out / "train_log.jsonl", "a")
    ck = out / "ckpt_latest.pt"
    if not ck.exists() and a.sync_dir and (Path(a.sync_dir) / "ckpt_latest.pt").exists():
        shutil.copyfile(Path(a.sync_dir) / "ckpt_latest.pt", ck)  # resume after a lost VM disk
        for n in ("train_log.jsonl",):
            if (Path(a.sync_dir) / n).exists() and not (out / n).exists():
                shutil.copyfile(Path(a.sync_dir) / n, out / n)
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        ae.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        print(f"resumed from step {step}", flush=True)
    meta = {"train_frames": len(train), "val_frames": len(val_full), "val_subset": len(val_sub),
            "params_M": sum(p.numel() for p in ae.parameters()) / 1e6}
    print(json.dumps(meta), flush=True)

    def checkpoint(tag="latest"):
        t0 = time.time()
        name = f"ckpt_{tag}.pt"
        save({"model": ae.state_dict(), "opt": opt.state_dict(), "step": step, "config": ae.config_dict()},
             str(out / (name + ".tmp")))
        os.replace(out / (name + ".tmp"), out / name)  # atomic on the local disk
        persist(out, a.sync_dir, [name, "train_log.jsonl"])
        return time.time() - t0

    t_start, t_last, steps_since = time.time(), time.time(), 0
    done = step >= a.max_steps
    while not done:
        for inp_r, inp_o, gt_r, gt_o, valid in wrap(mk(train, True)):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a)
            with autocast():
                logits, rng = ae(inp_r, inp_o)[:2]
            loss, terms = ae_loss(logits, rng, gt_r, gt_o, valid, rays)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sync()
            step += 1
            steps_since += 1
            if step % 100 == 0 or step in (1, 10, 50):
                wait()
                now = time.time()
                rec = {"step": step, "loss": float(loss.detach().cpu()), **{k: float(v.detach().cpu()) for k, v in terms.items()},
                       "lr": lr_at(step, a), "s_per_step": (now - t_last) / steps_since, "elapsed_h": (now - t_start) / 3600}
                t_last, steps_since = now, 0
                if not math.isfinite(rec["loss"]):  # never continue silently on a diverged model
                    log_f.write(json.dumps({"step": step, "event": "NON_FINITE_LOSS", **rec}) + "\n")
                    log_f.flush()
                    persist(out, a.sync_dir, ["train_log.jsonl"])
                    raise RuntimeError(f"non-finite loss at step {step}: {rec}")
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(json.dumps(rec), flush=True)
            if step % a.ckpt_every == 0:
                print(json.dumps({"step": step, "ckpt_s": checkpoint()}), flush=True)
            if step % a.val_every == 0:
                ae.eval()
                r = {"step": step, "val_subset": evaluate(ae, wrap(mk(val_sub, False)), rays, sync, autocast)}
                ae.train()
                log_f.write(json.dumps(r) + "\n")
                log_f.flush()
                print(json.dumps(r), flush=True)
            if step >= a.max_steps or (time.time() - t_start) / 3600 >= a.max_hours:
                done = True
                break
    checkpoint()
    checkpoint("final")
    ae.eval()
    final = {"step": step, "train_hours": (time.time() - t_start) / 3600,
             "val_full": evaluate(ae, wrap(mk(val_full, False)), rays, sync, autocast)}
    # latent statistics on a fixed train subset (hole-filled input, as used to build diffusion targets)
    stats_ds = LidarAEData(a.data, a.masks, "train", subset=a.stats_frames)
    s1 = s2 = None
    n = 0
    with torch.no_grad():
        for inp_r, inp_o, *_ in wrap(mk(stats_ds, False)):
            with autocast():
                z = ae.encode(inp_r, inp_o).float()
            s1 = z.sum((0, 2, 3)) if s1 is None else s1 + z.sum((0, 2, 3))
            s2 = (z ** 2).sum((0, 2, 3)) if s2 is None else s2 + (z ** 2).sum((0, 2, 3))
            n += z.shape[0] * z.shape[2] * z.shape[3]
            sync()
    mean = (s1 / n).cpu()
    std = ((s2 / n).cpu() - mean ** 2).clamp(min=1e-8).sqrt()
    final["latent_stats"] = {"mean": mean.tolist(), "std": std.tolist(), "frames": len(stats_ds)}
    final["ckpt_final_sha256"] = sha256(out / "ckpt_final.pt")
    torch.save({"state_dict": {k: v.cpu() for k, v in ae.state_dict().items()}, "config": ae.config_dict(),
                "latent_stats": final["latent_stats"]}, out / "ae_v1_frozen.pt")  # LidarAutoencoder.load-compatible
    final["ae_v1_frozen_sha256"] = sha256(out / "ae_v1_frozen.pt")
    (out / "final_metrics.json").write_text(json.dumps({**meta, **final}, indent=2))
    run_meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "run_meta.json").write_text(json.dumps(run_meta, indent=2))
    persist(out, a.sync_dir, ["final_metrics.json", "run_meta.json", "ae_v1_frozen.pt", "ckpt_final.pt", "train_log.jsonl"])
    print(json.dumps({"FINAL": final}), flush=True)


if __name__ == "__main__":
    main()
