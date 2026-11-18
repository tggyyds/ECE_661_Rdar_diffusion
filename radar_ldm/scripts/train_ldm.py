"""Train a radar-conditioned latent model (Tiny-S/M/L diffusion or Regression-S) on the frozen AE-v1 latent.

Objective (proposal §1, DATA_PROTOCOL §3/§7, REVISED_RESEARCH_PLAN §3):
  latent loss : x0 ||x0_hat - z0||^2 | eps ||eps_hat - eps||^2 | regression ||z_hat - z0||^2,
                restricted to latent rows touching the static LiDAR band (calibration-derived)
  geometry    : frozen AE-v1 decoder on x0_hat -> BCE + Tversky on V, masked range Huber + spherical normal on
                OCCUPIED, truncated Chamfer (pred side in V); weight 1 (x0/regression) or batch-mean min(1, SNR(t)) (eps)
  targets     : z0 = (AE-v1.encode(hole-filled GT) - mean) / std  (cached or online; identical preprocessing)
  EMA         : decay 0.999 from --ema_start; validation uses EMA weights
Validation every --val_every steps on a fixed validation subset (EMA): DDIM-1, DDIM-5 and zero-radar DDIM-1 ->
per-frame OR metrics (radar_ldm.metrics, static band crop, tau 0.5) saved as CSV; latent validation loss at fixed t.
Early checks (first 500 steps) -> early_checks.json. Checkpoints: latest every --ckpt_every, kept every --keep_every.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm import diffusion as D  # noqa: E402
from radar_ldm.data import RadarLidarLatentData  # noqa: E402
from radar_ldm.geometry import RANGE_MAX_M, spherical_rays  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.losses import normal_loss, occupancy_losses, range_huber, truncated_chamfer  # noqa: E402
from radar_ldm.metrics import elevation_bands, frame_metrics  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser, param_count  # noqa: E402
from radar_ldm.obs_mask_io import ObsMaskStore  # noqa: E402
from radar_ldm.temporal import TemporalRadarLatentDenoiser, TemporalRadarLidarLatentData, write_temporal_manifest  # noqa: E402
from radar_ldm.xla_compat import patch_strided_convs  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mem_guard as MG  # noqa: E402
from mem_guard import baseline_decision  # noqa: E402  (moved verbatim from this file with the BASELINE_* constants)

GEOM_W = {"bce": 1.0, "tversky": 1.0, "range_huber": 5.0, "normal": 0.2, "chamfer": 0.1}
VAL_T = (50, 250, 500, 750, 950)


def get_args():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--masks", "--ae", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--latent_cache", default=None)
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
    ap.add_argument("--ckpt_every", type=int, default=2500)
    ap.add_argument("--keep_every", type=int, default=5000)
    ap.add_argument("--val_every", type=int, default=2500)
    ap.add_argument("--val_subset", type=int, default=512)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--host_procs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile_cache", default=None)
    ap.add_argument("--guard_baseline_after_ema", action="store_true",
                    help="memory-guard timing (post-hoc change approved 2026-11-13, Batch E1 recovery): initialise the "
                         "30 GB decline baseline once, at the first logged step >= max(start+1000, ema_start+200) at which "
                         "no new XLA compile happened in the last log interval and available RAM moved <= 2 GB; stop "
                         "(checkpoint) if not stable within 1000 steps of that target. Default off = original timing "
                         "(baseline at start+1000). Threshold (30 GB), 20 GB floor and NaN guard unchanged. "
                         "Alias for --guard_version v1-ema.")
    ap.add_argument("--guard_version", default=None, choices=list(MG.GUARD_VERSIONS),
                    help="memory-guard baseline rule. v1 (default when neither flag is given): baseline at start+1000. "
                         "v1-ema: = --guard_baseline_after_ema. v2 (opt-in, 2026-11-15): provisional baseline after the "
                         "first 3 consecutive stable logged intervals (no new compile, |d avail| <= 2 GB) at/after "
                         "max(start+1000, ema_start+200), = max avail over that window; then for 2000 steps it may only "
                         "rise, to a level held at two consecutive stable logged steps; then frozen; never decreases; "
                         "not stable within 1000 steps -> GUARD_BASELINE_NOT_STABLE; every compile logged (xla_compile). "
                         "30 GB decline threshold, 20 GB floor (every logged step) and NaN guard unchanged in all versions.")
    ap.add_argument("--opt_device_scalars", action="store_true",
                    help="AdamW(capturable=True) with the learning rate as a device tensor (host->device copy each step). "
                         "Same AdamW update; removes the per-step Python scalars whose float32 values occasionally "
                         "coincide (torch_xla shares one device buffer for equal scalars) or become exactly 1.0 (baked "
                         "as a constant) - each such step changes the graph and forces a mid-run XLA compile "
                         "(steps 6212, 12779, 16628 under this schedule; Batch D guard stop). Added 2026-11-11.")
    ap.add_argument("--limit_train", type=int, default=None)
    # POST-TEST SUPPLEMENTARY (2026-11-16): temporal multi-frame conditioning (proposal optional requirement).
    # Default 1 = single-frame model, code path unchanged.
    ap.add_argument("--temporal_frames", type=int, default=1, help="K causal frames {t, t-1, ..} (radar_ldm/temporal.py)")
    ap.add_argument("--temporal_mode", default="aligned", choices=["aligned", "noalign", "repeat", "single"])
    ap.add_argument("--frame_dropout", type=float, default=0.2, help="per past frame, training only (temporal)")
    ap.add_argument("--temporal_gather", default="elem", choices=["elem", "rows", "input"],
                    help="past-frame alignment: elem = 2026-11-18 run, rows = same values with a row gather, "
                         "input = past radar CUBES aligned on the CPU by the data loader (no gather on the device)")
    a = ap.parse_args()
    a.guard_version = MG.resolve_guard_version(a.guard_version, a.guard_baseline_after_ema)
    a.guard_baseline_after_ema = a.guard_version == "v1-ema"  # the v1 / v1-ema code below reads this flag
    if a.opt_device_scalars and a.device != "xla":
        raise SystemExit("--opt_device_scalars needs --device xla (capturable AdamW is not supported on the CPU device)")
    if a.device == "xla" and a.batch < 32:
        raise SystemExit("batch < 32 not validated on TPU")
    if a.val_subset % a.batch:
        raise SystemExit("--val_subset must be a multiple of --batch (fixed frame list, drop_last)")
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
        import torch_xla.debug.metrics as met
        import torch_xla.distributed.parallel_loader as pl
        if cache:
            try:
                import torch_xla.runtime as xr
                xr.initialize_cache(cache, readonly=False)
            except Exception as e:
                print("compile cache unavailable:", repr(e), flush=True)
        compiles = lambda: (met.metric_data("CompileTime") or [0])[0]  # noqa: E731
        return xm.xla_device(), xm.mark_step, xm.wait_device_ops, lambda dl, d: pl.MpDeviceLoader(dl, d), xm.save, compiles
    noop = lambda: None  # noqa: E731
    return torch.device("cpu"), noop, noop, lambda dl, d: dl, torch.save, lambda: 0


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    p = min(1.0, (step - a.warmup) / max(1, a.max_steps - a.warmup))
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


LOG_EVERY = 100  # training-record cadence (also steps 1, 10, 50); a constant only so CPU tests can shorten it


def host_mem():
    """Host RAM telemetry: MemAvailable (GB) and number of processes sharing our command line (loader workers)."""
    avail = 0.0
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1]) / 1e6
    me = open(f"/proc/{os.getpid()}/cmdline", "rb").read()
    n = 0
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if open(f"/proc/{d}/cmdline", "rb").read() == me:
                    n += 1
            except OSError:
                pass
    return round(avail, 2), n


def proc_rss_gb():
    """RSS of this process and of all processes sharing its command line (loader workers, host pool)."""
    me = open(f"/proc/{os.getpid()}/cmdline", "rb").read()
    own = kids = 0.0
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if open(f"/proc/{d}/cmdline", "rb").read() != me:
                    continue
                kb = next(int(l.split()[1]) for l in open(f"/proc/{d}/status") if l.startswith("VmRSS:"))
            except (OSError, StopIteration):
                continue
            if int(d) == os.getpid():
                own = kb / 1e6
            else:
                kids += kb / 1e6
    return round(own, 2), round(kids, 2)


CACHE_CODE = ["radar_ldm/models.py", "radar_ldm/diffusion.py", "radar_ldm/losses.py", "radar_ldm/geometry.py",
              "radar_ldm/xla_compat.py", "radar_ldm/lidar_ae.py", "scripts/train_ldm.py", "radar_ldm/temporal.py"]
CACHE_ARGS = ["width", "mode", "schedule", "param", "batch", "precision", "elev_collapse", "val_subset", "device",
              "opt_device_scalars", "temporal_frames", "temporal_mode", "temporal_gather"]


def compile_cache_manifest(a):
    """Everything that can change a compiled graph or the executable format. The XLA persistent cache already keys
    each entry by the HLO fingerprint (a stale entry cannot be used for a different graph); this key additionally
    isolates software versions and code, so a mismatch starts an empty cache instead of loading incompatible files."""
    from importlib import metadata
    vers = {}
    for pkg in ("torch", "torch_xla", "libtpu", "libtpu-nightly"):
        try:
            vers[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    root = Path(__file__).resolve().parents[1]
    code = {f: sha256(root / f) for f in CACHE_CODE}
    m = {"versions": vers, "code_sha256": code, "args": {k: getattr(a, k) for k in CACHE_ARGS}}
    m["key"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]
    return m


def compile_cache_restore(a, man):
    """Copy the bucket cache for exactly this key into the local cache dir (before XLA initialises the cache)."""
    if not (a.compile_cache and a.sync_dir):
        return {"restored_files": 0, "reason": "no cache dir or sync dir"}
    src = Path(a.sync_dir) / "xla_cache" / man["key"]
    others = sorted(p.name for p in (Path(a.sync_dir) / "xla_cache").glob("*") if p.name != man["key"]) \
        if (Path(a.sync_dir) / "xla_cache").exists() else []
    if not (src / "manifest.json").exists():
        return {"restored_files": 0, "key": man["key"], "reason": "no cache for this key", "other_keys_ignored": others}
    stored = json.loads((src / "manifest.json").read_text())
    if {k: stored.get(k) for k in ("versions", "code_sha256", "args")} != {k: man[k] for k in ("versions", "code_sha256", "args")}:
        return {"restored_files": 0, "key": man["key"], "reason": "manifest mismatch (invalidated)"}
    dst = Path(a.compile_cache)
    dst.mkdir(parents=True, exist_ok=True)
    n = b = 0
    for f in src.iterdir():
        if f.name != "manifest.json" and f.is_file():
            shutil.copyfile(f, dst / f.name)
            n, b = n + 1, b + f.stat().st_size
    return {"restored_files": n, "restored_MB": round(b / 1e6, 1), "key": man["key"], "reason": "restored", "other_keys_ignored": others}


def compile_cache_save(a, man):
    """Copy new local cache entries to the bucket (atomic per file); write the manifest last."""
    if not (a.compile_cache and a.sync_dir) or not Path(a.compile_cache).exists():
        return 0
    dst = Path(a.sync_dir) / "xla_cache" / man["key"]
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in Path(a.compile_cache).iterdir():
        if f.is_file() and not (dst / f.name).exists():
            shutil.copyfile(f, dst / (f.name + ".tmp"))
            os.replace(dst / (f.name + ".tmp"), dst / f.name)
            n += 1
    (dst / "manifest.json.tmp").write_text(json.dumps(man, indent=2))
    os.replace(dst / "manifest.json.tmp", dst / "manifest.json")
    return n


def cache_counters():
    try:
        import torch_xla.debug.metrics as met
        return {n: met.counter_value(n) for n in met.counter_names() if "PersistentCache" in n or n == "UncachedCompile"}
    except ImportError:
        return {}


def mem_phase(name):
    avail, procs = host_mem()
    own, kids = proc_rss_gb()
    return {"phase": name, "t": round(time.time(), 1), "avail_GB": avail, "procs": procs, "rss_main_GB": own, "rss_workers_GB": kids}


def release_host_memory():
    """Drop Python garbage and return freed heap pages to the OS (glibc malloc_trim). Diagnostic + cleanup only:
    it cannot free memory that is still referenced, so it never hides a real leak."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


_POOL = {}


def _host_metrics(job):
    """Runs in a host worker: per-frame OR metrics with labels from obsmask_v1."""
    seq, fid, prob, rng_m, gr, go, mask_root, cfg = job
    if "store" not in _POOL:
        _POOL["store"] = ObsMaskStore(mask_root)
        _POOL["band"] = _POOL["store"].static_band_any
        _POOL["bands"] = elevation_bands(_POOL["band"])
        _POOL["far"] = {}
    st = _POOL["store"]
    lab = st.label(seq, fid)
    if seq not in _POOL["far"]:
        _POOL["far"][seq] = np.load(Path(mask_root) / f"{seq}.npz")["far_bits"]
    idx, _, _ = st._seq(seq)
    far = np.unpackbits(_POOL["far"][seq][idx[fid]])[: 128 * 512].reshape(128, 512).astype(bool)
    m = frame_metrics(prob, rng_m, go, gr, lab == 2, st.hole(seq, fid), far, _POOL["band"], 0.5, _POOL["bands"])
    return {"config": cfg, "sequence": seq, "frame": fid, **m}


# radar input helpers: a tensor (single-frame; identical to the previous inline code) or a temporal dict
def r_float(r):
    return {**r, "radar": r["radar"].float()} if isinstance(r, dict) else r.float()


def r_zero(r):
    return {**r, "radar": torch.zeros_like(r["radar"])} if isinstance(r, dict) else torch.zeros_like(r)


def r_to(r, dev):
    return {k: v.to(dev) for k, v in r.items()} if isinstance(r, dict) else r.to(dev)


def r_cat(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]} if isinstance(parts[0], dict) else torch.cat(parts)


def r_index(r, ix):
    return {k: v[ix] for k, v in r.items()} if isinstance(r, dict) else r[ix]


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_man = compile_cache_manifest(a) if a.compile_cache else None
    cache_restore = compile_cache_restore(a, cache_man) if cache_man else None
    print(json.dumps({"compile_cache": cache_restore}), flush=True)
    dev, sync, wait, wrap, save, compiles = device_tools(a.device, a.compile_cache)
    use_bf16 = a.precision == "bf16"
    autocast = lambda: torch.autocast(a.device if a.device == "xla" else "cpu", dtype=torch.bfloat16, enabled=use_bf16)  # noqa: E731

    ae_sha = sha256(a.ae)
    payload = torch.load(a.ae, map_location="cpu", weights_only=False)
    ae = LidarAutoencoder.load(a.ae)
    ae.requires_grad_(False)
    ae.eval()
    ae_checksum0 = float(sum(p.double().abs().sum() for p in ae.parameters()))
    ae = ae.to(dev)
    stats = payload["latent_stats"]
    if a.latent_cache:
        cm = json.load(open(Path(a.latent_cache) / "latent_cache_manifest.json"))
        if cm["ae_sha256"] != ae_sha:
            raise SystemExit("latent cache was built with a different AE checkpoint")
    mu = torch.tensor(stats["mean"]).view(1, 4, 1, 1).to(dev)
    sd = torch.tensor(stats["std"]).view(1, 4, 1, 1).to(dev)
    band = np.load(Path(a.masks) / "static_fov.npz")["band_any"]
    lat_rows = [bool(band[8 * r:8 * r + 8].any()) for r in range(16)]
    lat_w = torch.tensor(lat_rows, dtype=torch.float32).view(1, 1, 16, 1).to(dev)
    rays = spherical_rays(device=dev)
    sched = D.make_schedule(a.schedule, 1000)
    abar = sched["alpha_bar"].to(dev)

    if a.temporal_frames > 1:
        model = TemporalRadarLatentDenoiser(width=a.width, mode=a.mode, K=a.temporal_frames, gather=a.temporal_gather)
    else:
        model = RadarLatentDenoiser(width=a.width, mode=a.mode)
    n_patch = patch_strided_convs(model, skip=[model.encoder.enc[0][0]]) if a.device == "xla" else 0
    model = model.to(dev)
    ema = [p.detach().clone() for p in model.parameters()]
    lr_t = None
    if a.opt_device_scalars:
        lr_t = torch.tensor(lr_at(0, a), dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_t, weight_decay=a.wd, capturable=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    if a.temporal_frames > 1:
        train = TemporalRadarLidarLatentData(a.data, a.masks, "train", a.latent_cache, K=a.temporal_frames,
                                             mode=a.temporal_mode, frame_dropout=a.frame_dropout,
                                             warp_space="input" if a.temporal_gather == "input" else "feature")
    else:
        train = RadarLidarLatentData(a.data, a.masks, "train", a.latent_cache, elev_collapse=a.elev_collapse)
    if a.limit_train:
        train.frames = train.frames[: a.limit_train]
    if a.temporal_frames > 1:
        val = TemporalRadarLidarLatentData(a.data, a.masks, "validation", a.latent_cache, K=a.temporal_frames,
                                           mode=a.temporal_mode, frame_dropout=0.0, subset=a.val_subset,
                                             warp_space="input" if a.temporal_gather == "input" else "feature")
    else:
        val = RadarLidarLatentData(a.data, a.masks, "validation", a.latent_cache, subset=a.val_subset, elev_collapse=a.elev_collapse)
    val.frames = val.frames[: a.val_subset]
    mk = lambda ds, sh: DataLoader(ds, batch_size=a.batch, shuffle=sh, drop_last=True, num_workers=a.workers,  # noqa: E731
                                   persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None,
                                   generator=torch.Generator().manual_seed(a.seed))
    run_meta = {"run_id": a.run_id or out.name, "job": a.job, "git_sha": a.git_sha, "config": vars(a),
                "env": {"python": platform.python_version(), "torch": torch.__version__, "host": platform.node(),
                        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                "params_M": {"encoder": param_count(model.encoder) / 1e6, "denoiser": param_count(model.denoiser) / 1e6},
                "ae": {"path": a.ae, "sha256": ae_sha, "latent_stats": stats},
                "targets": "latent cache" if a.latent_cache else "online AE-v1 encode", "latent_cache": a.latent_cache,
                "dataset_manifest_sha256": sha256(Path(a.data) / "manifest.json"),
                "obsmask_manifest_sha256": sha256(Path(a.masks) / "obs_mask_manifest.json"),
                "loss": {"lambda_latent": a.lambda_latent, "geometry": GEOM_W, "latent_rows_in_band": lat_rows,
                         "eps_geometry_weight": "batch-mean min(1, SNR(t))" if a.param == "eps" else "1"},
                "ema": {"decay": a.ema, "start": a.ema_start}, "xla_compat_patched_layers": n_patch,
                "train_frames": len(train), "val_frames": len(val), "val_frames_list": val.frames, "events": [],
                "compile_cache": {"manifest": cache_man, "restore": cache_restore}}
    if a.mode == "diffusion":
        run_meta["schedule"] = {"name": a.schedule, "T": 1000, "param": a.param}
        if a.temporal_frames > 1:  # POST-TEST SUPPLEMENTARY temporal run: past-frame validity statistics
            run_meta["temporal"] = {"K": a.temporal_frames, "mode": a.temporal_mode, "frame_dropout": a.frame_dropout,
                                    "poses": "ColoRadar ground-truth (oracle) world_from_radar",
                                    "train_validity": write_temporal_manifest(train, out / "temporal_train.json"),
                                    "val_validity": write_temporal_manifest(val, out / "temporal_val.json")}
    step = 0
    ck = out / "ckpt_latest.pt"
    if not ck.exists() and a.sync_dir and (Path(a.sync_dir) / "ckpt_latest.pt").exists():
        for n in ("ckpt_latest.pt", "train_log.jsonl"):
            if (Path(a.sync_dir) / n).exists():
                shutil.copyfile(Path(a.sync_dir) / n, out / n)
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if a.opt_device_scalars:  # the saved groups may come from a non-capturable optimizer (e.g. Batch D J6 at 6300)
            for gp in opt.param_groups:
                gp["lr"], gp["capturable"] = lr_t, True
            for s_ in opt.state.values():
                s_["step"] = s_["step"].detach().to(device=dev, dtype=torch.float32)
        for e, v in zip(ema, st["ema"]):
            e.copy_(v.to(dev))
        step = st["step"]
        if "rng" in st:  # older checkpoints (J4 segment 1) did not store RNG state -> documented non-bitwise resume
            torch.set_rng_state(st["rng"]["torch"])
            np.random.set_state(st["rng"]["numpy"])
        run_meta["events"].append({"event": "resumed", "step": step, "rng_restored": "rng" in st})
    meta_name = "run_meta.json" if step == 0 else f"run_meta_resume{step}.json"  # never overwrite the original
    early_name = "early_checks.json" if step == 0 else f"early_checks_resume{step}.json"
    start_step = step
    (out / meta_name).write_text(json.dumps(run_meta, indent=2))
    persist(out, a.sync_dir, [meta_name])
    log_f = open(out / "train_log.jsonl", "a")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(json.dumps(rec), flush=True)

    def target(lat):
        if a.latent_cache:
            return (lat - mu) / sd
        with torch.no_grad():
            return (ae.encode(lat[:, :1], lat[:, 1:]) - mu) / sd

    def geometry(x0_hat, gr, go, va):
        lo, rg = ae.decode(x0_hat * sd + mu)
        lo, rg = lo.float(), rg.float()
        bce, tv = occupancy_losses(lo, go, va)
        return {"bce": bce, "tversky": tv, "range_huber": range_huber(rg, gr, go),
                "normal": normal_loss(rg, gr, go, rays), "chamfer": truncated_chamfer(lo, rg, gr, go, va, rays)}

    def checkpoint(tag):
        name = f"ckpt_{tag}.pt"
        save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step,
              "config": model.config_dict(), "args": vars(a), "ae_sha256": ae_sha,
              "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}}, str(out / (name + ".tmp")))
        os.replace(out / (name + ".tmp"), out / name)
        persist(out, a.sync_dir, [name, "train_log.jsonl"])
        if cache_man:
            log({"step": step, "event": "compile_cache_saved", "new_files": compile_cache_save(a, cache_man),
                 "counters": cache_counters()})

    pool = Pool(a.host_procs)
    train_loader = wrap(mk(train, True), dev)  # created ONCE and re-iterated every epoch (J4 OOM fix)
    _seqs = np.array([s_ for s_, _ in val.frames])
    _rng = np.random.default_rng(0)
    donors = [int(_rng.choice(np.where(_seqs != s_)[0])) for s_ in _seqs]  # radar from another validation sequence
    run_meta["val_shuffle_donors"] = donors
    # Validation data (Gate C memory fix): the fixed validation subset (512 frames, ~1.4 GB) is read ONCE, in the main
    # process (no worker processes), and kept in host RAM. Every config, including shuffled radar (donor radar taken
    # from the same cached tensors), iterates it. Same frames, order, batches and donors as before.
    val_mem = {}
    mem_hist = []  # avail GB just before each validation (per-cycle drift diagnostics)

    def val_batches():
        if not val_mem:
            dl = DataLoader(val, batch_size=a.batch, shuffle=False, drop_last=True, num_workers=0)
            parts = list(dl)
            val_mem["batches"] = parts
            val_mem["radar_all"] = r_cat([p[0] for p in parts])  # [N,2,128,32,128] fp16 (temporal: dict), row i = frame i
            val_mem["bytes"] = sum(t.numel() * t.element_size() for p in parts for t in p if torch.is_tensor(t))
            log({"step": step, "event": "val_cache_built", "frames": int((val_mem["radar_all"]["radar"] if isinstance(val_mem["radar_all"], dict) else val_mem["radar_all"]).shape[0]),
                 "host_GB": round(val_mem["bytes"] / 1e9, 3)})
        return val_mem["batches"]

    @torch.no_grad()
    def validate():
        t_v = time.time()
        live = [p.detach().clone() for p in model.parameters()]
        for p, e in zip(model.parameters(), ema):
            p.copy_(e)
        model.eval()
        cfgs = [("ddim1", 1, "correct"), ("ddim5", 5, "correct"), ("ddim1_zero_radar", 1, "zero"),
                ("ddim1_shuffle_radar", 1, "shuffle")] if a.mode == "diffusion" \
            else [("regression", 1, "correct"), ("regression_zero_radar", 1, "zero"), ("regression_shuffle_radar", 1, "shuffle")]
        jobs, vloss, n_b = [], {t: 0.0 for t in VAL_T}, 0
        phases = [mem_phase("val_start")]
        batches = val_batches()
        for name, n, rmode in cfgs:
            g = torch.Generator().manual_seed(1234)  # identical initial noise for every config (matched comparison)
            for radar, lat, gr, go, va, idx in batches:
                if rmode == "zero":
                    radar = r_zero(radar)
                elif rmode == "shuffle":
                    radar = r_index(val_mem["radar_all"], torch.as_tensor([donors[int(i)] for i in idx]))
                radar, lat, gr, go, va = (r_to(x, dev) for x in (radar, lat, gr, go, va))
                z0 = target(lat)
                with autocast():
                    feats = model.encode_radar(r_float(radar))
                    noise = torch.randn(z0.shape, generator=g).to(dev)
                    if a.mode == "regression":
                        z = model.denoise(noise, torch.zeros(z0.shape[0], dtype=torch.long, device=dev), feats)
                    else:
                        z = D.ddim_sample(lambda zt, t: model.denoise(zt, t, feats), sched, tuple(z0.shape), a.param,
                                          dev, n, noise=noise, step_hook=lambda *_: sync())
                    lo, rg = ae.decode(z.float() * sd + mu)
                    if name == cfgs[0][0] and a.mode == "diffusion":  # latent validation loss at fixed t (x0 space)
                        for tv in VAL_T:
                            t = torch.full((z0.shape[0],), tv, device=dev, dtype=torch.long)
                            ab = abar[t].view(-1, 1, 1, 1)
                            outp = model.denoise(ab.sqrt() * z0 + (1 - ab).sqrt() * noise, t, feats).float()
                            x0h = outp if a.param == "x0" else (ab.sqrt() * z0 + (1 - ab).sqrt() * noise - (1 - ab).sqrt() * outp) / ab.sqrt()
                            vloss[tv] += float((((x0h - z0) ** 2) * lat_w).mean().cpu() / lat_w.mean().cpu())
                        n_b += 1
                sync()
                prob = torch.sigmoid(lo.float()).cpu().numpy()[:, 0]
                rng = rg.float().clamp(0, 1).cpu().numpy()[:, 0] * RANGE_MAX_M
                grn, gon = gr.cpu().numpy()[:, 0] * RANGE_MAX_M, go.cpu().numpy()[:, 0] > 0.5
                for k, i in enumerate(idx.cpu().numpy().tolist()):
                    s, f = val.frames[i]
                    jobs.append((s, f, prob[k], rng[k], grn[k], gon[k], a.masks, name))
            phases.append(mem_phase(f"after_{name}"))
        rows = pool.map(_host_metrics, jobs, chunksize=8)
        del jobs
        phases.append(mem_phase("after_host_metrics"))
        for p, l in zip(model.parameters(), live):
            p.copy_(l)
        del live
        model.train()
        fn = f"val_step{step:06d}.csv"
        keys = sorted({k for r in rows for k in r})
        with open(out / fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        persist(out, a.sync_dir, [fn])
        summ = {}
        for name, _, _ in cfgs:
            rr = [r for r in rows if r["config"] == name]
            g = lambda k: [r[k] for r in rr if k in r and r[k] == r[k]]  # noqa: E731
            tp, fp, fn_ = (sum(r[k] for r in rr) for k in ("OR_IoU_tp", "OR_IoU_fp", "OR_IoU_fn"))
            summ[name] = {"OR_IoU_micro": tp / max(1, tp + fp + fn_), "OR_CD": float(np.mean(g("OR_CD"))),
                          "OR_F025": float(np.mean(g("OR_F"))), "OR_HD95": float(np.mean(g("OR_HD95"))),
                          "range_MAE_m": float(np.mean(g("range_MAE_m"))), "range_err_p95_m": float(np.mean(g("range_err_p95_m"))),
                          "UPF": float(np.mean(g("UPF"))), "empty_rate": float(np.mean(g("OR_failure"))), "frames": len(rr)}
        if n_b:
            summ["val_latent_mse_x0_by_t"] = {str(t): v / n_b for t, v in vloss.items()}
        summ["val_seconds"] = time.time() - t_v
        summ["ae_checksum_unchanged"] = abs(float(sum(p.detach().double().abs().sum().cpu() for p in ae.parameters())) - ae_checksum0) < 1e-6 * ae_checksum0
        del rows
        phases.append(mem_phase("before_cleanup"))
        release_host_memory()
        phases.append(mem_phase("after_cleanup"))
        # Diagnostics only (guards unchanged): memory retained by this validation cycle, and drift between cycles
        # measured at the same phase (just before validation).
        prev = mem_hist[-1] if mem_hist else None
        mem_hist.append(phases[0]["avail_GB"])
        log({"step": step, "event": "val_mem", "phases": phases,
             "retained_by_cycle_GB": round(phases[0]["avail_GB"] - phases[-1]["avail_GB"], 2),
             "transient_peak_GB": round(phases[0]["avail_GB"] - min(p["avail_GB"] for p in phases), 2),
             "pre_val_drift_vs_prev_cycle_GB": None if prev is None else round(prev - phases[0]["avail_GB"], 2),
             "compiles_total": compiles(), "cache_counters": cache_counters()})
        summ["mem_retained_by_cycle_GB"] = round(phases[0]["avail_GB"] - phases[-1]["avail_GB"], 2)
        return summ

    early = {"checks": {}}

    def early_check(name, ok, detail):
        early["checks"][name] = {"ok": bool(ok), "detail": detail}
        (out / early_name).write_text(json.dumps(early, indent=2, default=str))
        persist(out, a.sync_dir, [early_name])

    early_check("ae_frozen_requires_grad_false", all(not p.requires_grad for p in ae.parameters()), "AE parameters")
    early_check("same_ae_and_preprocessing_train_val", train.cache_root == val.cache_root,
                {"ae_sha256": ae_sha, "targets": run_meta["targets"]})
    early_check("latent_rows_mask", sum(lat_rows) > 0, {"rows_in_band": [i for i, r in enumerate(lat_rows) if r]})

    # v2 memory guard (opt-in): one instance per process; the floor (below) and NaN guard are shared by all versions
    guard = MG.MemGuard("v2", start_step, a.ema_start) if a.guard_version == "v2" else None
    t0, tl, ns = time.time(), time.time(), 0
    comp_marks = {}
    last_val = (-1, None)
    done = step >= a.max_steps
    while not done:
        for radar, lat, gr, go, va, idx in train_loader:
            if lr_t is not None:  # host->device tensor copy: never a cached/shared or constant scalar
                lr_t.copy_(torch.tensor(lr_at(step, a), dtype=torch.float32))
            else:
                for gp in opt.param_groups:
                    gp["lr"] = lr_at(step, a)
            z0 = target(lat)
            b = z0.shape[0]
            with autocast():
                feats = model.encode_radar(r_float(radar))
                if a.mode == "regression":
                    t = torch.full((b,), 999, device=dev, dtype=torch.long)
                    noise = torch.zeros_like(z0)
                    x0_hat = model.denoise(z0, t, feats).float()
                    lat_l = (((x0_hat - z0) ** 2) * lat_w).mean() / lat_w.mean()
                    w = None
                else:
                    t = torch.randint(0, 1000, (b,), device=dev)
                    noise = torch.randn_like(z0)
                    ab = abar[t].view(-1, 1, 1, 1)
                    zt = ab.sqrt() * z0 + (1 - ab).sqrt() * noise
                    outp = model.denoise(zt, t, feats).float()
                    lat_l = (((outp - (z0 if a.param == "x0" else noise)) ** 2) * lat_w).mean() / lat_w.mean()
                    x0_hat = outp if a.param == "x0" else ((zt - (1 - ab).sqrt() * outp) / ab.sqrt()).clamp(-6, 6)
                    w = None if a.param == "x0" else torch.clamp(abar[t] / (1 - abar[t]), max=1.0).mean()
                terms = geometry(x0_hat, gr, go, va)
                if w is not None:
                    terms = {k: v * w for k, v in terms.items()}
                loss = a.lambda_latent * lat_l + sum(GEOM_W[k] * v for k, v in terms.items())
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                if step < a.ema_start:
                    torch._foreach_copy_(ema, [p.detach() for p in model.parameters()])
                else:
                    torch._foreach_lerp_(ema, [p.detach() for p in model.parameters()], 1 - a.ema)
            sync()
            step += 1
            ns += 1
            if step == 1:  # masks must change the decoded-geometry loss
                with torch.no_grad():
                    with_v = geometry(x0_hat.detach(), gr, go, va)["bce"]
                    all_v = geometry(x0_hat.detach(), gr, go, torch.ones_like(va))["bce"]
                    early_check("obs_mask_changes_geometry_loss", abs(float(with_v.cpu()) - float(all_v.cpu())) > 1e-7,
                                {"bce_masked": float(with_v.cpu()), "bce_all_pixels": float(all_v.cpu()),
                                 "valid_frac": float(va.mean().cpu())})
            if step in (20, 50, 100, 200, 500):
                comp_marks[step] = compiles()
            if step % LOG_EVERY == 0 or step in (1, 10, 50):
                wait()
                now = time.time()
                rec = {"step": step, "loss": float(loss.detach().cpu()), "latent": float(lat_l.detach().cpu()),
                       **{k: float(v.detach().cpu()) for k, v in terms.items()}, "grad_norm": float(gnorm.cpu()),
                       "t_min": int(t.min().cpu()), "t_max": int(t.max().cpu()), "t_std": float(t.float().std().cpu()),
                       "noise_std": float(noise.std().cpu()), "lr": lr_at(step, a), "s_per_step": (now - tl) / ns,
                       "elapsed_h": (now - t0) / 3600, "compiles_total": compiles()}
                if step >= start_step + 100 and "trim_diag" not in early:  # is post-compile host memory reclaimable?
                    before = mem_phase("before_trim")
                    release_host_memory()
                    early["trim_diag"] = [before, mem_phase("after_trim")]
                    log({"step": step, "event": "post_compile_trim_diag", "phases": early["trim_diag"],
                         "cache_counters": cache_counters()})
                elif step % 500 == 0:
                    release_host_memory()  # return freed heap pages to the OS; cannot free referenced memory
                rec["host_mem_avail_GB"], rec["host_procs"] = host_mem()
                rec["rss_main_GB"], rec["rss_workers_GB"] = proc_rss_gb()
                if a.device == "xla":
                    try:
                        import torch_xla.core.xla_model as xm
                        mi = xm.get_memory_info(dev)
                        rec["tpu_mem_used_GB"] = round(mi.get("bytes_used", 0) / 1e9, 3)
                        rec["tpu_mem_peak_GB"] = round(mi.get("peak_bytes_used", 0) / 1e9, 3)
                    except Exception:
                        pass
                early.setdefault("mem_hist", []).append((step, rec["host_mem_avail_GB"], rec["compiles_total"]))
                if guard is not None:  # --guard_version v2 (the v1 / v1-ema code below is skipped)
                    g_evs, g_stop = guard.update(step, rec["host_mem_avail_GB"], rec["compiles_total"], rec["rss_main_GB"],
                                                 rec["rss_workers_GB"], rec["host_procs"])
                    for ev in g_evs:
                        log(ev)
                    if guard.baseline is not None:
                        early["mem_baseline_GB"] = guard.baseline
                    if g_stop is not None:
                        checkpoint("latest")
                        log(g_stop)
                        raise RuntimeError(f"{g_stop['event']} at step {step}")
                elif "mem_baseline_GB" not in early:
                    act, binfo = baseline_decision(step, start_step, a.ema_start, early["mem_hist"], a.guard_baseline_after_ema)
                    if a.guard_baseline_after_ema and step >= start_step + MG.BASELINE_WARMUP_STEPS - 100:  # initialisation trace (approved request)
                        log({"step": step, "event": "mem_init_trace", "decision": act, "avail_GB": rec["host_mem_avail_GB"],
                             "rss_main_GB": rec["rss_main_GB"], "rss_workers_GB": rec["rss_workers_GB"],
                             "procs": rec["host_procs"], "compiles_total": rec["compiles_total"], **binfo})
                    if act == "set":
                        early["mem_baseline_GB"] = rec["host_mem_avail_GB"]
                        log({"step": step, "event": "mem_baseline_set", "baseline_GB": rec["host_mem_avail_GB"], **binfo})
                    elif act == "unstable":
                        checkpoint("latest")
                        log({"step": step, "event": "GUARD_BASELINE_NOT_STABLE", "avail_GB": rec["host_mem_avail_GB"], **binfo})
                        raise RuntimeError(f"memory did not stabilise after the EMA compile by step {step}")
                if guard is None and "mem_baseline_GB" in early and rec["host_mem_avail_GB"] < early["mem_baseline_GB"] - 30:
                    checkpoint("latest")
                    log({"step": step, "event": "HOST_MEMORY_DECLINE", "baseline_GB": early["mem_baseline_GB"],
                         "avail_GB": rec["host_mem_avail_GB"], "procs": rec["host_procs"]})
                    raise RuntimeError(f"sustained host-memory decline at step {step}")
                tl, ns = now, 0
                log(rec)
                if rec["host_mem_avail_GB"] < 20:  # never get SIGKILLed again: checkpoint and stop cleanly (resumable)
                    checkpoint("latest")
                    log({"step": step, "event": "HOST_MEMORY_LOW", "avail_GB": rec["host_mem_avail_GB"], "procs": rec["host_procs"]})
                    raise RuntimeError(f"host memory low at step {step}")
                if not math.isfinite(rec["loss"]) or not math.isfinite(rec["grad_norm"]):
                    log({"step": step, "event": "NON_FINITE"})
                    persist(out, a.sync_dir, ["train_log.jsonl"])
                    raise RuntimeError(f"non-finite loss/grad at step {step}")
                if step <= 500:
                    early.setdefault("grad_norms", []).append(rec["grad_norm"])
                    early.setdefault("t_stats", []).append([rec["t_min"], rec["t_max"], rec["t_std"]])
                    early.setdefault("s_per_step", []).append(rec["s_per_step"])
            if step == 500:
                gn = early["grad_norms"]
                early_check("losses_finite_first_500", True, "guard active every logged step")
                early_check("grad_norm_finite_nonzero", all(math.isfinite(g) and g > 0 for g in gn), gn)
                ts = early["t_stats"]
                early_check("timesteps_and_noise_vary", a.mode == "regression" or all(s[2] > 100 for s in ts), ts)
                early_check("no_recompilation_steps_100_to_500", comp_marks.get(500, 0) == comp_marks.get(100, 0), comp_marks)
                early_check("fp32_step_time_measured", True, {"s_per_step_last": early["s_per_step"][-1]})
            if step % a.ckpt_every == 0:
                checkpoint("latest")
            if step % a.keep_every == 0:
                checkpoint(f"step{step}")
            if step % a.val_every == 0:
                r = {"step": step, "val": validate()}
                last_val = (step, r["val"])
                log(r)
                if step == a.val_every:
                    early_check("ae_unchanged_after_training", r["val"]["ae_checksum_unchanged"], "parameter checksum")
            if step >= a.max_steps or (time.time() - t0) / 3600 >= a.max_hours:
                done = True
                break
    checkpoint("latest")
    checkpoint("final")
    fv = last_val[1] if last_val[0] == step else validate()  # do not re-validate a step that was just validated
    r = {"step": step, "final_val": fv, "final_val_reused_from_periodic": last_val[0] == step, "train_hours": (time.time() - t0) / 3600}
    log(r)
    (out / "final_metrics.json").write_text(json.dumps(r, indent=2))
    run_meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_meta["ckpt_final_sha256"] = sha256(out / "ckpt_final.pt")
    (out / meta_name).write_text(json.dumps(run_meta, indent=2))
    persist(out, a.sync_dir, ["final_metrics.json", meta_name, "ckpt_final.pt", "train_log.jsonl", early_name])
    pool.close()
    print(json.dumps({"FINAL": r}), flush=True)


if __name__ == "__main__":
    main()
