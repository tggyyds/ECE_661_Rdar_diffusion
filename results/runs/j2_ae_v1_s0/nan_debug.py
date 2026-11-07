import sys, math, torch
sys.path.insert(0, "/home/yiwei_tang/radar_ldm"); sys.path.insert(0, "/home/yiwei_tang/radar_ldm/scripts")
from torch.utils.data import DataLoader
import torch_xla.core.xla_model as xm, torch_xla.distributed.parallel_loader as pl
from radar_ldm.data import LidarAEData
from radar_ldm.lidar_ae import LidarAutoencoder
from radar_ldm.losses import occupancy_losses, range_huber, normal_loss
from radar_ldm.geometry import spherical_rays
from radar_ldm.xla_compat import patch_strided_convs
v = sys.argv[1]; torch.manual_seed(0); dev = xm.xla_device()
ds = LidarAEData("/home/yiwei_tang/data/coloradar_cascade_full_power_doppler_sync60ms", "/home/yiwei_tang/data/coloradar_cascade_obsmask_v1", "train")
dl = pl.MpDeviceLoader(DataLoader(ds, batch_size=32, shuffle=True, drop_last=True, num_workers=8, generator=torch.Generator().manual_seed(0)), dev)
ae = LidarAutoencoder(); patch_strided_convs(ae); ae = ae.to(dev); rays = spherical_rays(device=dev)
opt = torch.optim.AdamW(ae.parameters(), lr=2e-4, weight_decay=0.01)
for step, (ir, io, gr, go, va) in enumerate(dl, 1):
    for g in opt.param_groups: g["lr"] = 2e-4 * min(1, step / 500)
    ctx = torch.autocast("xla", dtype=torch.bfloat16, enabled=(v != "fp32"))
    with ctx:
        lo, rg = ae(ir, io)[:2]
    bce, tv = occupancy_losses(lo, go, va); hub = range_huber(rg, gr, go)
    nrm = normal_loss(rg, gr, go, rays) if v != "no_normal" else torch.zeros((), device=dev)
    loss = bce + tv + 5 * hub + 0.2 * nrm
    loss.backward(); gn = torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0); opt.step(); opt.zero_grad(); xm.mark_step()
    vals = [float(x.cpu()) for x in (loss, bce, tv, hub, nrm, gn, lo.float().abs().max(), rg.float().min())]
    if step % 10 == 0 or not all(math.isfinite(x) for x in vals):
        print(v, step, ["%.4g" % x for x in vals], flush=True)
    if not all(math.isfinite(x) for x in vals) or step >= 150:
        print("END", v, step); break
