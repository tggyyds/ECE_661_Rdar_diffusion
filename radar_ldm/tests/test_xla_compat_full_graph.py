"""CPU check: the strided-conv rewrite leaves the complete diffusion training graph unchanged (outputs + gradients).

Graph: RadarLatentDenoiser (encoder + Tiny-S) -> frozen AE decode -> latent + all geometry losses.
Run: python -m pytest -q tests/test_xla_compat_full_graph.py
"""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm.geometry import spherical_rays  # noqa: E402
from radar_ldm.lidar_ae import LidarAutoencoder  # noqa: E402
from radar_ldm.losses import normal_loss, occupancy_losses, range_huber, truncated_chamfer  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser  # noqa: E402
from radar_ldm.xla_compat import patch_strided_convs  # noqa: E402


def _loss(model, ae, radar, z0, zt, t, gr, go, va, rays):
    out = model(zt, t, radar)
    lo, rg = ae.decode(out)
    bce, tv = occupancy_losses(lo, go, va)
    torch.manual_seed(7)  # same Chamfer tie-break key in both runs
    return ((out - z0) ** 2).mean() + bce + tv + 5 * range_huber(rg, gr, go) + 0.2 * normal_loss(rg, gr, go, rays) \
        + 0.1 * truncated_chamfer(lo, rg, gr, go, va, rays, k=512), out


def test_full_graph_outputs_and_grads_identical():
    torch.manual_seed(0)
    ref = RadarLatentDenoiser(width=32)
    with torch.no_grad():  # make the zero-init radar injections non-zero so the encoder path is exercised
        for m in ref.denoiser.inj:
            m.weight.normal_(0, 0.02)
    pat = copy.deepcopy(ref)
    n = patch_strided_convs(pat, skip=[pat.encoder.enc[0][0]])
    assert n >= 4
    ae = LidarAutoencoder().eval()
    ae.requires_grad_(False)
    rays = spherical_rays()
    radar = torch.rand(2, 2, 128, 32, 128)
    z0, noise = torch.randn(2, 4, 16, 64), torch.randn(2, 4, 16, 64)
    t = torch.tensor([10, 900])
    zt = 0.7 * z0 + 0.71 * noise
    go = (torch.rand(2, 1, 128, 512) > 0.85).float()
    gr = torch.rand(2, 1, 128, 512) * go
    va = torch.clamp(go + (torch.rand_like(go) > 0.9).float(), max=1)
    l1, o1 = _loss(ref, ae, radar, z0, zt, t, gr, go, va, rays)
    l2, o2 = _loss(pat, ae, radar, z0, zt, t, gr, go, va, rays)
    assert torch.allclose(o1, o2, atol=1e-5), float((o1 - o2).abs().max())
    assert abs(float(l1) - float(l2)) < 1e-5
    l1.backward()
    l2.backward()
    worst = 0.0
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), pat.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and torch.isfinite(p1.grad).all()
        worst = max(worst, float((p1.grad - p2.grad).abs().max() / (p1.grad.abs().max() + 1e-12)))
    assert worst < 1e-4, worst
    assert all(p.grad is None for p in ae.parameters())  # frozen AE receives no gradient
