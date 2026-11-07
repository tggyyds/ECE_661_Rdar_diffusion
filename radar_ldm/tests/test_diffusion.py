"""CPU unit tests for radar_ldm.diffusion (run: python -m pytest -q tests/test_diffusion.py).

Reference implementation: diffusers DDPMScheduler / DDIMScheduler (same beta definitions).
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_ldm import diffusion as D  # noqa: E402

diffusers = pytest.importorskip("diffusers")


def test_schedules_match_diffusers():
    lin = D.make_schedule("linear")
    ref = diffusers.DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02)
    assert torch.allclose(lin["alpha_bar"], ref.alphas_cumprod.float(), atol=1e-6)
    cos = D.make_schedule("cosine")
    refc = diffusers.DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    assert torch.allclose(cos["beta"], refc.betas.float(), atol=1e-6)


def test_q_sample_moments():
    s = D.make_schedule("cosine")
    z0 = torch.full((20000, 1), 0.7)
    t = torch.full((20000,), 500, dtype=torch.long)
    zt = D.q_sample(s, z0, t, torch.randn(20000, 1, generator=torch.Generator().manual_seed(0)))
    ab = s["alpha_bar"][500]
    assert abs(zt.mean() - ab.sqrt() * 0.7) < 0.02
    assert abs(zt.var() - (1 - ab)) < 0.02


def test_x0_eps_roundtrip():
    s = D.make_schedule("linear")
    z0, eps = torch.randn(4, 4, 16, 64), torch.randn(4, 4, 16, 64)
    t = torch.tensor([0, 10, 500, 999])
    zt = D.q_sample(s, z0, t, eps)
    assert torch.allclose(D.x0_from_eps(s, zt, t, eps), z0, atol=2e-3)
    assert torch.allclose(D.eps_from_x0(s, zt, t, z0), eps, atol=2e-3)


@pytest.mark.parametrize("name,beta", [("linear", "linear"), ("cosine", "squaredcos_cap_v2")])
def test_ddpm_step_matches_diffusers(name, beta):
    s = D.make_schedule(name)
    ref = diffusers.DDPMScheduler(num_train_timesteps=1000, beta_schedule=beta, beta_start=1e-4, beta_end=0.02,
                                  prediction_type="sample", clip_sample=False, variance_type="fixed_small")
    zt, x0 = torch.randn(2, 4, 16, 64), torch.randn(2, 4, 16, 64)
    for i in (999, 500, 10, 1):
        t = torch.full((2,), i)
        mean = D._g(s["post_c0"], t, zt) * x0 + D._g(s["post_ct"], t, zt) * zt
        g = torch.Generator().manual_seed(1)
        out = ref.step(x0, i, zt, generator=g).prev_sample
        g = torch.Generator().manual_seed(1)
        noise = torch.randn(zt.shape, generator=g)
        ours = mean + D._g(s["posterior_var"], t, zt).sqrt() * noise
        # diffusers forms the coefficients in float32 (1 - abar_t/abar_{t-1} loses precision for t <= 10);
        # observed max deviation 1e-3 at t = 1, <= 1.5e-6 for t >= 500. Our float64 coefficients are checked exactly below.
        assert torch.allclose(ours, out, atol=2e-3), (name, i)
        b = s["beta"].double()
        ab = torch.cumprod(1 - b, 0)
        abp = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
        c0 = (b[i] * abp[i].sqrt() / (1 - ab[i])).float()
        ct = ((1 - abp[i]) * (1 - b[i]).sqrt() / (1 - ab[i])).float()
        assert torch.allclose(mean, c0 * x0 + ct * zt, atol=1e-6)


@pytest.mark.parametrize("n", [1, 2, 5, 10, 50])
def test_ddim_matches_diffusers_trailing(n):
    s = D.make_schedule("cosine")
    ref = diffusers.DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="sample",
                                  clip_sample=False, timestep_spacing="trailing", set_alpha_to_one=True)
    ref.set_timesteps(n)
    assert [int(x) for x in ref.timesteps] == D.ddim_timesteps(1000, n)
    w = torch.randn(4, 4, 16, 64)
    model = lambda z, t: torch.tanh(z * 0.3 + w)  # deterministic toy x0-predictor  # noqa: E731
    noise = torch.randn(1, 4, 16, 64)
    ours = D.ddim_sample(model, s, (1, 4, 16, 64), "x0", "cpu", n, noise=noise)
    z = noise.clone()
    for t in ref.timesteps:
        z = ref.step(model(z, None), int(t), z, eta=0.0).prev_sample
    assert torch.allclose(ours, z, atol=1e-4)


def test_ddim1_is_direct_x0_prediction():
    s = D.make_schedule("cosine")
    noise = torch.randn(1, 4, 16, 64)
    x0 = torch.randn(1, 4, 16, 64)
    out = D.ddim_sample(lambda z, t: x0, s, (1, 4, 16, 64), "x0", "cpu", 1, noise=noise)
    assert torch.allclose(out, x0, atol=1e-6)


def test_ddpm_full_runs_and_recovers_constant_x0():
    s = D.make_schedule("linear")
    x0 = torch.full((1, 4, 2, 2), 0.5)
    out = D.ddpm_sample(lambda z, t: x0, s, (1, 4, 2, 2), "x0", "cpu", generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out, x0, atol=1e-4)


def test_sinusoidal_embedding_shape_and_values():
    e = D.sinusoidal_embedding(torch.tensor([0, 1, 999]), 32)
    assert e.shape == (3, 32)
    assert torch.allclose(e[0, :16], torch.zeros(16)) and torch.allclose(e[0, 16:], torch.ones(16))
