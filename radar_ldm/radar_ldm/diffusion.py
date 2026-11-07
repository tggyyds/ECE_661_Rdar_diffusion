"""Gaussian diffusion on the AE latent (proposal: T = 1000, linear + cosine, x0 / eps, DDPM + DDIM).

Conventions (unit-tested against diffusers DDPMScheduler / DDIMScheduler in tests/test_diffusion.py):
  q(z_t | z_0) = N(sqrt(abar_t) z_0, (1 - abar_t) I),   t in {0, ..., T-1}
  DDPM ancestral step uses the posterior q(z_{t-1} | z_t, x0_hat), variance "fixed_small" (beta_tilde_t).
  DDIM (eta = 0 by default) uses "trailing" timestep spacing so that a 1-step budget starts at t = T-1:
  with x0-parameterisation, DDIM-1 = the model's x0 prediction from pure noise (proposal requirement).
The radar condition is computed once per sample by the caller and passed to `model_fn` at every step.
"""
from __future__ import annotations

import math

import torch


def make_schedule(name: str, T: int = 1000):
    if name == "linear":  # Ho et al. 2020
        beta = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    elif name == "cosine":  # Nichol & Dhariwal 2021, s = 0.008, beta clipped at 0.999
        s = 0.008
        f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2  # noqa: E731
        beta = torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(T)], dtype=torch.float64)
    else:
        raise ValueError(name)
    alpha = 1 - beta
    abar = torch.cumprod(alpha, 0)
    abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
    post_var = beta * (1 - abar_prev) / (1 - abar)
    return {"name": name, "T": T, "beta": beta.float(), "alpha": alpha.float(), "alpha_bar": abar.float(),
            "alpha_bar_prev": abar_prev.float(), "posterior_var": post_var.float(),
            "post_c0": (beta * abar_prev.sqrt() / (1 - abar)).float(),           # coef of x0 in posterior mean
            "post_ct": ((1 - abar_prev) * alpha.sqrt() / (1 - abar)).float()}    # coef of z_t in posterior mean


def _g(v, t, ref):
    return v.to(ref.device)[t].view(-1, *([1] * (ref.ndim - 1))).to(ref.dtype)


def q_sample(sched, z0, t, noise=None):
    """Sample z_t ~ q(z_t | z_0) for integer timesteps t (tensor [B])."""
    noise = torch.randn_like(z0) if noise is None else noise
    ab = _g(sched["alpha_bar"], t, z0)
    return ab.sqrt() * z0 + (1 - ab).sqrt() * noise


def x0_from_eps(sched, zt, t, eps):
    ab = _g(sched["alpha_bar"], t, zt)
    return (zt - (1 - ab).sqrt() * eps) / ab.sqrt()


def eps_from_x0(sched, zt, t, x0):
    ab = _g(sched["alpha_bar"], t, zt)
    return (zt - ab.sqrt() * x0) / (1 - ab).sqrt()


def snr(sched, t):
    ab = sched["alpha_bar"].to(t.device)[t]
    return ab / (1 - ab)


def predict_x0_eps(sched, model_out, zt, t, param, clip=None):
    if param == "x0":
        x0 = model_out
        eps = eps_from_x0(sched, zt, t, x0)
    elif param == "eps":
        eps = model_out
        x0 = x0_from_eps(sched, zt, t, eps)
    else:
        raise ValueError(param)
    if clip is not None:
        x0 = x0.clamp(-clip, clip)
        eps = eps_from_x0(sched, zt, t, x0)
    return x0, eps


@torch.no_grad()
def ddpm_sample(model_fn, sched, shape, param, device, generator=None, clip=None, step_hook=None, noise=None):
    """Full ancestral sampling over all T steps. model_fn(z_t, t_tensor) -> model output."""
    z = torch.randn(shape, generator=generator, device=device) if noise is None else noise.to(device)
    for i in reversed(range(sched["T"])):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        x0, _ = predict_x0_eps(sched, model_fn(z, t), z, t, param, clip)
        mean = _g(sched["post_c0"], t, z) * x0 + _g(sched["post_ct"], t, z) * z
        if i > 0:
            n = torch.randn(shape, generator=generator, device=device)
            z = mean + _g(sched["posterior_var"], t, z).sqrt() * n
        else:
            z = mean
        if step_hook:
            step_hook(i, z, x0)
    return z


def ddim_timesteps(T, n):
    """'trailing' spacing: n steps starting at T-1 (n = 1 -> [T-1])."""
    return [int(round(T - 1 - k * T / n)) for k in range(n)]


@torch.no_grad()
def ddim_sample(model_fn, sched, shape, param, device, n_steps, eta=0.0, generator=None, clip=None,
                step_hook=None, noise=None):
    z = torch.randn(shape, generator=generator, device=device) if noise is None else noise.to(device)
    ts = ddim_timesteps(sched["T"], n_steps)
    ab = sched["alpha_bar"].to(device)
    for k, i in enumerate(ts):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        x0, eps = predict_x0_eps(sched, model_fn(z, t), z, t, param, clip)
        a_t = ab[i]
        a_prev = ab[ts[k + 1]] if k + 1 < len(ts) else torch.tensor(1.0, device=device)
        sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp(min=0).sqrt()
        z = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0 and k + 1 < len(ts):
            z = z + sigma * torch.randn(shape, generator=generator, device=device)
        if step_hook:
            step_hook(i, z, x0)
    return z


def sinusoidal_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return torch.nn.functional.pad(emb, (0, dim % 2))
