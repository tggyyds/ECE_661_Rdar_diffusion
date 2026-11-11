"""Toy XLA-CPU scan: does the optimizer step graph change at some training steps (scalar dedup / special scalars)?
Mode 'orig': AdamW(lr=float) as in train_ldm (non-capturable; per-step Python scalars).
Mode 'fix' : AdamW(capturable=True, lr=device tensor updated by a host->device copy each step).
Same lr schedule (warmup 1000, cosine to 30k), grad clipping 1.0, EMA copy -> lerp at 1000 as in train_ldm.
Prints every step at which the XLA compile counter increases."""
import math
import sys

import torch
import torch_xla.core.xla_model as xm
import torch_xla.debug.metrics as met

mode, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = xm.xla_device()
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Conv2d(4, 16, 3, padding=1), torch.nn.GroupNorm(8, 16), torch.nn.SiLU(),
                            torch.nn.Conv2d(16, 4, 3, padding=1)).to(dev)
ema = [p.detach().clone() for p in model.parameters()]
if mode == "orig":
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    lr_t = None
else:
    lr_t = torch.tensor(2e-4, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_t, weight_decay=0.01, capturable=True)


def lr_at(step):
    if step < 1000:
        return 2e-4 * (step + 1) / 1000
    p = min(1.0, (step - 1000) / 29000)
    return 2e-4 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


x = torch.randn(8, 4, 16, 64, device=dev)
compiles = lambda: (met.metric_data("CompileTime") or [0])[0]  # noqa: E731
step = first
# fast-forward optimizer state to `first` (state created by one real step, then its step counter is overwritten)
for gp in opt.param_groups:
    if lr_t is None:
        gp["lr"] = lr_at(step)
model(x).pow(2).mean().backward(); opt.step(); opt.zero_grad(set_to_none=True); xm.mark_step()
for s in opt.state.values():
    s["step"].copy_(torch.tensor(float(step))) if mode == "fix" else s.__setitem__("step", torch.tensor(float(step)))
xm.mark_step()
prev = compiles()
events = []
while step < last:
    if lr_t is None:
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
    else:
        lr_t.copy_(torch.tensor(lr_at(step), dtype=torch.float32))
    loss = model(x).pow(2).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        if step < 1000:
            torch._foreach_copy_(ema, [p.detach() for p in model.parameters()])
        else:
            torch._foreach_lerp_(ema, [p.detach() for p in model.parameters()], 1 - 0.999)
    xm.mark_step()
    step += 1
    c = compiles()
    if c != prev:
        events.append((step, c - prev))
        prev = c
print(mode, first, last, "compile events (step, n):", events, flush=True)
