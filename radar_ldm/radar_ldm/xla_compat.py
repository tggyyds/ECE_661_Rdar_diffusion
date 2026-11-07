"""Exact workaround for a TPU/XLA compiler crash (torch_xla 2.9.0, libtpu 0.0.21).

Observed (J2, 2026-11-07): training graphs that need the INPUT gradient of a strided convolution can abort with
"SIGSEGV STACK OVERFLOW" in a native compiler thread (AE encoder, batch 32; the J0 probe hit it at batch 8).
Raising `ulimit -s` does not help. Bisection: one full-resolution block trains, block + stride-2 conv crashes.

Workaround: evaluate a strided conv as a stride-1 conv followed by subsampling. For padding p and kernel k this
is the same function, conv_s(x) == conv_1(x)[..., ::s, ::s] (verified max |diff| = 0.0), with identical parameters
(state_dict unchanged). Cost: ~s^d more FLOPs in the patched layers, in training only where needed.
"""
from __future__ import annotations

import types

from torch import nn
from torch.nn import functional as F


def _conv2d_s1_slice(self, x):
    y = F.conv2d(x, self.weight, self.bias, 1, self.padding, self.dilation, self.groups)
    return y[..., :: self.stride[0], :: self.stride[1]]


def _conv3d_s1_slice(self, x):
    y = F.conv3d(x, self.weight, self.bias, 1, self.padding, self.dilation, self.groups)
    return y[..., :: self.stride[0], :: self.stride[1], :: self.stride[2]]


def patch_strided_convs(module: nn.Module) -> int:
    """Patch every strided Conv2d/Conv3d inside `module` in place; returns the number of patched layers."""
    n = 0
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and tuple(m.stride) != (1, 1):
            m.forward = types.MethodType(_conv2d_s1_slice, m)
            n += 1
        elif isinstance(m, nn.Conv3d) and tuple(m.stride) != (1, 1, 1):
            m.forward = types.MethodType(_conv3d_s1_slice, m)
            n += 1
    return n
