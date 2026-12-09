###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FlyDSL-backed GELU and adaLN ops launch through ``run_launcher``'s cached ``flyc.compile`` objects.

Calling a ``@flyc.jit`` function directly re-traces its Python body on every call (about 8-35 ms of host
time per op call on gfx950), however warm the kernel cache is; a cached compiled object does not. These
tests check that each op's launcher has a compiled object after its first call and that repeating the
call with the same shapes adds none."""

import pytest
import torch

from primus_turbo.flydsl.activation import gelu_kernel
from primus_turbo.flydsl.deep_ep import launch_cache
from primus_turbo.flydsl.normalization import adaln_modulate_kernel, gated_residual_adaln_kernel
from primus_turbo.pytorch.ops.activation import linear_gelu
from primus_turbo.pytorch.ops.normalization import adaln_modulate, gated_residual_adaln
from tests.pytorch.ops.determinism_helper import require_gfx950


def _bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _has_compiled(launcher) -> bool:
    return any(key[0] == id(launcher) for key in launch_cache._COMPILED)


def _check_cached(launcher, call):
    call()  # compiles, or hits an earlier test's entry
    assert _has_compiled(launcher), "the op did not launch through run_launcher"
    n_compiled = len(launch_cache._COMPILED)
    call()  # same shapes: no new compiled object
    assert len(launch_cache._COMPILED) == n_compiled


def test_linear_gelu_forward_backward_use_cached_launch():
    require_gfx950("the FlyDSL GELU")
    x, w, b, prefix = _bf16(2048, 128), _bf16(3072, 128), _bf16(3072), _bf16(2048, 3072)

    def call():
        out = linear_gelu(x, w, b, prefix)
        out.backward(torch.ones_like(out))

    for t in (x, w, b, prefix):
        t.requires_grad_(True)
    _check_cached(gelu_kernel._compiled_fwd, call)


def test_adaln_modulate_forward_backward_use_cached_launch():
    require_gfx950("the FlyDSL adaLN modulation")
    x_txt, x_img = _bf16(1, 128, 3072), _bf16(1, 256, 3072)
    scale, shift = _bf16(1, 3072), _bf16(1, 3072)
    for t in (x_txt, x_img, scale, shift):
        t.requires_grad_(True)

    def call():
        r_txt, r_img, y = adaln_modulate(x_txt, x_img, scale, shift, 1e-6)
        (y.sum() + r_txt.sum() + r_img.sum()).backward()

    _check_cached(adaln_modulate_kernel._compiled_fwd, call)
    assert _has_compiled(adaln_modulate_kernel._compiled_bwd)


def test_gated_residual_adaln_forward_backward_use_cached_launch():
    require_gfx950("the FlyDSL gated residual + adaLN")
    streams = [_bf16(1, 256, 3072) for _ in range(2)]
    mods = [_bf16(1, 3072) for _ in range(3)]
    x_img, a_img = streams
    g_img, s_img, h_img = mods
    txt_streams = [_bf16(1, 128, 3072) for _ in range(2)]
    txt_mods = [_bf16(1, 3072) for _ in range(3)]
    x_txt, a_txt = txt_streams
    g_txt, s_txt, h_txt = txt_mods
    leaves = (x_img, a_img, g_img, s_img, h_img, x_txt, a_txt, g_txt, s_txt, h_txt)
    for t in leaves:
        t.requires_grad_(True)

    def call():
        outs = gated_residual_adaln(*leaves, 1e-6)
        sum(o.sum() for o in outs).backward()

    _check_cached(gated_residual_adaln_kernel._compiled_fwd, call)
    assert _has_compiled(gated_residual_adaln_kernel._compiled_bwd)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
