###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""FlyDSL backward of Muse Spark's expert SwiGLU ``silu(a) * b`` (x = [a | b], bf16) on gfx950 and gfx1250, as eager autograd
computes it in bf16: d_a = round(round(g * b) * sigmoid(a) * (1 + a * (1 - sigmoid(a)))), d_b = round(g * round(
silu(a))). One workgroup per row; every lane moves 16-byte vectors. Inductor fuses the same backward into one
pointwise kernel that reaches about a third of the bandwidth on gfx1250 at the expert shapes.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import flydsl.expr.math as fmath
import torch

from primus_turbo.flydsl.deep_ep.launch_cache import run_launcher
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
)
from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250

VEC = 8
_THREADS = 128  # 4 waves of 32 lanes on gfx1250, 2 of 64 on gfx950


def muse_swiglu_bwd_supported(x: torch.Tensor) -> bool:
    """Whether the kernel takes x = [a | b] (bf16 on CUDA, a half width that whole vectors of every lane cover)."""
    return (
        x.is_cuda
        and (is_gfx950() or is_gfx1250())
        and x.dtype == torch.bfloat16
        and x.shape[-1] % 2 == 0
        and (x.shape[-1] // 2) % (_THREADS * VEC) == 0
    )


def _make_swiglu_bwd(inter, threads):
    nv = inter // (threads * VEC)

    @flyc.kernel(name="muse_swiglu_bwd", known_block_size=[threads, 1, 1])
    def kern(X: fx.Tensor, G: fx.Tensor, DX: fx.Tensor):
        f32v, bf16v = fx.T.vec(VEC, fx.T.f32), fx.T.vec(VEC, fx.T.bf16)
        bf16 = fx.T.bf16
        t = fx.thread_idx.x
        row, _, _ = fx.block_idx
        x_r, g_r, dx_r = (create_buffer_resource(a, max_size=True) for a in (X, G, DX))
        one = fx.arith.constant_vector(1.0, f32v)
        xbase = row * fx.Int32(2 * inter)
        gbase = row * fx.Int32(inter)
        cols = [(fx.Int32(k * threads) + t) * fx.Int32(VEC) for k in range(nv)]
        a_s = [buffer_load(x_r, xbase + c, vec_width=VEC, dtype=bf16) for c in cols]
        b_s = [buffer_load(x_r, xbase + fx.Int32(inter) + c, vec_width=VEC, dtype=bf16) for c in cols]
        g_s = [buffer_load(g_r, gbase + c, vec_width=VEC, dtype=bf16) for c in cols]
        for k, c in enumerate(cols):
            a = fx.arith.extf(f32v, a_s[k])
            b = fx.arith.extf(f32v, b_s[k])
            g = fx.arith.extf(f32v, g_s[k])
            sig = fx.arith.divf(one, fx.arith.addf(one, fmath.exp(fx.arith.negf(a))))
            silu = fx.arith.extf(f32v, fx.arith.trunc_f(bf16v, fx.arith.mulf(a, sig)))
            d_s = fx.arith.extf(f32v, fx.arith.trunc_f(bf16v, fx.arith.mulf(g, b)))
            d_a = fx.arith.mulf(
                fx.arith.mulf(d_s, sig),
                fx.arith.addf(one, fx.arith.mulf(a, fx.arith.subf(one, sig))),
            )
            buffer_store(fx.arith.trunc_f(bf16v, d_a), dx_r, xbase + c)
            buffer_store(fx.arith.trunc_f(bf16v, fx.arith.mulf(g, silu)), dx_r, xbase + fx.Int32(inter) + c)

    return kern


@flyc.jit
def _launch_swiglu_bwd(
    X, G, DX, rows: fx.Int32, inter: fx.Constexpr[int], threads: fx.Constexpr[int], stream: fx.Stream
):
    _make_swiglu_bwd(inter, threads)(X, G, DX).launch(
        grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream
    )


def muse_swiglu_bwd(x, g, threads=None):
    """dx of ``silu(a) * b`` for x = [a | b] (rows, 2I) and its output gradient g (rows, I). The caller checks
    :func:`muse_swiglu_bwd_supported`."""
    inter = x.shape[-1] // 2
    if threads is None:  # gfx950: 512 lanes per row measured 2-5 % faster where the width fills them
        threads = 512 if is_gfx950() and inter % (512 * VEC) == 0 else _THREADS
    x2, g2 = x.reshape(-1, 2 * inter).contiguous(), g.reshape(-1, inter).contiguous()
    dx = torch.empty_like(x2)
    if x2.shape[0]:
        run_launcher(
            _launch_swiglu_bwd, x2, g2, dx, x2.shape[0], inter, threads, torch.cuda.current_stream(x.device)
        )
    return dx.view(x.shape)


__all__ = ["muse_swiglu_bwd_supported", "muse_swiglu_bwd"]
