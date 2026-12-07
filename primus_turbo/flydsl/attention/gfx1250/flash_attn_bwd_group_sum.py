###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""GQA group sum of per-q-head dK / dV in one launch (gfx1250).

dk[b, s, hk, :] = sum_j dke[b, s, hk * G + j, :] and the same for dv, bf16 in, fp32 sum in head order j = 0..G-1,
bf16 out. One thread per 16-byte output vector of both dk and dv (2 G loads of 16 B, 2 stores); the buffer
descriptors carry the true extents, so the tail of the last workgroup reads zeros and its stores are dropped.
Replaces two torch .sum(3) reductions (2 x ~61 us at b4 s8192 hq32 hkv8 on MI455X).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import range_constexpr

from .flash_attn_bwd_kernel import _bv, _ldv, _stv
from .flash_attn_utils import _run_compiled

GS_THREADS = 256
D = 128
VPR = D // 8  # 16-byte vectors per head row


@functools.lru_cache(maxsize=None)
def _group_sum_kernel(group: int):
    @flyc.kernel(name="k_flash_attn_bwd_gqa_group_sum", known_block_size=[GS_THREADS, 1, 1])
    def k_gs(DKE: fx.Tensor, DVE: fx.Tensor, DK: fx.Tensor, DV: fx.Tensor, n_vec: fx.Int32):
        i = fx.Int32(fx.block_idx.x) * fx.Int32(GS_THREADS) + fx.Int32(fx.thread_idx.x)
        nb_in = n_vec * fx.Int32(group * 16)
        nb_out = n_vec * fx.Int32(16)
        g_ke = _bv(DKE, nb_in, fx.BFloat16, 8)
        g_ve = _bv(DVE, nb_in, fx.BFloat16, 8)
        g_k = _bv(DK, nb_out, fx.BFloat16, 8)
        g_v = _bv(DV, nb_out, fx.BFloat16, 8)
        r = i // fx.Int32(VPR)
        c = i - r * fx.Int32(VPR)
        src0 = r * fx.Int32(group * VPR) + c
        ks = [_ldv(g_ke, src0 + fx.Int32(j * VPR), fx.BFloat16, 8) for j in range_constexpr(group)]
        vs = [_ldv(g_ve, src0 + fx.Int32(j * VPR), fx.BFloat16, 8) for j in range_constexpr(group)]
        for xs, out in ((ks, g_k), (vs, g_v)):
            acc = [fx.Vector(xs[0])[e].to(fx.Float32) for e in range_constexpr(8)]
            for j in range_constexpr(1, group):
                acc = [acc[e] + fx.Vector(xs[j])[e].to(fx.Float32) for e in range_constexpr(8)]
            _stv([a.to(fx.BFloat16) for a in acc], out, i, fx.BFloat16)

    return k_gs


@flyc.jit
def launch_group_sum(DKE, DVE, DK, DV, n_vec: fx.Int32, n_wg: fx.Int32, group: fx.Constexpr[int], stream: fx.Stream):
    _group_sum_kernel(group)(DKE, DVE, DK, DV, n_vec).launch(
        grid=(n_wg, 1, 1), block=(GS_THREADS, 1, 1), stream=stream
    )


def gqa_group_sum(dke: torch.Tensor, dve: torch.Tensor, hkv: int):
    """(dk, dv) [B, S, hkv, 128] bf16 from the per-q-head dke / dve [B, S, hq, 128] (contiguous bf16)."""
    b, s, hq, d = dke.shape
    if d != D or hq % hkv or dve.shape != dke.shape or dke.dtype != torch.bfloat16 or dve.dtype != torch.bfloat16:
        raise ValueError(f"bad group-sum inputs {tuple(dke.shape)} / {tuple(dve.shape)} hkv {hkv}")
    if not (dke.is_contiguous() and dve.is_contiguous()) or dke.numel() * 2 >= (1 << 31):
        raise ValueError("group sum needs contiguous inputs under 2 GiB")
    dk = torch.empty((b, s, hkv, d), device=dke.device, dtype=dke.dtype)
    dv = torch.empty_like(dk)
    n_vec = b * s * hkv * VPR
    _run_compiled(
        launch_group_sum,
        dke,
        dve,
        dk,
        dv,
        n_vec,
        -(-n_vec // GS_THREADS),
        hq // hkv,
        torch.cuda.current_stream(),
    )
    return dk, dv
