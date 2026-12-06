###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################
"""Tensorwise (per-tensor scaling) FP8 for the dsv4up block-FP8 GEMM on gfx1250.

dsv4up reads one E8M0 scale per 1x128 / 128x128 block. A per-tensor scale rounded up to a power of two
(scale_inv = 2^ceil(log2(amax / 448))) is exactly representable there, so tensorwise FP8 runs on dsv4up by
broadcasting that one exponent into the packed scale planes (constant bytes; the packed layout does not matter).

tw_quant_dual(x [R, C] bf16, amax=None, amax_out=None) -> (q [R, C] e4m3, qT [C, R] e4m3, plane [R/128, C*4] u8,
plane_t [C/128, R*4] u8, scale_inv fp32 [1]).
  amax None: current scaling, one amax pass (atomic max) then the quant pass.
  amax given (e.g. the previous step's, delayed scaling): one pass; amax_out (zeroed) receives this tensor's amax.
"""

import os

import torch
import triton
import triton.language as tl

FP8_MAX = tl.constexpr(448.0)


def _cfg(name, default):
    v = os.environ.get(name, "")
    return tuple(int(t) for t in v.split(",")) if v else default


_AMAX_CFG = _cfg("PRIMUS_TW_AMAX_CFG", (8192, 16, 16))  # BLOCK, ITERS, num_warps
_Q_CFG = _cfg("PRIMUS_TW_Q_CFG", (128, 128, 8))  # BR, BC, num_warps


@triton.jit
def _tw_amax_kernel(x_ptr, amax_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * (BLOCK * ITERS)
    offs = base + tl.arange(0, ITERS)[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    m = tl.max(tl.max(tl.abs(x), axis=1), axis=0).to(tl.float32)
    tl.atomic_max(amax_ptr, m, sem="relaxed")


@triton.jit
def _e8m0_of_amax(amax):
    # e = ceil(log2(amax / 448)) exactly, from the fp32 bits; amax == 0 -> e = 0
    r = amax / 448.0
    bits = r.to(tl.int32, bitcast=True)
    ex = ((bits >> 23) & 0xFF) - 127
    ex = ex + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    ex = tl.where(amax > 0, ex, 0)
    ex = tl.minimum(tl.maximum(ex, -126), 127)
    return ex


@triton.jit
def _tw_quant_dual_kernel(
    x_ptr, q_ptr, qt_ptr, p_ptr, pt_ptr, amax_ptr, amax_out_ptr, sinv_ptr, R, C, RV, CV,
    BR: tl.constexpr, BC: tl.constexpr, PB: tl.constexpr, FUSE_AMAX: tl.constexpr, PAD: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    ex = _e8m0_of_amax(tl.load(amax_ptr))
    scale = ((127 - ex) << 23).to(tl.float32, bitcast=True)  # 2^-ex
    offs_r = pid_r * BR + tl.arange(0, BR)
    offs_c = pid_c * BC + tl.arange(0, BC)
    if PAD:  # x is the unpadded [RV, CV]; rows / columns past it read as zeros
        xr = tl.load(x_ptr + offs_r.to(tl.int64)[:, None] * CV + offs_c[None, :],
                     mask=(offs_r < RV)[:, None] & (offs_c < CV)[None, :], other=0.0)
    else:
        xr = tl.load(x_ptr + offs_r.to(tl.int64)[:, None] * C + offs_c[None, :])
    if FUSE_AMAX:  # per-program partial max (no atomics: one address from thousands of programs serializes)
        tl.store(amax_out_ptr + pid_r * tl.num_programs(1) + pid_c, tl.max(tl.max(tl.abs(xr), axis=1), axis=0).to(tl.float32))
    q = tl.clamp(xr.to(tl.float32) * scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(q_ptr + offs_r.to(tl.int64)[:, None] * C + offs_c[None, :], q)
    tl.store(qt_ptr + offs_c.to(tl.int64)[:, None] * R + offs_r[None, :], tl.trans(q))
    # this program's share of both constant planes (PB bytes each, as int32 words)
    pid = pid_r * tl.num_programs(1) + pid_c
    po = pid.to(tl.int64) * (PB // 4) + tl.arange(0, PB // 4)
    b = (ex + 127) & 0xFF
    word = b | (b << 8) | (b << 16) | (b << 24)
    wv = tl.full([PB // 4], 0, tl.int32) + word
    tl.store(p_ptr.to(tl.pointer_type(tl.int32)) + po, wv)
    tl.store(pt_ptr.to(tl.pointer_type(tl.int32)) + po, wv)
    if pid == 0:
        tl.store(sinv_ptr, ((ex + 127) << 23).to(tl.float32, bitcast=True))


@triton.jit
def _max_reduce_kernel(p_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, n, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        acc = tl.maximum(acc, tl.load(p_ptr + offs, mask=offs < n, other=0.0))
    tl.store(out_ptr, tl.max(acc, axis=0))


def tw_amax(x: torch.Tensor, amax: torch.Tensor = None) -> torch.Tensor:
    n = x.numel()
    if amax is None:
        amax = torch.zeros(1, dtype=torch.float32, device=x.device)
    else:
        amax.zero_()
    BLOCK, ITERS, NW = _AMAX_CFG
    grid = (triton.cdiv(n, BLOCK * ITERS),)
    _tw_amax_kernel[grid](x, amax, n, BLOCK=BLOCK, ITERS=ITERS, num_warps=NW)
    return amax


def tw_quant_dual(x: torch.Tensor, amax: torch.Tensor = None, amax_out: torch.Tensor = None,
                  dtype=torch.float8_e4m3fn, pad_to=None):
    """x [R, C] contiguous; R, C % 128 == 0. See the module docstring.
    pad_to=(Rp, Cp): quantize x as if zero-padded to [Rp, Cp] (outputs have the padded shape; no padded copy)."""
    assert x.dim() == 2 and x.is_contiguous() and dtype == torch.float8_e4m3fn
    RV, CV = x.shape
    R, C = pad_to if pad_to is not None else x.shape
    assert R >= RV and C >= CV
    assert R % 128 == 0 and C % 128 == 0, (R, C)
    if amax is None:
        amax = tw_amax(x)
    q = torch.empty((R, C), dtype=dtype, device=x.device)
    qt = torch.empty((C, R), dtype=dtype, device=x.device)
    p = torch.empty((R // 128, C * 4), dtype=torch.uint8, device=x.device)
    pt = torch.empty((C // 128, R * 4), dtype=torch.uint8, device=x.device)
    sinv = torch.empty(1, dtype=torch.float32, device=x.device)
    BR, BC, NW = _Q_CFG
    PB = BR * BC // 32
    grid = (R // BR, C // BC)
    part = torch.empty(grid[0] * grid[1], dtype=torch.float32, device=x.device) if amax_out is not None else amax
    _tw_quant_dual_kernel[grid](
        x, q, qt, p, pt, amax, part, sinv, R, C, RV, CV,
        BR=BR, BC=BC, PB=PB, FUSE_AMAX=amax_out is not None, PAD=(R, C) != (RV, CV), num_warps=NW,
    )
    if amax_out is not None:  # this tensor's amax (for the next step's delayed scale), no zeroing needed
        _max_reduce_kernel[(1,)](part, amax_out, part.numel(), BLOCK=4096, num_warps=8)
    return q, qt, p, pt, sinv
