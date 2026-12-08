###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels: fused QK RMSNorm (across all heads of q or k, N channels) + interleaved RoPE (head dim HD), forward and backward
(Wan DiT self-attention). N and HD are ``tl.constexpr`` arguments; one program holds a whole row of N channels (BLOCK, the next
power of two).

Math (diffusers ``WanAttnProcessor`` as torch.compile numerics): ``q_out = rope(rmsnorm(q) * gamma_q)`` (k likewise), RoPE pairs
(even, odd): ``out_e = a*cos - b*sin``, ``out_o = a*sin + b*cos`` with ``cos = freqs_cos[..., 0::2]``, ``sin = freqs_sin[..., 1::2]``;
fp32 math, one bf16 rounding at the store (no rounding between norm and RoPE). The norm is over all N channels of q (or k), unlike
the per-head norm of ``fused_qkv_rmsnorm_rope``.
"""

import triton
import triton.language as tl


@triton.jit
def qk_rmsnorm_rope_across_heads_fwd_kernel(
    x_ptr,
    x_stride,
    g_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    S,
    eps,
    N: tl.constexpr,
    HD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    s = row % S
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_ptr + row.to(tl.int64) * x_stride + offs, mask=m, other=0.0).to(tl.float32)
    ss = tl.sum(x * x, axis=0)
    rstd = tl.rsqrt(ss / N + eps)
    tl.store(rstd_ptr + row, rstd)
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    cs = tl.load(cos_ptr + s * HD + (offs % HD), mask=m, other=0.0).to(tl.float32)
    sn = tl.load(sin_ptr + s * HD + (offs % HD), mask=m, other=0.0).to(tl.float32)
    a = x * rstd * g
    P: tl.constexpr = BLOCK // 2
    ae, ao = tl.split(tl.reshape(a, [P, 2]))
    ce, _c = tl.split(tl.reshape(cs, [P, 2]))
    _s, so = tl.split(tl.reshape(sn, [P, 2]))
    oe = ae * ce - ao * so
    oo = ae * so + ao * ce
    o = tl.reshape(tl.join(oe, oo), [BLOCK])
    tl.store(out_ptr + row.to(tl.int64) * N + offs, o.to(tl.bfloat16), mask=m)


@triton.jit
def qk_rmsnorm_rope_across_heads_bwd_kernel(
    d_ptr,
    d_stride,
    x_ptr,
    x_stride,
    g_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dx_ptr,
    dx_stride,
    dgp_ptr,
    dbp_ptr,
    T,
    S,
    N: tl.constexpr,
    HD: tl.constexpr,
    BLOCK: tl.constexpr,
    BIAS_GRAD: tl.constexpr,
):
    # BIAS_GRAD: also write this program's fp32 column sums of the stored (bf16) dx to dbp_ptr, the bias gradient of a
    # projection that produced x; the partials of all programs are reduced in a fixed order by the caller.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    P: tl.constexpr = BLOCK // 2
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dg = tl.zeros([BLOCK], dtype=tl.float32)
    db = tl.zeros([BLOCK], dtype=tl.float32)
    for row in range(pid, T, nprog):
        s = row % S
        r64 = row.to(tl.int64)
        d = tl.load(d_ptr + r64 * d_stride + offs, mask=m, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + r64 * x_stride + offs, mask=m, other=0.0).to(tl.float32)
        cs = tl.load(cos_ptr + s * HD + (offs % HD), mask=m, other=0.0).to(tl.float32)
        sn = tl.load(sin_ptr + s * HD + (offs % HD), mask=m, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        de, do = tl.split(tl.reshape(d, [P, 2]))
        ce, _c = tl.split(tl.reshape(cs, [P, 2]))
        _s, so = tl.split(tl.reshape(sn, [P, 2]))
        dye = de * ce + do * so
        dyo = do * ce - de * so
        dy = tl.reshape(tl.join(dye, dyo), [BLOCK])
        xh = x * rstd
        gdy = g * dy
        dot = tl.sum(gdy * xh, axis=0) / N
        dx = rstd * (gdy - xh * dot)
        dg += dy * xh
        dx_bf16 = dx.to(tl.bfloat16)
        if BIAS_GRAD:
            db += dx_bf16.to(tl.float32)
        tl.store(dx_ptr + r64 * dx_stride + offs, dx_bf16, mask=m)
    tl.store(dgp_ptr + pid.to(tl.int64) * N + offs, dg, mask=m)
    if BIAS_GRAD:
        tl.store(dbp_ptr + pid.to(tl.int64) * N + offs, db, mask=m)


@triton.jit
def copy_rows_colsum_kernel(
    src_ptr,
    src_stride,
    dst_ptr,
    dst_stride,
    dbp_ptr,
    T,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """dst[row] = src[row] for every row, and this program's fp32 column sums of its rows to dbp_ptr (the v third of the
    bias gradient: v passes through the op unchanged, so its gradient is dv)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    db = tl.zeros([BLOCK], dtype=tl.float32)
    for row in range(pid, T, nprog):
        r64 = row.to(tl.int64)
        v = tl.load(src_ptr + r64 * src_stride + offs, mask=m, other=0.0)
        db += v.to(tl.float32)
        tl.store(dst_ptr + r64 * dst_stride + offs, v, mask=m)
    tl.store(dbp_ptr + pid.to(tl.int64) * N + offs, db, mask=m)
