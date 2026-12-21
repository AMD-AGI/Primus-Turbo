###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels of the row-chunked backward of ``y = LayerNorm(x) * scale_p1 + shift`` ([B, L, K] activations, [B, K]
per-batch modulation): ``adaln_rows_bwd_kernel`` (dx, with an optional residual gradient added in registers, and per-chunk
column sums of dy and dy * x_hat) and ``adaln_rows_colsum_kernel`` (the fixed-order reduction of those partials into dshift
and dscale). See ``primus_turbo.pytorch.ops.adaln_bsh`` (``adaln_modulate_bsh_rows_alias``).

A program owns ROWS consecutive rows of one batch element and all K columns, and walks them RB rows at a time with a
software pipeline of STAGES loads in flight, so the row reductions of dx and the column reductions share one read of dy
and x. Chunks of ROWS rows (not one row per program) keep the partial buffer at B * ceil(L / ROWS) * K floats per output,
a small fraction of the activation, so the second kernel is a few microseconds.
"""

import triton
import triton.language as tl


@triton.jit
def adaln_rows_bwd_kernel(
    DY,
    DY2,
    X,
    DRES,
    DRES2,
    SCALE,
    MEAN,
    RSTD,
    DX,
    PART,
    L,
    K,
    stride_sb,
    part_half,
    T,
    stride_rb,
    stride_rb2,
    HAS_DY2: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_RES2: tl.constexpr,
    ROWS: tl.constexpr,
    RB: tl.constexpr,
    KP: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Rows [c * ROWS, (c + 1) * ROWS) of batch element b: dx (+ dres) and this chunk's column sums of dy and
    dy * x_hat, stored to PART[0 | 1, b, c, :]. SCALE is ``1 + scale`` (fp32); MEAN / RSTD are the forward's row
    statistics, flat [B * L]. With HAS_DY2 the gradient of y is DY + DY2 (two consumers of the modulated stream),
    summed in fp32 registers. With HAS_RES the residual gradient is added to dx: one [B, L, K] tensor (DRES), or, with
    HAS_RES2, two tensors that hold the rows [0, T) (DRES, [B, T, K]) and [T, L) (DRES2, [B, L - T, K]) of the stream,
    each with its own batch stride (stride_rb / stride_rb2, in elements; rows are K contiguous elements)."""
    b = tl.program_id(0)
    c = tl.program_id(1)
    k = tl.arange(0, KP)
    km = k < K
    s1 = tl.load(SCALE + b * stride_sb + k, mask=km, other=0.0).to(tl.float32)
    acc_sh = tl.zeros([KP], dtype=tl.float32)
    acc_sc = tl.zeros([KP], dtype=tl.float32)
    for i in tl.range(0, ROWS, RB, num_stages=STAGES):
        r = c * ROWS + i + tl.arange(0, RB)
        rm = r < L
        row = (b * L + r).to(tl.int64)
        off = row[:, None] * K + k[None, :]
        m = rm[:, None] & km[None, :]
        dy = tl.load(DY + off, mask=m, other=0.0).to(tl.float32)
        if HAS_DY2:
            dy += tl.load(DY2 + off, mask=m, other=0.0).to(tl.float32)
        x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
        mu = tl.load(MEAN + row, mask=rm, other=0.0)
        rs = tl.load(RSTD + row, mask=rm, other=0.0)
        xh = (x - mu[:, None]) * rs[:, None]
        acc_sh += tl.sum(dy, axis=0)
        acc_sc += tl.sum(dy * xh, axis=0)
        g = dy * s1[None, :]
        c1 = tl.sum(g * xh, axis=1) / K
        c2 = tl.sum(g, axis=1) / K
        dx = rs[:, None] * (g - c2[:, None] - xh * c1[:, None])
        if HAS_RES2:
            r64 = r.to(tl.int64)[:, None]
            b64 = b.to(tl.int64)
            first = r[:, None] < T
            # each row is in one part (the other load is masked off, 0.0), so the sum is the row's gradient as it is, and dx gets one add
            dres = tl.load(DRES + b64 * stride_rb + r64 * K + k[None, :], mask=m & first, other=0.0).to(
                tl.float32
            )
            dres += tl.load(
                DRES2 + b64 * stride_rb2 + (r64 - T) * K + k[None, :], mask=m & (~first), other=0.0
            ).to(tl.float32)
            dx += dres
        elif HAS_RES:
            dx += tl.load(DRES + off, mask=m, other=0.0).to(tl.float32)
        tl.store(DX + off, dx.to(DX.dtype.element_ty), mask=m)
    pb = (b * tl.num_programs(1) + c).to(tl.int64) * K
    tl.store(PART + pb + k, acc_sh, mask=km)
    tl.store(PART + part_half + pb + k, acc_sc, mask=km)


@triton.jit
def adaln_rows_colsum_kernel(PART, DSHIFT, DSCALE, K, NCH, part_half, BK: tl.constexpr):
    """DSHIFT[b, :] and DSCALE[b, :] as the sums of the NCH chunk partials of ``adaln_rows_bwd_kernel``, in chunk order."""
    b = tl.program_id(0)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    km = k < K
    acc_sh = tl.zeros([BK], dtype=tl.float32)
    acc_sc = tl.zeros([BK], dtype=tl.float32)
    for c in range(NCH):
        pb = (b * NCH + c).to(tl.int64) * K
        acc_sh += tl.load(PART + pb + k, mask=km, other=0.0)
        acc_sc += tl.load(PART + part_half + pb + k, mask=km, other=0.0)
    tl.store(DSHIFT + b * K + k, acc_sh.to(DSHIFT.dtype.element_ty), mask=km)
    tl.store(DSCALE + b * K + k, acc_sc.to(DSCALE.dtype.element_ty), mask=km)
