###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton RMSNorm kernels (single-row + multi-row fwd/bwd, plus residual variant).

The kernels are stride-aware on both batch and hidden dims so callers can pass
non-contiguous views (e.g. ``hidden_states.reshape(-1, H)`` on a strided
fp16/bf16 tensor) without forcing a ``.contiguous()`` copy.

Backward formulation (standard):
    grad_x = (grad_out * gamma * rstd) - x * rstd^3 * mean(grad_out * gamma * x) / H
    grad_g = sum_over_batch(grad_out * x * rstd)

For the residual variant the bwd additionally folds the gradient flowing through
``x_plus_r`` (consumed by the next residual-add) into ``dx``. The autograd
function returns the same gradient for both ``x`` and ``residual`` since their
sum has Jacobian ``[I, I]``.

A 2-stage bwd is used. The multi-row variants reduce ``dgamma`` *inside* each
program over its ``ROWS_PER_BLOCK`` rows, so the partial buffer is
``(num_programs, H)`` instead of ``(B, H)``. This is essential at small-H,
huge-B shapes (e.g. q_norm in MoE attention) where ``(B, H)`` would otherwise
cost an unreasonable amount of workspace memory.
"""

from __future__ import annotations

import triton
import triton.language as tl

# Autotune candidates for the grid-stride bwd kernels.
_GRID_STRIDE_BWD_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=1),
    triton.Config({}, num_warps=4, num_stages=2),
    triton.Config({}, num_warps=8, num_stages=1),
    triton.Config({}, num_warps=8, num_stages=2),
]


# ---------------------------------------------------------------------------
# Forward — one row per program.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_fwd_kernel(
    X_ptr,
    G_ptr,
    Y_ptr,
    RSTD_ptr,
    stride_xb,
    stride_xh,
    stride_yb,
    stride_yh,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    ZERO_CENTERED: tl.constexpr = False,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    x_ptrs = X_ptr + row * stride_xb + offs * stride_xh
    y_ptrs = Y_ptr + row * stride_yb + offs * stride_yh
    g_ptrs = G_ptr + offs
    mask = offs < H

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        # zero-centered gamma: effective gain is (1 + g), computed in fp32.
        g = g + 1.0
    y = (x * rstd * g).to(Y_ptr.dtype.element_ty)
    tl.store(y_ptrs, y, mask=mask)
    tl.store(RSTD_ptr + row, rstd)


# ---------------------------------------------------------------------------
# Forward — N rows per program.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_fwd_kernel_multi_row(
    X_ptr,
    G_ptr,
    Y_ptr,
    RSTD_ptr,
    stride_xb,
    stride_xh,
    stride_yb,
    stride_yh,
    B,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    ZERO_CENTERED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK
    row_offs = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_offs < B

    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    x_ptrs = X_ptr + row_offs[:, None] * stride_xb + h_offs[None, :] * stride_xh
    y_ptrs = Y_ptr + row_offs[:, None] * stride_yb + h_offs[None, :] * stride_yh
    g_ptrs = G_ptr + h_offs

    full_mask = row_mask[:, None] & h_mask[None, :]
    x = tl.load(x_ptrs, mask=full_mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptrs, mask=h_mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        # zero-centered gamma: effective gain is (1 + g), computed in fp32.
        g = g + 1.0

    var = tl.sum(x * x, axis=1) / H
    rstd = tl.rsqrt(var + eps)
    y = (x * rstd[:, None] * g[None, :]).to(Y_ptr.dtype.element_ty)
    tl.store(y_ptrs, y, mask=full_mask)
    tl.store(RSTD_ptr + row_offs, rstd, mask=row_mask)


# ---------------------------------------------------------------------------
# Forward — fused residual add.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_fwd_residual_kernel(
    X_ptr,
    R_ptr,
    G_ptr,
    Y_ptr,
    XPR_ptr,
    RSTD_ptr,
    stride_xb,
    stride_xh,
    stride_rb,
    stride_rh,
    stride_yb,
    stride_yh,
    stride_xprb,
    stride_xprh,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    SKIP_Y_STORE: tl.constexpr = False,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    x_ptrs = X_ptr + row * stride_xb + offs * stride_xh
    r_ptrs = R_ptr + row * stride_rb + offs * stride_rh
    y_ptrs = Y_ptr + row * stride_yb + offs * stride_yh
    xpr_ptrs = XPR_ptr + row * stride_xprb + offs * stride_xprh
    g_ptrs = G_ptr + offs
    mask = offs < H

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptrs, mask=mask, other=0.0).to(tl.float32)
    xpr = x + r
    tl.store(xpr_ptrs, xpr.to(XPR_ptr.dtype.element_ty), mask=mask)

    var = tl.sum(xpr * xpr, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    # R3 skip-quant: GEMM consumes MXFP4 of y, not BF16 y. Dual applies
    # rstd*gamma in-register. Skipping the y store (and gamma load) is the
    # residual-fwd HBM tax that round 2's mark_non_differentiable could not
    # remove.
    if not SKIP_Y_STORE:
        g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
        y = (xpr * rstd * g).to(Y_ptr.dtype.element_ty)
        tl.store(y_ptrs, y, mask=mask)
    tl.store(RSTD_ptr + row, rstd)


# ---------------------------------------------------------------------------
# Forward — fused residual add, N rows per program.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_fwd_residual_kernel_multi_row(
    X_ptr,
    R_ptr,
    G_ptr,
    Y_ptr,
    XPR_ptr,
    RSTD_ptr,
    stride_xb,
    stride_xh,
    stride_rb,
    stride_rh,
    stride_yb,
    stride_yh,
    stride_xprb,
    stride_xprh,
    B,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    SKIP_Y_STORE: tl.constexpr = False,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK
    row_offs = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_offs < B

    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    x_ptrs = X_ptr + row_offs[:, None] * stride_xb + h_offs[None, :] * stride_xh
    r_ptrs = R_ptr + row_offs[:, None] * stride_rb + h_offs[None, :] * stride_rh
    y_ptrs = Y_ptr + row_offs[:, None] * stride_yb + h_offs[None, :] * stride_yh
    xpr_ptrs = XPR_ptr + row_offs[:, None] * stride_xprb + h_offs[None, :] * stride_xprh
    g_ptrs = G_ptr + h_offs

    full_mask = row_mask[:, None] & h_mask[None, :]
    x = tl.load(x_ptrs, mask=full_mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptrs, mask=full_mask, other=0.0).to(tl.float32)

    xpr = x + r
    tl.store(xpr_ptrs, xpr.to(XPR_ptr.dtype.element_ty), mask=full_mask)

    var = tl.sum(xpr * xpr, axis=1) / H
    rstd = tl.rsqrt(var + eps)
    if not SKIP_Y_STORE:
        g = tl.load(g_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        y = (xpr * rstd[:, None] * g[None, :]).to(Y_ptr.dtype.element_ty)
        tl.store(y_ptrs, y, mask=full_mask)
    tl.store(RSTD_ptr + row_offs, rstd, mask=row_mask)


# ---------------------------------------------------------------------------
# Backward — 2D tile over (ROWS_PER_BLOCK, BLOCK_H). Writes one partial
# dgamma slab per program.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_bwd_kernel_multi_row(
    DY_ptr,
    X_ptr,
    G_ptr,
    RSTD_ptr,
    DX_ptr,
    DG_PART_ptr,
    stride_xb,
    stride_xh,
    stride_dyb,
    stride_dyh,
    stride_dxb,
    stride_dxh,
    stride_dgp,
    B,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    ZERO_CENTERED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK
    row_offs = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_offs < B
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    x_ptrs = X_ptr + row_offs[:, None] * stride_xb + h_offs[None, :] * stride_xh
    dy_ptrs = DY_ptr + row_offs[:, None] * stride_dyb + h_offs[None, :] * stride_dyh
    dx_ptrs = DX_ptr + row_offs[:, None] * stride_dxb + h_offs[None, :] * stride_dxh
    dgp_ptrs = DG_PART_ptr + pid * stride_dgp + h_offs
    g_ptrs = G_ptr + h_offs

    full_mask = row_mask[:, None] & h_mask[None, :]
    x = tl.load(x_ptrs, mask=full_mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptrs, mask=full_mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptrs, mask=h_mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        # zero-centered gamma: dx flows through the effective gain (1 + g).
        # dgamma is unchanged: d(1 + g)/dg = 1, so it still accumulates dy * x_hat.
        g = g + 1.0
    rstd = tl.load(RSTD_ptr + row_offs, mask=row_mask, other=0.0).to(tl.float32)

    x_hat = x * rstd[:, None]
    dxhat = dy * g[None, :]
    m = tl.sum(dxhat * x_hat, axis=1) / H
    dx = (dxhat - x_hat * m[:, None]) * rstd[:, None]

    tl.store(dx_ptrs, dx.to(DX_ptr.dtype.element_ty), mask=full_mask)

    # Per-program dgamma reduction — mask out-of-range rows to zero so any
    # padding tail contributes nothing. Writes one fp32 [H] slab per program
    # instead of ROWS_PER_BLOCK rows.
    dgp_block = (dy * x_hat) * row_mask[:, None].to(tl.float32)
    dgp_row = tl.sum(dgp_block, axis=0)
    tl.store(dgp_ptrs, dgp_row, mask=h_mask)


# ---------------------------------------------------------------------------
# Backward — persistent grid-stride. dgamma accumulator stays in registers
# across the row loop; n_parts == num_programs (not B).
# ---------------------------------------------------------------------------
@triton.autotune(configs=_GRID_STRIDE_BWD_CONFIGS, key=["BLOCK_H", "B", "num_programs"])
@triton.jit
def rmsnorm_bwd_kernel_grid_stride(
    DY_ptr,
    X_ptr,
    G_ptr,
    RSTD_ptr,
    DX_ptr,
    DG_PART_ptr,
    stride_xb,
    stride_xh,
    stride_dyb,
    stride_dyh,
    stride_dxb,
    stride_dxh,
    stride_dgp,
    B,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    num_programs: tl.constexpr,
    ZERO_CENTERED: tl.constexpr = False,
):
    pid = tl.program_id(0)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    g = tl.load(G_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        # zero-centered gamma: dx flows through the effective gain (1 + g).
        # dgamma is unchanged: d(1 + g)/dg = 1, so it still accumulates dy * x_hat.
        g = g + 1.0
    dg_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for row in range(pid, B, num_programs):
        x_ptrs = X_ptr + row * stride_xb + h_offs * stride_xh
        dy_ptrs = DY_ptr + row * stride_dyb + h_offs * stride_dyh
        dx_ptrs = DX_ptr + row * stride_dxb + h_offs * stride_dxh

        x = tl.load(x_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_ptr + row).to(tl.float32)

        x_hat = x * rstd
        dxhat = dy * g
        m = tl.sum(dxhat * x_hat, axis=0) / H
        dx = (dxhat - x_hat * m) * rstd
        tl.store(dx_ptrs, dx.to(DX_ptr.dtype.element_ty), mask=h_mask)

        dg_acc += dy * x_hat

    dgp_ptrs = DG_PART_ptr + pid * stride_dgp + h_offs
    tl.store(dgp_ptrs, dg_acc, mask=h_mask)


# ---------------------------------------------------------------------------
# Backward — persistent grid-stride, fused residual variant.
# ---------------------------------------------------------------------------
@triton.autotune(configs=_GRID_STRIDE_BWD_CONFIGS, key=["BLOCK_H", "B", "num_programs"])
@triton.jit
def rmsnorm_bwd_residual_kernel_grid_stride(
    DY_ptr,
    DXPR_ptr,
    XPR_ptr,
    G_ptr,
    RSTD_ptr,
    DX_ptr,
    DG_PART_ptr,
    stride_xprb,
    stride_xprh,
    stride_dyb,
    stride_dyh,
    stride_dxprb,
    stride_dxprh,
    stride_dxb,
    stride_dxh,
    stride_dgp,
    B,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    num_programs: tl.constexpr,
):
    pid = tl.program_id(0)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    g = tl.load(G_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    dg_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for row in range(pid, B, num_programs):
        xpr_ptrs = XPR_ptr + row * stride_xprb + h_offs * stride_xprh
        dy_ptrs = DY_ptr + row * stride_dyb + h_offs * stride_dyh
        dxpr_ptrs = DXPR_ptr + row * stride_dxprb + h_offs * stride_dxprh
        dx_ptrs = DX_ptr + row * stride_dxb + h_offs * stride_dxh

        xpr = tl.load(xpr_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        dxpr = tl.load(dxpr_ptrs, mask=h_mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_ptr + row).to(tl.float32)

        x_hat = xpr * rstd
        dxhat = dy * g
        m = tl.sum(dxhat * x_hat, axis=0) / H
        dx_norm = (dxhat - x_hat * m) * rstd
        dx = dx_norm + dxpr
        tl.store(dx_ptrs, dx.to(DX_ptr.dtype.element_ty), mask=h_mask)

        dg_acc += dy * x_hat

    dgp_ptrs = DG_PART_ptr + pid * stride_dgp + h_offs
    tl.store(dgp_ptrs, dg_acc, mask=h_mask)


# ---------------------------------------------------------------------------
# Backward finalize — reduces (n_parts, H) fp32 partials to dgamma[H].
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_bwd_finalize_kernel(
    DGP_ptr,
    DG_ptr,
    n_parts,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    h_offs = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    n_offs = tl.arange(0, BLOCK_N)
    for p in range(0, n_parts, BLOCK_N):
        rows = p + n_offs
        row_mask = rows < n_parts
        ptrs = DGP_ptr + rows[:, None] * H + h_offs[None, :]
        tile = tl.load(ptrs, mask=row_mask[:, None] & h_mask[None, :], other=0.0)
        acc += tl.sum(tile, axis=0)
    tl.store(DG_ptr + h_offs, acc.to(DG_ptr.dtype.element_ty), mask=h_mask)


# ---------------------------------------------------------------------------
# Backward — 2D tile, fused residual variant.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_bwd_residual_kernel_multi_row(
    DY_ptr,
    DXPR_ptr,
    XPR_ptr,
    G_ptr,
    RSTD_ptr,
    DX_ptr,
    DG_PART_ptr,
    stride_xprb,
    stride_xprh,
    stride_dyb,
    stride_dyh,
    stride_dxprb,
    stride_dxprh,
    stride_dxb,
    stride_dxh,
    stride_dgp,
    B,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK
    row_offs = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = row_offs < B
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    xpr_ptrs = XPR_ptr + row_offs[:, None] * stride_xprb + h_offs[None, :] * stride_xprh
    dy_ptrs = DY_ptr + row_offs[:, None] * stride_dyb + h_offs[None, :] * stride_dyh
    dxpr_ptrs = DXPR_ptr + row_offs[:, None] * stride_dxprb + h_offs[None, :] * stride_dxprh
    dx_ptrs = DX_ptr + row_offs[:, None] * stride_dxb + h_offs[None, :] * stride_dxh
    dgp_ptrs = DG_PART_ptr + pid * stride_dgp + h_offs
    g_ptrs = G_ptr + h_offs

    full_mask = row_mask[:, None] & h_mask[None, :]
    xpr = tl.load(xpr_ptrs, mask=full_mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptrs, mask=full_mask, other=0.0).to(tl.float32)
    dxpr = tl.load(dxpr_ptrs, mask=full_mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptrs, mask=h_mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD_ptr + row_offs, mask=row_mask, other=0.0).to(tl.float32)

    x_hat = xpr * rstd[:, None]
    dxhat = dy * g[None, :]
    m = tl.sum(dxhat * x_hat, axis=1) / H
    dx_norm = (dxhat - x_hat * m[:, None]) * rstd[:, None]
    dx = dx_norm + dxpr

    tl.store(dx_ptrs, dx.to(DX_ptr.dtype.element_ty), mask=full_mask)

    dgp_block = (dy * x_hat) * row_mask[:, None].to(tl.float32)
    dgp_row = tl.sum(dgp_block, axis=0)
    tl.store(dgp_ptrs, dgp_row, mask=h_mask)


# ---------------------------------------------------------------------------
# Backward — persistent fused-residual kernel for unit-hidden-stride rows.
#
# Each program walks rows ``pid, pid + NPROG, ...`` with an explicit two-slot
# (ping-pong) software pipeline: the loads of the next row are issued before
# the current row is reduced and stored, and a slot is only reloaded after it
# has been consumed, so no loop-carried register copy forces the compiler to
# drain the in-flight loads at the loop header. The xpr / dxpr loads are
# streaming (``.cg`` -> ``sc0 nt``), dy is a default load, and the dx store is
# non-temporal (``.cs``);
# on gfx950 both raise the achieved HBM bandwidth of this 3-read / 1-write
# stream. dgamma is accumulated in fp32 registers and written as one fp32
# partial row per program (``(NPROG, H)``), reduced by the finalize kernel.
# ---------------------------------------------------------------------------
@triton.jit
def _bwd_res_load_tile(
    XPR_ptr,
    DY_ptr,
    DXPR_ptr,
    RSTD_ptr,
    t,
    r_offs,
    h_offs,
    h_mask,
    stride_xprb,
    stride_dyb,
    stride_dxprb,
    B,
    ROWS: tl.constexpr,
):
    rows = t * ROWS + r_offs
    rm = rows < B
    m2 = rm[:, None] & h_mask[None, :]
    r64 = rows[:, None].to(tl.int64)
    xpr = tl.load(XPR_ptr + r64 * stride_xprb + h_offs[None, :], mask=m2, other=0.0, cache_modifier=".cg")
    # dy takes a default (cache-allocating) load, the other two stay streaming: one
    # regular input stream measured ~3 us faster than all-``.cg`` (bwd 85.2 vs 88.2
    # us in the driver); a second regular stream costs ~+15 us.
    dy = tl.load(DY_ptr + r64 * stride_dyb + h_offs[None, :], mask=m2, other=0.0)
    dxpr = tl.load(DXPR_ptr + r64 * stride_dxprb + h_offs[None, :], mask=m2, other=0.0, cache_modifier=".cg")
    rstd = tl.load(RSTD_ptr + rows, mask=rm, other=0.0)
    return xpr, dy, dxpr, rstd


@triton.jit
def _bwd_res_compute_tile(
    xpr,
    dy,
    dxpr,
    rstd,
    g,
    DX_ptr,
    t,
    r_offs,
    h_offs,
    h_mask,
    stride_dxb,
    B,
    H: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = t * ROWS + r_offs
    m2 = (rows < B)[:, None] & h_mask[None, :]
    xf = xpr.to(tl.float32)
    dyf = dy.to(tl.float32)
    rs = rstd.to(tl.float32)
    x_hat = xf * rs[:, None]
    dxhat = dyf * g[None, :]
    m = tl.sum(dxhat * x_hat, axis=1) / H
    dx = (dxhat - x_hat * m[:, None]) * rs[:, None] + dxpr.to(tl.float32)
    # Non-temporal (``.cs``) dx store: with dy cache-allocating, it keeps the dx
    # stream from evicting dy (bwd 84.5 vs 85.6 us with ``.wt`` in the driver).
    tl.store(
        DX_ptr + rows[:, None].to(tl.int64) * stride_dxb + h_offs[None, :],
        dx.to(DX_ptr.dtype.element_ty),
        mask=m2,
        cache_modifier=".cs",
    )
    # Out-of-range rows load rstd = 0 and dy = 0, so they contribute nothing.
    return dyf * x_hat


@triton.jit
def rmsnorm_bwd_residual_kernel_prefetch(
    DY_ptr,
    DXPR_ptr,
    XPR_ptr,
    G_ptr,
    RSTD_ptr,
    DX_ptr,
    DG_PART_ptr,
    stride_xprb,
    stride_dyb,
    stride_dxprb,
    stride_dxb,
    stride_dgp,
    B,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
    NPROG: tl.constexpr,
):
    pid = tl.program_id(0)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    r_offs = tl.arange(0, ROWS)
    n_tiles = tl.cdiv(B, ROWS)

    g = tl.load(G_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    dg_acc = tl.zeros((ROWS, BLOCK_H), dtype=tl.float32)

    xa, dya, dxa, ra = _bwd_res_load_tile(
        XPR_ptr,
        DY_ptr,
        DXPR_ptr,
        RSTD_ptr,
        pid,
        r_offs,
        h_offs,
        h_mask,
        stride_xprb,
        stride_dyb,
        stride_dxprb,
        B,
        ROWS,
    )
    # Consume slot A once before the loop (a non-pure no-op the compiler cannot drop or sink). Without it the
    # waitcnt pass merges the preheader's and the back edge's differently ordered slot-A loads into a full
    # ``s_waitcnt vmcnt(0)`` at the loop header, which drains the prefetch and the dx stores every 2 rows; with
    # it the header waits only for the oldest in-flight load. Numerics are untouched.
    tl.inline_asm_elementwise(
        "v_mov_b32 $0, 0", "=v,v,v,v,v", [xa, dya, dxa, ra[:, None]], dtype=tl.int32, is_pure=False, pack=1
    )
    for t in range(pid, n_tiles, 2 * NPROG):
        xb, dyb, dxb, rb = _bwd_res_load_tile(
            XPR_ptr,
            DY_ptr,
            DXPR_ptr,
            RSTD_ptr,
            t + NPROG,
            r_offs,
            h_offs,
            h_mask,
            stride_xprb,
            stride_dyb,
            stride_dxprb,
            B,
            ROWS,
        )
        dg_acc += _bwd_res_compute_tile(
            xa, dya, dxa, ra, g, DX_ptr, t, r_offs, h_offs, h_mask, stride_dxb, B, H, ROWS
        )
        xa, dya, dxa, ra = _bwd_res_load_tile(
            XPR_ptr,
            DY_ptr,
            DXPR_ptr,
            RSTD_ptr,
            t + 2 * NPROG,
            r_offs,
            h_offs,
            h_mask,
            stride_xprb,
            stride_dyb,
            stride_dxprb,
            B,
            ROWS,
        )
        dg_acc += _bwd_res_compute_tile(
            xb, dyb, dxb, rb, g, DX_ptr, t + NPROG, r_offs, h_offs, h_mask, stride_dxb, B, H, ROWS
        )

    dg_row = tl.sum(dg_acc, axis=0)
    # Write-through partial row (bwd 84.15 vs 84.82 us with a plain store).
    tl.store(DG_PART_ptr + pid * stride_dgp + h_offs, dg_row, mask=h_mask, cache_modifier=".wt")


# ---------------------------------------------------------------------------
# Backward finalize, wide variant — reduces (n_parts, H) fp32 partials to
# dgamma[H]. One program per BLOCK_H-wide column slab (BLOCK_H=32 -> 256
# programs at H=8192, one per CU, instead of the stock 128 x 2-wave grid); the
# BLOCK_N x BLOCK_H fp32 accumulator is carried across the n_parts loop and
# reduced once at the end. The summation order depends only on n_parts and
# the constexprs, so dgamma is deterministic.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_bwd_finalize_wide_kernel(
    DGP_ptr,
    DG_ptr,
    n_parts,
    stride_p,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    h_offs = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    n_offs = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
    for p in range(0, n_parts, BLOCK_N):
        rows = p + n_offs
        ptrs = DGP_ptr + rows[:, None] * stride_p + h_offs[None, :]
        acc += tl.load(ptrs, mask=(rows < n_parts)[:, None] & h_mask[None, :], other=0.0)
    tl.store(DG_ptr + h_offs, tl.sum(acc, axis=0).to(DG_ptr.dtype.element_ty), mask=h_mask)


# ---------------------------------------------------------------------------
# Forward — fused residual add, unit hidden stride, one row per program.
# Same math as ``rmsnorm_fwd_residual_kernel`` (x_plus_r is the identical fp32
# add + one bf16 round), with gamma loaded ahead of the reduction, streaming
# (``.cg`` -> ``sc0 nt``) loads of x / residual, and write-through (``.wt``)
# stores of x_plus_r / y, which raise the achieved HBM bandwidth on gfx950.
# ---------------------------------------------------------------------------
@triton.jit
def rmsnorm_fwd_residual_kernel_stream(
    X_ptr,
    R_ptr,
    G_ptr,
    Y_ptr,
    XPR_ptr,
    RSTD_ptr,
    stride_xb,
    stride_rb,
    stride_yb,
    stride_xprb,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    SKIP_Y_STORE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    if not SKIP_Y_STORE:
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + row * stride_xb + offs, mask=mask, other=0.0, cache_modifier=".cg").to(tl.float32)
    r = tl.load(R_ptr + row * stride_rb + offs, mask=mask, other=0.0, cache_modifier=".cg").to(tl.float32)
    xpr = x + r
    tl.store(
        XPR_ptr + row * stride_xprb + offs, xpr.to(XPR_ptr.dtype.element_ty), mask=mask, cache_modifier=".wt"
    )
    var = tl.sum(xpr * xpr, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    if not SKIP_Y_STORE:
        y = (xpr * rstd * g).to(Y_ptr.dtype.element_ty)
        tl.store(Y_ptr + row * stride_yb + offs, y, mask=mask, cache_modifier=".wt")
    tl.store(RSTD_ptr + row, rstd)
