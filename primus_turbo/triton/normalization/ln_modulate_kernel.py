###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels of the fused LayerNorm + modulate: ``layer_norm(x) * (1 + scale) + shift`` for ``x`` of
shape ``[S, B, H]`` (token-major, as Megatron lays out activations) and ``[B, H]`` scale and shift, LayerNorm
without affine parameters.

These are Primus's existing LayerNorm + AdaLN-modulate Triton kernels (the Flux diffusion module's
``fused_ln_modulate``), moved into Turbo; the single-pass backward and its partial reduction are new.

Forward: one kernel, one program per token row, which also writes the row's mean and rstd for the backward.
Backward, two ways with the same dx:

* two kernels (``_ln_modulate_bwd_dscale_dshift_kernel`` over ``(B, H)`` columns, then
  ``_ln_modulate_bwd_dx_kernel`` per row): each streams the gradient and x out of HBM, so together two reads
  of each;
* one pass (``_ln_modulate_bwd_single_pass_kernel``): a program owns one batch element, a slice of S and all of
  H, does the H reductions of dx in its loop and the S reductions of dscale / dshift across it, so the
  gradient and x are read once. Its partial sums per slice are added in a fixed order by
  ``_ln_modulate_bwd_reduce_partials_kernel``: deterministic.

The single-pass kernel can also add a second gradient term while loading (``HAS_G2``), for a norm output with
two consumers; the sum is rounded to the storage dtype as a separate add would, so the result is bit-identical
to adding first.
"""

import triton
import triton.language as tl


@triton.jit
def _ln_modulate_fwd_kernel(
    X_ptr,
    Scale_ptr,
    Shift_ptr,
    Out_ptr,
    Mean_ptr,
    Rstd_ptr,
    S,
    B,
    H,
    eps,
    stride_x_row,
    stride_sc_b,
    BLOCK_H: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    b_idx = row % B
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H

    x_off = row * stride_x_row + offs_h
    sc_off = b_idx * stride_sc_b + offs_h

    x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / H

    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / H
    rstd = 1.0 / tl.sqrt(var + eps)
    x_hat = x_centered * rstd

    sc = tl.load(Scale_ptr + sc_off, mask=mask).to(tl.float32)
    sh = tl.load(Shift_ptr + sc_off, mask=mask).to(tl.float32)
    out = x_hat * (1.0 + sc) + sh

    tl.store(Out_ptr + x_off, out.to(OUT_DTYPE), mask=mask)
    tl.store(Mean_ptr + row, mean)
    tl.store(Rstd_ptr + row, rstd)


@triton.jit
def _ln_modulate_bwd_dscale_dshift_kernel(
    Grad_ptr,
    X_ptr,
    Mean_ptr,
    Rstd_ptr,
    DScale_ptr,
    DShift_ptr,
    S,
    B,
    H,
    XBLOCK: tl.constexpr,
    RBLOCK: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < (B * H)
    x_bh = xindex
    x_b = xindex // H

    r_base = tl.arange(0, RBLOCK)[None, :]

    acc_dscale = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    acc_dshift = tl.full([XBLOCK, RBLOCK], 0, tl.float32)

    for r_off in range(0, S, RBLOCK):
        r_idx = r_off + r_base
        r_mask = r_idx < S
        mask = xmask & r_mask

        g_off = x_bh + (r_idx * B * H)
        x_off = x_bh + (r_idx * B * H)
        row = x_b + r_idx * B

        g = tl.load(Grad_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        mean_val = tl.load(Mean_ptr + row, mask=mask, other=0.0)
        rstd_val = tl.load(Rstd_ptr + row, mask=mask, other=0.0)

        x_hat = (x - mean_val) * rstd_val
        acc_dscale = tl.where(mask, acc_dscale + g * x_hat, acc_dscale)
        acc_dshift = tl.where(mask, acc_dshift + g, acc_dshift)

    dscale_val = tl.sum(acc_dscale, 1)[:, None]
    dshift_val = tl.sum(acc_dshift, 1)[:, None]
    tl.store(DScale_ptr + x_bh, dscale_val.to(OUT_DTYPE), mask=xmask)
    tl.store(DShift_ptr + x_bh, dshift_val.to(OUT_DTYPE), mask=xmask)


@triton.jit
def _ln_modulate_bwd_dx_kernel(
    Grad_ptr,
    X_ptr,
    Mean_ptr,
    Rstd_ptr,
    Scale_ptr,
    DX_ptr,
    S,
    B,
    H,
    stride_sc_b,
    BLOCK_H: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    sb_idx = tl.program_id(0)
    b_idx = sb_idx % B
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H

    sc_off = b_idx * stride_sc_b + offs_h
    scale_val = tl.load(Scale_ptr + sc_off, mask=mask).to(tl.float32)
    one_plus_scale = 1.0 + scale_val

    row_off = sb_idx * H + offs_h

    g = tl.load(Grad_ptr + row_off, mask=mask).to(tl.float32)
    x = tl.load(X_ptr + row_off, mask=mask).to(tl.float32)
    mean = tl.load(Mean_ptr + sb_idx)
    rstd = tl.load(Rstd_ptr + sb_idx)

    x_hat = (x - mean) * rstd
    d_x_hat = g * one_plus_scale

    inv_H = 1.0 / H
    d_x_hat_masked = tl.where(mask, d_x_hat, 0.0)
    xhat_masked = tl.where(mask, x_hat, 0.0)
    c1 = tl.sum(xhat_masked * d_x_hat_masked, axis=0) * inv_H
    c2 = tl.sum(d_x_hat_masked, axis=0) * inv_H
    d_x = rstd * (d_x_hat - c2 - x_hat * c1)

    tl.store(DX_ptr + row_off, d_x.to(OUT_DTYPE), mask=mask)


@triton.jit
def _ln_modulate_bwd_single_pass_kernel(
    Grad_ptr,
    Grad2_ptr,
    X_ptr,
    Mean_ptr,
    Rstd_ptr,
    Scale_ptr,
    DX_ptr,
    DScaleP_ptr,
    DShiftP_ptr,
    S,
    B,
    H,
    stride_sc_b,
    BLOCK_H: tl.constexpr,
    NS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    HAS_G2: tl.constexpr,
):
    b_idx = tl.program_id(0)
    s_blk = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < H
    inv_H = 1.0 / H

    scale_val = tl.load(Scale_ptr + b_idx * stride_sc_b + offs_h, mask=mask).to(tl.float32)
    one_plus_scale = 1.0 + scale_val
    acc_dscale = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_dshift = tl.zeros([BLOCK_H], dtype=tl.float32)

    # Strided rather than blocked over S, so that programs running at the same time read
    # neighbouring rows.
    for s_idx in tl.range(s_blk, S, NS):
        row = s_idx * B + b_idx
        row_off = row * H + offs_h

        g = tl.load(Grad_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        if HAS_G2:
            g2 = tl.load(Grad2_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
            g = (g + g2).to(OUT_DTYPE).to(tl.float32)
        x = tl.load(X_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean_ptr + row)
        rstd = tl.load(Rstd_ptr + row)

        x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
        d_x_hat = tl.where(mask, g * one_plus_scale, 0.0)
        c1 = tl.sum(x_hat * d_x_hat, axis=0) * inv_H
        c2 = tl.sum(d_x_hat, axis=0) * inv_H
        d_x = rstd * (d_x_hat - c2 - x_hat * c1)
        tl.store(DX_ptr + row_off, d_x.to(OUT_DTYPE), mask=mask)

        acc_dscale += g * x_hat
        acc_dshift += tl.where(mask, g, 0.0)

    p_off = (b_idx * NS + s_blk) * H + offs_h
    tl.store(DScaleP_ptr + p_off, acc_dscale, mask=mask)
    tl.store(DShiftP_ptr + p_off, acc_dshift, mask=mask)


@triton.jit
def _ln_modulate_bwd_reduce_partials_kernel(
    DScaleP_ptr,
    DShiftP_ptr,
    DScale_ptr,
    DShift_ptr,
    H,
    NS: tl.constexpr,
    BLOCK: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    b_idx = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    acc_scale = tl.zeros([BLOCK], dtype=tl.float32)
    acc_shift = tl.zeros([BLOCK], dtype=tl.float32)
    # Fixed trip count in a fixed order: deterministic.
    for i in tl.static_range(NS):
        base = (b_idx * NS + i) * H + offs
        acc_scale += tl.load(DScaleP_ptr + base, mask=mask, other=0.0)
        acc_shift += tl.load(DShiftP_ptr + base, mask=mask, other=0.0)
    tl.store(DScale_ptr + b_idx * H + offs, acc_scale.to(OUT_DTYPE), mask=mask)
    tl.store(DShift_ptr + b_idx * H + offs, acc_shift.to(OUT_DTYPE), mask=mask)
