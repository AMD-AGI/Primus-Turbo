###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels of the single-pass Wan AdaLN LayerNorm-family backward ([B, S, H] layout): norm1/norm3 (``adaln_ln_mod_bwd_kernel``),
norm2 + gated residual (``adaln_ln2_gate_bwd_kernel``) and the fixed-order partial reduction. See ``primus_turbo.pytorch.ops.adaln_bsh``."""

import triton
import triton.language as tl


@triton.jit
def adaln_ln_mod_bwd_kernel(
    G,
    X,
    R,
    Mean,
    Rstd,
    Scale,
    DX,
    DScaleP,
    DShiftP,
    S,
    H,
    stride_sc_b,
    BLOCK_H: tl.constexpr,
    NS: tl.constexpr,
    HAS_R: tl.constexpr,
):
    b = tl.program_id(0)
    sb = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    inv_h = 1.0 / H
    sc = tl.load(Scale + b * stride_sc_b + offs, mask=mask, other=0.0).to(tl.float32)
    acc_ds = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_dh = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.range(sb, S, NS):
        row = (b * S + s).to(tl.int64)
        g = tl.load(G + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean + row)
        rstd = tl.load(Rstd + row)
        xhat = tl.where(mask, (x - mean) * rstd, 0.0)
        dxh = tl.where(mask, g * sc, 0.0)
        c1 = tl.sum(xhat * dxh, axis=0) * inv_h
        c2 = tl.sum(dxh, axis=0) * inv_h
        dx = rstd * (dxh - c2 - xhat * c1)
        if HAS_R:
            dx += tl.load(R + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(DX + row * H + offs, dx.to(DX.dtype.element_ty), mask=mask)
        acc_ds += g * xhat
        acc_dh += tl.where(mask, g, 0.0)
    p = (b * NS + sb) * H + offs
    tl.store(DScaleP + p, acc_ds, mask=mask)
    tl.store(DShiftP + p, acc_dh, mask=mask)


@triton.jit
def adaln_ln2_gate_bwd_kernel(
    G,
    R,
    X,
    A,
    Mean,
    Rstd,
    Gamma,
    Gate,
    DH,
    DA,
    DGateP,
    DGammaP,
    DBetaP,
    S,
    H,
    stride_gate_b,
    BLOCK_H: tl.constexpr,
    NS: tl.constexpr,
    HAS_R: tl.constexpr,
):
    b = tl.program_id(0)
    sb = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    inv_h = 1.0 / H
    gamma = tl.load(Gamma + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(Gate + b * stride_gate_b + offs, mask=mask, other=0.0).to(tl.float32)
    acc_dgate = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_dgamma = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_dbeta = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.range(sb, S, NS):
        row = (b * S + s).to(tl.int64)
        g = tl.load(G + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(Mean + row)
        rstd = tl.load(Rstd + row)
        xhat = tl.where(mask, (x - mean) * rstd, 0.0)
        dxh = tl.where(mask, g * gamma, 0.0)
        c1 = tl.sum(xhat * dxh, axis=0) * inv_h
        c2 = tl.sum(dxh, axis=0) * inv_h
        dh2 = rstd * (dxh - c2 - xhat * c1)
        if HAS_R:
            dh2 += tl.load(R + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(DH + row * H + offs, dh2.to(DH.dtype.element_ty), mask=mask)
        tl.store(DA + row * H + offs, (dh2 * gate).to(DA.dtype.element_ty), mask=mask)
        a = tl.load(A + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dgate += dh2 * a
        acc_dgamma += g * xhat
        acc_dbeta += tl.where(mask, g, 0.0)
    p = (b * NS + sb) * H + offs
    tl.store(DGateP + p, acc_dgate, mask=mask)
    tl.store(DGammaP + p, acc_dgamma, mask=mask)
    tl.store(DBetaP + p, acc_dbeta, mask=mask)


@triton.jit
def adaln_reduce_partials_kernel(P, Out, NSUM, H, BLOCK: tl.constexpr):
    """Out[g, h] = sum over i < NSUM of P[g, i, h], in a fixed order."""
    g = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(NSUM):
        acc += tl.load(P + (g * NSUM + i) * H + offs, mask=mask, other=0.0)
    tl.store(Out + g * H + offs, acc, mask=mask)
