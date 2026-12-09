###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 (E4M3, one E8M0 exponent per 32 elements) variants of the MegaMoE pool quant kernels for gfx1250.

Same tiles, outputs and layouts as quantization_fp8blk_moe_kernel's _dual_1x128_128x1 / SwiGLU fwd / SwiGLU bwd
kernels, with 1x32 row scales (Q [P, C], S [P, C/32]: one byte per 32 channels) and 32x1 column scales (QT [C, P],
ST [C, P/32]: one byte per 32 pool rows) instead of 1x128 / 128x1: the planes the gfx1250 WMMA-scale GEMMs (mxgp,
vk) read, without the 4x repetition. Weights: mx_w (16x32 blocks, see there).
"""

import torch
import triton
import triton.language as tl

from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import _ue8m0_exp
from primus_turbo.triton.quantization.quantization_fp8blk_utils import pow2_neg_fly

__all__ = ["mx_quant_dual", "mx_swiglu_fwd_dual", "mx_swiglu_bwd_dual", "mx_w"]


@triton.jit
def _qt_mx(v, p, cq, pcq, c, pt, P, C, Q, S, QT, ST, FP8_MAX: tl.constexpr):
    """one [128 pool rows, 128 cols] fp32 tile -> Q (1x32 row scales) and QT (32x1 column scales)."""
    av = tl.abs(v)
    # rows: 4 groups of 32 columns
    er = _ue8m0_exp(tl.max(tl.reshape(av, (128, 4, 32)), axis=2), FP8_MAX)  # [128, 4]
    sr = tl.reshape(tl.broadcast_to(pow2_neg_fly(er)[:, :, None], (128, 4, 32)), (128, 128))
    qr = (v * sr).to(Q.dtype.element_ty)
    tl.store(Q + p[:, None].to(tl.int64) * C + cq[None, :], qr)
    j4 = tl.arange(0, 4)
    tl.store(S + p[:, None].to(tl.int64) * (C // 32) + pcq * 4 + j4[None, :], ((er + 127) & 0xFF).to(tl.uint8))
    # columns: 4 groups of 32 pool rows
    ec = _ue8m0_exp(tl.max(tl.reshape(av, (4, 32, 128)), axis=1), FP8_MAX)  # [4, 128]
    sc = tl.reshape(tl.broadcast_to(pow2_neg_fly(ec)[:, None, :], (4, 32, 128)), (128, 128))
    qc = (v * sc).to(QT.dtype.element_ty)
    u = tl.reshape(qc.to(tl.uint8, bitcast=True).to(tl.int32), (32, 4, 128))
    w = tl.sum(u << (tl.arange(0, 4) * 8)[None, :, None], axis=1)  # [32, 128]
    pw = pt * 32 + tl.arange(0, 32)
    tl.store(QT.to(tl.pointer_type(tl.int32)) + c[:, None].to(tl.int64) * (P // 4) + pw[None, :], tl.trans(w))
    tl.store(
        ST + c[:, None].to(tl.int64) * (P // 32) + pt * 4 + j4[None, :], tl.trans(((ec + 127) & 0xFF).to(tl.uint8))
    )


@triton.jit
def _qt_tw(v, p, cq, pcq, c, pt, P, C, Q, S, QT, ST, EG, AMAX, FP8_MAX: tl.constexpr):
    """tensorwise: one power-of-two exponent (EG, device scalar) for the whole tensor, both copies; records the tile
    amax into AMAX (fp32 bits, atomic max) for the next call's (delayed) exponent."""
    e = tl.load(EG)
    av = tl.abs(v)
    # per-program partial amax (one slot per program; a same-address atomic serializes ~26k programs)
    slot = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
    tl.store(AMAX + slot, tl.max(tl.max(av, axis=1), axis=0))
    qf = tl.minimum(tl.maximum(v * pow2_neg_fly(e), -FP8_MAX), FP8_MAX)
    q = qf.to(Q.dtype.element_ty)
    tl.store(Q + p[:, None].to(tl.int64) * C + cq[None, :], q)
    j4 = tl.arange(0, 4)
    eb = (tl.zeros((128, 4), dtype=tl.int32) + ((e + 127) & 0xFF)).to(tl.uint8)
    tl.store(S + p[:, None].to(tl.int64) * (C // 32) + pcq * 4 + j4[None, :], eb)
    u = tl.reshape(q.to(tl.uint8, bitcast=True).to(tl.int32), (32, 4, 128))
    w = tl.sum(u << (tl.arange(0, 4) * 8)[None, :, None], axis=1)
    pw = pt * 32 + tl.arange(0, 32)
    tl.store(QT.to(tl.pointer_type(tl.int32)) + c[:, None].to(tl.int64) * (P // 4) + pw[None, :], tl.trans(w))
    tl.store(ST + c[:, None].to(tl.int64) * (P // 32) + pt * 4 + j4[None, :], eb)


@triton.jit
def _qt(v, p, cq, pcq, c, pt, P, C, Q, S, QT, ST, EG, AMAX, FP8_MAX: tl.constexpr, TW: tl.constexpr):
    if TW:
        _qt_tw(v, p, cq, pcq, c, pt, P, C, Q, S, QT, ST, EG, AMAX, FP8_MAX)
    else:
        _qt_mx(v, p, cq, pcq, c, pt, P, C, Q, S, QT, ST, FP8_MAX)


@triton.jit
def _mx_dual_kernel(X, ROWMAP, Q, S, QT, ST, P, C, stride_x, PREAL, EG, AMAX, CREAL, HAS_MAP: tl.constexpr,
                    FP8_MAX: tl.constexpr, TW: tl.constexpr):
    pt = tl.program_id(0)
    pc = tl.program_id(1)
    if pt * 128 >= tl.load(PREAL):
        return
    p = pt * 128 + tl.arange(0, 128)
    c = pc * 128 + tl.arange(0, 128)
    if HAS_MAP:
        src = tl.load(ROWMAP + p)
        valid = src >= 0
        src = tl.where(valid, src, 0)
    else:
        src = p
        valid = p < P
    x = tl.load(
        X + src[:, None].to(tl.int64) * stride_x + c[None, :], mask=valid[:, None] & (c < CREAL)[None, :], other=0.0
    ).to(tl.float32)
    _qt(x, p, c, pc, c, pt, P, C, Q, S, QT, ST, EG, AMAX, FP8_MAX, TW)


def _tw_args(tw, nslots, dev):
    """(EG, partial-amax buffer) for the kernels; the caller reduces the buffer into tw[1] with _tw_done."""
    if tw is None:
        return None, None
    return (tw[0], torch.zeros(nslots, dtype=torch.float32, device=dev)), tw[1]


def _tw_done(args, amax_out):
    if args is not None:
        torch.amax(args[1], dim=0, keepdim=True, out=amax_out)


def _alloc(P, C, dev):
    return (
        torch.empty((P, C), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((P, C // 32), device=dev, dtype=torch.uint8),
        torch.empty((C, P), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((C, P // 32), device=dev, dtype=torch.uint8),
    )


# PRIMUS_OSS_MOE_QG=1 (MX): the dispatch gather + dual quant (x / dy) runs as the persistent Gluon kernel
# (swiglu_mx_moe_gluon._qg_kernel, 0.20 vs 0.32 ms at the EP1 pool) instead of _mx_dual_kernel. Same bytes.
_QG = __import__("os").environ.get("PRIMUS_OSS_MOE_QG", "0") in ("1", "2")
# PRIMUS_OSS_MOE_MX8_QG=1 (MX, with PRIMUS_OSS_MOE_QG): the gather + dual quant by TDM gather (gluon/quantization/
# mx8_moe_gluon.mx8_quant_gather). PRIMUS_OSS_MOE_MX8_SW=1: the SwiGLU fwd / bwd quants on mx8_moe_gluon. Same bytes.
_MX8_QG = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_QG", "0") == "1"
_MX8_SW = __import__("os").environ.get("PRIMUS_OSS_MOE_MX8_SW", "0") == "1"


def _tag_pk(s):
    """s was written in the dsv4up-packed layout (same bytes, [P/128, C*4] order; PRIMUS_OSS_MOE_MX8_GG)."""
    s._mx8_pk = True
    return s


def mx_quant_dual(x, P, rowmap, preal, tw=None, cpad=None, pk=False):
    """x [rows, C] bf16 -> pool-ordered (q [P, C], s [P, C/32], qT [C, P], sT [C, P/32]), MX 1x32 / 32x1.
    ``cpad``: quantize as if x had cpad columns (the extra ones zero), without a padded copy.
    ``pk``: s may come back packed for the Gluon grouped GEMM (then s._mx8_pk is set)."""
    creal = x.shape[1]
    C = creal if cpad is None else cpad
    assert P % 128 == 0 and C % 128 == 0 and x.stride(1) == 1 and C >= creal
    q, s, qT, sT = _alloc(P, C, x.device)
    if _QG and x.dtype == torch.bfloat16 and tw is None:  # MX only (TW: the Triton kernel is faster)
        from primus_turbo.gluon.quantization.swiglu_mx_moe_gluon import gl_quant_gather

        if _MX8_QG and x.data_ptr() % 16 == 0 and (x.stride(0) * 2) % 16 == 0:
            from primus_turbo.gluon.quantization.mx8_moe_gluon import mx8_quant_gather

            mx8_quant_gather(x, P, rowmap, preal, C, q, s, qT, sT, pk=pk)
            return q, _tag_pk(s) if pk else s, qT, sT

        gl_quant_gather(x, P, rowmap, preal, C, q, s, qT, sT, tw=tw)
        return q, s, qT, sT
    tw, aout = _tw_args(tw, (P // 128) * (C // 128), x.device)
    _mx_dual_kernel[(P // 128, C // 128)](
        x, rowmap, q, s, qT, sT, P, C, x.stride(0), preal, *(tw if tw is not None else (preal, preal)), creal,
        HAS_MAP=int(rowmap is not None), FP8_MAX=448.0, TW=int(tw is not None), num_warps=8,
    )
    _tw_done(tw, aout)
    return q, s, qT, sT


@triton.jit
def _mx_swiglu_fwd_kernel(L1, W, Q, S, QT, ST, P, I, PREAL, EG, AMAX, TW: tl.constexpr, ALPHA: tl.constexpr, OFF: tl.constexpr,
                          GLO: tl.constexpr, GHI: tl.constexpr, UCL: tl.constexpr, FP8_MAX: tl.constexpr):
    pt = tl.program_id(0)
    pc = tl.program_id(1)
    if pt * 128 >= tl.load(PREAL):
        return
    p = pt * 128 + tl.arange(0, 128)
    c = pc * 128 + tl.arange(0, 128)
    rowp = L1 + p[:, None].to(tl.int64) * (2 * I)
    g = tl.load(rowp + c[None, :]).to(tl.float32)
    u = tl.load(rowp + (I + c)[None, :]).to(tl.float32)
    w = tl.load(W + p)
    g = tl.minimum(tl.maximum(g, GLO), GHI)
    u = tl.minimum(tl.maximum(u, -UCL), UCL)
    act = g * tl.sigmoid(ALPHA * g) * (u + OFF) * w[:, None]
    _qt(act, p, c, pc, c, pt, P, I, Q, S, QT, ST, EG, AMAX, FP8_MAX, TW)


# PRIMUS_OSS_MOE_GLSW (default 1): the SwiGLU fwd / bwd quants run as the persistent Gluon kernels
# (gluon/quantization/swiglu_mx_moe_gluon.py; same math, fast sigmoid); 0 keeps the Triton kernels below.
_GLSW = __import__("os").environ.get("PRIMUS_OSS_MOE_GLSW", "1") == "1"


def mx_swiglu_fwd_dual(l1, w, activation, preal, tw=None, pk=False):
    from primus_turbo.flydsl.utils.glu_activation import activation_constexpr

    alpha, off, glo, ghi, ucl = activation_constexpr(activation)
    P, I2 = l1.shape
    I = I2 // 2
    q, s, qT, sT = _alloc(P, I, l1.device)
    if _MX8_SW and tw is None:
        from primus_turbo.gluon.quantization.mx8_moe_gluon import mx8_swiglu_fwd

        mx8_swiglu_fwd(l1, w, (alpha, off, glo, ghi, ucl), preal, q, s, qT, sT, pk=pk)
        return q, _tag_pk(s) if pk else s, qT, sT
    if _GLSW:
        from primus_turbo.gluon.quantization.swiglu_mx_moe_gluon import gl_swiglu_fwd

        gl_swiglu_fwd(l1, w, (alpha, off, glo, ghi, ucl), preal, q, s, qT, sT, tw=tw)
        return q, s, qT, sT
    tw, aout = _tw_args(tw, (P // 128) * (I // 128), l1.device)
    _mx_swiglu_fwd_kernel[(P // 128, I // 128)](
        l1, w, q, s, qT, sT, P, I, preal, *(tw if tw is not None else (preal, preal)), TW=int(tw is not None),
        ALPHA=alpha, OFF=off, GLO=glo, GHI=ghi, UCL=ucl, FP8_MAX=448.0,
        num_warps=8,
    )
    _tw_done(tw, aout)
    return q, s, qT, sT


@triton.jit
def _mx_swiglu_bwd_kernel(DA, L1, W, Q, S, QT, ST, GW, P, I, PREAL, EG, AMAX, TW: tl.constexpr, ALPHA: tl.constexpr, OFF: tl.constexpr,
                          GLO: tl.constexpr, GHI: tl.constexpr, UCL: tl.constexpr, FP8_MAX: tl.constexpr):
    pt = tl.program_id(0)
    pc = tl.program_id(1)
    if pt * 128 >= tl.load(PREAL):
        return
    p = pt * 128 + tl.arange(0, 128)
    c = pc * 128 + tl.arange(0, 128)
    rowp = L1 + p[:, None].to(tl.int64) * (2 * I)
    gc = c
    uc = I + c
    g0 = tl.load(rowp + gc[None, :]).to(tl.float32)
    u0 = tl.load(rowp + uc[None, :]).to(tl.float32)
    d = tl.load(DA + p[:, None].to(tl.int64) * I + c[None, :]).to(tl.float32)
    w = tl.load(W + p)
    g = tl.minimum(tl.maximum(g0, GLO), GHI)
    u = tl.minimum(tl.maximum(u0, -UCL), UCL)
    sg = tl.sigmoid(ALPHA * g)
    silu = g * sg
    up = u + OFF
    tl.store(GW + p.to(tl.int64) * (I // 128) + pc, tl.sum(d * silu * up, axis=1))
    dw = d * w[:, None]
    gin = (g0 >= GLO) & (g0 <= GHI)
    uin = (u0 >= -UCL) & (u0 <= UCL)
    d_up = tl.where(uin, dw * silu, 0.0)
    d_gate = tl.where(gin, dw * up * (sg + ALPHA * g * sg * (1.0 - sg)), 0.0)
    _qt(d_gate, p, gc, pc, c, pt, P, 2 * I, Q, S, QT, ST, EG, AMAX, FP8_MAX, TW)
    _qt(d_up, p, uc, pc + I // 128, c + I, pt, P, 2 * I, Q, S, QT, ST, EG,
        AMAX + tl.num_programs(0) * tl.num_programs(1), FP8_MAX, TW)


def mx_swiglu_bwd_dual(d_act, l1, w, activation, preal, tw=None, pk=False):
    """-> (q [P, 2I], s, qT [2I, P], sT) of grad_l1 and the raw d w partials [P, I/128]."""
    from primus_turbo.flydsl.utils.glu_activation import activation_constexpr

    alpha, off, glo, ghi, ucl = activation_constexpr(activation)
    P, I = d_act.shape
    q, s, qT, sT = _alloc(P, 2 * I, d_act.device)
    gw = torch.empty((P, I // 128), device=d_act.device, dtype=torch.float32)
    if _MX8_SW and tw is None:
        from primus_turbo.gluon.quantization.mx8_moe_gluon import mx8_swiglu_bwd

        mx8_swiglu_bwd(d_act, l1, w, (alpha, off, glo, ghi, ucl), preal, q, s, qT, sT, gw, pk=pk)
        return q, _tag_pk(s) if pk else s, qT, sT, gw
    if _GLSW:
        from primus_turbo.gluon.quantization.swiglu_mx_moe_gluon import gl_swiglu_bwd

        gl_swiglu_bwd(d_act, l1, w, (alpha, off, glo, ghi, ucl), preal, q, s, qT, sT, gw, tw=tw)
        return q, s, qT, sT, gw
    tw, aout = _tw_args(tw, 2 * (P // 128) * (I // 128), d_act.device)
    _mx_swiglu_bwd_kernel[(P // 128, I // 128)](
        d_act, l1, w, q, s, qT, sT, gw, P, I, preal, *(tw if tw is not None else (preal, preal)),
        TW=int(tw is not None), ALPHA=alpha, OFF=off, GLO=glo, GHI=ghi, UCL=ucl,
        FP8_MAX=448.0, num_warps=8,
    )
    _tw_done(tw, aout)
    return q, s, qT, sT, gw


@triton.jit
def _mx_w_kernel(W, Q, S, QT, ST, N, K, NP, KP, HALF, HALFP, FP8_MAX: tl.constexpr, SPLIT: tl.constexpr,
                 DO_Q: tl.constexpr = 1, DO_QT: tl.constexpr = 1):
    """grid (NP // 128, KP // 128, G): one 128x128 block of the zero-padded expert weight g, quantized with one E8M0
    per 16 rows x 32 columns (Q [G, NP, KP], S [G, NP, KP/32]) and, separately, its transpose with one per 16 rows x
    32 columns of W^T (QT [SPLIT, G, KP, NP/SPLIT], ST): the gfx1250 grouped GEMMs read one B scale row per 16-row
    fragment, so 16x32 is the finest weight block they take."""
    nb = tl.program_id(0)
    kb = tl.program_id(1)
    g = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, 128)
    rp = nb * 128 + r
    if SPLIT == 2:
        h = rp // HALFP
        j = rp - h * HALFP
        rv = j < HALF
        rs = h * HALF + j
    else:
        rv = rp < N
        rs = rp
    cp = kb * 128 + r
    cv = cp < K
    w = tl.load(
        W + g * N * K + rs[:, None].to(tl.int64) * K + cp[None, :], mask=rv[:, None] & cv[None, :], other=0.0
    ).to(tl.float32)
    aw = tl.abs(w)
    j4 = tl.arange(0, 4)
    # Q: rows n (16-groups) x cols k (32-groups)
    if DO_Q:
        _mx_w_q(w, aw, Q, S, g, rp, cp, kb, NP, KP, FP8_MAX)
    if DO_QT:
        _mx_w_qt(w, QT, ST, g, nb, cp, r, NP, KP, FP8_MAX, SPLIT)


@triton.jit
def _mx_w_q(w, aw, Q, S, g, rp, cp, kb, NP, KP, FP8_MAX: tl.constexpr):
    j4 = tl.arange(0, 4)
    e = _ue8m0_exp(tl.max(tl.max(tl.reshape(aw, (8, 16, 4, 32)), axis=3), axis=1), FP8_MAX)  # [8, 4]
    s4 = tl.broadcast_to(pow2_neg_fly(e)[:, None, :, None], (8, 16, 4, 32))
    q = (w * tl.reshape(s4, (128, 128))).to(Q.dtype.element_ty)
    tl.store(Q + g * NP * KP + rp[:, None].to(tl.int64) * KP + cp[None, :], q)
    eb = tl.reshape(tl.broadcast_to(((e + 127) & 0xFF)[:, None, :], (8, 16, 4)), (128, 4)).to(tl.uint8)
    tl.store(S + g * NP * (KP // 32) + rp[:, None].to(tl.int64) * (KP // 32) + kb * 4 + j4[None, :], eb)


@triton.jit
def _mx_w_qt(w, QT, ST, g, nb, cp, r, NP, KP, FP8_MAX: tl.constexpr, SPLIT: tl.constexpr):
    j4 = tl.arange(0, 4)
    # QT: rows k (16-groups) x cols n (32-groups)
    wt = tl.trans(w)
    awt = tl.abs(wt)
    et = _ue8m0_exp(tl.max(tl.max(tl.reshape(awt, (8, 16, 4, 32)), axis=3), axis=1), FP8_MAX)
    st4 = tl.broadcast_to(pow2_neg_fly(et)[:, None, :, None], (8, 16, 4, 32))
    qt = (wt * tl.reshape(st4, (128, 128))).to(QT.dtype.element_ty)
    NH = NP // SPLIT
    hb = (nb * 128) // NH
    cn0 = nb * 128 - hb * NH
    G = tl.num_programs(2)
    tl.store(QT + (hb * G + g) * KP * NH + cp[:, None].to(tl.int64) * NH + (cn0 + r)[None, :], qt)
    ebt = tl.reshape(tl.broadcast_to(((et + 127) & 0xFF)[:, None, :], (8, 16, 4)), (128, 4)).to(tl.uint8)
    tl.store(
        ST + (hb * G + g) * KP * (NH // 32) + cp[:, None].to(tl.int64) * (NH // 32) + cn0 // 32 + j4[None, :], ebt
    )


_MXW_WARPS = int(__import__("os").environ.get("PRIMUS_OSS_MOE_MXW_WARPS", "8"))


# PRIMUS_OSS_MOE_MXW_FAST (default 0): "1" runs both weight copies on mx_w_fast (4-D block tiles, fp8-only transpose),
# "t" only the transposed (dgrad) copy. Same bytes.
_MXW_FAST = __import__("os").environ.get("PRIMUS_OSS_MOE_MXW_FAST", "0")


def mx_w(w, q, s, qT, sT, N, K, NP, KP, split):
    """q / s or qT / sT may be None: that copy is not written (PRIMUS_MOE_FP8_NO_QT builds qT per backward)."""
    if _MXW_FAST in ("1", "t"):
        from primus_turbo.triton.quantization.mx_w_fast import mx_w_fast, supported

        if supported(N, K, NP, KP, split):
            if _MXW_FAST == "1":
                return mx_w_fast(w, q, s, qT, sT, N, K, NP, KP, split)
            if qT is not None:
                mx_w_fast(w, None, None, qT, sT, N, K, NP, KP, split)
                if q is None:
                    return
                qT = sT = None
    E = w.shape[0]
    half, halfp = (N // 2, NP // 2) if split == 2 else (N, NP)
    do_q, do_qt = q is not None, qT is not None
    q, s = (q, s) if do_q else (qT, sT)
    qT, sT = (qT, sT) if do_qt else (q, s)
    _mx_w_kernel[(NP // 128, KP // 128, E)](
        w, q, s, qT, sT, N, K, NP, KP, half, halfp, FP8_MAX=448.0, SPLIT=split, DO_Q=int(do_q), DO_QT=int(do_qt),
        num_warps=_MXW_WARPS,
    )
