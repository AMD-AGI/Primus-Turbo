###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 dual quant for gfx1250 (Gluon cdna5): same outputs as triton/quantization/quant_mxfp4_dual_kernel.py
(packed e2m1 row copy + transposed copy, scales in the GEMM's packed layout, optional 16-point Hadamard per direction,
optional 32x32 2D blocks), on the structure of the MXFP8 dual quant (quant_mxfp8_dual_kernel._mx_dual_kernel):
persistent programs, TDM prefetch ring of 128x128 bf16 tiles, lane = half a row (row pass) / half a column (column
pass), so the 16-point Hadamard and the 32-block amax stay inside one lane's registers.
"""

import os

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import scaled_downcast, tdm

from primus_turbo.gluon.quantization.quant_mxfp8_dual_kernel import _store_word
from primus_turbo.gluon.quantization.quantization_fp8blk_dual_kernel import _dense_plan


@gluon.jit
def _bfly(x, S: gl.constexpr):
    R: gl.constexpr = x.shape[0]
    C: gl.constexpr = x.shape[1]
    y = gl.permute(gl.reshape(x, (R, C // (2 * S), 2, S)), (0, 1, 3, 2))
    lo, hi = gl.split(y)
    y = gl.join(lo + hi, lo - hi)
    return gl.reshape(gl.permute(y, (0, 1, 3, 2)), (R, C))


@gluon.jit
def _had16(x, NORM: gl.constexpr = True):
    x = _bfly(x, 8)
    x = _bfly(x, 4)
    x = _bfly(x, 2)
    x = _bfly(x, 1)
    if NORM:
        x = x * 0.25
    return x


@gluon.jit
def _e2m1(q):
    a = gl.abs(q)
    c = (
        (a > 0.25).to(gl.int32)
        + (a >= 0.75).to(gl.int32)
        + (a > 1.25).to(gl.int32)
        + (a >= 1.75).to(gl.int32)
        + (a > 2.5).to(gl.int32)
        + (a >= 3.5).to(gl.int32)
        + (a > 5.0).to(gl.int32)
    )
    return c | ((q < 0).to(gl.int32) << 3)


@gluon.jit
def _q4_rows(x, r_blk, k_blk, Q, E, KD, KD2, RHT: gl.constexpr, TWOD: gl.constexpr, HWCVT: gl.constexpr,
             STV: gl.constexpr = 1):
    """x [128, 128] (bf16, or fp32 when RHT), quantized along axis 1 (in-lane): rows r_blk*128.., K-dim columns
    k_blk*128.. of an operand with K-dim KD. Writes packed e2m1 Q[r, KD/2] and the packed scale words of E.
    With RHT the 1/4 Hadamard normalization is folded into the scale (exact: power of two)."""
    ST: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [8, 1], [1, 0])
    if RHT:
        x = _had16(x.to(gl.float32), False)
    x3 = gl.reshape(x, (128, 4, 32))
    amax = gl.max(gl.abs(x3), axis=2).to(gl.float32)  # [128, 4]
    if RHT:
        amax = amax * 0.25
    if TWOD:
        a3 = gl.reshape(amax, (4, 32, 4))
        bm = gl.expand_dims(gl.max(a3, axis=1), 1)
        amax = gl.convert_layout(gl.reshape(a3 * 0.0 + bm, (128, 4)), amax.type.layout)
    bits = amax.to(gl.int32, bitcast=True)
    e = ((bits + 0x200000) >> 23) - 129
    e = gl.minimum(gl.maximum(e, -127), 126)
    if HWCVT:
        # v_cvt_scalef32_pk8_fp4_{bf16,f32}: x / 2^e, RNE onto e2m1, packed (even element -> low nibble)
        if RHT:
            packed = scaled_downcast(x, (e + 129).to(gl.uint8), "e2m1", axis=1)
        else:
            packed = scaled_downcast(x, (e + 127).to(gl.uint8), "e2m1", axis=1)
        if STV == 1:
            packed = gl.convert_layout(packed, ST)
    else:
        inv = ((127 - e) << 23).to(gl.float32, bitcast=True)
        if RHT:
            inv = inv * 0.25
        code = _e2m1(x3.to(gl.float32) * gl.expand_dims(inv, 2))
        lo, hi = gl.split(gl.reshape(code, (128, 64, 2)))
        packed = gl.convert_layout((lo | (hi << 4)).to(gl.uint8), ST)
    PL: gl.constexpr = packed.type.layout
    r_s = r_blk * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, PL))
    c_s = k_blk * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, PL))
    gl.store(Q + r_s[:, None].to(gl.int64) * KD2 + c_s[None, :], packed)
    sh = gl.arange(0, 4, layout=gl.SliceLayout(0, e.type.layout)) * 8
    w = gl.sum(((e + 127) & 0xFF) << sh[None, :], axis=1)
    r = r_blk * 128 + gl.arange(0, 128, layout=w.type.layout)
    _store_word(E, r, k_blk, w, KD // 128)


@gluon.jit
def _mx4_tile(src, tm, tn, QR, ER, QT, ET, M, N, M2, N2, ROW: gl.constexpr, COL: gl.constexpr, ROW_RHT: gl.constexpr,
              COL_RHT: gl.constexpr, TWOD: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    LR: gl.constexpr = gl.DistributedLinearLayout(  # lane = half a row (64 contiguous columns)
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    LC: gl.constexpr = gl.DistributedLinearLayout(  # lane = half a column (64 contiguous rows)
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]],
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [64, 0]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    if ROW:
        _q4_rows(src.load(LR), tm, tn, QR, ER, N, N2, ROW_RHT, TWOD, HWCVT, STV)
    if COL:
        _q4_rows(gl.permute(src.load(LC), (1, 0)), tn, tm, QT, ET, M, M2, COL_RHT, TWOD, HWCVT, STV)


@gluon.jit
def _mx4_dual_kernel(X, QR, ER, QT, ET, M, N, M2, N2, stride_x, NSRC, ROW: gl.constexpr, COL: gl.constexpr,
                     ROW_RHT: gl.constexpr, COL_RHT: gl.constexpr, TWOD: gl.constexpr, NPROG: gl.constexpr,
                     NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    nbm = M // 128
    ntiles = nbm * (N // 128)
    bufs = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    # NSRC <= N source columns: TDM zero-fills the columns past NSRC (in-kernel K/N padding)
    xd = tdm.make_tensor_descriptor(base=X, shape=(M, NSRC), strides=(stride_x, 1), block_shape=(128, 128), layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    if NS == 1:
        for it in range(0, n_my):
            t = pid + it * NPROG
            tdm.async_load(xd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(0))
            tdm.async_wait(0)
            gl.barrier()
            _mx4_tile(bufs.index(0), t % nbm, t // nbm, QR, ER, QT, ET, M, N, M2, N2, ROW, COL, ROW_RHT, COL_RHT, TWOD, HWCVT, STV)
            gl.barrier()
    else:
        for s in gl.static_range(NS - 1):
            t = gl.minimum(pid + s * NPROG, ntiles - 1)
            tdm.async_load(xd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(s))
        for it in range(0, n_my):
            t = pid + it * NPROG
            tl_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait(NS - 2)
            gl.barrier()
            tdm.async_load(xd, [(tl_ % nbm) * 128, (tl_ // nbm) * 128], bufs.index((it + NS - 1) % NS))
            _mx4_tile(bufs.index(it % NS), t % nbm, t // nbm, QR, ER, QT, ET, M, N, M2, N2, ROW, COL, ROW_RHT, COL_RHT,
                      TWOD, HWCVT, STV)
            gl.barrier()
    tdm.async_wait(0)


_WPC = int(os.environ.get("PRIMUS_TURBO_MXFP4_QUANT_WPC", "4"))
_STV = int(os.environ.get("PRIMUS_TURBO_MXFP4_QUANT_STV", "1"))
_HWCVT = os.environ.get("PRIMUS_TURBO_MXFP4_QUANT_HWCVT", "1").strip().lower() not in ("0", "false")


def mxfp4_quant_dual_gluon(x, row=True, col=True, row_rht=False, col_rht=False, twod=False, ns=None, wpc=None,
                           nprog=None, hwcvt=None, stv=None, n_pad=None):
    """x bf16 [M, N] -> (qr [M, N/2] u8, er [M/128, N*4], qt [N, M/2] u8, et [N/128, M*4]). n_pad: quantize x
    zero-padded to n_pad columns (N = n_pad in the outputs) without materializing the padded copy."""
    assert x.dim() == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16
    assert (x.stride(0) * 2) % 16 == 0 and x.data_ptr() % 16 == 0
    M, NSRC = x.shape
    N = NSRC if n_pad is None else n_pad
    assert M % 128 == 0 and N % 128 == 0 and NSRC <= N, (M, NSRC, N)
    dev = x.device
    qr = torch.empty((M, N // 2), dtype=torch.uint8, device=dev) if row else None
    er = torch.empty((M // 128, N // 32 * 128), dtype=torch.uint8, device=dev) if row else None
    qt = torch.empty((N, M // 2), dtype=torch.uint8, device=dev) if col else None
    et = torch.empty((N // 128, M // 32 * 128), dtype=torch.uint8, device=dev) if col else None
    ns, nprog = _dense_plan((M // 128) * (N // 128), dev, ns, _WPC if wpc is None else wpc, nprog)
    dq = qr if row else qt
    de = er if row else et
    _mx4_dual_kernel[(nprog,)](
        x, qr if row else dq, er if row else de, qt if col else dq, et if col else de, M, N, M // 2, N // 2, x.stride(0), NSRC,
        ROW=bool(row), COL=bool(col), ROW_RHT=bool(row_rht), COL_RHT=bool(col_rht), TWOD=bool(twod), NPROG=nprog,
        NS=ns, HWCVT=_HWCVT if hwcvt is None else bool(hwcvt),
        STV=_STV if stv is None else int(stv), num_warps=8)
    return qr, er, qt, et


@gluon.jit
def _mx4_dual_gather_kernel(X, ROWMAP, QR, ER, QT, ET, T, M, N, M2, N2, stride_x, NSRC, ROW: gl.constexpr,
                            COL: gl.constexpr, ROW_RHT: gl.constexpr, COL_RHT: gl.constexpr, TWOD: gl.constexpr,
                            NPROG: gl.constexpr, NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    """_mx4_dual_kernel over the gathered rows X[ROWMAP[p]] (p < M; negative = zero row, read from the out-of-bounds
    row T) zero-padded from NSRC to N columns, both by TDM gather zero fill (the MoE dispatch gather + pad + quant)."""
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    IL2: gl.constexpr = gl.BlockedLayout([16, 1], [1, 32], [8, 1], [1, 0])
    IL: gl.constexpr = gl.SliceLayout(1, IL2)  # every lane of a warp holds the warp's row ids (TDM gather)
    ZL: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    pid = gl.program_id(0)
    nbm = M // 128
    ntiles = nbm * (N // 128)
    bufs = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    xd = tdm.make_tensor_descriptor(base=X, shape=(T, NSRC), strides=(stride_x, 1), block_shape=(128, 128),
                                    layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        t = gl.minimum(pid + s * NPROG, ntiles - 1)
        r = gl.load(ROWMAP + (t % nbm) * 128 + gl.arange(0, 128, layout=IL))
        r = gl.where(r >= 0, r, T)
        tdm.async_gather(tdm.update_tensor_descriptor(xd, add_offsets=[0, (t // nbm) * 128]), r, bufs.index(s))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tl_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
        rn = gl.load(ROWMAP + (tl_ % nbm) * 128 + gl.arange(0, 128, layout=IL))
        rn = gl.where(rn >= 0, rn, T)
        tdm.async_wait(NS - 2)
        gl.barrier()
        tdm.async_gather(tdm.update_tensor_descriptor(xd, add_offsets=[0, (tl_ // nbm) * 128]), rn,
                         bufs.index((it + NS - 1) % NS))
        c0 = (t // nbm) * 128
        if c0 + 128 > NSRC:  # TDM gather does not zero-fill the columns past NSRC: clear them in the tile
            cur = bufs.index(it % NS)
            v = cur.load(ZL)
            cc = c0 + gl.arange(0, 128, layout=gl.SliceLayout(0, ZL))
            v = gl.where((cc < NSRC)[None, :], v, gl.zeros_like(v))
            gl.barrier()
            cur.store(v)
            gl.barrier()
        _mx4_tile(bufs.index(it % NS), t % nbm, t // nbm, QR, ER, QT, ET, M, N, M2, N2, ROW, COL, ROW_RHT, COL_RHT,
                  TWOD, HWCVT, STV)
        gl.barrier()
    tdm.async_wait(0)


def mxfp4_quant_dual_gather_gluon(x, rowmap, P, n_pad=None, row_rht=False, col_rht=False, twod=False, ns=None,
                                  wpc=None):
    """q = mxfp4_quant_dual_gluon(x[rowmap] zero-padded to [P, n_pad]) without materializing the gathered copy.
    x bf16 [T, H] contiguous, rowmap int32 [>= P] (negative = zero row)."""
    assert x.dim() == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16 and rowmap.dtype == torch.int32
    assert (x.stride(0) * 2) % 16 == 0 and x.data_ptr() % 16 == 0
    T, NSRC = x.shape
    M, N = P, (NSRC if n_pad is None else n_pad)
    assert M % 128 == 0 and N % 128 == 0 and NSRC <= N and rowmap.numel() >= M, (M, NSRC, N)
    dev = x.device
    qr = torch.empty((M, N // 2), dtype=torch.uint8, device=dev)
    er = torch.empty((M // 128, N // 32 * 128), dtype=torch.uint8, device=dev)
    qt = torch.empty((N, M // 2), dtype=torch.uint8, device=dev)
    et = torch.empty((N // 128, M // 32 * 128), dtype=torch.uint8, device=dev)
    ns, nprog = _dense_plan((M // 128) * (N // 128), dev, ns, _WPC if wpc is None else wpc, None)
    ns = max(ns, 2)
    _mx4_dual_gather_kernel[(nprog,)](
        x, rowmap, qr, er, qt, et, T, M, N, M // 2, N // 2, x.stride(0), NSRC, ROW=True, COL=True,
        ROW_RHT=bool(row_rht), COL_RHT=bool(col_rht), TWOD=bool(twod), NPROG=nprog, NS=ns, HWCVT=_HWCVT, STV=_STV,
        num_warps=8)
    return qr, er, qt, et


@gluon.jit
def _mx4_dual_seg_kernel(X, QR, ER, QT, ET, M, N, M2, N2, stride_x, NSRC, HALF, HALFP, ROW: gl.constexpr,
                         COL: gl.constexpr, ROW_RHT: gl.constexpr, COL_RHT: gl.constexpr, TWOD: gl.constexpr,
                         NPROG: gl.constexpr, NS: gl.constexpr, HWCVT: gl.constexpr, STV: gl.constexpr):
    """_mx4_dual_kernel over a row-segmented source: output row p = s * HALFP + j is source row s * HALF + j for
    j < HALF, else zero (the padded expert weights: w [E, N, K] -> [E, NP, KP], gate / up halves padded separately).
    Plain TDM tile loads of the segment (rows past HALF / columns past NSRC are zero-filled by the descriptor bounds)
    instead of the TDM gather of mxfp4_quant_dual_gather_gluon (same outputs)."""
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    nbm = M // 128
    ntiles = nbm * (N // 128)
    bufs = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        t = gl.minimum(pid + s * NPROG, ntiles - 1)
        r0 = (t % nbm) * 128
        sg = r0 // HALFP
        xd = tdm.make_tensor_descriptor(base=X + (sg * HALF).to(gl.int64) * stride_x, shape=(HALF, NSRC),
                                        strides=(stride_x, 1), block_shape=(128, 128), layout=SH)
        tdm.async_load(xd, [r0 - sg * HALFP, (t // nbm) * 128], bufs.index(s))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tl_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
        tdm.async_wait(NS - 2)
        gl.barrier()
        r0 = (tl_ % nbm) * 128
        sg = r0 // HALFP
        xd = tdm.make_tensor_descriptor(base=X + (sg * HALF).to(gl.int64) * stride_x, shape=(HALF, NSRC),
                                        strides=(stride_x, 1), block_shape=(128, 128), layout=SH)
        tdm.async_load(xd, [r0 - sg * HALFP, (tl_ // nbm) * 128], bufs.index((it + NS - 1) % NS))
        _mx4_tile(bufs.index(it % NS), t % nbm, t // nbm, QR, ER, QT, ET, M, N, M2, N2, ROW, COL, ROW_RHT, COL_RHT,
                  TWOD, HWCVT, STV)
        gl.barrier()
    tdm.async_wait(0)


def mxfp4_quant_dual_seg_gluon(x, half, halfp, P, n_pad=None, row_rht=False, col_rht=False, twod=False, ns=None,
                               wpc=None):
    """q = mxfp4_quant_dual_gluon(xp) of the row-segmented zero padding xp [P, n_pad] of x [S * half, K]:
    xp[s * halfp + j] = x[s * half + j] (j < half), zero rows / columns elsewhere. Same outputs as
    mxfp4_quant_dual_gather_gluon with the equivalent rowmap."""
    assert x.dim() == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16
    assert (x.stride(0) * 2) % 16 == 0 and x.data_ptr() % 16 == 0
    R, NSRC = x.shape
    M, N = P, (NSRC if n_pad is None else n_pad)
    assert M % 128 == 0 and N % 128 == 0 and halfp % 128 == 0 and NSRC <= N and half <= halfp
    assert P % halfp == 0 and R == (P // halfp) * half, (R, P, half, halfp)
    dev = x.device
    qr = torch.empty((M, N // 2), dtype=torch.uint8, device=dev)
    er = torch.empty((M // 128, N // 32 * 128), dtype=torch.uint8, device=dev)
    qt = torch.empty((N, M // 2), dtype=torch.uint8, device=dev)
    et = torch.empty((N // 128, M // 32 * 128), dtype=torch.uint8, device=dev)
    ns, nprog = _dense_plan((M // 128) * (N // 128), dev, ns, _WPC if wpc is None else wpc, None)
    ns = max(ns, 2)
    _mx4_dual_seg_kernel[(nprog,)](
        x, qr, er, qt, et, M, N, M // 2, N // 2, x.stride(0), NSRC, half, halfp, ROW=True, COL=True,
        ROW_RHT=bool(row_rht), COL_RHT=bool(col_rht), TWOD=bool(twod), NPROG=nprog, NS=ns, HWCVT=_HWCVT, STV=_STV,
        num_warps=8)
    return qr, er, qt, et
