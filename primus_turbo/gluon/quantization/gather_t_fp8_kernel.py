###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Gluon (gfx1250) gather + 128x1 re-quant + transpose of received FP8 rows: the "s" / "t" parts of
quantization_fp8blk_ep_kernel.gather_dual_fp8 (row scales S, the 128x1 copy QT [C, P] and its compact scales ST),
byte-identical to the Triton kernels.

Per [128 pool rows, 128 cols] tile (one program, 2 warps, no LDS for the data):
  * each lane loads 16 gathered rows x 16 columns (one 16-B load per row; 8 row-group lanes x 4 column-chunk lanes,
    2 warps x 64 columns), dequantizes them exactly (q * 2^e in fp32) and reduces the 128x1 amax over its registers
    and then over the 3 row-group lane bits;
  * the fp32 tile is re-laid out in registers (a layout with the same lane / warp bases and rows innermost), so
    v_cvt_scalef32_pk8 quantizes 8 rows of one column per instruction and each lane stores 16 consecutive pool rows
    of a column as one 16-B run (8 lanes = one 128-B QT run);
  * the compact ST bytes go to a pool-tile-major staging buffer [P / 128, C] (one 128-B run per program) that
    _st_transpose_kernel turns into ST [C, P / 128]; a byte per column straight into ST (scattered 1-B stores at a
    P / 128 stride) costs ~80-110 us per call at the MBS4 shape. S is stored from a one-row-per-thread layout.
Per element the math is the Triton kernels' (exact dequant, max |v|, ue8m0_exp_fly rule, one RNE rounding by the
scaled convert), so every written byte is equal (checked on real MBS4 pools and edge cases).
"""

import torch
import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna3 import buffer_load, buffer_store
from triton.experimental.gluon.language.amd.cdna5 import scaled_downcast


@gluon.jit
def _e_fly(amax, MAX_EXP: gl.constexpr):
    """quantization_fp8blk_utils.ue8m0_exp_fly"""
    bits = amax.to(gl.int32, bitcast=True)
    fld = (bits >> 23) & 0xFF
    e = fld - (127 + MAX_EXP) + ((bits & 0x7FFFFF) > 0x600000).to(gl.int32)
    e = gl.where(fld == 0xFF, 126, e)
    e = gl.where(amax > 0, e, 0)
    return gl.minimum(gl.maximum(e, -126), 126)


@gluon.jit
def _gather_t_kernel(
    XQ,
    XS,
    ROWMAP,
    S,
    QT,
    ST,
    STT,
    P,
    C,
    PREAL,
    XS_STRIDE,
    MAX_EXP: gl.constexpr,
    CT: gl.constexpr,
    SQ: gl.constexpr,
):
    """grid (P // 128, C // 128), 2 warps. S: E8M0 x4 words [P, C/128] (SQ & 2); QT [C, P] + scales (SQ & 4): CT 1
    compact bytes staged in STT [P/128, C], CT 0 x4 words [C, P/128] in ST."""
    LA: gl.constexpr = gl.DistributedLinearLayout(  # lane: 16 rows x 16 contiguous columns
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 16], [0, 32]],
        warp_bases=[[0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    LT: gl.constexpr = gl.DistributedLinearLayout(  # LA with the 16 rows innermost
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2], [0, 4], [0, 8]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 16], [0, 32]],
        warp_bases=[[0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [2], [0])
    pt = gl.program_id(0)
    pc = gl.program_id(1)
    if pt * 128 >= gl.load(PREAL):
        return
    p = pt * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LA))
    src = gl.load(ROWMAP + p)
    valid = src >= 0
    src = gl.where(valid, src, 0)
    cl = gl.arange(0, 128, layout=gl.SliceLayout(0, LA))
    r1 = gl.arange(0, 128, layout=L1)
    if SQ & 4:  # issue the gathered row loads first: the S part below runs under their latency
        qb = buffer_load(XQ, (src * C)[:, None] + (pc * 128 + cl)[None, :], mask=valid[:, None], other=0)
        er = gl.load(XS + src * XS_STRIDE + pc, mask=valid, other=127).to(gl.int32) - 127
    if SQ & 2:
        p1 = pt * 128 + r1
        s1 = gl.load(ROWMAP + p1)
        v1 = s1 >= 0
        er1 = gl.load(XS + gl.where(v1, s1, 0).to(gl.int64) * XS_STRIDE + pc, mask=v1, other=127).to(gl.int32) - 127
        gl.store(S.to(gl.pointer_type(gl.int32)) + p1.to(gl.int64) * (C // 128) + pc, ((er1 + 127) & 0xFF) * 0x01010101)
    if SQ & 4:
        f = ((er + 127) << 23).to(gl.float32, bitcast=True)
        v = qb.to(gl.float8e4nv, bitcast=True).to(gl.float32) * f[:, None]
        ec = _e_fly(gl.max(gl.abs(v), axis=0), MAX_EXP)
        ec1 = gl.convert_layout(ec, L1)
        c1 = pc * 128 + r1
        if CT:
            gl.store(STT + pt * C + c1, ((ec1 + 127) & 0xFF).to(gl.uint8))
        else:
            gl.store(ST.to(gl.pointer_type(gl.int32)) + c1.to(gl.int64) * (P // 128) + pt, ((ec1 + 127) & 0xFF) * 0x01010101)
        # v_cvt_scalef32_pk8 wants 8 register-consecutive elements of one scale: rows innermost first
        vT = gl.convert_layout(v, LT)
        ecT = gl.convert_layout(ec, gl.SliceLayout(0, LT))
        qc = scaled_downcast(vT, ((ecT + 127) & 0xFF).to(gl.uint8)[None, :], "e4m3", axis=0).to(gl.uint8, bitcast=True)
        pT = pt * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LT))
        cT = pc * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LT))
        buffer_store(qc, QT, cT[None, :] * P + pT[:, None])


@triton.jit
def _st_transpose_kernel(STT, ST, C, NPT, PREAL, BP: tl.constexpr, BC: tl.constexpr):
    """ST [C, NPT] <- STT [NPT, C] for the live pool tiles (< PREAL / 128)."""
    i = tl.program_id(0) * BP + tl.arange(0, BP)
    j = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (i < tl.load(PREAL) // 128)[:, None] & (j < C)[None, :]
    v = tl.load(STT + i[:, None] * C + j[None, :], mask=m)
    tl.store(ST + j[None, :].to(tl.int64) * NPT + i[:, None], v, mask=m)


def gather_t_fp8(xq, xs, P, rowmap, preal, s, qT, sT, compact_t, sq):
    """xq [N, C] fp8 e4m3, xs [N, C/128] uint8 (unit column stride), rowmap int32 [P], preal int32 [1]; writes s
    (sq & 2, x4 layout) and qT / sT (sq & 4) of the live pool tiles. Needs N * C < 2^31, C * P < 2^31."""
    N, C = xq.shape
    assert xq.dtype == torch.float8_e4m3fn and N * C < 2**31 and C * P < 2**31 and P % 128 == 0 and C % 128 == 0
    dummy = next(t for t in (s, qT, sT) if t is not None)
    stage = compact_t and sq & 4
    stt = torch.empty((P // 128, C), dtype=torch.uint8, device=xq.device) if stage else dummy
    _gather_t_kernel[(P // 128, C // 128)](
        xq.view(torch.uint8),
        xs,
        rowmap,
        s if s is not None else dummy,
        (qT if qT is not None else dummy).view(torch.uint8),
        sT if sT is not None else dummy,
        stt,
        P,
        C,
        preal,
        xs.stride(0),
        MAX_EXP=8,
        CT=int(compact_t),
        SQ=sq,
        num_warps=2,
    )
    if stage:
        _st_transpose_kernel[(triton.cdiv(P // 128, 64), triton.cdiv(C, 64))](
            stt, sT, C, P // 128, preal, BP=64, BC=64, num_warps=4
        )
