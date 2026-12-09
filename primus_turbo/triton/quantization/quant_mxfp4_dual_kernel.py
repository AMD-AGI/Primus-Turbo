###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 (OCP MX: 1x32 blocks, E8M0 scales, E2M1 data) dual quant for the gfx1250 MXFP4 GEMM (gemm_mxfp4_kernel).

One pass over a bf16 x[M, N] (M % 128 == N % 128 == 0) writes
  * qr [M, N/2] packed e2m1 with one E8M0 scale per 1x32 block along N (row copy: fwd A / dgrad A / fwd B),
  * qt [N, M/2] packed e2m1 with one E8M0 scale per 1x32 block along M (transposed copy: wgrad operands / dgrad B),
both scale planes directly in the packed layout the GEMM consumes (= upstream mxfp_gemm_cdna5.pack_scale):
    packed[r // 128, (k32 // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k32 % 4]
Two e2m1 per byte, low nibble = even element (triton.tools.mxfp.MXFP4Tensor.to_packed_tensor).

Recipe options (the MI355X MLPerf MXFP4 recipe, Turbo gemm_fp4 FP4GemmMXFunction):
  * ROW_RHT / COL_RHT: 16-point Hadamard (Sylvester order, 1/4 normalized; the same transform as Turbo's HIP
    rht16_inplace) along the quantized axis before quantization. Used on the wgrad operands (both along tokens), so
    it cancels in the product (H^T H = I).
  * TWOD: one scale per 32x32 block (weights), so the transposed copy is exactly the transpose of the row copy.
Scale: smallest power of two with amax / 2^e <= 6 (E2M1 max), i.e. floor(log2 amax) - 2, +1 when the mantissa of amax
is >= 1.5 (no saturation); values round to nearest even on the E2M1 grid.
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _bfly(x, R: tl.constexpr, C: tl.constexpr, S: tl.constexpr):
    y = tl.reshape(x, (R, C // (2 * S), 2, S))
    y = tl.permute(y, (0, 1, 3, 2))
    lo, hi = tl.split(y)
    y = tl.join(lo + hi, lo - hi)
    y = tl.permute(y, (0, 1, 3, 2))
    return tl.reshape(y, (R, C))


@triton.jit
def _had16(x, R: tl.constexpr, C: tl.constexpr):
    x = _bfly(x, R, C, 8)
    x = _bfly(x, R, C, 4)
    x = _bfly(x, R, C, 2)
    x = _bfly(x, R, C, 1)
    return x * 0.25


@triton.jit
def _e2m1(q):
    a = tl.abs(q)
    c = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    return c | ((q < 0).to(tl.int32) << 3)


@triton.jit
def _quant_rows(x, Q, E, r0, c0, KD, R: tl.constexpr, C: tl.constexpr, RHT: tl.constexpr, TWOD: tl.constexpr):
    """x fp32 [R, C] = rows r0.., cols c0.. of an operand with K-dim KD (quantized along C). Stores packed codes
    Q[r, c/2] (row stride KD/2) and packed E8M0 scales E."""
    if RHT:
        x = _had16(x, R, C)
    xb = tl.reshape(x, (R, C // 32, 32))
    amax = tl.max(tl.abs(xb), axis=2)  # [R, C/32]
    if TWOD:
        bm = tl.max(tl.reshape(amax, (R // 32, 32, C // 32)), axis=1)
        amax = tl.reshape(tl.broadcast_to(bm[:, None, :], (R // 32, 32, C // 32)), (R, C // 32))
    bits = amax.to(tl.int32, bitcast=True)
    e = ((bits + 0x200000) >> 23) - 129
    e = tl.minimum(tl.maximum(e, -127), 126)
    inv = ((127 - e) << 23).to(tl.float32, bitcast=True)
    code = _e2m1(xb * inv[:, :, None])
    lo, hi = tl.split(tl.reshape(code, (R, C // 2, 2)))
    packed = (lo | (hi << 4)).to(tl.uint8)
    rr = r0 + tl.arange(0, R)
    cc = c0 // 2 + tl.arange(0, C // 2)
    tl.store(Q + rr[:, None].to(tl.int64) * (KD // 2) + cc[None, :], packed)
    k32 = c0 // 32 + tl.arange(0, C // 32)
    off = (
        (rr[:, None] // 128).to(tl.int64) * (KD // 32 * 128)
        + (k32[None, :] // 4) * 512
        + (rr[:, None] % 32) * 16
        + ((rr[:, None] % 128) // 32) * 4
        + k32[None, :] % 4
    )
    tl.store(E + off, (e + 127).to(tl.uint8))


@triton.jit
def _mxfp4_dual_kernel(X, QR, ER, QT, ET, M, N, stride_x, BM: tl.constexpr, BN: tl.constexpr, ROW: tl.constexpr,
                       COL: tl.constexpr, ROW_RHT: tl.constexpr, COL_RHT: tl.constexpr, TWOD: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    m0 = pid_m * BM
    n0 = pid_n * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    x = tl.load(X + rm[:, None].to(tl.int64) * stride_x + rn[None, :]).to(tl.float32)
    if ROW:
        _quant_rows(x, QR, ER, m0, n0, N, BM, BN, ROW_RHT, TWOD)
    if COL:
        _quant_rows(tl.trans(x), QT, ET, n0, m0, M, BN, BM, COL_RHT, TWOD)


def packed_scale_buf(R, K, dev):
    return torch.empty((R // 128, K // 32 * 128), dtype=torch.uint8, device=dev)


_GLUON = None


def _gluon_impl():
    """The Gluon kernel (quant_mxfp4_dual_gluon) when the Gluon gate is open; PRIMUS_TURBO_MXFP4_QUANT_GLUON=0 forces
    the Triton kernel below."""
    global _GLUON
    if _GLUON is None:
        _GLUON = False
        if os.environ.get("PRIMUS_TURBO_MXFP4_QUANT_GLUON", "1").strip().lower() not in ("0", "false"):
            try:
                from primus_turbo.gluon.gate import gluon_ok

                if gluon_ok():
                    from primus_turbo.gluon.quantization.quant_mxfp4_dual_gluon import (
                        mxfp4_quant_dual_gluon,
                    )

                    _GLUON = mxfp4_quant_dual_gluon
            except Exception:
                _GLUON = False
    return _GLUON


def mxfp4_quant_dual(x, row=True, col=True, row_rht=False, col_rht=False, twod=False, bm=128, bn=128, num_warps=8,
                     impl=None, n_pad=None):
    """x bf16 [M, N] -> (qr [M, N/2] u8, er [M/128, N*4], qt [N, M/2] u8, et [N/128, M*4]); a disabled direction
    returns (None, None). impl: None (Gluon when available), "gluon" or "triton"."""
    g = _gluon_impl() if impl in (None, "gluon") else False
    if g and x.dtype == torch.bfloat16 and x.data_ptr() % 16 == 0 and (x.stride(0) * 2) % 16 == 0:
        return g(x, row=row, col=col, row_rht=row_rht, col_rht=col_rht, twod=twod, n_pad=n_pad)
    assert impl != "gluon", "Gluon MXFP4 quant unavailable"
    if n_pad is not None and n_pad != x.shape[1]:
        x = torch.nn.functional.pad(x, (0, n_pad - x.shape[1]))
    assert x.dim() == 2 and x.stride(1) == 1
    M, N = x.shape
    assert M % 128 == 0 and N % 128 == 0, (M, N)
    dev = x.device
    qr = torch.empty((M, N // 2), dtype=torch.uint8, device=dev) if row else None
    er = packed_scale_buf(M, N, dev) if row else None
    qt = torch.empty((N, M // 2), dtype=torch.uint8, device=dev) if col else None
    et = packed_scale_buf(N, M, dev) if col else None
    dq = qr if row else qt
    de = er if row else et
    _mxfp4_dual_kernel[(N // bn, M // bm)](
        x, dq if qr is None else qr, de if er is None else er, dq if qt is None else qt, de if et is None else et,
        M, N, x.stride(0), BM=bm, BN=bn, ROW=bool(row), COL=bool(col), ROW_RHT=bool(row_rht),
        COL_RHT=bool(col_rht), TWOD=bool(twod), num_warps=num_warps)
    return qr, er, qt, et


_E2M1_LUT = None


def unpack_scales(packed, R, K):
    """packed [R/128, K*4] -> E8M0 bytes [R, K/32]."""
    x = packed.view(R // 128, K // 128, 32, 4, 4)  # (cm, ck, j, i, s)
    return x.permute(0, 3, 2, 1, 4).reshape(R, K // 32)


def dequant(q, packed, R, K):
    """Reference: packed e2m1 q [R, K/2] + packed scales -> fp32 [R, K]."""
    global _E2M1_LUT
    if _E2M1_LUT is None or _E2M1_LUT.device != q.device:
        v = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=q.device)
        _E2M1_LUT = torch.cat([v, -v])
    q = q.view(torch.uint8)
    codes = torch.stack([q & 15, q >> 4], dim=-1).reshape(R, K).long()
    vals = _E2M1_LUT[codes]
    e = unpack_scales(packed, R, K).to(torch.float32) - 127.0
    return vals * torch.exp2(e).repeat_interleave(32, dim=1)
