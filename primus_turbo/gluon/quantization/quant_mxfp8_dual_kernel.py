###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 (OCP MX: 1x32 blocks, E8M0 power-of-two scales, E4M3 data) dual quant for gfx1250 (Gluon cdna5).

One pass over a bf16 x[M, N] (M % 128 == N % 128 == 0) writes
  * qr [M, N] fp8 with one E8M0 scale per 1x32 block along N (row copy: fwd A operand / dgrad A operand),
  * qt [N, M] fp8 with one E8M0 scale per 1x32 block along M (token-major transposed copy: wgrad operands),
and both scale planes directly in the dsv4up packed layout (= upstream mxfp_gemm_cdna5.pack_scale):
    packed[r // 128, (k32 // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k32 % 4]
so the dsv4up Gluon GEMM (which issues wmma_scaled with block-32 E8M0 scales) consumes them as true MX scales.
The same kernel quantizes weights W[N, K] into W (1x32 along K, fwd B operand) and W^T (1x32 along N, dgrad B).

Exponent rule (default): OCP MX scaling without an amax floor: per 32-block, the smallest power of two with
amax / 2^e <= FP8_MAX (no saturation), e clamped to the E8M0 range, an all-zero block gets e = 0; q = x * 2^-e with one
RNE rounding. PRIMUS_TURBO_MXQ_AMAX_FLOOR=1e-4 selects the previous rule instead (G90,
quantization_fp8blk_utils.ue8m0_exp_g90: the same with the block amax floored at 1e-4, i.e. the scale never goes below
2^-22 and small blocks, e.g. backward gradients, are flushed to E4M3 subnormals or zero).

Structure = the quant2 dense core (quantization_fp8blk_dual_kernel._q2_dense_kernel): persistent programs, TDM
prefetch ring, lane = half a row (row pass) / half a column (column pass), each lane's 64 values cover two whole
32-blocks, so the block amax needs no cross-lane reduction; the four E8M0 bytes of one row and 128-chunk form one
int32 store.
"""

import os

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon import tdm_cwsr as _tdm_cwsr  # noqa: F401  (CWSR-safe TDM issue hook)

from primus_turbo.gluon.quantization.quantization_fp8blk_dual_kernel import (
    _dense_plan,
    _e_g90,
    _p2neg_g90,
)
from primus_turbo.triton.quantization.quantization_fp8blk_utils import fp8_max_exp


@gluon.jit
def _e_mx(amax, MAX_EXP: gl.constexpr, FLOOR: gl.constexpr):
    """Block exponent e (scale 2^e, E8M0 byte e + 127) of the MX quantization.
    FLOOR=0 (default): OCP MX exponent rule without the amax floor: the smallest power of two with
    amax / 2^e <= FP8_MAX, e clamped to the E8M0 range (>= -127); an all-zero block gets e = 0; inf amax -> 128 as in
    _e_g90.
    FLOOR=1 (opt-in, PRIMUS_TURBO_MXQ_AMAX_FLOOR=1e-4): _e_g90, the previous rule with the 1e-4 block-amax floor."""
    if FLOOR:
        e = _e_g90(amax, MAX_EXP)
    else:
        bits = amax.to(gl.int32, bitcast=True)
        fld = (bits >> 23) & 0xFF
        e = fld - (127 + MAX_EXP) + ((bits & 0x7FFFFF) > 0x600000).to(gl.int32)
        e = gl.where(amax == 0, 0, gl.maximum(e, -127))
        e = gl.where(fld == 0xFF, 128, e)
    return e


@gluon.jit
def _nb_hash_bit(idx, k):
    """Sign scheme (ops/scheme2.py _hash_bit): counter-hash bit (int32 0/1) of index idx under key k (int32 bits)."""
    x = idx.to(gl.uint32) + k.to(gl.uint32, bitcast=True)
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = (x >> 16) ^ x
    return (x & 1).to(gl.int32)


@gluon.jit
def _sr_fmix(x):
    """murmur3 fmix32 of a uint32 tensor."""
    x = x ^ (x >> 16)
    x = x * 0x85EBCA6B
    x = x ^ (x >> 13)
    x = x * 0xC2B2AE35
    x = x ^ (x >> 16)
    return x


@gluon.jit
def _sr_bits(mi, ni, k):
    """PRIMUS_TURBO_MXQ_SR dither bits (uint32 [128, 128]) of the elements (mi[:, None], ni[None, :]) of x under key k
    (int32 bits): fmix32(fmix32(m ^ k) ^ n). Reference: ops/mxq_knobs.sr_bits_ref."""
    rh = _sr_fmix(mi.to(gl.uint32) ^ k.to(gl.uint32, bitcast=True))
    return _sr_fmix(rh[:, None] ^ ni.to(gl.uint32)[None, :])


@gluon.jit
def _sr_e4m3(q, h):
    """Stochastic rounding of the scaled block values q (fp32, |q| <= FP8_MAX) onto the E4M3 grid with the uint32 bits
    h: E[result] = q. Normal range: a uniform 20-bit dither added to the 20 fp32 mantissa bits below the E4M3 mantissa,
    then truncated (a carry into the exponent lands on the next binade's first value); below 2^-6 (subnormal spacing
    2^-9): floor(|q| * 2^9 + u) * 2^-9. 0 stays 0. The result is exact in E4M3, so the cast after it does not round.
    Reference: ops/mxq_knobs.sr_round_ref."""
    a = gl.abs(q)
    r = (h >> 12).to(gl.int32)
    nrm = ((a.to(gl.int32, bitcast=True) + r) & 0x7FF00000).to(gl.float32, bitcast=True)
    sub = (a * 512.0 + r.to(gl.float32) * 9.5367431640625e-07).to(gl.int32).to(gl.float32) * 0.001953125
    ar = gl.where(a < 0.015625, sub, nrm)
    return gl.where(q < 0, -ar, ar)


@gluon.jit
def _store_word(S, r, kb, w, KB):
    """packed int32 word of row r, 128-chunk kb (4 E8M0 bytes, byte s = 32-block 4*kb + s)."""
    r64 = r.to(gl.int64)
    off = (r64 >> 7) * (KB * 128) + kb * 128 + (r64 & 31) * 4 + ((r64 >> 5) & 3)
    gl.store(S.to(gl.pointer_type(gl.int32)) + off, w)


@gluon.jit
def _mx_tile(src, tm, tn, QR, ER, QT, ET, M, N, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr,
             ROW: gl.constexpr, COL: gl.constexpr, CLAMP: gl.constexpr = True, kr=0, kt=0, RS: gl.constexpr = 0,
             TS: gl.constexpr = 0, FLOOR: gl.constexpr = 0, SR: gl.constexpr = 0, ksr_r=0, ksr_t=0):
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
    LSR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [4, 0], [8, 0]],
        lane_bases=[[0, 16], [0, 32], [0, 64], [1, 0], [2, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    LSC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 1], [0, 2]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    if ROW:
        x = gl.reshape(src.load(LR).to(gl.float32), (128, 4, 32))
        e = _e_mx(gl.max(gl.abs(x), axis=2), MAX_EXP, FLOOR)  # [128, 4]
        if RS != 0:  # sign scheme: sign of row m = hash(m) ^ sigma(n // 128) (= tn & 1) folded into the block scale (exact:
            # x * -2^-e == -(x * 2^-e), clamp / RNE symmetric -> the fp8 bytes of the unsigned path with bit 7 flipped)
            mr = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, e.type.layout))
            if RS & 1:
                fr = _nb_hash_bit(mr, kr)
            else:
                fr = mr * 0
            if RS & 2:
                fr = fr ^ (tn & 1)
            sc = (_p2neg_g90(e).to(gl.int32, bitcast=True) ^ gl.expand_dims(fr << 31, 1)).to(gl.float32, bitcast=True)
        else:
            sc = _p2neg_g90(e)
        q = x * gl.expand_dims(sc, 2)
        if CLAMP:
            q = gl.clamp(q, -FP8_MAX, FP8_MAX)
        q = gl.reshape(q, (128, 128))
        if SR:  # PRIMUS_TURBO_MXQ_SR: stochastic rounding, dither keyed by the element (m, n) of x
            mi = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, q.type.layout))
            ni = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, q.type.layout))
            q = _sr_e4m3(q, _sr_bits(mi, ni, ksr_r))
        # regroup in-warp to 16 B x 8 lanes per row (storing the 64 B per lane of LR directly runs at ~5 TB/s)
        q = gl.convert_layout(q.to(QR.dtype.element_ty), LSR)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSR))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSR))
        gl.store(QR + m_s[:, None].to(gl.int64) * N + n_s[None, :], q)
        sh = gl.arange(0, 4, layout=gl.SliceLayout(0, e.type.layout)) * 8
        w = gl.sum(((e + 127) & 0xFF) << sh[None, :], axis=1)
        r = tm * 128 + gl.arange(0, 128, layout=w.type.layout)
        _store_word(ER, r, tn, w, N // 128)
    if COL:
        x = gl.reshape(src.load(LC).to(gl.float32), (4, 32, 128))
        e = _e_mx(gl.max(gl.abs(x), axis=1), MAX_EXP, FLOOR)  # [4, 128]
        if TS != 0:  # sign scheme: sign of qt row n = hash(n) ^ sigma(m // 128) (= tm & 1), folded into the block scale
            mc = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, e.type.layout))
            if TS & 1:
                ft = _nb_hash_bit(mc, kt)
            else:
                ft = mc * 0
            if TS & 2:
                ft = ft ^ (tm & 1)
            sc = (_p2neg_g90(e).to(gl.int32, bitcast=True) ^ gl.expand_dims(ft << 31, 0)).to(gl.float32, bitcast=True)
        else:
            sc = _p2neg_g90(e)
        q = x * gl.expand_dims(sc, 1)
        if CLAMP:
            q = gl.clamp(q, -FP8_MAX, FP8_MAX)
        q = gl.reshape(q, (128, 128))
        if SR:  # rows of this [128, 128] tile are m (tokens), columns n: the same element coordinates as the row pass
            mi = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, q.type.layout))
            ni = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, q.type.layout))
            q = _sr_e4m3(q, _sr_bits(mi, ni, ksr_t))
        q = gl.convert_layout(q.to(QT.dtype.element_ty), LSC)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSC))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSC))
        gl.store(QT + n_s[None, :].to(gl.int64) * M + m_s[:, None], q)
        sh = gl.arange(0, 4, layout=gl.SliceLayout(1, e.type.layout)) * 8
        w = gl.sum(((e + 127) & 0xFF) << sh[:, None], axis=0)
        r = tn * 128 + gl.arange(0, 128, layout=w.type.layout)
        _store_word(ET, r, tm, w, M // 128)


@gluon.jit(do_not_specialize=["kr", "kt", "ksr_r", "ksr_t"])
def _mx_dual_kernel(X, QR, ER, QT, ET, M, N, MV, NV, stride_x, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr,
                    ROW: gl.constexpr, COL: gl.constexpr, NPROG: gl.constexpr, NS: gl.constexpr,
                    CLAMP: gl.constexpr = True, kr=0, kt=0, RS: gl.constexpr = 0, TS: gl.constexpr = 0,
                    FLOOR: gl.constexpr = 0, SR: gl.constexpr = 0, ksr_r=0, ksr_t=0):
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    nbm = M // 128
    ntiles = nbm * (N // 128)
    bufs = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    xd = tdm.make_tensor_descriptor(base=X, shape=(MV, NV), strides=(stride_x, 1), block_shape=(128, 128), layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    if NS == 1:
        for it in range(0, n_my):
            t = pid + it * NPROG
            tdm.async_load(xd, [(t % nbm) * 128, (t // nbm) * 128], bufs.index(0))
            tdm.async_wait(0)
            gl.barrier()
            _mx_tile(bufs.index(0), t % nbm, t // nbm, QR, ER, QT, ET, M, N, FP8_MAX, MAX_EXP, ROW, COL, CLAMP, kr, kt, RS, TS, FLOOR,
                     SR, ksr_r, ksr_t)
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
            _mx_tile(bufs.index(it % NS), t % nbm, t // nbm, QR, ER, QT, ET, M, N, FP8_MAX, MAX_EXP, ROW, COL, CLAMP, kr, kt, RS, TS, FLOOR,
                     SR, ksr_r, ksr_t)
            gl.barrier()
    tdm.async_wait(0)


def packed_scale_buf(R, K, dev):
    """dsv4up packed MX scale plane of an [R, K] operand (R % 128 == K % 128 == 0)."""
    return torch.empty((R // 128, K // 32 * 128), dtype=torch.uint8, device=dev)


# The exponent rule already bounds |x| * 2^-e by FP8_MAX (finite x), so the clamp only matters for non-finite input;
# it is off by default (+3-4% quant bandwidth: 128 v_med3 per lane and tile less); PRIMUS_TURBO_MXQ_CLAMP=1 keeps it.
_CLAMP = os.environ.get("PRIMUS_TURBO_MXQ_CLAMP", "0").strip().lower() in ("1", "true")
_NS = int(os.environ.get("PRIMUS_TURBO_MXQ_NS", "0")) or None
_WPC = int(os.environ.get("PRIMUS_TURBO_MXQ_WPC", "3"))
# PRIMUS_TURBO_MXQ_AMAX_FLOOR: MX exponent rule. Unset or "0" (default): OCP MX rule without an amax floor; "1e-4":
# the previous rule with the 1e-4 block-amax floor (opt-in, bit-identical to the old default). See _e_mx. Read at
# import. _FLOOR (0 = OCP rule, 1 = 1e-4 floor) is the module's record of the active rule; callers may check it.
_FLOOR_ENV = os.environ.get("PRIMUS_TURBO_MXQ_AMAX_FLOOR", "").strip().lower()
if _FLOOR_ENV not in ("", "1e-4", "0"):
    raise ValueError(f"PRIMUS_TURBO_MXQ_AMAX_FLOOR={_FLOOR_ENV!r}: supported values are unset, 0 or 1e-4")
_FLOOR = 1 if _FLOOR_ENV == "1e-4" else 0


from primus_turbo import triton_fast_launch as _FL

_FL_Q = []
_FL_QSR = []


def mx_quant_dual(x, dtype=torch.float8_e4m3fn, row=True, col=True, ns=None, wpc=None, nprog=None, clamp=None,
                  pad_to=None, nb=None, sr=None):
    """x bf16 [M, N] -> (qr [M, N], er packed [M/128, N*4], qt [N, M], et packed [N/128, M*4]); a disabled
    direction returns (None, None). sr=(row key, column key) int32 (ops/mxq_knobs.sr_keys): stochastic rounding of the
    E4M3 cast (PRIMUS_TURBO_MXQ_SR); None (default): round to nearest."""
    assert x.dim() == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16
    assert (x.stride(0) * 2) % 16 == 0 and x.data_ptr() % 16 == 0
    MV, NV = x.shape
    # pad_to=(Mp, Np): quantize x as if zero-padded; the TDM descriptor keeps the real shape (OOB reads are 0)
    M, N = pad_to if pad_to is not None else x.shape
    assert M % 128 == 0 and N % 128 == 0 and M >= MV and N >= NV
    dev = x.device
    qr = torch.empty((M, N), dtype=dtype, device=dev) if row else None
    er = packed_scale_buf(M, N, dev) if row else None
    qt = torch.empty((N, M), dtype=dtype, device=dev) if col else None
    et = packed_scale_buf(N, M, dev) if col else None
    ns, nprog = _dense_plan((M // 128) * (N // 128), dev, ns or _NS, wpc or _WPC, nprog)
    fmax = float(torch.finfo(dtype).max)
    dummy_q = qr if row else qt
    dummy_e = er if row else et
    if _FL.ENABLED:
        kwq = dict(FP8_MAX=fmax, MAX_EXP=fp8_max_exp(fmax), ROW=bool(row), COL=bool(col), NPROG=nprog, NS=ns,
                   CLAMP=_CLAMP if clamp is None else bool(clamp), FLOOR=_FLOOR, num_warps=8)
        skey = tuple(kwq.values())
        if nb:
            kwq.update(kr=nb["kr"], kt=nb["kt"], RS=nb["rs"] if row else 0, TS=nb["ts"] if col else 0)
            skey = skey + (kwq["RS"], kwq["TS"])
        if sr is not None:
            kwq.update(SR=1, ksr_r=int(sr[0]), ksr_t=int(sr[1]))
            skey = skey + ("sr",)
            if not _FL_QSR:
                _FL_QSR.append(_FL.FastLaunch(_mx_dual_kernel, runtime=("kr", "kt", "ksr_r", "ksr_t")))
            fl = _FL_QSR[0]
        else:
            if not _FL_Q:
                _FL_Q.append(_FL.FastLaunch(_mx_dual_kernel, runtime=("kr", "kt")))
            fl = _FL_Q[0]
        fl((nprog,), skey, (x, qr if row else dummy_q, er if row else dummy_e, qt if col else dummy_q,
                            et if col else dummy_e, M, N, MV, NV, x.stride(0)), kwq)
        return qr, er, qt, et
    _mx_dual_kernel[(nprog,)](
        x,
        qr if row else dummy_q,
        er if row else dummy_e,
        qt if col else dummy_q,
        et if col else dummy_e,
        M,
        N,
        MV,
        NV,
        x.stride(0),
        FP8_MAX=fmax,
        MAX_EXP=fp8_max_exp(fmax),
        ROW=bool(row),
        COL=bool(col),
        NPROG=nprog,
        NS=ns,
        CLAMP=_CLAMP if clamp is None else bool(clamp),
        FLOOR=_FLOOR,
        num_warps=8,
        **(dict(kr=nb["kr"], kt=nb["kt"], RS=nb["rs"] if row else 0, TS=nb["ts"] if col else 0) if nb else {}),
        **(dict(SR=1, ksr_r=int(sr[0]), ksr_t=int(sr[1])) if sr is not None else {}),
    )
    return qr, er, qt, et


def unpack_scales(packed, R, K):
    """packed [R/128, K*4] -> E8M0 bytes [R, K/32] (reference / tests)."""
    x = packed.view(R // 128, K // 128, 32, 4, 4)  # (cm, ck, j, i, s)
    return x.permute(0, 3, 2, 1, 4).reshape(R, K // 32)
