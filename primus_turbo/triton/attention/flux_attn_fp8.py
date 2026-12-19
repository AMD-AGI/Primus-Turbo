###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FLUX.1 joint attention in FP8 (e4m3fn): forward and backward (Triton, gfx1250).

Shape: q / k / v / o / do ``[B, S, H, D]`` bf16, D = 128, non-causal, no mask, no sink, no GQA, S % 128 == 0
(FLUX.1: S = 512 txt + img tokens, H = 24). Every GEMM runs on e4m3 operands with fp32 accumulation:
forward Q K^T, P V; backward K Q^T, P^T dO, V dO^T, dS^T Q (dK / dV kernel) and Q K^T, dO V^T, dS K (dQ kernel).

Precision contract (current scaling):
  * Q, K, V, dO: per-tensor current scaling (amax of this call's tensor, scale = amax / 448), saturating e4m3 casts.
  * Softmax in fp32 (online max / rescale); the row sum l is the fp32 sum of the unquantized P (LSUM=0, default),
    a P8 x ones WMMA (LSUM=1), or the fp32 sum of the e4m3 P8 (LSUM=2). LSUM 1 / 2 normalize by exactly the e4m3 P the
    PV product takes; LSUM=2 sums it in fp32 (no WMMA floor bias, no extra WMMA).
  * P: in [0, 1], computed pre-multiplied by 2^8 (folded into the exp2 offset) and cast to e4m3; 2^-8 is folded back
    in the fp32 epilogue.
  * dS: per-row power-of-2 scale, online: each dK / dQ program keeps the running max |dS| of every output row (key
    row for dK, query row for dQ); a step whose max grows lowers that row's scale and rescales the fp32 accumulator
    by the exact power-of-2 ratio. Every dS tile is cast with its row's scale at that step (max |dS| s in
    (224, 448]): no delayed state, no saturation, no per-tensor underflow.
  * O, dQ, dK, dV are written in bf16; lse (natural log) and delta = rowsum(O dO) in fp32. delta takes the bf16 dO
    (FLUX_FP8_ATTN_DELTA_DO8=0, default) or the dequantized e4m3 dO8 that dP = dO8 V8 takes (DELTA_DO8=1: computed in
    the dO quant pass, which then also reads O; dS = P (dP - delta) is then consistent in dO).

WMMA floor-bias schemes (fp8_attn_signs: A4_SCHEME / NUMBUG_SCHEME; 0 plain, 1 Scheme 1, 4 Scheme 4), in the main
loops only:
  * Scheme 1: the chained products (PV, P x ones, dV, dK, dQ; one 16x16x64 WMMA K step per loop step) alternate
    the sign of their A operand on every step and negate the accumulator on every step; the output is multiplied
    by the last step's sign. The C-negate is free: forward in the online-softmax rescale (-alpha), dK / dQ in the
    dS rescale (-ratio), dV through the WMMA C-negate modifier (fp8_attn_signs LLIR fold).
  * Scheme 4: Scheme 1 + one random sign sigma per program tile and product (Y = sigma S1(sigma A)); the
    single-WMMA products dP (V dO^T, dO V^T: K = D = 128, one 16x16x128 WMMA) take sigma only (Y = sigma F(sigma A)).
    Q K^T (one 16x16x128 WMMA) takes sigma only too (QK_SIG, default on): one sigma per 128-row query block and
    (b, h), SALT_QKF, on the e4m3 Q (sign-bit XOR) and on the result; the backward's recomputations (K Q^T in dK / dV,
    Q K^T in dQ) use the same sigma per element, so they recompute the forward's S bits. floor(-x) = -ceil(x): the
    WMMA floor bias of S is zero in expectation over sigma. sigma as the GPT-OSS FP8 attention:
    bit 0 of fmix32(ps ^ fmix32(tile key)), ps = fmix32(fmix32(word) ^ product salt), tile key = (b H + h) n + tile,
    word = the call's seed word (fp8_attn_signs.CallSeed); the forward stores it for the backward of the call.
    PRIMUS_TURBO_S4_SIGN=hash: a content word per program tile instead (fp8_attn_signs._tile_word: the tile's first
    rows of Q8, K8, V8 and, backward, dO8); the Q K^T sigma of a 128-row query block takes the word of that block's
    forward tile, which the forward stores (sds[1:]) so that the backward's recomputations use the same sigma.
"""

import os

import torch
import triton
import triton.language as tl

from .fp8_attn_signs import (
    SALT_DKV,
    SALT_DPB,
    SALT_DQ,
    SALT_PV,
    SALT_QKF,
    SCH,
    _pseed,
    _pseedw,
    _sig1,
    _tile_word,
    _xsign8,
    register_kernels,
    S4_HASH,
    S4_TILE,
    check_tile_operands,
    content_word,
    tile_key_base,
)

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def _cfg(name, default):
    v = os.environ.get(name)
    return tuple(int(x) for x in v.split(",")) if v else default


# (BLOCK_M, BLOCK_N, num_warps, num_stages). Chained products run one WMMA K step (64) per loop step:
# fwd BLOCK_N, dK / dV BLOCK_M and dQ BLOCK_N are 64.
CFG = {
    "fwd": _cfg("FLUX_FP8_ATTN_FWD", (128, 64, 8, 2)),
    "dkdv": _cfg("FLUX_FP8_ATTN_DKDV", (64, 64, 4, 2)),
    "dq": _cfg("FLUX_FP8_ATTN_DQ", (64, 64, 4, 2)),
}
LSUM = int(os.environ.get("FLUX_FP8_ATTN_LSUM", "0"))
if LSUM not in (0, 1, 2):
    raise ValueError(f"FLUX_FP8_ATTN_LSUM={LSUM} (0 sum of P, 1 P8 x ones WMMA, 2 fp32 sum of P8)")
# delta = rowsum(O deq(dO8)): the same dO as dP = dO8 V8 (1), or rowsum(O dO) of the bf16 dO (0, the original contract).
DELTA_DO8 = os.environ.get("FLUX_FP8_ATTN_DELTA_DO8", "0") == "1"
# Scheme 4 sigma on Q K^T and its backward recomputations (FLUX_FP8_ATTN_QK_SIG=0: Q K^T plain, for A/B tests only).
# One sigma per QKB query rows: the forward / dQ BLOCK_M and the dK / dV query step must divide QKB.
QK_SIG = os.environ.get("FLUX_FP8_ATTN_QK_SIG", "1") == "1"
QKB = 128

CAP = None  # test hook (dict): the launchers store their FP8 operands, scales, lse / delta into it


@triton.jit
def _p2scale(r):
    """the largest power of 2 s with r s <= 448 (r > 0): the exponent bits of 448 / r."""
    y = 448.0 / r
    return (y.to(tl.int32, bitcast=True) & 0x7F800000).to(tl.float32, bitcast=True)


@triton.jit
def _tsig(SEED, salt: tl.constexpr, tkey, FS: tl.constexpr):
    """the tile sign of a product (fp8_attn_signs: _sig1 of the product seed); FS 1 / 2: forced +1 / -1 (tests)."""
    return _sig1(_pseed(SEED, salt), tkey, FS)


def install_hooks():
    """the C-negate fold of dK / dV's dV product (same bits without it, slower)."""
    register_kernels(fold=("_flux_fp8_dkdv_kernel",))


if SCH > 0 and os.environ.get("A4_CNEG_FOLD", "1") == "1":
    install_hooks()


# ----------------------------------------------------------------------------------------------
# current scaling: amax partials -> dequant scales -> e4m3 copies
# ----------------------------------------------------------------------------------------------
_QB, _QI = 4096, 4
_DBR, _DIT = 32, 4  # _flux_fp8_do8_kernel: rows per block, blocks per program
# LSUM=2 forward: the P8 -> fp32 row sum takes the kernel from 249 to 258 VGPRs (occupancy 4 -> 3, +45% time);
# waves_per_eu = 4 caps it at 256 with no spills and the same bits (+14%)
_LSUM2_WPE = 4


@triton.jit
def _amax3_kernel(X0, X1, X2, PART, N, NPROG, BLOCK: tl.constexpr, ITERS: tl.constexpr, NT: tl.constexpr):
    """PART[t * NPROG + pid] = amax of program pid's chunk of tensor t (NT tensors of N elements, dense)."""
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK * ITERS
    for t in tl.static_range(NT):
        if t == 0:
            X = X0
        elif t == 1:
            X = X1
        else:
            X = X2
        m = tl.zeros([BLOCK], dtype=tl.float32)
        for i in range(ITERS):
            offs = base + i * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(X + offs, mask=offs < N, other=0.0).to(tl.float32)
            m = tl.maximum(m, tl.abs(x))
        tl.store(PART + t * NPROG + pid, tl.max(m, 0))


@triton.jit
def _fin_kernel(PART, NPROG, SC, BLOCK: tl.constexpr):
    """SC[t] = max(PART[t * NPROG : (t + 1) * NPROG]) / 448 (program t), 1 if the tensor is all zero."""
    t = tl.program_id(0)
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, NPROG, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        m = tl.maximum(m, tl.load(PART + t * NPROG + offs, mask=offs < NPROG, other=0.0))
    a = tl.max(m, 0)
    tl.store(SC + t, tl.where(a > 0, a / 448.0, 1.0))


@triton.jit
def _quant3_kernel(X0, X1, X2, Y0, Y1, Y2, SC, N, BLOCK: tl.constexpr, ITERS: tl.constexpr, NT: tl.constexpr):
    """Y_t = sat(X_t / SC[t]) (e4m3)."""
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK * ITERS
    for t in tl.static_range(NT):
        if t == 0:
            X = X0
            Y = Y0
        elif t == 1:
            X = X1
            Y = Y1
        else:
            X = X2
            Y = Y2
        mul = 1.0 / tl.load(SC + t)
        for i in range(ITERS):
            offs = base + i * BLOCK + tl.arange(0, BLOCK)
            msk = offs < N
            x = tl.load(X + offs, mask=msk, other=0.0).to(tl.float32) * mul
            x = tl.minimum(tl.maximum(x, -448.0), 448.0)
            tl.store(Y + offs, x.to(Y.dtype.element_ty), mask=msk)


def _quant_current(xs, sc):
    """Per-tensor current scaling of the (contiguous, same-numel) tensors xs: sc[:len(xs)] <- dequant scales, returns
    the e4m3 copies."""
    nt = len(xs)
    N = xs[0].numel()
    g = triton.cdiv(N, _QB * _QI)
    part = torch.empty((nt * g,), dtype=torch.float32, device=xs[0].device)
    xp = list(xs) + [xs[0]] * (3 - nt)
    _amax3_kernel[(g,)](*xp, part, N, g, BLOCK=_QB, ITERS=_QI, NT=nt, num_warps=8)
    _fin_kernel[(nt,)](part, g, sc, BLOCK=1024, num_warps=4)
    ys = [torch.empty_like(x, dtype=FP8) for x in xs]
    yp = ys + [ys[0]] * (3 - nt)
    _quant3_kernel[(g,)](*xp, *yp, sc, N, BLOCK=_QB, ITERS=_QI, NT=nt, num_warps=8)
    return ys


# ----------------------------------------------------------------------------------------------
# forward
# ----------------------------------------------------------------------------------------------


@triton.jit
def _flux_fp8_fwd_kernel(
    Q, K, V, O, LSE, SC, SEED, SDS, DBG, DBG2,
    sqb, sqs, sqh, sob, sos, soh,
    S, H, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, LSUM: tl.constexpr, SCH: tl.constexpr,
    FS: tl.constexpr = 0, DBGM: tl.constexpr = 0, QKS: tl.constexpr = 0, TW: tl.constexpr = 0,
):
    """grid (S / BLOCK_M, B H). Q / K / V e4m3 [B, S, H, D] (same strides). TW: Scheme 4 per-tile content words
    (SEED = the base key; the Q K^T word of each 128-row query block is stored to SDS[1 + bh S / 128 + block] for the
    backward). SCH > 0: P8 of key step t carries
    tau_t = sigma (-1)^t (sigma = 1 for Scheme 1); PV (and P x ones) negate their accumulator on every step through
    the alpha multiply; O and l are multiplied by the last tau. QKS (Scheme 4): S = sq (sq Q) K^T, sq the tile sign of
    the 128-row query block (SALT_QKF). FS = a + 16 c: a forces the PV sign, c the Q K^T sign (as _tsig's FS)."""
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    qk_scale = sm_scale * 1.4426950408889634 * tl.load(SC) * tl.load(SC + 1)
    v_scale = tl.load(SC + 2)
    base = b * sqb + h * sqh
    q_lo = pid_m * BLOCK_M
    if SCH == 4:
        if TW:   # rows q_lo of Q8, K8, V8 (head h)
            tw = _tile_word(SEED, Q + base + q_lo * sqs, D, K + base + q_lo * sqs, D, V + base + q_lo * sqs, D, Q, 0,
                            3)
            sg = _sig1(_pseedw(tw, SALT_PV), bh * tl.num_programs(0) + pid_m, FS % 4)
        else:
            sg = _tsig(SEED, SALT_PV, bh * tl.num_programs(0) + pid_m, FS % 4)
        if (pid_m == 0) & (bh == 0):
            tl.store(SDS, tl.load(SEED))  # this call's seed word (per-tile key: the base key), for the backward
    else:
        sg = qk_scale * 0.0 + 1.0
    q = tl.load(Q + base + offs_m[:, None] * sqs + offs_d[None, :])
    if QKS:
        if TW:   # the Q K^T word: the tile word of the 128-row query block (the backward reads it from SDS)
            q0 = (q_lo // 128) * 128
            if BLOCK_M == 128:
                twq = tw
            else:
                twq = _tile_word(SEED, Q + base + q0 * sqs, D, K + base + q0 * sqs, D, V + base + q0 * sqs, D, Q, 0, 3)
            if q_lo == q0:
                tl.store(SDS + 1 + bh * (S // 128) + q0 // 128, twq)
            sq = _sig1(_pseedw(twq, SALT_QKF), bh * (S // 128) + q0 // 128, (FS // 16) % 4)
        else:
            sq = _tsig(SEED, SALT_QKF, bh * (S // 128) + (pid_m * BLOCK_M) // 128, (FS // 16) % 4)
        q = _xsign8(q, sq)
    kt_base = K + base + offs_d[:, None] + offs_n[None, :] * sqs  # K^T [D, BN]
    v_base = V + base + offs_n[:, None] * sqs + offs_d[None, :]  # V [BN, D]
    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    ones = tl.full([BLOCK_N, 16], 1.0, dtype=tl.float32).to(V.dtype.element_ty)
    lacc = tl.zeros([BLOCK_M, 16], dtype=tl.float32)
    for start_n in range(0, S, BLOCK_N):
        kt = tl.load(kt_base + start_n * sqs)
        s = tl.dot(q, kt)
        if QKS:
            s = s * sq
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))  # 2^8 P (row max of the step <= 256)
        v = tl.load(v_base + start_n * sqs)
        if LSUM == 0:
            l_i = l_i * alpha + tl.sum(p, 1)
        if SCH == 0:
            p8 = p.to(V.dtype.element_ty)
            if LSUM == 1:
                lacc = tl.dot(p8, ones, lacc * alpha[:, None])
            if LSUM == 2:
                l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1)
            acc = tl.dot(p8, v, acc * alpha[:, None])
        else:
            p8 = (p * sg).to(V.dtype.element_ty)
            nal = -alpha  # C-negate folded into the rescale: C = -(alpha acc), exact
            if LSUM == 1:
                lacc = tl.dot(p8, ones, lacc * nal[:, None])
            if LSUM == 2:  # |p8| = e4m3(p) (RNE is sign-symmetric): sum(p8) sg is the sum of the e4m3 P, exactly
                l_i = l_i * alpha + tl.sum(p8.to(tl.float32), 1) * sg
            acc = tl.dot(p8, v, acc * nal[:, None])
        if DBGM == 2:  # test: raw S and the (unsigned) P8 of this step [B H, S, S], alpha [B H, S, S / BLOCK_N] fp32
            o2 = (bh * S + offs_m[:, None]).to(tl.int64) * S + start_n + offs_n[None, :]
            NSS = tl.num_programs(1) * S * S
            tl.store(DBG2 + o2, s)
            if SCH == 0:
                tl.store(DBG2 + NSS + o2, p8.to(tl.float32))
            else:
                tl.store(DBG2 + NSS + o2, p8.to(tl.float32) * sg)
            tl.store(DBG2 + 2 * NSS + (bh * S + offs_m).to(tl.int64) * (S // BLOCK_N) + start_n // BLOCK_N, alpha)
        m_i = m_new
        if SCH > 0:
            sg = -sg
    if SCH > 0:
        tlast = -sg
    else:
        tlast = sg
    if LSUM == 1:
        l_i = tl.max(lacc * tlast, 1)
    if DBGM:
        r = (bh * S + offs_m).to(tl.int64)
        tl.store(DBG + r[:, None] * D + offs_d[None, :], acc * tlast)
        tl.store(DBG + tl.num_programs(1) * S * D + r, l_i)
    acc = acc * (v_scale / l_i * tlast)[:, None]
    tl.store(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + bh * S + offs_m, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


# ----------------------------------------------------------------------------------------------
# backward
# ----------------------------------------------------------------------------------------------


@triton.jit
def _flux_fp8_bwd_pre_kernel(O, DO, LSE, NL, ND, PART, sob, sos, soh, sdb, sds, sdh, S, H,
                             BLOCK_M: tl.constexpr, D: tl.constexpr, ND8: tl.constexpr = 0):
    """grid (S / BLOCK_M, B H): ND = -rowsum(O dO) (fp32; ND8 = 1: not here, _flux_fp8_do8_kernel writes it from dO8),
    NL = 8 - log2(e) lse, PART[pid] = amax |dO| of the tile."""
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]).to(tl.float32)
    r = bh * S + offs_m
    if ND8 == 0:
        o = tl.load(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :]).to(tl.float32)
        tl.store(ND + r, -tl.sum(o * do, 1))
    tl.store(NL + r, 8.0 - 1.4426950408889634 * tl.load(LSE + r))
    tl.store(PART + bh * tl.num_programs(0) + pid_m, tl.max(tl.max(tl.abs(do), 1), 0))


@triton.jit
def _flux_fp8_do8_kernel(DO, O, DO8, SC, ND, NROWS, S, H, BR: tl.constexpr, D: tl.constexpr, ITERS: tl.constexpr):
    """dO8 = sat(dO / SC[0]) (e4m3, the arithmetic of _quant3_kernel) and ND = -SC[0] rowsum(O dO8) (fp32): delta from
    exactly the dequantized dO that dP = dO8 V8 takes. dO, O dense [B, S, H, D] (flat row r = (b S + s) H + h, D
    contiguous), ND [B, H, S]; ITERS blocks of BR rows per program."""
    pid = tl.program_id(0)
    sd = tl.load(SC)
    mul = 1.0 / sd
    offs_d = tl.arange(0, D)
    for i in range(ITERS):
        rows = (pid * ITERS + i) * BR + tl.arange(0, BR)
        msk = rows < NROWS
        offs = rows.to(tl.int64)[:, None] * D + offs_d[None, :]
        x = tl.load(DO + offs, mask=msk[:, None], other=0.0).to(tl.float32) * mul
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
        x8 = x.to(DO8.dtype.element_ty)
        tl.store(DO8 + offs, x8, mask=msk[:, None])
        o = tl.load(O + offs, mask=msk[:, None], other=0.0).to(tl.float32)
        hh = rows % H
        bs = rows // H
        nd = -(tl.sum(o * x8.to(tl.float32), 1) * sd)
        tl.store(ND + ((bs // S) * H + hh).to(tl.int64) * S + bs % S, nd, mask=msk)


@triton.jit
def _flux_fp8_dkdv_kernel(
    Q, K, V, DO, NL, ND, DK, DV, SC, SEED, DBG, DBG2,
    sqb, sqs, sqh, sdb, sds, sdh, sgb, sgs, sgh,
    S, H, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, SCH: tl.constexpr,
    FS: tl.constexpr = 0, DBGM: tl.constexpr = 0, QKS: tl.constexpr = 0, TW: tl.constexpr = 0,
):
    """grid (S / BLOCK_N, B H): dK, dV of BLOCK_N key rows over all query blocks (FS = a + 4 b + 16 c: a forces the
    P^T / dS^T sign, b the dP^T sign, c the K Q^T sign, as _tsig's FS; SEED: the forward's stored word). QKS: the
    recomputed S^T of query step m is sq (K (sq Q^T)), sq = the forward's Q K^T sign of that query block.
    Q / K / V e4m3 (same strides), dO e4m3 (strides sd*); DK / DV bf16 (strides sg*). SCH > 0: P^T8 and dS^T8 carry
    tau_t = sigma (-1)^t (one sigma per tile, SALT_DKV), dV / dK negate their accumulator every step (dV: WMMA
    C-negate via the LLIR fold, dK: the -ratio rescale); Scheme 4: the dP^T product V dO^T takes its own tile sign
    (V XOR'd once, SALT_DPB). TW: Scheme 4 per-tile content words: this tile's from rows n_lo of Q8, K8, V8, dO8 with
    the base key SEED[0], the Q K^T word of each query block from SEED[1 + bh S / 128 + block] (stored by the forward)."""
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dpr = s_v * s_do
    base = b * sqb + h * sqh
    dbase = b * sdb + h * sdh
    k = tl.load(K + base + offs_n[:, None] * sqs + offs_d[None, :])
    v = tl.load(V + base + offs_n[:, None] * sqs + offs_d[None, :])
    if SCH == 4:
        tkey = bh * tl.num_programs(0) + pid_n
        if TW:
            n_lo = pid_n * BLOCK_N
            tw = _tile_word(SEED, Q + base + n_lo * sqs, D, K + base + n_lo * sqs, D, V + base + n_lo * sqs, D,
                            DO + dbase + n_lo * sds, D, 4)
            sg = _sig1(_pseedw(tw, SALT_DKV), tkey, FS % 4)
            sv = _sig1(_pseedw(tw, SALT_DPB), tkey, (FS // 4) % 4)
        else:
            sg = _tsig(SEED, SALT_DKV, tkey, FS % 4)
            sv = _tsig(SEED, SALT_DPB, tkey, (FS // 4) % 4)
        v = _xsign8(v, sv)
        dpr = dpr * sv
    else:
        sg = qk_scale * 0.0 + 1.0
        sv = sg
    qt_base = Q + base + offs_d[:, None] + offs_m[None, :] * sqs  # Q^T [D, BM]
    qm_base = Q + base + offs_m[:, None] * sqs + offs_d[None, :]  # Q [BM, D]
    do_base = DO + dbase + offs_m[:, None] * sds + offs_d[None, :]  # dO [BM, D]
    dot_base = DO + dbase + offs_d[:, None] + offs_m[None, :] * sds  # dO^T [D, BM]
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    rmax = tl.full([BLOCK_N], 2.0 ** -60, dtype=tl.float32)
    sc = _p2scale(rmax)
    if QKS:
        if not TW:
            psq = _pseed(SEED, SALT_QKF)
    for start_m in range(0, S, BLOCK_M):
        qt = tl.load(qt_base + start_m * sqs)
        nl = tl.load(NL + bh * S + start_m + offs_m)
        if QKS:
            if TW:   # the forward's Q K^T word of this query block
                psq = _pseedw(tl.load(SEED + 1 + bh * (S // 128) + start_m // 128), SALT_QKF)
            sq = _sig1(psq, bh * (S // 128) + start_m // 128, (FS // 16) % 4)
            st = tl.dot(k, _xsign8(qt, sq)) * sq
        else:
            st = tl.dot(k, qt)
        pt = tl.math.exp2(tl.fma(st, qk_scale, nl[None, :]))  # 2^8 P^T [BN, BM]
        do = tl.load(do_base + start_m * sds)
        if SCH == 0:
            pt8 = pt.to(DO.dtype.element_ty)
            dv = tl.dot(pt8, do, dv)
        else:
            pt8 = (pt * sg).to(DO.dtype.element_ty)
            dv = tl.dot(pt8, do, -dv)
        dot_ = tl.load(dot_base + start_m * sds)
        nd = tl.load(ND + bh * S + start_m + offs_m)
        dpt = tl.dot(v, dot_)
        ds = pt * tl.fma(dpt, dpr, nd[None, :])  # 2^8 dS^T (unsigned)
        rmax = tl.maximum(rmax, tl.max(tl.abs(ds), 1))
        scn = _p2scale(rmax)
        ratio = scn / sc
        qm = tl.load(qm_base + start_m * sqs)
        if SCH == 0:
            ds8 = (ds * scn[:, None]).to(Q.dtype.element_ty)
            dk = tl.dot(ds8, qm, dk * ratio[:, None])
        else:
            ds8 = (ds * (scn * sg)[:, None]).to(Q.dtype.element_ty)
            dk = tl.dot(ds8, qm, dk * (-ratio)[:, None])
        if DBGM == 2:  # test: [B H, n, m] fp32: P^T8, dS^T8 / scn (unsigned), raw dP^T (sigma-corrected)
            o2 = (bh * S + offs_n[:, None]).to(tl.int64) * S + start_m + offs_m[None, :]
            NSS = tl.num_programs(1) * S * S
            tl.store(DBG2 + o2, pt8.to(tl.float32) * sg)
            tl.store(DBG2 + NSS + o2, ds8.to(tl.float32) * sg / scn[:, None])
            tl.store(DBG2 + 2 * NSS + o2, dpt * sv)
        sc = scn
        if SCH > 0:
            sg = -sg
    if SCH > 0:
        tlast = -sg
    else:
        tlast = sg
    if DBGM:
        r = (bh * S + offs_n).to(tl.int64)
        NSD = tl.num_programs(1) * S * D
        tl.store(DBG + r[:, None] * D + offs_d[None, :], dk * tlast)
        tl.store(DBG + NSD + r[:, None] * D + offs_d[None, :], dv * tlast)
        tl.store(DBG + 2 * NSD + r, sc)
    gbase = b * sgb + h * sgh
    dk = dk * ((sm_scale * s_q / 256.0) * tlast / sc)[:, None]
    dv = dv * ((s_do / 256.0) * tlast)
    tl.store(DK + gbase + offs_n[:, None] * sgs + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + gbase + offs_n[:, None] * sgs + offs_d[None, :], dv.to(DV.dtype.element_ty))


@triton.jit
def _flux_fp8_dq_kernel(
    Q, K, V, DO, NL, ND, DQ, SC, SEED, DBG, DBG2,
    sqb, sqs, sqh, sdb, sds, sdh, sgb, sgs, sgh,
    S, H, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, SCH: tl.constexpr,
    FS: tl.constexpr = 0, DBGM: tl.constexpr = 0, QKS: tl.constexpr = 0, TW: tl.constexpr = 0,
):
    """grid (S / BLOCK_M, B H): dQ of BLOCK_M query rows over all key blocks (FS = a + 16 c: a forces the dO sign,
    c the Q K^T sign; QKS: the recomputed S = sq (sq Q) K^T, as the forward). SCH > 0: dS8 of step t carries
    sd tau_t (tau_t = (-1)^t; Scheme 4: sd = the tile sign of dO8, SALT_DQ, which signs the dP product dO V^T and is
    kept in dS as the dQ chain's sigma; SEED: the forward's stored word); dQ negates its accumulator every step through the -ratio rescale.
    TW: Scheme 4 per-tile content words: this tile's from rows q_lo of Q8, K8, V8, dO8 with the base key SEED[0], the
    Q K^T word of its query block from SEED[1 + bh S / 128 + block] (stored by the forward)."""
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do
    base = b * sqb + h * sqh
    q = tl.load(Q + base + offs_m[:, None] * sqs + offs_d[None, :])
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :])
    r = bh * S + offs_m
    nl = tl.load(NL + r)
    nd = tl.load(ND + r)
    if QKS:
        if TW:
            twq = tl.load(SEED + 1 + bh * (S // 128) + (pid_m * BLOCK_M) // 128)
            sq = _sig1(_pseedw(twq, SALT_QKF), bh * (S // 128) + (pid_m * BLOCK_M) // 128, (FS // 16) % 4)
        else:
            sq = _tsig(SEED, SALT_QKF, bh * (S // 128) + (pid_m * BLOCK_M) // 128, (FS // 16) % 4)
        q = _xsign8(q, sq)
    if SCH == 4:
        if TW:
            q_lo = pid_m * BLOCK_M
            tw = _tile_word(SEED, Q + base + q_lo * sqs, D, K + base + q_lo * sqs, D, V + base + q_lo * sqs, D,
                            DO + b * sdb + h * sdh + q_lo * sds, D, 4)
            sd = _sig1(_pseedw(tw, SALT_DQ), bh * tl.num_programs(0) + pid_m, FS % 4)
        else:
            sd = _tsig(SEED, SALT_DQ, bh * tl.num_programs(0) + pid_m, FS % 4)
        do = _xsign8(do, sd)
        nd = nd * sd
    else:
        sd = qk_scale * 0.0 + 1.0
    tsg = sd * 0.0 + 1.0
    kt_base = K + base + offs_d[:, None] + offs_n[None, :] * sqs  # K^T [D, BN]
    vt_base = V + base + offs_d[:, None] + offs_n[None, :] * sqs  # V^T [D, BN]
    kn_base = K + base + offs_n[:, None] * sqs + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    rmax = tl.full([BLOCK_M], 2.0 ** -60, dtype=tl.float32)
    sc = _p2scale(rmax)
    for start_n in range(0, S, BLOCK_N):
        kt = tl.load(kt_base + start_n * sqs)
        s = tl.dot(q, kt)
        if QKS:
            s = s * sq
        p = tl.math.exp2(tl.fma(s, qk_scale, nl[:, None]))  # 2^8 P [BM, BN]
        vt = tl.load(vt_base + start_n * sqs)
        dp = tl.dot(do, vt)
        ds = p * tl.fma(dp, dp_scale, nd[:, None])  # 2^8 sd dS
        rmax = tl.maximum(rmax, tl.max(tl.abs(ds), 1))
        scn = _p2scale(rmax)
        ratio = scn / sc
        kn = tl.load(kn_base + start_n * sqs)
        if SCH == 0:
            ds8 = (ds * scn[:, None]).to(K.dtype.element_ty)
            dq = tl.dot(ds8, kn, dq * ratio[:, None])
        else:
            ds8 = (ds * (scn * tsg)[:, None]).to(K.dtype.element_ty)
            dq = tl.dot(ds8, kn, dq * (-ratio)[:, None])
        if DBGM == 2:  # test: [B H, m, n] fp32: dS8 / scn (unsigned), raw dP (sigma-corrected)
            o2 = (bh * S + offs_m[:, None]).to(tl.int64) * S + start_n + offs_n[None, :]
            NSS = tl.num_programs(1) * S * S
            tl.store(DBG2 + o2, ds8.to(tl.float32) * (tsg * sd) / scn[:, None])
            tl.store(DBG2 + NSS + o2, dp * sd)
        sc = scn
        if SCH > 0:
            tsg = -tsg
    if SCH > 0:
        tlast = -tsg * sd
    else:
        tlast = tsg
    if DBGM:
        rr = r.to(tl.int64)
        tl.store(DBG + rr[:, None] * D + offs_d[None, :], dq * tlast)
        tl.store(DBG + tl.num_programs(1) * S * D + rr, sc)
    dq = dq * ((sm_scale * s_k / 256.0) * tlast / sc)[:, None]
    tl.store(DQ + b * sgb + h * sgh + offs_m[:, None] * sgs + offs_d[None, :], dq.to(DQ.dtype.element_ty))


# ----------------------------------------------------------------------------------------------
# host
# ----------------------------------------------------------------------------------------------


def supported(q, k, v) -> bool:
    return (q.is_cuda and q.dim() == 4 and q.shape == k.shape == v.shape and q.shape[-1] == 128
            and q.shape[1] % 128 == 0 and q.dtype == k.dtype == v.dtype == torch.bfloat16)


def _c(t):
    return t if t.is_contiguous() else t.contiguous()


def _scheme(scheme):
    s = SCH if scheme is None else scheme
    if s not in (0, 1, 4):
        raise ValueError(f"FLUX FP8 attention: scheme {s} (0 plain, 1 Scheme 1, 4 Scheme 4)")
    return s


def _qks(scheme, qk):
    """the Q K^T sigma switch of a launch (Scheme 4 only; qk None = QK_SIG); checks the query-block alignment."""
    on = scheme == 4 and (QK_SIG if qk is None else bool(qk))
    if on:
        for name in ("fwd", "dq"):
            if QKB % CFG[name][0]:
                raise ValueError(f"FLUX FP8 attention: {name} BLOCK_M {CFG[name][0]} must divide {QKB} (Q K^T sigma)")
        if QKB % CFG["dkdv"][0]:
            raise ValueError(f"FLUX FP8 attention: dkdv BLOCK_M {CFG['dkdv'][0]} must divide {QKB} (Q K^T sigma)")
    return int(on)


def flux_attn_fp8_fwd(q, k, v, sm_scale, word=None, scheme=None, dbg=None, fs=0, qk=None):
    """q, k, v [B, S, H, 128] bf16 -> (o bf16 [B, S, H, D], lse fp32 [B, H, S], ctx): ctx = (q8, k8, v8, sc, sds) for
    the backward. word: the call's seed word (int32 [1] device tensor, fp8_attn_signs.CallSeed.next(); Scheme 4), copied
    into sds by the kernel; scheme: None = fp8_attn_signs.SCH; qk: Scheme 4 sigma on Q K^T (None = QK_SIG; the backward
    must use the same)."""
    scheme = _scheme(scheme)
    if scheme == 4 and word is None and not S4_HASH:
        raise ValueError("FLUX FP8 attention: Scheme 4 needs the call's seed word")
    q, k, v = _c(q), _c(k), _c(v)
    tw = int(scheme == 4 and S4_TILE)
    if tw:  # PRIMUS_TURBO_S4_SIGN=hash, per-tile key: each program hashes its own rows (word = the base key)
        word = tile_key_base(q.device)
    elif scheme == 4 and S4_HASH:  # hash, per-call key: the word from the call's inputs (a passed word is unused)
        word = content_word(q, k, v)
    B, S, H, D = q.shape
    sc = torch.ones((4,), dtype=torch.float32, device=q.device)
    # [call word (per-tile key: the base key), per-tile key: the Q K^T word of each (b, h, 128-row query block)]
    sds = torch.zeros((1 + (B * H * (S // 128) if tw else 0),), dtype=torch.int32, device=q.device)
    q8, k8, v8 = _quant_current([q, k, v], sc)
    if tw:
        check_tile_operands(q8, k8, v8)
    o = torch.empty_like(q)
    lse = torch.empty((B, H, S), dtype=torch.float32, device=q.device)
    BM, BN, nw, ns = CFG["fwd"]
    if word is None:
        word = sds  # unread unless Scheme 4
    dbgm = 0 if dbg is None else (2 if "ops" in dbg else 1)
    d1 = d2 = sc
    if dbgm:
        d1 = dbg["fwd"] = torch.zeros((B * H * S * D + B * H * S,), dtype=torch.float32, device=q.device)
        if dbgm == 2:
            d2 = dbg["fwd_ops"] = torch.zeros((2 * B * H * S * S + B * H * S * (S // BN),), dtype=torch.float32,
                                              device=q.device)
    _flux_fp8_fwd_kernel[(S // BM, B * H)](
        q8, k8, v8, o, lse, sc, word, sds, d1, d2,
        q8.stride(0), q8.stride(1), q8.stride(2), o.stride(0), o.stride(1), o.stride(2),
        S, H, sm_scale,
        BLOCK_M=BM, BLOCK_N=BN, D=D, LSUM=LSUM, SCH=scheme, FS=fs, DBGM=dbgm, QKS=_qks(scheme, qk), TW=tw,
        num_warps=nw, num_stages=ns, **({"waves_per_eu": _LSUM2_WPE} if LSUM == 2 else {}),
    )
    if CAP is not None:
        CAP.update(q8=q8, k8=k8, v8=v8, sc=sc, lse=lse)
    return o, lse, (q8, k8, v8, sc, sds)


def flux_attn_fp8_bwd(do, o, lse, ctx, sm_scale, scheme=None, dbg=None, fs=0, qk=None, delta_do8=None):
    """dO bf16, o / lse of the forward, ctx = (q8, k8, v8, sc, sds) -> dq, dk, dv bf16 [B, S, H, D] (Scheme 4 signs
    from the forward's seed word sds; delta_do8: delta from deq(dO8), None = DELTA_DO8)."""
    nd8 = DELTA_DO8 if delta_do8 is None else bool(delta_do8)
    scheme = _scheme(scheme)
    q8, k8, v8, sc, sds = ctx
    do, o = _c(do), _c(o)
    B, S, H, D = q8.shape
    dev = q8.device
    nl = torch.empty((B, H, S), dtype=torch.float32, device=dev)
    nd = torch.empty_like(nl)
    PBM = 128
    part = torch.empty((B * H * (S // PBM),), dtype=torch.float32, device=dev)
    _flux_fp8_bwd_pre_kernel[(S // PBM, B * H)](o, do, lse, nl, nd, part, o.stride(0), o.stride(1), o.stride(2),
                                                do.stride(0), do.stride(1), do.stride(2), S, H,
                                                BLOCK_M=PBM, D=D, num_warps=4, **({"ND8": 1} if nd8 else {}))
    sc = sc.clone()
    _fin_kernel[(1,)](part, part.numel(), sc[3:], BLOCK=1024, num_warps=4)
    do8 = torch.empty_like(do, dtype=FP8)
    N = do.numel()
    if nd8:
        R = B * S * H
        _flux_fp8_do8_kernel[(triton.cdiv(R, _DBR * _DIT),)](do, o, do8, sc[3:], nd, R, S, H, BR=_DBR, D=D, ITERS=_DIT,
                                                             num_warps=4)
    else:
        _quant3_kernel[(triton.cdiv(N, _QB * _QI),)](do, do, do, do8, do8, do8, sc[3:], N, BLOCK=_QB, ITERS=_QI, NT=1,
                                                      num_warps=8)
    dq = torch.empty_like(do)
    dk = torch.empty_like(do)
    dv = torch.empty_like(do)
    tw = int(scheme == 4 and S4_TILE)
    if tw:
        if sds.numel() != 1 + B * H * (S // 128):
            raise RuntimeError("FLUX FP8 attention: per-tile hash backward of a forward that ran another sign mode")
        check_tile_operands(q8, k8, v8, do8)
    dbgm = 0 if dbg is None else (2 if "ops" in dbg else 1)
    d1 = d2 = d3 = d4 = sc
    if dbgm:
        d1 = dbg["dkdv"] = torch.zeros((2 * B * H * S * D + B * H * S,), dtype=torch.float32, device=dev)
        d3 = dbg["dq"] = torch.zeros((B * H * S * D + B * H * S,), dtype=torch.float32, device=dev)
        if dbgm == 2:
            d2 = dbg["dkdv_ops"] = torch.zeros((3 * B * H * S * S,), dtype=torch.float32, device=dev)
            d4 = dbg["dq_ops"] = torch.zeros((2 * B * H * S * S,), dtype=torch.float32, device=dev)
    BM, BN, nw, ns = CFG["dkdv"]
    _flux_fp8_dkdv_kernel[(S // BN, B * H)](
        q8, k8, v8, do8, nl, nd, dk, dv, sc, sds, d1, d2,
        q8.stride(0), q8.stride(1), q8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), S, H, sm_scale,
        BLOCK_M=BM, BLOCK_N=BN, D=D, SCH=scheme, FS=fs, DBGM=dbgm, QKS=_qks(scheme, qk), TW=tw, num_warps=nw,
        num_stages=ns,
    )
    BM, BN, nw, ns = CFG["dq"]
    _flux_fp8_dq_kernel[(S // BM, B * H)](
        q8, k8, v8, do8, nl, nd, dq, sc, sds, d3, d4,
        q8.stride(0), q8.stride(1), q8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2), S, H, sm_scale,
        BLOCK_M=BM, BLOCK_N=BN, D=D, SCH=scheme, FS=fs, DBGM=dbgm, QKS=_qks(scheme, qk), TW=tw, num_warps=nw,
        num_stages=ns,
    )
    if CAP is not None:
        CAP.update(do8=do8, sc_bwd=sc, nl=nl, nd=nd)
    return dq, dk, dv
