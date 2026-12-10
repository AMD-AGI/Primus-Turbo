###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS sink attention in FP8 (e4m3fn) with per-tensor scaling: forward and backward (Triton, gfx1250).

Same semantics as gptoss_sink_attn (head dim 64, GQA, causal, optional left window, learned sink). Every GEMM of the
forward (Q K^T, P V) and of the backward (K Q^T, P^T dO, V dO^T, dS^T Q, Q K^T, dO V^T, dS K) runs on FP8 e4m3
operands with fp32 accumulation.

Scaling (per tensor; no block scales). Every scale is delayed per attention layer (Fp8AttnState: the amaxes this
step's kernels record as per-program partials, reduced by one _fin_kernel launch per pass into the next step's
scales; a layer's first step takes current-scaling amax passes):
  * Q: the forward kernel reads the bf16 Q, casts it and writes the FP8 copy the backward reads.
  * K, V: one quantize pass (_kv_quant_kernel; GPTOSS_FP8_ATTN_KV_DELAYED=0: current scaling, amax + quant passes).
  * dO: the backward preprocess (with delta = rowsum(O dO) from the bf16 O / dO, and the sink gradient).
  * P: in [0, 1]; computed pre-multiplied by 2^8 (folded into the exp2 offset: free) and cast to e4m3; 2^-8 is folded
    back in the fp32 epilogue.
  * dS: 2x headroom (GPTOSS_FP8_ATTN_DS_MARGIN), amax recorded by the dQ kernel (GPTOSS_GL_DS_ONCE=1: by the Gluon
    dK / dV kernel, which also stores the e4m3 dS^T once for a plain dQ = dS K GEMM). The first step uses the bound
    |dS| <= 2 D amax(dO) amax(V).
  Every e4m3 cast saturates (gfx1250's v_cvt_scalef32_pk8_fp8_f32 clamps to +-448: no min / max in the loops).
  O, dQ, dK, dV are written in bf16; the backward saves the FP8 Q / K / V (half the bf16 bytes).
Per score element the loops spend one fma before the exp2 (raw dot, folded scale, -m or NL = 8 - log2(e) lse from
the preprocess) and dS = P fma(dP, scale, ND) (ND = -ds_mul delta); the forward's row sums of P are one more WMMA
(P8 x ones, GPTOSS_FP8_ATTN_SUM_DOT).
"""

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from .gptoss_sink_attn import _empty_like_layout, _win
from .gptoss_sink_attn import supported as _bf16_supported

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
DS_MARGIN = float(os.environ.get("GPTOSS_FP8_ATTN_DS_MARGIN", "2.0"))


def _cfg(name, default):
    v = os.environ.get(name)
    return tuple(int(x) for x in v.split(",")) if v else default


# (BLOCK_M, BLOCK_N, num_warps, num_stages); fwd_win_packed: (BR, BLOCK_N, num_warps, num_stages)
CFG = {
    "fwd_full": _cfg("GPTOSS_FP8_ATTN_FWD_FULL", (128, 64, 4, 2)),
    "fwd_win": _cfg("GPTOSS_FP8_ATTN_FWD_WIN", (64, 32, 2, 2)),
    "fwd_win_packed": _cfg("GPTOSS_FP8_ATTN_FWD_WIN_PACKED", (16, 32, 4, 2)),
    "fwd_full_packed": _cfg("GPTOSS_FP8_ATTN_FWD_FULL_PACKED", (0, 64, 4, 2)),  # BR = 0: the per-head kernel
    "dkdv_full": _cfg("GPTOSS_FP8_ATTN_DKDV_FULL", (32, 128, 4, 3)),
    "dkdv_win": _cfg("GPTOSS_FP8_ATTN_DKDV_WIN", (16, 64, 2, 2)),
    # GQA-packed dK / dV: (BR, BLOCK_N, num_warps, num_stages), BR = 0: off (the per-head kernel above)
    "dkdv_packed_full": _cfg("GPTOSS_FP8_ATTN_DKDV_PACKED_FULL", (8, 64, 2, 2)),
    "dkdv_packed_win": _cfg("GPTOSS_FP8_ATTN_DKDV_PACKED_WIN", (8, 64, 2, 2)),
    # GQA-packed dQ: (BR, BLOCK_N, num_warps, num_stages), BR = 0: off
    "dq_packed_full": _cfg("GPTOSS_FP8_ATTN_DQ_PACKED_FULL", (16, 64, 4, 2)),
    "dq_packed_win": _cfg("GPTOSS_FP8_ATTN_DQ_PACKED_WIN", (16, 32, 4, 2)),
    "dq_full": _cfg("GPTOSS_FP8_ATTN_DQ_FULL", (64, 64, 4, 2)),
    "dq_win": _cfg("GPTOSS_FP8_ATTN_DQ_WIN", (64, 64, 4, 2)),
}
SWA_PACKED_FWD = os.environ.get("GPTOSS_FP8_ATTN_SWA_PACKED_FWD", "1") == "1"
# waves_per_eu per kernel kind (0: the compiler's choice): GPTOSS_FP8_ATTN_WPE_{FWD,DKDV,DQ}
# (full-causal launches only; MI455X: fwd 4, dq 3 measured best)
WPE = {k: int(os.environ.get("GPTOSS_FP8_ATTN_WPE_" + k.upper(), d)) for k, d in (("fwd", "4"), ("dkdv", "0"), ("dq", "3"))}


def _wpe(kind, win):
    return {"waves_per_eu": WPE[kind]} if WPE[kind] > 0 and win < 0 else {}


# S = Q K^T (forward, and its recomputation in the backward) from the bf16 Q / K, full-causal layers: the e4m3
# rounding of Q / K dominates the error of a peaked softmax; every other product stays e4m3. Saves the bf16 Q / K.
QK_BF16 = os.environ.get("GPTOSS_FP8_ATTN_QK_BF16", "0") == "1"
SUM_DOT = os.environ.get("GPTOSS_FP8_ATTN_SUM_DOT", "1") == "1"
KV_DELAYED = os.environ.get("GPTOSS_FP8_ATTN_KV_DELAYED", "1") == "1"
ONE_LOAD_DKDV = os.environ.get("GPTOSS_FP8_ATTN_ONE_LOAD_DKDV", "0") == "1"
ONE_LOAD_DQ = os.environ.get("GPTOSS_FP8_ATTN_ONE_LOAD_DQ", "0") == "1"
PRE_BM = int(os.environ.get("GPTOSS_FP8_ATTN_PRE_BM", "128"))
# full-causal backward dK / dV + dQ in Gluon (gfx1250; primus_turbo.gluon.attention.gptoss_fp8_attn_gluon);
# with GPTOSS_GL_DS_ONCE=1 the dK / dV kernel stores e4m3 dS^T (+ the dS amax) and dQ is an FP8 GEMM over it
# (bit-identical; a temporary B H S (S + 128) / 2-byte buffer, freed after dQ)
GLUON_BWD = os.environ.get("GPTOSS_FP8_ATTN_GLUON", "0") == "1"
# [GLUON_FWD] full-causal forward in Gluon (gfx1250; primus_turbo.gluon.attention.gptoss_fp8_attn_fwd_gluon), bit-identical
GLUON_FWD = os.environ.get("GPTOSS_FP8_ATTN_GLUON_FWD", "0") == "1"
# [GLUON_FWD_WS] GQA-packed full-causal forward in Gluon (gfx1250; primus_turbo.gluon.attention.
# gptoss_fp8_attn_fwd_ws_gluon), bit-identical; takes precedence over GLUON_FWD
GLUON_FWD_WS = os.environ.get("GPTOSS_FP8_ATTN_GLUON_FWD_WS", "0") == "1"
PRE_WARPS = int(os.environ.get("GPTOSS_FP8_ATTN_PRE_WARPS", "4"))


# ----------------------------------------------------------------------------------------------
# amax / quantization / scale bookkeeping (per-program amax partials, reduced by _scale_kernel: no atomics)
# ----------------------------------------------------------------------------------------------


@triton.jit
def _amax_part_kernel(X, PART, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK * ITERS
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs, mask=offs < N, other=0.0).to(tl.float32)
        m = tl.maximum(m, tl.abs(x))
    tl.store(PART + pid, tl.max(m, 0))


@triton.jit
def _scale_kernel(PART, N, DST, MODE: tl.constexpr, margin, BLOCK: tl.constexpr):
    """a = max(PART[:N]) (per-program amax partials: no atomics). MODE 0: DST = a / 448 (dequant scale), 1: DST =
    448 / (margin a) (quant multiplier), 2: DST = a; modes 0 / 1 keep DST when a == 0."""
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, N, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        m = tl.maximum(m, tl.load(PART + offs, mask=offs < N, other=0.0))
    a = tl.max(m, 0)
    if MODE == 2:
        tl.store(DST, a)
    elif a > 0:
        if MODE == 0:
            tl.store(DST, a / 448.0)
        else:
            tl.store(DST, 448.0 / (margin * a))


@triton.jit
def _quant_kernel(X, Y, AMAX, SCALE, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """y = sat(x 448 / amax); SCALE (pid 0 writes it) = amax / 448, the dequant scale."""
    pid = tl.program_id(0)
    amax = tl.maximum(tl.load(AMAX), 1e-12)
    mul = 448.0 / amax
    if pid == 0:
        tl.store(SCALE, amax / 448.0)
    base = pid.to(tl.int64) * BLOCK * ITERS
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        msk = offs < N
        x = tl.load(X + offs, mask=msk, other=0.0).to(tl.float32) * mul
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
        tl.store(Y + offs, x.to(Y.dtype.element_ty), mask=msk)


@triton.jit
def _kv_quant_kernel(K, V, K8, V8, DEQ, SC, PART, N, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """K / V (same numel, dense) -> e4m3 with the delayed scales DEQ[4] / DEQ[5] (saturating; SC[1], SC[2] <- them,
    the scales of this step's copies) and this step's amax partials: PART[pid] (K), PART[nprog + pid] (V)."""
    pid = tl.program_id(0)
    kd = tl.load(DEQ + 4)
    vd = tl.load(DEQ + 5)
    if pid == 0:
        tl.store(SC + 1, kd)
        tl.store(SC + 2, vd)
    km = 1.0 / kd
    vm = 1.0 / vd
    base = pid.to(tl.int64) * BLOCK * ITERS
    ka = tl.zeros([BLOCK], dtype=tl.float32)
    va = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        msk = offs < N
        x = tl.load(K + offs, mask=msk, other=0.0).to(tl.float32)
        ka = tl.maximum(ka, tl.abs(x))
        tl.store(K8 + offs, (x * km).to(K8.dtype.element_ty), mask=msk)
        y = tl.load(V + offs, mask=msk, other=0.0).to(tl.float32)
        va = tl.maximum(va, tl.abs(y))
        tl.store(V8 + offs, (y * vm).to(V8.dtype.element_ty), mask=msk)
    tl.store(PART + pid, tl.max(ka, 0))
    tl.store(PART + tl.num_programs(0) + pid, tl.max(va, 0))


@triton.jit
def _fin_kernel(P0, N0, P1, N1, P2, N2, DEQ, I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr,
                M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr, margin, BLOCK: tl.constexpr):
    """Program i: a = max(P_i[:N_i]) (amax partials) -> DEQ[I_i] = a / 448 (mode 0) or 448 / (margin a) (mode 1),
    kept when a == 0: every delayed-scale update of a step in one launch."""
    pid = tl.program_id(0)
    if pid == 0:
        P, N = P0, N0
    elif pid == 1:
        P, N = P1, N1
    else:
        P, N = P2, N2
    m = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, N, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        m = tl.maximum(m, tl.load(P + offs, mask=offs < N, other=0.0))
    a = tl.max(m, 0)
    if pid == 0:
        idx = I0
        mode = M0
    elif pid == 1:
        idx = I1
        mode = M1
    else:
        idx = I2
        mode = M2
    if a > 0:
        if mode == 0:
            tl.store(DEQ + idx, a / 448.0)
        else:
            tl.store(DEQ + idx, 448.0 / (margin * a))


@triton.jit
def _init_ds_kernel(DEQ, SC, D: tl.constexpr):
    """First step: dS multiplier from |2^8 dS| <= 2^8 2 D amax(dO) amax(V) (amax = 448 deq)."""
    bound = 256.0 * 2.0 * D * (tl.load(DEQ + 1) * 448.0) * (tl.load(SC + 2) * 448.0)
    tl.store(DEQ + 2, 448.0 / tl.maximum(bound, 1e-30))


def _dense(t):
    """t's storage is a dense permutation (so it can be processed flat)."""
    exp = 1
    for s, n in sorted(zip(t.stride(), t.shape)):
        if n == 1:
            continue
        if s != exp:
            return False
        exp *= n
    return True


_QB, _QI = 4096, 4


def _part(n, device):
    return torch.empty((n,), dtype=torch.float32, device=device)


def _scale(part, dst, mode, margin=1.0):
    _scale_kernel[(1,)](part, part.numel(), dst, MODE=mode, margin=margin, BLOCK=1024, num_warps=4)


def _amax_into(x, dst, mode):
    """dst <- f(amax(x)) (_scale_kernel's mode)."""
    N = x.numel()
    g = triton.cdiv(N, _QB * _QI)
    part = _part(g, x.device)
    _amax_part_kernel[(g,)](x, part, N, BLOCK=_QB, ITERS=_QI, num_warps=8)
    _scale(part, dst, mode)


def quant_fp8_current(xs, scale):
    """Per-tensor current scaling of each (dense) tensor of xs; scale[i] <- its dequant scale. FP8 copies with the
    input's strides."""
    amax = torch.empty((len(xs),), dtype=torch.float32, device=xs[0].device)
    for i, x in enumerate(xs):
        _amax_into(x, amax[i:], 2)
    outs = []
    for i, x in enumerate(xs):
        N = x.numel()
        y = torch.empty_strided(x.shape, x.stride(), dtype=FP8, device=x.device)
        _quant_kernel[(triton.cdiv(N, _QB * _QI),)](x, y, amax[i:], scale[i:], N, BLOCK=_QB, ITERS=_QI, num_warps=8)
        outs.append(y)
    return outs


class Fp8AttnState:
    """Per attention layer: deq = [Q dequant scale, dO dequant scale, dS quant multiplier, -, K dequant scale,
    V dequant scale, -, -] (fp32): the delayed scales, from the amaxes the previous step's kernels recorded."""

    def __init__(self):
        self.deq = None
        self.q_init = self.do_init = self.kv_init = False

    def ensure(self, device):
        if self.deq is None:
            self.deq = torch.ones((8,), dtype=torch.float32, device=device)


# ----------------------------------------------------------------------------------------------
# forward
# ----------------------------------------------------------------------------------------------


@triton.jit
def _fp8_fwd_kernel(
    Q, Q8, K, V, O, LSE, SINK, SC, DEQ, AMAX, K16,
    sqb, sqs, sqh, s8b, s8s, s8h, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, G, sm_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, SUM_DOT: tl.constexpr, QKB: tl.constexpr,
):
    """SUM_DOT: the row sums of P as one more (WMMA) product, P8 [BLOCK_M, BLOCK_N] x ones [BLOCK_N, 16] (every
    column the sum of the e4m3 P the PV product takes), instead of a VALU sum tree per tile."""
    nmb = tl.cdiv(S, BLOCK_M)
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * H)
    pid_m = nmb - 1 - pid // (H * nhb)
    h = pid % H
    b = ((pid // H) % nhb).to(tl.int64)
    hk = h // G
    q_lo = pid_m * BLOCK_M
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q_deq = tl.load(DEQ)
    if pid == 0:
        tl.store(SC, q_deq)
    if QKB:  # S = Q K^T from the bf16 Q / K (K16: K's strides)
        qk_scale = sm_scale * 1.4426950408889634
    else:
        qk_scale = sm_scale * 1.4426950408889634 * q_deq * tl.load(SC + 1)
    v_scale = tl.load(SC + 2)

    # Q: bf16 -> delayed-scaled e4m3 (saturating), its amax for the next step, the FP8 copy for the backward
    qb = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :])
    qf = qb.to(tl.float32)
    tl.store(AMAX + pid, tl.max(tl.max(tl.abs(qf), 1), 0))
    q = (qf * (1.0 / q_deq)).to(Q8.dtype.element_ty)
    tl.store(Q8 + b * s8b + h * s8h + offs_m[:, None] * s8s + offs_d[None, :], q)
    if QKB:
        q = qb
        k_base = K16 + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    else:
        k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]

    # m_i carries the 2^8 P pre-scale: p = exp2(s - m) = 2^8 exp2(s - m_true); l and acc are both scaled
    if HAS_SINK:
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) + tl.load(SINK + h).to(tl.float32) * 1.4426950408889634 - 8.0
        l_i = tl.full([BLOCK_M], 256.0, dtype=tl.float32)
    else:
        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    if SUM_DOT:
        ones = tl.full([BLOCK_N, 16], 1.0, dtype=tl.float32).to(V.dtype.element_ty)
        lacc = tl.zeros([BLOCK_M, 16], dtype=tl.float32) + l_i[:, None]

    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        for start_n in range(lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt)
            cols = start_n + offs_n
            ok = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] >= offs_m[:, None] - WIN)
            s = tl.where(ok, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
            v = tl.load(v_base + start_n * svs)
            p8 = p.to(v.dtype)
            if SUM_DOT:
                lacc = lacc * alpha[:, None] + tl.dot(p8, ones)
            else:
                l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p8, v)
            m_i = m_new
    else:
        for start_n in range(0, q_lo, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt)
            m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
            v = tl.load(v_base + start_n * svs)
            p8 = p.to(v.dtype)
            if SUM_DOT:
                lacc = lacc * alpha[:, None] + tl.dot(p8, ones)
            else:
                l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p8, v)
            m_i = m_new
        for start_n in range(q_lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt)
            cols = start_n + offs_n
            s = tl.where(cols[None, :] <= offs_m[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
            v = tl.load(v_base + start_n * svs)
            p8 = p.to(v.dtype)
            if SUM_DOT:
                lacc = lacc * alpha[:, None] + tl.dot(p8, ones)
            else:
                l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p8, v)
            m_i = m_new

    if SUM_DOT:
        l_i = tl.max(lacc, 1)
    acc = acc * (v_scale / l_i)[:, None]
    tl.store(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + (b * H + h) * S + offs_m, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


@triton.jit
def _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale, lo, hi,
                      WIN: tl.constexpr, MASK: tl.constexpr, BLOCK_N: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        kt = tl.load(k_base + start_n * sks)
        s = tl.dot(q, kt)
        if MASK:
            cols = start_n + offs_n
            if WIN >= 0:
                ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
            else:
                ok = cols[None, :] <= rows[:, None]
            s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale - 8.0)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(tl.fma(s, qk_scale, -m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + start_n * svs)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return m_i, l_i, acc


@triton.jit
def _fp8_swa_fwd_packed_kernel(
    Q, Q8, K, V, O, LSE, SINK, SC, DEQ, AMAX,
    sqb, sqs, sqh, s8b, s8s, s8h, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, sm_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    """Sliding-window forward, GQA-packed (as gptoss_swa_packed): BR query rows of the G q heads of one kv head."""
    pid_m = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q_deq = tl.load(DEQ)
    if (pid_m == 0) & (hk == 0) & (b == 0):
        tl.store(SC, q_deq)
    qk_scale = sm_scale * 1.4426950408889634 * q_deq * tl.load(SC + 1)
    v_scale = tl.load(SC + 2)
    qf = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :]).to(tl.float32)
    tl.store(AMAX + (b * tl.num_programs(1) + hk) * tl.num_programs(0) + pid_m, tl.max(tl.max(tl.abs(qf), 1), 0))
    q = tl.minimum(tl.maximum(qf * (1.0 / q_deq), -448.0), 448.0).to(Q8.dtype.element_ty)
    tl.store(Q8 + b * s8b + rows[:, None] * s8s + h[:, None] * s8h + offs_d[None, :], q)
    k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]
    if HAS_SINK:
        m_i = tl.load(SINK + h).to(tl.float32) * 1.4426950408889634 - 8.0
        l_i = tl.full([G * BR], 256.0, dtype=tl.float32)
    else:
        m_i = tl.full([G * BR], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([G * BR], dtype=tl.float32)
    acc = tl.zeros([G * BR, D], dtype=tl.float32)
    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        m_i, l_i, acc = _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                          lo, q_lo + BR, WIN, 1, BLOCK_N)
    else:
        diag_lo = (q_lo // BLOCK_N) * BLOCK_N
        m_i, l_i, acc = _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                          0, diag_lo, WIN, 0, BLOCK_N)
        m_i, l_i, acc = _fwd_packed_steps(m_i, l_i, acc, q, k_base, v_base, sks, svs, rows, offs_n, qk_scale,
                                          diag_lo, q_lo + BR, WIN, 1, BLOCK_N)
    acc = acc * (v_scale / l_i)[:, None]
    tl.store(O + b * sob + rows[:, None] * sos + h[:, None] * soh + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + (b * H + h) * S + rows, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


# ----------------------------------------------------------------------------------------------
# backward
# ----------------------------------------------------------------------------------------------


@triton.jit
def _fp8_bwd_pre_kernel(
    O, DO, DO8, LSE, DELTA, NL, SINK, DSP, SC, DEQ, AMAX,
    sob, sos, soh, sdb, sds, sdh, s8b, s8s, s8h,
    S, H,
    HAS_SINK: tl.constexpr, BLOCK_M: tl.constexpr, D: tl.constexpr,
    QDO=None, NLD=None, TILES: tl.constexpr = False,
):
    """delta = rowsum(O dO) (bf16 inputs, fp32), the dsink partials, dO quantized with the delayed scale DEQ[1]
    (saturating; SC[3] <- it) and dO's amax for the next step."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    o = tl.load(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :]).to(tl.float32)
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]).to(tl.float32)
    delta = tl.sum(o * do, 1)
    row = (b * H + h) * S + offs_m
    # what the dK / dV / dQ kernels add in their fmas: ND = -ds_mul delta, NL = 8 - log2(e) lse (2^8 P)
    nd = -tl.load(DEQ + 2) * delta
    tl.store(DELTA + row, nd)
    lse = tl.load(LSE + row)
    nl = 8.0 - lse * 1.4426950408889634
    tl.store(NL + row, nl)
    do_deq = tl.load(DEQ + 1)
    if (pid_m == 0) & (h == 0) & (b == 0):
        tl.store(SC + 3, do_deq)
    tl.store(AMAX + (b * H + h) * tl.num_programs(0) + pid_m, tl.max(tl.max(tl.abs(do), 1), 0))
    d8 = tl.minimum(tl.maximum(do * (1.0 / do_deq), -448.0), 448.0)
    tl.store(DO8 + b * s8b + h * s8h + offs_m[:, None] * s8s + offs_d[None, :], d8.to(DO8.dtype.element_ty))
    if TILES:
        # GPTOSS_FP8_ATTN_FUSED_PRE: the Gluon dK / dV operand tiles (gptoss_fp8_attn_gluon.qdo_tiles / nld_tiles
        # layouts; G = 8 q heads per kv head): tile t = position // 8, row m = (position % 8) 8 + h % 8;
        # rows 128-191 dO, 192-255 dO^T of QDO [B, HK, S / 8, 256, 64], NLD [B, HK, S / 8, 2, 64] = (nl, nd)
        hk = h // 8
        tt = offs_m // 8
        mt = (offs_m % 8) * 8 + h % 8
        tb = QDO + ((b * (H // 8) + hk) * (S // 8) + tt) * (256 * 64)
        q8v = d8.to(QDO.dtype.element_ty)
        tl.store(tb[:, None] + (128 + mt)[:, None] * 64 + offs_d[None, :], q8v)
        tl.store(tb[:, None] + (192 + offs_d)[None, :] * 64 + mt[:, None], q8v)
        nb = NLD + ((b * (H // 8) + hk) * (S // 8) + tt) * 128 + mt
        tl.store(nb, nl)
        tl.store(nb + 64, nd)
    if HAS_SINK:
        p = tl.exp(tl.load(SINK + h).to(tl.float32) - lse)
        nmb = tl.cdiv(S, BLOCK_M)
        tl.store(DSP + (b * H + h) * nmb + pid_m, -tl.sum(p * delta, 0))


@triton.jit
def _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                sqs, sds, qk_scale, dp_scale, ds_mul, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr,
                BLOCK_M: tl.constexpr):
    for start_m in range(lo, hi, BLOCK_M):
        qt = tl.load(q_base + start_m * sqs)
        rows = start_m + offs_m
        nl = tl.load(LSE + row_base + rows)  # 8 - log2(e) lse
        pt = tl.math.exp2(tl.fma(tl.dot(k, qt), qk_scale, nl[None, :]))  # 2^8 P^T
        if MASK:
            if WIN >= 0:
                ok = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] >= rows[None, :] - WIN)
            else:
                ok = offs_n[:, None] <= rows[None, :]
            pt = tl.where(ok, pt, 0.0)
        do = tl.load(do_base + start_m * sds)
        dv += tl.dot(pt.to(do.dtype), do)
        nd = tl.load(DELTA + row_base + rows)  # -ds_mul delta
        # 2^8 ds_mul dS^T; the e4m3 cast saturates (gfx1250 v_cvt_scalef32_pk8_fp8_f32)
        d8 = pt * tl.fma(tl.dot(v, tl.load(dot_base + start_m * sds)), dp_scale, nd[None, :])
        dk += tl.dot(d8.to(do.dtype), tl.load(qn_base + start_m * sqs))
    return dk, dv


@triton.jit
def _fp8_bwd_dkdv_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV, SC, DEQ,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh,
    sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
    S, H, G, sm_scale,
    WIN: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    pid = tl.program_id(0)
    HK = H // G
    nnb = tl.cdiv(S, BLOCK_N)
    nhb = tl.num_programs(0) // (nnb * HK)
    pid_n = pid // (HK * nhb)
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    n_lo = pid_n * BLOCK_N
    offs_n = n_lo + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)  # dS quant multiplier (delayed)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul  # dS is formed directly in its quantized units

    k = tl.load(K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :])
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)

    m_start = (n_lo // BLOCK_M) * BLOCK_M
    m_diag_end = tl.minimum(((n_lo + BLOCK_N + BLOCK_M - 1) // BLOCK_M) * BLOCK_M, S)  # whole kv block visible after
    if WIN >= 0:
        m_end = tl.minimum(n_lo + BLOCK_N + WIN, S)
        m_end = ((m_end + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    else:
        m_end = S

    for g in range(0, G):
        h = hk * G + g
        q_base = Q + b * sqb + h * sqh + offs_d[:, None] + offs_m[None, :] * sqs  # Q^T [D, BM]
        qn_base = Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :]  # Q [BM, D]
        do_base = DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]  # dO [BM, D]
        dot_base = DO + b * sdb + h * sdh + offs_d[:, None] + offs_m[None, :] * sds  # dO^T [D, BM]
        row_base = (b * H + h) * S
        if WIN >= 0:
            dk, dv = _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                                 sqs, sds, qk_scale, dp_scale, ds_mul, m_start, m_end, WIN, 1, BLOCK_M)
        else:
            # the q blocks crossing the diagonal (masked), then the rest (no mask)
            dk, dv = _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                                 sqs, sds, qk_scale, dp_scale, ds_mul, m_start, m_diag_end, WIN, 1, BLOCK_M)
            dk, dv = _dkdv_steps(dk, dv, k, v, q_base, qn_base, do_base, dot_base, LSE, DELTA, row_base, offs_m, offs_n,
                                 sqs, sds, qk_scale, dp_scale, ds_mul, m_diag_end, m_end, WIN, 0, BLOCK_M)

    dk = dk * (sm_scale * s_q / (ds_mul * 256.0))
    dv = dv * (s_do / 256.0)
    tl.store(DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdks + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + b * sdvb + hk * sdvh + offs_n[:, None] * sdvs + offs_d[None, :], dv.to(DV.dtype.element_ty))


@triton.jit
def _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs, offs_n, offs_d,
                       qk_scale, dp_scale, ds_mul, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr, G: tl.constexpr,
                       BR: tl.constexpr, ONE_LOAD: tl.constexpr, Q16, QKB: tl.constexpr):
    hm = hk * G + offs % G
    for start_m in range(lo, hi, BR):
        rows = start_m + offs // G
        qrow = Q + b * sqb + rows * sqs + hm * sqh
        dorow = DO + b * sdb + rows * sds + hm * sdh
        r = (b * H + hm) * S + rows
        if QKB:  # S^T from the bf16 K / Q (k: bf16 here)
            qt = tl.load((Q16 + b * sqb + rows * sqs + hm * sqh)[None, :] + offs_d[:, None])
        elif ONE_LOAD:  # each Q / dO tile read once, its transpose from the same registers / LDS
            qm = tl.load(qrow[:, None] + offs_d[None, :])  # Q [M, D]
            qt = tl.trans(qm)
        else:
            qt = tl.load(qrow[None, :] + offs_d[:, None])  # Q^T [D, M]
        nl = tl.load(LSE + r)  # 8 - log2(e) lse
        pt = tl.math.exp2(tl.fma(tl.dot(k, qt), qk_scale, nl[None, :]))  # 2^8 P^T [BN, M]
        if MASK:
            if WIN >= 0:
                ok = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] >= rows[None, :] - WIN)
            else:
                ok = offs_n[:, None] <= rows[None, :]
            pt = tl.where(ok, pt, 0.0)
        do = tl.load(dorow[:, None] + offs_d[None, :])  # [M, D]
        dv += tl.dot(pt.to(do.dtype), do)
        nd = tl.load(DELTA + r)  # -ds_mul delta
        # V dO^T [BN, M]; 2^8 ds_mul dS^T, the e4m3 cast saturates
        if ONE_LOAD and not QKB:
            dot_ = tl.trans(do)
        else:
            dot_ = tl.load(dorow[None, :] + offs_d[:, None])
            qm = tl.load(qrow[:, None] + offs_d[None, :])
        d8 = pt * tl.fma(tl.dot(v, dot_), dp_scale, nd[None, :])
        dk += tl.dot(d8.to(do.dtype), qm)
    return dk, dv


@triton.jit
def _fp8_bwd_dkdv_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV, SC, DEQ, Q16, K16,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh,
    sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
    S, H, sm_scale,
    WIN: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    ONE_LOAD: tl.constexpr, QKB: tl.constexpr,
):
    """dK / dV of BLOCK_N keys of one kv head, GQA-packed: each step takes BR query rows of all G q heads (M = G BR
    rows, row m: query start + m // G, head hk G + m % G), so the P^T dO and dS^T Q dots reduce over M (>= 64, the
    FP8 WMMA K) and K / V are read once per kv block."""
    # kv-block major, largest work first (kv block 0 sees every query)
    pid = tl.program_id(0)
    HK = H // G
    nnb = tl.cdiv(S, BLOCK_N)
    nhb = tl.num_programs(0) // (nnb * HK)
    pid_n = pid // (HK * nhb)
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    n_lo = pid_n * BLOCK_N
    offs_n = n_lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    offs = tl.arange(0, G * BR)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul
    if QKB:
        qk_scale = sm_scale * 1.4426950408889634
        k = tl.load(K16 + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    else:
        k = tl.load(K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :])
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    lo = (n_lo // BR) * BR
    diag_end = tl.minimum(((n_lo + BLOCK_N + BR - 1) // BR) * BR, S)
    if WIN >= 0:
        hi = tl.minimum(((n_lo + BLOCK_N + WIN + BR - 1) // BR) * BR, S)
        dk, dv = _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs,
                                    offs_n, offs_d, qk_scale, dp_scale, ds_mul, lo, hi, WIN, 1, G, BR, ONE_LOAD, Q16, QKB)
    else:
        dk, dv = _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs,
                                    offs_n, offs_d, qk_scale, dp_scale, ds_mul, lo, diag_end, WIN, 1, G, BR, ONE_LOAD, Q16, QKB)
        dk, dv = _dkdv_packed_steps(dk, dv, k, v, Q, DO, LSE, DELTA, b, hk, H, S, sqb, sqs, sqh, sdb, sds, sdh, offs,
                                    offs_n, offs_d, qk_scale, dp_scale, ds_mul, diag_end, S, WIN, 0, G, BR, ONE_LOAD, Q16, QKB)
    dk = dk * (sm_scale * s_q / (ds_mul * 256.0))
    dv = dv * (s_do / 256.0)
    tl.store(DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdks + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + b * sdvb + hk * sdvh + offs_n[:, None] * sdvs + offs_d[None, :], dv.to(DV.dtype.element_ty))


@triton.jit
def _fp8_bwd_dq_kernel(
    Q, K, V, DO, LSE, DELTA, DQ, SC, DEQ, AMAX,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, G, sm_scale,
    WIN: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    nmb = tl.cdiv(S, BLOCK_M)
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * H)
    pid_m = nmb - 1 - pid // (H * nhb)
    h = pid % H
    b = ((pid // H) % nhb).to(tl.int64)
    hk = h // G
    q_lo = pid_m * BLOCK_M
    offs_m = q_lo + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul

    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :])
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :])
    row = (b * H + h) * S + offs_m
    nl = tl.load(LSE + row)
    nd = tl.load(DELTA + row)
    kt_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    vt_base = V + b * svb + hk * svh + offs_d[:, None] + offs_n[None, :] * svs  # V^T [D, BN]
    kn_base = K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    dsmax = tl.zeros([BLOCK_M], dtype=tl.float32)

    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
    else:
        # off-diagonal kv blocks: no mask
        for start_n in range(0, q_lo, BLOCK_N):
            kt = tl.load(kt_base + start_n * sks)
            vt = tl.load(vt_base + start_n * svs)
            p = tl.math.exp2(tl.fma(tl.dot(q, kt), qk_scale, nl[:, None]))
            ds = p * tl.fma(tl.dot(do, vt), dp_scale, nd[:, None])
            dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
            dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
        lo = q_lo
    for start_n in range(lo, q_lo + BLOCK_M, BLOCK_N):
        kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        p = tl.math.exp2(tl.fma(tl.dot(q, kt), qk_scale, nl[:, None]))
        cols = start_n + offs_n
        if WIN >= 0:
            ok = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] >= offs_m[:, None] - WIN)
        else:
            ok = cols[None, :] <= offs_m[:, None]
        p = tl.where(ok, p, 0.0)
        ds = p * tl.fma(tl.dot(do, vt), dp_scale, nd[:, None])
        dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
        dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))

    # amax of 2^8 dS (unscaled by ds_mul) for the next step's multiplier
    tl.store(AMAX + pid, tl.max(dsmax, 0) / ds_mul)
    dq = dq * (sm_scale * s_k / (ds_mul * 256.0))
    tl.store(DQ + b * sdqb + h * sdqh + offs_m[:, None] * sdqs + offs_d[None, :], dq.to(DQ.dtype.element_ty))


@triton.jit
def _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd, qk_scale,
                     dp_scale, lo, hi, WIN: tl.constexpr, MASK: tl.constexpr, BLOCK_N: tl.constexpr,
                     ONE_LOAD: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        if ONE_LOAD:
            kn = tl.load(kn_base + start_n * sks)
            kt = tl.trans(kn)
        else:
            kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        p = tl.math.exp2(tl.fma(tl.dot(q, kt), qk_scale, nl[:, None]))
        if MASK:
            cols = start_n + offs_n
            if WIN >= 0:
                ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
            else:
                ok = cols[None, :] <= rows[:, None]
            p = tl.where(ok, p, 0.0)
        ds = p * tl.fma(tl.dot(do, vt), dp_scale, nd[:, None])
        dsmax = tl.maximum(dsmax, tl.max(tl.abs(ds), 1))
        if not ONE_LOAD:
            kn = tl.load(kn_base + start_n * sks)
        dq += tl.dot(ds.to(kn.dtype), kn)
    return dq, dsmax


@triton.jit
def _fp8_bwd_dq_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DQ, SC, DEQ, AMAX, Q16, K16,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, sm_scale,
    WIN: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    ONE_LOAD: tl.constexpr, QKB: tl.constexpr,
):
    """dQ of BR query rows of the G q heads of one kv head (M = G BR rows, row m: query q_lo + m // G, head
    hk G + m % G): each K / V tile is read once for the G heads."""
    nmb = tl.cdiv(S, BR)
    HK = H // G
    pid = tl.program_id(0)
    nhb = tl.num_programs(0) // (nmb * HK)
    pid_m = nmb - 1 - pid // (HK * nhb)  # heaviest q blocks first
    hk = pid % HK
    b = ((pid // HK) % nhb).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    s_q = tl.load(SC)
    s_k = tl.load(SC + 1)
    s_v = tl.load(SC + 2)
    s_do = tl.load(SC + 3)
    ds_mul = tl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul
    if QKB:  # S from the bf16 Q / K
        qk_scale = sm_scale * 1.4426950408889634
        q = tl.load(Q16 + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :])
    else:
        q = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :])
    do = tl.load(DO + b * sdb + rows[:, None] * sds + h[:, None] * sdh + offs_d[None, :])
    r = (b * H + h) * S + rows
    nl = tl.load(LSE + r)  # 8 - log2(e) lse
    nd = tl.load(DELTA + r)  # -ds_mul delta
    if QKB:
        kt_base = K16 + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN] (bf16)
    else:
        kt_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    vt_base = V + b * svb + hk * svh + offs_d[:, None] + offs_n[None, :] * svs  # V^T [D, BN]
    kn_base = K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([G * BR, D], dtype=tl.float32)
    dsmax = tl.zeros([G * BR], dtype=tl.float32)
    diag_lo = (q_lo // BLOCK_N) * BLOCK_N  # kv tiles from here on cross the diagonal
    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        dq, dsmax = _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd,
                                     qk_scale, dp_scale, lo, q_lo + BR, WIN, 1, BLOCK_N, ONE_LOAD)
    else:
        dq, dsmax = _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd,
                                     qk_scale, dp_scale, 0, diag_lo, WIN, 0, BLOCK_N, ONE_LOAD)
        dq, dsmax = _dq_packed_steps(dq, dsmax, q, do, kt_base, vt_base, kn_base, sks, svs, rows, offs_n, nl, nd,
                                     qk_scale, dp_scale, diag_lo, q_lo + BR, WIN, 1, BLOCK_N, ONE_LOAD)
    tl.store(AMAX + pid, tl.max(dsmax, 0) / ds_mul)
    dq = dq * (sm_scale * s_k / (ds_mul * 256.0))
    tl.store(DQ + b * sdqb + rows[:, None] * sdqs + h[:, None] * sdqh + offs_d[None, :], dq.to(DQ.dtype.element_ty))


# ----------------------------------------------------------------------------------------------
# host
# ----------------------------------------------------------------------------------------------


def supported(q, k, v, causal, window_size, dropout_p=0.0) -> Optional[str]:
    r = _bf16_supported(q, k, v, causal, window_size, dropout_p)
    if r is not None:
        return r
    if q.dtype != torch.bfloat16:
        return "dtype"
    return None


def _empty_bf16_like(t, dtype):
    b, s, h, d = t.shape
    if t.stride(0) < t.stride(1):
        return torch.empty((s, b, h, d), dtype=dtype, device=t.device).permute(1, 0, 2, 3)
    return torch.empty((b, s, h, d), dtype=dtype, device=t.device)


def fp8_attn_fwd(q, k, v, sink, sm_scale, window_size, st, out_sbhd=False):
    """Returns o (bf16), lse, q8 / k8 / v8 and sc = [Q, K, V, dO] dequant scales (dO's filled by the backward)."""
    b, s, h, d = q.shape
    hk = k.shape[2]
    win = _win(window_size)
    dev = q.device
    # [GLUON_FWD_WS] begin
    if GLUON_FWD_WS and KV_DELAYED and not QK_BF16 and SUM_DOT and q.dtype == torch.bfloat16:
        from primus_turbo.gluon.attention import gptoss_fp8_attn_fwd_ws_gluon as _glws

        if _glws.supported(b, s, h, hk, d, win, dev):
            return _glws.fwd(q, k, v, sink, sm_scale, st, out_sbhd)
    # [GLUON_FWD_WS] end
    # [GLUON_FWD] begin
    if GLUON_FWD and KV_DELAYED and not QK_BF16 and k.stride() == v.stride():
        from primus_turbo.gluon.attention import gptoss_fp8_attn_fwd_gluon as _glf

        if _glf.supported(b, s, h, hk, d, win):
            return _glf.fwd(q, k, v, sink, sm_scale, st, out_sbhd)
    # [GLUON_FWD] end
    st.ensure(dev)
    if not _dense(q):
        q = q.contiguous()
    if not st.q_init:  # first step: current scaling for Q
        _amax_into(q, st.deq[0:], 0)
        st.q_init = True
    sc = torch.empty((4,), dtype=torch.float32, device=dev)
    k = k if _dense(k) else k.contiguous()
    v = v if _dense(v) else v.contiguous()
    kvpart = None
    if KV_DELAYED and k.stride() == v.stride():
        if not st.kv_init:  # first step: current scaling for K / V
            _amax_into(k, st.deq[4:], 0)
            _amax_into(v, st.deq[5:], 0)
            st.kv_init = True
        k8 = torch.empty_strided(k.shape, k.stride(), dtype=FP8, device=dev)
        v8 = torch.empty_strided(v.shape, v.stride(), dtype=FP8, device=dev)
        nkv = k.numel()
        gkv = triton.cdiv(nkv, _QB * _QI)
        kvpart = _part(2 * gkv, dev)
        _kv_quant_kernel[(gkv,)](k, v, k8, v8, st.deq, sc, kvpart, nkv, BLOCK=_QB, ITERS=_QI, num_warps=8)
    else:
        k8, v8 = quant_fp8_current([k, v], sc[1:])
    q8 = torch.empty_strided(q.shape, q.stride(), dtype=FP8, device=dev)
    o = _empty_like_layout(q)
    if out_sbhd and o.is_contiguous() and b > 1:
        o = torch.empty((s, b, h, d), dtype=q.dtype, device=dev).permute(1, 0, 2, 3)
    lse = torch.empty((b, h, s), dtype=torch.float32, device=dev)
    sink_t = sink if sink is not None else lse
    g = h // hk
    qkb = False
    br, bn_p, nw_p, ns_p = CFG["fwd_win_packed" if win >= 0 else "fwd_full_packed"]
    if (win < 0 or SWA_PACKED_FWD) and br > 0 and g & (g - 1) == 0 and s % br == 0 and s % bn_p == 0:
        part = _part(s // br * hk * b, dev)
        _fp8_swa_fwd_packed_kernel[(s // br, hk, b)](
            q, q8, k8, v8, o, lse, sink_t, sc, st.deq, part,
            q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
            k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            s, h, sm_scale,
            WIN=win, HAS_SINK=sink is not None, G=g, BR=br, BLOCK_N=bn_p, D=d, num_warps=nw_p, num_stages=ns_p, **_wpe('fwd', win),
        )
    else:
        bm, bn, nw, ns = CFG["fwd_win" if win >= 0 else "fwd_full"]
        qkb = QK_BF16 and win < 0 and kvpart is not None and q.stride() == q8.stride()
        part = _part(s // bm * h * b, dev)
        _fp8_fwd_kernel[(s // bm * h * b,)](
            q, q8, k8, v8, o, lse, sink_t, sc, st.deq, part, k,
            q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
            k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            s, h, h // hk, sm_scale,
            WIN=win, HAS_SINK=sink is not None, BLOCK_M=bm, BLOCK_N=bn, D=d, SUM_DOT=SUM_DOT, QKB=qkb, num_warps=nw, num_stages=ns, **_wpe('fwd', win),
        )
    if kvpart is not None:  # the next step's Q, K, V scales
        _fin_kernel[(3,)](part, part.numel(), kvpart, gkv, kvpart[gkv:], gkv, st.deq, I0=0, I1=4, I2=5,
                          M0=0, M1=0, M2=0, margin=1.0, BLOCK=1024, num_warps=4)
    else:
        _scale(part, st.deq[0:], 0)  # the next step's Q scale
    return o, lse, q8, k8, v8, sc, (q, k) if qkb else None


def fp8_attn_bwd(do, q8, k8, v8, o, lse, sc, sink, sm_scale, window_size, st, qk16=None, pre_tiles=None):
    b, s, h, d = q8.shape
    hk = k8.shape[2]
    win = _win(window_size)
    dev = q8.device
    if do.stride(-1) != 1 or not _dense(do):
        do = do.contiguous()
    if not st.do_init:  # first step: current scaling for dO, the bound for dS
        _amax_into(do, st.deq[1:], 0)
        _init_ds_kernel[(1,)](st.deq, sc, D=d)
        st.do_init = True
    do8 = torch.empty_strided(do.shape, do.stride(), dtype=FP8, device=dev)
    delta = torch.empty_like(lse)  # ND
    nl = torch.empty_like(lse)
    has_sink = sink is not None
    nmb = s // PRE_BM
    dsp = torch.empty((b, h, nmb), dtype=torch.float32, device=dev) if has_sink else delta
    dopart = _part(nmb * h * b, dev)
    tiled = {}
    if pre_tiles is not None and GLUON_BWD and qk16 is None and PRE_BM % 8 == 0:
        from primus_turbo.gluon.attention import gptoss_fp8_attn_gluon as _gl

        if _gl.supported(b, s, h, hk, d, _win(window_size), dev):
            nld = torch.empty((b, hk, s // 8, 2, 64), dtype=torch.float32, device=dev)
            tiled = dict(QDO=pre_tiles[0], NLD=nld, TILES=True)
    _fp8_bwd_pre_kernel[(nmb, h, b)](
        o, do, do8, lse, delta, nl, sink if has_sink else lse, dsp, sc, st.deq, dopart,
        o.stride(0), o.stride(1), o.stride(2), do.stride(0), do.stride(1), do.stride(2),
        do8.stride(0), do8.stride(1), do8.stride(2),
        s, h, HAS_SINK=has_sink, BLOCK_M=PRE_BM, D=d, num_warps=PRE_WARPS, **tiled,
    )
    dq = _empty_bf16_like(q8, o.dtype)
    dk = _empty_bf16_like(k8, o.dtype)
    dv = _empty_bf16_like(v8, o.dtype)
    g = h // hk
    q16, k16 = qk16 if qk16 is not None else (q8, k8)
    qkb = qk16 is not None
    if GLUON_BWD and not qkb:
        from primus_turbo.gluon.attention import gptoss_fp8_attn_gluon as _gl

        if tiled:
            dspart = _gl.bwd_tiled(q8, do8, k8, v8, nl, delta, dq, dk, dv, sc, st.deq, sm_scale, tiled["QDO"],
                                   tiled["NLD"], pre_tiles[1])
            del tiled, pre_tiles
            _fin_kernel[(2,)](dopart, dopart.numel(), dspart, dspart.numel(), dspart, 0, st.deq, I0=1, I1=2, I2=7,
                              M0=0, M1=1, M2=0, margin=DS_MARGIN, BLOCK=1024, num_warps=4)
            dsink = dsp.sum(dim=(0, 2)).to(sink.dtype) if has_sink else None
            return dq, dk, dv, dsink
        if _gl.supported(b, s, h, hk, d, win, dev):
            dspart = _gl.bwd(q8, do8, k8, v8, nl, delta, dq, dk, dv, sc, st.deq, sm_scale)
            _fin_kernel[(2,)](dopart, dopart.numel(), dspart, dspart.numel(), dspart, 0, st.deq, I0=1, I1=2, I2=7,
                              M0=0, M1=1, M2=0, margin=DS_MARGIN, BLOCK=1024, num_warps=4)
            dsink = dsp.sum(dim=(0, 2)).to(sink.dtype) if has_sink else None
            return dq, dk, dv, dsink
    pk = CFG["dkdv_packed_win" if win >= 0 else "dkdv_packed_full"]
    if pk[0] > 0 and g & (g - 1) == 0 and s % pk[0] == 0 and s % pk[1] == 0:
        br, bn, nw, ns = pk
        _fp8_bwd_dkdv_packed_kernel[(s // bn * hk * b,)](
            q8, k8, v8, do8, nl, delta, dk, dv, sc, st.deq, q16, k16,
            q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
            v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
            s, h, sm_scale,
            WIN=win, G=g, BR=br, BLOCK_N=bn, D=d, ONE_LOAD=ONE_LOAD_DKDV, QKB=qkb, num_warps=nw, num_stages=ns, **_wpe('dkdv', win),
        )
    else:
      assert not qkb, "GPTOSS_FP8_ATTN_QK_BF16 needs the packed dK / dV kernel"
      bm, bn, nw, ns = CFG["dkdv_win" if win >= 0 else "dkdv_full"]
      _fp8_bwd_dkdv_kernel[(s // bn * hk * b,)](
        q8, k8, v8, do8, nl, delta, dk, dv, sc, st.deq,
        q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
        v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        s, h, h // hk, sm_scale,
        WIN=win, BLOCK_M=bm, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    pq = CFG["dq_packed_win" if win >= 0 else "dq_packed_full"]
    if pq[0] > 0 and g & (g - 1) == 0 and s % pq[0] == 0 and s % pq[1] == 0 and pq[0] % 1 == 0:
        br, bn, nw, ns = pq
        dspart = _part(s // br * hk * b, dev)
        _fp8_bwd_dq_packed_kernel[(s // br * hk * b,)](
            q8, k8, v8, do8, nl, delta, dq, sc, st.deq, dspart, q16, k16,
            q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
            v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2),
            s, h, sm_scale,
            WIN=win, G=g, BR=br, BLOCK_N=bn, D=d, ONE_LOAD=ONE_LOAD_DQ, QKB=qkb, num_warps=nw, num_stages=ns, **_wpe('dq', win),
        )
    else:
      assert not qkb, "GPTOSS_FP8_ATTN_QK_BF16 needs the packed dQ kernel"
      bm, bn, nw, ns = CFG["dq_win" if win >= 0 else "dq_full"]
      dspart = _part(s // bm * h * b, dev)
      _fp8_bwd_dq_kernel[(s // bm * h * b,)](
        q8, k8, v8, do8, nl, delta, dq, sc, st.deq, dspart,
        q8.stride(0), q8.stride(1), q8.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
        v8.stride(0), v8.stride(1), v8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        s, h, h // hk, sm_scale,
        WIN=win, BLOCK_M=bm, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    # the next step's dO scale and dS multiplier
    _fin_kernel[(2,)](dopart, dopart.numel(), dspart, dspart.numel(), dspart, 0, st.deq, I0=1, I1=2, I2=7,
                      M0=0, M1=1, M2=0, margin=DS_MARGIN, BLOCK=1024, num_warps=4)
    dsink = dsp.sum(dim=(0, 2)).to(sink.dtype) if has_sink else None
    return dq, dk, dv, dsink


_DEBUG = os.environ.get("GPTOSS_FP8_ATTN_DEBUG", "0") == "1"
_SEEN = set()


def _dbg(tag, **ts):
    if not _DEBUG or tag in _SEEN:
        return
    _SEEN.add(tag)
    print(f"[gptoss_fp8_attn] {tag}: " + " ".join(f"{n}{tuple(t.shape)}/{t.stride()}/dense={_dense(t)}" for n, t in ts.items()),
          flush=True)


class GptOssSinkAttnFp8Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, sm_scale, window_size, out_sbhd, st):
        _dbg(f"fwd{window_size[0]}", q=q, k=k, v=v)
        st._pre_tiles = None
        o, lse, q8, k8, v8, sc, qk16 = fp8_attn_fwd(q, k, v, sink, sm_scale, window_size, st, out_sbhd)
        ctx.pre_tiles, st._pre_tiles = st._pre_tiles, None  # GPTOSS_FP8_ATTN_FUSED_PRE (gluon fwd ws)
        ctx.qkb = qk16 is not None
        ctx.save_for_backward(q8, k8, v8, o, lse, sc, sink, *(qk16 or ()))
        ctx.sm_scale = sm_scale
        ctx.window_size = window_size
        ctx.st = st
        return o

    @staticmethod
    def backward(ctx, do):
        q8, k8, v8, o, lse, sc, sink, *qk16 = ctx.saved_tensors
        _dbg(f"bwd{ctx.window_size[0]}", do=do, o=o)
        pre, ctx.pre_tiles = ctx.pre_tiles, None
        dq, dk, dv, dsink = fp8_attn_bwd(do, q8, k8, v8, o, lse, sc, sink, ctx.sm_scale, ctx.window_size, ctx.st,
                                         tuple(qk16) if ctx.qkb else None, pre_tiles=pre)
        return dq, dk, dv, dsink, None, None, None, None


def gptoss_sink_attn_fp8(q, k, v, sink=None, softmax_scale=None, window_size=(-1, 0), out_sbhd=False, state=None):
    """FP8 (e4m3, per-tensor scales) GPT-OSS sink attention. state: an Fp8AttnState per attention layer (the
    delayed Q / dO / dS scales); a fresh one (current scaling for this call) if None."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    return GptOssSinkAttnFp8Func.apply(
        q, k, v, sink, float(softmax_scale), tuple(int(x) for x in window_size), bool(out_sbhd),
        state if state is not None else Fp8AttnState(),
    )
