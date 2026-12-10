###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS sink attention (head dim 64, GQA, causal, optional left sliding window,
learned per-head sink logit) as dedicated Triton kernels.

Semantics match ``flash_attn_func(..., causal=True, window_size=(W, 0), sink=s)`` of the
Turbo Triton path: query i attends keys j with ``i - W <= j <= i`` (W < 0: no left bound),
and the per-head sink logit ``s_h`` (already on the softmax scale) adds ``exp(s_h)`` to the
softmax denominator with no value vector.

  * The sink is folded into the online softmax as its initial state (m = s_h, l = 1), so the
    returned LSE includes it and dq/dk/dv need no extra term.
  * dsink_h = -sum_{b,i} exp(s_h - lse_{b,h,i}) * delta_{b,h,i}, delta = rowsum(O * dO),
    computed in the backward preprocess.
  * SWA layers only visit the band of KV blocks ``[q0 - W, q0 + BLOCK_M)``.
  * GQA: the dK/dV kernel loops over the G q heads of its kv head and accumulates in fp32
    registers (no per-q-head dK/dV, no group sum).

q/k/v/o/do are ``[B, S, H, D]``-shaped with arbitrary batch/seq/head strides (unit stride on
D), so sbhd storage needs no copies. Outputs keep the memory layout of q (o) and of q/k/v
(grads).
"""

import contextlib
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
_BIG_NEG = -1.0e30


@triton.jit
def _sink_fwd_kernel(
    Q, K, V, O, LSE, SINK,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, G, qk_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    nmb = tl.cdiv(S, BLOCK_M)
    # 1-D grid, q-block major: every head's heaviest q blocks dispatch first (LPT order)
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

    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :])
    k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T tile [D, BN]
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]

    if HAS_SINK:
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) + tl.load(SINK + h).to(tl.float32) * 1.4426950408889634
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    else:
        m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        for start_n in range(lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt) * qk_scale
            cols = start_n + offs_n
            ok = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] >= offs_m[:, None] - WIN)
            s = tl.where(ok, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + start_n * svs)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
    else:
        for start_n in range(0, q_lo, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt) * qk_scale
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + start_n * svs)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        for start_n in range(q_lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(k_base + start_n * sks)
            s = tl.dot(q, kt) * qk_scale
            cols = start_n + offs_n
            s = tl.where(cols[None, :] <= offs_m[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + start_n * svs)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :], acc.to(O.dtype.element_ty))
    # natural-log LSE [B, H, S]
    tl.store(LSE + (b * H + h) * S + offs_m, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


@triton.jit
def _sink_bwd_pre_kernel(
    O, DO, LSE, DELTA, SINK, DSP,
    sob, sos, soh, sdb, sds, sdh,
    S, H,
    HAS_SINK: tl.constexpr, BLOCK_M: tl.constexpr, D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    o = tl.load(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :]).to(tl.float32)
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]).to(tl.float32)
    delta = tl.sum(o * do, 1)
    row = (b * H + h) * S + offs_m
    tl.store(DELTA + row, delta)
    if HAS_SINK:
        lse = tl.load(LSE + row)
        p = tl.exp(tl.load(SINK + h).to(tl.float32) - lse)
        nmb = tl.cdiv(S, BLOCK_M)
        tl.store(DSP + (b * H + h) * nmb + pid_m, -tl.sum(p * delta, 0))


@triton.jit
def _sink_bwd_dkdv_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh,
    sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
    S, H, G, qk_scale, sm_scale,
    WIN: tl.constexpr, LOAD_T: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    # 1-D grid, kv-block major: kv block 0 has the most q blocks, so it dispatches first (LPT order)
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

    k = tl.load(K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :])
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)

    m_start = (n_lo // BLOCK_M) * BLOCK_M  # first q block touching the diagonal
    m_diag_end = tl.minimum(((n_lo + BLOCK_N + BLOCK_M - 1) // BLOCK_M) * BLOCK_M, S)
    if WIN >= 0:
        m_end = tl.minimum(n_lo + BLOCK_N + WIN, S)  # last query that sees this kv block, +1
        m_end = ((m_end + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    else:
        m_end = S

    for g in range(0, G):
        h = hk * G + g
        q_base = Q + b * sqb + h * sqh + offs_d[:, None] + offs_m[None, :] * sqs  # Q^T tile [D, BM]
        do_base = DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]
        qn_base = Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :]  # Q [BM, D]
        dot_base = DO + b * sdb + h * sdh + offs_d[:, None] + offs_m[None, :] * sds  # dO^T [D, BM]
        row_base = (b * H + h) * S
        if WIN >= 0:
            for start_m in range(m_start, m_end, BLOCK_M):
                qt = tl.load(q_base + start_m * sqs)
                rows = start_m + offs_m
                lse2 = tl.load(LSE + row_base + rows) * 1.4426950408889634
                st = tl.dot(k, qt) * qk_scale  # [BN, BM]
                pt = tl.math.exp2(st - lse2[None, :])
                ok = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] >= rows[None, :] - WIN)
                pt = tl.where(ok, pt, 0.0)
                do = tl.load(do_base + start_m * sds)
                dv += tl.dot(pt.to(do.dtype), do)
                delta = tl.load(DELTA + row_base + rows)
                if LOAD_T:
                    dpt = tl.dot(v, tl.load(dot_base + start_m * sds))
                else:
                    dpt = tl.dot(v, tl.trans(do))
                dst = pt * (dpt - delta[None, :])
                if LOAD_T:
                    dk += tl.dot(dst.to(do.dtype), tl.load(qn_base + start_m * sqs))
                else:
                    dk += tl.dot(dst.to(do.dtype), tl.trans(qt))
        else:
            for start_m in range(m_start, m_diag_end, BLOCK_M):
                qt = tl.load(q_base + start_m * sqs)
                rows = start_m + offs_m
                lse2 = tl.load(LSE + row_base + rows) * 1.4426950408889634
                st = tl.dot(k, qt) * qk_scale
                pt = tl.math.exp2(st - lse2[None, :])
                pt = tl.where(offs_n[:, None] <= rows[None, :], pt, 0.0)
                do = tl.load(do_base + start_m * sds)
                dv += tl.dot(pt.to(do.dtype), do)
                delta = tl.load(DELTA + row_base + rows)
                if LOAD_T:
                    dpt = tl.dot(v, tl.load(dot_base + start_m * sds))
                else:
                    dpt = tl.dot(v, tl.trans(do))
                dst = pt * (dpt - delta[None, :])
                if LOAD_T:
                    dk += tl.dot(dst.to(do.dtype), tl.load(qn_base + start_m * sqs))
                else:
                    dk += tl.dot(dst.to(do.dtype), tl.trans(qt))
            for start_m in range(m_diag_end, m_end, BLOCK_M):
                qt = tl.load(q_base + start_m * sqs)
                rows = start_m + offs_m
                lse2 = tl.load(LSE + row_base + rows) * 1.4426950408889634
                st = tl.dot(k, qt) * qk_scale
                pt = tl.math.exp2(st - lse2[None, :])
                do = tl.load(do_base + start_m * sds)
                dv += tl.dot(pt.to(do.dtype), do)
                delta = tl.load(DELTA + row_base + rows)
                if LOAD_T:
                    dpt = tl.dot(v, tl.load(dot_base + start_m * sds))
                else:
                    dpt = tl.dot(v, tl.trans(do))
                dst = pt * (dpt - delta[None, :])
                if LOAD_T:
                    dk += tl.dot(dst.to(do.dtype), tl.load(qn_base + start_m * sqs))
                else:
                    dk += tl.dot(dst.to(do.dtype), tl.trans(qt))

    dk = dk * sm_scale
    tl.store(DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdks + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + b * sdvb + hk * sdvh + offs_n[:, None] * sdvs + offs_d[None, :], dv.to(DV.dtype.element_ty))


@triton.jit
def _sink_bwd_dq_kernel(
    Q, K, V, DO, LSE, DELTA, DQ, SINK, DSP,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, G, qk_scale, sm_scale,
    WIN: tl.constexpr, EXACT_DSINK: tl.constexpr, LOAD_T: tl.constexpr,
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

    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqs + offs_d[None, :])
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :])
    row = (b * H + h) * S + offs_m
    lse2 = tl.load(LSE + row) * 1.4426950408889634
    delta = tl.load(DELTA + row)
    kt_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    vt_base = V + b * svb + hk * svh + offs_d[:, None] + offs_n[None, :] * svs  # V^T [D, BN]
    kn_base = K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    pdp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    if WIN >= 0:
        lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
        for start_n in range(lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(kt_base + start_n * sks)
            vt = tl.load(vt_base + start_n * svs)
            s = tl.dot(q, kt) * qk_scale
            p = tl.math.exp2(s - lse2[:, None])
            cols = start_n + offs_n
            ok = (cols[None, :] <= offs_m[:, None]) & (cols[None, :] >= offs_m[:, None] - WIN)
            p = tl.where(ok, p, 0.0)
            dp = tl.dot(do, vt)
            if EXACT_DSINK:
                pdp += p * dp
            ds = p * (dp - delta[:, None])
            if LOAD_T:
                dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
            else:
                dq += tl.dot(ds.to(q.dtype), tl.trans(kt))
    else:
        for start_n in range(0, q_lo, BLOCK_N):
            kt = tl.load(kt_base + start_n * sks)
            vt = tl.load(vt_base + start_n * svs)
            s = tl.dot(q, kt) * qk_scale
            p = tl.math.exp2(s - lse2[:, None])
            dp = tl.dot(do, vt)
            if EXACT_DSINK:
                pdp += p * dp
            ds = p * (dp - delta[:, None])
            if LOAD_T:
                dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
            else:
                dq += tl.dot(ds.to(q.dtype), tl.trans(kt))
        for start_n in range(q_lo, q_lo + BLOCK_M, BLOCK_N):
            kt = tl.load(kt_base + start_n * sks)
            vt = tl.load(vt_base + start_n * svs)
            s = tl.dot(q, kt) * qk_scale
            p = tl.math.exp2(s - lse2[:, None])
            cols = start_n + offs_n
            p = tl.where(cols[None, :] <= offs_m[:, None], p, 0.0)
            dp = tl.dot(do, vt)
            if EXACT_DSINK:
                pdp += p * dp
            ds = p * (dp - delta[:, None])
            if LOAD_T:
                dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
            else:
                dq += tl.dot(ds.to(q.dtype), tl.trans(kt))

    if EXACT_DSINK:
        # delta from the fp32 P and dP (= O.dO with O unrounded): -sum_i p_sink_i delta_i
        dex = tl.sum(pdp, 1)
        psink = tl.exp(tl.load(SINK + h).to(tl.float32) - lse2 * 0.6931471805599453)
        tl.store(DSP + (b * H + h) * nmb + pid_m, -tl.sum(psink * dex, 0))
    dq = dq * sm_scale
    tl.store(DQ + b * sdqb + h * sdqh + offs_m[:, None] * sdqs + offs_d[None, :], dq.to(DQ.dtype.element_ty))


# ----------------------------------------------------------------------------------------------
# configs: (BLOCK_M, BLOCK_N, num_warps, num_stages); env overrides "bm,bn,w,s" for sweeps
# ----------------------------------------------------------------------------------------------


def _cfg(name, default):
    v = os.environ.get(name)
    if not v:
        return default
    return tuple(int(x) for x in v.split(","))


CFG = {
    "fwd_full": _cfg("GPTOSS_ATTN_FWD_FULL", (64, 32, 2, 2)),
    "fwd_win": _cfg("GPTOSS_ATTN_FWD_WIN", (64, 32, 4, 2)),
    "dkdv_full": _cfg("GPTOSS_ATTN_DKDV_FULL", (32, 64, 2, 2)),
    "dkdv_win": _cfg("GPTOSS_ATTN_DKDV_WIN", (32, 64, 2, 2)),
    "dq_full": _cfg("GPTOSS_ATTN_DQ_FULL", (64, 32, 2, 2)),
    "dq_win": _cfg("GPTOSS_ATTN_DQ_WIN", (64, 32, 2, 2)),
}
PRE_BM = 128
_SKIP = ""
DKDV_LOAD_T = os.environ.get("GPTOSS_ATTN_DKDV_LOAD_T", "1") == "1"
DQ_LOAD_T = os.environ.get("GPTOSS_ATTN_DQ_LOAD_T", "1") == "1"
EXACT_DSINK = os.environ.get("GPTOSS_ATTN_EXACT_DSINK", "1") == "1"
# sliding-window layers on the GQA-packed kernels (gptoss_swa_packed: the G q heads of a kv head per program)
# ("1": all three; or a comma list of fwd / dkdv / dq). _SKIP (benchmarking only): "dq" / "dkdv" skips that kernel
_SWA_ENV = os.environ.get("GPTOSS_ATTN_SWA_PACKED", "0")
SWA_PACKED = {"fwd", "dkdv", "dq"} if _SWA_ENV == "1" else {x for x in _SWA_ENV.split(",") if x and x != "0"}


# sliding-window layers on the Gluon BF16 kernels (gfx1250; gluon/attention/gptoss_swa_gluon.py): forward, dQ (with the
# delta preprocess fused in) and dK / dV, all bit-identical to the Triton kernels used otherwise (o, lse, dq, dk, dv,
# dsink); takes precedence over GPTOSS_ATTN_SWA_PACKED / swa_packed for those layers
SWA_GLUON = os.environ.get("GPTOSS_ATTN_SWA_GLUON", "0") == "1"
_SWA_LOG = os.environ.get("GPTOSS_ATTN_SWA_GLUON_LOG", "0") == "1"  # print each distinct dispatch once
_SWA_SEEN = set()


def _swa_log(kind, win, *ts):
    if not _SWA_LOG or win < 0:
        return
    key = (kind,) + tuple((tuple(t.shape), t.stride(), str(t.dtype)) if hasattr(t, "stride") else t for t in ts)
    if key not in _SWA_SEEN:
        _SWA_SEEN.add(key)
        print(f"[swa-gluon] {key}", flush=True)


def _gluon(win, q, k):
    if not SWA_GLUON or win < 0:
        return None
    from primus_turbo.gluon.attention import gptoss_swa_gluon as GS

    return GS if GS.supported(q, k, win) else None


def _packed(kind, win, q, k, packed=None):
    if win < 0 or kind not in (SWA_PACKED if packed is None else packed):
        return None
    from . import gptoss_swa_packed as P

    return P if P.supported(q, k, win) else None


def supported(q, k, v, causal, window_size, dropout_p=0.0) -> Optional[str]:
    """None if these kernels take the call, else the reason."""
    if not causal:
        return "not causal"
    if dropout_p:
        return "dropout"
    if int(window_size[1]) not in (0, -1):
        return f"right window {window_size[1]}"
    if q.dim() != 4 or q.shape[-1] != 64 or k.shape[-1] != 64 or v.shape[-1] != 64:
        return "head dim != 64"
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return "dtype"
    b, s, h, _ = q.shape
    if k.shape[1] != s or v.shape[1] != s or k.shape[0] != b or h % k.shape[2] or v.shape[2] != k.shape[2]:
        return "shape (needs sq == skv, Hk | H)"
    if s % 128:
        return "seqlen % 128"
    for t in (q, k, v):
        if t.stride(-1) != 1:
            return "head dim stride"
    return None


def _win(window_size) -> int:
    w = int(window_size[0])
    return w if w >= 0 else -1


def _empty_like_layout(t):
    """Dense [B, S, H, D] tensor in t's batch/seq order: sbhd storage when t's seq stride is the larger."""
    b, s, h, d = t.shape
    if t.stride(0) < t.stride(1):
        return torch.empty((s, b, h, d), dtype=t.dtype, device=t.device).permute(1, 0, 2, 3)
    return torch.empty((b, s, h, d), dtype=t.dtype, device=t.device)


def sink_attn_fwd(q, k, v, sink, sm_scale, window_size=(-1, 0), out_sbhd=False, packed=None):
    b, s, h, d = q.shape
    hk = k.shape[2]
    win = _win(window_size)
    # o in q's memory layout (sbhd storage stays sbhd: no copy after the kernel)
    o = _empty_like_layout(q)
    if out_sbhd and o.is_contiguous() and b > 1:
        # an sbhd caller of bshd q: o in sbhd storage, which it reshapes to [S, B, H D] with no copy
        o = torch.empty((s, b, h, d), dtype=q.dtype, device=q.device).permute(1, 0, 2, 3)
    lse = torch.empty((b, h, s), dtype=torch.float32, device=q.device)
    GS = _gluon(win, q, k)
    _swa_log("fwd", win, GS is not None, q, k, o)
    if GS is not None:
        return GS.fwd(q, k, v, sink, sm_scale, win, o, lse)
    P = _packed("fwd", win, q, k, packed)
    if P is not None:
        return P.swa_fwd_packed(q, k, v, sink, sm_scale, win, o, lse)
    bm, bn, nw, ns = CFG["fwd_win" if win >= 0 else "fwd_full"]
    grid = (s // bm * h * b,)
    _sink_fwd_kernel[grid](
        q, k, v, o, lse, sink if sink is not None else lse,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
        s, h, h // hk, sm_scale * LOG2E,
        WIN=win, HAS_SINK=sink is not None, BLOCK_M=bm, BLOCK_N=bn, D=d,
        num_warps=nw, num_stages=ns,
    )
    return o, lse


def sink_attn_bwd(do, q, k, v, o, lse, sink, sm_scale, window_size=(-1, 0), packed=None):
    b, s, h, d = q.shape
    hk = k.shape[2]
    win = _win(window_size)
    if do.stride(-1) != 1:
        do = do.contiguous()
    GS = _gluon(win, q, k)
    _swa_log("bwd", win, GS is not None and GS.bwd_supported(do, o, q), sink is None or EXACT_DSINK, do, o, q)
    if GS is not None and GS.bwd_supported(do, o, q) and (sink is None or EXACT_DSINK):
        return GS.bwd(do, q, k, v, o, lse, sink, sm_scale, win, EXACT_DSINK)
    delta = torch.empty_like(lse)
    has_sink = sink is not None
    nmb = s // PRE_BM
    dsp = torch.empty((b, h, nmb), dtype=torch.float32, device=q.device) if has_sink else delta
    opts = SWA_PACKED if packed is None else packed
    # "dsink_delta" (sliding-window layers): dsink from the preprocess's delta (rowsum(O dO), O in bf16), as the
    # FlyDSL full-causal kernels do, instead of the dq kernel's fp32 P dP sums
    exact = has_sink and EXACT_DSINK and not (win >= 0 and "dsink_delta" in opts)
    _sink_bwd_pre_kernel[(nmb, h, b)](
        o, do, lse, delta, sink if has_sink else lse, dsp,
        o.stride(0), o.stride(1), o.stride(2), do.stride(0), do.stride(1), do.stride(2),
        s, h, HAS_SINK=has_sink and not exact, BLOCK_M=PRE_BM, D=d, num_warps=4,
    )
    dq = _empty_like_layout(q)
    dk = _empty_like_layout(k)
    dv = _empty_like_layout(v)
    qk_scale = sm_scale * LOG2E
    # "streams" (sliding-window layers): the dq kernel on a side stream, concurrent with the dK / dV one
    main = side = None
    if win >= 0 and "streams" in opts and not _SKIP:
        main = torch.cuda.current_stream()
        side = _side_stream(q.device, main)
        side.wait_stream(main)
    bm, bn, nw, ns = CFG["dkdv_win" if win >= 0 else "dkdv_full"]
    P = _packed("dkdv", win, q, k, packed)
    if P is not None and _SKIP != "dkdv":
        P.swa_dkdv_packed(do, q, k, v, lse, delta, dk, dv, sm_scale, win)
    elif _SKIP != "dkdv":
      _sink_bwd_dkdv_kernel[(s // bn * hk * b,)](
        q, k, v, do, lse, delta, dk, dv,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1), do.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        s, h, h // hk, qk_scale, sm_scale,
        WIN=win, LOAD_T=DKDV_LOAD_T, BLOCK_M=bm, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    if side is not None:
        for t in (q, k, v, do, lse, delta, dq, dsp):
            t.record_stream(side)
        if sink is not None:
            sink.record_stream(side)
    with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
        dsp = _bwd_dq(do, q, k, v, lse, delta, dq, sink, dsp, sm_scale, win, exact, packed)
    if side is not None:
        main.wait_stream(side)
        dsp.record_stream(main)  # (the dq kernel's own partials were allocated on the side stream)
    dsink = dsp.sum(dim=(0, 2)).to(sink.dtype) if has_sink else None
    return dq, dk, dv, dsink


_SIDE = {}


def _side_stream(device, main):
    key = (device.index, main.cuda_stream)
    st = _SIDE.get(key)
    if st is None:
        st = _SIDE[key] = torch.cuda.Stream(device=device)
    return st


def _bwd_dq(do, q, k, v, lse, delta, dq, sink, dsp, sm_scale, win, exact, packed):
    """The dq kernel (dq in place); returns the dsink partials [B, H, q blocks] (dsp, or the dq kernel's own)."""
    b, s, h, d = q.shape
    hk = k.shape[2]
    has_sink = sink is not None
    qk_scale = sm_scale * LOG2E
    P = _packed("dq", win, q, k, packed)
    if P is not None and _SKIP != "dq":
        empty = lambda shape: torch.empty(shape, dtype=torch.float32, device=q.device)  # noqa: E731
        dsp2 = P.swa_dq_packed(do, q, k, v, lse, delta, dq, sink, sm_scale, win, exact, empty)
        return dsp2 if exact else dsp
    bm, bn, nw, ns = CFG["dq_win" if win >= 0 else "dq_full"]
    if exact and bm != PRE_BM:
        dsp = torch.empty((b, h, s // bm), dtype=torch.float32, device=q.device)
    if _SKIP != "dq":
      _sink_bwd_dq_kernel[(s // bm * h * b,)](
        q, k, v, do, lse, delta, dq, sink if has_sink else lse, dsp,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1), do.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        s, h, h // hk, qk_scale, sm_scale,
        WIN=win, EXACT_DSINK=exact, LOAD_T=DQ_LOAD_T, BLOCK_M=bm, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    return dsp


class GptOssSinkAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, sm_scale, window_size, out_sbhd=False, packed=None):
        o, lse = sink_attn_fwd(q, k, v, sink, sm_scale, window_size, out_sbhd, packed)
        ctx.packed = packed
        ctx.save_for_backward(q, k, v, o, lse, sink)
        ctx.sm_scale = sm_scale
        ctx.window_size = window_size
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, sink = ctx.saved_tensors
        dq, dk, dv, dsink = sink_attn_bwd(do, q, k, v, o, lse, sink, ctx.sm_scale, ctx.window_size, ctx.packed)
        return dq, dk, dv, dsink, None, None, None, None


def gptoss_sink_attn(q, k, v, sink=None, softmax_scale=None, window_size=(-1, 0), out_sbhd=False, swa_packed=None):
    """q [B, S, H, 64], k/v [B, S, Hk, 64] (any b/s/h strides); causal; returns o [B, S, H, 64]. out_sbhd: o in sbhd
    storage (bshd q: what an sbhd caller reshapes with no copy). swa_packed: the sliding-window kernels that run
    GQA-packed (gptoss_swa_packed: a subset of fwd / dkdv / dq; None: GPTOSS_ATTN_SWA_PACKED)."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    return GptOssSinkAttnFunc.apply(
        q, k, v, sink, float(softmax_scale), tuple(int(x) for x in window_size), bool(out_sbhd),
        None if swa_packed is None else frozenset(swa_packed),
    )
