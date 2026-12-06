###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS sliding-window (band) attention, GQA-packed Triton kernels (GPTOSS_ATTN_SWA_PACKED=1).

One program takes BR query rows of all G q heads of one kv head: its M = G BR rows (row m: query row q_lo + m // G,
q head hk G + m % G) share every K / V tile of the band [q_lo - W, q_lo + BR), so the band's K / V is read once
per G heads and the dots are G times taller than one head's. The forward and the dQ kernel of the backward; the
semantics are gptoss_sink_attn's (window (W, 0): query i attends keys i - W .. i; the sink folded into the online
softmax / the exact dsink partials from fp32 P dP)."""

import triton
import triton.language as tl


@triton.jit
def _swa_fwd_packed_kernel(
    Q, K, V, O, LSE, SINK,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sob, sos, soh,
    S, H, qk_scale,
    WIN: tl.constexpr, HAS_SINK: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :])
    k_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    v_base = V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :]
    if HAS_SINK:
        m_i = tl.load(SINK + h).to(tl.float32) * 1.4426950408889634
        l_i = tl.full([G * BR], 1.0, dtype=tl.float32)
    else:
        m_i = tl.full([G * BR], -1.0e30, dtype=tl.float32)
        l_i = tl.zeros([G * BR], dtype=tl.float32)
    acc = tl.zeros([G * BR, D], dtype=tl.float32)
    lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
    for start_n in range(lo, q_lo + BR, BLOCK_N):
        kt = tl.load(k_base + start_n * sks)
        s = tl.dot(q, kt) * qk_scale
        cols = start_n + offs_n
        ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + start_n * svs)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + b * sob + rows[:, None] * sos + h[:, None] * soh + offs_d[None, :], acc.to(O.dtype.element_ty))
    tl.store(LSE + (b * H + h) * S + rows, (m_i + tl.math.log2(l_i)) * 0.6931471805599453)


@triton.jit
def _swa_dq_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DQ, SINK, DSP,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, qk_scale, sm_scale,
    WIN: tl.constexpr, EXACT_DSINK: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    q_lo = pid_m * BR
    offs = tl.arange(0, G * BR)
    rows = q_lo + offs // G
    h = hk * G + offs % G
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + b * sqb + rows[:, None] * sqs + h[:, None] * sqh + offs_d[None, :])
    do = tl.load(DO + b * sdb + rows[:, None] * sds + h[:, None] * sdh + offs_d[None, :])
    r = (b * H + h) * S + rows
    lse2 = tl.load(LSE + r) * 1.4426950408889634
    delta = tl.load(DELTA + r)
    kt_base = K + b * skb + hk * skh + offs_d[:, None] + offs_n[None, :] * sks  # K^T [D, BN]
    vt_base = V + b * svb + hk * svh + offs_d[:, None] + offs_n[None, :] * svs  # V^T [D, BN]
    kn_base = K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :]  # K [BN, D]
    dq = tl.zeros([G * BR, D], dtype=tl.float32)
    pdp = tl.zeros([G * BR], dtype=tl.float32)
    lo = (tl.maximum(q_lo - WIN, 0) // BLOCK_N) * BLOCK_N
    for start_n in range(lo, q_lo + BR, BLOCK_N):
        kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        s = tl.dot(q, kt) * qk_scale
        p = tl.math.exp2(s - lse2[:, None])
        cols = start_n + offs_n
        ok = (cols[None, :] <= rows[:, None]) & (cols[None, :] >= rows[:, None] - WIN)
        p = tl.where(ok, p, 0.0)
        dp = tl.dot(do, vt)
        if EXACT_DSINK:
            pdp += tl.sum(p * dp, 1)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
    if EXACT_DSINK:
        psink = tl.exp(tl.load(SINK + h).to(tl.float32) - lse2 * 0.6931471805599453)
        # per (b, h, q block): the G heads of the program each own BR rows (row m: head m % G), summed in registers
        part = tl.sum(tl.reshape(-psink * pdp, (BR, G)), 0)
        hg = hk * G + tl.arange(0, G)
        tl.store(DSP + (b * H + hg) * tl.num_programs(0) + pid_m, part)
    dq = dq * sm_scale
    tl.store(DQ + b * sdqb + rows[:, None] * sdqs + h[:, None] * sdqh + offs_d[None, :], dq.to(DQ.dtype.element_ty))


@triton.jit
def _swa_dkdv_packed_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
    S, H, qk_scale, sm_scale,
    WIN: tl.constexpr, G: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    """dK / dV of BLOCK_N keys of one kv head: the queries that see them ([n_lo, n_lo + BLOCK_N + WIN)) in steps of
    BR rows of all G q heads (M = G BR rows, row m: query row + m // G, head hk G + m % G), so every dot is G times
    wider than one head's and the K / V block is read once."""
    pid_n = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    n_lo = pid_n * BLOCK_N
    offs_n = n_lo + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    offs = tl.arange(0, G * BR)
    hm = hk * G + offs % G
    k = tl.load(K + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :])
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :])
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    m_end = tl.minimum(n_lo + BLOCK_N + WIN, S)
    for start_m in range(n_lo, m_end, BR):
        rows = start_m + offs // G
        qrow = Q + b * sqb + rows * sqs + hm * sqh
        dorow = DO + b * sdb + rows * sds + hm * sdh
        qt = tl.load(qrow[None, :] + offs_d[:, None])  # Q^T [D, M]
        r = (b * H + hm) * S + rows
        lse2 = tl.load(LSE + r) * 1.4426950408889634
        st = tl.dot(k, qt) * qk_scale  # [BN, M]
        pt = tl.math.exp2(st - lse2[None, :])
        ok = (offs_n[:, None] <= rows[None, :]) & (offs_n[:, None] >= rows[None, :] - WIN)
        pt = tl.where(ok, pt, 0.0)
        do = tl.load(dorow[:, None] + offs_d[None, :])  # [M, D]
        dv += tl.dot(pt.to(do.dtype), do)
        delta = tl.load(DELTA + r)
        dpt = tl.dot(v, tl.load(dorow[None, :] + offs_d[:, None]))  # V dO^T [BN, M]
        dst = pt * (dpt - delta[None, :])
        dk += tl.dot(dst.to(do.dtype), tl.load(qrow[:, None] + offs_d[None, :]))
    dk = dk * sm_scale
    tl.store(DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdks + offs_d[None, :], dk.to(DK.dtype.element_ty))
    tl.store(DV + b * sdvb + hk * sdvh + offs_n[:, None] * sdvs + offs_d[None, :], dv.to(DV.dtype.element_ty))


def _cfg(name, default):
    import os

    v = os.environ.get(name)
    return tuple(int(x) for x in v.split(",")) if v else default


CFG = {
    "fwd": _cfg("GPTOSS_SWA_PACKED_FWD", (16, 32, 4, 2)),  # (BR, BLOCK_N, num_warps, num_stages)
    "dq": _cfg("GPTOSS_SWA_PACKED_DQ", (16, 32, 4, 2)),
    "dkdv": _cfg("GPTOSS_SWA_PACKED_DKDV", (16, 64, 2, 2)),  # (BR, BLOCK_N, num_warps, num_stages)
}


def supported(q, k, win=128):
    h, hk = q.shape[2], k.shape[2]
    g = h // hk
    s = q.shape[1]
    br = max(CFG[x][0] for x in CFG)
    bn = max(CFG["dkdv"][1], CFG["fwd"][1], CFG["dq"][1])
    return g >= 1 and (g & (g - 1)) == 0 and s % 64 == 0 and s % bn == 0 and s % br == 0 and win % br == 0


def swa_fwd_packed(q, k, v, sink, sm_scale, win, o, lse):
    b, s, h, d = q.shape
    hk = k.shape[2]
    br, bn, nw, ns = CFG["fwd"]
    LOG2E = 1.4426950408889634
    _swa_fwd_packed_kernel[(s // br, hk, b)](
        q, k, v, o, lse, sink if sink is not None else lse,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
        s, h, sm_scale * LOG2E,
        WIN=win, HAS_SINK=sink is not None, G=h // hk, BR=br, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    return o, lse


def swa_dq_packed(do, q, k, v, lse, delta, dq, sink, sm_scale, win, exact, dsp_alloc):
    """dq in place; returns the dsink partials [B, H, S / BR] (zeros + atomics) when exact."""
    b, s, h, d = q.shape
    hk = k.shape[2]
    br, bn, nw, ns = CFG["dq"]
    LOG2E = 1.4426950408889634
    dsp = dsp_alloc((b, h, s // br)) if exact else delta
    _swa_dq_packed_kernel[(s // br, hk, b)](
        q, k, v, do, lse, delta, dq, sink if sink is not None else lse, dsp,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1), do.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        s, h, sm_scale * LOG2E, sm_scale,
        WIN=win, EXACT_DSINK=exact, G=h // hk, BR=br, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
    return dsp if exact else None


def swa_dkdv_packed(do, q, k, v, lse, delta, dk, dv, sm_scale, win):
    """dk / dv in place."""
    b, s, h, d = q.shape
    hk = k.shape[2]
    br, bn, nw, ns = CFG["dkdv"]
    LOG2E = 1.4426950408889634
    _swa_dkdv_packed_kernel[(s // bn, hk, b)](
        q, k, v, do, lse, delta, dk, dv,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1), do.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        s, h, sm_scale * LOG2E, sm_scale,
        WIN=win, G=h // hk, BR=br, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
