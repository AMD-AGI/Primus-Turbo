###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS sliding-window (band) sink attention, BF16, in Gluon for gfx1250 (GPTOSS_ATTN_SWA_GLUON=1).

Same semantics, inputs and outputs as the Triton kernels of gptoss_sink_attn (window (W, 0): query i attends keys
i - W .. i; the sink folded into the online softmax as its initial state), restructured for gfx1250:
  * GQA-packed rows: one CTA = BR query positions x the G = 8 q heads of one kv head (row m: position p0 + m // G,
    head hk G + m % G), each warp MPW rows (Q / dO in registers, A operands);
  * only the band of BN-key tiles [p0 - W, p0 + BR) is visited (5 tiles of 32 keys for W = 128, BR = 32), every
    K / V tile fetched once per CTA by TDM (natural [S, HK, D] layout, strided rows) into LDS for all its warps; the
    loads are all issued up front, each tile waited for just before its step; only the two boundary tiles are masked;
  * the per-row arithmetic (the order of every fp32 operation, the WMMA K chunks, the reductions' layouts) is that of
    the Triton kernels, so O / LSE (forward vs _swa_fwd_packed_kernel) and dQ (vs _sink_bwd_dq_kernel) are
    bit-identical: per row the same 32-aligned key tiles in the same order (tiles the Triton kernels add are fully
    masked: they add exact zeros).
dK / dV: _swa_dkdv_kernel, the order of _sink_bwd_dkdv_kernel (per kv block of BN keys: the G heads one after the
other, BM-query steps) with the Q / dO step tiles by TDM (a ring, prefetched NBUF - 1 steps ahead).
"""

import os

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

LOG2E = 1.4426950408889634


@gluon.constexpr_function
def _warp_bases(nw):
    b = []
    w = 1
    while w < nw:
        b.append([w, 0])
        w *= 2
    return b


@gluon.constexpr_function
def _ntiles(br, bn, win):
    """Key tiles of a q block (every q block of a window layer away from the sequence start has the same count)."""
    n = 0
    for r in range(0, bn, br):
        lo = (r - win) // bn
        hi = (r + br - 1) // bn
        n = max(n, hi - lo + 1)
    return n


# ----------------------------------------------------------------------------------------------
# forward
# ----------------------------------------------------------------------------------------------


@gluon.jit
def _div_rows(acc, l_i, FASTDIV: gl.constexpr):
    """acc / l_i[:, None], correctly rounded (= the IEEE division of the Triton kernels). FASTDIV: one IEEE division
    per row (r = RN(1 / l)) and Markstein's correction per element (q0 = RN(acc r), rem = acc - l q0 exact by FMA,
    RN(q0 + rem r) = RN(acc / l) for normal operands) -- 3 VALU ops per element instead of the ~11-op division."""
    if FASTDIV:
        r = 1.0 / l_i
        q0 = acc * r[:, None]
        rem = gl.fma(-l_i[:, None], q0, acc)
        return gl.fma(rem, r[:, None], q0)
    else:
        return acc / l_i[:, None]


@gluon.jit
def _swa_fwd_kernel(Q, K, V, O, LSE, SINK,
                    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sob, sos, soh,
                    S, qk_scale,
                    HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, NW: gl.constexpr, MPW: gl.constexpr,
                    BN: gl.constexpr, WIN: gl.constexpr, PAD: gl.constexpr, HAS_SINK: gl.constexpr,
                    FASTDIV: gl.constexpr = False):
    M: gl.constexpr = NW * MPW
    BR: gl.constexpr = M // G
    NT: gl.constexpr = _ntiles(BR, BN, WIN)
    OFF: gl.constexpr = ((WIN + BN - 1) // BN) * BN
    H: gl.constexpr = HK * G
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 32])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BN, D], [1, 0])

    nqb = S // BR
    pid = gl.program_id(0)
    qb = pid % nqb
    hk = (pid // nqb) % HK
    b64 = (pid // (nqb * HK)).to(gl.int64)
    p0 = qb * BR
    lo = ((p0 + OFF - WIN) // BN) * BN - OFF  # first key tile (floor; may be < 0 near the start)

    k_desc = tdm.make_tensor_descriptor(base=K + b64 * skb + hk * skh, shape=(S, D), strides=(sks, 1),
                                        block_shape=(BN, D), layout=SL)
    v_desc = tdm.make_tensor_descriptor(base=V + b64 * svb + hk * svh, shape=(S, D), strides=(svs, 1),
                                        block_shape=(BN, D), layout=SL)
    k_buf = gl.allocate_shared_memory(gl.bfloat16, [NT, BN, D], SL)
    v_buf = gl.allocate_shared_memory(gl.bfloat16, [NT, BN, D], SL)
    for j in gl.static_range(NT):
        r = gl.maximum(lo + j * BN, 0)
        tdm.async_load(k_desc, [r, 0], k_buf.index(j))
        tdm.async_load(v_desc, [r, 0], v_buf.index(j))

    ma = gl.arange(0, M, layout=gl.SliceLayout(1, DOT_A))
    da = gl.arange(0, D, layout=gl.SliceLayout(0, DOT_A))
    q = gl.load(Q + b64 * sqb + (p0 + ma // G)[:, None] * sqs + (hk * G + ma % G)[:, None] * sqh + da[None, :])

    mr = gl.arange(0, M, layout=ROW)
    rows = p0 + mr // G
    hr = hk * G + mr % G
    cols = gl.arange(0, BN, layout=COL)
    if HAS_SINK:
        m_i = gl.load(SINK + hr).to(gl.float32) * 1.4426950408889634
        l_i = gl.full([M], 1.0, gl.float32, layout=ROW)
    else:
        m_i = gl.full([M], -1.0e30, gl.float32, layout=ROW)
        l_i = gl.zeros([M], gl.float32, layout=ROW)
    acc = gl.zeros([M, D], gl.float32, layout=WMMA)

    for j in gl.static_range(NT):
        t0 = lo + j * BN
        tdm.async_wait(2 * (NT - 1 - j))
        gl.barrier()
        if t0 >= 0:
            kT = k_buf.index(j).permute([1, 0]).load(layout=DOT_B)
            s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA)) * qk_scale
            if j == 0 or j == NT - 1:
                c = t0 + cols
                ok = (c[None, :] <= rows[:, None]) & (c[None, :] >= rows[:, None] - WIN)
                s = gl.where(ok, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, 1))
            alpha = gl.exp2(m_i - m_new)
            p = gl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + gl.sum(p, 1)
            v = v_buf.index(j).load(layout=DOT_B)
            p16 = gl.convert_layout(p.to(gl.bfloat16), DOT_A)
            acc = gl.amd.cdna5.wmma(p16, v, acc * alpha[:, None])
            m_i = m_new

    acc = _div_rows(acc, l_i, FASTDIV)
    do_ = gl.arange(0, D, layout=COL)
    gl.store(O + b64 * sob + rows[:, None] * sos + hr[:, None] * soh + do_[None, :], acc.to(O.dtype.element_ty))
    gl.store(LSE + (b64 * H + hr) * S + rows, (m_i + gl.log2(l_i)) * 0.6931471805599453)


# ----------------------------------------------------------------------------------------------
# dQ (+ the exact dsink partials)
# ----------------------------------------------------------------------------------------------


@gluon.jit
def _swa_dq_kernel(Q, K, V, DO, LSE, DELTA, DQ, SINK, DSR,
                   sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
                   S, qk_scale, sm_scale,
                   HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, NW: gl.constexpr, MPW: gl.constexpr,
                   BN: gl.constexpr, WIN: gl.constexpr, PAD: gl.constexpr, EXACT_DSINK: gl.constexpr):
    """dQ of BR positions x G heads; EXACT_DSINK: DSR[b, h, s] = -p_sink * rowsum(P dP) (fp32 P dP, as the Triton
    kernel's pdp), reduced to dsink by the host."""
    M: gl.constexpr = NW * MPW
    BR: gl.constexpr = M // G
    NT: gl.constexpr = _ntiles(BR, BN, WIN)
    OFF: gl.constexpr = ((WIN + BN - 1) // BN) * BN
    H: gl.constexpr = HK * G
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 32])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BN, D], [1, 0])

    nqb = S // BR
    pid = gl.program_id(0)
    qb = pid % nqb
    hk = (pid // nqb) % HK
    b64 = (pid // (nqb * HK)).to(gl.int64)
    p0 = qb * BR
    lo = ((p0 + OFF - WIN) // BN) * BN - OFF

    k_desc = tdm.make_tensor_descriptor(base=K + b64 * skb + hk * skh, shape=(S, D), strides=(sks, 1),
                                        block_shape=(BN, D), layout=SL)
    v_desc = tdm.make_tensor_descriptor(base=V + b64 * svb + hk * svh, shape=(S, D), strides=(svs, 1),
                                        block_shape=(BN, D), layout=SL)
    k_buf = gl.allocate_shared_memory(gl.bfloat16, [NT, BN, D], SL)
    v_buf = gl.allocate_shared_memory(gl.bfloat16, [NT, BN, D], SL)
    for j in gl.static_range(NT):
        r = gl.maximum(lo + j * BN, 0)
        tdm.async_load(k_desc, [r, 0], k_buf.index(j))
        tdm.async_load(v_desc, [r, 0], v_buf.index(j))

    ma = gl.arange(0, M, layout=gl.SliceLayout(1, DOT_A))
    da = gl.arange(0, D, layout=gl.SliceLayout(0, DOT_A))
    pa = p0 + ma // G
    ha = hk * G + ma % G
    q = gl.load(Q + b64 * sqb + pa[:, None] * sqs + ha[:, None] * sqh + da[None, :])
    do = gl.load(DO + b64 * sdb + pa[:, None] * sds + ha[:, None] * sdh + da[None, :])

    mr = gl.arange(0, M, layout=ROW)
    rows = p0 + mr // G
    hr = hk * G + mr % G
    ri = (b64 * H + hr) * S + rows
    lse2 = gl.load(LSE + ri) * 1.4426950408889634
    delta = gl.load(DELTA + ri)
    cols = gl.arange(0, BN, layout=COL)
    dq = gl.zeros([M, D], gl.float32, layout=WMMA)
    pdp = gl.zeros([M, BN], gl.float32, layout=WMMA)

    for j in gl.static_range(NT):
        t0 = lo + j * BN
        tdm.async_wait(2 * (NT - 1 - j))
        gl.barrier()
        if t0 >= 0:
            kT = k_buf.index(j).permute([1, 0]).load(layout=DOT_B)
            vT = v_buf.index(j).permute([1, 0]).load(layout=DOT_B)
            s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA)) * qk_scale
            p = gl.exp2(s - lse2[:, None])
            if j == 0 or j == NT - 1:
                c = t0 + cols
                ok = (c[None, :] <= rows[:, None]) & (c[None, :] >= rows[:, None] - WIN)
                p = gl.where(ok, p, 0.0)
            dp = gl.amd.cdna5.wmma(do, vT, gl.zeros([M, BN], gl.float32, layout=WMMA))
            if EXACT_DSINK:
                pdp += p * dp
            ds = p * (dp - delta[:, None])
            k = k_buf.index(j).load(layout=DOT_B)
            dq = gl.amd.cdna5.wmma(gl.convert_layout(ds.to(gl.bfloat16), DOT_A), k, dq)

    if EXACT_DSINK:
        dex = gl.sum(pdp, 1)
        psink = gl.exp(gl.load(SINK + hr).to(gl.float32) - lse2 * 0.6931471805599453)
        gl.store(DSR + ri, -(psink * dex))
    dq = dq * sm_scale
    do_ = gl.arange(0, D, layout=COL)
    gl.store(DQ + b64 * sdqb + rows[:, None] * sdqs + hr[:, None] * sdqh + do_[None, :], dq.to(DQ.dtype.element_ty))


# ----------------------------------------------------------------------------------------------
# persistent-sweep variants: one CTA = NB consecutive q blocks of one (b, kv head); per block one new K / V tile
# (BR = BN), Q / dO of the next block by TDM (one block ahead), so the HBM traffic overlaps the compute
# ----------------------------------------------------------------------------------------------


@gluon.jit
def _fwd_pipe(q, rows, m_i, l_i, acc, k_buf, v_buf, qb, cols, qk_scale,
              WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, M: gl.constexpr, BN: gl.constexpr,
              NT: gl.constexpr, NKV: gl.constexpr, WIN: gl.constexpr):
    """The NT key tiles of an interior q block (all >= 0), software-pipelined: the next tile's K^T read from LDS
    under this tile's softmax, its V at the step start; a scheduling barrier per tile bounds the live registers."""
    kt0 = qb - (NT - 1)
    kT = k_buf.index(kt0 % NKV).permute([1, 0]).load(layout=DOT_B)
    for j in gl.static_range(NT):
        slot = (kt0 + j) % NKV
        v = v_buf.index(slot).load(layout=DOT_B)
        s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA)) * qk_scale
        if j + 1 < NT:
            kT = k_buf.index((kt0 + j + 1) % NKV).permute([1, 0]).load(layout=DOT_B)
        if j == 0 or j == NT - 1:
            c = (kt0 + j) * BN + cols
            ok = (c[None, :] <= rows[:, None]) & (c[None, :] >= rows[:, None] - WIN)
            s = gl.where(ok, s, float("-inf"))
        m_new = gl.maximum(m_i, gl.max(s, 1))
        alpha = gl.exp2(m_i - m_new)
        p = gl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        p16 = gl.convert_layout(p.to(gl.bfloat16), DOT_A)
        acc = gl.amd.cdna5.wmma(p16, v, acc * alpha[:, None])
        m_i = m_new
        gl.amd.hint.sched_barrier()
    return m_i, l_i, acc


@gluon.jit
def _swa_fwd_sw_kernel(Q, K, V, O, LSE, SINK,
                       sqb, sqs, skb, sks, skh, svb, svs, svh, sob, sos, soh,
                       S, qk_scale,
                       HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, NW: gl.constexpr, MPW: gl.constexpr,
                       BN: gl.constexpr, WIN: gl.constexpr, PAD: gl.constexpr, HAS_SINK: gl.constexpr,
                       NB: gl.constexpr, NKV: gl.constexpr, OTDM: gl.constexpr, PIPE: gl.constexpr = False,
                       FASTDIV: gl.constexpr = False, DBG: gl.constexpr = 0):
    M: gl.constexpr = NW * MPW
    BR: gl.constexpr = M // G
    gl.static_assert(BR == BN)
    NT: gl.constexpr = _ntiles(BR, BN, WIN)
    gl.static_assert(NKV >= NT + 1)
    H: gl.constexpr = HK * G
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 32])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BN, D], [1, 0])
    SLQ: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BR, G * D], [1, 0])
    SLA: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [M, D], [1, 0])

    nch = S // BR // NB
    pid = gl.program_id(0)
    ch = pid % nch
    hk = (pid // nch) % HK
    b64 = (pid // (nch * HK)).to(gl.int64)
    qb0 = ch * NB

    k_desc = tdm.make_tensor_descriptor(base=K + b64 * skb + hk * skh, shape=(S, D), strides=(sks, 1),
                                        block_shape=(BN, D), layout=SL)
    v_desc = tdm.make_tensor_descriptor(base=V + b64 * svb + hk * svh, shape=(S, D), strides=(svs, 1),
                                        block_shape=(BN, D), layout=SL)
    q_desc = tdm.make_tensor_descriptor(base=Q + b64 * sqb + hk * (G * D), shape=(S, G * D), strides=(sqs, 1),
                                        block_shape=(BR, G * D), layout=SLQ)
    k_buf = gl.allocate_shared_memory(gl.bfloat16, [NKV, BN, D], SL)
    v_buf = gl.allocate_shared_memory(gl.bfloat16, [NKV, BN, D], SL)
    q_buf = gl.allocate_shared_memory(gl.bfloat16, [2, M, D], SLA)
    if OTDM:
        SL3: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BR, G, D], [2, 1, 0])
        o_desc = tdm.make_tensor_descriptor(base=O + b64 * sob + hk * (G * D), shape=(S, G, D), strides=(sos, D, 1),
                                            block_shape=(BR, G, D), layout=SL3)
        o_buf = gl.allocate_shared_memory(gl.bfloat16, [2, M, D], SLA)
    for j in gl.static_range(NT):
        kt = qb0 - (NT - 1) + j
        slot = (kt + NKV * NT) % NKV
        r = gl.maximum(kt * BN, 0)
        tdm.async_load(k_desc, [r, 0], k_buf.index(slot))
        tdm.async_load(v_desc, [r, 0], v_buf.index(slot))
    tdm.async_load(q_desc, [qb0 * BR, 0], q_buf.index(0).reinterpret(gl.bfloat16, [BR, G * D], SLQ))

    mr = gl.arange(0, M, layout=ROW)
    hr = hk * G + mr % G
    cols = gl.arange(0, BN, layout=COL)
    do_ = gl.arange(0, D, layout=COL)
    if HAS_SINK:
        m0 = gl.load(SINK + hr).to(gl.float32) * 1.4426950408889634
        l0 = gl.full([M], 1.0, gl.float32, layout=ROW)
    else:
        m0 = gl.full([M], -1.0e30, gl.float32, layout=ROW)
        l0 = gl.zeros([M], gl.float32, layout=ROW)

    for i in range(NB):
        qb = qb0 + i
        p0 = qb * BR
        if OTDM and i > 0:
            tdm.async_wait(1)  # this block's loads (the previous block's O store may still run)
        else:
            tdm.async_wait(0)
        gl.barrier()
        if i + 1 < NB:
            kn = qb + 1
            tdm.async_load(k_desc, [kn * BN, 0], k_buf.index(kn % NKV))
            tdm.async_load(v_desc, [kn * BN, 0], v_buf.index(kn % NKV))
            tdm.async_load(q_desc, [(qb + 1) * BR, 0],
                           q_buf.index((i + 1) % 2).reinterpret(gl.bfloat16, [BR, G * D], SLQ))
        q = q_buf.index(i % 2).load(layout=DOT_A)
        rows = p0 + mr // G
        acc = gl.zeros([M, D], gl.float32, layout=WMMA)
        m_i = m0
        l_i = l0
        if PIPE and qb >= NT - 1:
            m_i, l_i, acc = _fwd_pipe(q, rows, m_i, l_i, acc, k_buf, v_buf, qb, cols, qk_scale,
                                      WMMA, DOT_A, DOT_B, M, BN, NT, NKV, WIN)
        else:
          for j in gl.static_range(NT):
            kt = qb - (NT - 1) + j
            if kt >= 0:  # (also keeps each tile's LDS operand loads inside its step: bounded VGPRs)
                slot = kt % NKV
                kT = k_buf.index(slot).permute([1, 0]).load(layout=DOT_B)
                s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA)) * qk_scale
                if j == 0 or j == NT - 1:
                    c = kt * BN + cols
                    ok = (c[None, :] <= rows[:, None]) & (c[None, :] >= rows[:, None] - WIN)
                    s = gl.where(ok, s, float("-inf"))
                m_new = gl.maximum(m_i, gl.max(s, 1))
                alpha = gl.exp2(m_i - m_new)
                p = gl.exp2(s - m_new[:, None])
                l_i = l_i * alpha + gl.sum(p, 1)
                v = v_buf.index(slot).load(layout=DOT_B)
                p16 = gl.convert_layout(p.to(gl.bfloat16), DOT_A)
                acc = gl.amd.cdna5.wmma(p16, v, acc * alpha[:, None])
                m_i = m_new
        acc = _div_rows(acc, l_i, FASTDIV)
        if DBG & 16:
            gl.store(O + b64 * sob + rows[:, None] * sos + hr[:, None] * soh + do_[None, :], acc.to(O.dtype.element_ty),
                     mask=acc > 1.0e30)
        elif OTDM:
            ob = o_buf.index(i % 2)
            ob.store(acc.to(gl.bfloat16))
            gl.barrier()
            tdm.async_store(o_desc, [p0, 0, 0], ob.reinterpret(gl.bfloat16, [BR, G, D], SL3))
            gl.store(LSE + (b64 * H + hr) * S + rows, (m_i + gl.log2(l_i)) * 0.6931471805599453)
        else:
            gl.store(O + b64 * sob + rows[:, None] * sos + hr[:, None] * soh + do_[None, :],
                     acc.to(O.dtype.element_ty))
            gl.store(LSE + (b64 * H + hr) * S + rows, (m_i + gl.log2(l_i)) * 0.6931471805599453)
    if OTDM:
        tdm.async_wait(0)


@gluon.jit
def _dq_pipe(q, do, rows, lse2, delta, dq, pdp, k_buf, v_buf, qb, cols, qk_scale,
             WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, M: gl.constexpr, BN: gl.constexpr,
             NT: gl.constexpr, NKV: gl.constexpr, WIN: gl.constexpr, EXACT_DSINK: gl.constexpr):
    kt0 = qb - (NT - 1)
    kT = k_buf.index(kt0 % NKV).permute([1, 0]).load(layout=DOT_B)
    vT = v_buf.index(kt0 % NKV).permute([1, 0]).load(layout=DOT_B)
    for j in gl.static_range(NT):
        slot = (kt0 + j) % NKV
        k = k_buf.index(slot).load(layout=DOT_B)
        s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA)) * qk_scale
        dp = gl.amd.cdna5.wmma(do, vT, gl.zeros([M, BN], gl.float32, layout=WMMA))
        if j + 1 < NT:
            kT = k_buf.index((kt0 + j + 1) % NKV).permute([1, 0]).load(layout=DOT_B)
            vT = v_buf.index((kt0 + j + 1) % NKV).permute([1, 0]).load(layout=DOT_B)
        p = gl.exp2(s - lse2[:, None])
        if j == 0 or j == NT - 1:
            c = (kt0 + j) * BN + cols
            ok = (c[None, :] <= rows[:, None]) & (c[None, :] >= rows[:, None] - WIN)
            p = gl.where(ok, p, 0.0)
        if EXACT_DSINK:
            pdp += p * dp
        ds = p * (dp - delta[:, None])
        dq = gl.amd.cdna5.wmma(gl.convert_layout(ds.to(gl.bfloat16), DOT_A), k, dq)
        gl.amd.hint.sched_barrier()
    return dq, pdp


@gluon.jit
def _swa_dq_sw_kernel(Q, K, V, DO, LSE, DELTA, DQ, SINK, DSR, O,
                      sqb, sqs, skb, sks, skh, svb, svs, svh, sdb, sds, sdqb, sdqs, sdqh, sob, sos,
                      S, qk_scale, sm_scale,
                      HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, NW: gl.constexpr, MPW: gl.constexpr,
                      BN: gl.constexpr, WIN: gl.constexpr, PAD: gl.constexpr, EXACT_DSINK: gl.constexpr,
                      NB: gl.constexpr, NKV: gl.constexpr, DIN: gl.constexpr, OTDM: gl.constexpr,
                      PIPE: gl.constexpr = False):
    M: gl.constexpr = NW * MPW
    BR: gl.constexpr = M // G
    gl.static_assert(BR == BN)
    NT: gl.constexpr = _ntiles(BR, BN, WIN)
    gl.static_assert(NKV >= NT + 1)
    H: gl.constexpr = HK * G
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 32])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BN, D], [1, 0])
    SLQ: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BR, G * D], [1, 0])
    SLA: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [M, D], [1, 0])

    nch = S // BR // NB
    pid = gl.program_id(0)
    ch = pid % nch
    hk = (pid // nch) % HK
    b64 = (pid // (nch * HK)).to(gl.int64)
    qb0 = ch * NB

    k_desc = tdm.make_tensor_descriptor(base=K + b64 * skb + hk * skh, shape=(S, D), strides=(sks, 1),
                                        block_shape=(BN, D), layout=SL)
    v_desc = tdm.make_tensor_descriptor(base=V + b64 * svb + hk * svh, shape=(S, D), strides=(svs, 1),
                                        block_shape=(BN, D), layout=SL)
    q_desc = tdm.make_tensor_descriptor(base=Q + b64 * sqb + hk * (G * D), shape=(S, G * D), strides=(sqs, 1),
                                        block_shape=(BR, G * D), layout=SLQ)
    o_desc = tdm.make_tensor_descriptor(base=DO + b64 * sdb + hk * (G * D), shape=(S, G * D), strides=(sds, 1),
                                        block_shape=(BR, G * D), layout=SLQ)
    k_buf = gl.allocate_shared_memory(gl.bfloat16, [NKV, BN, D], SL)
    v_buf = gl.allocate_shared_memory(gl.bfloat16, [NKV, BN, D], SL)
    q_buf = gl.allocate_shared_memory(gl.bfloat16, [2, M, D], SLA)
    o_buf = gl.allocate_shared_memory(gl.bfloat16, [2, M, D], SLA)
    # delta = rowsum(O dO) in _sink_bwd_pre_kernel's layout (8 elements per thread, 8 threads per row): same bits
    BLK: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    if OTDM:
        SL3: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BR, G, D], [2, 1, 0])
        dq_desc = tdm.make_tensor_descriptor(base=DQ + b64 * sdqb + hk * (G * D), shape=(S, G, D),
                                             strides=(sdqs, D, 1), block_shape=(BR, G, D), layout=SL3)
        dq_buf = gl.allocate_shared_memory(gl.bfloat16, [2, M, D], SLA)
    for j in gl.static_range(NT):
        kt = qb0 - (NT - 1) + j
        slot = (kt + NKV * NT) % NKV
        r = gl.maximum(kt * BN, 0)
        tdm.async_load(k_desc, [r, 0], k_buf.index(slot))
        tdm.async_load(v_desc, [r, 0], v_buf.index(slot))
    tdm.async_load(q_desc, [qb0 * BR, 0], q_buf.index(0).reinterpret(gl.bfloat16, [BR, G * D], SLQ))
    tdm.async_load(o_desc, [qb0 * BR, 0], o_buf.index(0).reinterpret(gl.bfloat16, [BR, G * D], SLQ))

    mr = gl.arange(0, M, layout=ROW)
    hr = hk * G + mr % G
    cols = gl.arange(0, BN, layout=COL)
    do_ = gl.arange(0, D, layout=COL)
    if EXACT_DSINK:
        sk = gl.load(SINK + hr).to(gl.float32)
    rb = (b64 * H + hr) * S + mr // G
    lse2 = gl.load(LSE + rb + qb0 * BR) * 1.4426950408889634
    if DIN:
        mb = gl.arange(0, M, layout=gl.SliceLayout(1, BLK))
        db = gl.arange(0, D, layout=gl.SliceLayout(0, BLK))
        o_off = b64 * sob + (mb // G)[:, None] * sos + (hk * G + mb % G)[:, None] * D + db[None, :]
        o_nx = gl.load(O + o_off + qb0 * BR * sos)
    else:
        delta = gl.load(DELTA + rb + qb0 * BR)

    for i in range(NB):
        qb = qb0 + i
        p0 = qb * BR
        if OTDM and i > 0:
            tdm.async_wait(1)
        else:
            tdm.async_wait(0)
        gl.barrier()
        nxt = i + 1 < NB
        if nxt:
            kn = qb + 1
            tdm.async_load(k_desc, [kn * BN, 0], k_buf.index(kn % NKV))
            tdm.async_load(v_desc, [kn * BN, 0], v_buf.index(kn % NKV))
            tdm.async_load(q_desc, [(qb + 1) * BR, 0],
                           q_buf.index((i + 1) % 2).reinterpret(gl.bfloat16, [BR, G * D], SLQ))
            tdm.async_load(o_desc, [(qb + 1) * BR, 0],
                           o_buf.index((i + 1) % 2).reinterpret(gl.bfloat16, [BR, G * D], SLQ))
        pn = gl.minimum(p0 + BR, S - BR)
        rn = rb + pn
        lse2_n = gl.load(LSE + rn) * 1.4426950408889634
        if DIN:
            o_cur = o_nx
            o_nx = gl.load(O + o_off + pn * sos)
            dob = o_buf.index(i % 2).load(layout=BLK)
            delta = gl.convert_layout(gl.sum(o_cur.to(gl.float32) * dob.to(gl.float32), 1), ROW)
            gl.store(DELTA + rb + p0, delta)
        else:
            delta_n = gl.load(DELTA + rn)
        q = q_buf.index(i % 2).load(layout=DOT_A)
        do = o_buf.index(i % 2).load(layout=DOT_A)
        rows = p0 + mr // G
        dq = gl.zeros([M, D], gl.float32, layout=WMMA)
        pdp = gl.zeros([M, BN], gl.float32, layout=WMMA)
        if PIPE and qb >= NT - 1:
            dq, pdp = _dq_pipe(q, do, rows, lse2, delta, dq, pdp, k_buf, v_buf, qb, cols, qk_scale,
                               WMMA, DOT_A, DOT_B, M, BN, NT, NKV, WIN, EXACT_DSINK)
        else:
          for j in gl.static_range(NT):
            kt = qb - (NT - 1) + j
            if kt >= 0:
                slot = kt % NKV
                kT = k_buf.index(slot).permute([1, 0]).load(layout=DOT_B)
                vT = v_buf.index(slot).permute([1, 0]).load(layout=DOT_B)
                s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA)) * qk_scale
                p = gl.exp2(s - lse2[:, None])
                if j == 0 or j == NT - 1:
                    c = kt * BN + cols
                    ok = (c[None, :] <= rows[:, None]) & (c[None, :] >= rows[:, None] - WIN)
                    p = gl.where(ok, p, 0.0)
                dp = gl.amd.cdna5.wmma(do, vT, gl.zeros([M, BN], gl.float32, layout=WMMA))
                if EXACT_DSINK:
                    pdp += p * dp
                ds = p * (dp - delta[:, None])
                k = k_buf.index(slot).load(layout=DOT_B)
                dq = gl.amd.cdna5.wmma(gl.convert_layout(ds.to(gl.bfloat16), DOT_A), k, dq)
        ri = rb + p0
        if EXACT_DSINK:
            dex = gl.sum(pdp, 1)
            psink = gl.exp(sk - lse2 * 0.6931471805599453)
            gl.store(DSR + ri, -(psink * dex))
        dq = dq * sm_scale
        if OTDM:
            qo = dq_buf.index(i % 2)
            qo.store(dq.to(gl.bfloat16))
            gl.barrier()
            tdm.async_store(dq_desc, [p0, 0, 0], qo.reinterpret(gl.bfloat16, [BR, G, D], SL3))
        else:
            gl.store(DQ + b64 * sdqb + rows[:, None] * sdqs + hr[:, None] * sdqh + do_[None, :],
                     dq.to(DQ.dtype.element_ty))
        lse2 = lse2_n
        if not DIN:
            delta = delta_n
    if OTDM:
        tdm.async_wait(0)


# ----------------------------------------------------------------------------------------------
# dK / dV: the order of _sink_bwd_dkdv_kernel (bit-identical): one CTA = BN keys of one kv head (warps own KPW keys:
# K / V A operands and dK / dV accumulators in registers), steps = (q head g, BM query rows) g-major; the step's Q / dO
# tiles [BM, D] arrive by TDM (3-D descriptor over [S, H, D], one ring slot per step, NBUF - 1 steps ahead), the
# step's lse / delta rows one step ahead in registers
# ----------------------------------------------------------------------------------------------


@gluon.jit
def _dkdv_issue(t, NQ, T, hk, G: gl.constexpr, m0, BM: gl.constexpr, q_desc, o_desc, q_buf, o_buf,
                NBUF: gl.constexpr, SL3: gl.constexpr, D: gl.constexpr):
    tt = gl.minimum(t, T - 1)  # past the last step: a harmless reload (keeps the TDM counts uniform)
    g = tt // NQ
    r = m0 + (tt % NQ) * BM
    slot = t % NBUF
    tdm.async_load(q_desc, [r, hk * G + g, 0], q_buf.index(slot).reinterpret(gl.bfloat16, [BM, 1, D], SL3))
    tdm.async_load(o_desc, [r, hk * G + g, 0], o_buf.index(slot).reinterpret(gl.bfloat16, [BM, 1, D], SL3))


@gluon.jit
def _swa_dkdv_kernel(Q, K, V, DO, LSE, DELTA, DK, DV,
                     sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh,
                     sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
                     S, qk_scale, sm_scale,
                     HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, NW: gl.constexpr, KPW: gl.constexpr,
                     BM: gl.constexpr, WIN: gl.constexpr, PAD: gl.constexpr, NBUF: gl.constexpr,
                     PIPE: gl.constexpr = False):
    BN: gl.constexpr = NW * KPW
    H: gl.constexpr = HK * G
    gl.static_assert(NBUF >= 2)
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 32])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)
    ROWK: gl.constexpr = gl.SliceLayout(1, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BM, D], [1, 0])
    SL3: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[D, PAD]], [BM, 1, D], [2, 1, 0])

    nnb = S // BN
    pid = gl.program_id(0)
    nb = pid % nnb
    hk = (pid // nnb) % HK
    b64 = (pid // (nnb * HK)).to(gl.int64)
    n_lo = nb * BN
    m0 = (n_lo // BM) * BM
    m_end = gl.minimum(n_lo + BN + WIN, S)
    m_end = ((m_end + BM - 1) // BM) * BM
    NQ = (m_end - m0) // BM  # q steps per head
    T = G * NQ

    rk = n_lo + gl.arange(0, BN, layout=gl.SliceLayout(1, DOT_A))
    ck = gl.arange(0, D, layout=gl.SliceLayout(0, DOT_A))
    k = gl.load(K + b64 * skb + hk * skh + rk[:, None] * sks + ck[None, :])
    v = gl.load(V + b64 * svb + hk * svh + rk[:, None] * svs + ck[None, :])
    dk = gl.zeros([BN, D], gl.float32, layout=WMMA)
    dv = gl.zeros([BN, D], gl.float32, layout=WMMA)

    q_desc = tdm.make_tensor_descriptor(base=Q + b64 * sqb, shape=(S, H, D), strides=(sqs, sqh, 1),
                                        block_shape=(BM, 1, D), layout=SL3)
    o_desc = tdm.make_tensor_descriptor(base=DO + b64 * sdb, shape=(S, H, D), strides=(sds, sdh, 1),
                                        block_shape=(BM, 1, D), layout=SL3)
    q_buf = gl.allocate_shared_memory(gl.bfloat16, [NBUF, BM, D], SL)
    o_buf = gl.allocate_shared_memory(gl.bfloat16, [NBUF, BM, D], SL)
    for i in gl.static_range(NBUF - 1):
        _dkdv_issue(i, NQ, T, hk, G, m0, BM, q_desc, o_desc, q_buf, o_buf, NBUF, SL3, D)

    keys = n_lo + gl.arange(0, BN, layout=ROWK)
    cm = gl.arange(0, BM, layout=COL)
    rb = (b64 * H + hk * G) * S + m0 + cm  # + g S + j BM
    lse2 = gl.load(LSE + rb) * 1.4426950408889634
    delta = gl.load(DELTA + rb)
    if PIPE:
        gl.static_assert(NBUF >= 3)
        # step t's S / dP operands (Q^T, dO^T) are read from LDS during step t - 1 (after its mid-step barrier)
        tdm.async_wait(2 * (NBUF - 2))
        gl.barrier()
        qt = q_buf.index(0).permute([1, 0]).load(layout=DOT_B)
        dot_ = o_buf.index(0).permute([1, 0]).load(layout=DOT_B)
        for t in range(T):
            j = t % NQ
            start_m = m0 + j * BM
            slot = t % NBUF
            st = gl.amd.cdna5.wmma(k, qt, gl.zeros([BN, BM], gl.float32, layout=WMMA)) * qk_scale
            dpt = gl.amd.cdna5.wmma(v, dot_, gl.zeros([BN, BM], gl.float32, layout=WMMA))
            # step t + 1's tiles: wait, one barrier (every warp is past step t - 1: its slot is free), refill
            tdm.async_wait(2 * (NBUF - 3))
            gl.barrier()
            _dkdv_issue(t + NBUF - 1, NQ, T, hk, G, m0, BM, q_desc, o_desc, q_buf, o_buf, NBUF, SL3, D)
            tn = gl.minimum(t + 1, T - 1)
            rn = rb + (tn // NQ) * S + (tn % NQ) * BM
            lse2_n = gl.load(LSE + rn) * 1.4426950408889634
            delta_n = gl.load(DELTA + rn)
            qt = q_buf.index((t + 1) % NBUF).permute([1, 0]).load(layout=DOT_B)
            dot_ = o_buf.index((t + 1) % NBUF).permute([1, 0]).load(layout=DOT_B)
            pt = gl.exp2(st - lse2[None, :])
            rows = start_m + cm
            ok = (keys[:, None] <= rows[None, :]) & (keys[:, None] >= rows[None, :] - WIN)
            pt = gl.where(ok, pt, 0.0)
            do_op = o_buf.index(slot).load(layout=DOT_B)
            dv = gl.amd.cdna5.wmma(gl.convert_layout(pt.to(gl.bfloat16), DOT_A), do_op, dv)
            dst = pt * (dpt - delta[None, :])
            q_op = q_buf.index(slot).load(layout=DOT_B)
            dk = gl.amd.cdna5.wmma(gl.convert_layout(dst.to(gl.bfloat16), DOT_A), q_op, dk)
            lse2 = lse2_n
            delta = delta_n
    else:
      for t in range(T):
        g = t // NQ
        j = t % NQ
        start_m = m0 + j * BM
        tdm.async_wait(2 * (NBUF - 2))
        gl.barrier()
        _dkdv_issue(t + NBUF - 1, NQ, T, hk, G, m0, BM, q_desc, o_desc, q_buf, o_buf, NBUF, SL3, D)
        tn = gl.minimum(t + 1, T - 1)
        rn = rb + (tn // NQ) * S + (tn % NQ) * BM
        lse2_n = gl.load(LSE + rn) * 1.4426950408889634
        delta_n = gl.load(DELTA + rn)
        slot = t % NBUF
        qb = q_buf.index(slot)
        ob = o_buf.index(slot)
        qt = qb.permute([1, 0]).load(layout=DOT_B)  # Q^T [D, BM]
        st = gl.amd.cdna5.wmma(k, qt, gl.zeros([BN, BM], gl.float32, layout=WMMA)) * qk_scale
        pt = gl.exp2(st - lse2[None, :])
        rows = start_m + cm
        ok = (keys[:, None] <= rows[None, :]) & (keys[:, None] >= rows[None, :] - WIN)
        pt = gl.where(ok, pt, 0.0)
        do_op = ob.load(layout=DOT_B)  # dO [BM, D]
        dv = gl.amd.cdna5.wmma(gl.convert_layout(pt.to(gl.bfloat16), DOT_A), do_op, dv)
        dot_ = ob.permute([1, 0]).load(layout=DOT_B)  # dO^T [D, BM]
        dpt = gl.amd.cdna5.wmma(v, dot_, gl.zeros([BN, BM], gl.float32, layout=WMMA))
        dst = pt * (dpt - delta[None, :])
        q_op = qb.load(layout=DOT_B)  # Q [BM, D]
        dk = gl.amd.cdna5.wmma(gl.convert_layout(dst.to(gl.bfloat16), DOT_A), q_op, dk)
        lse2 = lse2_n
        delta = delta_n
    tdm.async_wait(0)

    dk = dk * sm_scale
    ro = n_lo + gl.arange(0, BN, layout=ROWK)
    co = gl.arange(0, D, layout=COL)
    gl.store(DK + b64 * sdkb + hk * sdkh + ro[:, None] * sdks + co[None, :], dk.to(DK.dtype.element_ty))
    gl.store(DV + b64 * sdvb + hk * sdvh + ro[:, None] * sdvs + co[None, :], dv.to(DV.dtype.element_ty))


@gluon.jit
def _dsp_kernel(DSR, DSP, BM: gl.constexpr, NW: gl.constexpr):
    """dsink partials per (b, h, BM-row block) from the per-row terms, reduced in _sink_bwd_dq_kernel's layout (the
    [BM] row vector of its NW-warp WMMA tile): the same bits as its DSP partials."""
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 32])
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    pid = gl.program_id(0)
    r = gl.arange(0, BM, layout=ROW)
    x = gl.load(DSR + pid.to(gl.int64) * BM + r)
    gl.store(DSP + pid, gl.sum(x, 0))


# ----------------------------------------------------------------------------------------------
# host
# ----------------------------------------------------------------------------------------------

# (MPW, NW, BN, PAD)
CFG_FWD = tuple(int(x) for x in os.environ.get("GPTOSS_SWA_GL_FWD_CFG", "32,8,32,8").split(","))
CFG_DQ = tuple(int(x) for x in os.environ.get("GPTOSS_SWA_GL_DQ_CFG", "32,8,32,8").split(","))
PIPE = os.environ.get("GPTOSS_SWA_GL_PIPE", "0") == "1"  # software-pipelined interior blocks
FASTDIV = os.environ.get("GPTOSS_SWA_GL_FASTDIV", "1") == "1"  # forward O / l: per-row reciprocal + Markstein
SW_NB = int(os.environ.get("GPTOSS_SWA_GL_NB", "8"))  # q blocks per CTA (sweep kernels; 0: one-block kernels)
NKV = int(os.environ.get("GPTOSS_SWA_GL_NKV", "6"))  # K / V tile ring (>= tiles per block + 1)
OTDM = os.environ.get("GPTOSS_SWA_GL_OTDM", "1") == "1"  # outputs by TDM stores from LDS
WPE_FWD = int(os.environ.get("GPTOSS_SWA_GL_WPE_FWD", "0"))
# LLVM function attributes (as the full-causal Gluon forward: the co-execution scheduler)
ATTRS = os.environ.get("GPTOSS_SWA_GL_ATTRS", "amdgpu-sched-strategy=coexec,amdgpu-expert-scheduling-mode=true")
WPE_DQ = int(os.environ.get("GPTOSS_SWA_GL_WPE_DQ", "0"))
_ARCH = {}


def supported(q, k, win):
    dev = q.device
    if dev not in _ARCH:
        _ARCH[dev] = torch.cuda.get_device_properties(dev).gcnArchName.startswith("gfx1250")
    if not _ARCH[dev] or win < 0:
        return False
    b, s, h, d = q.shape
    hk = k.shape[2]
    if d != 64 or h % hk or h // hk != 8 or q.dtype != torch.bfloat16:
        return False
    for mpw, nw, bn, _ in (CFG_FWD, CFG_DQ):
        br = mpw * nw // 8
        if s % br or s % bn or bn % br and br % bn:
            return False
    return True


def _opts(wpe):
    o = {"waves_per_eu": wpe} if wpe else {}
    if ATTRS:
        o["llvm_fn_attrs"] = ATTRS
    return o


def swa_fwd(q, k, v, sink, sm_scale, win, o, lse, cfg=None):
    b, s, h, d = q.shape
    hk = k.shape[2]
    mpw, nw, bn, pad = cfg or CFG_FWD
    br = mpw * nw // (h // hk)
    _swa_fwd_kernel[(s // br * hk * b,)](
        q, k, v, o, lse, sink if sink is not None else lse,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
        s, sm_scale * LOG2E,
        HK=hk, G=h // hk, D=d, NW=nw, MPW=mpw, BN=bn, WIN=win, PAD=pad, HAS_SINK=sink is not None, FASTDIV=FASTDIV,
        num_warps=nw, **_opts(WPE_FWD),
    )
    return o, lse


def swa_dq(do, q, k, v, lse, delta, dq, sink, sm_scale, win, exact, cfg=None):
    """dq in place; returns the per-row dsink terms [B, H, S] (exact) or None."""
    b, s, h, d = q.shape
    hk = k.shape[2]
    mpw, nw, bn, pad = cfg or CFG_DQ
    br = mpw * nw // (h // hk)
    dsr = torch.empty((b, h, s), dtype=torch.float32, device=q.device) if exact else delta
    _swa_dq_kernel[(s // br * hk * b,)](
        q, k, v, do, lse, delta, dq, sink if sink is not None else lse, dsr,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1), do.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        s, sm_scale * LOG2E, sm_scale,
        HK=hk, G=h // hk, D=d, NW=nw, MPW=mpw, BN=bn, WIN=win, PAD=pad, EXACT_DSINK=exact,
        num_warps=nw, **_opts(WPE_DQ),
    )
    return dsr if exact else None


def _dense_heads(t):
    return t.stride(3) == 1 and t.stride(2) == t.shape[3]


def swa_fwd_sw(q, k, v, sink, sm_scale, win, o, lse, cfg=None, nb=None, dbg=0, otdm=None):
    otdm = OTDM if otdm is None else otdm
    b, s, h, d = q.shape
    hk = k.shape[2]
    mpw, nw, bn, pad = cfg or CFG_FWD
    nb = nb or SW_NB
    br = mpw * nw // (h // hk)
    assert br == bn and s % (br * nb) == 0 and _dense_heads(q)
    _swa_fwd_sw_kernel[(s // br // nb * hk * b,)](
        q, k, v, o, lse, sink if sink is not None else lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
        s, sm_scale * LOG2E,
        HK=hk, G=h // hk, D=d, NW=nw, MPW=mpw, BN=bn, WIN=win, PAD=pad, HAS_SINK=sink is not None, NB=nb, NKV=NKV, OTDM=otdm and o.stride(2) == d, PIPE=PIPE, FASTDIV=FASTDIV,
        DBG=dbg, num_warps=nw, **_opts(WPE_FWD),
    )
    return o, lse


def swa_dq_sw(do, q, k, v, lse, delta, dq, sink, sm_scale, win, exact, cfg=None, nb=None, o=None, otdm=None):
    """o given: delta = rowsum(o do) computed here (written to delta; bit-identical to _sink_bwd_pre_kernel's)."""
    otdm = OTDM if otdm is None else otdm
    b, s, h, d = q.shape
    hk = k.shape[2]
    mpw, nw, bn, pad = cfg or CFG_DQ
    nb = nb or SW_NB
    br = mpw * nw // (h // hk)
    assert br == bn and s % (br * nb) == 0 and _dense_heads(q) and _dense_heads(do)
    dsr = torch.empty((b, h, s), dtype=torch.float32, device=q.device) if exact else delta
    din = o is not None
    assert not din or o.stride(2) == d
    _swa_dq_sw_kernel[(s // br // nb * hk * b,)](
        q, k, v, do, lse, delta, dq, sink if sink is not None else lse, dsr, o if din else q,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1),
        dq.stride(0), dq.stride(1), dq.stride(2), (o if din else q).stride(0), (o if din else q).stride(1),
        s, sm_scale * LOG2E, sm_scale,
        HK=hk, G=h // hk, D=d, NW=nw, MPW=mpw, BN=bn, WIN=win, PAD=pad, EXACT_DSINK=exact, NB=nb, NKV=NKV,
        DIN=din, OTDM=otdm and dq.stride(2) == d, PIPE=PIPE,
        num_warps=nw, **_opts(WPE_DQ),
    )
    return dsr if exact else None


# (KPW, NW, BM, PAD, NBUF)
CFG_DKDV = tuple(int(x) for x in os.environ.get("GPTOSS_SWA_GL_DKDV_CFG", "16,2,32,8,4").split(","))
WPE_DKDV = int(os.environ.get("GPTOSS_SWA_GL_WPE_DKDV", "0"))


def swa_dkdv(do, q, k, v, lse, delta, dk, dv, sm_scale, win, cfg=None):
    b, s, h, d = q.shape
    hk = k.shape[2]
    kpw, nw, bm, pad, nbuf = cfg or CFG_DKDV
    bn = kpw * nw
    assert s % bn == 0 and s % bm == 0
    _swa_dkdv_kernel[(s // bn * hk * b,)](
        q, k, v, do, lse, delta, dk, dv,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), do.stride(0), do.stride(1), do.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        s, sm_scale * LOG2E, sm_scale,
        HK=hk, G=h // hk, D=d, NW=nw, KPW=kpw, BM=bm, WIN=win, PAD=pad, NBUF=nbuf, PIPE=PIPE and nbuf >= 3,
        num_warps=nw, **_opts(WPE_DKDV),
    )


def dsink_from_rows(dsr, bm=64, nw=2):
    """dsr [B, H, S] per-row terms -> dsink [H] (bit-identical to the Triton dq kernel's partials + sum)."""
    b, h, s = dsr.shape
    dsp = torch.empty((b, h, s // bm), dtype=torch.float32, device=dsr.device)
    _dsp_kernel[(b * h * (s // bm),)](dsr, dsp, BM=bm, NW=nw, num_warps=nw)
    return dsp.sum(dim=(0, 2))


# ----------------------------------------------------------------------------------------------
# drop-ins for gptoss_sink_attn.sink_attn_fwd / sink_attn_bwd (sliding-window layers)
# ----------------------------------------------------------------------------------------------
FWD_SWEEP = os.environ.get("GPTOSS_SWA_GL_FWD_SWEEP", "1") == "1"


def _sweep_ok(q, cfg, nb):
    b, s, h, d = q.shape
    mpw, nw, bn, _ = cfg
    br = mpw * nw // 8
    return br == bn and s % (br * nb) == 0 and _dense_heads(q)


def fwd(q, k, v, sink, sm_scale, win, o, lse):
    if FWD_SWEEP and _sweep_ok(q, CFG_FWD, SW_NB):
        return swa_fwd_sw(q, k, v, sink, sm_scale, win, o, lse)
    return swa_fwd(q, k, v, sink, sm_scale, win, o, lse)


def bwd_supported(do, o, q):
    d = q.shape[3]
    return _dense_heads(do) and o.stride(2) == d and o.stride(3) == 1 and _sweep_ok(q, CFG_DQ, SW_NB)


def bwd(do, q, k, v, o, lse, sink, sm_scale, win, exact):
    """dq (+ delta = rowsum(O dO), + the exact dsink row terms), then dk / dv; same outputs as the Triton path."""
    from primus_turbo.triton.attention.gptoss_sink_attn import _empty_like_layout

    exact = exact and sink is not None
    assert sink is None or exact, "sink without EXACT_DSINK: use the Triton path"
    delta = torch.empty_like(lse)
    dq = _empty_like_layout(q)
    dk = _empty_like_layout(k)
    dv = _empty_like_layout(v)
    dsr = swa_dq_sw(do, q, k, v, lse, delta, dq, sink, sm_scale, win, exact, o=o)
    swa_dkdv(do, q, k, v, lse, delta, dk, dv, sm_scale, win)
    dsink = dsink_from_rows(dsr).to(sink.dtype) if exact else None
    return dq, dk, dv, dsink
