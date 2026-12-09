###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS FP8 (e4m3, per-tensor) full-causal sink attention backward dK / dV in Gluon for gfx1250.

Same math, scales and inputs as gptoss_sink_attn_fp8._fp8_bwd_dkdv_packed_kernel (GQA-packed: one CTA = BN keys of one
kv head; each step takes BR = 8 query positions of the G = 8 q heads, M = 64 rows, row m = (position start + m // G,
head hk G + m % G)), restructured for the gfx1250 issue model:
  * transposed products: S^T = K Q^T and dP^T = V dO^T in the transposed WMMA accumulator layout, which is the
    A-operand layout of P^T / dS^T for dV += P^T dO and dK += dS^T Q (no data movement);
  * every LDS operand read is K-contiguous (no ds_load_tr8): the step's operands come from one "tiled" FP8 array
    QDO [B, HK, S / BR, 4 x 64, 64] (Q tile [M, D], Q^T tile [D, M], dO tile, dO^T tile per step: written by
    _tiles_kernel below) in ONE TDM load per step, and the fp32 row terms NLD [B, HK, S / BR, 2, M]
    (8 - log2(e) lse, -ds_mul delta) in a second one (read one step ahead, GPTOSS_GL_NLPF);
  * K / V stay in registers (A operands); the TDM ring is shared by the NW warps of the CTA (one barrier per step,
    placed mid-step so that the next step's S / dP operands are prefetched from LDS under this step's softmax).
dQ (_gl_fp8_dq_kernel) is the same scheme with the rows (Q / dO) in registers and K^T / V / K tiles by TDM.
Every TDM descriptor is bounded to the CTA's tiles and advanced with clamp_bounds (reads past the end give zeros).
Outputs (dQ, dK, dV, the dS amax partials) are bit-identical to the Triton FP8 v2 packed kernels.
Enabled by GPTOSS_FP8_ATTN_GLUON=1 (gptoss_sink_attn_fp8.fp8_attn_bwd, full-causal layers on gfx1250).
"""

import os

import torch
import triton
import triton.language as tl
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

LOG2E = 1.4426950408889634
QDO_ROWS = gl.constexpr(256)  # 4 tiles x 64 rows of 64 bytes


@gluon.constexpr_function
def _warp_bases(nw):
    b = []
    w = 1
    while w < nw:
        b.append([w, 0])
        w *= 2
    return b


@gluon.jit
def _issue(slot, qdo_desc, nld_desc, qdo_buf, nld_buf):
    """TDM loads of the next step tile into slot (the descriptors point at it; past the end they read zeros), then
    advance them."""
    tdm.async_load(qdo_desc, None, qdo_buf.index(slot))
    tdm.async_load(nld_desc, None, nld_buf.index(slot))
    qdo_desc = tdm.update_tensor_descriptor(qdo_desc, add_offsets=[256, 0], clamp_bounds=True)
    nld_desc = tdm.update_tensor_descriptor(nld_desc, add_offsets=[128], clamp_bounds=True)
    return qdo_desc, nld_desc


@gluon.jit
def _ops_sd(qdo_buf, slot, DOT_B: gl.constexpr):
    """B operands of S^T = K Q^T and dP^T = V dO^T: Q^T / dO^T [D, M], read from the Q / dO tiles [M, D]."""
    tile = qdo_buf.index(slot)
    qT = tile.slice(0, 64, 0).permute([1, 0]).load(layout=DOT_B)
    doT = tile.slice(128, 64, 0).permute([1, 0]).load(layout=DOT_B)
    return qT, doT


@gluon.jit
def _ops_kv(qdo_buf, slot, DOT_B: gl.constexpr):
    """B operands of dV += P^T dO and dK += dS^T Q: dO / Q [M, D], read from the dO^T / Q^T tiles [D, M]."""
    tile = qdo_buf.index(slot)
    q_op = tile.slice(64, 64, 0).permute([1, 0]).load(layout=DOT_B)
    do_op = tile.slice(192, 64, 0).permute([1, 0]).load(layout=DOT_B)
    return q_op, do_op


@gluon.jit
def _dkdv_body(t, slot, t0, k, v, dk, dv, qT, doT, nl, nd, keys, cm, qk_scale, dp_scale, qdo_desc, nld_desc,
               qdo_buf, nld_buf, WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, BN: gl.constexpr,
               M: gl.constexpr, BR: gl.constexpr, NBUF: gl.constexpr, MASK: gl.constexpr, DBG: gl.constexpr,
               NLPF: gl.constexpr):
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)
    q_op, do_op = _ops_kv(qdo_buf, slot, DOT_B)
    s = gl.amd.cdna5.wmma(k, qT, gl.zeros([BN, M], gl.float32, layout=WMMA))
    dp = gl.amd.cdna5.wmma(v, doT, gl.zeros([BN, M], gl.float32, layout=WMMA))
    if DBG == 3:  # cost probe: no nl / nd LDS reads
        nl = gl.full([M], 1.0, gl.float32, layout=COL) * t.to(gl.float32)
        nd = nl + 0.5
    elif not NLPF:
        nl = nld_buf.index(slot).slice(0, M).load(layout=COL)
        nd = nld_buf.index(slot).slice(M, M).load(layout=COL)
    # the next step's data: wait for its TDM loads, one barrier, refill the slot read NBUF - 1 steps ago, prefetch
    # the next S / dP operands
    tdm.async_wait((NBUF - 3) * 2)
    gl.barrier()
    qdo_desc, nld_desc = _issue((slot + NBUF - 1) % NBUF, qdo_desc, nld_desc, qdo_buf, nld_buf)
    qT, doT = _ops_sd(qdo_buf, (slot + 1) % NBUF, DOT_B)
    pt = gl.exp2(gl.fma(s, qk_scale, nl[None, :]))  # 2^8 P^T
    if NLPF:  # the next step's row terms (prefetched under this step's softmax)
        nl = nld_buf.index((slot + 1) % NBUF).slice(0, M).load(layout=COL)
    if MASK:
        rows = (t0 + t) * BR + cm
        pt = gl.where(keys[:, None] <= rows[None, :], pt, 0.0)
    p8 = gl.convert_layout(pt.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    dv = gl.amd.cdna5.wmma(p8, do_op, dv)
    ds = pt * gl.fma(dp, dp_scale, nd[None, :])  # 2^8 ds_mul dS^T (the e4m3 cast saturates)
    if NLPF:
        nd = nld_buf.index((slot + 1) % NBUF).slice(M, M).load(layout=COL)
    d8 = gl.convert_layout(ds.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    dk = gl.amd.cdna5.wmma(d8, q_op, dk)
    if DBG == 1:  # + 4 KB LDS operand + 8 WMMA
        q_op2 = qdo_buf.index((slot + NBUF - 1) % NBUF).slice(64, 64, 0).permute([1, 0]).load(layout=DOT_B)
        dk = gl.amd.cdna5.wmma(d8, q_op2, dk)
    if DBG == 2:  # + 8 WMMA
        dk = gl.amd.cdna5.wmma(d8, q_op, dk)
    return dk, dv, qT, doT, nl, nd, qdo_desc, nld_desc


@gluon.jit
def _gl_fp8_dkdv_kernel(QDO, NLD, K8, V8, DK, DV, SC, DEQ,
                        skb, sks, skh, svb, svs, svh, sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
                        S, B, sm_scale,
                        HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, BR: gl.constexpr, KPW: gl.constexpr,
                        NW: gl.constexpr, NBUF: gl.constexpr, PAD: gl.constexpr, DBG: gl.constexpr = 0,
                        NLPF: gl.constexpr = False):
    BN: gl.constexpr = KPW * NW
    M: gl.constexpr = G * BR
    gl.static_assert(M == 64)
    gl.static_assert(D == 64)
    gl.static_assert(NBUF >= 3)
    gl.static_assert(NBUF <= 4)
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 64])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    COL: gl.constexpr = gl.SliceLayout(0, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, PAD]], [QDO_ROWS, 64], [1, 0])
    SL1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    pid = gl.program_id(0)
    pid_n = pid // (HK * B)  # kv block 0 (every query) first
    hk = pid % HK
    b = (pid // HK) % B
    n_lo = pid_n * BN
    bh = b * HK + hk
    NT = S // BR  # step tiles per (b, hk)

    s_q = gl.load(SC)
    s_k = gl.load(SC + 1)
    s_v = gl.load(SC + 2)
    s_do = gl.load(SC + 3)
    ds_mul = gl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul

    rk = n_lo + gl.arange(0, BN, layout=gl.SliceLayout(1, DOT_A))
    ck = gl.arange(0, D, layout=gl.SliceLayout(0, DOT_A))
    k = gl.load(K8 + b.to(gl.int64) * skb + hk * skh + rk[:, None] * sks + ck[None, :])
    v = gl.load(V8 + b.to(gl.int64) * svb + hk * svh + rk[:, None] * svs + ck[None, :])
    dk = gl.zeros([BN, D], gl.float32, layout=WMMA)
    dv = gl.zeros([BN, D], gl.float32, layout=WMMA)

    t0 = n_lo // BR  # first step tile (queries before the kv block see none of it)
    tile0 = (bh * NT + t0).to(gl.int64)
    T = NT - t0
    # descriptors over this CTA's step tiles only: the prefetches past the last one read zeros
    qdo_desc = tdm.make_tensor_descriptor(base=QDO + tile0 * (256 * 64), shape=(T * 256, 64), strides=(64, 1),
                                          block_shape=(QDO_ROWS, 64), layout=SL)
    nld_desc = tdm.make_tensor_descriptor(base=NLD + tile0 * (2 * M), shape=(T * 2 * M,), strides=(1,),
                                          block_shape=(2 * M,), layout=SL1)
    qdo_buf = gl.allocate_shared_memory(gl.float8e4nv, [NBUF, QDO_ROWS, 64], SL)
    nld_buf = gl.allocate_shared_memory(gl.float32, [NBUF, 2 * M], SL1)
    TD: gl.constexpr = BN // BR  # steps crossing the diagonal (masked)
    keys = n_lo + gl.arange(0, BN, layout=gl.SliceLayout(1, WMMA))
    cm = gl.arange(0, M, layout=COL) // G

    for i in gl.static_range(NBUF - 1):
        qdo_desc, nld_desc = _issue(i, qdo_desc, nld_desc, qdo_buf, nld_buf)
    tdm.async_wait((NBUF - 2) * 2)
    gl.barrier()
    qT, doT = _ops_sd(qdo_buf, 0, DOT_B)
    nl = nld_buf.index(0).slice(0, M).load(layout=COL)
    nd = nld_buf.index(0).slice(M, M).load(layout=COL)
    for t in range(0, TD):
        dk, dv, qT, doT, nl, nd, qdo_desc, nld_desc = _dkdv_body(
            t, t % NBUF, t0, k, v, dk, dv, qT, doT, nl, nd, keys, cm, qk_scale, dp_scale, qdo_desc, nld_desc,
            qdo_buf, nld_buf, WMMA, DOT_A, DOT_B, BN, M, BR, NBUF, True, DBG, NLPF)
    for t in range(TD, T):
        dk, dv, qT, doT, nl, nd, qdo_desc, nld_desc = _dkdv_body(
            t, t % NBUF, t0, k, v, dk, dv, qT, doT, nl, nd, keys, cm, qk_scale, dp_scale, qdo_desc, nld_desc,
            qdo_buf, nld_buf, WMMA, DOT_A, DOT_B, BN, M, BR, NBUF, False, DBG, NLPF)

    dk = dk * (sm_scale * s_q / (ds_mul * 256.0))
    dv = dv * (s_do / 256.0)
    ro = n_lo + gl.arange(0, BN, layout=gl.SliceLayout(1, WMMA))
    co = gl.arange(0, D, layout=gl.SliceLayout(0, WMMA))
    gl.store(DK + b.to(gl.int64) * sdkb + hk * sdkh + ro[:, None] * sdks + co[None, :], dk.to(DK.dtype.element_ty))
    gl.store(DV + b.to(gl.int64) * sdvb + hk * sdvh + ro[:, None] * sdvs + co[None, :], dv.to(DV.dtype.element_ty))


CFG_DKDV = tuple(int(x) for x in os.environ.get("GPTOSS_GL_DKDV_CFG", "8,32,4,4,16").split(","))  # BR, KPW, NW, NBUF, PAD
DBG = int(os.environ.get("GPTOSS_GL_DBG", "0"))
WPE = int(os.environ.get("GPTOSS_GL_WPE", "2"))
NLPF = os.environ.get("GPTOSS_GL_NLPF", "1") == "1"  # prefetch the next step's nl / nd


def gl_fp8_dkdv(qdo, nld, k8, v8, dk, dv, sc, deq, sm_scale, cfg=None):
    """qdo [B, HK, S / 8, 256, 64] e4m3 tiles (Q, Q^T, dO, dO^T), nld [B, HK, S / 8, 2, 64] fp32; dk / dv written."""
    br, kpw, nw, nbuf, pad = cfg or CFG_DKDV
    b, hk = qdo.shape[:2]
    s = k8.shape[1]
    d = k8.shape[3]
    g = 64 // br
    bn = kpw * nw
    assert s % bn == 0 and bn % br == 0 and br == 8
    _gl_fp8_dkdv_kernel[(s // bn * hk * b,)](
        qdo, nld, k8, v8, dk, dv, sc, deq,
        k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        s, b, sm_scale,
        HK=hk, G=g, D=d, BR=br, KPW=kpw, NW=nw, NBUF=nbuf, PAD=pad, DBG=DBG, NLPF=NLPF, num_warps=nw, waves_per_eu=WPE,
    )


# ----------------------------------------------------------------------------------------------
# dQ
# ----------------------------------------------------------------------------------------------
# KV tiles: [B, HK, S / 64, 256, 64] e4m3 per 64-key tile: rows 0-63 K^T [D, keys], 64-127 V [keys, D], 128-191 K
# [keys, D], 192-255 V^T [D, keys] (dQ reads rows 0-191, the forward 128-255).
KV_ROWS_DQ = gl.constexpr(256)  # (192 would do; padded layouts want powers of two)


@gluon.jit
def _dq_issue(slot, kv_desc, kv_buf):
    tdm.async_load(kv_desc, None, kv_buf.index(slot))
    return tdm.update_tensor_descriptor(kv_desc, add_offsets=[256, 0], clamp_bounds=True)


@gluon.jit
def _dq_ops_sd(kv_buf, slot, DOT_B: gl.constexpr):
    tile = kv_buf.index(slot)
    kT = tile.slice(128, 64, 0).permute([1, 0]).load(layout=DOT_B)  # K^T [D, keys] from the K tile
    vT = tile.slice(64, 64, 0).permute([1, 0]).load(layout=DOT_B)  # V^T [D, keys] from the V tile
    return kT, vT


@gluon.jit
def _dq_body(j, slot, q, do, dq, dsmax, kT, vT, nl, nd, rows, cols, qk_scale, dp_scale, kv_desc, kv_buf,
             WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, MC: gl.constexpr, BN: gl.constexpr,
             NBUF: gl.constexpr, MASK: gl.constexpr):
    k_op = kv_buf.index(slot).slice(0, 64, 0).permute([1, 0]).load(layout=DOT_B)  # K [keys, D] from the K^T tile
    s = gl.amd.cdna5.wmma(q, kT, gl.zeros([MC, BN], gl.float32, layout=WMMA))
    dp = gl.amd.cdna5.wmma(do, vT, gl.zeros([MC, BN], gl.float32, layout=WMMA))
    tdm.async_wait((NBUF - 3) * 1)
    gl.barrier()
    kv_desc = _dq_issue((slot + NBUF - 1) % NBUF, kv_desc, kv_buf)
    kT, vT = _dq_ops_sd(kv_buf, (slot + 1) % NBUF, DOT_B)
    p = gl.exp2(gl.fma(s, qk_scale, nl[:, None]))  # 2^8 P
    if MASK:
        p = gl.where(j * BN + cols[None, :] <= rows[:, None], p, 0.0)
    ds = p * gl.fma(dp, dp_scale, nd[:, None])  # 2^8 ds_mul dS
    dsmax = gl.maximum(dsmax, gl.abs(ds))
    d8 = gl.convert_layout(ds.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    dq = gl.amd.cdna5.wmma(d8, k_op, dq)
    return dq, dsmax, kT, vT, kv_desc


@gluon.jit
def _gl_fp8_dq_kernel(Q8, DO8, KVT, NL, ND, DQ, SC, DEQ, AMAX,
                      sqb, sqs, sqh, sdb, sds, sdh, sdqb, sdqs, sdqh,
                      S, B, sm_scale,
                      HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, MPW: gl.constexpr, NW: gl.constexpr,
                      BN: gl.constexpr, NBUF: gl.constexpr, PAD: gl.constexpr):
    """dQ of MC = NW MPW packed rows (BR = MC / G query positions of the G q heads of one kv head; row m: position
    p0 + m // G, head hk G + m % G); each warp owns MPW rows (Q / dO in registers), the K / V / K^T tiles of BN keys
    arrive by TDM into an NBUF ring shared by the warps."""
    MC: gl.constexpr = NW * MPW
    BR: gl.constexpr = MC // G
    gl.static_assert(BN == 64)
    gl.static_assert(BR <= BN)
    gl.static_assert(NBUF >= 3)
    gl.static_assert(NBUF <= 4)
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 64])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, PAD]], [KV_ROWS_DQ, 64], [1, 0])
    H: gl.constexpr = HK * G

    nqb = S // BR
    pid = gl.program_id(0)
    qb = nqb - 1 - pid // (HK * B)  # heaviest q blocks first
    hk = pid % HK
    b = (pid // HK) % B
    p0 = qb * BR
    b64 = b.to(gl.int64)

    s_q = gl.load(SC)
    s_k = gl.load(SC + 1)
    s_v = gl.load(SC + 2)
    s_do = gl.load(SC + 3)
    ds_mul = gl.load(DEQ + 2)
    qk_scale = sm_scale * 1.4426950408889634 * s_q * s_k
    dp_scale = s_v * s_do * ds_mul

    ma = gl.arange(0, MC, layout=gl.SliceLayout(1, DOT_A))
    da = gl.arange(0, D, layout=gl.SliceLayout(0, DOT_A))
    pa = p0 + ma // G
    ha = hk * G + ma % G
    q = gl.load(Q8 + b64 * sqb + pa[:, None] * sqs + ha[:, None] * sqh + da[None, :])
    do = gl.load(DO8 + b64 * sdb + pa[:, None] * sds + ha[:, None] * sdh + da[None, :])
    mr = gl.arange(0, MC, layout=ROW)
    rows = p0 + mr // G
    hr = hk * G + mr % G
    r = (b64 * H + hr) * S + rows
    nl = gl.load(NL + r)
    nd = gl.load(ND + r)
    cols = gl.arange(0, BN, layout=gl.SliceLayout(0, WMMA))
    dq = gl.zeros([MC, D], gl.float32, layout=WMMA)
    dsmax = gl.zeros([MC, BN], gl.float32, layout=WMMA)

    NKV = S // BN
    T = (p0 + BR - 1) // BN + 1  # kv tiles: the last one crosses the diagonal
    kv_desc = tdm.make_tensor_descriptor(base=KVT + (b64 * HK + hk) * NKV * (256 * 64), shape=(T * 256, 64),
                                         strides=(64, 1), block_shape=(KV_ROWS_DQ, 64), layout=SL)
    kv_buf = gl.allocate_shared_memory(gl.float8e4nv, [NBUF, KV_ROWS_DQ, 64], SL)
    for i in gl.static_range(NBUF - 1):
        kv_desc = _dq_issue(i, kv_desc, kv_buf)
    tdm.async_wait(NBUF - 2)
    gl.barrier()
    kT, vT = _dq_ops_sd(kv_buf, 0, DOT_B)
    for j in range(0, T - 1):
        dq, dsmax, kT, vT, kv_desc = _dq_body(j, j % NBUF, q, do, dq, dsmax, kT, vT, nl, nd, rows, cols, qk_scale,
                                              dp_scale, kv_desc, kv_buf, WMMA, DOT_A, DOT_B, MC, BN, NBUF, False)
    dq, dsmax, kT, vT, kv_desc = _dq_body(T - 1, (T - 1) % NBUF, q, do, dq, dsmax, kT, vT, nl, nd, rows, cols,
                                          qk_scale, dp_scale, kv_desc, kv_buf, WMMA, DOT_A, DOT_B, MC, BN, NBUF, True)
    # amax of 2^8 dS (unscaled by ds_mul) for the next step's multiplier
    gl.store(AMAX + pid, gl.max(gl.max(dsmax, 1), 0) / ds_mul)
    dq = dq * (sm_scale * s_k / (ds_mul * 256.0))
    do_ = gl.arange(0, D, layout=gl.SliceLayout(0, WMMA))
    gl.store(DQ + b64 * sdqb + rows[:, None] * sdqs + hr[:, None] * sdqh + do_[None, :], dq.to(DQ.dtype.element_ty))


WPE_DQ = int(os.environ.get("GPTOSS_GL_WPE_DQ", "3"))
CFG_DQ = tuple(int(x) for x in os.environ.get("GPTOSS_GL_DQ_CFG", "32,4,3,16").split(","))  # MPW, NW, NBUF, PAD


def gl_fp8_dq(q8, do8, kvt, nl, nd, dq, sc, deq, amax_part, sm_scale, cfg=None):
    """kvt: KV tiles [B, HK, S / 64, 256, 64]; nl / nd [B, H, S]; amax_part: S / BR * HK * B fp32 (BR = NW MPW / G)."""
    mpw, nw, nbuf, pad = cfg or CFG_DQ
    b, s, h, d = q8.shape
    hk = kvt.shape[1]
    g = h // hk
    br = nw * mpw // g
    assert s % 64 == 0 and s % br == 0 and amax_part.numel() >= s // br * hk * b
    _gl_fp8_dq_kernel[(s // br * hk * b,)](
        q8, do8, kvt, nl, nd, dq, sc, deq, amax_part,
        q8.stride(0), q8.stride(1), q8.stride(2), do8.stride(0), do8.stride(1), do8.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        s, b, sm_scale,
        HK=hk, G=g, D=d, MPW=mpw, NW=nw, BN=64, NBUF=nbuf, PAD=pad, num_warps=nw, **({"waves_per_eu": WPE_DQ} if WPE_DQ else {}),
    )


# ----------------------------------------------------------------------------------------------
# producers of the tiled operand arrays (Triton)
# ----------------------------------------------------------------------------------------------


@triton.jit
def _tile_one(X, DST, b, hk, t, sxb, sxs, sxh, NT, R: tl.constexpr, ROWX: tl.constexpr, ROWXT: tl.constexpr):
    m = tl.arange(0, 64)
    d = tl.arange(0, 64)
    pos = t * (64 // R) + m // R
    head = hk * R + m % R
    x = tl.load(X + b * sxb + pos[:, None] * sxs + head[:, None] * sxh + d[None, :])
    base = DST + ((b * tl.num_programs(1) + hk) * NT + t) * (256 * 64)
    tl.store(base + (ROWX + m[:, None]) * 64 + d[None, :], x)
    if ROWXT >= 0:
        tl.store(base + (ROWXT + d[:, None]) * 64 + m[None, :], tl.trans(x))


@triton.jit
def _tiles_kernel(X0, X1, DST, s0b, s0s, s0h, s1b, s1s, s1h, NT, R: tl.constexpr, TPP: tl.constexpr,
                  RX0: tl.constexpr, RXT0: tl.constexpr, RX1: tl.constexpr, RXT1: tl.constexpr):
    """Two [B, S, R HK, 64] byte tensors -> DST [B, HK, NT, 256, 64] 64-row tiles (tile row m = (position
    t 64 / R + m // R, head hk R + m % R)): X0 at rows RX0 (and its transpose at RXT0 if >= 0), X1 at RX1 / RXT1."""
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    for i in tl.static_range(TPP):
        t = tl.program_id(0) * TPP + i
        _tile_one(X0, DST, b, hk, t, s0b, s0s, s0h, NT, R, RX0, RXT0)
        _tile_one(X1, DST, b, hk, t, s1b, s1s, s1h, NT, R, RX1, RXT1)


@triton.jit
def _nld_kernel(NL, ND, NLD, S, H, NT, G: tl.constexpr, TPP: tl.constexpr):
    """nl / nd [B, H, S] -> NLD [B, HK, S / 8, 2, 64] (row m = pl G + g)."""
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    i = tl.arange(0, TPP * 64)
    t = tl.program_id(0) * TPP + i // 64
    m = i % 64
    src = (b * H + hk * G + m % G) * S + t * (64 // G) + m // G
    dst = NLD + ((b * tl.num_programs(1) + hk) * NT + t) * 128 + m
    tl.store(dst, tl.load(NL + src))
    tl.store(dst + 64, tl.load(ND + src))


TILE_TPP = int(os.environ.get("GPTOSS_GL_TILE_TPP", "4"))


def _u8(x):
    return x.view(torch.uint8)


def qdo_tiles(q8, do8):
    """[B, S, H, 64] e4m3 x2 -> [B, HK = H / 8, S / 8, 256, 64] tiles Q, Q^T, dO, dO^T."""
    b, s, h, d = q8.shape
    hk = h // 8
    nt = s // 8
    out = torch.empty((b, hk, nt, 256, 64), dtype=torch.uint8, device=q8.device)
    q, o = _u8(q8), _u8(do8)
    _tiles_kernel[(nt // TILE_TPP, hk, b)](q, o, out, *q.stride()[:3], *o.stride()[:3], nt, R=8, TPP=TILE_TPP,
                                          RX0=0, RXT0=64, RX1=128, RXT1=192, num_warps=4)
    return out.view(q8.dtype)


def kv_tiles(k8, v8):
    """[B, S, HK, 64] e4m3 x2 -> [B, HK, S / 64, 256, 64] tiles K^T, V, K, (V^T rows unwritten: unused)."""
    b, s, hk, d = k8.shape
    nt = s // 64
    out = torch.empty((b, hk, nt, 256, 64), dtype=torch.uint8, device=k8.device)
    k, v = _u8(k8), _u8(v8)
    tpp = 1 if nt % 2 else 2
    _tiles_kernel[(nt // tpp, hk, b)](k, v, out, *k.stride()[:3], *v.stride()[:3], nt, R=1, TPP=tpp,
                                     RX0=128, RXT0=0, RX1=64, RXT1=-1, num_warps=4)
    return out.view(k8.dtype)


def nld_tiles(nl, nd, hk):
    b, h, s = nl.shape
    nt = s // 8
    out = torch.empty((b, hk, nt, 2, 64), dtype=torch.float32, device=nl.device)
    _nld_kernel[(nt // 16, hk, b)](nl, nd, out, s, h, nt, G=h // hk, TPP=16, num_warps=4)
    return out


_ARCH = {}


def supported(b, s, h, hk, d, win, device=None):
    if device is not None:
        if device not in _ARCH:
            _ARCH[device] = torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx1250")
        if not _ARCH[device]:
            return False
    return win < 0 and d == 64 and h % hk == 0 and h // hk == 8 and s % 256 == 0


def bwd(q8, do8, k8, v8, nl, nd, dq, dk, dv, sc, deq, sm_scale):
    """Gluon dK / dV + dQ (full causal). Returns the dS amax partials (for the next step's dS multiplier)."""
    b, s, h, d = q8.shape
    hk = k8.shape[2]
    qdo = qdo_tiles(q8, do8)
    nld = nld_tiles(nl, nd, hk)
    gl_fp8_dkdv(qdo, nld, k8, v8, dk, dv, sc, deq, sm_scale)
    del qdo
    kvt = kv_tiles(k8, v8)
    mpw, nw = CFG_DQ[:2]
    part = torch.empty((s // (nw * mpw // (h // hk)) * hk * b,), dtype=torch.float32, device=q8.device)
    gl_fp8_dq(q8, do8, kvt, nl, nd, dq, sc, deq, part, sm_scale)
    return part

