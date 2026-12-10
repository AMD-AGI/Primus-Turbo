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
GPTOSS_GL_DS_ONCE=1: the dK / dV kernel also stores its e4m3 dS^T tiles (2^8 ds_mul dS, the values it multiplies with
Q) and the dS amax partials, and dQ becomes a plain FP8 GEMM over them (_gl_fp8_dq_gemm_kernel: same e4m3 dS, same
64-key WMMA accumulation order, so dQ / dK / dV / the amax stay bit-identical) instead of recomputing S / dP / exp.
"""

import os

import torch
import triton
import triton.language as tl
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm
from triton.experimental.gluon.language.amd.cdna5._cache_policy import CachePolicy
from triton.experimental.gluon.language.amd.cdna5 import buffer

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
def _ds_view(x, BN: gl.constexpr):
    """[BN keys, 64 rows] -> [BN, R_5, R_3, 16 = (R_4, R % 8)]: the last dim is the 16 contiguous bytes a lane holds
    (the WMMA accumulator's register order) so the dS store vectorizes to 16 bytes."""
    return x.reshape([BN, 2, 2, 2, 8]).permute([0, 1, 3, 2, 4]).reshape([BN, 2, 2, 16])


@gluon.jit
def _ds_offsets(BN: gl.constexpr, n_lo, L4: gl.constexpr):
    """byte offsets of _ds_view's elements in a dS^T row group (see ds_tiles_numel)."""
    k = n_lo + gl.arange(0, BN, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, L4))))
    a = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, L4))))
    c = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, L4))))
    e = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L4))))
    ko = (k // 16) * 4096 + (k % 16) * 16
    return ko[:, None, None, None] + (a * 512)[None, :, None, None] + (c * 256)[None, None, :, None] + \
        e[None, None, None, :]


@gluon.jit
def _ds_store(ds8v, ds_bh, goff, ds_off, DS_TH: gl.constexpr):
    if DS_TH == 0:
        gl.store(ds_bh + goff + ds_off, ds8v)
    elif DS_TH == 3:
        buffer.store(ds8v, ds_bh, ds_off, soffset=goff.to(gl.int32))
    elif DS_TH == 4:  # non-temporal: the dQ GEMM reads it from HBM
        buffer.store(ds8v, ds_bh, ds_off, soffset=goff.to(gl.int32), cache_policy=CachePolicy("none"))
    else:
        buffer.store(ds8v, ds_bh, ds_off, soffset=goff.to(gl.int32), cache_policy=CachePolicy("high"))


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
               NLPF: gl.constexpr, dsm, ds_bh, ds_off, DS_ONCE: gl.constexpr, DS_TH: gl.constexpr):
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
    if not DS_ONCE:
        gl.barrier()
    # DS_ONCE: no explicit barrier: gl.barrier's workgroup release fence waits for every outstanding global store
    # (s_wait_storecnt 0, stalling each step on the previous step's dS stores); the membar pass puts an LDS-only
    # barrier before the TDM refill below instead (same position)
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
    ds8 = ds.to(gl.float8e4nv)
    if DS_ONCE:
        ds8v = _ds_view(ds8, BN)  # [DS_ONCE] the dS^T tile for the dQ GEMM and the dS amax
        dsm = gl.maximum(dsm, gl.max(gl.abs(ds), 1))
        tt = t0 + t
        g = tt // 4
        gq = g // 4
        goff = (2 * gq * (gq + 1) + (g % 4) * (gq + 1)).to(gl.int64) * 32768 + (tt % 4) * 1024
        _ds_store(ds8v, ds_bh, goff, ds_off, DS_TH)
    d8 = gl.convert_layout(ds8, DOT_A, assert_trivial=True)
    dk = gl.amd.cdna5.wmma(d8, q_op, dk)
    if DBG == 1:  # + 4 KB LDS operand + 8 WMMA
        q_op2 = qdo_buf.index((slot + NBUF - 1) % NBUF).slice(64, 64, 0).permute([1, 0]).load(layout=DOT_B)
        dk = gl.amd.cdna5.wmma(d8, q_op2, dk)
    if DBG == 2:  # + 8 WMMA
        dk = gl.amd.cdna5.wmma(d8, q_op, dk)
    return dk, dv, qT, doT, nl, nd, qdo_desc, nld_desc, dsm


@gluon.jit
def _gl_fp8_dkdv_kernel(QDO, NLD, K8, V8, DK, DV, SC, DEQ,
                        skb, sks, skh, svb, svs, svh, sdkb, sdks, sdkh, sdvb, sdvs, sdvh,
                        S, B, sm_scale, DS, AMAX,
                        HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, BR: gl.constexpr, KPW: gl.constexpr,
                        NW: gl.constexpr, NBUF: gl.constexpr, PAD: gl.constexpr, DBG: gl.constexpr = 0,
                        NLPF: gl.constexpr = False, DS_ONCE: gl.constexpr = False, DS_TH: gl.constexpr = 4):
    """DS_ONCE: also store the FP8 dS^T tiles (layout: see ds_tiles_numel) for _gl_fp8_dq_gemm_kernel and the amax of 2^8 dS
    (AMAX[pid], unscaled by ds_mul), which the dQ kernel then skips."""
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
    if DS_ONCE:
        gl.static_assert(BN == 128)
        gl.static_assert(BR == 8)
        QB = S // 128
        ds_bh = DS + bh.to(gl.int64) * (65536 * QB * (QB + 1))
        if DS_TH >= 3:
            ds_bh = buffer.make_buffer_descriptor(ds_bh, 65536 * QB * (QB + 1))
        ds_off = _ds_offsets(BN, n_lo, _ds_view(gl.zeros([BN, M], gl.float8e4nv, layout=WMMA), BN).type.layout)
        dsm = gl.zeros([BN], gl.float32, layout=gl.SliceLayout(1, WMMA))
    else:
        ds_bh = DS
        ds_off = 0
        dsm = 0.0
    for t in range(0, TD):
        dk, dv, qT, doT, nl, nd, qdo_desc, nld_desc, dsm = _dkdv_body(
            t, t % NBUF, t0, k, v, dk, dv, qT, doT, nl, nd, keys, cm, qk_scale, dp_scale, qdo_desc, nld_desc,
            qdo_buf, nld_buf, WMMA, DOT_A, DOT_B, BN, M, BR, NBUF, True, DBG, NLPF, dsm, ds_bh, ds_off, DS_ONCE, DS_TH)
    for t in range(TD, T):
        dk, dv, qT, doT, nl, nd, qdo_desc, nld_desc, dsm = _dkdv_body(
            t, t % NBUF, t0, k, v, dk, dv, qT, doT, nl, nd, keys, cm, qk_scale, dp_scale, qdo_desc, nld_desc,
            qdo_buf, nld_buf, WMMA, DOT_A, DOT_B, BN, M, BR, NBUF, False, DBG, NLPF, dsm, ds_bh, ds_off, DS_ONCE, DS_TH)
    if DS_ONCE:  # amax of 2^8 dS (unscaled by ds_mul) for the next step's multiplier
        gl.store(AMAX + pid, gl.max(dsm, 0) / ds_mul)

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


def gl_fp8_dkdv(qdo, nld, k8, v8, dk, dv, sc, deq, sm_scale, cfg=None, ds=None, amax_part=None):
    """qdo [B, HK, S / 8, 256, 64] e4m3 tiles (Q, Q^T, dO, dO^T), nld [B, HK, S / 8, 2, 64] fp32; dk / dv written.
    ds / amax_part (DS_ONCE): the dS^T tiles (ds_tiles_numel bytes) and S / 128 HK B dS amax partials, written."""
    br, kpw, nw, nbuf, pad = cfg or CFG_DKDV
    b, hk = qdo.shape[:2]
    s = k8.shape[1]
    d = k8.shape[3]
    g = 64 // br
    bn = kpw * nw
    assert s % bn == 0 and bn % br == 0 and br == 8
    once = ds is not None
    if once:
        assert bn == 128 and ds.numel() >= ds_tiles_numel(b, hk, s) and amax_part.numel() >= s // bn * hk * b
    _gl_fp8_dkdv_kernel[(s // bn * hk * b,)](
        qdo, nld, k8, v8, dk, dv, sc, deq,
        k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
        s, b, sm_scale, ds if once else k8, amax_part if once else sc,
        HK=hk, G=g, D=d, BR=br, KPW=kpw, NW=nw, NBUF=nbuf, PAD=pad, DBG=DBG, NLPF=NLPF, DS_ONCE=once, DS_TH=DS_TH, num_warps=nw,
        waves_per_eu=WPE,
    )


# ----------------------------------------------------------------------------------------------
# [DS_ONCE] dQ = dS K as a plain FP8 GEMM over the dS^T tiles the dK / dV kernel stored
# ----------------------------------------------------------------------------------------------
# dS^T tiles of one (b, hk): row group g = 32 query positions x G = 8 heads = 256 packed rows (row R: position
# 32 g + R // 8, head hk G + R % 8; dK / dV step tile t = 4 g + R // 64), keys 0 .. K_g = 128 (g // 4 + 1) - 1, at byte
# offset 256 sum_{g' < g} K_g' = 32768 (2 q (q + 1) + r (q + 1)) (q = g // 4, r = g % 4). Within a group, element
# (key, R) is at (key // 16) 4096 + (key % 16) 16 + R % 8 + R_4 8 + R_3 256 + (R // 32) 512 (R_i: bit i of R): the
# order of the dK / dV WMMA accumulator registers (a lane holds rows 16 i + 8 h + 0..7 of one key), so each lane
# stores 16 contiguous bytes and a store instruction 512; a 64-key tile is 16 KB contiguous, read by the dQ GEMM
# through the matching SharedLinearLayout.
# Keys past the causal diagonal of a row hold the e4m3 of the masked 0.
DS_ONCE = os.environ.get("GPTOSS_GL_DS_ONCE", "0") == "1"
DS_TH = int(os.environ.get("GPTOSS_GL_DS_TH", "4"))  # dS store: 0 global_store, 3 / 4 / 5 buffer_store regular / none / high


def ds_tiles_numel(b, hk, s):
    qb = s // 128
    return b * hk * 65536 * qb * (qb + 1)


@gluon.jit
def _gl_fp8_dq_gemm_kernel(DS, KT, DQ, SC, DEQ, sdqb, sdqs, sdqh, S, B, sm_scale,
                           HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, NW: gl.constexpr,
                           NBUF: gl.constexpr, PAD: gl.constexpr, PADK: gl.constexpr):
    """dQ of one row group (MC = 256 packed rows; warps split the rows): dQ = sum over 64-key tiles j (ascending)
    of wmma(dS tile, K tile, dQ), the dQ kernel's accumulation order on the same e4m3 dS (bit-identical)."""
    MC: gl.constexpr = 256
    BN: gl.constexpr = 64
    gl.static_assert(G == 8)
    gl.static_assert(D == 64)
    gl.static_assert(NBUF >= 2)
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 64])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    SLD: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    SLIN: gl.constexpr = gl.SharedLinearLayout([[0, 1], [0, 2], [0, 4], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0],
                                                [0, 8], [0, 32], [0, 64], [0, 128], [16, 0], [32, 0]])
    SLK: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, PADK]], [64, BN], [1, 0])

    ngr = S // 32
    pid = gl.program_id(0)
    g = ngr - 1 - pid // (HK * B)  # heaviest row groups first
    hk = pid % HK
    b = (pid // HK) % B
    bh = (b * HK + hk).to(gl.int64)
    p0 = g * 32
    gq = g // 4
    QB = S // 128
    ds_base = DS + bh * (65536 * QB * (QB + 1)) + (2 * gq * (gq + 1) + (g % 4) * (gq + 1)).to(gl.int64) * 32768
    T = (p0 + 31) // BN + 1  # key tiles: the last one crosses the diagonal
    ds_desc = tdm.make_tensor_descriptor(base=ds_base, shape=(T * BN, MC), strides=(MC, 1), block_shape=(BN, MC),
                                         layout=SLD)
    kt_desc = tdm.make_tensor_descriptor(base=KT + bh * (64 * S), shape=(64, T * BN), strides=(S, 1),
                                         block_shape=(64, BN), layout=SLK)
    ds_buf = gl.allocate_shared_memory(gl.float8e4nv, [NBUF, BN, MC], SLD)
    kt_buf = gl.allocate_shared_memory(gl.float8e4nv, [NBUF, 64, BN], SLK)
    for i in gl.static_range(NBUF - 1):
        tdm.async_load(ds_desc, [i * BN, 0], ds_buf.index(i))
        tdm.async_load(kt_desc, [0, i * BN], kt_buf.index(i))
    dq = gl.zeros([MC, D], gl.float32, layout=WMMA)
    for j in range(T):
        tdm.async_wait((NBUF - 2) * 2)
        gl.barrier()
        jn = j + NBUF - 1
        tdm.async_load(ds_desc, [jn * BN, 0], ds_buf.index(jn % NBUF))
        tdm.async_load(kt_desc, [0, jn * BN], kt_buf.index(jn % NBUF))
        a = ds_buf.index(j % NBUF).reinterpret(layout=SLIN).permute([1, 0]).load(layout=DOT_A)  # dS [rows, keys]
        kop = kt_buf.index(j % NBUF).permute([1, 0]).load(layout=DOT_B)  # K [keys, D] from the K^T tile
        dq = gl.amd.cdna5.wmma(a, kop, dq)

    s_k = gl.load(SC + 1)
    ds_mul = gl.load(DEQ + 2)
    dq = dq * (sm_scale * s_k / (ds_mul * 256.0))
    mr = gl.arange(0, MC, layout=gl.SliceLayout(1, WMMA))
    rows = p0 + mr // G
    hr = hk * G + mr % G
    do_ = gl.arange(0, D, layout=gl.SliceLayout(0, WMMA))
    gl.store(DQ + b.to(gl.int64) * sdqb + rows[:, None] * sdqs + hr[:, None] * sdqh + do_[None, :],
             dq.to(DQ.dtype.element_ty))


CFG_DQG = tuple(int(x) for x in os.environ.get("GPTOSS_GL_DQG_CFG", "4,3,8,16,0").split(","))  # NW, NBUF, PAD, PADK, WPE


@triton.jit
def _kt_kernel(K, KT, S, sb, ss, sh):
    """K [B, S, HK, 64] bytes -> K^T [B, HK, 64, S] (one 64-key tile per program)."""
    j = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    r = j * 64 + tl.arange(0, 64)
    d = tl.arange(0, 64)
    x = tl.load(K + b * sb + r[:, None] * ss + hk * sh + d[None, :])
    tl.store(KT + (b * tl.num_programs(1) + hk) * 64 * S + d[:, None] * S + r[None, :], tl.trans(x))


def kt_rows(k8):
    """[B, S, HK, 64] e4m3 -> K^T [B, HK, 64, S]."""
    b, s, hk, d = k8.shape
    out = torch.empty((b, hk, d, s), dtype=torch.uint8, device=k8.device)
    k = _u8(k8)
    _kt_kernel[(s // 64, hk, b)](k, out, s, *k.stride()[:3], num_warps=4)
    return out.view(k8.dtype)


def gl_fp8_dq_gemm(ds, kt, dq, sc, deq, sm_scale, cfg=None):
    """dq [B, S, H, 64] = the dS^T tiles ds (DS_ONCE) times K (kt = kt_rows(k8))."""
    nw, nbuf, pad, padk, wpe = cfg or CFG_DQG
    b, s, h, d = dq.shape
    hk = kt.shape[1]
    assert s % 128 == 0 and h // hk == 8
    _gl_fp8_dq_gemm_kernel[(s // 32 * hk * b,)](
        ds, kt, dq, sc, deq, dq.stride(0), dq.stride(1), dq.stride(2), s, b, sm_scale,
        HK=hk, G=h // hk, D=d, NW=nw, NBUF=nbuf, PAD=pad, PADK=padk, num_warps=nw,
        **({"waves_per_eu": wpe} if wpe else {}),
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


# memory fallback (slower: a 1-batch dK / dV grid is load-imbalanced, 512 vs 347 us per batch at S 8192)
DS_CHUNK = int(os.environ.get("GPTOSS_GL_DS_CHUNK", "0"))  # batches per dS buffer (0: all)
DS_OVL = os.environ.get("GPTOSS_GL_DS_OVL", "0") == "1"  # dQ GEMM of chunk i on a side stream under dK / dV of i + 1
_SIDE = {}


def _bwd_ds_once(qdo, nld, k8, v8, dq, dk, dv, sc, deq, sm_scale):
    """[DS_ONCE] dK / dV (+ the dS^T tiles and the dS amax) then the dQ GEMM, per chunk of DS_CHUNK batches; with
    DS_OVL the chunk's dQ GEMM runs on a side stream under the next chunk's dK / dV (two dS buffers)."""
    b, s, hk = k8.shape[0], k8.shape[1], k8.shape[2]
    cb = DS_CHUNK if 0 < DS_CHUNK < b else b
    part = torch.empty((s // 128 * hk * b,), dtype=torch.float32, device=k8.device)
    nb = (b + cb - 1) // cb
    ovl = DS_OVL and nb > 1
    nbuf = 2 if ovl else 1
    bufs = [torch.empty((ds_tiles_numel(cb, hk, s),), dtype=k8.dtype, device=k8.device) for _ in range(nbuf)]
    kt = kt_rows(k8)
    if ovl:
        main = torch.cuda.current_stream()
        side = _SIDE.get(k8.device)
        if side is None:
            side = _SIDE[k8.device] = torch.cuda.Stream(k8.device)
        side.wait_stream(main)  # kt, dq / sc / deq ready
        done = [None] * nbuf
    pc = s // 128 * hk * cb
    for i in range(nb):
        b0, b1 = i * cb, min(b, (i + 1) * cb)
        ds = bufs[i % nbuf]
        if ovl and done[i % nbuf] is not None:
            main.wait_event(done[i % nbuf])  # the dQ GEMM that read this buffer
        gl_fp8_dkdv(qdo[b0:b1], nld[b0:b1], k8[b0:b1], v8[b0:b1], dk[b0:b1], dv[b0:b1], sc, deq, sm_scale, ds=ds,
                    amax_part=part[i * pc:])
        if ovl:
            ev = torch.cuda.Event()
            ev.record(main)
            with torch.cuda.stream(side):
                side.wait_event(ev)
                gl_fp8_dq_gemm(ds, kt[b0:b1], dq[b0:b1], sc, deq, sm_scale)
                done[i % nbuf] = torch.cuda.Event()
                done[i % nbuf].record(side)
        else:
            gl_fp8_dq_gemm(ds, kt[b0:b1], dq[b0:b1], sc, deq, sm_scale)
    if ovl:
        main.wait_stream(side)  # dq written; the dS buffers / kt are freed to main after this
    return part


def bwd(q8, do8, k8, v8, nl, nd, dq, dk, dv, sc, deq, sm_scale):
    """Gluon dK / dV + dQ (full causal). Returns the dS amax partials (for the next step's dS multiplier)."""
    b, s, h, d = q8.shape
    hk = k8.shape[2]
    qdo = qdo_tiles(q8, do8)
    nld = nld_tiles(nl, nd, hk)
    if DS_ONCE and CFG_DKDV[1] * CFG_DKDV[2] == 128 and s % 128 == 0:
        return _bwd_ds_once(qdo, nld, k8, v8, dq, dk, dv, sc, deq, sm_scale)
    gl_fp8_dkdv(qdo, nld, k8, v8, dk, dv, sc, deq, sm_scale)
    del qdo
    kvt = kv_tiles(k8, v8)
    mpw, nw = CFG_DQ[:2]
    part = torch.empty((s // (nw * mpw // (h // hk)) * hk * b,), dtype=torch.float32, device=q8.device)
    gl_fp8_dq(q8, do8, kvt, nl, nd, dq, sc, deq, part, sm_scale)
    return part


def bwd_tiled(q8, do8, k8, v8, nl, nd, dq, dk, dv, sc, deq, sm_scale, qdo, nld, kvt):
    """bwd() with the operand tiles already written by the producers (GPTOSS_FP8_ATTN_FUSED_PRE: Q / Q^T and the dQ
    K / V tiles by the forward, dO / dO^T and NLD by _fp8_bwd_pre_kernel): same kernels, same inputs, same bits."""
    b, s, h, d = q8.shape
    hk = k8.shape[2]
    gl_fp8_dkdv(qdo, nld, k8, v8, dk, dv, sc, deq, sm_scale)
    del qdo
    mpw, nw = CFG_DQ[:2]
    part = torch.empty((s // (nw * mpw // (h // hk)) * hk * b,), dtype=torch.float32, device=q8.device)
    gl_fp8_dq(q8, do8, kvt, nl, nd, dq, sc, deq, part, sm_scale)
    return part
