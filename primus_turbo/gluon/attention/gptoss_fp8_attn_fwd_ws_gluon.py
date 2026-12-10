###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS FP8 (e4m3, per-tensor) full-causal sink attention FORWARD in Gluon for gfx1250, GQA-packed.

Same math, scales, inputs and outputs as gptoss_sink_attn_fp8._fp8_fwd_kernel + _kv_quant_kernel (Triton FP8 v2): O,
LSE, the FP8 Q / K / V copies and the amax partials (hence the next step's scales) are bit-identical. Restructured:
  * GQA-packed rows: one CTA = BR = M / G query positions x the G = 8 q heads of one kv head (row m: position
    p0 + m // G, head hk G + m % G), so each K / V tile is fetched (TDM) and staged in LDS once for the 8 heads;
    only the last kv tile of a CTA is masked;
  * K / V arrive pre-tiled: KVT [B, HK, S / 64, 128, 64] e4m3 (rows 0-63 K [keys, D], 64-127 V^T [D, keys]),
    written by the fused quantization kernel (_kvq_tiles2_kernel: one program per 64 positions x all kv heads, also
    the natural K8 / V8 for the backward), so both B operands are K-contiguous LDS reads (no ds_load_tr8); one TDM
    load per step into an NBUF ring shared by the warps, one barrier per step, the next K^T operand read from LDS
    under this step's softmax;
  * the S accumulator layout is the A-operand layout of P (no data movement); P V and P ones take the rescaled
    accumulator as C (Triton's dot + add combine);
  * options: PP (gl.amd.warp_pipeline_stage ping-pong: the two warp halves one stage apart) and LAZY (exact lazy
    rescale behind a wave-uniform SALU branch, the ag_fwd forward's inline-asm technique) -- both bit-identical,
    both slower on gfx1250 (see below), off by default.
Why ping-pong does not pay on gfx1250 (microbenchmarks, 4 waves / SIMD, waves of two kinds on each SIMD): WMMA and
VALU (exp, packed fma, row max) from different waves do NOT overlap (mixed time = sum), only the transcendental pipe
(exp) overlaps main-pipe VALU; so splitting WMMA and softmax over warp groups gains nothing, and the stage barriers
cost (PP: 723 us vs 603 us at B = 3, S = 8192).
Enabled by GPTOSS_FP8_ATTN_GLUON_FWD_WS=1 (gptoss_sink_attn_fp8.fp8_attn_fwd, full-causal layers on gfx1250).
"""

import os

import torch
import triton
import triton.language as tl
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

KV_ROWS = gl.constexpr(128)  # K [keys, D] + V^T [D, keys] per 64-key tile


@gluon.constexpr_function
def _warp_bases(nw):
    b = []
    w = 1
    while w < nw:
        b.append([w, 0])
        w *= 2
    return b


@gluon.jit
def _issue(slot, kv_desc, kv_buf):
    tdm.async_load(kv_desc, None, kv_buf.index(slot))
    return tdm.update_tensor_descriptor(kv_desc, add_offsets=[128, 0], clamp_bounds=True)


@gluon.jit
def _op_k(kv_buf, slot, DOT_B: gl.constexpr):
    return kv_buf.index(slot).slice(0, 64, 0).permute([1, 0]).load(layout=DOT_B)  # K^T [D, keys] from K [keys, D]


@gluon.jit
def _op_v(kv_buf, slot, DOT_B: gl.constexpr):
    return kv_buf.index(slot).slice(64, 64, 0).permute([1, 0]).load(layout=DOT_B)  # V [keys, D] from V^T [D, keys]


@gluon.jit
def _softmax(s, m_i, qk_scale, rows, cols, j, BN: gl.constexpr, MASK: gl.constexpr):
    if MASK:
        s = gl.where(j * BN + cols[None, :] <= rows[:, None], s, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(s, 1) * qk_scale - 8.0)
    alpha = gl.exp2(m_i - m_new)
    p = gl.exp2(gl.fma(s, qk_scale, -m_new[:, None]))
    return p, alpha, m_new


@gluon.jit
def _body(j, slot, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale, kv_desc, kv_buf,
          WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, M: gl.constexpr, BN: gl.constexpr,
          NBUF: gl.constexpr, MASK: gl.constexpr):
    v_op = _op_v(kv_buf, slot, DOT_B)
    s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA))
    # the next tile: wait for its TDM load, one barrier, refill the slot read NBUF - 1 steps ago, prefetch K^T
    tdm.async_wait(NBUF - 3)
    gl.barrier()
    kv_desc = _issue((slot + NBUF - 1) % NBUF, kv_desc, kv_buf)
    kT = _op_k(kv_buf, (slot + 1) % NBUF, DOT_B)
    p, alpha, m_i = _softmax(s, m_i, qk_scale, rows, cols, j, BN, MASK)
    p8 = gl.convert_layout(p.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    lacc = gl.amd.cdna5.wmma(p8, ones, lacc * alpha[:, None])
    acc = gl.amd.cdna5.wmma(p8, v_op, acc * alpha[:, None])
    return kT, acc, lacc, m_i, kv_desc


@gluon.jit
def _body_pp(j, slot, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale, kv_desc, kv_buf,
             WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, M: gl.constexpr, BN: gl.constexpr,
             NBUF: gl.constexpr):
    """Warp-pipelined (ping-pong) unmasked step: the stage borders are CTA barriers and the second warp half runs one
    stage behind the first (its softmax next to the other half's WMMA). Ring (NBUF = 4): stage "mma" refills slot
    j + 3; the wait between "mma" and "sm" covers this warp's part of tile j + 1, published to both halves by the
    stage borders before stage "pv" reads its K^T."""
    with gl.amd.warp_pipeline_stage("mma", priority=1):
        v_op = _op_v(kv_buf, slot, DOT_B)
        s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA))
        kv_desc = _issue((slot + NBUF - 1) % NBUF, kv_desc, kv_buf)
    tdm.async_wait(NBUF - 3)
    with gl.amd.warp_pipeline_stage("sm", priority=0):
        p, alpha, m_i = _softmax(s, m_i, qk_scale, rows, cols, j, BN, False)
        p8 = gl.convert_layout(p.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    with gl.amd.warp_pipeline_stage("pv", priority=1):
        kT = _op_k(kv_buf, (slot + 1) % NBUF, DOT_B)
        lacc = gl.amd.cdna5.wmma(p8, ones, lacc * alpha[:, None])
        acc = gl.amd.cdna5.wmma(p8, v_op, acc * alpha[:, None])
    return kT, acc, lacc, m_i, kv_desc


# exact lazy rescale (the technique of the ag_fwd Gluon forward): a wave none of whose rows' max grew has alpha == 1
# on all its rows and acc * 1 == acc, so it skips acc / lacc *= alpha behind one wave-uniform SALU branch
@gluon.constexpr_function
def _any_lt_constraints(n):
    return "=&s," + ",".join(["v"] * (2 * n)) + ",~{vcc},~{scc}"


@gluon.constexpr_function
def _any_lt_asm(outputs, inputs):
    out = outputs[0][0]
    a, b = inputs
    lines = [f"v_cmp_lt_f32_e64 {out}, {a[0]}, {b[0]}"]
    for x, y in zip(a[1:], b[1:]):
        lines.append(f"v_cmp_lt_f32_e64 vcc_lo, {x}, {y}")
        lines.append(f"s_or_b32 {out}, {out}, vcc_lo")
    return "\n".join(lines)


_RESCALE_ASM = gl.constexpr("s_cmp_eq_u32 $24, 0\n s_cbranch_scc1 .Lrs_skip_${:uid}\n" +
                            "\n".join(f" v_mul_f32 ${i}, ${8 + i}, ${16 + i}" for i in range(8)) +
                            "\n.Lrs_skip_${:uid}:")
_RESCALE_CONS = gl.constexpr(",".join(["=v"] * 8 + [str(i) for i in range(8)] + ["v"] * 8 + ["s"] * 8 + ["~{scc}"]))


@gluon.jit
def _body_lazy(j, slot, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale, kv_desc, kv_buf,
               WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, M: gl.constexpr, BN: gl.constexpr,
               NBUF: gl.constexpr, MASK: gl.constexpr, NR: gl.constexpr):
    v_op = _op_v(kv_buf, slot, DOT_B)
    s = gl.amd.cdna5.wmma(q, kT, gl.zeros([M, BN], gl.float32, layout=WMMA))
    tdm.async_wait(NBUF - 3)
    gl.barrier()
    kv_desc = _issue((slot + NBUF - 1) % NBUF, kv_desc, kv_buf)
    kT = _op_k(kv_buf, (slot + 1) % NBUF, DOT_B)
    if MASK:
        s = gl.where(j * BN + cols[None, :] <= rows[:, None], s, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(s, 1) * qk_scale - 8.0)
    chg = gl.inline_asm(_any_lt_asm, _any_lt_constraints(NR), [m_i, m_new], gl.int32, is_pure=True)
    alpha = gl.exp2(m_i - m_new)
    acc = gl.inline_asm_elementwise(_RESCALE_ASM, _RESCALE_CONS, [acc, alpha[:, None], chg], dtype=gl.float32,
                                    is_pure=True, pack=8)
    lacc = gl.inline_asm_elementwise(_RESCALE_ASM, _RESCALE_CONS, [lacc, alpha[:, None], chg], dtype=gl.float32,
                                     is_pure=True, pack=8)
    p = gl.exp2(gl.fma(s, qk_scale, -m_new[:, None]))
    p8 = gl.convert_layout(p.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    lacc = gl.amd.cdna5.wmma(p8, ones, lacc)
    acc = gl.amd.cdna5.wmma(p8, v_op, acc)
    return kT, acc, lacc, m_new, kv_desc


@gluon.jit
def _gl_fp8_fwd_ws_kernel(Q, Q8, KVT, O, LSE, SINK, SC, DEQ, AMAX,
                          sqb, sqs, sqh, s8b, s8s, s8h, sob, sos, soh,
                          S, B, sm_scale,
                          HK: gl.constexpr, G: gl.constexpr, D: gl.constexpr, MPW: gl.constexpr, NW: gl.constexpr,
                          NBUF: gl.constexpr, PAD: gl.constexpr, HAS_SINK: gl.constexpr, PP: gl.constexpr,
                          LAZY: gl.constexpr, QDO=None, QT: gl.constexpr = False):
    M: gl.constexpr = NW * MPW
    BR: gl.constexpr = M // G
    BN: gl.constexpr = 64
    H: gl.constexpr = HK * G
    gl.static_assert(D == 64)
    gl.static_assert(BR <= BN)
    gl.static_assert(NBUF >= 3)
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 64])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, PAD]], [KV_ROWS, 64], [1, 0])

    nqb = S // BR
    pid = gl.program_id(0)
    qblk = nqb - 1 - pid // (HK * B)  # heaviest q blocks first
    hk = pid % HK
    b = (pid // HK) % B
    p0 = qblk * BR
    b64 = b.to(gl.int64)

    q_deq = gl.load(DEQ)
    if pid == 0:
        gl.store(SC, q_deq)
    qk_scale = sm_scale * 1.4426950408889634 * q_deq * gl.load(SC + 1)
    v_scale = gl.load(SC + 2)

    # Q: bf16 -> delayed-scaled e4m3 (saturating) in the A-operand layout, the amax partial, the FP8 copy
    ma = gl.arange(0, M, layout=gl.SliceLayout(1, DOT_A))
    da = gl.arange(0, D, layout=gl.SliceLayout(0, DOT_A))
    pa = p0 + ma // G
    ha = hk * G + ma % G
    qf = gl.load(Q + b64 * sqb + pa[:, None] * sqs + ha[:, None] * sqh + da[None, :]).to(gl.float32)
    gl.store(AMAX + pid, gl.max(gl.max(gl.abs(qf), 1), 0))
    q = (qf * (1.0 / q_deq)).to(gl.float8e4nv)
    gl.store(Q8 + b64 * s8b + pa[:, None] * s8s + ha[:, None] * s8h + da[None, :], q)
    if QT:
        # GPTOSS_FP8_ATTN_FUSED_PRE: the backward's Q / Q^T operand tiles (gptoss_fp8_attn_gluon.qdo_tiles layout,
        # [B, HK, S / 8, 256, 64]: tile t row m = (position 8 t + m // 8, head hk 8 + m % 8); rows 0-63 Q, 64-127 Q^T)
        gl.static_assert(G == 8)
        tb = QDO + ((b64 * HK + hk) * (S // 8) + pa // 8) * (256 * 64)
        mt = (pa % 8) * 8 + ma % G
        gl.store(tb[:, None] + mt[:, None] * 64 + da[None, :], q)
        gl.store(tb[:, None] + (64 + da[None, :]) * 64 + mt[:, None], q)

    mr = gl.arange(0, M, layout=ROW)
    rows = p0 + mr // G
    hr = hk * G + mr % G
    cols = gl.arange(0, BN, layout=gl.SliceLayout(0, WMMA))
    # m_i carries the 2^8 P pre-scale (as the Triton kernel)
    if HAS_SINK:
        m_i = gl.load(SINK + hr).to(gl.float32) * 1.4426950408889634 - 8.0
        l0 = gl.full([M], 256.0, gl.float32, layout=ROW)
    else:
        m_i = gl.full([M], -1.0e30, gl.float32, layout=ROW)
        l0 = gl.zeros([M], gl.float32, layout=ROW)
    acc = gl.zeros([M, D], gl.float32, layout=WMMA)
    lacc = gl.zeros([M, 16], gl.float32, layout=WMMA) + l0[:, None]
    ones = gl.full([BN, 16], 1.0, gl.float8e4nv, layout=DOT_B)

    NKV = S // BN
    T = (p0 + BR - 1) // BN + 1  # kv tiles; the last one holds the diagonal (BR divides 64)
    kv_desc = tdm.make_tensor_descriptor(base=KVT + (b64 * HK + hk) * NKV * (128 * 64), shape=(T * 128, 64),
                                         strides=(64, 1), block_shape=(KV_ROWS, 64), layout=SL)
    kv_buf = gl.allocate_shared_memory(gl.float8e4nv, [NBUF, KV_ROWS, 64], SL)
    for i in gl.static_range(NBUF - 1):
        kv_desc = _issue(i, kv_desc, kv_buf)
    tdm.async_wait(NBUF - 2)
    gl.barrier()
    kT = _op_k(kv_buf, 0, DOT_B)
    if LAZY:
        NR: gl.constexpr = MPW // 16
        for j in range(0, T - 1):
            kT, acc, lacc, m_i, kv_desc = _body_lazy(j, j % NBUF, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale,
                                                     kv_desc, kv_buf, WMMA, DOT_A, DOT_B, M, BN, NBUF, False, NR)
        kT, acc, lacc, m_i, kv_desc = _body_lazy(T - 1, (T - 1) % NBUF, q, kT, acc, lacc, m_i, ones, rows, cols,
                                                 qk_scale, kv_desc, kv_buf, WMMA, DOT_A, DOT_B, M, BN, NBUF, True, NR)
    else:
        if PP:
            for j in range(0, T - 1):
                kT, acc, lacc, m_i, kv_desc = _body_pp(j, j % NBUF, q, kT, acc, lacc, m_i, ones, rows, cols,
                                                       qk_scale, kv_desc, kv_buf, WMMA, DOT_A, DOT_B, M, BN, NBUF)
        else:
            for j in range(0, T - 1):
                kT, acc, lacc, m_i, kv_desc = _body(j, j % NBUF, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale,
                                                    kv_desc, kv_buf, WMMA, DOT_A, DOT_B, M, BN, NBUF, False)
        kT, acc, lacc, m_i, kv_desc = _body(T - 1, (T - 1) % NBUF, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale,
                                            kv_desc, kv_buf, WMMA, DOT_A, DOT_B, M, BN, NBUF, True)

    l_i = gl.max(lacc, 1)
    acc = acc * (v_scale / l_i)[:, None]
    do_ = gl.arange(0, D, layout=gl.SliceLayout(0, WMMA))
    gl.store(O + b64 * sob + rows[:, None] * sos + hr[:, None] * soh + do_[None, :], acc.to(O.dtype.element_ty))
    gl.store(LSE + (b64 * H + hr) * S + rows, (m_i + gl.log2(l_i)) * 0.6931471805599453)


# ----------------------------------------------------------------------------------------------
# K / V quantization (delayed scales, as _kv_quant_kernel) + the forward's KV tiles
# ----------------------------------------------------------------------------------------------


@triton.jit
def _kvq_tiles2_kernel(K, V, K8, V8, KVT, DEQ, SC, PART, skb, sks, svb, svs, s8kb, s8ks, s8vb, s8vs, NT, NPROG,
                       HK: tl.constexpr, D: tl.constexpr, KVT2=None, KT2: tl.constexpr = False):
    """One program = 64 positions x all HK kv heads of one batch (rows of HK D contiguous elements: head stride D):
    K / V bf16 -> e4m3 with the delayed scales DEQ[4] / DEQ[5] (SC[1], SC[2] <- them), the natural K8 / V8 (the
    backward's), the KVT tiles (rows 0-63 K, 64-127 V^T), amax partials PART[pid] (K), PART[NPROG + pid] (V)."""
    t = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    pid = b * NT + t
    kd = tl.load(DEQ + 4)
    vd = tl.load(DEQ + 5)
    if pid == 0:
        tl.store(SC + 1, kd)
        tl.store(SC + 2, vd)
    m = tl.arange(0, 64)
    c = tl.arange(0, HK * D)
    pos = t * 64 + m
    x = tl.load(K + b * skb + pos[:, None] * sks + c[None, :]).to(tl.float32)
    y = tl.load(V + b * svb + pos[:, None] * svs + c[None, :]).to(tl.float32)
    tl.store(PART + pid, tl.max(tl.max(tl.abs(x), 1), 0))
    tl.store(PART + NPROG + pid, tl.max(tl.max(tl.abs(y), 1), 0))
    k8 = (x * (1.0 / kd)).to(K8.dtype.element_ty)
    v8 = (y * (1.0 / vd)).to(V8.dtype.element_ty)
    tl.store(K8 + b * s8kb + pos[:, None] * s8ks + c[None, :], k8)
    tl.store(V8 + b * s8vb + pos[:, None] * s8vs + c[None, :], v8)
    h3 = tl.arange(0, HK)[:, None, None]
    r3 = tl.arange(0, 64)[None, :, None]
    c3 = tl.arange(0, 64)[None, None, :]
    base = KVT + ((b * HK + h3) * NT + t) * (128 * 64)
    tl.store(base + r3 * 64 + c3, tl.permute(tl.reshape(k8, [64, HK, D]), [1, 0, 2]))  # [h, pos, d]
    tl.store(base + (64 + r3) * 64 + c3, tl.permute(tl.reshape(v8, [64, HK, D]), [1, 2, 0]))  # [h, d, pos]
    if KT2:  # GPTOSS_FP8_ATTN_FUSED_PRE: the backward dQ tiles (gptoss_fp8_attn_gluon.kv_tiles: K^T, V, K)
        base2 = KVT2 + ((b * HK + h3) * NT + t) * (256 * 64)
        k3 = tl.reshape(k8, [64, HK, D])
        tl.store(base2 + r3 * 64 + c3, tl.permute(k3, [1, 2, 0]))  # rows 0-63 K^T [h, d, pos]
        tl.store(base2 + (64 + r3) * 64 + c3, tl.permute(tl.reshape(v8, [64, HK, D]), [1, 0, 2]))  # V [h, pos, d]
        tl.store(base2 + (128 + r3) * 64 + c3, tl.permute(k3, [1, 0, 2]))  # rows 128-191 K [h, pos, d]


@triton.jit
def _kvq_tiles_kernel(K, V, K8, V8, KVT, DEQ, SC, PART, skb, sks, skh, svb, svs, svh, s8kb, s8ks, s8kh,
                      s8vb, s8vs, s8vh, NT, NPROG, D: tl.constexpr):
    """As _kvq_tiles2_kernel for any strides: one program = 64 positions of one kv head."""
    t = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    pid = (b * tl.num_programs(1) + hk) * NT + t
    kd = tl.load(DEQ + 4)
    vd = tl.load(DEQ + 5)
    if pid == 0:
        tl.store(SC + 1, kd)
        tl.store(SC + 2, vd)
    m = tl.arange(0, 64)
    d = tl.arange(0, D)
    pos = t * 64 + m
    x = tl.load(K + b * skb + hk * skh + pos[:, None] * sks + d[None, :]).to(tl.float32)
    y = tl.load(V + b * svb + hk * svh + pos[:, None] * svs + d[None, :]).to(tl.float32)
    tl.store(PART + pid, tl.max(tl.max(tl.abs(x), 1), 0))
    tl.store(PART + NPROG + pid, tl.max(tl.max(tl.abs(y), 1), 0))
    k8 = (x * (1.0 / kd)).to(K8.dtype.element_ty)
    v8 = (y * (1.0 / vd)).to(V8.dtype.element_ty)
    tl.store(K8 + b * s8kb + hk * s8kh + pos[:, None] * s8ks + d[None, :], k8)
    tl.store(V8 + b * s8vb + hk * s8vh + pos[:, None] * s8vs + d[None, :], v8)
    base = KVT + pid * (128 * 64)
    tl.store(base + m[:, None] * 64 + d[None, :], k8)
    tl.store(base + (64 + d[:, None]) * 64 + m[None, :], (tl.trans(y) * (1.0 / vd)).to(V8.dtype.element_ty))


def kv_quant_tiles(k, v, k8, v8, deq, sc, nw=8, kvt2=None):
    """K / V -> k8 / v8 (written), the forward tiles KVT; returns (kvt, amax partials [2 n], n). kvt2: optional
    [B, HK, S / 64, 256, 64] buffer for the backward's dQ tiles (else None is returned in its place: not written)."""
    b, s, hk, d = k.shape
    nt = s // 64
    kvt = torch.empty((b, hk, nt, 128, 64), dtype=k8.dtype, device=k.device)
    if all(x.stride(2) == d and x.stride(3) == 1 for x in (k, v, k8, v8)):
        n = b * nt
        part = torch.empty((2 * n,), dtype=torch.float32, device=k.device)
        extra = dict(KVT2=kvt2, KT2=True) if kvt2 is not None else {}
        _kvq_tiles2_kernel[(nt, b)](k, v, k8, v8, kvt, deq, sc, part, k.stride(0), k.stride(1), v.stride(0),
                                    v.stride(1), k8.stride(0), k8.stride(1), v8.stride(0), v8.stride(1), nt, n,
                                    HK=hk, D=d, num_warps=nw, **extra)
        return kvt, part, n
    assert kvt2 is None
    n = b * hk * nt
    part = torch.empty((2 * n,), dtype=torch.float32, device=k.device)
    _kvq_tiles_kernel[(nt, hk, b)](k, v, k8, v8, kvt, deq, sc, part, k.stride(0), k.stride(1), k.stride(2),
                                   v.stride(0), v.stride(1), v.stride(2), k8.stride(0), k8.stride(1), k8.stride(2),
                                   v8.stride(0), v8.stride(1), v8.stride(2), nt, n, D=d, num_warps=4)
    return kvt, part, n


def kv_tiles_ref(k8, v8):
    """Torch reference of the KVT tiles (tests)."""
    b, s, hk, d = k8.shape
    f = lambda x: x.view(torch.uint8).reshape(b, s // 64, 64, hk, d).permute(0, 3, 1, 2, 4)
    K, V = f(k8), f(v8)
    return torch.cat([K, V.transpose(-1, -2)], 3).contiguous().view(k8.dtype)


# MPW (rows per warp), NW, NBUF, PAD
CFG = tuple(int(x) for x in os.environ.get("GPTOSS_GL_FWDWS_CFG", "32,4,4,16").split(","))
WPE = int(os.environ.get("GPTOSS_GL_FWDWS_WPE", "0"))
PP = os.environ.get("GPTOSS_GL_FWDWS_PP", "0") == "1"  # warp-pipelined ping-pong (bit-identical, slower)
LAZY = os.environ.get("GPTOSS_GL_FWDWS_LAZY", "0") == "1"  # exact lazy rescale (bit-identical, slower on random data)
# LLVM function attributes: the co-execution scheduler with expert scheduling for this kernel only
ATTRS = os.environ.get("GPTOSS_GL_FWDWS_ATTRS", "amdgpu-sched-strategy=coexec,amdgpu-expert-scheduling-mode=true")


def n_part(b, s, h, hk, cfg=None):
    mpw, nw = (cfg or CFG)[:2]
    return s // (nw * mpw // (h // hk)) * hk * b


def gl_fp8_fwd(q, q8, kvt, o, lse, sink, sc, deq, amax_part, sm_scale, has_sink, cfg=None, pp=None, lazy=None,
               wpe=None, qdo=None):
    mpw, nw, nbuf, pad = cfg or CFG
    b, s, h, d = q.shape
    hk = kvt.shape[1]
    g = h // hk
    br = nw * mpw // g
    wpe = WPE if wpe is None else wpe
    pp = PP if pp is None else pp
    assert s % 64 == 0 and s % br == 0 and 64 % br == 0 and amax_part.numel() >= s // br * hk * b
    assert not pp or nbuf == 4
    opts = {"waves_per_eu": wpe} if wpe else {}
    if ATTRS:
        opts["llvm_fn_attrs"] = ATTRS
    _gl_fp8_fwd_ws_kernel[(s // br * hk * b,)](
        q, q8, kvt, o, lse, sink, sc, deq, amax_part,
        q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        s, b, sm_scale,
        HK=hk, G=g, D=d, MPW=mpw, NW=nw, NBUF=nbuf, PAD=pad, HAS_SINK=has_sink, PP=pp,
        LAZY=LAZY if lazy is None else lazy, num_warps=nw, **opts, **(dict(QDO=qdo, QT=True) if qdo is not None else {}),
    )


_ARCH = {}
LOG = os.environ.get("GPTOSS_GL_FWDWS_LOG", "0") == "1"
_LOGGED = False


FUSED_PRE = os.environ.get("GPTOSS_FP8_ATTN_FUSED_PRE", "0") == "1"


def _bwd_tiles_ok(q, k, dev):
    """the Gluon backward (gptoss_fp8_attn_gluon) will take this layer's backward (so it consumes the tiles)."""
    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as F

    if not (F.GLUON_BWD and not F.QK_BF16):
        return False
    from primus_turbo.gluon.attention import gptoss_fp8_attn_gluon as _gl

    b, s, h, d = q.shape
    return _gl.supported(b, s, h, k.shape[2], d, -1, dev)


def supported(b, s, h, hk, d, win, device=None):
    if device is not None:
        if device not in _ARCH:
            _ARCH[device] = torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx1250")
        if not _ARCH[device]:
            return False
    mpw, nw = CFG[:2]
    return win < 0 and d == 64 and h % hk == 0 and h // hk == 8 and s % 64 == 0 and (nw * mpw // 8) <= 64


def fwd(q, k, v, sink, sm_scale, st, out_sbhd=False):
    """Drop-in for gptoss_sink_attn_fp8.fp8_attn_fwd (full causal, KV_DELAYED, not QK_BF16, SUM_DOT): same outputs."""
    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as F
    from primus_turbo.triton.attention.gptoss_sink_attn import _empty_like_layout

    global _LOGGED
    if LOG and not _LOGGED:
        print(f"[gptoss_fp8_attn] gluon fwd ws: q {tuple(q.shape)} cfg {CFG}", flush=True)
        _LOGGED = True
    b, s, h, d = q.shape
    hk = k.shape[2]
    dev = q.device
    st.ensure(dev)
    qd = F._dense(q)  # Q is read strided (no copy); Q8 / O take its layout if dense, else contiguous
    if not st.q_init:  # first step: current scaling for Q
        F._amax_into(q if qd else q.contiguous(), st.deq[0:], 0)
        st.q_init = True
    if not st.kv_init:  # first step: current scaling for K / V
        F._amax_into(k if F._dense(k) else k.contiguous(), st.deq[4:], 0)
        F._amax_into(v if F._dense(v) else v.contiguous(), st.deq[5:], 0)
        st.kv_init = True
    sc = torch.empty((4,), dtype=torch.float32, device=dev)
    lk = lambda t: torch.empty_strided(t.shape, t.stride(), dtype=F.FP8, device=dev) if F._dense(t) else \
        torch.empty(t.shape, dtype=F.FP8, device=dev)
    k8, v8 = lk(k), lk(v)
    # GPTOSS_FP8_ATTN_FUSED_PRE=1 (atsmall): the forward also writes the Gluon backward's Q / Q^T tiles and dQ K / V
    # tiles (kept on st._pre_tiles for the backward; byte copies of q8 / k8 / v8, so the backward is bit-identical),
    # removing the backward's two _tiles_kernel launches (their re-read of q8 / k8 / v8)
    kvt2 = qdo = None
    if FUSED_PRE and _bwd_tiles_ok(q, k, dev):
        kvt2 = torch.empty((b, hk, s // 64, 256, 64), dtype=F.FP8, device=dev)
        qdo = torch.empty((b, hk, s // 8, 256, 64), dtype=F.FP8, device=dev)
    kvt, kvpart, nkv = kv_quant_tiles(k, v, k8, v8, st.deq, sc, kvt2=kvt2)
    if kvt2 is not None and kvpart is not None and nkv != b * (s // 64):  # the strided kv kernel ran: not written
        kvt2 = qdo = None
    q8 = lk(q)
    o = _empty_like_layout(q) if qd else torch.empty((b, s, h, d), dtype=q.dtype, device=dev)
    if out_sbhd and o.is_contiguous() and b > 1:
        o = torch.empty((s, b, h, d), dtype=q.dtype, device=dev).permute(1, 0, 2, 3)
    lse = torch.empty((b, h, s), dtype=torch.float32, device=dev)
    part = torch.empty((n_part(b, s, h, hk),), dtype=torch.float32, device=dev)
    gl_fp8_fwd(q, q8, kvt, o, lse, sink if sink is not None else lse, sc, st.deq, part, sm_scale, sink is not None,
               qdo=qdo)
    st._pre_tiles = (qdo, kvt2) if qdo is not None else None
    del kvt
    F._fin_kernel[(3,)](part, part.numel(), kvpart, nkv, kvpart[nkv:], nkv, st.deq, I0=0, I1=4, I2=5,
                        M0=0, M1=0, M2=0, margin=1.0, BLOCK=1024, num_warps=4)
    return o, lse, q8, k8, v8, sc, None
