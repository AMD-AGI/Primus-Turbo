###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS FP8 (e4m3, per-tensor) full-causal sink attention forward in Gluon for gfx1250.

Same math, scales, inputs and outputs as gptoss_sink_attn_fp8._fp8_fwd_kernel (+ its _kv_quant_kernel), bit for bit:
one CTA = BM query rows of one q head, 64-key steps in the same order (the unmasked kv tiles, then the BM / 64 tiles
crossing the diagonal, masked); per step m_new = max(m, rowmax(S) qk_scale - 8), alpha = exp2(m - m_new),
P = exp2(fma(S, qk_scale, -m_new)) (2^8 P), P8 = e4m3(P), lacc = P8 ones + alpha lacc, acc = P8 V + alpha acc (WMMA
16x16x64 with the rescaled accumulator as C, as Triton's dot + add combine).
Restructured for gfx1250:
  * K / V arrive pre-tiled: KVF [B, HK, S / 64, 128, 64] e4m3 per 64-key tile, rows 0-63 K [keys, D], rows 64-127
    V^T [D, keys] (written by the K / V quantization kernel, which also writes the plain K8 / V8 for the backward),
    so both B operands are K-contiguous LDS reads (no ds_load_tr8), one TDM load per step into an NBUF ring shared
    by the warps, one barrier per step; the next step's K^T operand is read from LDS under this step's softmax;
  * Q is read (bf16, strided) straight into the WMMA A-operand layout, quantized there (amax partial, Q8 store).
"""

import os

import torch
import triton
import triton.language as tl
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

KV_ROWS = gl.constexpr(128)  # K [64, 64] + V^T [64, 64] per 64-key tile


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
def _k_op(kv_buf, slot, DOT_B: gl.constexpr):
    """K^T [D, keys] (B of S = Q K^T) from the K tile [keys, D]: D-contiguous."""
    return kv_buf.index(slot).slice(0, 64, 0).permute([1, 0]).load(layout=DOT_B)


@gluon.jit
def _v_op(kv_buf, slot, DOT_B: gl.constexpr):
    """V [keys, D] (B of P V) from the V^T tile [D, keys]: key-contiguous."""
    return kv_buf.index(slot).slice(64, 64, 0).permute([1, 0]).load(layout=DOT_B)


@gluon.constexpr_function
def _any_lt_constraints(n):
    return "=&s," + ",".join(["v"] * (2 * n)) + ",~{vcc},~{scc}"


@gluon.constexpr_function
def _any_lt_asm(outputs, inputs):
    """Wave-uniform lane mask of a < b over every row value the lane holds (0: no row of the wave changed)."""
    out = outputs[0][0]
    a, b = inputs
    lines = [f"v_cmp_lt_f32_e64 {out}, {a[0]}, {b[0]}"]
    for x, y in zip(a[1:], b[1:]):
        lines.append(f"v_cmp_lt_f32_e64 vcc_lo, {x}, {y}")
        lines.append(f"s_or_b32 {out}, {out}, vcc_lo")
    return "\n".join(lines)


# x *= alpha for 8 elements unless the wave-uniform flag (an SGPR) is 0: outputs tied to x
_RESCALE_ASM = gl.constexpr("s_cmp_eq_u32 $24, 0\n s_cbranch_scc1 .Lrs_skip_${:uid}\n" +
                            "\n".join(f" v_mul_f32 ${i}, ${8 + i}, ${16 + i}" for i in range(8)) +
                            "\n.Lrs_skip_${:uid}:")
_RESCALE_CONS = gl.constexpr(",".join(["=v"] * 8 + [str(i) for i in range(8)] + ["v"] * 8 + ["s"] * 8 + ["~{scc}"]))


@gluon.jit
def _fwd_step(j, slot, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale, kv_desc, kv_buf,
              WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
              NBUF: gl.constexpr, MASK: gl.constexpr, DBG: gl.constexpr, LAZY: gl.constexpr,
              NR: gl.constexpr, VLATE: gl.constexpr, TAU: gl.constexpr):
    if DBG == 7 or DBG == 8 or DBG == 9 or DBG == 10:  # cost probe: no V LDS read (V := K^T operand; garbage)
        v = kT
    elif not VLATE:
        v = _v_op(kv_buf, slot, DOT_B)
    s = gl.amd.cdna5.wmma(q, kT, gl.zeros([BM, BN], gl.float32, layout=WMMA))
    # the next tile: wait for its TDM load, one barrier (every warp is done with the slot refilled now), refill,
    # read the next K^T operand under this step's softmax
    if DBG != 5:  # cost probe 5: no TDM wait / barrier (garbage results)
        tdm.async_wait(NBUF - 3)
        gl.barrier()
    kv_desc = _issue((slot + NBUF - 1) % NBUF, kv_desc, kv_buf)
    if DBG != 9 and DBG != 10:  # cost probes 9 / 10: no LDS operand reads (K^T, V: the prologue's; garbage)
        kT = _k_op(kv_buf, (slot + 1) % NBUF, DOT_B)
    if MASK:
        s = gl.where(j * BN + cols[None, :] <= rows[:, None], s, float("-inf"))
    if DBG == 4 or DBG == 6 or DBG == 7 or DBG == 9:  # cost probe: no row max
        m_new = m_i + 0.001
    else:
        m_new = gl.maximum(m_i, gl.max(s, 1) * qk_scale - 8.0)
    if LAZY:
        # lazy rescale. LAZY 1 (exact, bit-identical): alpha = exp2(m - m_new) == 1 for every row whose max did not
        # grow and acc * 1 == acc, so a wave none of whose rows' max grew skips acc / lacc *= alpha (one wave-uniform
        # SALU branch inside the multiply asm: no VALU slots). LAZY 2: a row's max only moves when it grows by more
        # than TAU (P <= 2^(8 + TAU) <= 448: e4m3 range), FA4-style, so the waves skip almost every rescale.
        if LAZY == 2:
            m_new = gl.where(m_new > m_i + TAU, m_new, m_i)
        chg = gl.inline_asm(_any_lt_asm, _any_lt_constraints(NR), [m_i, m_new], gl.int32, is_pure=True)
        alpha = gl.exp2(m_i - m_new)
        acc = gl.inline_asm_elementwise(_RESCALE_ASM, _RESCALE_CONS, [acc, alpha[:, None], chg], dtype=gl.float32,
                                        is_pure=True, pack=8)
        lacc = gl.inline_asm_elementwise(_RESCALE_ASM, _RESCALE_CONS, [lacc, alpha[:, None], chg],
                                         dtype=gl.float32, is_pure=True, pack=8)
    else:
        alpha = gl.exp2(m_i - m_new)
    if DBG == 6 or DBG == 7 or DBG == 9:  # cost probe: softmax = one fma
        p = gl.fma(s, qk_scale, -m_new[:, None])
        alpha = m_new
    elif DBG == 1:  # cost probe: no exp
        p = gl.fma(s, qk_scale, -m_new[:, None])
    else:
        p = gl.exp2(gl.fma(s, qk_scale, -m_new[:, None]))
    p8 = gl.convert_layout(p.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    if VLATE:  # V read after the softmax (shorter live range: fewer VGPRs)
        v = _v_op(kv_buf, slot, DOT_B)
    if DBG == 2 or DBG == 6 or DBG == 7 or DBG == 9:  # cost probe: no rescale
        lacc = gl.amd.cdna5.wmma(p8, ones, lacc)
        acc = gl.amd.cdna5.wmma(p8, v, acc)
    elif DBG == 3:  # cost probe: no P V / ones products
        acc = acc * alpha[:, None] + p.to(gl.float8e4nv).to(gl.float32)
    elif LAZY:
        lacc = gl.amd.cdna5.wmma(p8, ones, lacc)
        acc = gl.amd.cdna5.wmma(p8, v, acc)
    else:
        lacc = gl.amd.cdna5.wmma(p8, ones, lacc * alpha[:, None])
        acc = gl.amd.cdna5.wmma(p8, v, acc * alpha[:, None])
    return kT, acc, lacc, m_new, kv_desc


@gluon.jit
def _fwd_step_pipe(j, slot, q, s, acc, lacc, m_i, ones, rows, cols, qk_scale, kv_desc, kv_buf,
                   WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, BM: gl.constexpr,
                   BN: gl.constexpr, NBUF: gl.constexpr, MASK: gl.constexpr):
    """Software-pipelined step: S of this tile was issued last step; the next tile's S = Q K^T is issued before
    this tile's softmax (its WMMA latency hides under it)."""
    tdm.async_wait(NBUF - 3)
    gl.barrier()
    kv_desc = _issue((slot + NBUF - 1) % NBUF, kv_desc, kv_buf)
    kT = _k_op(kv_buf, (slot + 1) % NBUF, DOT_B)
    s_next = gl.amd.cdna5.wmma(q, kT, gl.zeros([BM, BN], gl.float32, layout=WMMA))
    if MASK:
        s = gl.where(j * BN + cols[None, :] <= rows[:, None], s, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(s, 1) * qk_scale - 8.0)
    alpha = gl.exp2(m_i - m_new)
    p = gl.exp2(gl.fma(s, qk_scale, -m_new[:, None]))
    p8 = gl.convert_layout(p.to(gl.float8e4nv), DOT_A, assert_trivial=True)
    v = _v_op(kv_buf, slot, DOT_B)
    lacc = gl.amd.cdna5.wmma(p8, ones, lacc * alpha[:, None])
    acc = gl.amd.cdna5.wmma(p8, v, acc * alpha[:, None])
    return s_next, acc, lacc, m_new, kv_desc


@gluon.jit
def _issue2(slot, kv_desc, kv_buf):
    tdm.async_load(kv_desc, None, kv_buf.index(slot))
    return tdm.update_tensor_descriptor(kv_desc, add_offsets=[256, 0], clamp_bounds=True)


@gluon.jit
def _fwd_pair(jp, slot, q, acc, lacc, m_i, ones, rows, cols, qk_scale, kv_desc, kv_buf,
              WMMA: gl.constexpr, DOT_A: gl.constexpr, DOT_B: gl.constexpr, BM: gl.constexpr, NBUF: gl.constexpr,
              MASK: gl.constexpr):
    """PAIR: one softmax step over 128 keys (two 64-key KV tiles, one TDM load): one row max / rescale per 128 keys
    (not bit-identical to the 64-key steps of the Triton kernel: same math, coarser max updates)."""
    tdm.async_wait(NBUF - 2)
    gl.barrier()
    kv_desc = _issue2((slot + NBUF - 1) % NBUF, kv_desc, kv_buf)
    tile = kv_buf.index(slot)
    s_a = gl.amd.cdna5.wmma(q, tile.slice(0, 64, 0).permute([1, 0]).load(layout=DOT_B),
                            gl.zeros([BM, 64], gl.float32, layout=WMMA))
    s_b = gl.amd.cdna5.wmma(q, tile.slice(128, 64, 0).permute([1, 0]).load(layout=DOT_B),
                            gl.zeros([BM, 64], gl.float32, layout=WMMA))
    if MASK:
        s_a = gl.where(jp * 128 + cols[None, :] <= rows[:, None], s_a, float("-inf"))
        s_b = gl.where(jp * 128 + 64 + cols[None, :] <= rows[:, None], s_b, float("-inf"))
    m_new = gl.maximum(m_i, gl.maximum(gl.max(s_a, 1), gl.max(s_b, 1)) * qk_scale - 8.0)
    alpha = gl.exp2(m_i - m_new)
    acc = acc * alpha[:, None]
    lacc = lacc * alpha[:, None]
    p8 = gl.convert_layout(gl.exp2(gl.fma(s_a, qk_scale, -m_new[:, None])).to(gl.float8e4nv), DOT_A,
                           assert_trivial=True)
    v = tile.slice(64, 64, 0).permute([1, 0]).load(layout=DOT_B)
    lacc = gl.amd.cdna5.wmma(p8, ones, lacc)
    acc = gl.amd.cdna5.wmma(p8, v, acc)
    p8 = gl.convert_layout(gl.exp2(gl.fma(s_b, qk_scale, -m_new[:, None])).to(gl.float8e4nv), DOT_A,
                           assert_trivial=True)
    v = tile.slice(192, 64, 0).permute([1, 0]).load(layout=DOT_B)
    lacc = gl.amd.cdna5.wmma(p8, ones, lacc)
    acc = gl.amd.cdna5.wmma(p8, v, acc)
    return acc, lacc, m_new, kv_desc


@gluon.jit
def _gl_fp8_fwd_kernel(Q, Q8, KVF, O, LSE, SINK, SC, DEQ, AMAX,
                       sqb, sqs, sqh, s8b, s8s, s8h, sob, sos, soh,
                       S, sm_scale,
                       H: gl.constexpr, HK: gl.constexpr, D: gl.constexpr, HAS_SINK: gl.constexpr,
                       BM: gl.constexpr, NW: gl.constexpr, NBUF: gl.constexpr, PAD: gl.constexpr,
                       DBG: gl.constexpr = 0, LAZY: gl.constexpr = 0,
                       VLATE: gl.constexpr = 0, NX: gl.constexpr = 1, PIPE: gl.constexpr = 0,
                       TAU: gl.constexpr = 0.75, PAIR: gl.constexpr = 0):
    BN: gl.constexpr = 64
    G: gl.constexpr = H // HK
    gl.static_assert(D == 64)
    gl.static_assert(NBUF >= 3)
    gl.static_assert(NBUF <= 8)
    NR: gl.constexpr = BM // (16 * NW)  # row values per lane (WMMA m-tiles per warp)
    WMMA: gl.constexpr = gl.amd.AMDWMMALayout(3, True, _warp_bases(NW), [], [16, 16, 64])
    DOT_A: gl.constexpr = gl.DotOperandLayout(0, WMMA, 8)
    DOT_B: gl.constexpr = gl.DotOperandLayout(1, WMMA, 8)
    ROW: gl.constexpr = gl.SliceLayout(1, WMMA)
    SL: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, PAD]], [KV_ROWS, 64], [1, 0])

    # Triton's program order: heaviest q blocks first, then batch, head
    nmb = S // BM
    pid = gl.program_id(0)
    if NX > 1:
        # CTAs are dispatched round-robin over NX XCDs (separate L2s): map the G CTAs of the q heads sharing a kv
        # head (consecutive logical ids) onto one XCD, keeping the heavy-first order
        x = pid % NX
        i = pid // NX
        pid = (i // G) * (G * NX) + x * G + i % G
    nhb = gl.num_programs(0) // (nmb * H)
    pid_m = nmb - 1 - pid // (H * nhb)
    h = pid % H
    b = (pid // H) % nhb
    b64 = b.to(gl.int64)
    hk = h // G
    q_lo = pid_m * BM

    q_deq = gl.load(DEQ)
    if pid == 0:
        gl.store(SC, q_deq)
    qk_scale = sm_scale * 1.4426950408889634 * q_deq * gl.load(SC + 1)
    v_scale = gl.load(SC + 2)

    # Q: bf16 -> delayed-scaled e4m3 in the A-operand layout, amax partial, the FP8 copy for the backward
    ma = q_lo + gl.arange(0, BM, layout=gl.SliceLayout(1, DOT_A))
    da = gl.arange(0, D, layout=gl.SliceLayout(0, DOT_A))
    qf = gl.load(Q + b64 * sqb + h * sqh + ma[:, None] * sqs + da[None, :]).to(gl.float32)
    gl.store(AMAX + pid, gl.max(gl.max(gl.abs(qf), 1), 0))
    q = (qf * (1.0 / q_deq)).to(gl.float8e4nv)
    gl.store(Q8 + b64 * s8b + h * s8h + ma[:, None] * s8s + da[None, :], q)

    rows = q_lo + gl.arange(0, BM, layout=ROW)
    cols = gl.arange(0, BN, layout=gl.SliceLayout(0, WMMA))
    if HAS_SINK:
        m_i = gl.zeros([BM], gl.float32, layout=ROW) + gl.load(SINK + h).to(gl.float32) * 1.4426950408889634 - 8.0
        l0 = 256.0
    else:
        m_i = gl.full([BM], -1.0e30, gl.float32, layout=ROW)
        l0 = 0.0
    acc = gl.zeros([BM, D], gl.float32, layout=WMMA)
    lacc = gl.zeros([BM, 16], gl.float32, layout=WMMA) + l0
    ones = gl.full([BN, 16], 1.0, gl.float32, layout=DOT_B).to(gl.float8e4nv)

    NKV = S // BN
    T0 = q_lo // BN  # unmasked kv tiles
    T = T0 + BM // BN
    if PAIR:
        SL2: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[64, PAD]], [256, 64], [1, 0])
        kv_desc = tdm.make_tensor_descriptor(base=KVF + (b64 * HK + hk) * NKV * (128 * 64), shape=(T * 128, 64),
                                             strides=(64, 1), block_shape=(256, 64), layout=SL2)
        kv_buf = gl.allocate_shared_memory(gl.float8e4nv, [NBUF, 256, 64], SL2)
        for i in gl.static_range(NBUF - 1):
            kv_desc = _issue2(i, kv_desc, kv_buf)
        for jp in range(0, T0 // 2):
            acc, lacc, m_i, kv_desc = _fwd_pair(jp, jp % NBUF, q, acc, lacc, m_i, ones, rows, cols, qk_scale,
                                                kv_desc, kv_buf, WMMA, DOT_A, DOT_B, BM, NBUF, False)
        for jp in range(T0 // 2, T // 2):
            acc, lacc, m_i, kv_desc = _fwd_pair(jp, jp % NBUF, q, acc, lacc, m_i, ones, rows, cols, qk_scale,
                                                kv_desc, kv_buf, WMMA, DOT_A, DOT_B, BM, NBUF, True)
    else:
        kv_desc = tdm.make_tensor_descriptor(base=KVF + (b64 * HK + hk) * NKV * (128 * 64), shape=(T * 128, 64),
                                             strides=(64, 1), block_shape=(KV_ROWS, 64), layout=SL)
        kv_buf = gl.allocate_shared_memory(gl.float8e4nv, [NBUF, KV_ROWS, 64], SL)
        for i in gl.static_range(NBUF - 1):
            kv_desc = _issue(i, kv_desc, kv_buf)
        tdm.async_wait(NBUF - 2)
        gl.barrier()
        kT = _k_op(kv_buf, 0, DOT_B)
        if PIPE:
            s = gl.amd.cdna5.wmma(q, kT, gl.zeros([BM, BN], gl.float32, layout=WMMA))
            for j in range(0, T0):
                s, acc, lacc, m_i, kv_desc = _fwd_step_pipe(j, j % NBUF, q, s, acc, lacc, m_i, ones, rows, cols,
                                                            qk_scale, kv_desc, kv_buf, WMMA, DOT_A, DOT_B, BM, BN, NBUF,
                                                            False)
            for j in range(T0, T):
                s, acc, lacc, m_i, kv_desc = _fwd_step_pipe(j, j % NBUF, q, s, acc, lacc, m_i, ones, rows, cols,
                                                            qk_scale, kv_desc, kv_buf, WMMA, DOT_A, DOT_B, BM, BN, NBUF,
                                                            True)
        else:
          for j in range(0, T0):
            kT, acc, lacc, m_i, kv_desc = _fwd_step(j, j % NBUF, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale,
                                                    kv_desc, kv_buf, WMMA, DOT_A, DOT_B, BM, BN, NBUF, False, DBG, LAZY, NR, VLATE, TAU)
          for j in range(T0, T):
            kT, acc, lacc, m_i, kv_desc = _fwd_step(j, j % NBUF, q, kT, acc, lacc, m_i, ones, rows, cols, qk_scale,
                                                    kv_desc, kv_buf, WMMA, DOT_A, DOT_B, BM, BN, NBUF, True, DBG, LAZY, NR, VLATE, TAU)

    l_i = gl.max(lacc, 1)
    acc = acc * (v_scale / l_i)[:, None]
    co = gl.arange(0, D, layout=gl.SliceLayout(0, WMMA))
    gl.store(O + b64 * sob + h * soh + rows[:, None] * sos + co[None, :], acc.to(O.dtype.element_ty))
    gl.store(LSE + (b64 * H + h) * S + rows, (m_i + gl.log2(l_i)) * 0.6931471805599453)


# ----------------------------------------------------------------------------------------------
# K / V quantization (delayed scales, as _kv_quant_kernel) + the forward's KV tiles
# ----------------------------------------------------------------------------------------------


@triton.jit
def _kv_quant_tiles_kernel(K, V, K8, V8, KVF, DEQ, SC, PART,
                           skb, sks, skh, svb, svs, svh, s8kb, s8ks, s8kh, s8vb, s8vs, s8vh, NT,
                           D: tl.constexpr):
    """One 64-key tile of one kv head: K / V (bf16, strided) -> e4m3 with the delayed scales DEQ[4] / DEQ[5]
    (SC[1], SC[2] <- them), K8 / V8 (backward), KVF tile rows 0-63 K, 64-127 V^T, amax partials PART[pid] (K),
    PART[npart + pid] (V)."""
    t = tl.program_id(0)
    hk = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    nhk = tl.num_programs(1)
    pid = (b * nhk + hk) * NT + t
    npart = tl.num_programs(2) * nhk * NT
    kd = tl.load(DEQ + 4)
    vd = tl.load(DEQ + 5)
    if pid == 0:
        tl.store(SC + 1, kd)
        tl.store(SC + 2, vd)
    km = 1.0 / kd
    vm = 1.0 / vd
    n = t * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    x = tl.load(K + b * skb + hk * skh + n[:, None] * sks + d[None, :]).to(tl.float32)
    y = tl.load(V + b * svb + hk * svh + n[:, None] * svs + d[None, :]).to(tl.float32)
    tl.store(PART + pid, tl.max(tl.max(tl.abs(x), 1), 0))
    tl.store(PART + npart + pid, tl.max(tl.max(tl.abs(y), 1), 0))
    k8 = (x * km).to(K8.dtype.element_ty)
    v8 = (y * vm).to(V8.dtype.element_ty)
    tl.store(K8 + b * s8kb + hk * s8kh + n[:, None] * s8ks + d[None, :], k8)
    tl.store(V8 + b * s8vb + hk * s8vh + n[:, None] * s8vs + d[None, :], v8)
    base = KVF + pid * (128 * 64)
    r = tl.arange(0, 64)
    tl.store(base + r[:, None] * 64 + d[None, :], k8)
    tl.store(base + (64 + d[:, None]) * 64 + r[None, :], tl.trans(v8))


# BM, NW, NBUF, PAD, waves_per_eu (0: the compiler's choice)
CFG_FWD = tuple(int(x) for x in os.environ.get("GPTOSS_GL_FWD_CFG", "128,4,4,16,4").split(","))
DBG = int(os.environ.get("GPTOSS_GL_FWD_DBG", "0"))
# exact lazy rescale (bit-identical): skip acc / lacc *= alpha in a wave none of whose rows' max grew
LAZY = int(os.environ.get("GPTOSS_GL_FWD_LAZY", "0"))
TAU = float(os.environ.get("GPTOSS_GL_FWD_TAU", "0.75"))  # LAZY 2 threshold (log2 units, <= log2(448 / 256))
VLATE = int(os.environ.get("GPTOSS_GL_FWD_VLATE", "0"))
PIPE = int(os.environ.get("GPTOSS_GL_FWD_PIPE", "0"))
PAIR = int(os.environ.get("GPTOSS_GL_FWD_PAIR", "0"))  # 128-key softmax steps (not bit-identical)  # software-pipelined S = Q K^T (next tile's S under softmax)
NX = int(os.environ.get("GPTOSS_GL_FWD_NX", "1"))  # XCD-aware CTA remap (number of XCDs; 1: off)
# per-kernel LLVM function attributes (scheduler strategy etc.), e.g. "amdgpu-sched-strategy=max-ilp"
FATTR = os.environ.get("GPTOSS_GL_FWD_FATTR", "amdgpu-sched-strategy=iterative-maxocc,amdgpu-expert-scheduling-mode=false")


def supported(b, s, h, hk, d, win):
    return win < 0 and d == 64 and h % hk == 0 and s % 128 == 0


def _like(t, dense):
    return torch.empty_strided(t.shape, t.stride(), dtype=torch.float8_e4m3fn, device=t.device) if dense else \
        torch.empty(t.shape, dtype=torch.float8_e4m3fn, device=t.device)


def gl_fwd_kernel(q, q8, kvf, o, lse, sink, sc, deq, part, sm_scale, cfg=None):
    bm, nw, nbuf, pad, wpe = cfg or CFG_FWD
    b, s, h, d = q.shape
    hk = kvf.shape[1]
    _gl_fp8_fwd_kernel[(s // bm * h * b,)](
        q, q8, kvf, o, lse, sink if sink is not None else lse, sc, deq, part,
        q.stride(0), q.stride(1), q.stride(2), q8.stride(0), q8.stride(1), q8.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        s, sm_scale,
        H=h, HK=hk, D=d, HAS_SINK=sink is not None, BM=bm, NW=nw, NBUF=nbuf, PAD=pad, DBG=DBG, LAZY=LAZY, VLATE=VLATE, PIPE=PIPE, PAIR=PAIR, TAU=TAU, NX=NX if (s // bm * h * b) % (NX * (h // hk)) == 0 else 1, num_warps=nw,
        **({"waves_per_eu": wpe} if wpe else {}), **({"llvm_fn_attrs": FATTR} if FATTR else {}),
    )


def kv_quant_tiles(k, v, deq, sc):
    """K / V -> K8 / V8 (K / V's strides if dense, else contiguous: as the Triton path), KVF tiles, amax partials."""
    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as F

    b, s, hk, d = k.shape
    k8 = _like(k, F._dense(k))
    v8 = _like(v, F._dense(v))
    nt = s // 64
    kvf = torch.empty((b, hk, nt, 128, 64), dtype=torch.float8_e4m3fn, device=k.device)
    npart = b * hk * nt
    kvpart = torch.empty((2 * npart,), dtype=torch.float32, device=k.device)
    _kv_quant_tiles_kernel[(nt, hk, b)](
        k, v, k8, v8, kvf, deq, sc, kvpart,
        k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        k8.stride(0), k8.stride(1), k8.stride(2), v8.stride(0), v8.stride(1), v8.stride(2), nt,
        D=d, num_warps=4,
    )
    return k8, v8, kvf, kvpart, npart


def fwd(q, k, v, sink, sm_scale, st, out_sbhd=False):
    """Drop-in for gptoss_sink_attn_fp8.fp8_attn_fwd (full causal, KV_DELAYED, not QK_BF16): same outputs."""
    from primus_turbo.triton.attention import gptoss_sink_attn_fp8 as F
    from primus_turbo.triton.attention.gptoss_sink_attn import _empty_like_layout

    b, s, h, d = q.shape
    dev = q.device
    st.ensure(dev)
    qd = F._dense(q)
    if not st.q_init:  # first step: current scaling for Q
        F._amax_into(q if qd else q.contiguous(), st.deq[0:], 0)
        st.q_init = True
    if not st.kv_init:  # first step: current scaling for K / V
        F._amax_into(k if F._dense(k) else k.contiguous(), st.deq[4:], 0)
        F._amax_into(v if F._dense(v) else v.contiguous(), st.deq[5:], 0)
        st.kv_init = True
    sc = torch.empty((4,), dtype=torch.float32, device=dev)
    k8, v8, kvf, kvpart, npart = kv_quant_tiles(k, v, st.deq, sc)
    q8 = _like(q, qd)
    o = _empty_like_layout(q) if qd else torch.empty((b, s, h, d), dtype=q.dtype, device=dev)
    if out_sbhd and o.is_contiguous() and b > 1:
        o = torch.empty((s, b, h, d), dtype=q.dtype, device=dev).permute(1, 0, 2, 3)
    lse = torch.empty((b, h, s), dtype=torch.float32, device=dev)
    bm = CFG_FWD[0]
    part = torch.empty((s // bm * h * b,), dtype=torch.float32, device=dev)
    gl_fwd_kernel(q, q8, kvf, o, lse, sink, sc, st.deq, part, sm_scale)
    del kvf
    F._fin_kernel[(3,)](part, part.numel(), kvpart, npart, kvpart[npart:], npart, st.deq, I0=0, I1=4, I2=5,
                        M0=0, M1=0, M2=0, margin=1.0, BLOCK=1024, num_warps=4)
    return o, lse, q8, k8, v8, sc, None
