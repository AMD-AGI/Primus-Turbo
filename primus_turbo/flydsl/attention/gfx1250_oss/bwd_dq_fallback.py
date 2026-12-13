###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The k_dq guard's repair tier (bwd: GUARD): dQ from the Triton sink attention's algorithm, device-gated.

Enqueued after every k_dq launch with no host sync: every program first loads the gate word (the number of items k_dq
stored failed in this call) and returns at once if it is 0, so a clean call costs two empty launches. Otherwise
delta = rowsum(O dO) and then dQ are recomputed from the call's own inputs only (q / k / v / dout / out / lse, not
k_delta's outputs) and dQ is overwritten in place. Full causal, no window: the only layers the FlyDSL kernels take (interface.supported sends sliding-window
and non-causal layers to the Triton sink attention; flash_attn_oss_bwd has no window argument). The kernels are
primus_turbo.triton.attention.gptoss_sink_attn's _sink_bwd_pre_kernel / _sink_bwd_dq_kernel (full-causal path, no
dsink partials) with the gate added, with its block sizes, so the result is that bwd's dQ."""

import torch
import triton
import triton.language as tl

from primus_turbo.triton.attention import gptoss_sink_attn as _ref

LOG2E = 1.4426950408889634


@triton.jit
def _gated_delta_kernel(
    GATE, O, DO, DELTA,
    sob, sos, soh, sdb, sds, sdh,
    S, H,
    BLOCK_M: tl.constexpr, D: tl.constexpr,
):
    if tl.load(GATE) == 0:
        return
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    o = tl.load(O + b * sob + h * soh + offs_m[:, None] * sos + offs_d[None, :]).to(tl.float32)
    do = tl.load(DO + b * sdb + h * sdh + offs_m[:, None] * sds + offs_d[None, :]).to(tl.float32)
    tl.store(DELTA + (b * H + h) * S + offs_m, tl.sum(o * do, 1))


@triton.jit
def _gated_dq_kernel(
    GATE, Q, K, V, DO, LSE, DELTA, DQ,
    sqb, sqs, sqh, skb, sks, skh, svb, svs, svh, sdb, sds, sdh, sdqb, sdqs, sdqh,
    S, H, G, qk_scale, sm_scale,
    LOAD_T: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
):
    if tl.load(GATE) == 0:
        return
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
    for start_n in range(0, q_lo, BLOCK_N):
        kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        p = tl.math.exp2(tl.dot(q, kt) * qk_scale - lse2[:, None])
        ds = p * (tl.dot(do, vt) - delta[:, None])
        if LOAD_T:
            dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
        else:
            dq += tl.dot(ds.to(q.dtype), tl.trans(kt))
    for start_n in range(q_lo, q_lo + BLOCK_M, BLOCK_N):
        kt = tl.load(kt_base + start_n * sks)
        vt = tl.load(vt_base + start_n * svs)
        p = tl.math.exp2(tl.dot(q, kt) * qk_scale - lse2[:, None])
        cols = start_n + offs_n
        p = tl.where(cols[None, :] <= offs_m[:, None], p, 0.0)
        ds = p * (tl.dot(do, vt) - delta[:, None])
        if LOAD_T:
            dq += tl.dot(ds.to(q.dtype), tl.load(kn_base + start_n * sks))
        else:
            dq += tl.dot(ds.to(q.dtype), tl.trans(kt))
    dq = dq * sm_scale
    tl.store(DQ + b * sdqb + h * sdqh + offs_m[:, None] * sdqs + offs_d[None, :], dq.to(DQ.dtype.element_ty))


def gated_dq(gate, dout, q, k, v, out, lse, dq, sm_scale):
    """dq <- the Triton sink bwd's dQ, on the GPU only if gate[0] != 0 (q / dq [B, S, H, D], k / v [B, S, Hk, D],
    out / dout any b / s / h strides, lse [B, H, S] natural log with the sink)."""
    b, s, h, d = q.shape
    hk = k.shape[2]
    if dout.stride(-1) != 1:
        dout = dout.contiguous()
    delta = torch.empty((b, h, s), dtype=torch.float32, device=q.device)
    _gated_delta_kernel[(s // _ref.PRE_BM, h, b)](
        gate, out, dout, delta,
        out.stride(0), out.stride(1), out.stride(2), dout.stride(0), dout.stride(1), dout.stride(2),
        s, h, BLOCK_M=_ref.PRE_BM, D=d, num_warps=4,
    )
    bm, bn, nw, ns = _ref.CFG["dq_full"]
    _gated_dq_kernel[(s // bm * h * b,)](
        gate, q, k, v, dout, lse, delta, dq,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), dout.stride(0), dout.stride(1), dout.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        s, h, h // hk, sm_scale * LOG2E, sm_scale,
        LOAD_T=_ref.DQ_LOAD_T, BLOCK_M=bm, BLOCK_N=bn, D=d, num_warps=nw, num_stages=ns,
    )
