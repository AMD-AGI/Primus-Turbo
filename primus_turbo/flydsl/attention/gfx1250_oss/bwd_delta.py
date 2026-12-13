###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Row constants of the GPT-OSS attention backward (Triton): NL = -log2(e) lse, ND = -scale rowsum(O dO), and the
partial sums of the sink gradient, dsink_h = -sum_rows exp(sink_h - lse) rowsum(O dO)."""

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
BLOCK = 128


@triton.jit
def _delta_kernel(O, DO, DOC, LSE, NL, ND, SINK, DSP, sob, sos, soh, sdb, sds, sdh, S, H, HS, scale,
                  AMAX, K, V, skb, sks, skh, svb, svs, svh, HK,
                  BLOCK: tl.constexpr, D: tl.constexpr, HAS_SINK: tl.constexpr, COPY: tl.constexpr,
                  HAS_AMAX: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    cols = tl.arange(0, D)
    o = tl.load(O + b * sob + rows[:, None] * sos + h * soh + cols[None, :]).to(tl.float32)
    dob = tl.load(DO + b * sdb + rows[:, None] * sds + h * sdh + cols[None, :])
    if COPY:
        # dO into the kernels' contiguous [B, S, H, 64] layout (the caller's dO is strided: sbhd storage)
        tl.store(DOC + ((b * S + rows[:, None]) * H + h) * D + cols[None, :], dob)
    do = dob.to(tl.float32)
    if HAS_AMAX:
        # the k_dq guard's maxima (bwd_dq_sched): this program's max |dO|, |K|, |V| as fp32 bits, maxed as integers
        # (|x| bits order like |x|; a NaN's bits exceed inf's: it propagates and the guard fails closed), into
        # AMAX [3, programs] (plain stores; one atomic address for all programs costs ~0.45 ms) -> _amax_kernel
        nprog = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
        g = (b * tl.num_programs(1) + h) * tl.num_programs(0) + pid
        tl.store(AMAX + g, tl.max(tl.max(tl.abs(do).to(tl.int32, bitcast=True), 1), 0))
        mk = 0
        mv = 0
        if h < HK:
            kk = tl.load(K + b * skb + rows[:, None] * sks + h * skh + cols[None, :]).to(tl.float32)
            vv = tl.load(V + b * svb + rows[:, None] * svs + h * svh + cols[None, :]).to(tl.float32)
            mk = tl.max(tl.max(tl.abs(kk).to(tl.int32, bitcast=True), 1), 0)
            mv = tl.max(tl.max(tl.abs(vv).to(tl.int32, bitcast=True), 1), 0)
        tl.store(AMAX + nprog + g, mk)
        tl.store(AMAX + 2 * nprog + g, mv)
    delta = tl.sum(o * do, 1)
    r = (b * H + h) * S + rows
    lse = tl.load(LSE + r)
    tl.store(NL + r, -1.4426950408889634 * lse)
    tl.store(ND + r, -scale * delta)
    if HAS_SINK:
        s = tl.load(SINK + h % HS)
        p = tl.exp(s - lse)
        tl.store(DSP + (b * H + h) * tl.num_programs(0) + pid, -tl.sum(p * delta, 0))


@triton.jit
def _amax_kernel(P, OUT, N, BLOCK: tl.constexpr):
    # OUT[j] = max_i P[j, i] (int32 bits of |x|, j < 3): the bound's maxima for the k_dq guard
    j = tl.program_id(0)
    m = tl.zeros((BLOCK,), dtype=tl.int32)
    for i in range(0, N, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        m = tl.maximum(m, tl.load(P + j * N + idx, mask=idx < N, other=0))
    tl.store(OUT + j, tl.max(m, 0))


def delta(o, do, lse, sink, scale, hs, amax=None, k=None, v=None):
    """o / do [B, S, H, 64] (any batch / seq / head strides, unit stride on the head dim), lse [B, H, S] fp32 ->
    (NL, ND [B, H, S] fp32, dsink [hs] fp32 or None, dO as a contiguous [B, S, H, 64]: do itself if it is one, else
    a copy written by the same kernel). amax (int32 [3]): max |do|, |k|, |v| written into it (fp32 bits of the maxima; a NaN propagates)."""
    b, s, h, d = o.shape
    nl = torch.empty_like(lse)
    nd = torch.empty_like(lse)
    nblk = s // BLOCK
    has = sink is not None
    dsp = torch.empty((b, h, nblk), dtype=torch.float32, device=o.device) if has else nl
    copy = not do.is_contiguous()
    doc = torch.empty((b, s, h, d), dtype=do.dtype, device=do.device) if copy else do
    if amax is not None:
        part = torch.empty((3, nblk * h * b), dtype=torch.int32, device=o.device)
    _delta_kernel[(nblk, h, b)](
        o, do, doc, lse, nl, nd, sink if has else lse, dsp,
        o.stride(0), o.stride(1), o.stride(2), do.stride(0), do.stride(1), do.stride(2),
        s, h, hs if has else 1, float(scale),
        part if amax is not None else nl, k if amax is not None else o, v if amax is not None else o,
        *(k.stride()[:3] if amax is not None else (0, 0, 0)), *(v.stride()[:3] if amax is not None else (0, 0, 0)),
        k.shape[2] if amax is not None else 0,
        BLOCK=BLOCK, D=d, HAS_SINK=has, COPY=copy, HAS_AMAX=amax is not None, num_warps=4,
    )
    if amax is not None:
        _amax_kernel[(3,)](part, amax, part.shape[1], BLOCK=1024, num_warps=4)
    dsink = None
    if has:
        dsink = dsp.sum(dim=(0, 2)).view(-1, hs).sum(0) if h != hs else dsp.sum(dim=(0, 2))
    return nl, nd, dsink, doc
