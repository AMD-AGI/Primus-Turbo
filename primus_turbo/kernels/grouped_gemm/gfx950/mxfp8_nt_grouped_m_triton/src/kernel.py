###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The persistent grouped-M MXFP8 Triton kernel and its launcher, moved from main (see ``provenance`` in the manifest).

From ``primus_turbo/triton/grouped_gemm/grouped_gemm_fp8_kernel.py``: ``VEC_SIZE``,
``_grouped_mxfp8_persistent_gemm_kernel`` (unchanged) and ``grouped_gemm_mxfp8_triton_kernel``, which writes into the
``out`` it is given instead of allocating one. From ``primus_turbo/triton/grouped_gemm/grouped_gemm_helper.py``:
``NUM_XCDS`` and ``_chiplet_transform_chunked`` (unchanged). The compiler knobs are the component ``triton/gemm_host``.
The checks of a call are in ``entry.py``.
"""

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_knobs

# ===============================================================================
# Hardware constants
# ===============================================================================

NUM_XCDS = 8


@triton.jit
def _chiplet_transform_chunked(
    pid,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    if pid > (NUM_SMS // (NUM_XCDS * CHUNK_SIZE)) * (NUM_XCDS * CHUNK_SIZE):
        return pid
    local_pid = pid // NUM_XCDS
    chunk_idx = local_pid // CHUNK_SIZE
    pos_in_chunk = local_pid % CHUNK_SIZE
    xcd = pid % NUM_XCDS
    return chunk_idx * NUM_XCDS * CHUNK_SIZE + xcd * CHUNK_SIZE + pos_in_chunk


# ###########################################################################
#
#  PART 3 — MXFP8 (MX_BLOCKWISE) Grouped GEMM
#
#  Persistent grouped MXFP8 kernels (gfx950) mirroring the blockwise kernels'
#  scheduling, but the inner K-loop uses hardware block-scaled MMA via
#  tl.dot_scaled with E8M0 (VEC_SIZE=32) scales (e4m3 / e5m2 elements). Scales
#  are stored transposed (K/32, M) / (G, K/32, N) for a coalesced per-K-iter
#  load, transposed back in-reg for tl.dot_scaled.
#
#    forward (NT):   C[g] = A[g] @ B[g]^T
#    variable-K wgrad: C[g] = LHS[g] @ RHS[g]^T, reduction over the padded M_g
#
# ###########################################################################


VEC_SIZE = 32


@triton.jit
def _grouped_mxfp8_persistent_gemm_kernel(
    A,
    B,
    C,
    A_scale,  # (K//32, total_M) uint8 (e8m0, transposed for coalesced load)
    B_scale,  # (G, K//32, N) uint8 (e8m0, transposed)
    rd_offs_ptr,  # (G+1) int64 — padded per-group offsets (read A / A_scale along M)
    out_offs_ptr,  # (G+1) int64 — real per-group offsets (write C, tile count)
    G,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsg,
    stride_bsn,
    stride_bsk,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    VEC: tl.constexpr,
    EVEN_K: tl.constexpr,
    A_FMT: tl.constexpr,  # "e4m3"/"e5m2" — A and B formats are independent (HYBRID
    B_FMT: tl.constexpr,  # uses e4m3 weights with e5m2 grad_out in the bwd GEMMs)
):
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    total_tiles: tl.int32 = 0
    for _g in range(G):
        m_g = (tl.load(out_offs_ptr + _g + 1) - tl.load(out_offs_ptr + _g)).to(tl.int32)
        total_tiles += tl.cdiv(m_g, BLOCK_SIZE_M) * num_pid_n

    tl.assume(stride_am > 0)
    tl.assume(stride_cm > 0)

    for global_tile_id in range(pid, total_tiles, NUM_SMS):
        # ── locate group (linear scan) ──
        group_idx: tl.int32 = 0
        tile_start: tl.int32 = 0
        cumsum: tl.int32 = 0
        for _g in range(G):
            m_g_i = (tl.load(out_offs_ptr + _g + 1) - tl.load(out_offs_ptr + _g)).to(tl.int32)
            tiles_g = tl.cdiv(m_g_i, BLOCK_SIZE_M) * num_pid_n
            new_cumsum = cumsum + tiles_g
            if global_tile_id >= new_cumsum:
                group_idx = _g + 1
                tile_start = new_cumsum
            cumsum = new_cumsum

        local_tile = global_tile_id - tile_start
        m_rd = tl.load(rd_offs_ptr + group_idx)  # int64 — padded read base (A / A_scale)
        m_out = tl.load(out_offs_ptr + group_idx)  # int64 — real write base (C)
        M_g = (tl.load(out_offs_ptr + group_idx + 1) - m_out).to(tl.int32)
        tiles_m_g = tl.cdiv(M_g, BLOCK_SIZE_M)

        # ── swizzle ──
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m_g - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rk = tl.arange(0, BLOCK_SIZE_K)
        rks = tl.arange(0, BLOCK_SIZE_K // VEC)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # base pointers; B loaded directly as (BK, BN) (K contiguous) — no in-reg
        # transpose. Scales stored transposed (K/VEC, M)/(G, K/VEC, N) for a
        # coalesced load, transposed back in-reg for tl.dot_scaled.
        A_BASE = A + (m_rd + rm[:, None]) * stride_am + rk[None, :] * stride_ak
        B_BASE = B + group_idx.to(tl.int64) * stride_bg + rk[:, None] * stride_bk + rn[None, :] * stride_bn
        AS_BASE = A_scale + rks[:, None] * stride_ask + (m_rd + rm[None, :]) * stride_asm
        BS_BASE = (
            B_scale
            + group_idx.to(tl.int64) * stride_bsg
            + rks[:, None] * stride_bsk
            + rn[None, :] * stride_bsn
        )

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        loop_k = tl.cdiv(K, BLOCK_SIZE_K)
        if not EVEN_K:
            loop_k -= 1  # last partial K-block handled separately (masked)
        for ki in range(0, loop_k):
            a = tl.load(tl.multiple_of(A_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)  # (BM, BK)
            b = tl.load(tl.multiple_of(B_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)  # (BK, BN)
            a_s = tl.trans(tl.load(AS_BASE))  # (BK//VEC, BM) -> (BM, BK//VEC)
            b_s = tl.trans(tl.load(BS_BASE))  # (BK//VEC, BN) -> (BN, BK//VEC)
            acc = tl.dot_scaled(a, a_s, A_FMT, b, b_s, B_FMT, acc)
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk
            AS_BASE += (BLOCK_SIZE_K // VEC) * stride_ask
            BS_BASE += (BLOCK_SIZE_K // VEC) * stride_bsk

        if not EVEN_K:
            # Masked tail K-block: A/B padded with 0 (scale buffer is K-padded,
            # so its tail-block load is in-bounds and the 0 data contributes 0).
            k_mask = loop_k * BLOCK_SIZE_K + rk < K
            a = tl.load(
                tl.multiple_of(A_BASE, (1, 16)),
                mask=k_mask[None, :],
                other=0.0,
                cache_modifier=CACHE_MODIFIER,
            )
            b = tl.load(
                tl.multiple_of(B_BASE, (16, 1)),
                mask=k_mask[:, None],
                other=0.0,
                cache_modifier=CACHE_MODIFIER,
            )
            a_s = tl.trans(tl.load(AS_BASE))
            b_s = tl.trans(tl.load(BS_BASE))
            acc = tl.dot_scaled(a, a_s, A_FMT, b, b_s, B_FMT, acc)

        c = acc.to(C.type.element_ty)
        rm_s = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn_s = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < M_g) & (rn_s[None, :] < N)
        C_ = C + (m_out + rm_s[:, None]) * stride_cm + rn_s[None, :] * stride_cn
        tl.store(C_, c, c_mask)


@scoped_amd_knobs
def grouped_gemm_mxfp8_triton_kernel(
    a,
    a_scale,
    b,
    b_scale,
    group_offs,
    N,
    K,
    group_offs_out=None,
    out_dtype=torch.bfloat16,
    num_cu=None,
    out=None,
):
    """A(M_in,K) @ B(G,N,K)^T → C. scales are e8m0 viewed as uint8.

    group_offs: padded per-group offsets to read A/A_scale (M_in layout).
    group_offs_out: real per-group offsets to write C (defaults to group_offs).
    C is over-allocated to a.shape[0] (padded) rows; group_offs_out packs each
    group tight and the caller slices C[:total_m].
    """
    if group_offs_out is None:
        group_offs_out = group_offs
    G = b.shape[0]
    # Kernel Cell: the result goes to the caller's ``out`` ([m, N], rows placed by group_offs_out); main allocated
    # (a.shape[0], N) here.
    c = torch.empty((a.shape[0], N), dtype=out_dtype, device=a.device) if out is None else out
    # scales come from the grouped MX quant in (free, K/VEC) layout:
    # a_scale (M, K/VEC), b_scale (G, N, K/VEC). The kernel reads them natively
    # via strides (no host transpose/copy).
    a_s = a_scale.view(torch.uint8)
    b_s = b_scale.view(torch.uint8)
    # Per-operand format (independent): supports E4M3 (both e4m3), E5M2 (both
    # e5m2) and HYBRID (e5m2 grad_out x e4m3 weight in the bwd GEMMs).
    a_fmt = "e5m2" if a.dtype == torch.float8_e5m2 else "e4m3"
    b_fmt = "e5m2" if b.dtype == torch.float8_e5m2 else "e4m3"
    cu = num_cu if num_cu is not None else torch.cuda.get_device_properties(a.device).multi_processor_count
    BM, BN, BK = 256, 256, 128
    m_alloc = a.shape[0]  # padded upper bound on output rows
    avg_m = max(m_alloc // max(G, 1), 1)
    tiles_n = (N + BN - 1) // BN
    GM = 8 if min((avg_m + BM - 1) // BM, tiles_n) < 16 else 4
    total_tiles = ((m_alloc + BM - 1) // BM + G) * tiles_n  # padded upper bound
    num_sms = min(total_tiles, cu)
    chunk = 64 if num_sms >= NUM_XCDS * 64 else 32
    grid = (num_sms,)
    _grouped_mxfp8_persistent_gemm_kernel[grid](
        a,
        b,
        c,
        a_s,
        b_s,
        group_offs,
        group_offs_out,
        G,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        c.stride(0),
        c.stride(1),
        a_s.stride(0),  # stride_asm (M);  a_s is (M, K/VEC)
        a_s.stride(1),  # stride_ask (K/VEC, contiguous)
        b_s.stride(0),  # stride_bsg
        b_s.stride(1),  # stride_bsn (N);  b_s is (G, N, K/VEC)
        b_s.stride(2),  # stride_bsk (K/VEC, contiguous)
        BLOCK_SIZE_M=BM,
        BLOCK_SIZE_N=BN,
        BLOCK_SIZE_K=BK,
        GROUP_SIZE_M=GM,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk,
        CACHE_MODIFIER=".ca",
        VEC=VEC_SIZE,
        EVEN_K=(K % BK == 0),
        A_FMT=a_fmt,
        B_FMT=b_fmt,
        num_warps=8,
        num_stages=2,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return c
