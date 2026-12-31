###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Persistent Triton grouped-M GEMM (CPU-sync-free) of FP8 operands scaled per tensor,
NT and NN, with the launch configuration for gfx1250.

Migrated from main cacd0a7a: the device code of ``primus_turbo/triton/grouped_gemm/grouped_gemm_fp8_kernel.py``
(``_grouped_fp8_persistent_gemm_kernel`` and the tile counts it reads, ``_compute_tile_cumsum_kernel``)
and the XCD swizzle of ``grouped_gemm_helper.py`` are unchanged. ``_get_gg_fp8_tw_fwd_config`` is main's, reduced to
the branch of every architecture but gfx950 (tuned on gfx942). ``launch`` is ``grouped_gemm_fp8_tensorwise_triton_kernel`` writing into a given ``out``. See ``provenance`` in the manifest.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_knobs

from .origami_select import origama_select_params

NUM_XCDS = 8


@functools.lru_cache(maxsize=None)
def _cus_of(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def get_num_cus() -> int:
    """The CUs of the current GPU: main's ``primus_turbo.pytorch.core.utils.get_num_cus``, which is cached for the
    process; here once per GPU."""
    return _cus_of(torch.cuda.current_device())


def offline_select_gg_fp8(M_total, G, N, K, s_ak, s_bk):
    """FP8 grouped GEMM config from MI300X bench (out_gg_fp8_persistent_full.yaml).

    Returns (BM, BN, BK, GM, NUM_SMS, CHUNK, CA, CB).
    """
    is_tn = s_ak == 1 and s_bk == 1
    avg_m = max(M_total // max(G, 1), 1)

    BM, BN = 256, 256
    BK = 128 if is_tn else 64

    tiles_m_g = max(1, (avg_m + BM - 1) // BM)
    tiles_n = (N + BN - 1) // BN
    tiles_m_total = (M_total + BM - 1) // BM
    total_tiles = tiles_m_total * tiles_n

    if min(tiles_m_g, tiles_n) < 16:
        group_m = 8
    elif is_tn:
        group_m = 4
    else:
        group_m = 5

    cu_count = get_num_cus()
    num_sms = min(total_tiles, cu_count)
    chunk = 64 if num_sms >= NUM_XCDS * 64 else 32

    return BM, BN, BK, group_m, num_sms, chunk, ".ca", ".ca"


@functools.lru_cache(maxsize=256)
def _get_gg_fp8_tw_fwd_config(
    avg_m,
    N,
    K,
    out_dtype,
    a_dtype,
    b_dtype,
    trans_b,
    G,
    num_sms,
    M_total,
    stride_ak,
    stride_bk,
):
    """Cached kernel config for FP8 tensorwise grouped GEMM forward."""
    blk_m, blk_n, blk_k, group_m, grid_sms, chunk_size, cache_a, cache_b = offline_select_gg_fp8(
        M_total, G, N, K, stride_ak, stride_bk
    )
    num_stages_val = 2

    origami_params = origama_select_params(
        avg_m,
        N,
        K,
        out_dtype,
        a_dtype,
        b_dtype,
        trans_a=False,
        trans_b=trans_b,
    )
    if origami_params is not None:
        om, on, ok, ogm, oca, ocb = origami_params
        if (om, on, ok) == (blk_m, blk_n, blk_k):
            group_m = ogm
            cache_a = oca
            cache_b = ocb

    return blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size, grid_sms


# ===============================================================================
# Device code, unchanged
# ===============================================================================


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


@triton.jit()
def _compute_tile_cumsum_kernel(
    group_offs_ptr,  # [G+1] int64
    tile_cumsum_ptr,  # [G+1] int32 (output)
    G,  # runtime number of groups
    num_pid_n,  # runtime int = cdiv(N, BLOCK_SIZE_N)
    BLOCK_SIZE_M: tl.constexpr,
):
    """Single-program kernel; precomputes per-group cumulative tile counts."""
    cumsum: tl.int32 = 0
    tl.store(tile_cumsum_ptr, 0)
    for g in range(G):
        m_g = (tl.load(group_offs_ptr + g + 1) - tl.load(group_offs_ptr + g)).to(tl.int32)
        tiles_g = tl.cdiv(m_g, BLOCK_SIZE_M) * num_pid_n
        cumsum += tiles_g
        tl.store(tile_cumsum_ptr + g + 1, cumsum)


def _next_pow2(n: int) -> int:
    """Smallest power-of-two >= max(n, 1) (Triton tl.arange requires power-of-two)."""
    p = 1
    while p < max(n, 1):
        p <<= 1
    return p


@triton.jit()
def _grouped_fp8_persistent_gemm_kernel(
    # Pointers
    A,  # [M_total, K] FP8
    B,  # [G, ?, ?]  FP8 — (K,N) or (N,K) depending on trans_b
    C,  # [M_total, N] output (BF16/FP16)
    A_scale_ptr,  # per-tensor scale for A (scalar, fp32)
    B_scale_ptr,  # per-tensor scale for B (scalar, fp32)
    group_offs_ptr,  # [G+1] int64
    tile_cumsum_ptr,  # [G+1] int32 (precomputed cumulative tile counts)
    # Dimensions
    G,  # number of groups (runtime)
    N,
    K,
    # Strides
    stride_am,  # A row stride
    stride_bg,  # B group stride: b.stride(0)
    stride_bn,  # B N-stride (within a group)
    stride_cm,  # C row stride
    stride_cn,  # C col stride
    # Constexpr strides (for compiler optimisation)
    stride_ak: tl.constexpr,  # A K-stride (=1 when trans_a=False, contiguous)
    stride_bk: tl.constexpr,  # B K-stride (=1 when trans_b=True)
    # Tile config
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    MAX_G_NEXT_POW2: tl.constexpr,  # smallest pow2 >= G+1 (for tl.arange load)
):
    """Persistent grouped FP8 GEMM kernel (CPU-sync-free, per-tensor scaling)."""
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    # ── Load precomputed tile cumulative sums into registers (G is small) ──
    g_idx_arr = tl.arange(0, MAX_G_NEXT_POW2)
    g_valid_mask = g_idx_arr <= G  # valid range is [0..G]
    # Out-of-range entries are loaded as MAX_INT so that subsequent "<= global_tile_id"
    # comparisons never select them.
    tile_cumsum_arr = tl.load(
        tile_cumsum_ptr + g_idx_arr,
        mask=g_valid_mask,
        other=2147483647,
    ).to(tl.int32)
    total_tiles = tl.load(tile_cumsum_ptr + G).to(tl.int32)

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # Load per-tensor scales once (scalar)
    scale_a = tl.load(A_scale_ptr)
    scale_b = tl.load(B_scale_ptr)
    scale = scale_a * scale_b

    acc_dtype = tl.float32

    for global_tile_id in range(pid, total_tiles, NUM_SMS):
        # ── Find group via register-resident lookup (was O(G) scan with 2*G loads) ──
        # group_idx = number of g in [1..G] where tile_cumsum[g] <= global_tile_id;
        # equivalently, the unique g such that tile_cumsum[g] <= global_tile_id < tile_cumsum[g+1].
        le_mask = (tile_cumsum_arr <= global_tile_id) & (g_idx_arr >= 1) & (g_idx_arr <= G)
        group_idx = tl.sum(le_mask.to(tl.int32))
        # tile_start = tile_cumsum[group_idx]
        tile_start = tl.sum(tl.where(g_idx_arr == group_idx, tile_cumsum_arr, 0))

        # ── Group-local tile → (pid_m, pid_n) with GROUP_SIZE_M swizzle ──
        local_tile = global_tile_id - tile_start
        m_start_g = tl.load(group_offs_ptr + group_idx)  # keep int64 to avoid address overflow
        M_g = (tl.load(group_offs_ptr + group_idx + 1) - tl.load(group_offs_ptr + group_idx)).to(tl.int32)
        tiles_m_g = tl.cdiv(M_g, BLOCK_SIZE_M)

        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m_g - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        # ── Address computation ──
        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rk = tl.arange(0, BLOCK_SIZE_K)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # Cast group_idx to int64 to prevent overflow in B group offset
        group_offset_b = group_idx.to(tl.int64) * stride_bg

        A_BASE = A + m_start_g * stride_am + rm[:, None] * stride_am + rk[None, :] * stride_ak
        B_BASE = B + group_offset_b + rk[:, None] * stride_bk + rn[None, :] * stride_bn

        # ── K-loop ──
        loop_k = tl.cdiv(K, BLOCK_SIZE_K)
        if not EVEN_K:
            loop_k -= 1
        tl.assume(loop_k > 1)

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        for k in range(0, loop_k):
            if stride_ak == 1:
                a = tl.load(tl.multiple_of(A_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER_A)
            else:
                a = tl.load(tl.multiple_of(A_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER_A)

            if stride_bk == 1:
                b = tl.load(tl.multiple_of(B_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER_B)
            else:
                b = tl.load(tl.multiple_of(B_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER_B)

            acc += tl.dot(a, b)
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk

        if not EVEN_K:
            rk_last = loop_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            A_LAST = A + m_start_g * stride_am + rm[:, None] * stride_am + rk_last[None, :] * stride_ak
            B_LAST = B + group_offset_b + rk_last[:, None] * stride_bk + rn[None, :] * stride_bn
            if stride_ak == 1:
                A_LAST = tl.multiple_of(A_LAST, (1, 16))
            else:
                A_LAST = tl.multiple_of(A_LAST, (16, 1))
            if stride_bk == 1:
                B_LAST = tl.multiple_of(B_LAST, (16, 1))
            else:
                B_LAST = tl.multiple_of(B_LAST, (1, 16))
            a = tl.load(A_LAST, mask=rk_last[None, :] < K, other=0.0, cache_modifier=CACHE_MODIFIER_A)
            b = tl.load(B_LAST, mask=rk_last[:, None] < K, other=0.0, cache_modifier=CACHE_MODIFIER_B)
            acc += tl.dot(a, b)

        # ── Apply per-tensor scale and store ──
        acc *= scale
        c = acc.to(C.type.element_ty)
        rm_s = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn_s = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < M_g) & (rn_s[None, :] < N)
        C_ = C + m_start_g * stride_cm + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        tl.store(C_, c, c_mask)


# ===============================================================================
# Launcher
# ===============================================================================


@scoped_amd_knobs
def launch(a, b, a_scale, b_scale, group_offs, out, trans_b):
    """``out[offs[g]:offs[g+1]] = a[offs[g]:offs[g+1]] @ op(b[g])``, scaled, for every group, ``op`` a transposition
    with ``trans_b``; ``a_scale`` and ``b_scale`` hold one float32 each. The caller has checked the operands (``entry.py``).

    Main's ``grouped_gemm_fp8_tensorwise_triton_kernel`` with ``out`` given."""
    M_total, K = a.shape
    G = b.shape[0]
    if trans_b:
        N = b.shape[1]
        stride_bk = b.stride(2)
        stride_bn = b.stride(1)
    else:
        N = b.shape[2]
        stride_bk = b.stride(1)
        stride_bn = b.stride(2)
    stride_bg = b.stride(0)
    stride_ak = a.stride(1)  # =1 for contiguous a
    out_dtype = out.dtype

    # Kernel config (cached -- origami + LDS check run only on first call per shape)
    num_sms = get_num_cus()
    avg_m = max(M_total // max(G, 1), 256)
    blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size, num_sms = (
        _get_gg_fp8_tw_fwd_config(
            avg_m,
            N,
            K,
            out_dtype,
            a.dtype,
            b.dtype,
            trans_b,
            G,
            num_sms,
            M_total,
            stride_ak,
            stride_bk,
        )
    )
    even_k = K % blk_k == 0

    # Precompute per-group tile cumulative sums on the device (single-program kernel,
    # same CUDA stream -> no host sync). The main kernel then loads this tiny array once
    # into registers and skips the per-tile O(G) scan over group_offs.
    num_pid_n_int = (N + blk_n - 1) // blk_n
    tile_cumsum = torch.empty(G + 1, device=a.device, dtype=torch.int32)
    _compute_tile_cumsum_kernel[(1,)](
        group_offs,
        tile_cumsum,
        G,
        num_pid_n_int,
        BLOCK_SIZE_M=blk_m,
    )
    max_g_next_pow2 = _next_pow2(G + 1)

    _grouped_fp8_persistent_gemm_kernel[(num_sms,)](
        a,
        b,
        out,
        a_scale,
        b_scale,
        group_offs,
        tile_cumsum,
        G,
        N,
        K,
        a.stride(0),  # stride_am
        stride_bg,
        stride_bn,
        out.stride(0),  # stride_cm
        out.stride(1),  # stride_cn
        stride_ak=stride_ak,
        stride_bk=stride_bk,
        BLOCK_SIZE_M=blk_m,
        BLOCK_SIZE_N=blk_n,
        BLOCK_SIZE_K=blk_k,
        GROUP_SIZE_M=group_m,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk_size,
        EVEN_K=even_k,
        CACHE_MODIFIER_A=cache_a,
        CACHE_MODIFIER_B=cache_b,
        MAX_G_NEXT_POW2=max_g_next_pow2,
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
