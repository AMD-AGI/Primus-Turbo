###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Grouped FP8 GEMM Triton persistent kernels (CPU-sync-free).

Contains:
  Tensorwise (per-tensor) scaling:
    - _grouped_fp8_persistent_gemm_kernel: Forward
    - grouped_gemm_fp8_tensorwise_triton_kernel: Forward public API
    - grouped_gemm_fp8_tensorwise_variable_k_triton_kernel: Backward public API

  Rowwise (per-row/per-col vector) scaling:
    - _grouped_fp8_rowwise_persistent_gemm_kernel: Forward
    - _grouped_fp8_rowwise_variable_k_gemm_kernel: Backward variable-K
    - grouped_gemm_fp8_rowwise_triton_kernel: Forward public API
    - grouped_gemm_fp8_rowwise_variable_k_triton_kernel: Backward public API

  Blockwise scaling:
    - _grouped_blockwise_fp8_persistent_gemm_kernel: Forward (EVEN_K handles
      both K-aligned and K-unaligned shapes)
    - _grouped_blockwise_fp8_variable_k_gemm_kernel: Backward variable-K
    - grouped_gemm_fp8_blockwise_triton_kernel: Forward public API
    - grouped_gemm_fp8_blockwise_variable_k_triton_kernel: Backward public API

  MXFP8 (per-1x32 E8M0 block) scaling, via tl.dot_scaled:
    - _grouped_mxfp8_persistent_gemm_kernel: Forward
    - _grouped_mxfp8_variable_k_gemm_kernel: Backward variable-K
    - grouped_gemm_mxfp8_triton_kernel: Forward public API
    - grouped_gemm_mxfp8_variable_k_triton_kernel: Backward public API

Environment variable: PRIMUS_TURBO_GROUPED_GEMM_BACKEND=TRITON activates these kernels.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

from primus_turbo.pytorch.core.utils import get_num_cus, is_gfx950
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import (
    NUM_XCDS,
    _chiplet_transform_chunked,
    _grouped_variable_k_gemm_kernel,
)
from primus_turbo.triton.utils.origami import (
    origama_calculate_lds_usage,
    origama_hardware_info,
    origama_select_params,
)
from primus_turbo.triton.utils.triton_knobs_helper import scoped_amd_knobs

_grouped_blockwise_warmed: set = set()
_grouped_blockwise_vk_warmed: set = set()


def _resolve_variable_k_out(
    out: torch.Tensor | None,
    beta: float,
    shape: tuple[int, int, int],
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Validate a variable-K wrapper's optional ``out`` buffer, or allocate one.

    ``beta=0.0`` overwrites the output and is the default; ``beta=1.0`` accumulates
    (``out += lhs^T @ rhs``) inside the GEMM epilogue and therefore needs the caller
    to supply the buffer to accumulate into. Strides are read off ``out`` at launch,
    so non-contiguous views are fine.
    """
    assert beta in (0.0, 1.0), f"Only beta=0 (overwrite) or beta=1 (accumulate) supported, got {beta}"
    if out is None:
        assert beta == 0.0, "beta=1.0 requires an explicit `out` buffer to accumulate into"
        return torch.empty(shape, device=device, dtype=out_dtype)

    assert tuple(out.shape) == shape, f"out shape {tuple(out.shape)} must equal (G, OUT_M, OUT_N) = {shape}"
    assert out.device == device, "out must be on same device as lhs"
    return out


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


# ═══════════════════════════════════════════════════════════════════════════════
# Cached config selection (avoids per-call origami / LDS overhead)
# ═══════════════════════════════════════════════════════════════════════════════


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
    if is_gfx950():
        blk_m, blk_n = 256, 256
        blk_k = 128
        num_stages_val = 2
        group_m = 4
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32
        grid_sms = num_sms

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
            om, on, ok, ogm, oc_a, oc_b = origami_params
            tiles_default = G * ((avg_m + 255) // 256) * ((N + 255) // 256)
            if min(om, on) >= 128 and ok == blk_k:
                blk_m, blk_n, group_m = om, on, ogm
                cache_a, cache_b = oc_a, oc_b
            elif tiles_default < num_sms and min(om, on) >= 64:
                proposed_stages = 2 if ok >= 128 else 3
                lds = origama_calculate_lds_usage(om, on, ok, 1, 1, proposed_stages)
                if lds <= origama_hardware_info().lds_capacity:
                    blk_m, blk_n, blk_k = om, on, ok
                    group_m = ogm
                    cache_a, cache_b = oc_a, oc_b
                    num_stages_val = proposed_stages
    else:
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


@functools.lru_cache(maxsize=256)
def _get_gg_fp8_tw_vk_config(OUT_M, OUT_N, avg_k, a_dtype, b_dtype, G, num_sms):
    """Cached kernel config for FP8 tensorwise grouped GEMM variable-K backward."""
    # Mixed fp8 operands (HYBRID) need BLOCK_K=128. Below it Triton selects an MFMA whose
    # opcode bakes one fp8 format for both operands, so the e4m3 side is decoded as e5m2 and
    # its large codes read back as Inf/NaN. The forward config is pinned at 128 already,
    # which is why only the variable-K (wgrad) pass ever hit this.
    hybrid = a_dtype != b_dtype
    if is_gfx950():
        blk_m, blk_n = 256, 256
        blk_k, num_stages_val = (128, 2) if hybrid else (64, 3)
        group_m = 4
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32

        origami_params = origama_select_params(
            OUT_M,
            OUT_N,
            avg_k,
            a_dtype,
            a_dtype,
            b_dtype,
            trans_a=True,
            trans_b=False,
        )
        if origami_params is not None:
            om, on, ok, ogm, oc_a, oc_b = origami_params
            tiles_default = G * ((OUT_M + 255) // 256) * ((OUT_N + 255) // 256)
            ok_ks = (128,) if hybrid else (64, 128)
            if min(om, on) >= 128 and ok in ok_ks:
                blk_m, blk_n, blk_k, group_m = om, on, ok, ogm
                num_stages_val = 3 if ok <= 64 else 2
                cache_a, cache_b = oc_a, oc_b
            elif tiles_default < num_sms and min(om, on) >= 64 and ok in ok_ks:
                proposed_stages = 2 if ok >= 128 else 3
                lds = origama_calculate_lds_usage(om, on, ok, 1, 1, proposed_stages)
                if lds <= origama_hardware_info().lds_capacity:
                    blk_m, blk_n, blk_k = om, on, ok
                    group_m = ogm
                    cache_a, cache_b = oc_a, oc_b
                    num_stages_val = proposed_stages
    else:
        blk_m, blk_n, blk_k = 256, 256, 64
        group_m = 4
        num_stages_val = 2
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32

    return blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size


@functools.lru_cache(maxsize=256)
def _get_gg_fp8_rw_fwd_config(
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
    """Cached kernel config for FP8 rowwise grouped GEMM forward."""
    if is_gfx950():
        blk_m, blk_n = 256, 256
        blk_k = 128
        num_stages_val = 2
        group_m = 4
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32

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
            om, on, ok, ogm, oc_a, oc_b = origami_params
            tiles_default = G * ((avg_m + 255) // 256) * ((N + 255) // 256)
            if min(om, on) >= 128 and ok == blk_k:
                blk_m, blk_n, group_m = om, on, ogm
                cache_a, cache_b = oc_a, oc_b
            elif tiles_default < num_sms and min(om, on) >= 64:
                proposed_stages = 2 if ok >= 128 else 3
                lds = origama_calculate_lds_usage(om, on, ok, 1, 1, proposed_stages)
                if lds <= origama_hardware_info().lds_capacity:
                    blk_m, blk_n, blk_k = om, on, ok
                    group_m = ogm
                    cache_a, cache_b = oc_a, oc_b
                    num_stages_val = proposed_stages
    else:
        blk_m, blk_n = 256, 256
        blk_k = 128 if (stride_ak == 1 and stride_bk == 1) else 64
        num_stages_val = 2
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32

        tiles_m_per_group = (M_total + G * blk_m - 1) // (G * blk_m)
        tiles_n = (N + blk_n - 1) // blk_n
        group_m = 8 if min(tiles_m_per_group, tiles_n) < 16 else 4

    return blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size


@functools.lru_cache(maxsize=256)
def _get_gg_fp8_rw_vk_config(OUT_M, OUT_N, avg_k, a_dtype, b_dtype, G, num_sms):
    """Cached kernel config for FP8 rowwise grouped GEMM variable-K backward."""
    # Mixed fp8 operands (HYBRID) need BLOCK_K=128. Below it Triton selects an MFMA whose
    # opcode bakes one fp8 format for both operands, so the e4m3 side is decoded as e5m2 and
    # its large codes read back as Inf/NaN. The forward config is pinned at 128 already,
    # which is why only the variable-K (wgrad) pass ever hit this.
    hybrid = a_dtype != b_dtype
    if is_gfx950():
        blk_m, blk_n = 256, 256
        blk_k, num_stages_val = (128, 2) if hybrid else (64, 3)
        group_m = 4
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32

        origami_params = origama_select_params(
            OUT_M,
            OUT_N,
            avg_k,
            a_dtype,
            a_dtype,
            b_dtype,
            trans_a=True,
            trans_b=False,
        )
        if origami_params is not None:
            om, on, ok, ogm, oc_a, oc_b = origami_params
            tiles_default = G * ((OUT_M + 255) // 256) * ((OUT_N + 255) // 256)
            ok_ks = (128,) if hybrid else (64, 128)
            if min(om, on) >= 128 and ok in ok_ks:
                blk_m, blk_n, blk_k, group_m = om, on, ok, ogm
                num_stages_val = 3 if ok <= 64 else 2
                cache_a, cache_b = oc_a, oc_b
            elif tiles_default < num_sms and min(om, on) >= 64 and ok in ok_ks:
                proposed_stages = 2 if ok >= 128 else 3
                lds = origama_calculate_lds_usage(om, on, ok, 1, 1, proposed_stages)
                if lds <= origama_hardware_info().lds_capacity:
                    blk_m, blk_n, blk_k = om, on, ok
                    group_m = ogm
                    cache_a, cache_b = oc_a, oc_b
                    num_stages_val = proposed_stages
    else:
        blk_m, blk_n, blk_k = 256, 256, 64
        group_m = 4
        num_stages_val = 2
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32

    return blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size


# ###########################################################################
#
#  PART 1 — TENSORWISE (per-tensor) FP8 Grouped GEMM
#
# ###########################################################################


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


# ═══════════════════════════════════════════════════════════════════════════════
# Tensorwise FP8 Forward Kernel (persistent, CPU-sync-free)
#
# Computes: out[offs[g]:offs[g+1], :] = A[offs[g]:offs[g+1], :] @ B_view[g] * a_scale * b_scale
# ═══════════════════════════════════════════════════════════════════════════════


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


@scoped_amd_knobs
def grouped_gemm_fp8_tensorwise_triton_kernel(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    trans_b: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    epilogue: str | None = None,
    n_real: "int | None" = None,
) -> torch.Tensor:
    """Persistent grouped FP8 GEMM (CPU-sync-free, per-tensor scaling) using Triton.

    Computes: out[offs[g]:offs[g+1], :] = a[offs[g]:offs[g+1], :] @ B_view[g] * a_scale * b_scale
    for g = 0, ..., G-1, where B_view[g] is b[g] or b[g]^T depending on trans_b.

    Single kernel launch, zero CPU synchronization.

    Args:
        a: [M_total, K] FP8 input (trans_a=False always).
        b: [G, K, N] or [G, N, K] (if trans_b) FP8 weights.
        a_scale: Per-tensor dequantization scale for A, scalar fp32.
        b_scale: Per-tensor dequantization scale for B, scalar fp32.
        group_offs: [G+1] int64 prefix sum of group lengths.
        trans_b: If True, b[g] is [N, K] (transposed).
        out_dtype: Output dtype (default bfloat16).
        epilogue: Optional fused activation epilogue. Routed here by
            ``GroupedGEMMFP8TritonBackend`` for TENSORWISE only; the kernel
            validates the epilogue type.

    Returns:
        [M_total, N] output in out_dtype.
    """
    assert a.ndim == 2, f"a must be 2D, got {a.shape}"
    assert b.ndim == 3, f"b must be 3D, got {b.shape}"

    M_total, K_a = a.shape
    G = b.shape[0]

    if trans_b:
        N, K_b = b.shape[1], b.shape[2]
        stride_bk = b.stride(2)
        stride_bn = b.stride(1)
    else:
        K_b, N = b.shape[1], b.shape[2]
        stride_bk = b.stride(1)
        stride_bn = b.stride(2)

    assert K_a == K_b, f"K mismatch: a has K={K_a}, b has K={K_b}"
    K = K_a

    # Operand pitch stays padded, so the kernel reads padded rows but stores the real N.
    if n_real is not None:
        assert 0 < n_real <= N, f"n_real={n_real} must be in (0, N={N}]"
        N = n_real

    stride_bg = b.stride(0)
    stride_ak = a.stride(1)  # =1 for contiguous a

    # Output
    out = torch.empty((M_total, N), device=a.device, dtype=out_dtype)

    # Kernel config (cached — origami + LDS check run only on first call per shape)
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
    # same CUDA stream → no host sync). The main kernel then loads this tiny array once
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
    return out


# ── Tensorwise FP8 Variable-K Backward ──


@scoped_amd_knobs
def grouped_gemm_fp8_tensorwise_variable_k_triton_kernel(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    lhs_scale: torch.Tensor,
    rhs_scale: torch.Tensor,
    group_offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    beta: float = 0.0,
    out: torch.Tensor | None = None,
    m_real: "int | None" = None,
    n_real: "int | None" = None,
) -> torch.Tensor:
    """Variable-K grouped FP8 GEMM (backward, per-tensor scaling) using Triton.

    Computes C[g] = beta * C[g] + lhs[offs[g]:offs[g+1]]^T @ rhs[offs[g]:offs[g+1]] * lhs_scale * rhs_scale
    Output: [G, OUT_M, OUT_N].

    Args:
        lhs: [M_total, OUT_M] FP8 (after trans_c swap, this is grad_out_fp8).
        rhs: [M_total, OUT_N] FP8 (after trans_c swap, this is a_fp8).
        lhs_scale: Per-tensor scale for LHS, scalar fp32.
        rhs_scale: Per-tensor scale for RHS, scalar fp32.
        group_offs: [G+1] int64 prefix sum.
        out_dtype: Output dtype (default bfloat16). Ignored when ``out`` is given,
            since the kernel then writes in whatever dtype ``out`` has.
        beta: Either ``0.0`` (overwrite, the default) or ``1.0`` (accumulate:
            ``out += lhs^T @ rhs``); no other value is supported. ``beta=1.0``
            requires ``out`` and folds the accumulation into the GEMM epilogue,
            removing the separate elementwise add the caller would otherwise run
            over the whole output.
        out: Optional pre-allocated output buffer of shape ``(G, OUT_M, OUT_N)``.
            When given, the kernel writes (or accumulates, see ``beta``) into it
            instead of allocating. Strides are read off the tensor, so
            non-contiguous views are fine.
        m_real/n_real: N/K-pad tight output widths for the OUT_M (=N) / OUT_N (=K)
            dims. Operands keep their padded free-dim pitch; only the real block is
            computed and stored tight. ``None`` (or ==full dim) is a no-op.

    Returns:
        [G, OUT_M, OUT_N] output (the same tensor as ``out`` when it was given),
        where OUT_M/OUT_N are the real widths when ``m_real``/``n_real`` are set.
    """
    assert lhs.ndim == 2 and rhs.ndim == 2
    assert lhs.shape[0] == rhs.shape[0]
    OUT_M = lhs.shape[1]
    OUT_N = rhs.shape[1]
    G = group_offs.shape[0] - 1

    # Operand pitches stay padded; compute/store only the real (m_real, n_real) block.
    if m_real is not None:
        assert 0 < m_real <= OUT_M, f"m_real={m_real} must be in (0, OUT_M={OUT_M}]"
        OUT_M = m_real
    if n_real is not None:
        assert 0 < n_real <= OUT_N, f"n_real={n_real} must be in (0, OUT_N={OUT_N}]"
        OUT_N = n_real

    out = _resolve_variable_k_out(out, beta, (G, OUT_M, OUT_N), lhs.device, out_dtype)
    num_sms = get_num_cus()

    avg_m_g = max(lhs.shape[0] // max(G, 1), 256)
    blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size = _get_gg_fp8_tw_vk_config(
        OUT_M, OUT_N, avg_m_g, lhs.dtype, rhs.dtype, G, num_sms
    )

    _grouped_variable_k_gemm_kernel[(num_sms,)](
        lhs,
        rhs,
        out,
        lhs_scale,
        rhs_scale,
        group_offs,
        G,
        OUT_M,
        OUT_N,
        lhs.stride(0),
        rhs.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        stride_lhs_n=lhs.stride(1),
        stride_rhs_n=rhs.stride(1),
        BLOCK_SIZE_M=blk_m,
        BLOCK_SIZE_N=blk_n,
        BLOCK_SIZE_K=blk_k,
        GROUP_SIZE_M=group_m,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk_size,
        IS_FP8=True,
        CACHE_MODIFIER_A=cache_a,
        CACHE_MODIFIER_B=cache_b,
        BETA_IS_ONE=(beta == 1.0),
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return out


# ###########################################################################
#
#  PART 1.5 — ROWWISE (per-row / per-col vector) FP8 Grouped GEMM
#
# ###########################################################################


# ═══════════════════════════════════════════════════════════════════════════════
# Rowwise FP8 Forward Kernel (persistent, CPU-sync-free)
#
# Identical to the tensorwise forward except scale application:
#   a_scale: (M_total,) fp32 — per output-row (indexed by absolute row)
#   b_scale: (G, N)    fp32 — per output-col per group
# ═══════════════════════════════════════════════════════════════════════════════


@triton.jit()
def _grouped_fp8_rowwise_persistent_gemm_kernel(
    # Pointers
    A,  # [M_total, K] FP8
    B,  # [G, ?, ?]  FP8 — (K,N) or (N,K) depending on trans_b
    C,  # [M_total, N] output (BF16/FP16)
    A_scale_ptr,  # (M_total,) fp32 — per-row scale for A
    B_scale_ptr,  # (G, N)    fp32 — per-col scale per group for B
    group_offs_ptr,  # [G+1] int64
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
    stride_bscale_g,  # B_scale group stride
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
):
    """Persistent grouped FP8 GEMM kernel (CPU-sync-free, per-row/per-col vector scaling)."""
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    # ── Compute total tiles across all groups ──
    total_tiles: tl.int32 = 0
    for _g in range(G):
        m_g = (tl.load(group_offs_ptr + _g + 1) - tl.load(group_offs_ptr + _g)).to(tl.int32)
        total_tiles += tl.cdiv(m_g, BLOCK_SIZE_M) * num_pid_n

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    acc_dtype = tl.float32

    for global_tile_id in range(pid, total_tiles, NUM_SMS):
        # ── Find group via linear scan (O(G)) ──
        group_idx: tl.int32 = 0
        tile_start: tl.int32 = 0
        cumsum: tl.int32 = 0
        for _g in range(G):
            m_g_i = (tl.load(group_offs_ptr + _g + 1) - tl.load(group_offs_ptr + _g)).to(tl.int32)
            tiles_g = tl.cdiv(m_g_i, BLOCK_SIZE_M) * num_pid_n
            new_cumsum = cumsum + tiles_g
            if global_tile_id >= new_cumsum:
                group_idx = _g + 1
                tile_start = new_cumsum
            cumsum = new_cumsum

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

        # ── Apply per-row/per-col vector scales and store ──
        a_scale = tl.load(A_scale_ptr + (m_start_g + rm).to(tl.int64))
        b_scale = tl.load(B_scale_ptr + group_idx.to(tl.int64) * stride_bscale_g + rn)
        acc *= a_scale[:, None] * b_scale[None, :]
        c = acc.to(C.type.element_ty)
        rm_s = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn_s = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < M_g) & (rn_s[None, :] < N)
        C_ = C + m_start_g * stride_cm + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        tl.store(C_, c, c_mask)


@scoped_amd_knobs
def grouped_gemm_fp8_rowwise_triton_kernel(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    trans_b: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Persistent grouped FP8 GEMM (CPU-sync-free, per-row/per-col scaling) using Triton.

    Scale semantics (same as non-grouped rowwise):
      a_scale: (M_total,) fp32 — per output-row
      b_scale: (G, N)     fp32 — per output-col per group

    Args:
        a: [M_total, K] FP8 input (trans_a=False always).
        b: [G, K, N] or [G, N, K] (if trans_b) FP8 weights.
        a_scale: (M_total,) per-row dequantization scale for A, fp32.
        b_scale: (G, N) per-col per-group dequantization scale for B, fp32.
        group_offs: [G+1] int64 prefix sum of group lengths.
        trans_b: If True, b[g] is [N, K] (transposed).
        out_dtype: Output dtype (default bfloat16).

    Returns:
        [M_total, N] output in out_dtype.
    """
    assert a.ndim == 2, f"a must be 2D, got {a.shape}"
    assert b.ndim == 3, f"b must be 3D, got {b.shape}"

    M_total, K_a = a.shape
    G = b.shape[0]

    if trans_b:
        N, K_b = b.shape[1], b.shape[2]
        stride_bk = b.stride(2)
        stride_bn = b.stride(1)
    else:
        K_b, N = b.shape[1], b.shape[2]
        stride_bk = b.stride(1)
        stride_bn = b.stride(2)

    assert K_a == K_b, f"K mismatch: a has K={K_a}, b has K={K_b}"
    K = K_a

    stride_bg = b.stride(0)
    stride_ak = a.stride(1)  # =1 for contiguous a

    # Output
    out = torch.empty((M_total, N), device=a.device, dtype=out_dtype)

    # Kernel config (cached — origami + LDS check run only on first call per shape)
    num_sms = get_num_cus()
    avg_m = max(M_total // max(G, 1), 256)
    blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size = _get_gg_fp8_rw_fwd_config(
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
    even_k = K % blk_k == 0

    _grouped_fp8_rowwise_persistent_gemm_kernel[(num_sms,)](
        a,
        b,
        out,
        a_scale,
        b_scale,
        group_offs,
        G,
        N,
        K,
        a.stride(0),  # stride_am
        stride_bg,
        stride_bn,
        out.stride(0),  # stride_cm
        out.stride(1),  # stride_cn
        b_scale.stride(0),  # stride_bscale_g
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
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Rowwise FP8 Variable-K Backward Kernel
#
# C[g] = LHS_g^T @ RHS_g  with vector scaling:
#   lhs_scale: (OUT_M,) fp32, rhs_scale: (OUT_N,) fp32
# ═══════════════════════════════════════════════════════════════════════════════


@triton.jit()
def _grouped_fp8_rowwise_variable_k_gemm_kernel(
    # C[g] = LHS_g^T @ RHS_g  with per-row/per-col vector scales
    # LHS: [M_total, OUT_M] (2D), RHS: [M_total, OUT_N] (2D)
    # C: [G, OUT_M, OUT_N] (3D)
    LHS,
    RHS,
    C,
    LHS_scale_ptr,  # (OUT_M,) fp32
    RHS_scale_ptr,  # (OUT_N,) fp32
    group_offs_ptr,  # [G+1] int64
    G,  # number of groups
    OUT_M,
    OUT_N,  # output dimensions (fixed across groups)
    # Strides
    stride_lhs_m,  # LHS row stride (along M_total)
    stride_rhs_m,  # RHS row stride (along M_total)
    stride_cg,  # C group stride
    stride_cm,  # C row stride (along OUT_M)
    stride_cn,  # C col stride (along OUT_N)
    # Constexpr strides
    stride_lhs_n: tl.constexpr,  # LHS col stride (=1 for row-major)
    stride_rhs_n: tl.constexpr,  # RHS col stride (=1 for row-major)
    # Tile config
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # inner loop block over M_g
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    BETA_IS_ONE: tl.constexpr = False,
):
    """Persistent grouped variable-K FP8 GEMM kernel (backward, per-row/per-col vector scaling).

    With ``BETA_IS_ONE=True`` the kernel computes ``C = C + LHS_g^T @ RHS_g``, folding a
    gradient accumulation into the epilogue instead of leaving it to the caller.
    """
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)

    tiles_m = tl.cdiv(OUT_M, BLOCK_SIZE_M)
    tiles_n = tl.cdiv(OUT_N, BLOCK_SIZE_N)
    tiles_per_group = tiles_m * tiles_n
    total_tiles = G * tiles_per_group

    tl.assume(stride_lhs_m > 0)
    tl.assume(stride_lhs_n > 0)
    tl.assume(stride_rhs_m > 0)
    tl.assume(stride_rhs_n > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    acc_dtype = tl.float32

    for global_tile in range(pid, total_tiles, NUM_SMS):
        # ── Map to (group, local_tile) — simple div/mod ──
        group_idx = global_tile // tiles_per_group
        local_tile = global_tile - group_idx * tiles_per_group

        # ── Swizzle local tile → (pid_m, pid_n) ──
        num_pid_in_group = GROUP_SIZE_M * tiles_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        # ── Group boundaries ──
        m_start = tl.load(group_offs_ptr + group_idx)  # int64 to avoid overflow
        M_g = (tl.load(group_offs_ptr + group_idx + 1) - m_start).to(tl.int32)

        # ── Output indices ──
        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % OUT_M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % OUT_N
        rk = tl.arange(0, BLOCK_SIZE_K)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # ── Base pointers ──
        # LHS^T[rm, rk] = LHS[m_start + rk, rm]
        LHS_BASE = LHS + m_start * stride_lhs_m + rm[:, None] * stride_lhs_n + rk[None, :] * stride_lhs_m
        # RHS[rk, rn] = RHS[m_start + rk, rn]
        RHS_BASE = RHS + m_start * stride_rhs_m + rk[:, None] * stride_rhs_m + rn[None, :] * stride_rhs_n

        # ── K-loop over M_g (variable per group, always masked for correctness) ──
        loop_k = tl.cdiv(M_g, BLOCK_SIZE_K)
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        for k in range(loop_k):
            k_start = k * BLOCK_SIZE_K
            mask_k = (k_start + tl.arange(0, BLOCK_SIZE_K)) < M_g

            if stride_lhs_n == 1:
                a = tl.load(
                    tl.multiple_of(LHS_BASE, (16, 1)),
                    mask=mask_k[None, :],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_A,
                )
            else:
                a = tl.load(
                    tl.multiple_of(LHS_BASE, (1, 16)),
                    mask=mask_k[None, :],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_A,
                )

            if stride_rhs_n == 1:
                b = tl.load(
                    tl.multiple_of(RHS_BASE, (1, 16)),
                    mask=mask_k[:, None],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_B,
                )
            else:
                b = tl.load(
                    tl.multiple_of(RHS_BASE, (16, 1)),
                    mask=mask_k[:, None],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_B,
                )

            acc += tl.dot(a, b)

            LHS_BASE += BLOCK_SIZE_K * stride_lhs_m
            RHS_BASE += BLOCK_SIZE_K * stride_rhs_m

        # ── Apply per-row/per-col vector scales and store ──
        lhs_scale = tl.load(LHS_scale_ptr + rm)
        rhs_scale = tl.load(RHS_scale_ptr + rn)
        acc *= lhs_scale[:, None] * rhs_scale[None, :]
        rm_s = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn_s = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s % OUT_N, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < OUT_M) & (rn_s[None, :] < OUT_N)
        # Cast group_idx to int64 to prevent overflow in C group offset
        C_ = C + group_idx.to(tl.int64) * stride_cg + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        if BETA_IS_ONE:
            acc += tl.load(C_, mask=c_mask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, c_mask)


@scoped_amd_knobs
def grouped_gemm_fp8_rowwise_variable_k_triton_kernel(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    lhs_scale: torch.Tensor,
    rhs_scale: torch.Tensor,
    group_offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    beta: float = 0.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Variable-K grouped FP8 GEMM (backward, per-row/per-col scaling) using Triton.

    Computes C[g] = lhs[offs[g]:offs[g+1]]^T @ rhs[offs[g]:offs[g+1]]
    with vector scaling: result *= lhs_scale[rm] * rhs_scale[rn]

    Scale semantics:
      lhs_scale: (OUT_M,) fp32 — per output-row
      rhs_scale: (OUT_N,) fp32 — per output-col

    Args:
        lhs: [M_total, OUT_M] FP8 (after trans_c swap).
        rhs: [M_total, OUT_N] FP8 (after trans_c swap).
        lhs_scale: (OUT_M,) per-row scale for LHS, fp32.
        rhs_scale: (OUT_N,) per-col scale for RHS, fp32.
        group_offs: [G+1] int64 prefix sum.
        out_dtype: Output dtype (default bfloat16). Ignored when ``out`` is given.
        beta: ``0.0`` (overwrite) or ``1.0`` (accumulate into ``out``).
        out: Optional pre-allocated ``(G, OUT_M, OUT_N)`` output buffer. See
            ``grouped_gemm_fp8_tensorwise_variable_k_triton_kernel``.

    Returns:
        [G, OUT_M, OUT_N] output (the same tensor as ``out`` when it was given).
    """
    assert lhs.ndim == 2 and rhs.ndim == 2
    assert lhs.shape[0] == rhs.shape[0]
    OUT_M = lhs.shape[1]
    OUT_N = rhs.shape[1]
    G = group_offs.shape[0] - 1

    out = _resolve_variable_k_out(out, beta, (G, OUT_M, OUT_N), lhs.device, out_dtype)
    num_sms = get_num_cus()

    avg_m_g = max(lhs.shape[0] // max(G, 1), 256)
    blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size = _get_gg_fp8_rw_vk_config(
        OUT_M, OUT_N, avg_m_g, lhs.dtype, rhs.dtype, G, num_sms
    )

    _grouped_fp8_rowwise_variable_k_gemm_kernel[(num_sms,)](
        lhs,
        rhs,
        out,
        lhs_scale,
        rhs_scale,
        group_offs,
        G,
        OUT_M,
        OUT_N,
        lhs.stride(0),
        rhs.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        stride_lhs_n=lhs.stride(1),
        stride_rhs_n=rhs.stride(1),
        BLOCK_SIZE_M=blk_m,
        BLOCK_SIZE_N=blk_n,
        BLOCK_SIZE_K=blk_k,
        GROUP_SIZE_M=group_m,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk_size,
        CACHE_MODIFIER_A=cache_a,
        CACHE_MODIFIER_B=cache_b,
        BETA_IS_ONE=(beta == 1.0),
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return out


# ###########################################################################
#
#  PART 2 — BLOCKWISE FP8 Grouped GEMM
#
# ###########################################################################


# ═══════════════════════════════════════════════════════════════════════════════
# Blockwise FP8 Forward Kernel (persistent, CPU-sync-free)
#
# Computes: out[offs[g]:offs[g+1], :] = A[offs[g]:offs[g+1], :] @ B_view[g]
#   with block-wise scaling: A_scales[M, K//128], B_scales[G, n_blocks, k_blocks]
# ═══════════════════════════════════════════════════════════════════════════════


# 8-config curated set covering small/medium/large M and N-major/M-major reductions.
# All BK=128 (winners). Trimmed from a 32-config sweep that always picked one of these.
def _get_grouped_blockwise_autotune_configs():
    # BLOCK_SIZE_N pinned to 128: the persistent kernel loads ONE b_scale per
    # tile (assumes BN == SCALE_BLOCK_N == 128). With BN=256 the kernel applies
    # the wrong scale to half the output cols → ~10dB SNR drop. There's also a
    # known MI300X MFMA layout bug on FP8 e4m3fnuz with BN=64/256.
    return [
        # small/medium fallback
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "CHUNK_SIZE": 32,
            },
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=4,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "CHUNK_SIZE": 64,
            },
            num_warps=4,
            num_stages=2,
        ),
        # large-M, M-major
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "CHUNK_SIZE": 64,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 64,
            },
            num_warps=8,
            num_stages=1,
        ),
    ]


# Single persistent kernel for both K-aligned (EVEN_K) and K-unaligned (masked
# tail) blockwise FP8. BLOCK_N pinned to 128 (BN=64/256 hit an MFMA layout bug on
# MI300X FP8 e4m3fnuz); BLOCK_M=256 must use BLOCK_K=128 (same bug).
# BLOCK_M=256 must use BLOCK_K=128 (same bug otherwise).
@triton.autotune(configs=_get_grouped_blockwise_autotune_configs(), key=["G", "N", "K"])
@triton.jit()
def _grouped_blockwise_fp8_persistent_gemm_kernel(
    A,
    B,
    C,
    A_scales_ptr,
    B_scales_ptr,
    group_offs_ptr,
    G: tl.constexpr,
    N,
    K,
    stride_am,
    stride_bg,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_as_k,
    stride_as_m,
    stride_bs_g,
    stride_bs_n,
    stride_bs_k,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    G_POW2: tl.constexpr,
):
    """Persistent grouped block-wise FP8 GEMM (fwd/dgrad), CPU-sync-free.

    Handles K % BLOCK_SIZE_K == 0 (EVEN_K=True, no tail) and the masked K-tail
    (EVEN_K=False) in one body. BLOCK_SIZE_K == SCALE_BLOCK_K == 128: one block
    scale per K-block. A scales are pre-shuffled [K//128, M] for coalesced reads."""
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    # Vectorise the per-group cumsum so the per-tile group lookup is a single
    # masked compare+reduce instead of an O(G) carry-dependent scan. tl.arange
    # needs a power-of-2 bound, so pad to G_POW2 and mask the tail to 0 tiles
    # (padded groups contribute nothing to cumsum / group_idx selection).
    g_arange = tl.arange(0, G_POW2)
    g_valid = g_arange < G
    g_starts = tl.load(group_offs_ptr + g_arange, mask=g_valid, other=0)
    g_ends = tl.load(group_offs_ptr + g_arange + 1, mask=g_valid, other=0)
    m_per_g_v = (g_ends - g_starts).to(tl.int32)
    tiles_per_g_v = tl.cdiv(m_per_g_v, BLOCK_SIZE_M) * num_pid_n
    cum_incl_v = tl.cumsum(tiles_per_g_v, axis=0)
    total_tiles = tl.sum(tiles_per_g_v, axis=0)

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    acc_dtype = tl.float32

    for global_tile_id in range(pid, total_tiles, NUM_SMS):
        # group_idx via vector compare; gather (m_start, M_g, tile_start) via mask+sum.
        group_idx = tl.sum((cum_incl_v <= global_tile_id).to(tl.int32), axis=0)
        is_cur = (g_arange == group_idx).to(tl.int32)
        # Keep m_start_g int64: it is a row offset into A/C and feeds pointer
        # arithmetic (m_start_g * stride), which overflows int32 once M_total*K
        # exceeds 2^31. M_g (per-group rows) stays int32 (bounded).
        m_start_g = tl.sum(g_starts * is_cur.to(tl.int64), axis=0)
        M_g = tl.sum(m_per_g_v * is_cur, axis=0)
        tiles_m_g = tl.cdiv(M_g, BLOCK_SIZE_M)
        tile_start = tl.sum(tl.where(g_arange < group_idx, tiles_per_g_v, 0), axis=0)
        local_tile = global_tile_id - tile_start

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
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        group_offset_b = group_idx.to(tl.int64) * stride_bg
        A_BASE = A + m_start_g * stride_am + rm[:, None] * stride_am + rk[None, :] * stride_ak
        B_BASE = B + group_offset_b + rk[:, None] * stride_bk + rn[None, :] * stride_bn

        as_ptrs_base = A_scales_ptr + (m_start_g + rm.to(tl.int64)) * stride_as_m
        bs_ptr_base = B_scales_ptr + group_idx.to(tl.int64) * stride_bs_g + pid_n * stride_bs_n

        # ── K-loop with per-block scaling (one block scale per BLOCK_SIZE_K) ──
        loop_k = tl.cdiv(K, BLOCK_SIZE_K)
        if not EVEN_K:
            loop_k -= 1
        tl.assume(loop_k > 1)
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        for ki in range(0, loop_k):
            if stride_ak == 1:
                a = tl.load(tl.multiple_of(A_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)
            else:
                a = tl.load(tl.multiple_of(A_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)
            if stride_bk == 1:
                b = tl.load(tl.multiple_of(B_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)
            else:
                b = tl.load(tl.multiple_of(B_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)
            partial = tl.dot(a, b)
            a_s = tl.load(as_ptrs_base + ki * stride_as_k)
            b_s = tl.load(bs_ptr_base + ki * stride_bs_k)
            acc += partial * (a_s * b_s)[:, None]
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk

        if not EVEN_K:
            # ── Last partial K-block (masked) ──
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
            a = tl.load(A_LAST, mask=rk_last[None, :] < K, other=0.0, cache_modifier=CACHE_MODIFIER)
            b = tl.load(B_LAST, mask=rk_last[:, None] < K, other=0.0, cache_modifier=CACHE_MODIFIER)
            partial = tl.dot(a, b)
            a_s = tl.load(as_ptrs_base + loop_k * stride_as_k)
            b_s = tl.load(bs_ptr_base + loop_k * stride_bs_k)
            acc += partial * (a_s * b_s)[:, None]

        c = acc.to(C.type.element_ty)
        rm_s = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn_s = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < M_g) & (rn_s[None, :] < N)
        C_ = C + m_start_g * stride_cm + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        tl.store(C_, c, c_mask)


# Blockwise FP8 variable-K backward (persistent, CPU-sync-free):
#   C[g] = LHS[g]^T @ RHS[g] with 1D+1D blockwise scales.
# Autotune is keyed on shape-stable (G, OUT_M, OUT_N) only — per-group M varies.
def _bwd_autotune_configs():
    # 8-config curated set for variable-K wgrad. BK=128 always wins; covers M-major and N-major.
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=2,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 4,
                "CHUNK_SIZE": 32,
            },
            num_warps=8,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "CHUNK_SIZE": 32,
            },
            num_warps=4,
            num_stages=2,
        ),
    ]


@triton.autotune(
    configs=_bwd_autotune_configs(),
    key=["G", "OUT_M", "OUT_N", "A_K_CONTIGUOUS", "B_K_CONTIGUOUS"],
)
@triton.jit()
def _grouped_blockwise_fp8_variable_k_gemm_kernel(
    LHS,
    RHS,
    C,
    LHS_scales_ptr,
    RHS_scales_ptr,
    group_offs_ptr,
    G,
    OUT_M,
    OUT_N,
    stride_lhs_m,
    stride_rhs_m,
    stride_cg,
    stride_cm,
    stride_cn,
    stride_ls_0,
    stride_ls_1,
    stride_rs_0,
    stride_rs_1,
    stride_lhs_n: tl.constexpr,
    stride_rhs_n: tl.constexpr,
    A_K_CONTIGUOUS: tl.constexpr,
    B_K_CONTIGUOUS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    BETA_IS_ONE: tl.constexpr = False,
):
    """Variable-K BWD: C[g] = LHS_g^T @ RHS_g. M_g is segment-padded to BLOCK_SIZE_K
    by quant_fp8_blockwise_segment_m_row_col_impl, so no K-loop masking is needed.

    With ``BETA_IS_ONE=True`` the kernel computes ``C = C + LHS_g^T @ RHS_g``, folding a
    gradient accumulation into the epilogue instead of leaving it to the caller."""
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)

    tiles_m = tl.cdiv(OUT_M, BLOCK_SIZE_M)
    tiles_n = tl.cdiv(OUT_N, BLOCK_SIZE_N)
    tiles_per_group = tiles_m * tiles_n
    total_tiles = G * tiles_per_group

    tl.assume(stride_lhs_m > 0)
    tl.assume(stride_lhs_n > 0)
    tl.assume(stride_rhs_m > 0)
    tl.assume(stride_rhs_n > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    acc_dtype = tl.float32

    for global_tile in range(pid, total_tiles, NUM_SMS):
        # ── Map to (group, local_tile) ──
        group_idx = global_tile // tiles_per_group
        local_tile = global_tile - group_idx * tiles_per_group

        # ── Swizzle local tile → (pid_m, pid_n) ──
        num_pid_in_group = GROUP_SIZE_M * tiles_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        # ── Group boundaries ──
        m_start = tl.load(group_offs_ptr + group_idx)  # int64
        M_g = (tl.load(group_offs_ptr + group_idx + 1) - m_start).to(tl.int32)

        # ── Output indices ──
        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % OUT_M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % OUT_N
        rk = tl.arange(0, BLOCK_SIZE_K)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # ── Base pointers ──
        # K-contig path: LHS layout is [OUT_M, M_padded_max], rk dim has stride 1.
        # Strided path: LHS layout is [M_padded_total, OUT_M], rk dim has stride OUT_M.
        if A_K_CONTIGUOUS:
            LHS_BASE = LHS + m_start + rm[:, None] * stride_lhs_n + rk[None, :]
        else:
            LHS_BASE = LHS + m_start * stride_lhs_m + rm[:, None] * stride_lhs_n + rk[None, :] * stride_lhs_m
        if B_K_CONTIGUOUS:
            RHS_BASE = RHS + m_start + rk[:, None] + rn[None, :] * stride_rhs_n
        else:
            RHS_BASE = RHS + m_start * stride_rhs_m + rk[:, None] * stride_rhs_m + rn[None, :] * stride_rhs_n

        scale_row_start = m_start // BLOCK_SIZE_K

        # ── K-loop over M_g with block-wise 1D+1D scaling ──
        # M_g is always a multiple of BLOCK_SIZE_K (data padded), so no masking needed.
        loop_k = M_g // BLOCK_SIZE_K
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        for k in range(loop_k):
            if A_K_CONTIGUOUS:
                a = tl.load(tl.multiple_of(LHS_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)
            elif stride_lhs_n == 1:
                a = tl.load(tl.multiple_of(LHS_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)
            else:
                a = tl.load(tl.multiple_of(LHS_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)

            if B_K_CONTIGUOUS:
                b = tl.load(tl.multiple_of(RHS_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)
            elif stride_rhs_n == 1:
                b = tl.load(tl.multiple_of(RHS_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)
            else:
                b = tl.load(tl.multiple_of(RHS_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)

            partial = tl.dot(a, b)

            # 1D+1D block-wise scales
            scale_row = scale_row_start + k
            a_s = tl.load(LHS_scales_ptr + scale_row * stride_ls_0 + rm * stride_ls_1)
            b_s = tl.load(RHS_scales_ptr + scale_row * stride_rs_0 + rn * stride_rs_1)
            acc += partial * a_s[:, None] * b_s[None, :]

            if A_K_CONTIGUOUS:
                LHS_BASE += BLOCK_SIZE_K
            else:
                LHS_BASE += BLOCK_SIZE_K * stride_lhs_m
            if B_K_CONTIGUOUS:
                RHS_BASE += BLOCK_SIZE_K
            else:
                RHS_BASE += BLOCK_SIZE_K * stride_rhs_m

        # ── Store output ──
        rm_s = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn_s = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s % OUT_N, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < OUT_M) & (rn_s[None, :] < OUT_N)
        C_ = C + group_idx.to(tl.int64) * stride_cg + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        if BETA_IS_ONE:
            acc += tl.load(C_, mask=c_mask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, c_mask)


# ── Blockwise FP8 Forward Public API ──


@scoped_amd_knobs(gfx942_enable=True)
def grouped_gemm_fp8_blockwise_triton_kernel(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_offs: torch.Tensor,
    trans_b: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Persistent grouped block-wise FP8 GEMM (CPU-sync-free) using Triton.

    Computes: out[offs[g]:offs[g+1], :] = A[offs[g]:offs[g+1], :] @ B_view[g]
    with block-wise scaling for each K-block.

    Args:
        a: [M_total, K] FP8 input (trans_a=False always).
        b: [G, N, K] (if trans_b=True) or [G, K, N] FP8 weights.
        a_scales: [K//128, M_total] float32, block-wise scale for A (pre-shuffled).
        b_scales: [G, ceil(N/128), ceil(K/128)] or [G, ceil(K/128), ceil(N/128)] float32.
        group_offs: [G+1] int64 prefix sum of group lengths.
        trans_b: If True, b[g] is [N, K] (transposed).
        out_dtype: Output dtype (default bfloat16).

    Returns:
        [M_total, N] output in out_dtype.
    """
    assert a.ndim == 2, f"a must be 2D, got {a.shape}"
    assert b.ndim == 3, f"b must be 3D, got {b.shape}"
    assert b_scales.ndim == 3, f"b_scales must be 3D, got {b_scales.shape}"

    M_total, K = a.shape
    G = b.shape[0]

    if trans_b:
        N = b.shape[1]
        stride_bk = b.stride(2)
        stride_bn = b.stride(1)
        stride_bs_n = b_scales.stride(1)
        stride_bs_k = b_scales.stride(2)
    else:
        N = b.shape[2]
        stride_bk = b.stride(1)
        stride_bn = b.stride(2)
        stride_bs_n = b_scales.stride(2)
        stride_bs_k = b_scales.stride(1)

    stride_bg = b.stride(0)
    stride_ak = a.stride(1)

    out = torch.empty((M_total, N), device=a.device, dtype=out_dtype)
    # a_scales arrives pre-shuffled as [K_blocks, M_total] (quant op + CK both emit
    # this layout); kernel reads it coalesced with no runtime .T.contiguous().
    num_sms = get_num_cus()

    aligned = K % 128 == 0
    # First call for this (G, N, K, aligned) shape: prime autotune with a balanced
    # group_offs distribution. Triton's autotune key is (G, N, K) only — group_lens
    # is not part of the key, so whichever distribution happens to drive the first
    # call gets baked into the cached config. In MoE training, per-step routing is
    # uneven and varies, so without this warm-up we'd cache a config tuned to one
    # accidental imbalance. Run a synthetic balanced-offs trial into a scratch out
    # so the chosen config generalizes across the lifetime of the process.
    if (G, N, K, aligned) not in _grouped_blockwise_warmed:
        _grouped_blockwise_warmed.add((G, N, K, aligned))
        per = M_total // G
        bal_offs = torch.arange(G + 1, device=group_offs.device, dtype=group_offs.dtype) * per
        bal_offs[-1] = M_total
        out_warm = torch.empty_like(out)
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "amd"):
            triton.knobs.amd.use_async_copy = False
        _grouped_blockwise_fp8_persistent_gemm_kernel[(num_sms,)](
            a,
            b,
            out_warm,
            a_scales,
            b_scales,
            bal_offs,
            G,
            N,
            K,
            a.stride(0),
            stride_bg,
            stride_bn,
            out_warm.stride(0),
            out_warm.stride(1),
            a_scales.stride(0),
            a_scales.stride(1),
            b_scales.stride(0),
            stride_bs_n,
            stride_bs_k,
            stride_ak=stride_ak,
            stride_bk=stride_bk,
            NUM_SMS=num_sms,
            NUM_XCDS=NUM_XCDS,
            EVEN_K=aligned,
            CACHE_MODIFIER=".ca",
            G_POW2=triton.next_power_of_2(G),
            waves_per_eu=0,
            matrix_instr_nonkdim=16,
            kpack=2,
        )

    if hasattr(triton, "knobs") and hasattr(triton.knobs, "amd"):
        triton.knobs.amd.use_async_copy = False
    _grouped_blockwise_fp8_persistent_gemm_kernel[(num_sms,)](
        a,
        b,
        out,
        a_scales,
        b_scales,
        group_offs,
        G,
        N,
        K,
        a.stride(0),
        stride_bg,
        stride_bn,
        out.stride(0),
        out.stride(1),
        a_scales.stride(0),
        a_scales.stride(1),
        b_scales.stride(0),
        stride_bs_n,
        stride_bs_k,
        stride_ak=stride_ak,
        stride_bk=stride_bk,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        EVEN_K=aligned,
        CACHE_MODIFIER=".ca",
        G_POW2=triton.next_power_of_2(G),
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=2,
    )
    return out


# ── Blockwise FP8 Variable-K Backward Public API ──


@scoped_amd_knobs(gfx942_enable=False)
def grouped_gemm_fp8_blockwise_variable_k_triton_kernel(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    lhs_scales: torch.Tensor,
    rhs_scales: torch.Tensor,
    group_offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    a_k_contig: bool = False,
    b_k_contig: bool = False,
    out_M: int = -1,
    out_N: int = -1,
    beta: float = 0.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Variable-K grouped block-wise FP8 GEMM (backward, 1D+1D scaling) using Triton.

    Computes: C[g] = lhs[offs[g]:offs[g+1]]^T @ rhs[offs[g]:offs[g+1]]
    with 1D+1D block-wise scaling applied in the K-loop.

    Output: [G, OUT_M, OUT_N].

    Args:
        lhs: [M_padded_total, OUT_M] FP8 if a_k_contig=False (default).
             [OUT_M, M_padded_max] FP8 if a_k_contig=True (K-axis contig).
        rhs: [M_padded_total, OUT_N] or [OUT_N, M_padded_max] (mirror of lhs).
        lhs_scales: [ceil(M_padded/128), OUT_M] float32.
        rhs_scales: [ceil(M_padded/128), OUT_N] float32.
        group_offs: [G+1] int64 padded segment offsets.
        out_dtype: Output dtype (default bfloat16).
        a_k_contig: If True, lhs is the transposed layout [OUT_M, M_padded_max]
                    so the K-axis is contiguous → kernel uses vectorized K-contig
                    loads. Combined with the fused-quant-with-xpose op, replaces
                    the strided-A pattern at no extra cost.
        b_k_contig: Same for rhs.
        out_M, out_N: Required when *_k_contig=True (cannot infer from transposed
                      shape because it equals OUT_M/N).
        beta: ``0.0`` (overwrite) or ``1.0`` (accumulate into ``out``).
        out: Optional pre-allocated ``(G, OUT_M, OUT_N)`` output buffer. See
            ``grouped_gemm_fp8_tensorwise_variable_k_triton_kernel``.

    Returns:
        [G, OUT_M, OUT_N] output (the same tensor as ``out`` when it was given).
    """
    assert lhs.ndim == 2 and rhs.ndim == 2
    G = group_offs.shape[0] - 1

    if a_k_contig:
        OUT_M = out_M if out_M > 0 else lhs.shape[0]
    else:
        OUT_M = lhs.shape[1]
    if b_k_contig:
        OUT_N = out_N if out_N > 0 else rhs.shape[0]
    else:
        OUT_N = rhs.shape[1]

    out = _resolve_variable_k_out(out, beta, (G, OUT_M, OUT_N), lhs.device, out_dtype)
    num_sms = get_num_cus()

    # K-axis stride: for K-contig, dim 1 of [OUT_M, M_padded_max] = 1.
    # For strided, dim 0 of [M_padded_total, OUT_M] = OUT_M.
    stride_lhs_m = lhs.stride(1) if a_k_contig else lhs.stride(0)
    stride_rhs_m = rhs.stride(1) if b_k_contig else rhs.stride(0)
    # Output-row stride: for K-contig, dim 0 = M_padded_max. For strided, dim 1 = 1.
    stride_lhs_n = lhs.stride(0) if a_k_contig else lhs.stride(1)
    stride_rhs_n = rhs.stride(0) if b_k_contig else rhs.stride(1)

    # Same balanced-warmup logic as the fwd kernel: autotune key is
    # (G, OUT_M, OUT_N, A_K_CONTIGUOUS, B_K_CONTIGUOUS) — group_offs is not part
    # of the key, so prime the cache once with a balanced distribution so the
    # chosen config generalizes across MoE per-step routing variation.
    #
    # The output dtype and BETA_IS_ONE belong in the warm key too. Triton's autotuner
    # folds tensor dtypes into its own cache key and benchmarks every candidate config
    # by launching the kernel on the arguments it was given, so a beta=1 launch that
    # still has to tune would accumulate into the caller's buffer once per benchmark
    # iteration. Priming on a scratch buffer first keeps the real launch a cache hit.
    beta_is_one = beta == 1.0
    warm_key = (G, OUT_M, OUT_N, a_k_contig, b_k_contig, out.dtype, beta_is_one)
    if warm_key not in _grouped_blockwise_vk_warmed:
        _grouped_blockwise_vk_warmed.add(warm_key)
        # Padded segment lens for variable-K need to respect BLOCK_K alignment;
        # use M_padded // G rounded down to BLOCK_K (=128) granularity.
        M_padded = lhs.shape[1] if a_k_contig else lhs.shape[0]
        per = max((M_padded // G) // 128 * 128, 128)
        bal_offs = torch.arange(G + 1, device=group_offs.device, dtype=group_offs.dtype) * per
        bal_offs[-1] = M_padded
        # Zeroed, not empty: with beta=1 the kernel reads this buffer back, and
        # uninitialized NaNs would skew the benchmark.
        out_warm = torch.zeros_like(out)
        _grouped_blockwise_fp8_variable_k_gemm_kernel[(num_sms,)](
            lhs,
            rhs,
            out_warm,
            lhs_scales,
            rhs_scales,
            bal_offs,
            G,
            OUT_M,
            OUT_N,
            stride_lhs_m,
            stride_rhs_m,
            out_warm.stride(0),
            out_warm.stride(1),
            out_warm.stride(2),
            lhs_scales.stride(0),
            lhs_scales.stride(1),
            rhs_scales.stride(0),
            rhs_scales.stride(1),
            stride_lhs_n=stride_lhs_n,
            stride_rhs_n=stride_rhs_n,
            A_K_CONTIGUOUS=a_k_contig,
            B_K_CONTIGUOUS=b_k_contig,
            NUM_SMS=num_sms,
            NUM_XCDS=NUM_XCDS,
            CACHE_MODIFIER=".ca",
            BETA_IS_ONE=beta_is_one,
            waves_per_eu=2,
            matrix_instr_nonkdim=16,
            kpack=2,
        )

    _grouped_blockwise_fp8_variable_k_gemm_kernel[(num_sms,)](
        lhs,
        rhs,
        out,
        lhs_scales,
        rhs_scales,
        group_offs,
        G,
        OUT_M,
        OUT_N,
        stride_lhs_m,
        stride_rhs_m,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lhs_scales.stride(0),
        lhs_scales.stride(1),
        rhs_scales.stride(0),
        rhs_scales.stride(1),
        stride_lhs_n=stride_lhs_n,
        stride_rhs_n=stride_rhs_n,
        A_K_CONTIGUOUS=a_k_contig,
        B_K_CONTIGUOUS=b_k_contig,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CACHE_MODIFIER=".ca",
        BETA_IS_ONE=beta_is_one,
        waves_per_eu=2,
        matrix_instr_nonkdim=16,
        kpack=2,
    )
    return out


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



# NUMBUG_S3_FUSED: in-kernel scheme signs (ops/scheme2.py). Same counter hash as scheme2._hash_bit; the
# FP8 sign bit of A rows (hash(m) [^ sigma(k // 128)]) and B rows (hash(n)) is XORed in registers right after the
# load, the output sign hash(m) ^ hash(n) ^ glob is XORed into the stored bits (exactly scheme2.flip_rows / unsign_).
@triton.jit
def _nb_hash_bit(idx, k):
    x = idx.to(tl.uint32) + k.to(tl.uint32, bitcast=True)
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = (x >> 16) ^ x
    return (x & 1).to(tl.int32)


@triton.jit
def _nb_fmix(x):
    """murmur3 fmix32 of a uint32 scalar."""
    x = x ^ (x >> 16)
    x = x * 0x85EBCA6B
    x = x ^ (x >> 13)
    x = x * 0xC2B2AE35
    x = x ^ (x >> 16)
    return x


@triton.jit
def _nb_tile_bit(g, tm, tn, k):
    """Scheme 4 tile sign (int32 0/1) of output tile (g, tm, tn) (group, tile row, tile column; never the program
    id) under key k (int32 bits): bit 0 of fmix32(k ^ h), h = the coordinates packed by chained fmix32 rounds (no
    additive key: calls never share shifted windows of one sign sequence); scheme2.tile_bits is the reference."""
    h = _nb_fmix(g.to(tl.uint32) ^ 0x9E3779B9)
    h = _nb_fmix(h ^ tm.to(tl.uint32))
    h = _nb_fmix(h ^ tn.to(tl.uint32))
    x = _nb_fmix(k.to(tl.uint32, bitcast=True) ^ h)
    return (x & 1).to(tl.int32)


@triton.jit
def _nb_words4(p8, L):
    """The 4 int32 words of one K-contiguous operand row read by the Scheme 4 content hash (PRIMUS_TURBO_S4_SIGN=hash;
    the dense dsv4up _nb_fold4): word i at byte offset 4 * ((i * L // 4) // 4), i = 0..3; p8: the row's first byte, L:
    its length in bytes (a multiple of 4). Unmasked loads of valid addresses: a masked scalar load becomes a predicated
    block per load on AMD, which serializes the round trips (measured +6-12 % on the grouped GEMMs)."""
    p = p8.to(tl.pointer_type(tl.int32))
    w0 = tl.load(p)
    w1 = tl.load(p + (L // 4) // 4)
    w2 = tl.load(p + (2 * L // 4) // 4)
    w3 = tl.load(p + (3 * L // 4) // 4)
    return w0, w1, w2, w3


@triton.jit
def _nb_fold4(h, w0, w1, w2, w3, ok):
    """h (uint32) <- fmix32(h ^ w_i), i = 0..3; ok False: the words fold as 0 (empty variable-K group)."""
    h = _nb_fmix(h ^ tl.where(ok, w0, 0).to(tl.uint32, bitcast=True))
    h = _nb_fmix(h ^ tl.where(ok, w1, 0).to(tl.uint32, bitcast=True))
    h = _nb_fmix(h ^ tl.where(ok, w2, 0).to(tl.uint32, bitcast=True))
    h = _nb_fmix(h ^ tl.where(ok, w3, 0).to(tl.uint32, bitcast=True))
    return h


@triton.jit
def _nb_content_key(k, pa, LA, psa, LSA, pb, LB, psb, LSB, ok):
    """Scheme 4 content key of an output tile (int32 bits): the role key k folded with 4 words each of the tile's first
    A (LHS) row inside the tile's K range, the A scale row over the same range, the first B (RHS) row and its scale row
    (same spec as the dense dsv4up _nb_content_key; scheme2.content_key_ref is the reference). All 16 loads are issued
    before the fold. Every pointer must be valid even when ok is False (the caller then points at the row base)."""
    a0, a1, a2, a3 = _nb_words4(pa, LA)
    sa0, sa1, sa2, sa3 = _nb_words4(psa, LSA)
    b0, b1, b2, b3 = _nb_words4(pb, LB)
    sb0, sb1, sb2, sb3 = _nb_words4(psb, LSB)
    h = k.to(tl.uint32, bitcast=True)
    h = _nb_fold4(h, a0, a1, a2, a3, ok)
    h = _nb_fold4(h, sa0, sa1, sa2, sa3, ok)
    h = _nb_fold4(h, b0, b1, b2, b3, ok)
    h = _nb_fold4(h, sb0, sb1, sb2, sb3, ok)
    return h.to(tl.int32, bitcast=True)


@triton.jit
def _nb_key_words(pa, LA, psa, LSA, pb, LB, psb, LSB):
    """The 16 words _nb_content_key folds (issued together; variable-K NB_TSH 2 loads them one tile ahead)."""
    a0, a1, a2, a3 = _nb_words4(pa, LA)
    sa0, sa1, sa2, sa3 = _nb_words4(psa, LSA)
    b0, b1, b2, b3 = _nb_words4(pb, LB)
    sb0, sb1, sb2, sb3 = _nb_words4(psb, LSB)
    return a0, a1, a2, a3, sa0, sa1, sa2, sa3, b0, b1, b2, b3, sb0, sb1, sb2, sb3


@triton.jit
def _nb_key_fold(k, a0, a1, a2, a3, sa0, sa1, sa2, sa3, b0, b1, b2, b3, sb0, sb1, sb2, sb3, ok):
    """_nb_content_key from words loaded earlier (_nb_key_words): the same bits."""
    h = k.to(tl.uint32, bitcast=True)
    h = _nb_fold4(h, a0, a1, a2, a3, ok)
    h = _nb_fold4(h, sa0, sa1, sa2, sa3, ok)
    h = _nb_fold4(h, b0, b1, b2, b3, ok)
    h = _nb_fold4(h, sb0, sb1, sb2, sb3, ok)
    return h.to(tl.int32, bitcast=True)


@triton.jit
def _nb_zeros16(x):
    """16 int32 scalar zeros (the initial values of the one-tile-ahead key words)."""
    z = x * 0
    return z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z


@triton.jit
def _nb_vk_words(t, LHS, LHS_scale, RHS, RHS_scale, go_pad_ptr, tiles_m, tiles_n, stride_lm, stride_lk, stride_lsm,
                 stride_lsk, stride_rm, stride_rk, stride_rsm, stride_rsk, BLOCK_SIZE_M: tl.constexpr,
                 BLOCK_SIZE_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr, VEC: tl.constexpr):
    """the 16 content-key words of variable-K tile t (the variable-K kernel's tile map; an empty group reads the row
    bases, its words fold as 0)."""
    tiles_per_group = tiles_m * tiles_n
    gi = t // tiles_per_group
    local_tile = t - gi * tiles_per_group
    num_pid_in_group = GROUP_SIZE_M * tiles_n
    first_pid_m = (local_tile // num_pid_in_group) * GROUP_SIZE_M
    group_size_m = min(tiles_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
    pid_n = (local_tile % num_pid_in_group) // group_size_m
    m0 = tl.load(go_pad_ptr + gi)  # (not named m_start: nb_xpost reads the tile's own m_start load)
    M_g = (tl.load(go_pad_ptr + gi + 1) - m0).to(tl.int32)
    ms = tl.where(M_g > 0, m0, 0)
    s0 = (ms // VEC).to(tl.int32)
    lr = (pid_m * BLOCK_SIZE_M).to(tl.int64)
    rr = (pid_n * BLOCK_SIZE_N).to(tl.int64)
    return _nb_key_words(LHS + lr * stride_lm + ms * stride_lk, M_g, LHS_scale + lr * stride_lsm + s0 * stride_lsk,
                         M_g // VEC, RHS + rr * stride_rm + ms * stride_rk, M_g,
                         RHS_scale + rr * stride_rsm + s0 * stride_rsk, M_g // VEC)


@triton.jit
def _nb_xor8(x, bit):
    """FP8 tensor x with its sign bit XORed by bit (int32 0/1, broadcastable)."""
    m = (bit * 0x80).to(tl.uint8)
    return (x.to(tl.uint8, bitcast=True) ^ m).to(x.dtype, bitcast=True)


@triton.jit
def _nb_out_sign(c, bit):
    """16- or 32-bit float tensor c with its sign bit XORed by bit (int32 0/1, broadcastable)."""
    if c.dtype.primitive_bitwidth == 16:
        return (c.to(tl.int16, bitcast=True) ^ (bit * -32768).to(tl.int16)).to(c.dtype, bitcast=True)
    else:
        return (c.to(tl.int32, bitcast=True) ^ (bit << 31)).to(c.dtype, bitcast=True)


VEC_SIZE = 32
# Scheme 4 content-key words of the variable-K wgrad tiles (PRIMUS_TURBO_S4_SIGN=hash; same bits either way): 1 (default)
# = loaded one tile ahead, issued after the previous tile's K-loop (NB_TSH 2; their memory latency otherwise sits
# ahead of every tile's K-loop: -3 to -4 % kernel time at the GPT-OSS MoE shapes); 0 = at the tile (NB_TSH 1). The
# persistent kernel always loads them at the tile: at 511 VGPRs, words carried one tile ahead spill (11 VGPRs; up to
# +3 % measured).
HASH_PF = int(os.environ.get("PRIMUS_TURBO_S4_HASH_PF", "1"))


@triton.jit(do_not_specialize=["nb_key_a", "nb_key_b", "nb_glob"])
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
    NUMBUG_CNEG: tl.constexpr = 0,  # sign scheme: compile variant with C-neg on every WMMA (ops/scheme2.py)
    nb_key_a=0,  # sign-scheme fused signs (int32 bit patterns of scheme2.key(c, "A" / "B")), output global sign bit
    nb_key_b=0,
    nb_glob=0,
    NB_ROWS: tl.constexpr = 0,  # A rows hash(tight token index) / B rows hash(n)
    NB_ALT: tl.constexpr = 0,  # sigma(k // 128) on A (BLOCK_SIZE_K == 128: one K-block per iteration)
    NB_OUT: tl.constexpr = 0,  # output sign (rows: hash(m) ^ hash(n)) ^ nb_glob
    NB_OPS: tl.constexpr = 1,  # 1: XOR the operand signs in-kernel; 0: operands arrive signed (producer-fused)
    nb_seed_ptr=None,  # Scheme 4 (NB_TS): int32 device seed, XORed into nb_key_a (graph replays read the new value)
    NB_TS: tl.constexpr = 0,  # Scheme 4: random sign sigma per output tile (group, tile m, tile n); in-kernel alternation
    NB_XPOST: tl.constexpr = 0,  # Scheme 4: the A sign XOR is inserted after A's LDS read by a TTGIR hook (nb_xpost.py)
    NB_TSH: tl.constexpr = 0,  # Scheme 4 tile sign from the operand content (PRIMUS_TURBO_S4_SIGN=hash): nb_key_a = the
    # role key, folded with the tile's operand words (_nb_content_key); nb_seed_ptr unused
):
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    tl.static_assert(NB_TSH == 0 or NB_TS == 1, "NB_TSH: content-hash tile sign needs NB_TS=1")
    if NB_TS:
        tl.static_assert(NB_OPS == 1 and NB_ALT == 1 and NB_ROWS == 0,
                         "NB_TS: Scheme 4 (in-kernel Scheme 1 + tile sign)")
        if not NB_TSH:
            nb_tk = nb_key_a ^ tl.load(nb_seed_ptr)
    # Sign-scheme compile-time guards (no code emitted): the masked K tail below applies no K-block sign, so NB_ALT /
    # NB_TS need K % BLOCK_SIZE_K == 0; the K-block signs need the C-neg compile.
    tl.static_assert((NB_ALT == 0 and NB_TS == 0) or EVEN_K == 1,
                     "sign scheme: NB_ALT / NB_TS need EVEN_K (K % 128 == 0)")
    tl.static_assert((NB_ALT == 0 and NB_TS == 0) or BLOCK_SIZE_K == 128,
                     "sign scheme: the K-block sign (ki & 1) needs BLOCK_SIZE_K == 128")
    tl.static_assert((NB_ALT == 0 and NB_TS == 0) or NUMBUG_CNEG == 1,
                     "sign scheme: NB_ALT / NB_TS need the C-neg compile")
    tl.static_assert(NB_XPOST == 0 or NB_TS == 1, "sign scheme: NB_XPOST (sign after the LDS read) is Scheme 4 only")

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
        if NB_ROWS:
            nb_ra = _nb_hash_bit(m_out + rm, nb_key_a)  # tight token index (rm < M_g: never a padding row)
            nb_rb = _nb_hash_bit(rn, nb_key_b)
        else:
            nb_ra = tl.zeros((BLOCK_SIZE_M,), dtype=tl.int32)
        if NB_TSH:  # Scheme 4, content key: the tile's first token row of A (a real row: pid_m * BM < M_g), the
            # expert's first B row of the tile, and their K-block scale rows (K-contiguous, checked on the host)
            nb_r0 = m_rd + pid_m * BLOCK_SIZE_M
            nb_g = group_idx.to(tl.int64)
            nb_c0 = (pid_n * BLOCK_SIZE_N).to(tl.int64)
            nb_ck = _nb_content_key(nb_key_a, A + nb_r0 * stride_am, K, A_scale + nb_r0 * stride_asm, K // VEC,
                                    B + nb_g * stride_bg + nb_c0 * stride_bn, K,
                                    B_scale + nb_g * stride_bsg + nb_c0 * stride_bsn, K // VEC, True)
            nb_sg = _nb_tile_bit(group_idx, pid_m, pid_n, nb_ck)
        elif NB_TS:  # Scheme 4: sigma = -1 tiles compute -S1(-A): the alternation's phase flips (XOR the even blocks)
            nb_sg = _nb_tile_bit(group_idx, pid_m, pid_n, nb_tk)
        for ki in range(0, loop_k):
            a = tl.load(tl.multiple_of(A_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)  # (BM, BK)
            b = tl.load(tl.multiple_of(B_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)  # (BK, BN)
            if NB_TS:
                if not NB_XPOST:  # NB_XPOST: A stays unsigned here (direct-to-LDS async copy); the XOR follows the LDS read
                    a = _nb_xor8(a, (ki & 1) ^ nb_sg)
            elif NB_OPS and NB_ALT:
                a = _nb_xor8(a, (nb_ra ^ (ki & 1))[:, None])
            elif NB_OPS and NB_ROWS:
                a = _nb_xor8(a, nb_ra[:, None])
            if NB_OPS and NB_ROWS:
                b = _nb_xor8(b, nb_rb[None, :])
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
            if NB_OPS and NB_ROWS:  # only the in-range K entries (the reference flips the tensor; masked loads stay +0)
                a = _nb_xor8(a, nb_ra[:, None] & k_mask[None, :].to(tl.int32))
                b = _nb_xor8(b, nb_rb[None, :] & k_mask[:, None].to(tl.int32))
            a_s = tl.trans(tl.load(AS_BASE))
            b_s = tl.trans(tl.load(BS_BASE))
            acc = tl.dot_scaled(a, a_s, A_FMT, b, b_s, B_FMT, acc)

        c = acc.to(C.type.element_ty)
        rm_s = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
        rn_s = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        if NB_OUT:
            if NB_ROWS:
                nb_o = (_nb_hash_bit(m_out + rm_s, nb_key_a)[:, None] ^ _nb_hash_bit(rn_s, nb_key_b)[None, :]) ^ nb_glob
            elif NB_TS:
                nb_o = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32) + (nb_glob ^ nb_sg)
            else:
                nb_o = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32) + nb_glob
            c = _nb_out_sign(c, nb_o)
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < M_g) & (rn_s[None, :] < N)
        if NB_TS:
            # The rows / columns of a partial last tile wrap (% M_g, % N) onto the group's first tile row / the first
            # tile column: plain kernels write identical duplicates there, but those duplicates carry this tile's
            # sign. Store only the tile's own rows / columns, so every output element has exactly one writer.
            nb_um = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            nb_un = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_mask = (nb_um[:, None] < M_g) & (nb_un[None, :] < N)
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
    c = torch.empty((a.shape[0], N), dtype=out_dtype, device=a.device)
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
    from primus_turbo.pytorch.ops import scheme2 as _s2

    _cn = _s2.launch_hit("_grouped_mxfp8_persistent_gemm_kernel")
    try:  # reset even when the compile / launch raises (a stale 1 would C-negate the next plain compile)
        _fk = _s2.fused_kernel_args("_grouped_mxfp8_persistent_gemm_kernel", K=K, beta_is_one=False)
        if _fk.get("NB_TSH"):  # content key: K-contiguous rows, word-aligned (scales (M, K/32) / (G, N, K/32))
            _s2.check_hash_operands("_grouped_mxfp8_persistent_gemm_kernel", a, b, a_s, b_s)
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
            NUMBUG_CNEG=_cn,
            **_fk,
        )
    finally:
        _s2._CNEG_COMPILING = 0
        _s2.XPOST_EXPECT[0] = None
    return c


# ═══════════════════════════════════════════════════════════════════════════════
# Variable-K backward (wgrad): C[g] = LHS[g] @ RHS[g]^T, reduction over M_g (dim1)
#   LHS = grad_out_col (OUT_M=N, M_total) e4m3, LHS_scale (N, M_total//32) u8
#   RHS = a_col        (OUT_N=K, M_total) e4m3, RHS_scale (K, M_total//32) u8
#   C   = (G, N, K)
#   go_pad: padded per-group offsets along M (each M_g a multiple of 128 → no mask)
# ═══════════════════════════════════════════════════════════════════════════════


@triton.jit(do_not_specialize=["nb_key_a", "nb_key_b"])
def _grouped_mxfp8_variable_k_gemm_kernel(
    LHS,
    RHS,
    C,
    LHS_scale,
    RHS_scale,
    go_pad_ptr,
    G,
    OUT_M,
    OUT_N,
    stride_lm,
    stride_lk,
    stride_rm,
    stride_rk,
    stride_cg,
    stride_cm,
    stride_cn,
    stride_lsm,
    stride_lsk,
    stride_rsm,
    stride_rsk,
    BLOCK_SIZE_M: tl.constexpr,  # over OUT_M (N)
    BLOCK_SIZE_N: tl.constexpr,  # over OUT_N (K)
    BLOCK_SIZE_K: tl.constexpr,  # reduction over M_g
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    VEC: tl.constexpr,
    LHS_FMT: tl.constexpr,  # "e4m3"/"e5m2" — independent (HYBRID wgrad is
    RHS_FMT: tl.constexpr,  # e5m2 grad_out x e4m3 activation)
    BETA_IS_ONE: tl.constexpr = False,
    NUMBUG_CNEG: tl.constexpr = 0,  # sign scheme: compile variant with C-neg on every WMMA (ops/scheme2.py)
    nb_key_a=0,  # sign-scheme fused signs: LHS rows hash(out feature m), RHS rows hash(in feature n)
    nb_key_b=0,
    NB_ROWS: tl.constexpr = 0,
    NB_ALT: tl.constexpr = 0,  # sigma(global 128-block of the colwise-padded token axis) on LHS
    NB_OUT: tl.constexpr = 0,  # output sign (rows: hash(m) ^ hash(n)) [^ NB_GGLOB parity of the group's last block]
    NB_GGLOB: tl.constexpr = 0,
    NB_OPS: tl.constexpr = 1,  # 1: XOR the operand signs in-kernel; 0: operands arrive signed (producer-fused)
    nb_seed_ptr=None,  # Scheme 4 (NB_TS): int32 device seed, XORed into nb_key_a
    NB_TS: tl.constexpr = 0,  # Scheme 4: random sign per output tile (group, tile m, tile n); in-kernel alternation
    NB_XB: tl.constexpr = 0,  # in-kernel alternation / tile sign XORed into the RHS tile (BK x BN) instead of LHS
    NB_XPOST: tl.constexpr = 0,  # Scheme 4: the K-block sign XOR is inserted after the LDS read by a TTGIR hook (nb_xpost.py)
    NB_TSH: tl.constexpr = 0,  # Scheme 4 tile sign from the operand content (PRIMUS_TURBO_S4_SIGN=hash; as the
    # persistent kernel): nb_key_a = the role key, nb_seed_ptr unused
):
    """With ``BETA_IS_ONE=True`` the kernel computes ``C = C + LHS[g] @ RHS[g]^T``,
    folding a gradient accumulation into the epilogue."""
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
    tiles_m = tl.cdiv(OUT_M, BLOCK_SIZE_M)
    tiles_n = tl.cdiv(OUT_N, BLOCK_SIZE_N)
    tiles_per_group = tiles_m * tiles_n
    total_tiles = G * tiles_per_group
    tl.static_assert(NB_TSH == 0 or NB_TS == 1, "NB_TSH: content-hash tile sign needs NB_TS=1")
    if NB_TS:
        tl.static_assert(NB_OPS == 1 and NB_ALT == 1 and NB_ROWS == 0,
                         "NB_TS: Scheme 4 (in-kernel Scheme 1 + tile sign)")
        if not NB_TSH:
            nb_tk = nb_key_a ^ tl.load(nb_seed_ptr)
    # NB_XB: a sign shared by a whole 128-K block of the tile commutes between the operands (the WMMA sees the same
    # products), so it can go on the smaller RHS tile: bit-identical, half the XORed bytes.
    tl.static_assert(NB_XB == 0 or (NB_OPS == 1 and NB_ALT == 1 and NB_ROWS == 0), "NB_XB: K-block signs only")
    # Sign-scheme compile-time guards (no code emitted). BETA_IS_ONE adds the old C before the epilogue applies the
    # output sign, which would give P + sign * C_old on sign -1 tiles / groups. K-block signs need the C-neg compile.
    tl.static_assert(BETA_IS_ONE == 0 or (NB_OUT == 0 and NB_ROWS == 0 and NB_ALT == 0 and NB_TS == 0),
                     "sign scheme: BETA_IS_ONE (beta = 1 accumulate) with sign-scheme flags is not supported")
    tl.static_assert((NB_ALT == 0 and NB_TS == 0 and NB_GGLOB == 0) or BLOCK_SIZE_K == 128,
                     "sign scheme: the K-block parities (nb_blk0 + _ki, NB_GGLOB) need BLOCK_SIZE_K == 128")
    tl.static_assert((NB_ALT == 0 and NB_TS == 0) or NUMBUG_CNEG == 1,
                     "sign scheme: NB_ALT / NB_TS need the C-neg compile")
    tl.static_assert(NB_XPOST == 0 or NB_TS == 1, "sign scheme: NB_XPOST (sign after the LDS read) is Scheme 4 only")

    tl.assume(stride_lm > 0)
    tl.assume(stride_rm > 0)
    tl.assume(stride_cm > 0)

    if NB_TSH == 2:  # content key one tile ahead: the first tile's words here, each next tile's after the K-loop
        (nb_w0, nb_w1, nb_w2, nb_w3, nb_w4, nb_w5, nb_w6, nb_w7, nb_w8, nb_w9, nb_w10, nb_w11, nb_w12, nb_w13, nb_w14,
         nb_w15) = _nb_zeros16(pid)
        if pid < total_tiles:
            (nb_w0, nb_w1, nb_w2, nb_w3, nb_w4, nb_w5, nb_w6, nb_w7, nb_w8, nb_w9, nb_w10, nb_w11, nb_w12, nb_w13,
             nb_w14, nb_w15) = _nb_vk_words(pid, LHS, LHS_scale, RHS, RHS_scale, go_pad_ptr, tiles_m, tiles_n,
                                            stride_lm, stride_lk, stride_lsm, stride_lsk, stride_rm, stride_rk,
                                            stride_rsm, stride_rsk, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M, VEC)

    for global_tile in range(pid, total_tiles, NUM_SMS):
        # ── Map to (group, local_tile) ──
        group_idx = global_tile // tiles_per_group
        local_tile = global_tile - group_idx * tiles_per_group

        # ── Swizzle local tile → (pid_m, pid_n) ──
        num_pid_in_group = GROUP_SIZE_M * tiles_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        # ── Group boundaries (M_g padded to BLOCK_SIZE_K → no K-mask) ──
        m_start = tl.load(go_pad_ptr + group_idx)  # int64
        M_g = (tl.load(go_pad_ptr + group_idx + 1) - m_start).to(tl.int32)

        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % OUT_M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % OUT_N
        rk = tl.arange(0, BLOCK_SIZE_K)
        rks = tl.arange(0, BLOCK_SIZE_K // VEC)
        rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_SIZE_M), BLOCK_SIZE_M)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # L as (BM, BK), R directly as (BK, BN) (M contiguous) — no in-reg
        # transpose, which otherwise inflates VGPRs and forces small tiles.
        L_BASE = LHS + rm[:, None] * stride_lm + (m_start + rk[None, :]) * stride_lk
        R_BASE = RHS + (m_start + rk[:, None]) * stride_rk + rn[None, :] * stride_rm
        sk0 = (m_start // VEC).to(tl.int32)
        # scales transposed (M/VEC, OUT): coalesced load along OUT dim, trans in-reg
        LS_BASE = LHS_scale + (sk0 + rks[:, None]) * stride_lsk + rm[None, :] * stride_lsm
        RS_BASE = RHS_scale + (sk0 + rks[:, None]) * stride_rsk + rn[None, :] * stride_rsm

        acc_dtype = tl.float32
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        loop_k = M_g // BLOCK_SIZE_K  # padded → no mask
        if NB_ROWS:
            nb_ra = _nb_hash_bit(rm, nb_key_a)
            nb_rb = _nb_hash_bit(rn, nb_key_b)
        else:
            nb_ra = tl.zeros((BLOCK_SIZE_M,), dtype=tl.int32)
        nb_blk0 = (m_start // BLOCK_SIZE_K).to(tl.int32)  # global 128-block of this group's first token
        if NB_TSH == 2:  # the content key from the words loaded one tile ahead (same bits as NB_TSH 1)
            nb_ck = _nb_key_fold(nb_key_a, nb_w0, nb_w1, nb_w2, nb_w3, nb_w4, nb_w5, nb_w6, nb_w7, nb_w8, nb_w9,
                                 nb_w10, nb_w11, nb_w12, nb_w13, nb_w14, nb_w15, M_g > 0)
            nb_sg = _nb_tile_bit(group_idx, pid_m, pid_n, nb_ck)
        elif NB_TSH:  # Scheme 4, content key: the tile's first LHS / RHS rows over the group's token range [m_start,
            # m_start + M_g) and their scale rows; an empty group reads the row bases (valid) and folds zero words
            nb_ok = M_g > 0
            nb_lr = (pid_m * BLOCK_SIZE_M).to(tl.int64)
            nb_rr = (pid_n * BLOCK_SIZE_N).to(tl.int64)
            nb_ms = tl.where(nb_ok, m_start, 0)
            nb_s0 = tl.where(nb_ok, sk0, 0)
            nb_ck = _nb_content_key(nb_key_a, LHS + nb_lr * stride_lm + nb_ms * stride_lk, M_g,
                                    LHS_scale + nb_lr * stride_lsm + nb_s0 * stride_lsk, M_g // VEC,
                                    RHS + nb_rr * stride_rm + nb_ms * stride_rk, M_g,
                                    RHS_scale + nb_rr * stride_rsm + nb_s0 * stride_rsk, M_g // VEC, nb_ok)
            nb_sg = _nb_tile_bit(group_idx, pid_m, pid_n, nb_ck)
        elif NB_TS:  # Scheme 4: sigma = -1 tiles compute -S1(-LHS) (alternation phase flipped)
            nb_sg = _nb_tile_bit(group_idx, pid_m, pid_n, nb_tk)
        for _ki in range(loop_k):
            l = tl.load(tl.multiple_of(L_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)  # (BM, BK)
            r = tl.load(tl.multiple_of(R_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)  # (BK, BN)
            if NB_TS and NB_XPOST:  # operands stay unsigned here (direct-to-LDS async copies); XOR after the LDS read
                pass
            elif NB_TS and NB_XB:
                r = _nb_xor8(r, ((nb_blk0 + _ki) & 1) ^ nb_sg)
            elif NB_TS:
                l = _nb_xor8(l, ((nb_blk0 + _ki) & 1) ^ nb_sg)
            elif NB_XB:
                r = _nb_xor8(r, (nb_blk0 + _ki) & 1)
            elif NB_OPS and NB_ALT:
                l = _nb_xor8(l, (nb_ra ^ ((nb_blk0 + _ki) & 1))[:, None])
            elif NB_OPS and NB_ROWS:
                l = _nb_xor8(l, nb_ra[:, None])
            if NB_OPS and NB_ROWS:
                r = _nb_xor8(r, nb_rb[None, :])
            ls = tl.trans(tl.load(LS_BASE))  # (BK//VEC, BM) -> (BM, BK//VEC)
            rs = tl.trans(tl.load(RS_BASE))
            acc = tl.dot_scaled(l, ls, LHS_FMT, r, rs, RHS_FMT, acc)
            L_BASE += BLOCK_SIZE_K * stride_lk
            R_BASE += BLOCK_SIZE_K * stride_rk
            LS_BASE += (BLOCK_SIZE_K // VEC) * stride_lsk
            RS_BASE += (BLOCK_SIZE_K // VEC) * stride_rsk

        if NB_TSH == 2:  # the next tile's key words, in flight during this tile's epilogue
            if global_tile + NUM_SMS < total_tiles:
                (nb_w0, nb_w1, nb_w2, nb_w3, nb_w4, nb_w5, nb_w6, nb_w7, nb_w8, nb_w9, nb_w10, nb_w11, nb_w12, nb_w13,
                 nb_w14, nb_w15) = _nb_vk_words(global_tile + NUM_SMS, LHS, LHS_scale, RHS, RHS_scale, go_pad_ptr,
                                                tiles_m, tiles_n, stride_lm, stride_lk, stride_lsm, stride_lsk,
                                                stride_rm, stride_rk, stride_rsm, stride_rsk, BLOCK_SIZE_M,
                                                BLOCK_SIZE_N, GROUP_SIZE_M, VEC)
        rm_s = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn_s = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        cmask = (rm_s[:, None] < OUT_M) & (rn_s[None, :] < OUT_N)
        C_ = C + group_idx.to(tl.int64) * stride_cg + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        if BETA_IS_ONE:
            acc += tl.load(C_, mask=cmask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        if NB_OUT:
            nb_o = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.int32)
            if NB_ROWS:
                nb_o = nb_o ^ _nb_hash_bit(rm_s, nb_key_a)[:, None] ^ _nb_hash_bit(rn_s, nb_key_b)[None, :]
            if NB_GGLOB:  # (-1)^(nb - 1): parity of the group's last global 128-block (empty group: -1 & 1 = 1)
                nb_o = nb_o ^ (((m_start + M_g) // BLOCK_SIZE_K - 1) & 1).to(tl.int32)
            if NB_TS:
                nb_o = nb_o ^ nb_sg
            c = _nb_out_sign(c, nb_o)
        tl.store(C_, c, cmask)


@scoped_amd_knobs
def grouped_gemm_mxfp8_variable_k_triton_kernel(
    lhs,
    lhs_scale,
    rhs,
    rhs_scale,
    go_pad,
    OUT_M,
    OUT_N,
    G,
    out_dtype=torch.bfloat16,
    num_cu=None,
    beta: float = 0.0,
    out=None,
):
    """C[g] (OUT_M,OUT_N) = beta * C[g] + lhs[:,g] @ rhs[:,g]^T.

    lhs (OUT_M,M_total), rhs (OUT_N,M_total). ``out`` / ``beta`` behave as in
    ``grouped_gemm_fp8_tensorwise_variable_k_triton_kernel``.
    """
    c = _resolve_variable_k_out(out, beta, (G, OUT_M, OUT_N), lhs.device, out_dtype)
    ls = lhs_scale.view(torch.uint8)
    rs = rhs_scale.view(torch.uint8)
    # Per-operand format (independent) — HYBRID wgrad pairs e5m2 grad_out with
    # e4m3 activation.
    lhs_fmt = "e5m2" if lhs.dtype == torch.float8_e5m2 else "e4m3"
    rhs_fmt = "e5m2" if rhs.dtype == torch.float8_e5m2 else "e4m3"
    cu = num_cu if num_cu is not None else torch.cuda.get_device_properties(lhs.device).multi_processor_count
    # Asymmetric 256x128 tile: with the R operand loaded directly as (BK,BN)
    # (no in-reg transpose) the VGPR budget fits 256x128, matching the
    # tensorwise variable_k throughput (~3.7x over the old 128x128 + r.T).
    BM, BN, BK = 256, 128, 128
    tiles_m = (OUT_M + BM - 1) // BM
    tiles_n = (OUT_N + BN - 1) // BN
    GM = 8 if min(tiles_m, tiles_n) < 16 else 4
    total_tiles = G * tiles_m * tiles_n
    num_sms = min(total_tiles, cu)
    chunk = 64 if num_sms >= NUM_XCDS * 64 else 32
    from primus_turbo.pytorch.ops import scheme2 as _s2

    _cn = _s2.launch_hit("_grouped_mxfp8_variable_k_gemm_kernel")
    try:  # reset even when the compile / launch raises (a stale 1 would C-negate the next plain compile)
        _fk = _s2.fused_kernel_args("_grouped_mxfp8_variable_k_gemm_kernel", K=None, beta_is_one=(beta == 1.0))
        if _fk.get("NB_TSH"):  # content key: token-contiguous rows, word-aligned (scales (OUT, M/32))
            _s2.check_hash_operands("_grouped_mxfp8_variable_k_gemm_kernel", lhs, rhs, ls, rs)
            if HASH_PF:
                _fk = dict(_fk, NB_TSH=2)
        _grouped_mxfp8_variable_k_gemm_kernel[(num_sms,)](
            lhs,
            rhs,
            c,
            ls,
            rs,
            go_pad,
            G,
            OUT_M,
            OUT_N,
            lhs.stride(0),
            lhs.stride(1),
            rhs.stride(0),
            rhs.stride(1),
            c.stride(0),
            c.stride(1),
            c.stride(2),
            ls.stride(0),  # stride_lsm (OUT_M);  ls is (OUT_M, M/VEC)
            ls.stride(1),  # stride_lsk (M/VEC, contiguous)
            rs.stride(0),  # stride_rsm (OUT_N);  rs is (OUT_N, M/VEC)
            rs.stride(1),  # stride_rsk (M/VEC, contiguous)
            BLOCK_SIZE_M=BM,
            BLOCK_SIZE_N=BN,
            BLOCK_SIZE_K=BK,
            GROUP_SIZE_M=GM,
            NUM_SMS=num_sms,
            NUM_XCDS=NUM_XCDS,
            CHUNK_SIZE=chunk,
            CACHE_MODIFIER=".ca",
            VEC=VEC_SIZE,
            LHS_FMT=lhs_fmt,
            RHS_FMT=rhs_fmt,
            BETA_IS_ONE=(beta == 1.0),
            num_warps=8,
            num_stages=3,
            waves_per_eu=2,
            matrix_instr_nonkdim=16,
            kpack=1,
            NUMBUG_CNEG=_cn,
            **_fk,
        )
    finally:
        _s2._CNEG_COMPILING = 0
        _s2.XPOST_EXPECT[0] = None
    return c
