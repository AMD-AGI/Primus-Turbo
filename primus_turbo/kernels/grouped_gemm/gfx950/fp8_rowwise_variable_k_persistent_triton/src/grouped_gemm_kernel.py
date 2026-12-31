###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Persistent Triton variable-K grouped GEMM (CPU-sync-free) of FP8 operands scaled per row of out (a) and per column (b), the
weight gradient of an FP8 mixture of experts: ``out[g] = lhs[rows of g].T @ rhs[rows of g]``, scaled, with the launch
configuration for gfx950.

Migrated from main cacd0a7a: the device code of
``primus_turbo/triton/grouped_gemm/grouped_gemm_fp8_kernel.py`` (``_grouped_fp8_rowwise_variable_k_gemm_kernel``)
and of ``grouped_gemm_helper.py`` with one change: each group's length is read from ``group_lens_ptr`` instead of
being the difference of two offsets, so that padding rows the offsets leave are not summed (main's callers never had
any). ``_get_gg_fp8_rw_vk_config`` is main's, reduced to
the gfx950 branch.
``launch`` is ``grouped_gemm_fp8_rowwise_variable_k_triton_kernel`` with a given ``out``. See ``provenance`` in the manifest.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_knobs

from .origami_select import (
    origama_calculate_lds_usage,
    origama_hardware_info,
    origama_select_params,
)

NUM_XCDS = 8


@functools.lru_cache(maxsize=None)
def _cus_of(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def get_num_cus() -> int:
    """The CUs of the current GPU: main's ``primus_turbo.pytorch.core.utils.get_num_cus``, which is cached for the
    process; here once per GPU."""
    return _cus_of(torch.cuda.current_device())


@functools.lru_cache(maxsize=256)
def _get_gg_fp8_rw_vk_config(OUT_M, OUT_N, avg_k, a_dtype, b_dtype, G, num_sms):
    """Cached kernel config for FP8 rowwise grouped GEMM variable-K backward."""
    # Mixed fp8 operands (HYBRID) need BLOCK_K=128. Below it Triton selects an MFMA whose
    # opcode bakes one fp8 format for both operands, so the e4m3 side is decoded as e5m2 and
    # its large codes read back as Inf/NaN. The forward config is pinned at 128 already,
    # which is why only the variable-K (wgrad) pass ever hit this.
    hybrid = a_dtype != b_dtype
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
    return blk_m, blk_n, blk_k, group_m, cache_a, cache_b, num_stages_val, chunk_size


# ===============================================================================
# Device code: the lengths from group_lens_ptr, otherwise unchanged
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
    group_lens_ptr,  # [G] int64: rows of group g from group_offs_ptr[g]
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
        M_g = tl.load(group_lens_ptr + group_idx).to(tl.int32)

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
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < OUT_M) & (rn_s[None, :] < OUT_N)
        # Cast group_idx to int64 to prevent overflow in C group offset
        C_ = C + group_idx.to(tl.int64) * stride_cg + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        if BETA_IS_ONE:
            acc += tl.load(C_, mask=c_mask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, c_mask)


# ===============================================================================
# Launcher
# ===============================================================================


@scoped_amd_knobs
def launch(lhs, rhs, lhs_scale, rhs_scale, group_offs, group_lens, out, accumulate):
    """``out[g] = lhs[rows of g].T @ rhs[rows of g]``, scaled, or ``+=`` with ``accumulate``, the rows of group g
    being the ``group_lens[g]`` from ``group_offs[g]``. The caller has checked the operands (``entry.py``).

    Main's ``grouped_gemm_fp8_rowwise_variable_k_triton_kernel`` with ``out`` given."""
    OUT_M = lhs.shape[1]
    OUT_N = rhs.shape[1]
    G = group_lens.shape[0]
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
        group_lens,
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
        BETA_IS_ONE=accumulate,
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
