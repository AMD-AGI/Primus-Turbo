###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
#
# Acknowledgement:
#   The persistent FP8 GEMM kernels in this file are adapted from tritonBLAS
#   (https://github.com/ROCm/tritonBLAS). We thank the tritonBLAS authors
#   for their high-quality Triton kernel implementations on AMD GPUs.
###############################################################################

"""Persistent Triton FP8 GEMM with per-tensor scales, every layout, launch configuration for gfx942.

Migrated from ``primus_turbo/triton/gemm/gemm_fp8_kernel.py`` (see ``provenance`` in the manifest); the tile selection
and compiler knob helpers it uses are the component triton/gemm_host. The device
kernel has one change: edge tiles (M or N not whole tiles) claim no contiguity they do
not have and are masked by their own indices, as in the bf16 kernel. ``launch`` is the gfx942 branch of the launcher that
was there.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_knobs
from primus_turbo.common.triton.gemm_host.origami_select import (
    origama_compute_sk_grid,
    origama_hardware_info,
    origama_select_params,
)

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


def offline_select_fp8(M, N, K, s_ak, s_bk, narrow=False):
    """FP8 config selection from MI300X bench data (out_fp8_gemm_persistent_full.yaml, 184 entries).

    Stride → layout:
      TN (trans_a=False, trans_b=True):  s_ak=1, s_bk=1   → C = A @ B^T
      TT (trans_a=False, trans_b=False): s_ak=1, s_bk≠1   → C = A @ B
      NT (trans_a=True,  trans_b=False): s_ak≠1, s_bk≠1   → C = A^T @ B

    ``narrow`` halves the tiles in N, for a launch whose 256 x 256 tiles do not fit in the LDS.

    Returns (BM, BN, BK, GM, NUM_SMS, CHUNK, CA, CB).
    """
    is_tn = s_ak == 1 and s_bk == 1

    tiles_m = (M + 255) // 256
    tiles_n = (N + 255) // 256

    # ── Block sizes (97% = 256×256, BK depends on layout) ──
    BM, BN = 256, 256
    BK = 128 if is_tn else 64  # TN→128 (84%), TT→64 (100%), NT→64 (91%)

    # TN with N≈3584 (tiles_n≤14) + M≥8192 (tiles_m≥32): 128×128×128
    # quadruples tile count for CU utilisation (448→1792)
    if is_tn and tiles_n <= 14 and tiles_m >= 32:
        BM, BN, BK = 128, 128, 128
    elif narrow:
        BN = 128

    # Recalculate tiles with actual block sizes
    tiles_m = (M + BM - 1) // BM
    tiles_n = (N + BN - 1) // BN
    total_tiles = tiles_m * tiles_n

    cu_count = origama_hardware_info().N_CU

    # ── NUM_SMS ──
    # tiles <= ~5 waves (cu*5): sk_grid for wave efficiency
    # tiles > ~5 waves: data-parallel (avoids regression at tiles>=1792)
    if total_tiles <= cu_count * 5:
        num_sms = origama_compute_sk_grid(M, N, K, BM, BN, BK, cu_count)
    else:
        num_sms = total_tiles

    # ── GROUP_SIZE_M ──
    # small tiles: GM=8 (87%); TN large: GM=4 (62%); TT/NT large: GM=5 (68-75%)
    if min(tiles_m, tiles_n) < 16:
        group_m = 8
    elif is_tn:
        group_m = 4
    else:
        group_m = 5

    # ── CHUNK_SIZE ──
    # persistent mode benefits from smaller chunks; data-parallel prefers 64
    if num_sms < total_tiles:
        chunk = min(32, max(1, num_sms // NUM_XCDS))
    else:
        chunk = 64

    return BM, BN, BK, group_m, num_sms, chunk, ".ca", ".ca"


@triton.jit()
def _fp8_persistent_gemm_kernel(
    A,
    B,
    C,
    A_scale_ptr,
    B_scale_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bn,
    stride_cm,
    stride_cn,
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
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    BETA_IS_ONE: tl.constexpr = False,
):
    """Persistent per-tensor-scaled FP8 GEMM."""
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_tiles = num_pid_m * num_pid_n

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

    for tile_id in range(pid, total_tiles, NUM_SMS):
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        rk = tl.arange(0, BLOCK_SIZE_K)
        # An edge tile wraps around: its indices are contiguous only where M and N are whole tiles.
        if EVEN_M:
            rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_SIZE_M), BLOCK_SIZE_M)
        if EVEN_N:
            rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)
        # Use int64 offsets for pointer arithmetic to prevent int32 overflow with large matrices
        A_BASE = A + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64) * stride_ak
        B_BASE = B + rk[:, None].to(tl.int64) * stride_bk + rn[None, :].to(tl.int64) * stride_bn

        loop_k = tl.cdiv(K, BLOCK_SIZE_K)
        if not EVEN_K:
            loop_k -= 1
        tl.assume(loop_k >= 0)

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
            k = loop_k
            rk = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            A_BASE = A + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64) * stride_ak
            B_BASE = B + rk[:, None].to(tl.int64) * stride_bk + rn[None, :].to(tl.int64) * stride_bn
            if stride_ak == 1:
                A_BASE = tl.multiple_of(A_BASE, (1, 16))
            else:
                A_BASE = tl.multiple_of(A_BASE, (16, 1))
            if stride_bk == 1:
                B_BASE = tl.multiple_of(B_BASE, (16, 1))
            else:
                B_BASE = tl.multiple_of(B_BASE, (1, 16))
            a = tl.load(A_BASE, mask=rk[None, :] < K, other=0.0, cache_modifier=CACHE_MODIFIER_A)
            b = tl.load(B_BASE, mask=rk[:, None] < K, other=0.0, cache_modifier=CACHE_MODIFIER_B)
            acc += tl.dot(a, b)

        # Apply per-tensor scale
        acc *= scale

        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        if EVEN_M:
            rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_SIZE_M), BLOCK_SIZE_M)
        if EVEN_N:
            rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)
        if not EVEN_M:
            c_mask_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M) < M
        else:
            c_mask_m = rm < M
        if not EVEN_N:
            c_mask_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N) < N
        else:
            c_mask_n = rn < N
        c_mask = c_mask_m[:, None] & c_mask_n[None, :]
        C_ = C + rm[:, None].to(tl.int64) * stride_cm + rn[None, :].to(tl.int64) * stride_cn
        if BETA_IS_ONE:
            acc += tl.load(C_, mask=c_mask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, c_mask)


@scoped_amd_knobs
def launch(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool = False,
) -> None:
    """``out[M, N] = scales * (op(a) @ op(b))``, or ``+=`` with ``accumulate``. The caller has checked the operands (``entry.py``)."""
    A_view = a.T if trans_a else a  # [M, K]
    B_view = b.T if trans_b else b  # [K, N]
    M, K = A_view.shape
    N = B_view.shape[1]

    # Ensure views have proper strides (no broadcast/expand zeros from autograd)
    if A_view.stride(0) == 0 or A_view.stride(1) == 0:
        A_view = A_view.contiguous()
    if B_view.stride(0) == 0 or B_view.stride(1) == 0:
        B_view = B_view.contiguous()

    stride_cm = out.stride(0)
    stride_cn = out.stride(1)

    # Stride constexprs for compiler optimisation
    s_ak = A_view.stride(1)
    s_bk = B_view.stride(0)

    # Accumulating reads ``out`` through the LDS as well, unless its tiles are whole and dense: 256 x 256 of
    # them do not fit in the 64 KB of gfx942.
    narrow = accumulate and (M % 256 != 0 or N % 256 != 0 or out.stride(1) != 1)
    block_m, block_n, block_k, group_m, num_sms, chunk_size, cache_a, cache_b = offline_select_fp8(
        M, N, K, s_ak, s_bk, narrow
    )
    waves_per_eu = 0
    # A gradient accumulated into an fp32 buffer keeps the tiles of the 16-bit output it is.
    out_dtype = torch.bfloat16 if accumulate and out.dtype == torch.float32 else out.dtype
    origami_params = origama_select_params(
        M,
        N,
        K,
        out_dtype,
        A_view.dtype,
        B_view.dtype,
        trans_a=trans_a,
        trans_b=trans_b,
    )
    if origami_params is not None:
        om, on, ok, ogm, oca, ocb = origami_params
        if (om, on, ok) == (block_m, block_n, block_k):
            group_m = ogm
            cache_a, cache_b = oca, ocb

    args = (
        A_view,
        B_view,
        out,
        a_scale_inv,
        b_scale_inv,
        M,
        N,
        K,
        A_view.stride(0),
        B_view.stride(1),
        stride_cm,
        stride_cn,
    )
    even_k = K % block_k == 0
    _fp8_persistent_gemm_kernel[(num_sms,)](
        *args,
        stride_ak=s_ak,
        stride_bk=s_bk,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        GROUP_SIZE_M=group_m,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk_size,
        EVEN_K=even_k,
        EVEN_M=M % block_m == 0,
        EVEN_N=N % block_n == 0,
        CACHE_MODIFIER_A=cache_a,
        CACHE_MODIFIER_B=cache_b,
        BETA_IS_ONE=accumulate,
        num_warps=8,
        num_stages=2,
        waves_per_eu=waves_per_eu,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
