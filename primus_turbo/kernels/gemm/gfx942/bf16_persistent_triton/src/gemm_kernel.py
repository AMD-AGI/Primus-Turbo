###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
#
# Acknowledgement:
#   The persistent GEMM kernels in this file are adapted from tritonBLAS
#   (https://github.com/ROCm/tritonBLAS). We thank the tritonBLAS authors
#   for their high-quality Triton kernel implementations on AMD GPUs.
###############################################################################

"""Persistent Triton GEMM for bf16 and fp16, every layout, with the launch configuration for gfx942.

Migrated from ``primus_turbo/triton/gemm/gemm_kernel.py`` (see ``provenance`` in the manifest); the tile selection
and compiler knob helpers it uses are the component triton/gemm_host. The device
kernel is unchanged; ``launch`` is the gfx942 branch of the launcher that was there.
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


def offline_select_bf16(
    M: int, N: int, K: int, s_ak: int, s_bk: int, narrow: bool = False
) -> tuple[int, int, int, int, int, int, str, str]:
    """BF16 config selection from MI300X bench data (out_bf16_gemm.yaml, 186 entries).

    Stride → layout:
      NT (trans_a=False, trans_b=True):  s_ak=1, s_bk=1   → C = A @ B^T
      NN (trans_a=False, trans_b=False): s_ak=1, s_bk≠1   → C = A @ B
      TN (trans_a=True,  trans_b=False): s_ak≠1, s_bk≠1   → C = A^T @ B
      TT (trans_a=True,  trans_b=True):  s_ak≠1, s_bk=1   → C = A^T @ B^T

    ``narrow`` halves the tiles in N, for a launch whose 256 x 256 tiles do not fit in the LDS.

    Returns (BM, BN, BK, GM, NUM_SMS, CHUNK, CA, CB).
    """
    # ── Block sizes (256×256×64 covers ~93% of bench entries) ──
    BM, BN, BK = 256, 128 if narrow else 256, 64

    tiles_m = (M + BM - 1) // BM
    tiles_n = (N + BN - 1) // BN
    total_tiles = tiles_m * tiles_n

    cu_count = origama_hardware_info().N_CU

    # ── NUM_SMS ──
    # Small grids: sk_grid for wave efficiency (persistent, NUM_SMS=256/304)
    # Large grids: data-parallel (NUM_SMS=total_tiles) to keep all CUs busy
    if total_tiles <= cu_count * 4:
        num_sms = origama_compute_sk_grid(M, N, K, BM, BN, BK, cu_count)
    else:
        num_sms = total_tiles

    # ── GROUP_SIZE_M ──
    if min(tiles_m, tiles_n) < 16:
        group_m = 8
    else:
        group_m = 4

    # ── CHUNK_SIZE ──
    # persistent mode: small chunks for XCD load-balance
    # data-parallel: 64 for large tile counts, 32 for small
    if num_sms < total_tiles:
        chunk = min(32, max(1, num_sms // NUM_XCDS))
    else:
        chunk = 64 if total_tiles > 1024 else 32

    return BM, BN, BK, group_m, num_sms, chunk, ".ca", ".ca"


@triton.jit()
def _bf16_persistent_gemm_kernel(
    A,
    B,
    C,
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
    A_LOAD_ALIGNED: tl.constexpr,
    B_LOAD_ALIGNED: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr = torch.backends.cuda.matmul.allow_tf32,
    BETA_IS_ONE: tl.constexpr = False,
):
    """Persistent BF16/FP16 GEMM."""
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

        rm_raw = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn_raw = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        rm = rm_raw % M
        rn = rn_raw % N
        rk = tl.arange(0, BLOCK_SIZE_K)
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
            if EVEN_M and A_LOAD_ALIGNED:
                if stride_ak == 1:
                    a = tl.load(tl.multiple_of(A_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER_A)
                else:
                    a = tl.load(tl.multiple_of(A_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER_A)
            else:
                a = tl.load(A_BASE, cache_modifier=CACHE_MODIFIER_A)

            if EVEN_N and B_LOAD_ALIGNED:
                if stride_bk == 1:
                    b = tl.load(tl.multiple_of(B_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER_B)
                else:
                    b = tl.load(tl.multiple_of(B_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER_B)
            else:
                b = tl.load(B_BASE, cache_modifier=CACHE_MODIFIER_B)

            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk

        if not EVEN_K:
            k = loop_k
            rk = k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            A_BASE = A + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64) * stride_ak
            B_BASE = B + rk[:, None].to(tl.int64) * stride_bk + rn[None, :].to(tl.int64) * stride_bn
            a_mask_k = rk[None, :] < K
            b_mask_k = rk[:, None] < K
            if EVEN_M and A_LOAD_ALIGNED:
                if stride_ak == 1:
                    A_BASE = tl.multiple_of(A_BASE, (1, 16))
                else:
                    A_BASE = tl.multiple_of(A_BASE, (16, 1))
            a = tl.load(A_BASE, mask=a_mask_k, other=0.0, cache_modifier=CACHE_MODIFIER_A)
            if EVEN_N and B_LOAD_ALIGNED:
                if stride_bk == 1:
                    B_BASE = tl.multiple_of(B_BASE, (16, 1))
                else:
                    B_BASE = tl.multiple_of(B_BASE, (1, 16))
            b = tl.load(B_BASE, mask=b_mask_k, other=0.0, cache_modifier=CACHE_MODIFIER_B)
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

        c_mask = (rm_raw[:, None] < M) & (rn_raw[None, :] < N)
        rm_s = rm_raw % M
        rn_s = rn_raw % N
        if EVEN_M:
            rm_s = tl.max_contiguous(tl.multiple_of(rm_s, BLOCK_SIZE_M), BLOCK_SIZE_M)
        if EVEN_N:
            rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        C_ = C + rm_s[:, None].to(tl.int64) * stride_cm + rn_s[None, :].to(tl.int64) * stride_cn
        if BETA_IS_ONE:
            acc += tl.load(C_, mask=c_mask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, c_mask)


@scoped_amd_knobs
def launch(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool = False,
) -> None:
    """``out[M, N] = op(a) @ op(b)``, or ``+=`` with ``accumulate``. The caller has checked the operands (``entry.py``)."""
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
    narrow = narrow or K == 1  # so does op(a) with one element per row
    BLOCK_M, BLOCK_N, BLOCK_K, group_m, num_sms, chunk_size, cache_a, cache_b = offline_select_bf16(
        M, N, K, s_ak, s_bk, narrow
    )
    num_stages, waves_per_eu = 2, 0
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
        if (om, on, ok) == (BLOCK_M, BLOCK_N, BLOCK_K):
            group_m = ogm
            cache_a, cache_b = oca, ocb

    even_k = K % BLOCK_K == 0
    even_m = M % BLOCK_M == 0
    even_n = N % BLOCK_N == 0

    # For partial M tiles with non-unit K stride (e.g. A comes from .T),
    # force C-contiguous so s_ak becomes 1, avoiding non-deterministic
    # interactions between strided access and modular index wrapping.
    if not even_m and A_view.stride(1) != 1:
        A_view = A_view.contiguous()
        s_ak = A_view.stride(1)
    # For partial N tiles with non-unit K stride (e.g. B comes from .T),
    # the K dim is dim-0; C-contiguous gives stride (N, 1) so s_bk = N,
    # NOT 1.  We still materialise a dense copy to eliminate any exotic
    # stride pattern, but this does NOT make K contiguous for B.
    if not even_n and B_view.stride(0) != 1:
        B_view = B_view.contiguous()
        s_bk = B_view.stride(0)

    # tl.multiple_of hints for vectorised loads are only valid when BOTH
    # the base pointer AND the non-contiguous stride are 16-element-aligned.
    # Subviews from TP/MoE weight slicing can have aligned strides but a
    # misaligned base address, which would cause garbage loads and NaN loss.
    stride_am = A_view.stride(0)
    stride_bn = B_view.stride(1)
    elem_bytes = A_view.element_size()
    ptr_aligned_a = A_view.data_ptr() % (16 * elem_bytes) == 0
    ptr_aligned_b = B_view.data_ptr() % (16 * elem_bytes) == 0
    if s_ak == 1:
        a_load_aligned = ptr_aligned_a and stride_am % 16 == 0
    else:
        a_load_aligned = ptr_aligned_a and s_ak % 16 == 0
    if s_bk == 1:
        b_load_aligned = ptr_aligned_b and stride_bn % 16 == 0
    else:
        b_load_aligned = ptr_aligned_b and s_bk % 16 == 0

    args = (A_view, B_view, out, M, N, K, stride_am, stride_bn, stride_cm, stride_cn)

    _bf16_persistent_gemm_kernel[(num_sms,)](
        *args,
        stride_ak=s_ak,
        stride_bk=s_bk,
        BLOCK_SIZE_M=BLOCK_M,
        BLOCK_SIZE_N=BLOCK_N,
        BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=group_m,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk_size,
        EVEN_K=even_k,
        EVEN_M=even_m,
        EVEN_N=even_n,
        A_LOAD_ALIGNED=a_load_aligned,
        B_LOAD_ALIGNED=b_load_aligned,
        CACHE_MODIFIER_A=cache_a,
        CACHE_MODIFIER_B=cache_b,
        BETA_IS_ONE=accumulate,
        num_warps=8,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
