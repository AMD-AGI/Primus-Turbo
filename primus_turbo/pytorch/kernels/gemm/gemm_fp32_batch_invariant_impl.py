###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launcher of the batch-invariant float32 GEMM (``primus_turbo/triton/gemm``)."""

import torch
import triton

from primus_turbo.triton.gemm.gemm_fp32_batch_invariant_kernel import (
    PRECISIONS,
    config_for,
    gemm_bf16x6_split_b_kernel,
    gemm_bf16x6_split_kernel,
    gemm_fp32_batch_invariant_kernel,
    n_class,
    split_bf16x3_kernel,
)

__all__ = ["PRECISIONS", "gemm_fp32_batch_invariant_impl"]

_SPLIT_BLOCK = 1024
_LDS_BYTES = (160 - 16) * 1024  # gfx950 LDS, less room for the layout-conversion scratch


def _split_bf16x3(x: torch.Tensor):
    """Split a 2D float32 tensor into bfloat16 hi / mid / lo planes in its memory order. Returns the
    hi plane as a view with x's strides, and the element distance between planes."""
    if x.is_contiguous():
        src, transposed = x, False
    elif x.t().is_contiguous():
        src, transposed = x.t(), True
    else:
        src, transposed = x.contiguous(), False
    n = src.numel()
    planes = torch.empty(3 * n, device=x.device, dtype=torch.bfloat16)
    if n:
        split_bf16x3_kernel[(triton.cdiv(n, _SPLIT_BLOCK),)](src, planes, n, BLOCK=_SPLIT_BLOCK)
    hi = planes[:n].view(src.shape)
    return (hi.t() if transposed else hi), n


def _launch(a: torch.Tensor, b: torch.Tensor, precision: str) -> torch.Tensor:
    """``a [M, K] @ b [K, N]`` (any strides) into a new contiguous float32 ``[M, N]``."""
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty(m, n, device=a.device, dtype=torch.float32)
    if m == 0 or n == 0:
        return c
    block_m, block_n, block_k, warps, stages, wpe = config_for(precision, m, n)
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    if precision == "bf16x6" and n_class(n) == "dense":
        # Compute-bound shapes split each operand once into three bf16 planes; routers (large K,
        # small N) keep the in-loop split, where splitting A beforehand would cost about the GEMM.
        # The path follows N (the weight), never M, so rows stay batch invariant.
        # Three bf16 planes per operand: keep the pipelined tiles within the LDS.
        stage_bytes = 3 * 2 * (block_m * block_k + block_k * block_n)
        stages = max(1, min(stages, _LDS_BYTES // stage_bytes))
        a_hi, plane_a = _split_bf16x3(a)
        b_hi, plane_b = _split_bf16x3(b)
        gemm_bf16x6_split_kernel[grid](
            a_hi, b_hi, c, m, n, k, plane_a, plane_b, *a_hi.stride(), *b_hi.stride(), *c.stride(),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8,
            num_warps=warps, num_stages=stages, waves_per_eu=wpe, matrix_instr_nonkdim=16,
        )  # fmt: skip
        return c
    if precision == "bf16x6":
        # Routers: split only B (the small weight, re-split by every M tile otherwise); A is split
        # in registers in the loop.
        stage_bytes = 4 * block_m * block_k + 3 * 2 * block_k * block_n
        stages = max(1, min(stages, _LDS_BYTES // stage_bytes))
        b_hi, plane_b = _split_bf16x3(b)
        gemm_bf16x6_split_b_kernel[grid](
            a, b_hi, c, m, n, k, plane_b, *a.stride(), *b_hi.stride(), *c.stride(),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8,
            num_warps=warps, num_stages=stages, waves_per_eu=wpe, matrix_instr_nonkdim=16,
        )  # fmt: skip
        return c
    gemm_fp32_batch_invariant_kernel[grid](
        a, b, c, m, n, k, *a.stride(), *b.stride(), *c.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8, PRECISION=precision,
        num_warps=warps, num_stages=stages, waves_per_eu=wpe, matrix_instr_nonkdim=16,
    )  # fmt: skip
    return c


@torch.library.custom_op("primus_turbo::gemm_fp32_batch_invariant_impl", mutates_args=(), device_types="cuda")
def gemm_fp32_batch_invariant_impl(
    a: torch.Tensor, trans_a: bool, b: torch.Tensor, trans_b: bool, precision: str
) -> torch.Tensor:
    """``op(a) @ op(b)`` in float32, ``op(x) = x.T`` when its ``trans_*`` is set: a [M, K] (or [K, M])
    and b [K, N] (or [N, K]) float32, result [M, N] float32."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    return _launch(a.t() if trans_a else a, b.t() if trans_b else b, precision)


@gemm_fp32_batch_invariant_impl.register_fake
def _gemm_fp32_batch_invariant_impl_meta(a, trans_a, b, trans_b, precision):
    m = a.shape[1] if trans_a else a.shape[0]
    n = b.shape[0] if trans_b else b.shape[1]
    return a.new_empty((m, n), dtype=torch.float32)
