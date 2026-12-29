###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
from typing import Optional, Tuple

import torch
import triton

from primus_turbo.triton.activation.swiglu_kernel import (
    swiglu_bwd_kernel,
    swiglu_fwd_kernel,
    swiglu_with_mask_bwd_kernel,
    swiglu_with_mask_fwd_kernel,
)

# The masked kernels: a persistent grid of 32 programs per CU, each walking its rows in column chunks of up to 2048
# (the fastest on MI325X at Mixtral 8x7B's 14336-wide rows).
_WITH_MASK_NUM_WARPS = 16


@functools.lru_cache(maxsize=None)
def _with_mask_num_programs(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count * 32


def _with_mask_block_n(hidden_size: int) -> int:
    return min(2048, triton.next_power_of_2(hidden_size))


# With the abs-max partials: one float32 partial per program, so the persistent grid stays within the partials
# quantize_fp8_tensorwise reduces (AMAX_MAX_BLOCKS in csrc/kernels/quantization/quantization_tensorwise.cu). 6
# programs per CU, and 4 warps with 1024-wide column chunks in the forward, were tuned on MI325X. The backward keeps
# the default's warps and column chunks, which set the summation order of the probs gradient.
AMAX_PARTIALS_MAX = 2048
_AMAX_PROGRAMS_PER_CU = 6
_AMAX_FWD_NUM_WARPS, _AMAX_FWD_BLOCK_N = 4, 1024


@functools.lru_cache(maxsize=None)
def _amax_num_programs_on(index: int) -> int:
    return min(
        AMAX_PARTIALS_MAX,
        torch.cuda.get_device_properties(index).multi_processor_count * _AMAX_PROGRAMS_PER_CU,
    )


def _amax_num_programs(device: torch.device) -> int:
    return _amax_num_programs_on(device.index if device.index is not None else torch.cuda.current_device())


def _check_amax_inputs(x: torch.Tensor, probs: torch.Tensor, row_mask: torch.Tensor) -> None:
    """The checks ``GLUWithProbs`` makes before the kernels, for the entry points that skip it."""
    if x.dim() != 2 or x.size(1) % 2 or x.stride(1) != 1:
        raise ValueError(
            f"x must be 2-D with an even, unit-stride last dim, got {tuple(x.shape)} {x.stride()}"
        )
    if probs.dtype != torch.float32 or probs.dim() != 1 or probs.numel() != x.size(0):
        raise ValueError(
            f"probs must be 1-D float32 with x's {x.size(0)} rows, got {probs.dtype} {tuple(probs.shape)}"
        )
    if (
        row_mask is None
        or not row_mask.is_cuda
        or row_mask.dtype != torch.int64
        or row_mask.dim() != 1
        or row_mask.numel() != x.size(0)
    ):
        raise ValueError("row_mask must be a 1-D int64 CUDA tensor with one entry per row of x")


def swiglu_fwd_with_probs(
    x: torch.Tensor,
    probs: torch.Tensor,
    row_mask: Optional[torch.Tensor] = None,
    clamp_limit: Optional[float] = None,
):
    num_tokens, double_hidden_size = x.size()

    probs = probs.unsqueeze(-1)

    out = torch.empty(num_tokens, double_hidden_size // 2, dtype=x.dtype, device=x.device)

    has_clamp = clamp_limit is not None

    if row_mask is None:
        grid = (num_tokens,)
        swiglu_fwd_kernel[grid](
            x,
            probs,
            out,
            num_tokens=num_tokens,
            stride_x_token=x.stride(0),
            stride_probs_token=probs.stride(0),
            stride_out_token=out.stride(0),
            clamp_limit=float(clamp_limit) if has_clamp else 0.0,
            LOAD_WIDTH=triton.next_power_of_2(double_hidden_size // 2),
            HAS_CLAMP=has_clamp,
        )
    else:
        assert row_mask.is_cuda, "row_mask must be a CUDA tensor"

        grid = (_with_mask_num_programs(x.device),)
        swiglu_with_mask_fwd_kernel[grid](
            x,
            probs,
            row_mask,
            out,
            num_tokens=num_tokens,
            stride_x_token=x.stride(0),
            stride_probs_token=probs.stride(0),
            stride_out_token=out.stride(0),
            clamp_limit=float(clamp_limit) if has_clamp else 0.0,
            HIDDEN_SIZE=double_hidden_size // 2,
            BLOCK_N=_with_mask_block_n(double_hidden_size // 2),
            HAS_CLAMP=has_clamp,
            num_warps=_WITH_MASK_NUM_WARPS,
        )

    return out


def swiglu_bwd_with_probs(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    probs: torch.Tensor,
    row_mask: Optional[torch.Tensor] = None,
    clamp_limit: Optional[float] = None,
):
    num_tokens, hidden_size = grad_out.size()

    grad_x = torch.empty_like(x)
    grad_probs = torch.empty_like(probs)

    has_clamp = clamp_limit is not None

    if row_mask is None:
        grid = (num_tokens,)
        swiglu_bwd_kernel[grid](
            grad_out,
            x,
            probs,
            grad_x,
            grad_probs,
            num_tokens=num_tokens,
            stride_grad_out_token=grad_out.stride(0),
            stride_x_token=x.stride(0),
            stride_probs_token=probs.stride(0),
            stride_grad_x_token=grad_x.stride(0),
            stride_grad_probs_token=grad_probs.stride(0),
            clamp_limit=float(clamp_limit) if has_clamp else 0.0,
            LOAD_WIDTH=triton.next_power_of_2(hidden_size),
            HAS_CLAMP=has_clamp,
        )
    else:
        assert row_mask.is_cuda, "row_mask must be a CUDA tensor"

        grid = (_with_mask_num_programs(x.device),)
        swiglu_with_mask_bwd_kernel[grid](
            grad_out,
            x,
            probs,
            row_mask,
            grad_x,
            grad_probs,
            num_tokens=num_tokens,
            stride_grad_out_token=grad_out.stride(0),
            stride_x_token=x.stride(0),
            stride_probs_token=probs.stride(0),
            stride_grad_x_token=grad_x.stride(0),
            stride_grad_probs_token=grad_probs.stride(0),
            clamp_limit=float(clamp_limit) if has_clamp else 0.0,
            HIDDEN_SIZE=hidden_size,
            BLOCK_N=_with_mask_block_n(hidden_size),
            HAS_CLAMP=has_clamp,
            num_warps=_WITH_MASK_NUM_WARPS,
        )

    return grad_x, grad_probs


def swiglu_fwd_with_probs_amax(
    x: torch.Tensor,
    probs: torch.Tensor,
    row_mask: torch.Tensor,
    clamp_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """:func:`swiglu_fwd_with_probs` with a row mask, which also returns the abs-max partials of its output.

    Returns ``(out, amax_partials)``: ``out`` is bitwise what :func:`swiglu_fwd_with_probs` returns for the rows
    ``row_mask`` keeps (the others are not written), and ``amax_partials`` is a float32 tensor of at most
    ``AMAX_PARTIALS_MAX`` non-negative values whose max is the abs-max of those rows of ``out``, after rounding to
    its dtype. Pass it as ``amax_partials`` to ``quantize_fp8_tensorwise_pad_impl`` to cast ``out`` to FP8
    without reading it again for its scale: a max is exact and order-independent, so when the mask keeps every
    row and the values are finite, the scale and the FP8 bytes are bitwise those of the cast that reads ``out``.
    Rows the mask skips are not written (as with :func:`swiglu_fwd_with_probs`) and not counted: with such rows
    the scale covers the written rows only, and a cast of the whole of ``out`` would also convert whatever the
    unwritten rows hold. Cast only the written rows, or keep every row (exact token counts).
    """
    _check_amax_inputs(x, probs, row_mask)
    num_tokens, double_hidden_size = x.size()
    hidden_size = double_hidden_size // 2

    probs = probs.unsqueeze(-1)
    out = torch.empty(num_tokens, hidden_size, dtype=x.dtype, device=x.device)
    grid = _amax_num_programs(x.device)
    amax = torch.empty(grid, dtype=torch.float32, device=x.device)
    swiglu_with_mask_fwd_kernel[(grid,)](
        x,
        probs,
        row_mask,
        out,
        num_tokens=num_tokens,
        stride_x_token=x.stride(0),
        stride_probs_token=probs.stride(0),
        stride_out_token=out.stride(0),
        clamp_limit=float(clamp_limit) if clamp_limit is not None else 0.0,
        HIDDEN_SIZE=hidden_size,
        BLOCK_N=min(_AMAX_FWD_BLOCK_N, triton.next_power_of_2(hidden_size)),
        HAS_CLAMP=clamp_limit is not None,
        STORE_AMAX=True,
        amax_ptr=amax,
        num_warps=_AMAX_FWD_NUM_WARPS,
    )
    return out, amax


def swiglu_bwd_with_probs_amax(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    probs: torch.Tensor,
    row_mask: torch.Tensor,
    clamp_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`swiglu_bwd_with_probs` with a row mask, which also returns the abs-max partials of the input gradient.

    Returns ``(grad_x, grad_probs, amax_partials)``. ``grad_probs`` and the rows of ``grad_x`` that ``row_mask``
    keeps are bitwise those of :func:`swiglu_bwd_with_probs` (the other rows of ``grad_x`` are not written), and
    ``amax_partials`` covers the kept rows, with the same caveats as :func:`swiglu_fwd_with_probs_amax`.
    """
    _check_amax_inputs(x, probs, row_mask)
    if grad_out.shape != (x.size(0), x.size(1) // 2) or grad_out.stride(1) != 1:
        raise ValueError(f"grad_out must be [{x.size(0)}, {x.size(1) // 2}] with a unit-stride last dim")
    num_tokens, hidden_size = grad_out.size()

    grad_x = torch.empty_like(x)
    grad_probs = torch.empty_like(probs)
    grid = _amax_num_programs(x.device)
    amax = torch.empty(grid, dtype=torch.float32, device=x.device)
    swiglu_with_mask_bwd_kernel[(grid,)](
        grad_out,
        x,
        probs,
        row_mask,
        grad_x,
        grad_probs,
        num_tokens=num_tokens,
        stride_grad_out_token=grad_out.stride(0),
        stride_x_token=x.stride(0),
        stride_probs_token=probs.stride(0),
        stride_grad_x_token=grad_x.stride(0),
        stride_grad_probs_token=grad_probs.stride(0),
        clamp_limit=float(clamp_limit) if clamp_limit is not None else 0.0,
        HIDDEN_SIZE=hidden_size,
        BLOCK_N=_with_mask_block_n(hidden_size),
        HAS_CLAMP=clamp_limit is not None,
        STORE_AMAX=True,
        amax_ptr=amax,
        num_warps=_WITH_MASK_NUM_WARPS,
    )
    return grad_x, grad_probs, amax
