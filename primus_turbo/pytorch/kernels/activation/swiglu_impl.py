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
def _amax_num_programs(device: torch.device) -> int:
    return min(
        AMAX_PARTIALS_MAX,
        torch.cuda.get_device_properties(device).multi_processor_count * _AMAX_PROGRAMS_PER_CU,
    )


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
            amax_ptr=None,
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
        assert row_mask.is_cuda, "tokens_per_expert must be a CUDA tensor"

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
            amax_ptr=None,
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
    row, the scale and the FP8 bytes are bitwise those of the cast that reads ``out``. Rows the mask skips are
    not written (as with :func:`swiglu_fwd_with_probs`) and not counted, so with such rows the scale covers the
    written rows only, where a cast that reads ``out`` would also read whatever those rows hold.
    """
    num_tokens, double_hidden_size = x.size()
    hidden_size = double_hidden_size // 2
    assert row_mask is not None and row_mask.is_cuda, "row_mask must be a CUDA tensor"

    probs = probs.unsqueeze(-1)
    out = torch.empty(num_tokens, hidden_size, dtype=x.dtype, device=x.device)
    grid = _amax_num_programs(x.device)
    amax = torch.empty(grid, dtype=torch.float32, device=x.device)
    swiglu_with_mask_fwd_kernel[(grid,)](
        x,
        probs,
        row_mask,
        out,
        amax,
        num_tokens=num_tokens,
        stride_x_token=x.stride(0),
        stride_probs_token=probs.stride(0),
        stride_out_token=out.stride(0),
        clamp_limit=float(clamp_limit) if clamp_limit is not None else 0.0,
        HIDDEN_SIZE=hidden_size,
        BLOCK_N=min(_AMAX_FWD_BLOCK_N, triton.next_power_of_2(hidden_size)),
        HAS_CLAMP=clamp_limit is not None,
        STORE_AMAX=True,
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

    Returns ``(grad_x, grad_probs, amax_partials)``; ``grad_x`` and ``grad_probs`` are bitwise those of
    :func:`swiglu_bwd_with_probs`, and ``amax_partials`` covers ``grad_x``'s rows that ``row_mask`` keeps, as in
    :func:`swiglu_fwd_with_probs_amax`.
    """
    num_tokens, hidden_size = grad_out.size()
    assert row_mask is not None and row_mask.is_cuda, "row_mask must be a CUDA tensor"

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
        amax,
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
        num_warps=_WITH_MASK_NUM_WARPS,
    )
    return grad_x, grad_probs, amax
