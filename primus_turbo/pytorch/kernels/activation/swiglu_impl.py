###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
from typing import Optional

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
            num_warps=_WITH_MASK_NUM_WARPS,
        )

    return grad_x, grad_probs
