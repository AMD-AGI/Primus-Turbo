###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The operand format of this Cell: FP8 with one scale per (batch entry, head, block of 64 rows), as main's
``flash_attn_fp8_func`` quantizes q, k and v (``block_scaling_node`` of primus_turbo/pytorch/ops/attention/
attention_utils.py, cacd0a7a). The operator quantizes; this copy defines the format for the Cell's tests, benchmark and
callers. Torch only: no kernel of the Cell."""

import torch

from .attention_kernel import FIXED_BLOCK_M
from .launch import get_f8_fwd_dtype


def block_scaling_node(tensor, use_fp8, BLOCK_M=FIXED_BLOCK_M, float8_dtype=None):
    """
    Used to scale tensor in per-block mode

    Inputs:
        tensor(Tensor): bf16 tensor
        BLOCK_M(int): triton block size
        float8_dtype(Tensor.dtype): float8_dtype

    Output:
        fp8tensor(Tensor): tensor after blockwise quant
        unscale_tensor(Tensor): tensor for unscale quanted tensor from fp8 to bf16
    """
    if float8_dtype is None:
        float8_dtype = get_f8_fwd_dtype(tensor.device)
    if use_fp8:
        tensor = tensor.permute(0, 2, 1, 3)  # [B, H, L, D]
        B, H, L, D = tensor.shape
        tensor = tensor.reshape(B, H, L // BLOCK_M, BLOCK_M, D).reshape(B, H, L // BLOCK_M, BLOCK_M * D)
        MAX_E4M3 = torch.finfo(float8_dtype).max
        tensor_max = tensor.abs().max(dim=-1)[0]
        tensor_max = torch.where(tensor_max == 0, MAX_E4M3, tensor_max)
        scale = MAX_E4M3 / tensor_max
        tensor = tensor * scale.reshape(scale.shape + (1,))
        tensor = tensor.clamp(-MAX_E4M3, MAX_E4M3)
        tensor = tensor.to(float8_dtype)
        tensor = tensor.reshape(B, H, L, D).permute(0, 2, 1, 3).contiguous()
        # [B, L, H, D]
        return tensor, 1.0 / scale.to(torch.float32).contiguous()
    else:
        scale = torch.tensor([1.0], device=tensor.device)
        return tensor, scale


def quantize_blockwise(tensor):
    """``(fp8 [b, s, h, d] contiguous, descale float32 [b, h, s / 64])`` of a [b, s, h, d] tensor, s a multiple of 64."""
    return block_scaling_node(tensor, True)
