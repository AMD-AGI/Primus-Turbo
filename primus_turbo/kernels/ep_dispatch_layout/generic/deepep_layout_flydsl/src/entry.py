###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``get_dispatch_layout(topk_idx, num_experts, num_ranks)``: the entry of the Cell, the checks of the contract in
front of ``get_dispatch_layout_flydsl`` of ``layout_kernel.py``."""

import torch

from .layout_kernel import get_dispatch_layout_flydsl

KERNEL = "ep_dispatch_layout/generic/deepep_layout_flydsl"
MAX_RANKS, MAX_EXPERTS = 8, 1024  # the claims of the manifest: what the tests cover


def get_dispatch_layout(topk_idx, num_experts, num_ranks):
    """``(num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank)``, enqueued on the current stream."""
    if not isinstance(topk_idx, torch.Tensor) or topk_idx.dim() != 2 or not topk_idx.is_cuda:
        raise ValueError(f"{KERNEL}: topk_idx is a 2-D torch tensor on a GPU")
    if topk_idx.dtype not in (torch.int64, torch.int32) or not topk_idx.is_contiguous():
        raise ValueError(f"{KERNEL}: topk_idx is a contiguous int64 or int32 tensor")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (num_experts, num_ranks)):
        raise ValueError(f"{KERNEL}: num_experts and num_ranks are integers")
    if not (1 <= num_ranks <= MAX_RANKS and 1 <= num_experts <= MAX_EXPERTS) or num_experts % num_ranks:
        raise ValueError(
            f"{KERNEL}: 1 <= num_ranks <= {MAX_RANKS}, 1 <= num_experts <= {MAX_EXPERTS} and num_experts a "
            f"multiple of num_ranks, not {num_ranks} and {num_experts}"
        )
    if topk_idx.size(1) < 1:
        raise ValueError(f"{KERNEL}: topk_idx has at least one column")
    with torch.cuda.device(topk_idx.device):
        return get_dispatch_layout_flydsl(topk_idx, num_ranks, num_experts)
