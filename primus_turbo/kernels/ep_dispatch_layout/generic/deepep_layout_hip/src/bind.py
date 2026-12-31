###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: ``fn(topk_idx, num_experts, num_ranks)``, the PyTorch entry of the DeepEP dispatch layout,
for ``deepep_dispatch_layout`` of ``entry.cu``::

    int32_t deepep_dispatch_layout(const void *topk_idx, int32_t topk_idx_bytes, int32_t *num_tokens_per_rank,
                                   int32_t *num_tokens_per_expert, bool *is_token_in_rank, int64_t num_tokens,
                                   int64_t num_topk, int64_t num_ranks, int64_t num_experts, void *stream,
                                   char *error, int64_t error_size);

``fn`` returns ``(num_tokens_per_rank [num_ranks] int32, num_tokens_per_expert [num_experts] int32,
is_token_in_rank [num_tokens, num_ranks] bool)``, allocated by torch on the current stream of the device of
``topk_idx``, where the kernels are enqueued and not synchronized. ``ValueError`` (nothing enqueued) for a call outside
the contract of the manifest, ``RuntimeError`` for a failure at run time.
"""

import ctypes

import torch

KERNEL = "ep_dispatch_layout/generic/deepep_layout_hip"
INDEX_BYTES = {torch.int64: 8, torch.int32: 4}
BAD_ARGUMENT, OUT_OF_CONTRACT = 1, 2
ERROR_SIZE = 512
MAX_RANKS, MAX_EXPERTS = 8, 1024  # the claims of the manifest: what the tests cover


def bind(function, name):
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p, ctypes.c_int32] + [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 4
    function.argtypes += [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]

    def get_dispatch_layout(topk_idx, num_experts, num_ranks):
        if not isinstance(topk_idx, torch.Tensor) or topk_idx.dim() != 2 or not topk_idx.is_cuda:
            raise ValueError(f"{KERNEL}: topk_idx is a 2-D torch tensor on a GPU")
        if topk_idx.dtype not in INDEX_BYTES or not topk_idx.is_contiguous():
            raise ValueError(f"{KERNEL}: topk_idx is a contiguous int64 or int32 tensor")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (num_experts, num_ranks)):
            raise ValueError(f"{KERNEL}: num_experts and num_ranks are integers")
        if not (1 <= num_ranks <= MAX_RANKS and 1 <= num_experts <= MAX_EXPERTS) or num_experts % num_ranks:
            raise ValueError(
                f"{KERNEL}: 1 <= num_ranks <= {MAX_RANKS}, 1 <= num_experts <= {MAX_EXPERTS} and num_experts a "
                f"multiple of num_ranks, not {num_ranks} and {num_experts}"
            )
        num_tokens, num_topk = topk_idx.shape
        if num_topk < 1:
            raise ValueError(f"{KERNEL}: topk_idx has at least one column")
        device = topk_idx.device
        num_tokens_per_rank = torch.empty(num_ranks, dtype=torch.int32, device=device)
        num_tokens_per_expert = torch.empty(num_experts, dtype=torch.int32, device=device)
        is_token_in_rank = torch.empty((num_tokens, num_ranks), dtype=torch.bool, device=device)
        error = ctypes.create_string_buffer(ERROR_SIZE)
        with torch.cuda.device(device):
            status = function(
                topk_idx.data_ptr(),
                INDEX_BYTES[topk_idx.dtype],
                num_tokens_per_rank.data_ptr(),
                num_tokens_per_expert.data_ptr(),
                is_token_in_rank.data_ptr(),
                num_tokens,
                num_topk,
                num_ranks,
                num_experts,
                torch.cuda.current_stream(device).cuda_stream,
                error,
                ERROR_SIZE,
            )
        if status:
            message = f"{KERNEL}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status in (BAD_ARGUMENT, OUT_OF_CONTRACT) else RuntimeError(message)
        return num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank

    get_dispatch_layout.__name__ = "get_dispatch_layout"
    return get_dispatch_layout
