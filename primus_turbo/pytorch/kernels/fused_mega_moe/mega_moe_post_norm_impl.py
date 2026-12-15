###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The post-expert norm's backward over the Mega MoE pool rows (Triton)."""

import torch
import triton

from primus_turbo.triton.moe.mega_post_expert_norm_kernel import mega_post_norm_bwd_kernel

# backward launch: rows per tile capped so a tile stays near 4096 elements, programs per CU for the dw partials
_BWD_TILE_ELEMS = 4096
_MAX_BWD_ROWS = 4
_BWD_PROGRAMS_PER_CU = 4


def norm_launch(hidden: int):
    block = triton.next_power_of_2(hidden)
    return block, max(1, min(_MAX_BWD_ROWS, _BWD_TILE_ELEMS // block)), max(1, min(16, block // 256))


def post_norm_backward_rows(
    token_buffer, l2, rstd, dispatch_weights, norm_weight, handle, need_norm_weight_grad
):
    """The post norm's backward over the pool rows (Triton, any arch): ``token_buffer`` holds the dispatched dy
    in receive order (``handle.pool_row_to_recv_token`` maps pool rows to it). Returns ``(dl2, grad_gate,
    d_norm_weight)``: the L2 output's gradient in pool order (padding rows 0), the routing-weight gradient per
    pool row (f32) and the norm weight's gradient (None without ``need_norm_weight_grad``)."""
    rows, hidden = l2.shape
    num_recv = token_buffer.shape[0]
    dl2 = torch.empty_like(l2)
    grad_gate = torch.empty(rows, dtype=torch.float32, device=l2.device)
    n_prog = max(
        1, min(rows, _BWD_PROGRAMS_PER_CU * torch.cuda.get_device_properties(l2.device).multi_processor_count)
    )
    dwp = None
    if need_norm_weight_grad:
        dwp = (torch.empty if rows else torch.zeros)((n_prog, hidden), dtype=torch.float32, device=l2.device)
    if rows:
        block, block_t, warps = norm_launch(hidden)
        mega_post_norm_bwd_kernel[(n_prog,)](
            l2,
            norm_weight.contiguous(),
            dispatch_weights,
            handle.pool_row_to_recv_token,
            token_buffer,
            rstd,
            dl2,
            grad_gate,
            dwp if need_norm_weight_grad else rstd,
            rows,
            num_recv,
            hidden,
            triton.cdiv(triton.cdiv(rows, block_t), n_prog),
            l2.stride(0),
            token_buffer.stride(0),
            dl2.stride(0),
            BLOCK_T=block_t,
            BLOCK_H=block,
            HAS_DW=need_norm_weight_grad,
            num_warps=warps,
        )
    d_norm_weight = dwp.sum(0).to(norm_weight.dtype) if need_norm_weight_grad else None
    return dl2, grad_gate, d_norm_weight
