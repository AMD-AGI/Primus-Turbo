###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tiled GEMM + reduce-scatter of async TP ("tile"): one Triton GEMM (``kernel_gemm_rs_producer_fuse_scatter``)
computes ``a @ b.T`` and stores every output tile straight into the slot of this rank in the symmetric scatter buffer
of the rank that owns its rows, in an order that starts with the next rank's rows; a barrier over the group; then the
reduce kernel sums the R slots of this rank's rows (``kernel_consumer_reduce_async_tp``).

Copied from primus_turbo/pytorch/kernels/async_tp/gemm_rs_impl.py of Primus-Turbo main cacd0a7a
(``matmul_fuse_scatter``, ``ring_reduce_after_scatter``, ``_tiled_fused_matmul_scatter_out_impl``), unchanged but
for what main kept in process-wide caches (the group's symmetric workspace, the device table of the scatter buffers),
which the Cell's context holds, and the copy of the whole scatter buffer into ``output``, which the Cell does not
offer."""

import torch
import triton

from .gemm_rs_kernel import kernel_gemm_rs_producer_fuse_scatter
from .reduce_kernel import kernel_consumer_reduce_async_tp


def matmul_fuse_scatter(a, b, scatter_bufs_ptr, rank, num_ranks, transpose_weight):
    # Check constraints.
    if transpose_weight:
        assert a.shape[1] == b.shape[0], "Incompatible dimensions"
        K, N = b.shape
        stride_bk, stride_bn = b.stride(0), b.stride(1)
    else:
        assert a.shape[1] == b.shape[1], "Incompatible dimensions"
        N, K = b.shape
        stride_bk, stride_bn = b.stride(1), b.stride(0)
    assert a.is_contiguous(), "Matrix A must be contiguous"
    M, K = a.shape

    alignment = 256
    assert M % alignment == 0 and N % alignment == 0 and K % alignment == 0

    # Allocates output.
    def grid(META):
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)

    compiled = kernel_gemm_rs_producer_fuse_scatter[grid](
        a,
        b,
        scatter_bufs_ptr,  #
        rank,
        num_ranks,
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        stride_bk,
        stride_bn,  #
        N,
        1,  #
    )
    return compiled


def ring_reduce_after_scatter(
    rank,
    num_ranks,
    reduce_op,
    scatter_out,  # [M, N]
    output,
    stream,
):
    M, N = scatter_out.shape
    M_per_rank = M // num_ranks
    if output is None:
        output = torch.empty((M_per_rank, N), dtype=scatter_out.dtype, device=scatter_out.device)

    REDUCE_AVG = True if reduce_op == "avg" else False

    def grid(META):
        return (triton.cdiv(M_per_rank * N, META["BLOCK_SIZE"]),)

    with torch.cuda.stream(stream):
        kernel_consumer_reduce_async_tp[grid](
            scatter_out,
            output,
            M_per_rank,
            N,
            rank=rank,
            num_ranks=num_ranks,
            REDUCE_AVG=REDUCE_AVG,
            BLOCK_SIZE=2048,
            num_warps=2,
        )

    return output


def get_scatter_buf_ptrs(ctx, scatter_bufs_ptr_cpu):
    if scatter_bufs_ptr_cpu not in ctx.buf_ptrs:
        ctx.buf_ptrs[scatter_bufs_ptr_cpu] = torch.tensor(
            list(scatter_bufs_ptr_cpu),
            device=torch.cuda.current_device(),
            requires_grad=False,
        )
    return ctx.buf_ptrs[scatter_bufs_ptr_cpu]


def tiled_fused_matmul_scatter_out(
    ctx,
    input: torch.Tensor,
    weight: torch.Tensor,
    reduce_op: str,
    *,
    rs_output: torch.Tensor,
    out_dtype: torch.dtype,
    stream: torch.cuda.Stream,
):

    M = input.shape[0]
    N = weight.shape[0]

    rank = ctx.rank
    num_ranks = ctx.num_ranks

    p2p_workspace_size_req = M * N * input.element_size()
    symm_mem = ctx.workspace(p2p_workspace_size_req)
    scatter_bufs = [symm_mem.get_buffer(i, [M, N], out_dtype) for i in range(num_ranks)]
    scatter_bufs_ptr = get_scatter_buf_ptrs(ctx, tuple(t.data_ptr() for t in scatter_bufs))

    symm_mem.barrier()
    matmul_fuse_scatter(input, weight, scatter_bufs_ptr, rank, num_ranks, transpose_weight=False)
    symm_mem.barrier()

    scatter_out = scatter_bufs[rank][:M]

    rs_output = ring_reduce_after_scatter(
        rank,
        num_ranks,
        reduce_op,
        scatter_out,  # [M, N]
        rs_output,
        stream,
    )

    return rs_output
