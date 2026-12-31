###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The pipelined GEMM + reduce-scatter of async TP: ``num_splits`` row chunks; chunk ``c`` takes rows
``[r * m + c * m / num_splits, ...)`` of every rank ``r``'s block of ``a`` (``index_select``), ``torch.mm`` computes
their partial products on a gemm stream, and the comm streams copy each rank's piece with ``hipMemcpyAsync`` into
that rank's slot of the symmetric scatter buffer (slot = the source rank). A barrier over the group, then the reduce
kernel sums the R slots of this rank's rows (``kernel_consumer_reduce_async_tp``).

Copied from primus_turbo/pytorch/kernels/async_tp/gemm_rs_impl.py of Primus-Turbo main cacd0a7a
(``ring_reduce_after_scatter``, ``_pipeline_matmul_scatter_out_impl``): the device work, its order and its streams
are unchanged but for the stream of the reduce, which is the caller's current stream (main ran it on the last stream
of the loop over the stream pool, the last gemm stream, which the current stream does not wait for when that is not
the current stream). What main kept in process-wide caches (the group's symmetric workspace, the local output
buffers, the events, the row indices) is held by the Cell's context."""

from typing import List

import torch
import triton

from .hip_runtime import hipMemcpyKindEnum
from .reduce_kernel import kernel_consumer_reduce_async_tp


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


def get_local_mm_out_bufs(ctx, M, N, num_splits, dtype, device):
    key = (M, N, num_splits, str(dtype), str(device))
    if key not in ctx.local_bufs:
        ctx.local_bufs[key] = [
            torch.empty((M // num_splits, N), dtype=dtype, device=device) for _ in range(num_splits)
        ]
    return ctx.local_bufs[key]


def get_events(ctx, num_splits):
    if num_splits not in ctx.events:
        ctx.events[num_splits] = [torch.cuda.Event() for _ in range(num_splits)]
    return ctx.events[num_splits]


def extract_indices(ctx, chunk_idx, num_ranks, m_per_rank, m_per_chunk):
    key = (chunk_idx, num_ranks, m_per_rank, m_per_chunk)
    if key not in ctx.row_indices:
        start_indices = torch.arange(num_ranks, device=torch.cuda.current_device()) * m_per_rank
        offset = m_per_chunk * chunk_idx + torch.arange(m_per_chunk, device=torch.cuda.current_device())
        row_indices = start_indices[:, None] + offset[None, :]
        ctx.row_indices[key] = row_indices.flatten()
    return ctx.row_indices[key]


def pipeline_matmul_scatter_out(
    ctx,
    mm_out_op: torch._ops.OpOverload,
    input: torch.Tensor,
    weight: torch.Tensor,
    reduce_op: str,
    num_splits: int,
    enable_sdma: bool,
    gemm_stream_pool: List[torch.cuda.Stream],
    comm_stream_pool: List[torch.cuda.Stream],
    rs_output: torch.Tensor,
    out_dtype: torch.dtype,
):
    M = input.shape[0]
    N = weight.shape[1]

    rank = ctx.rank
    num_ranks = ctx.num_ranks
    lib = ctx.lib
    if enable_sdma:
        hip_memcpy_kind = hipMemcpyKindEnum.hipMemcpyDeviceToDeviceNoCU
    else:
        hip_memcpy_kind = hipMemcpyKindEnum.hipMemcpyDeviceToDevice

    p2p_workspace_size_req = M * N * input.element_size()
    symm_mem = ctx.workspace(p2p_workspace_size_req)
    scatter_bufs = [symm_mem.get_buffer(i, [M, N], out_dtype) for i in range(num_ranks)]

    m_per_rank = M // num_ranks
    m_per_chunk = m_per_rank // num_splits
    local_tensor_buffers = get_local_mm_out_bufs(ctx, M, N, num_splits, out_dtype, input.device)

    gemm_events = get_events(ctx, num_splits)
    current_stream = torch.cuda.current_stream()
    stream_pool = comm_stream_pool + gemm_stream_pool
    symm_mem.barrier()

    for stream in stream_pool:
        stream.wait_stream(current_stream)

    for chunk_idx in range(num_splits):
        gemm_stream = gemm_stream_pool[chunk_idx % len(gemm_stream_pool)]
        with gemm_stream:
            row_indices = extract_indices(ctx, chunk_idx, num_ranks, m_per_rank, m_per_chunk)
            chunk_input = input.index_select(0, row_indices)
            mm_out_op(chunk_input, weight, out=local_tensor_buffers[chunk_idx])
            gemm_events[chunk_idx].record(gemm_stream)

        rank_orders = [(i + chunk_idx) % num_ranks for i in range(num_ranks)]
        for idx, remote_rank in enumerate(rank_orders):
            comm_stream = comm_stream_pool[idx % len(comm_stream_pool)]
            comm_stream.wait_event(gemm_events[chunk_idx])

            data_elem_size = local_tensor_buffers[chunk_idx].element_size()

            M_dst_start_pos = rank * m_per_rank + chunk_idx * m_per_chunk
            M_src_start_pos = remote_rank * m_per_chunk

            src_ptr = local_tensor_buffers[chunk_idx].data_ptr() + M_src_start_pos * N * data_elem_size
            dst_ptr = scatter_bufs[remote_rank].data_ptr() + M_dst_start_pos * N * data_elem_size

            nbytes = m_per_chunk * N * data_elem_size
            lib.hipMemcpyAsync(
                dst_ptr,
                src_ptr,
                nbytes,
                hip_memcpy_kind,
                comm_stream.cuda_stream,
            )

    for stream in stream_pool:
        current_stream.wait_stream(stream)
    symm_mem.barrier()

    scatter_out = scatter_bufs[rank][:M]

    rs_output = ring_reduce_after_scatter(
        rank,
        num_ranks,
        reduce_op,
        scatter_out,  # [M, N]
        rs_output,
        current_stream,
    )

    return rs_output
