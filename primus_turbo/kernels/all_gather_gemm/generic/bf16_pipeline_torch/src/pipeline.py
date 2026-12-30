###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The pipelined all-gather + consumer of async TP: every rank's shard goes to every peer's symmetric bank in
``num_splits`` pieces with ``hipMemcpyAsync`` on the comm streams, each piece followed by a flag in the peer's signal
pad (``put_signal_rel_sys``); the consumer (the GEMM) of a piece waits for the flags of every peer
(``wait_signal_acq_sys``) on a gemm stream and reads the piece from the own bank, then its output rows are copied into
place on the copy stream. The own shard is consumed first, straight into its rows of the output.

Copied from primus_turbo/pytorch/kernels/async_tp/ag_gemm_impl.py of Primus-Turbo main cacd0a7a
(``pipelined_all_gather_copy_send``, ``get_symm_shard_buf_and_chunk``, ``_pipelined_multi_all_gather_and_consume``):
the device work, its order and its streams are unchanged but for one barrier over the group at the start of every
call (see ``pipelined_multi_all_gather_and_consume``), which main lacks, and the piece flags, which start at
``FLAGS_OFFSET`` of the signal pad to leave its first slots to that barrier. What main kept in process-wide caches
(the symmetric workspace of the group, the bank views of a shard shape, the split indices, the comm event) is held by
the Cell's context (``entry.Context``), and the ranks come from its group."""

from itertools import cycle
from typing import Callable, List

import torch

from .common_ops import put_signal_rel_sys, wait_signal_acq_sys
from .hip_runtime import hipMemcpyKindEnum

# The piece flags start here in the signal pad; below it are the int32 slots of SymmetricMemory.barrier (one per rank).
FLAGS_OFFSET = 256


def get_cpu_split_indices(ctx, num_splits: int):
    indices = ctx.split_indices.get(num_splits)
    if indices is None:
        indices = []
        for i in range(num_splits):
            tmp = []
            for r in range(ctx.num_ranks):
                if r == ctx.rank:
                    continue
                tmp.append(r * num_splits + i)
            indices.append(tmp)
        ctx.split_indices[num_splits] = indices
    return indices


def pipelined_all_gather_copy_send(
    dst_ptrs: list[list[int]],
    src_ptrs: list[list[int]],
    send_n_bytes: list[int],
    stream_generator,
    barrier_ptrs,
    rank,
    num_ranks,
    comm_kind_type,
    lib,
    comm_event,
):

    num_ag = len(send_n_bytes)

    def _skip_myrank(cur_rank):
        return cur_rank != rank

    for dst_rank in filter(_skip_myrank, range(num_ranks)):
        dst_offset = rank if rank < dst_rank else rank - 1
        ag_stream = next(stream_generator)

        for i in range(num_ag):
            lib.hipMemcpyAsync(
                dst_ptrs[dst_rank][i] + dst_offset * send_n_bytes[i],
                src_ptrs[i],
                send_n_bytes[i],
                comm_kind_type,
                ag_stream.cuda_stream,
            )

            dst_ptrs[dst_rank][i] += send_n_bytes[i] * (num_ranks - 1)

        with ag_stream:
            put_signal_rel_sys[(1,)](barrier_ptrs[dst_rank] + rank * 4)
        comm_event.record(ag_stream)
        barrier_ptrs[dst_rank] += num_ranks * 4

    class _CustomHandle:
        @staticmethod
        def wait():
            torch.cuda.current_stream().wait_event(comm_event)
            wait_signal_acq_sys[(1,)](rank, barrier_ptrs[rank], num_ranks)

    return _CustomHandle


def get_symm_shard_buf_and_chunk(ctx, shard_info, p2p_workspace_size_req: int, num_splits: int):
    key = (shard_info, p2p_workspace_size_req, num_splits)
    cached = ctx.shard_bufs.get(key)
    if cached is not None and not cached[0].is_destroyed:
        return cached

    signal_pad_size_req = FLAGS_OFFSET + num_splits * ctx.num_ranks * 4
    symm_mem = ctx.workspace(p2p_workspace_size_req, signal_pad_size_req)
    local_shard_buf_chunk = [[] for _ in range(num_splits)]
    shard_buf = [[] for _ in range(symm_mem.world_size)]
    offset = 0
    for shape, dtype in shard_info:
        if shape is None:
            continue

        buf_shape = [shape[0] * (symm_mem.world_size - 1)] + list(shape[1:])

        for rank in range(symm_mem.world_size):
            buf = symm_mem.get_buffer(rank, buf_shape, dtype, offset // dtype.itemsize)
            shard_buf[rank].append(buf)
            if rank == symm_mem.rank:
                for i, s in enumerate(buf.chunk(num_splits)):
                    local_shard_buf_chunk[i].append(s)

        offset += buf.nbytes

    result = (symm_mem, shard_buf, local_shard_buf_chunk)
    ctx.shard_bufs[key] = result
    return result


def pipelined_multi_all_gather_and_consume(
    ctx,
    shard: list[torch.Tensor],
    shard_consumer: Callable[[list[torch.Tensor], int], None],
    ag_out: list[torch.Tensor],
    mm_out: list[torch.Tensor],
    comm_stream_pool: List[torch.cuda.Stream],
    copy_stream_pool: List[torch.cuda.Stream],
    gemm_stream_pool: List[torch.cuda.Stream],
    ag_out_needed: bool = True,
    num_splits: int = 2,
    enable_sdma: bool = False,
    skip_copy_local_ag_out: bool = False,
) -> None:
    lib = ctx.lib
    comm_kind_type = (
        hipMemcpyKindEnum.hipMemcpyDeviceToDeviceNoCU
        if enable_sdma
        else hipMemcpyKindEnum.hipMemcpyDeviceToDevice
    )
    rank = ctx.rank
    num_ranks = ctx.num_ranks
    p2p_workspace_size_req = 0
    for t in shard:
        p2p_workspace_size_req += t.nbytes * (num_ranks - 1)

    shard_info = tuple(None if s is None else (s.shape, s.dtype) for s in shard)

    symm_mem, shard_buf, local_shard_buf_chunk = get_symm_shard_buf_and_chunk(
        ctx, shard_info, p2p_workspace_size_req, num_splits
    )
    shard_buf_ptrs = [[buf.data_ptr() for buf in bufs] for bufs in shard_buf]
    shard_stride = [s.nbytes // num_splits for s in shard]
    barrier_ptrs = [p + FLAGS_OFFSET for p in symm_mem.signal_pad_ptrs]
    cpu_indices = get_cpu_split_indices(ctx, num_splits)
    stream_pool = gemm_stream_pool + comm_stream_pool + copy_stream_pool
    gemm_stream_generator = cycle(gemm_stream_pool)
    comm_stream_generator = cycle(comm_stream_pool)
    copy_stream_generator = cycle(copy_stream_pool)

    shard_ptrs = [t.data_ptr() for t in shard]
    mm_out_info = [(o.data_ptr(), o.nbytes // num_splits // num_ranks) for o in mm_out]
    saved_tmp_mm_out = []
    ag_out_cp_info = [(ag_o.data_ptr(), ag_o.nbytes // num_splits // num_ranks) for ag_o in ag_out]

    current_stream = torch.cuda.current_stream()

    # Every rank enters the call before any copy of it lands in a peer's bank: main lets a rank that finished the
    # previous call copy into a peer's bank while that peer's GEMMs of the previous call still read it (wrong rows
    # when the ranks drift apart). The barrier is the symmetric memory's (its signal pad below FLAGS_OFFSET); after it
    # every peer has finished the previous call on its current stream, which waits for all of that call's work.
    symm_mem.barrier()

    for st in stream_pool:
        st.wait_stream(current_stream)

    # 2. firstly compute local A_shard
    fist_gemm_stream = next(gemm_stream_generator)
    with fist_gemm_stream:
        local_chunked_outputs = [o.chunk(num_ranks)[rank] for o in mm_out]
        shard_consumer(shard, out=local_chunked_outputs)

    # 3. pipelined ag gemm
    for step in range(num_splits):
        gemm_stream = next(gemm_stream_generator)
        copy_stream = next(copy_stream_generator)

        handle = pipelined_all_gather_copy_send(
            dst_ptrs=shard_buf_ptrs,
            src_ptrs=shard_ptrs,
            send_n_bytes=shard_stride,
            stream_generator=comm_stream_generator,
            barrier_ptrs=barrier_ptrs,
            rank=rank,
            num_ranks=num_ranks,
            comm_kind_type=comm_kind_type,
            lib=lib,
            comm_event=ctx.comm_event,
        )

        with gemm_stream:
            handle.wait()
            if ag_out_needed:
                copy_stream.wait_stream(gemm_stream)
                for j, (ag_ptr, ag_stride) in enumerate(ag_out_cp_info):
                    chunk_size = local_shard_buf_chunk[step][j].nbytes // (num_ranks - 1)
                    ptr = local_shard_buf_chunk[step][j].data_ptr()

                    for i, idx in enumerate(cpu_indices[step]):
                        dst_ptr = ag_ptr + idx * ag_stride
                        src_ptr = ptr + i * chunk_size

                        lib.hipMemcpyAsync(
                            dst_ptr,
                            src_ptr,
                            chunk_size,
                            hipMemcpyKindEnum.hipMemcpyDeviceToDevice,
                            copy_stream.cuda_stream,
                        )

            tmp_outputs = shard_consumer(local_shard_buf_chunk[step])
            saved_tmp_mm_out.append(tmp_outputs)
            for (o_ptr, o_stride), t_o in zip(mm_out_info, tmp_outputs):
                chunk_out_stride = t_o.nbytes // (num_ranks - 1)

                copy_stream.wait_stream(gemm_stream)
                for i, idx in enumerate(cpu_indices[step]):
                    dst_ptr = o_ptr + idx * o_stride
                    src_ptr = t_o.data_ptr() + i * chunk_out_stride
                    lib.hipMemcpyAsync(
                        dst_ptr,
                        src_ptr,
                        chunk_out_stride,
                        hipMemcpyKindEnum.hipMemcpyDeviceToDevice,
                        copy_stream.cuda_stream,
                    )

        barrier_ptrs[rank] += num_ranks * 4
        for i in range(len(shard_stride)):
            shard_ptrs[i] += shard_stride[i]

        if ag_out_needed and not skip_copy_local_ag_out:
            for j, ((ag_ptr, ag_stride), s) in enumerate(zip(ag_out_cp_info, shard)):
                for i in range(num_splits):
                    idx = rank * num_splits + i
                    dst_ptr = ag_ptr + ag_stride * idx
                    src_ptr = s.data_ptr() + i * shard_stride[j]
                    lib.hipMemcpyAsync(
                        dst_ptr,
                        src_ptr,
                        shard_stride[j],
                        hipMemcpyKindEnum.hipMemcpyDeviceToDevice,
                        copy_stream.cuda_stream,
                    )

    for st in stream_pool:
        torch.cuda.current_stream().wait_stream(st)
