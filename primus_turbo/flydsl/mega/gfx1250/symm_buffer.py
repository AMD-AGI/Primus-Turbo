###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

import ctypes
import functools
import hashlib
import inspect
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
import torch.distributed as dist
from flydsl.expr.numeric import Int64
from flydsl.expr.typing import AddressSpace, Pointer, PointerType, address_space_from_attr


def align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


NUM_MAX_RANKS = 72
BLOCK_M = 256  # pool-block granularity + pool alignment

# default dispatched-token dtype; override via ``token_dtype`` to target fp8, etc.
TOKEN_DTYPE = torch.bfloat16
# A launch's epoch (flag-bank parity + that bank's expected values), copied by its bump kernel into one 128-byte
# slot per workgroup (block index modulo EPOCH_SLOTS). Every wave reads it at device scope, and device-scope reads
# of one shared word are served one at a time: ~0.25 ms for the ~2048 waves of a comm launch.
EPOCH_SLOTS = 1024
EPOCH_SLOT_WORDS = 16  # i64 words: 128 bytes, two slots per 256-byte line (``GATHER_LINE_BYTES``)
TOKEN_ALIGNMENT = 128  # get_token_alignment_for_mega_moe


def get_num_max_pool_tokens(
    num_ranks: int, num_max_tokens_per_rank: int, num_topk: int, num_experts_per_rank: int
) -> int:
    """Worst-case shared expert pool capacity + per-expert BLOCK_M padding (256-aligned)."""
    num_max_recv_tokens = num_ranks * num_max_tokens_per_rank
    num_max_experts_per_token = min(num_topk, num_experts_per_rank)
    return align(
        num_max_recv_tokens * num_max_experts_per_token + num_experts_per_rank * (BLOCK_M - 1),
        BLOCK_M,
    )


class SymBuffer:
    """Pure addressing handle (base + peer deltas + ``map``); one i64 table (base at [NUM_MAX_RANKS]) so it loop-carries through kernel control flow."""

    def __init__(self, container: List[int], rank_idx: int, device: Optional[torch.device] = None) -> None:
        self.rank_idx = rank_idx
        self.num_ranks = len(container)
        size = len(container)
        self.base = container[rank_idx]
        # _offsets[i] = peer_base - base (zero-padded to NUM_MAX_RANKS); private -- reach peers via map()
        self._offsets = [container[i] - self.base if i < size else 0 for i in range(NUM_MAX_RANKS)]
        self._device = device
        self._offsets_tensor = None  # lazy device-side table for kernel launches

    def _offsets_device_ptr(self) -> int:
        # build the i64 table once (deltas + base packed at [NUM_MAX_RANKS]); keep it alive on self
        if self._offsets_tensor is None:
            self._offsets_tensor = torch.tensor(
                self._offsets + [self.base],
                dtype=torch.int64,
                device=self._device if self._device is not None else "cuda",
            )
        return self._offsets_tensor.data_ptr()

    # -------- JitArgument protocol (host side) --------
    def __get_ir_types__(self) -> list:
        i64 = Int64.ir_type
        space = address_space_from_attr(AddressSpace.Global)
        return [PointerType.get(i64, space, 8)]

    def __cache_signature__(self) -> tuple:
        # dims ride each kernel's constexpr, not the handle. The region offsets do not: they come from
        # Workspace, and FlyDSL's disk-cache key hashes the helper functions a kernel calls but not the
        # classes, so without the layout here a layout change replays binaries that address the old
        # regions -- a grid_sync counter clobbered by a stale prologue, then a hang. It hashes those
        # helpers only from the launcher's own directory, so the gfx1250/bf16 launchers would replay
        # binaries built from an old ep_intranode.py too.
        return (type(self), self.num_ranks, _workspace_layout_hash(), _ep_intranode_hash())

    def __c_abi_spec__(self) -> list:
        def fill_offsets(a, s):
            s.value = a._offsets_device_ptr()

        return [(ctypes.c_void_p, fill_offsets)]

    # -------- DslType protocol (device side) --------
    @classmethod
    def __construct_from_ir_values__(
        cls, values: list, exemplar: Optional["SymBuffer"] = None
    ) -> "SymBuffer":
        obj = cls.__new__(cls)  # skip host __init__; rebuild from block args
        obj._offsets = Pointer(values[0])  # i64* table (deltas + base at [NUM_MAX_RANKS])
        obj.base = None  # device: read from the table via get_base_ptr()
        obj.num_ranks = exemplar.num_ranks if exemplar is not None else None
        obj.rank_idx = exemplar.rank_idx if exemplar is not None else None
        obj._device = None
        obj._offsets_tensor = None
        return obj

    def __extract_to_ir_values__(self) -> list:
        return [self._offsets]

    # -------- get_base_ptr / map (python int on host, device ops in a kernel) --------
    def get_base_ptr(self):
        if isinstance(self._offsets, list):  # host
            return self.base
        # device: base is packed at the end of the table
        return self._offsets[NUM_MAX_RANKS]

    def map(self, ptr, dst_rank_idx):
        if self.num_ranks == 1:
            return ptr
        # host: python int add; device: Pointer load (i64) + ptr
        return self._offsets[dst_rank_idx] + ptr


class Workspace:
    """Heap layout owner: 32B barrier header, then each kernel region; ``get_*_ptr`` walk the offsets."""

    NUM_BARRIER_SIGNAL_BYTES = 32
    NUM_MAX_GRID_SYNC_COUNTERS = 4

    def __init__(
        self,
        base,
        num_ranks: int,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int = 0,
        token_dtype: torch.dtype = TOKEN_DTYPE,
    ) -> None:
        self.base = base
        self.num_ranks = num_ranks
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.num_experts_per_rank = num_experts // num_ranks
        self.num_max_pool_tokens = get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, self.num_experts_per_rank
        )
        self.hidden = hidden
        self.token_dtype = token_dtype
        self.num_max_pool_blocks = self.num_max_pool_tokens // BLOCK_M
        # BLOCK_M sentinel rows past the pool let a gather prefetch read past the last real row
        self.num_pool_row_to_recv_token_entries = self.num_max_pool_tokens + BLOCK_M
        self.num_max_routes = num_max_tokens_per_rank * num_topk
        self.num_max_recv_tokens = num_ranks * num_max_tokens_per_rank
        assert self.num_max_recv_tokens * num_topk < 2**31, "recv_token_idx * num_topk must fit in i32"

    # each region base = previous + its size, 256B-aligned (gfx950 cross-XCD flag coherence)
    def get_dispatch_token_buffer_ptr(self):
        return self.base + align(self.NUM_BARRIER_SIGNAL_BYTES, BLOCK_M)

    def get_combine_token_buffer_ptr(self):
        buffer_bytes = align(self.num_max_recv_tokens * self.hidden * self.token_dtype.itemsize, BLOCK_M)
        return self.get_dispatch_token_buffer_ptr() + buffer_bytes

    def get_dispatch_flag_ptr(self):
        combine_token_buffer_bytes = align(
            self.num_max_routes * self.hidden * self.token_dtype.itemsize, BLOCK_M
        )
        return self.get_combine_token_buffer_ptr() + combine_token_buffer_bytes

    def get_combine_flag_ptr(self):
        return self.get_dispatch_flag_ptr() + align(2 * self.num_max_pool_blocks * 8, BLOCK_M)

    def get_reduce_flag_ptr(self):
        return self.get_combine_flag_ptr() + align(2 * self.num_max_pool_blocks * 8, BLOCK_M)

    def get_expert_count_buffer_ptr(self):
        return self.get_reduce_flag_ptr() + align(2 * self.num_max_routes * 8, BLOCK_M)

    def get_pool_row_to_recv_token_ptr(self):
        return self.get_expert_count_buffer_ptr() + align(self.num_ranks * 2 * self.num_experts * 4, BLOCK_M)

    def get_pool_row_to_route_ptr(self):
        return self.get_pool_row_to_recv_token_ptr() + align(
            self.num_pool_row_to_recv_token_entries * 4, BLOCK_M
        )

    def get_recv_token_to_pool_rows_ptr(self):
        return self.get_pool_row_to_route_ptr() + align(self.num_max_pool_tokens * 4, BLOCK_M)

    def get_weight_recv_buf_ptr(self):
        return self.get_recv_token_to_pool_rows_ptr() + align(
            self.num_max_recv_tokens * self.num_topk * 4, BLOCK_M
        )

    def get_combine_gate_ptr(self):
        return self.get_weight_recv_buf_ptr() + align(self.num_max_pool_tokens * 4, BLOCK_M)

    def get_end_ptr(self):
        # past the last region; on a base-0 Workspace this offset is the total heap size
        return self.get_combine_gate_ptr() + align(self.num_max_tokens_per_rank * self.num_topk * 4, BLOCK_M)

    # Barrier: [0..15] 4 grid sync counters, [16..19] XGMI counter, [20..27] 2 signals

    def get_grid_sync_count_ptr(self, index: int = 0):
        assert index < self.NUM_MAX_GRID_SYNC_COUNTERS, "Grid sync index out of bounds"
        return self.base + index * 4

    def get_xgmi_barrier_counter_ptr(self):
        return self.base + self.NUM_MAX_GRID_SYNC_COUNTERS * 4

    def get_xgmi_barrier_signal_ptr(self, phase):
        return self.base + (self.NUM_MAX_GRID_SYNC_COUNTERS + 1) * 4 + phase * 4


@functools.lru_cache(maxsize=1)
def _workspace_layout_hash() -> str:
    return hashlib.sha256(inspect.getsource(Workspace).encode()).hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def _ep_intranode_hash() -> str:
    # read by path: ep_intranode imports this module
    return hashlib.sha256(Path(__file__).with_name("ep_intranode.py").read_bytes()).hexdigest()[:16]


def get_symm_buffer_size_for_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    token_dtype: torch.dtype = TOKEN_DTYPE,
) -> Tuple[int, Callable[["torch.Tensor"], Tuple[torch.Tensor, ...]]]:
    """Return ``(num_bytes, slice_input_buffers)``: the one owner of heap sizing + host slicing (offsets from Workspace)."""

    # end offset on a base-0 Workspace == total heap size
    num_bytes = Workspace(
        0,
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        token_dtype,
    ).get_end_ptr()

    def slice_input_buffers(buffer: "torch.Tensor") -> Tuple[torch.Tensor, ...]:
        # lazy: top-level import would cycle (pytorch.core -> pytorch -> flydsl.mega)
        from primus_turbo.pytorch.core.symm_mem import _tensor_from_device_ptr

        workspace = Workspace(
            buffer.data_ptr(),
            num_ranks,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            token_dtype,
        )
        dev = buffer.device.index
        npt = workspace.num_max_pool_tokens
        num_max_recv_tokens = workspace.num_max_recv_tokens
        return (
            _tensor_from_device_ptr(
                int(workspace.get_dispatch_token_buffer_ptr()),
                (num_max_recv_tokens, hidden),
                token_dtype,
                dev,
            ),
            _tensor_from_device_ptr(int(workspace.get_weight_recv_buf_ptr()), (npt,), torch.float32, dev),
            _tensor_from_device_ptr(
                int(workspace.get_combine_token_buffer_ptr()),
                (workspace.num_max_routes, hidden),
                token_dtype,
                dev,
            ),
            _tensor_from_device_ptr(int(workspace.get_pool_row_to_route_ptr()), (npt,), torch.int32, dev),
            _tensor_from_device_ptr(
                int(workspace.get_pool_row_to_recv_token_ptr()),
                (workspace.num_pool_row_to_recv_token_entries,),
                torch.int32,
                dev,
            ),
            _tensor_from_device_ptr(
                int(workspace.get_recv_token_to_pool_rows_ptr()),
                (num_max_recv_tokens, num_topk),
                torch.int32,
                dev,
            ),
            _tensor_from_device_ptr(
                int(workspace.get_dispatch_flag_ptr()), (2 * workspace.num_max_pool_blocks,), torch.int64, dev
            ),
            _tensor_from_device_ptr(
                int(workspace.get_combine_flag_ptr()), (2 * workspace.num_max_pool_blocks,), torch.int64, dev
            ),
            _tensor_from_device_ptr(
                int(workspace.get_reduce_flag_ptr()), (2 * workspace.num_max_routes,), torch.int64, dev
            ),
        )

    return num_bytes, slice_input_buffers


class SymmBuffer:
    """Host owner of the IPC heap + parity bookkeeping; hands the kernel a lean ``SymBuffer``."""

    def __init__(
        self,
        group: "torch.distributed.ProcessGroup",
        *,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        token_dtype: torch.dtype = TOKEN_DTYPE,
        symm_mem=None,
    ) -> None:
        """``symm_mem``: a previous buffer's heap of at least this layout's size, laid out anew and zeroed instead
        of a new allocation (collective, like the allocation)."""
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        self.num_experts = int(num_experts)
        self.num_max_tokens_per_rank = int(num_max_tokens_per_rank)
        self.num_topk = int(num_topk)
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self.key = (
            self.num_ranks,
            self.num_experts,
            self.num_max_tokens_per_rank,
            self.num_topk,
            self.hidden,
            self.intermediate_hidden,
            token_dtype,
        )

        # single layout owner: allocation size + the host-slicing hook
        self.num_bytes, slice_input_buffers = get_symm_buffer_size_for_mega_moe(
            self.num_ranks,
            self.num_experts,
            self.num_max_tokens_per_rank,
            self.num_topk,
            self.hidden,
            token_dtype,
        )
        # derived pool dims for parity bookkeeping / callers
        workspace = Workspace(
            0,
            self.num_ranks,
            self.num_experts,
            self.num_max_tokens_per_rank,
            self.num_topk,
            self.hidden,
            token_dtype,
        )
        self.num_max_pool_tokens = workspace.num_max_pool_tokens
        self.num_max_routes = workspace.num_max_routes
        self.num_max_recv_tokens = workspace.num_max_recv_tokens

        if symm_mem is None:
            # allocate the single symmetric-memory heap (custom HIP IPC; ctor zeroes it, skip signal pad)
            from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

            symm_mem = SymmetricMemory(group, self.num_bytes, signal_pad_size=0)
        else:
            # no kernel on any rank may still touch the heap while it is cleared for the new layout
            assert symm_mem.buffer_size >= self.num_bytes
            torch.cuda.synchronize()
            self.group.barrier()
            symm_mem.get_buffer(self.rank, (symm_mem.buffer_size,), torch.int8).zero_()
        self.symm_mem = symm_mem
        self.buffer = self.symm_mem.get_buffer(self.rank, (self.num_bytes,), torch.int8)
        heap = self.buffer
        self.group.barrier()
        torch.cuda.synchronize()

        # host-side region views, sliced by the layout owner from this rank's heap
        (
            self.dispatch_token_buffer,
            self.weight_recv_buf,
            self.combine_token_buffer,
            self.pool_row_to_route,
            self.pool_row_to_recv_token,
            self.recv_token_to_pool_rows,
            self.dispatch_flag,
            self.combine_flag,
            self.reduce_flag,
        ) = slice_input_buffers(heap)

        self.num_tokens_per_rank = torch.full(
            (self.num_ranks,), self.num_max_tokens_per_rank, dtype=torch.int32, device="cuda"
        )

        # device epoch state (parity + per-bank expected); bumped by the device bump kernel
        self._dispatch_parity = torch.zeros(1, dtype=torch.int64, device="cuda")  # index into the 2 banks
        self._dispatch_expected = torch.zeros(2, dtype=torch.int64, device="cuda")
        self._dispatch_chunk_counter = torch.zeros(self.num_experts, dtype=torch.int64, device=heap.device)
        self._combine_parity = torch.zeros(1, dtype=torch.int64, device="cuda")
        self._combine_expected = torch.zeros(2, dtype=torch.int64, device="cuda")
        self._reduce_expected = torch.zeros(2, dtype=torch.int64, device="cuda")
        # per-workgroup copies of the current epoch (EPOCH_SLOTS): dispatch (parity, expected), combine (parity,
        # combine expected, reduce expected)
        self._dispatch_epoch = torch.zeros(EPOCH_SLOTS * EPOCH_SLOT_WORDS, dtype=torch.int64, device="cuda")
        self._combine_epoch = torch.zeros(EPOCH_SLOTS * EPOCH_SLOT_WORDS, dtype=torch.int64, device="cuda")
        self._sym_buffer = None  # cached so its peer-delta table stays alive with this heap

    def dispatch_fp8_views(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """The dispatch token buffer as MXFP8 tokens (``ep_intranode.dispatch_bf16_tile`` with scales):
        E4M3 rows ``[R, hidden]``, then their raw E8M0 scale rows ``[R, hidden / 32]`` (uint8), R the
        receive rows; both fit the bf16-sized region, so the heap layout is the bf16 one."""
        rows, hidden = self.dispatch_token_buffer.shape
        raw = self.dispatch_token_buffer.view(torch.uint8).view(-1)
        q = raw[: rows * hidden].view(torch.float8_e4m3fn).view(rows, hidden)
        return q, raw[rows * hidden : rows * hidden + rows * (hidden // 32)].view(rows, hidden // 32)

    def get_sym_buffer(self) -> SymBuffer:
        """Build (once) the SymBuffer handle; cached so its peer-delta table outlives async launches."""
        if self._sym_buffer is None:
            sym = SymBuffer(self.symm_mem.buffer_ptrs, self.rank)
            sym._offsets_device_ptr()  # materialize the delta table now, keep it alive on `sym`
            self._sym_buffer = sym
        return self._sym_buffer

    def release_heap(self):
        """Detach and return the heap for a buffer of another layout to reuse; this buffer is unusable after."""
        global _CURRENT_SYMM_BUFFER
        if _CURRENT_SYMM_BUFFER is self:
            _CURRENT_SYMM_BUFFER = None
        symm_mem, self.symm_mem, self.buffer, self._sym_buffer = self.symm_mem, None, None, None
        return symm_mem

    def destroy(self) -> None:
        global _CURRENT_SYMM_BUFFER
        if _CURRENT_SYMM_BUFFER is self:
            _CURRENT_SYMM_BUFFER = None
        # region views are non-owning aliases of the raw heap ptr; free the heap, then drop refs
        self._sym_buffer = None
        if self.symm_mem is not None:
            # Collective, like the constructor. No kernel on any rank may still touch a heap, and
            # no rank may free its heap while a peer still maps it: a heap freed and re-allocated
            # under a live peer mapping fails hipIpcGetMemHandle (invalid argument). With barrier,
            # every rank closes its peer mappings before any rank frees its own heap.
            # A group already destroyed can neither be waited on nor have peers left mapping it.
            torch.cuda.synchronize()
            peers = self.num_ranks > 1 and self.group in dist.distributed_c10d._world.pg_map
            if peers:
                self.group.barrier()
            self.symm_mem.destroy(barrier=peers)
        self.symm_mem = None
        self.buffer = None


_CURRENT_SYMM_BUFFER = None


def check_combine_capacity(num_tokens: int, num_topk: int, hidden: int) -> None:
    """Raise ValueError when the combine token buffer of ``num_tokens`` tokens per rank (``align(num_tokens, 128)
    x num_topk`` rows of ``hidden``) is out of reach of the 32-bit element offsets the combine and the reduce address
    it with (its out-of-range sentinel included): past that they would read and write other tokens' rows."""
    num_max_routes = align(int(num_tokens), TOKEN_ALIGNMENT) * int(num_topk)
    if (num_max_routes + 1) * int(hidden) > 2**31:
        max_tokens = (2**31 // int(hidden) - 1) // int(num_topk) // TOKEN_ALIGNMENT * TOKEN_ALIGNMENT
        raise ValueError(
            f"mega MoE on gfx1250 addresses the combine buffer with 32-bit offsets: align(tokens, {TOKEN_ALIGNMENT}) "
            f"x topk x hidden must stay below 2**31, i.e. at most {max_tokens} tokens per rank at top-{num_topk}, "
            f"hidden {hidden}; got {num_tokens} tokens"
        )


def get_symm_buffer_for_mega_moe(
    group: Optional["torch.distributed.ProcessGroup"] = None,
    *,
    num_experts: Optional[int] = None,
    num_max_tokens_per_rank: Optional[int] = None,
    num_topk: Optional[int] = None,
    hidden: Optional[int] = None,
    intermediate_hidden: Optional[int] = None,
    token_dtype: torch.dtype = TOKEN_DTYPE,
) -> SymmBuffer:
    """Cached per-(group, dims, dtype) SymmBuffer; no-arg call returns the active one."""
    global _CURRENT_SYMM_BUFFER
    if group is None:
        if _CURRENT_SYMM_BUFFER is None:
            raise RuntimeError(
                "no symmetric buffer is active; call get_symm_buffer_for_mega_moe(group, ...) first"
            )
        return _CURRENT_SYMM_BUFFER

    check_combine_capacity(num_max_tokens_per_rank, num_topk, hidden)
    num_max_tokens_per_rank = align(int(num_max_tokens_per_rank), TOKEN_ALIGNMENT)
    key = (
        group.size(),
        int(num_experts),
        num_max_tokens_per_rank,
        int(num_topk),
        int(hidden),
        int(intermediate_hidden),
        token_dtype,
    )
    symm = _CURRENT_SYMM_BUFFER
    if symm is None or symm.group is not group or symm.key != key:
        # Another layout keeps the heap when it fits, which saves the free, the allocation and the IPC handle
        # exchange of a new heap. Every rank decides alike (same key, same heap size) as long as every rank
        # passes the same num_max_tokens_per_rank after the alignment above. Written after the gfx950 BF16
        # buffer's heap reuse in #752.
        reuse = None
        if symm is not None and symm.group is group and symm.symm_mem is not None:
            num_bytes, _ = get_symm_buffer_size_for_mega_moe(
                group.size(),
                int(num_experts),
                num_max_tokens_per_rank,
                int(num_topk),
                int(hidden),
                token_dtype,
            )
            if symm.symm_mem.buffer_size >= num_bytes:
                reuse = symm.release_heap()
        if symm is not None and reuse is None:
            symm.destroy()
        symm = SymmBuffer(
            group,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            token_dtype=token_dtype,
            symm_mem=reuse,
        )
        _CURRENT_SYMM_BUFFER = symm
    return symm
