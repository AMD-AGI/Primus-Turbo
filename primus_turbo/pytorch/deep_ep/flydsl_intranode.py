###############################################################################
# Copyright (c) 2025 DeepSeek. All rights reserved.
#
# Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# The host flow mirrors Buffer::get_dispatch_layout / intranode_dispatch / intranode_combine
# in csrc/pytorch/deep_ep/deep_ep.cpp, ported from DeepEP (https://github.com/deepseek-ai/DeepEP).
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL backend of DeepEP's intranode path (``num_rdma_ranks == 1``).

A runtime exposes the three intranode methods of the C++ ``Buffer`` runtime with the same arguments
and return tuples, so ``Buffer`` can route to either, and owns its own uncached HIP-IPC heap.
``FlyDSLIntranodeRuntime`` holds what both versions share; each version is a subclass:

- ``FlyDSLIntranodeV1Runtime`` (``v1`` on gfx1250, for the tests) runs the V1 kernels of
  ``intranode_v1_kernel``, the channel rings of the HIP kernels; its handles are plain tensors,
  interchangeable with the C++ runtime's.
- ``FlyDSLIntranodeV2Runtime`` (``v2``) runs the V2 kernels of ``intranode_v2_kernel``:
  direct writes into fixed slots instead of channel rings. Its outputs match V1's; its handles are its
  own (``send_head`` holds stream indices, and a channel is one block, ``num_sms`` of them).
"""

import contextlib
import ctypes
import warnings
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.deep_ep.arch import CPP_DEEPEP_ARCHS, default_intranode_backend

# FlyDSLIntranodeV1Runtime only
from primus_turbo.flydsl.deep_ep.intranode_v1_kernel import (
    combine_buffer_layout,
    combine_min_recv_buffer_tokens,
    dispatch_buffer_layout,
    launch_cached_notify_combine,
    launch_combine,
    launch_dispatch,
)

# FlyDSLIntranodeV2Runtime and v2_heap_bytes only
from primus_turbo.flydsl.deep_ep.intranode_v2_kernel import (
    COMBINE_DONE_BYTES,
    COMBINE_FLAGS_BYTES,
    COMBINE_FLAGS_OFFSET,
    DATA_OFFSET,
    DISPATCH_LANDED_OFFSET,
    HOST_COPY_CHUNK_ROWS,
    HOST_COPY_FLAG_WORDS,
    MAX_EPOCH,
    META_BYTES,
    SDMA_MAX_RANKS,
    TAIL_DONE_BIT,
    TAIL_EPOCH_SHIFT,
    TAIL_ROWS_MASK,
    combine_v2_grabs,
    combine_v2_layout,
    combine_v2_slot_bytes,
    dispatch_v2_layout,
    dispatch_v2_meta_bytes,
    launch_barrier,
    launch_combine_v2,
    launch_dispatch_v2,
    v2_sdma_table_words,
)
from primus_turbo.flydsl.deep_ep.launch_cache import run_launcher
from primus_turbo.flydsl.deep_ep.layout_kernel import get_dispatch_layout_flydsl
from primus_turbo.flydsl.deep_ep.notify_kernel import (
    launch_cached_notify_dispatch,
    launch_notify_dispatch,
    launch_notify_dispatch_layout,
)
from primus_turbo.flydsl.deep_ep.sdma import MAX_COPY_BYTES as SDMA_MAX_COPY_BYTES
from primus_turbo.flydsl.utils.launch_cache import launch_key, run_compiled
from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

from ._compat import NUM_MAX_NVL_PEERS, EventHandle
from .utils import DeferredRecvCounts
from .v2_sdma import V2SdmaConfig, checked_v2_sdma_config, kfd_node, v2_sdma_queues

NUM_MAX_LOCAL_EXPERTS = 1024
SUPPORTED_NUM_RANKS = (2, 4, 8)
INTRANODE_BACKENDS = ("v1", "v2")

# FlyDSLIntranodeRuntime._launch: the compiled launches by caller key, and (verify_launch_keys)
# run_launcher's key of each
_COMPILED = {}
_LAUNCH_KEYS = {}


def _as_i32(value: int) -> int:
    """``value`` wrapped to a signed 32-bit kernel argument."""
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >= (1 << 31) else value


def get_intranode_backend(backend: Optional[str] = None) -> str:
    """``backend`` (``v1`` | ``v2``), else ``default_intranode_backend()``; either way an unsupported
    GPU raises. ``v1`` runs the C++ kernels on gfx942 / gfx950 and their FlyDSL port on gfx1250."""
    default_backend = default_intranode_backend()
    backend = (backend or default_backend).strip().lower()
    if backend not in INTRANODE_BACKENDS:
        raise ValueError(
            f"Unknown DeepEP intranode backend {backend!r}; expected one of {INTRANODE_BACKENDS}"
        )
    return backend


def _check(cond: bool, msg: str = "") -> None:
    if not cond:
        raise RuntimeError(f"DeepEP FlyDSL intranode check failed: {msg}")


def _layout_key(t: Optional[torch.Tensor]):
    """What a tensor argument's compile depends on (``launch_cache._arg_key``), None for no tensor."""
    if t is None:
        return None
    stride = t.stride()
    return t.dtype, len(stride), stride.index(1) if 1 in stride else None


class _DispatchArgs(NamedTuple):
    """What a dispatch launch takes, once the shared part of ``intranode_dispatch`` has run."""

    x: torch.Tensor
    x_scales: Optional[torch.Tensor]
    topk_idx: Optional[torch.Tensor]
    topk_weights: Optional[torch.Tensor]
    is_token_in_rank_u8: torch.Tensor
    rank_prefix_matrix: torch.Tensor
    channel_prefix_matrix: torch.Tensor
    recv_x: torch.Tensor
    recv_x_scales: Optional[torch.Tensor]
    recv_src_idx: torch.Tensor
    recv_topk_idx: Optional[torch.Tensor]
    recv_topk_weights: Optional[torch.Tensor]
    recv_channel_prefix_matrix: torch.Tensor
    send_head: torch.Tensor
    num_tokens: int
    num_recv_tokens: int
    num_worst_tokens: int
    num_channels: int
    hidden_bytes: int
    num_topk: int
    num_experts: int
    num_scales: int
    scale_token_stride: int
    scale_hidden_stride: int
    topk_idx_bytes: int
    config: object


class _CombineArgs(NamedTuple):
    """What a combine launch takes, once the shared part of ``intranode_combine`` has run."""

    x: torch.Tensor
    topk_weights: Optional[torch.Tensor]
    bias_0: Optional[torch.Tensor]
    bias_1: Optional[torch.Tensor]
    src_idx: torch.Tensor
    rank_prefix_matrix: torch.Tensor
    channel_prefix_matrix: torch.Tensor
    send_head: torch.Tensor
    recv_x: torch.Tensor
    recv_topk_weights: Optional[torch.Tensor]
    num_tokens: int
    num_recv_tokens: int
    num_channels: int
    hidden: int
    hidden_bytes: int
    num_topk: int
    config: object


class _HipMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _HipExtMemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _HipMemLocation),
        ("dstLocHint", _HipMemLocation),
        ("flags", ctypes.c_uint),
        ("reserved", ctypes.c_uint32 * 8),
    ]


class _HipExtMemcpySignal(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_void_p),
        ("data", ctypes.c_uint64),
        ("signalOp", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 5),
    ]


assert ctypes.sizeof(_HipExtMemcpyAttributes) == 56 and ctypes.sizeof(_HipExtMemcpySignal) == 64
_HIP_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
_HIP_MEMCPY_FLAG_EXT_PREFER_CE = 0x100
_HIP_EXT_MEMCPY_SIGNAL_WRITE = 1


def _hip_batch_copy():
    """``hipExtMemcpyBatchAsync`` of this process's HIP runtime, or None where it has none."""
    hip = ctypes.CDLL("libamdhip64.so")
    if not hasattr(hip, "hipExtMemcpyBatchAsync"):
        return None
    fn = hip.hipExtMemcpyBatchAsync
    fn.argtypes = [ctypes.c_void_p] * 6 + [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    return fn


# host copy: the dispatch's rank prefix matrix on the host, by the device tensor's data pointer, with the event of
# its copy. One map per process: a combine (or a backward dispatch) may run on another runtime than the dispatch
# that made its handle
_HOST_RANK_PREFIX = {}
_HOST_RANK_PREFIX_ENTRIES = 256


class FlyDSLIntranodeRuntime:
    """Intranode dispatch / combine on FlyDSL kernels over a symmetric uncached heap: what V1
    (``FlyDSLIntranodeV1Runtime``) and V2 (``FlyDSLIntranodeV2Runtime``) share -- the heap, the
    streams, the layout, the checks of the arguments, the notify and the outputs. A subclass sets the
    channel count and what the notify clears, and launches its own dispatch and combine."""

    # notify_dispatch fills every column of the rank prefix matrix, not only this rank's
    FULL_RANK_MATRIX = False
    # _launch checks each caller key against run_launcher's own key (the tests set it)
    verify_launch_keys = False
    # V2 host copy: the dispatch also copies its rank prefix matrix to the host, behind the notify
    host_copy = False

    def __init__(self, group: dist.ProcessGroup, num_nvl_bytes: int, comm_stream: torch.cuda.Stream) -> None:
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        _check(
            self.num_ranks in SUPPORTED_NUM_RANKS,
            f"num_ranks must be one of {SUPPORTED_NUM_RANKS}, got {self.num_ranks}",
        )
        _check(num_nvl_bytes > 0, "the FlyDSL intranode backend needs num_nvl_bytes > 0")
        self.num_nvl_bytes = num_nvl_bytes
        self.comm_stream = comm_stream
        self.force_current_stream = envs.PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM

        # The channel protocol leans on every heap access bypassing L2, as the C++
        # buffer's hipDeviceMallocUncached does; the barrier signals likewise.
        self.symm = SymmetricMemory(
            group,
            num_nvl_bytes,
            signal_pad_size=NUM_MAX_NVL_PEERS * 4,
            uncached_signal_pad=True,
            uncached_buffer=True,
        )
        self.buffer_ptrs = self.symm.buffer_ptrs_dev
        self.barrier_ptrs = self.symm.signal_pad_ptrs_dev
        # notify's receive counts land here: [num_recv_tokens, per local expert...]
        self.host_counters = torch.empty(1 + NUM_MAX_LOCAL_EXPERTS, dtype=torch.int32, pin_memory=True)
        self.counters_ready = torch.cuda.Event()
        self._init_state()
        torch.cuda.synchronize()
        group.barrier()

    def _new_host_rank_prefix(self, num_ranks: int) -> Optional[torch.Tensor]:
        if not self.host_copy:
            return None
        return torch.empty((num_ranks, num_ranks), dtype=torch.int32, pin_memory=True)

    @staticmethod
    def _remember_rank_prefix(device_matrix, host_matrix, ready) -> None:
        if host_matrix is None:
            return
        _HOST_RANK_PREFIX[device_matrix.data_ptr()] = (host_matrix, ready)
        while len(_HOST_RANK_PREFIX) > _HOST_RANK_PREFIX_ENTRIES:
            _HOST_RANK_PREFIX.pop(next(iter(_HOST_RANK_PREFIX)))

    # ── what a version sets ──────────────────────────────────────────────────

    def _init_state(self) -> None:
        """The version's own state and heap contents, set before every rank meets in ``__init__``."""

    def _num_channels(self, config) -> int:
        """The channels of a dispatch / combine with ``config``; raises where the version cannot run it."""
        raise NotImplementedError

    def _notify_memset_ints(self, num_channels: int) -> int:
        """The int32 words after the rank prefix matrix the notify clears for the dispatch."""
        raise NotImplementedError

    def _launch_dispatch(self, args: _DispatchArgs, launch_stream: torch.cuda.Stream) -> None:
        raise NotImplementedError

    def _check_combine_config(self, config) -> None:
        """Raises for a ``config`` the version's combine cannot run."""

    def _launch_combine(self, args: _CombineArgs, launch_stream: torch.cuda.Stream) -> None:
        raise NotImplementedError

    def _launch(self, key, launcher, *args) -> None:
        """``run_launcher(launcher, *args)`` with a key the caller builds from what it already holds:
        ``launcher``, its ``Constexpr`` arguments, and ``_layout_key`` of each tensor whose dtype, rank
        or unit-stride axis the checks of the call leave open. ``run_launcher`` derives its key from
        every argument on every call, several microseconds of host time per launch."""
        if torch.cuda.is_current_stream_capturing():
            launcher(*args)
            return
        if self.verify_launch_keys:
            generic = launch_key(launcher, args)
            _check(
                _LAUNCH_KEYS.setdefault(key, generic) == generic,
                f"the launch key {key} stands for two compiles of {launcher.func.__name__}",
            )
        run_compiled(_COMPILED, key, launcher, *args)

    # ── heap ─────────────────────────────────────────────────────────────────

    def destroy(self) -> None:
        """Collective: every rank of the group calls it."""
        if self.symm is not None:
            torch.cuda.synchronize()
            # a peer's kernels may still write into this heap (the V1 receivers' queue head updates):
            # free it only once every rank's kernels are done
            if dist.is_initialized():
                dist.barrier(group=self.group)
            self.symm.destroy()
            self.symm = None

    def get_local_buffer_tensor(self, dtype: torch.dtype, offset: int) -> torch.Tensor:
        return self.symm.get_buffer(
            self.rank, ((self.num_nvl_bytes - offset * dtype.itemsize) // dtype.itemsize,), dtype, offset
        )

    # ── stream plumbing (Buffer::maybe_fork_stream / maybe_join_stream) ──────

    def _fork(self, previous_event, async_finish: bool, allocate_on_comm_stream: bool):
        compute_stream = torch.cuda.current_stream()
        if self.force_current_stream:
            launch_stream = compute_stream
        else:
            launch_stream = self.comm_stream
            if previous_event is not None:
                with torch.cuda.stream(launch_stream):
                    previous_event.current_stream_wait()
            else:
                launch_stream.wait_stream(compute_stream)
        cross_stream_allocation = allocate_on_comm_stream and launch_stream != compute_stream
        if cross_stream_allocation:
            _check(
                previous_event is not None and async_finish,
                "allocate_on_comm_stream needs previous_event + async",
            )
        return compute_stream, launch_stream, cross_stream_allocation

    @staticmethod
    def _finish(compute_stream, launch_stream, cross_stream_allocation, async_finish, tensors):
        if not async_finish:
            if launch_stream != compute_stream:
                compute_stream.wait_stream(launch_stream)
            return None
        with torch.cuda.stream(launch_stream):
            event = EventHandle()
        for t in tensors:
            if t is not None:
                t.record_stream(launch_stream)
                if cross_stream_allocation:
                    t.record_stream(compute_stream)
        return event

    @staticmethod
    def _alloc_stream(launch_stream, cross_stream_allocation):
        # allocations follow the launch stream only for allocate_on_comm_stream
        return torch.cuda.stream(launch_stream) if cross_stream_allocation else contextlib.nullcontext()

    @staticmethod
    def _on_stream(launch_stream, compute_stream):
        # torch.cuda.stream costs host time even when it switches to the stream already current
        return (
            contextlib.nullcontext() if launch_stream == compute_stream else torch.cuda.stream(launch_stream)
        )

    # ── layout ───────────────────────────────────────────────────────────────

    def get_dispatch_layout(
        self, topk_idx, num_experts, previous_event, async_finish, allocate_on_comm_stream
    ):
        _check(topk_idx.dim() == 2 and topk_idx.is_contiguous(), "topk_idx must be a contiguous 2D tensor")
        _check(num_experts > 0, "num_experts must be positive")
        compute_stream, launch_stream, cross = self._fork(
            previous_event, async_finish, allocate_on_comm_stream
        )
        with self._alloc_stream(launch_stream, cross), self._on_stream(launch_stream, compute_stream):
            num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank = get_dispatch_layout_flydsl(
                topk_idx, self.num_ranks, num_experts, launch_stream
            )
        event = self._finish(
            compute_stream,
            launch_stream,
            cross,
            async_finish,
            (topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank),
        )
        return num_tokens_per_rank, None, num_tokens_per_expert, is_token_in_rank, event

    # ── dispatch ─────────────────────────────────────────────────────────────

    def intranode_dispatch(
        self,
        x,
        x_scales,
        topk_idx,
        topk_weights,
        num_tokens_per_rank,
        is_token_in_rank,
        num_tokens_per_expert,
        cached_num_recv_tokens,
        cached_rank_prefix_matrix,
        cached_channel_prefix_matrix,
        expert_alignment,
        num_worst_tokens,
        config,
        previous_event,
        async_finish,
        allocate_on_comm_stream,
        layout_num_experts: int = 0,
    ):
        """``layout_num_experts`` (non-cached, with top-k): the notify computes the layout itself from
        ``topk_idx`` over that many experts and fills ``is_token_in_rank`` (allocated, not read);
        ``num_tokens_per_rank`` / ``num_tokens_per_expert`` are then None."""
        num_ranks, rank = self.num_ranks, self.rank
        cached_mode = cached_rank_prefix_matrix is not None
        num_channels = self._num_channels(config)
        if layout_num_experts:
            _check(not cached_mode and topk_idx is not None, "the notify's layout needs top-k, non-cached")
            _check(num_tokens_per_rank is None and num_tokens_per_expert is None)
            _check(layout_num_experts % num_ranks == 0)
            _check(layout_num_experts // num_ranks <= NUM_MAX_LOCAL_EXPERTS)
        elif cached_mode:
            _check(cached_channel_prefix_matrix is not None, "cached mode needs the channel prefix matrix")
            _check(
                cached_rank_prefix_matrix.dtype == torch.int32
                and cached_channel_prefix_matrix.dtype == torch.int32
            )
            _check(tuple(cached_rank_prefix_matrix.shape) == (num_ranks, num_ranks))
            _check(tuple(cached_channel_prefix_matrix.shape) == (num_ranks, num_channels))
            _check(cached_rank_prefix_matrix.is_contiguous() and cached_channel_prefix_matrix.is_contiguous())
        else:
            _check(num_tokens_per_rank is not None and num_tokens_per_expert is not None)
            _check(num_tokens_per_rank.dtype == torch.int32 and num_tokens_per_expert.dtype == torch.int32)
            _check(num_tokens_per_expert.dim() == 1 and num_tokens_per_expert.is_contiguous())
            _check(num_tokens_per_expert.size(0) % num_ranks == 0)
            _check(num_tokens_per_expert.size(0) // num_ranks <= NUM_MAX_LOCAL_EXPERTS)
            _check(num_tokens_per_rank.dim() == 1 and num_tokens_per_rank.is_contiguous())
            _check(num_tokens_per_rank.size(0) == num_ranks)
        _check(is_token_in_rank.dtype == torch.bool and is_token_in_rank.is_contiguous())
        _check(x.dim() == 2 and x.is_contiguous(), "x must be a contiguous 2D tensor")
        _check((x.size(1) * x.element_size()) % 16 == 0, "hidden bytes must be a multiple of 16")
        _check(tuple(is_token_in_rank.shape) == (x.size(0), num_ranks))

        num_tokens, hidden = x.shape
        hidden_bytes = hidden * x.element_size()
        if layout_num_experts:
            num_experts = layout_num_experts
        else:
            num_experts = 0 if cached_mode else num_tokens_per_expert.size(0)
        num_local_experts = num_experts // num_ranks

        num_topk = 0
        _check((topk_idx is None) == (topk_weights is None))
        if topk_idx is not None:
            num_topk = topk_idx.size(1)
            _check(num_experts > 0)
            _check(
                topk_idx.dim() == 2
                and topk_idx.is_contiguous()
                and topk_idx.dtype in (torch.int32, torch.int64)
            )
            _check(topk_weights.dim() == 2 and topk_weights.is_contiguous())
            _check(topk_idx.size(0) == num_tokens and topk_weights.size(0) == num_tokens)
            _check(topk_weights.size(1) == num_topk and topk_weights.dtype == torch.float32)
        topk_idx_bytes = topk_idx.element_size() if topk_idx is not None else 8

        num_scales = scale_token_stride = scale_hidden_stride = 0
        if x_scales is not None:
            _check(x.element_size() == 1, "x_scales comes with a 1-byte x")
            _check(x_scales.dtype in (torch.float32, torch.int32) and x_scales.dim() == 2)
            _check(x_scales.size(0) == num_tokens)
            num_scales = x_scales.size(1)
            scale_token_stride, scale_hidden_stride = x_scales.stride()

        compute_stream, launch_stream, cross = self._fork(
            previous_event, async_finish, allocate_on_comm_stream
        )
        device = x.device
        num_memset_int = self._notify_memset_ints(num_channels)
        num_recv_tokens_per_expert_list = []
        is_token_in_rank_u8 = is_token_in_rank.view(torch.uint8)
        with self._alloc_stream(launch_stream, cross):
            if cached_mode:
                num_recv_tokens = cached_num_recv_tokens
                rank_prefix_matrix = cached_rank_prefix_matrix
                channel_prefix_matrix = cached_channel_prefix_matrix
                run_launcher(
                    launch_cached_notify_dispatch,
                    rank_prefix_matrix,
                    self.buffer_ptrs,
                    self.barrier_ptrs,
                    rank,
                    num_ranks,
                    num_memset_int,
                    launch_stream,
                )
            else:
                rank_prefix_matrix = torch.empty((num_ranks, num_ranks), dtype=torch.int32, device=device)
                channel_prefix_matrix = torch.empty(
                    (num_ranks, num_channels), dtype=torch.int32, device=device
                )
                recv_counters = torch.empty(1 + num_local_experts, dtype=torch.int32, device=device)
                _check(
                    num_ranks * (num_ranks + num_local_experts) * 4 <= self.num_nvl_bytes, "buffer too small"
                )
                if layout_num_experts:
                    _check(num_topk > 0, "the notify's layout needs top-k")
                    self._launch(
                        (
                            launch_notify_dispatch_layout,
                            num_ranks,
                            num_experts,
                            num_topk,
                            num_channels,
                            num_memset_int,
                            expert_alignment,
                            self.FULL_RANK_MATRIX,
                            topk_idx.dtype,
                        ),
                        launch_notify_dispatch_layout,
                        topk_idx,
                        is_token_in_rank_u8,
                        channel_prefix_matrix,
                        rank_prefix_matrix,
                        recv_counters,
                        self.buffer_ptrs,
                        self.barrier_ptrs,
                        num_tokens,
                        rank,
                        num_ranks,
                        num_experts,
                        num_topk,
                        num_channels,
                        num_memset_int,
                        expert_alignment,
                        self.FULL_RANK_MATRIX,
                        launch_stream,
                    )
                else:
                    run_launcher(
                        launch_notify_dispatch,
                        num_tokens_per_rank,
                        num_tokens_per_expert,
                        is_token_in_rank_u8,
                        channel_prefix_matrix,
                        rank_prefix_matrix,
                        recv_counters,
                        self.buffer_ptrs,
                        self.barrier_ptrs,
                        num_tokens,
                        rank,
                        num_ranks,
                        num_experts,
                        num_channels,
                        num_memset_int,
                        expert_alignment,
                        self.FULL_RANK_MATRIX,
                        launch_stream,
                    )
                if num_worst_tokens > 0:
                    # no CPU sync: allocate the worst case
                    num_recv_tokens = num_worst_tokens
                    _check(topk_idx is not None, "num_worst_tokens needs top-k")
                    # the per-expert counts still go to the host, ordered behind the notify only, so a
                    # caller can size what follows the dispatch without waiting for the dispatch itself
                    host_counts = torch.empty(num_local_experts, dtype=torch.int32, pin_memory=True)
                    host_rank_prefix = self._new_host_rank_prefix(num_ranks)
                    with self._on_stream(launch_stream, compute_stream):
                        host_counts.copy_(recv_counters[1:], non_blocking=True)
                        if host_rank_prefix is not None:
                            host_rank_prefix.copy_(rank_prefix_matrix, non_blocking=True)
                    counts_ready = torch.cuda.Event()
                    counts_ready.record(launch_stream)
                    num_recv_tokens_per_expert_list = DeferredRecvCounts(host_counts, counts_ready)
                    self._remember_rank_prefix(rank_prefix_matrix, host_rank_prefix, counts_ready)
                else:
                    # the one D2H of the dispatch, like the C++ path's mapped counters
                    host_counters = self.host_counters[: recv_counters.numel()]
                    host_rank_prefix = self._new_host_rank_prefix(num_ranks)
                    with self._on_stream(launch_stream, compute_stream):
                        host_counters.copy_(recv_counters, non_blocking=True)
                        if host_rank_prefix is not None:
                            host_rank_prefix.copy_(rank_prefix_matrix, non_blocking=True)
                    self.counters_ready.record(launch_stream)
                    self.counters_ready.synchronize()
                    if host_rank_prefix is not None:
                        ready = torch.cuda.Event()
                        ready.record(launch_stream)
                        self._remember_rank_prefix(rank_prefix_matrix, host_rank_prefix, ready)
                    num_recv_tokens = int(host_counters[0])
                    num_recv_tokens_per_expert_list = host_counters[1:].tolist()

            recv_x = torch.empty((num_recv_tokens, hidden), dtype=x.dtype, device=device)
            recv_src_idx = torch.empty(num_recv_tokens, dtype=torch.int32, device=device)
            recv_channel_prefix_matrix = torch.empty(
                (num_ranks, num_channels), dtype=torch.int32, device=device
            )
            send_head = torch.empty((num_tokens, num_ranks), dtype=torch.int32, device=device)
            recv_topk_idx = recv_topk_weights = recv_x_scales = None
            if topk_idx is not None:
                recv_topk_idx = torch.empty((num_recv_tokens, num_topk), dtype=topk_idx.dtype, device=device)
                recv_topk_weights = torch.empty(
                    (num_recv_tokens, num_topk), dtype=torch.float32, device=device
                )
            if x_scales is not None:
                recv_x_scales = torch.empty(
                    (num_recv_tokens, num_scales), dtype=x_scales.dtype, device=device
                )

        self._launch_dispatch(
            _DispatchArgs(
                x=x,
                x_scales=x_scales,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                is_token_in_rank_u8=is_token_in_rank_u8,
                rank_prefix_matrix=rank_prefix_matrix,
                channel_prefix_matrix=channel_prefix_matrix,
                recv_x=recv_x,
                recv_x_scales=recv_x_scales,
                recv_src_idx=recv_src_idx,
                recv_topk_idx=recv_topk_idx,
                recv_topk_weights=recv_topk_weights,
                recv_channel_prefix_matrix=recv_channel_prefix_matrix,
                send_head=send_head,
                num_tokens=num_tokens,
                num_recv_tokens=num_recv_tokens,
                num_worst_tokens=num_worst_tokens,
                num_channels=num_channels,
                hidden_bytes=hidden_bytes,
                num_topk=num_topk,
                num_experts=num_experts,
                num_scales=num_scales,
                scale_token_stride=scale_token_stride,
                scale_hidden_stride=scale_hidden_stride,
                topk_idx_bytes=topk_idx_bytes,
                config=config,
            ),
            launch_stream,
        )
        return self._dispatch_outputs(
            compute_stream,
            launch_stream,
            cross,
            async_finish,
            x,
            x_scales,
            topk_idx,
            topk_weights,
            is_token_in_rank,
            num_tokens_per_rank,
            num_tokens_per_expert,
            num_recv_tokens_per_expert_list,
            rank_prefix_matrix,
            channel_prefix_matrix,
            recv_x,
            recv_x_scales,
            recv_topk_idx,
            recv_topk_weights,
            recv_channel_prefix_matrix,
            recv_src_idx,
            send_head,
        )

    def _dispatch_outputs(
        self,
        compute_stream,
        launch_stream,
        cross,
        async_finish,
        x,
        x_scales,
        topk_idx,
        topk_weights,
        is_token_in_rank,
        num_tokens_per_rank,
        num_tokens_per_expert,
        num_recv_tokens_per_expert_list,
        rank_prefix_matrix,
        channel_prefix_matrix,
        recv_x,
        recv_x_scales,
        recv_topk_idx,
        recv_topk_weights,
        recv_channel_prefix_matrix,
        recv_src_idx,
        send_head,
    ):
        event = self._finish(
            compute_stream,
            launch_stream,
            cross,
            async_finish,
            (
                x,
                is_token_in_rank,
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_x,
                recv_src_idx,
                recv_channel_prefix_matrix,
                send_head,
                x_scales,
                topk_idx,
                topk_weights,
                num_tokens_per_rank,
                num_tokens_per_expert,
                recv_topk_idx,
                recv_topk_weights,
                recv_x_scales,
            ),
        )
        return (
            recv_x,
            recv_x_scales,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            rank_prefix_matrix,
            channel_prefix_matrix,
            recv_channel_prefix_matrix,
            recv_src_idx,
            send_head,
            event,
        )

    # ── combine ──────────────────────────────────────────────────────────────

    def intranode_combine(
        self,
        x,
        topk_weights,
        bias_0,
        bias_1,
        src_idx,
        rank_prefix_matrix,
        channel_prefix_matrix,
        send_head,
        config,
        previous_event,
        async_finish,
        allocate_on_comm_stream,
    ):
        num_ranks = self.num_ranks
        _check(x.dim() == 2 and x.is_contiguous(), "x must be a contiguous 2D tensor")
        _check(x.dtype in (torch.bfloat16, torch.float32), f"combine supports bf16 / fp32, got {x.dtype}")
        _check(src_idx.dim() == 1 and src_idx.is_contiguous() and src_idx.dtype == torch.int32)
        _check(send_head.dim() == 2 and send_head.is_contiguous() and send_head.dtype == torch.int32)
        _check(rank_prefix_matrix.is_contiguous() and rank_prefix_matrix.dtype == torch.int32)
        _check(channel_prefix_matrix.is_contiguous() and channel_prefix_matrix.dtype == torch.int32)
        num_channels = self._num_channels(config)

        num_tokens, hidden = x.shape
        num_recv_tokens = send_head.size(0)
        _check(src_idx.size(0) == num_tokens and send_head.size(1) == num_ranks)
        _check(tuple(rank_prefix_matrix.shape) == (num_ranks, num_ranks))
        _check(tuple(channel_prefix_matrix.shape) == (num_ranks, num_channels))
        hidden_bytes = hidden * x.element_size()
        _check(hidden_bytes % 16 == 0, "hidden bytes must be a multiple of 16")
        self._check_combine_config(config)

        compute_stream, launch_stream, cross = self._fork(
            previous_event, async_finish, allocate_on_comm_stream
        )
        num_topk = 0
        recv_topk_weights = None
        with self._alloc_stream(launch_stream, cross):
            if topk_weights is not None:
                _check(topk_weights.dim() == 2 and topk_weights.is_contiguous())
                _check(topk_weights.size(0) == num_tokens and topk_weights.dtype == torch.float32)
                num_topk = topk_weights.size(1)
                recv_topk_weights = torch.empty(
                    (num_recv_tokens, num_topk), dtype=torch.float32, device=x.device
                )
            for bias in (bias_0, bias_1):
                if bias is not None:
                    _check(bias.dim() == 2 and bias.is_contiguous() and bias.dtype == x.dtype)
                    _check(tuple(bias.shape) == (num_recv_tokens, hidden))
            recv_x = torch.empty((num_recv_tokens, hidden), dtype=x.dtype, device=x.device)

        self._launch_combine(
            _CombineArgs(
                x=x,
                topk_weights=topk_weights,
                bias_0=bias_0,
                bias_1=bias_1,
                src_idx=src_idx,
                rank_prefix_matrix=rank_prefix_matrix,
                channel_prefix_matrix=channel_prefix_matrix,
                send_head=send_head,
                recv_x=recv_x,
                recv_topk_weights=recv_topk_weights,
                num_tokens=num_tokens,
                num_recv_tokens=num_recv_tokens,
                num_channels=num_channels,
                hidden=hidden,
                hidden_bytes=hidden_bytes,
                num_topk=num_topk,
                config=config,
            ),
            launch_stream,
        )
        event = self._finish(
            compute_stream,
            launch_stream,
            cross,
            async_finish,
            (
                x,
                src_idx,
                send_head,
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_x,
                topk_weights,
                recv_topk_weights,
                bias_0,
                bias_1,
            ),
        )
        return recv_x, recv_topk_weights, event


# ── V1: the channel rings of the HIP kernels ─────────────────────────────────


class FlyDSLIntranodeV1Runtime(FlyDSLIntranodeRuntime):
    """``v1`` on gfx1250: the V1 kernels of ``intranode_v1_kernel``, whose channel rings, buffer
    layout and handles are the C++ runtime's. A channel is a pair of blocks, ``num_sms // 2`` of them."""

    def _num_channels(self, config) -> int:
        _check(config.num_sms % 2 == 0, "num_sms must be even")
        return config.num_sms // 2

    def _notify_memset_ints(self, num_channels: int) -> int:
        # the channel queues' start / end offsets and heads / tails
        return num_channels * self.num_ranks * 4

    def _launch_dispatch(self, args: _DispatchArgs, launch_stream: torch.cuda.Stream) -> None:
        config = args.config
        _, num_bytes = dispatch_buffer_layout(
            self.num_ranks,
            args.num_channels,
            config.num_max_nvl_chunked_recv_tokens,
            args.hidden_bytes,
            args.num_topk,
            args.topk_idx_bytes,
            args.num_scales,
        )
        _check(
            num_bytes <= self.num_nvl_bytes, f"dispatch needs {num_bytes} buffer bytes > {self.num_nvl_bytes}"
        )

        # the kernel reads optional operands only when their count is non-zero
        dummy_i32 = args.rank_prefix_matrix
        dummy_f32 = dummy_i32.view(torch.float32)
        run_launcher(
            launch_dispatch,
            args.recv_x.view(torch.uint8),
            args.recv_x_scales if args.recv_x_scales is not None else dummy_i32,
            args.recv_src_idx,
            args.recv_topk_idx if args.recv_topk_idx is not None else dummy_i32,
            args.recv_topk_weights if args.recv_topk_weights is not None else dummy_f32,
            args.recv_channel_prefix_matrix,
            args.send_head,
            args.x.view(torch.uint8),
            args.x_scales if args.x_scales is not None else dummy_i32,
            args.topk_idx if args.topk_idx is not None else dummy_i32,
            args.topk_weights if args.topk_weights is not None else dummy_f32,
            args.is_token_in_rank_u8,
            args.channel_prefix_matrix,
            self.buffer_ptrs,
            args.num_tokens,
            args.num_worst_tokens,
            args.scale_token_stride,
            args.scale_hidden_stride,
            self.rank,
            self.num_ranks,
            args.num_channels,
            args.hidden_bytes,
            args.num_topk,
            args.num_experts,
            args.num_scales,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens,
            args.topk_idx_bytes,
            launch_stream,
        )

    def _check_combine_config(self, config) -> None:
        min_recv_tokens = combine_min_recv_buffer_tokens(config.num_max_nvl_chunked_send_tokens)
        _check(
            config.num_max_nvl_chunked_recv_tokens >= min_recv_tokens,
            f"combine needs num_max_nvl_chunked_recv_tokens >= {min_recv_tokens} "
            f"for {config.num_max_nvl_chunked_send_tokens} send tokens, or it can deadlock",
        )

    def _launch_combine(self, args: _CombineArgs, launch_stream: torch.cuda.Stream) -> None:
        config = args.config
        num_ranks, num_channels = self.num_ranks, args.num_channels
        _, num_bytes = combine_buffer_layout(
            num_ranks,
            num_channels,
            config.num_max_nvl_chunked_recv_tokens,
            args.hidden_bytes,
            args.num_topk,
        )
        _check(
            num_bytes <= self.num_nvl_bytes, f"combine needs {num_bytes} buffer bytes > {self.num_nvl_bytes}"
        )

        # barrier, reset the queue heads / tails, and patch send_head for skipped tokens
        run_launcher(
            launch_cached_notify_combine,
            args.send_head,
            self.buffer_ptrs,
            self.barrier_ptrs,
            args.num_recv_tokens,
            self.rank,
            num_ranks,
            num_channels,
            num_channels * num_ranks * 2,
            launch_stream,
        )
        if args.num_recv_tokens > 0 or args.num_tokens > 0:
            dummy_f32 = args.rank_prefix_matrix.view(torch.float32)
            run_launcher(
                launch_combine,
                args.recv_x,
                args.recv_topk_weights if args.recv_topk_weights is not None else dummy_f32,
                args.x,
                args.topk_weights if args.topk_weights is not None else dummy_f32,
                args.bias_0 if args.bias_0 is not None else args.x,
                args.bias_1 if args.bias_1 is not None else args.x,
                args.src_idx,
                args.rank_prefix_matrix,
                args.channel_prefix_matrix,
                args.send_head,
                self.buffer_ptrs,
                args.num_recv_tokens,
                self.rank,
                num_ranks,
                num_channels,
                args.hidden,
                args.x.element_size(),
                args.num_topk,
                config.num_max_nvl_chunked_send_tokens,
                config.num_max_nvl_chunked_recv_tokens,
                args.bias_0 is not None,
                args.bias_1 is not None,
                launch_stream,
            )


# ── V2: direct writes into fixed slots ───────────────────────────────────────

# the widest top-k index the dispatch takes (int64)
_V2_TOPK_IDX_BYTES = 8


def v2_heap_bytes(num_max_tokens_per_rank: int, num_ranks: int, hidden_bytes: int, num_topk: int) -> int:
    """Heap bytes the V2 backend needs when no rank sends more than ``num_max_tokens_per_rank`` tokens:
    the dispatch region of a rank may receive every rank's tokens, and the combine region holds each of
    its own tokens coming back from every rank. ``hidden_bytes`` is the bf16 row; an fp8 row with its
    scales is smaller."""
    _check(num_max_tokens_per_rank > 0, "the V2 heap is sized from the maximum number of tokens per rank")
    rows = num_max_tokens_per_rank * num_ranks
    _check(
        rows * 4 <= COMBINE_FLAGS_BYTES,
        f"V2 takes at most {COMBINE_FLAGS_BYTES // 4} tokens x ranks, got {rows}",
    )
    dispatch_row = hidden_bytes + dispatch_v2_meta_bytes(num_topk, _V2_TOPK_IDX_BYTES, 0)
    row = max(dispatch_row, combine_v2_slot_bytes(hidden_bytes, num_topk))
    # a region starts 16-byte aligned (each half has one, or two: the SDMA / host copy combine's rows, then
    # their weights, or the host copy dispatch's rows, then their metadata); halves are whole 4 KiB pages
    half = -(-(rows * row + 32) // 4096) * 4096
    num_bytes = DATA_OFFSET + 2 * half
    for packed in (False, True):
        assert dispatch_v2_layout(num_bytes, hidden_bytes, num_topk, _V2_TOPK_IDX_BYTES, 0, packed)[1] >= rows
        assert combine_v2_layout(num_bytes, hidden_bytes, num_topk, packed)[1] >= rows
    return num_bytes


class FlyDSLIntranodeV2Runtime(FlyDSLIntranodeRuntime):
    """``v2``: the V2 kernels of ``intranode_v2_kernel``, direct writes into fixed slots
    instead of channel rings. Its outputs match V1's; its handles are its own (``send_head`` holds
    stream indices, and a channel is one block, ``num_sms`` of them). With ``sdma`` (``V2SdmaConfig``) the
    combine's rows to the other ranks move with the SDMA engines (and the dispatch's, if it sets
    ``dispatch_chunk_rows``), and every launch that uses them has to be on one stream
    (``v2_sdma.V2SdmaQueues.check_stream``). With ``host_copy`` the host moves the rows with batched copy-engine
    copies (see ``intranode_v2_kernel``): the dispatches with worst-case receive, and every combine."""

    FULL_RANK_MATRIX = True

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_nvl_bytes: int,
        comm_stream: torch.cuda.Stream,
        sdma: Optional[V2SdmaConfig] = None,
        host_copy: bool = False,
    ) -> None:
        # V2 moves rows with TDM, which gfx942 / gfx950 lack; its non-TDM path has never run there
        _check(
            default_intranode_backend() != "v1",
            f"DeepEP v2 does not run on {' / '.join(CPP_DEEPEP_ARCHS)}; "
            f"leave intranode_backend unset, which takes this GPU's '{default_intranode_backend()}'",
        )
        self.sdma_config = checked_v2_sdma_config(sdma)
        super().__init__(group, num_nvl_bytes, comm_stream)
        self._batch_copy_fn = _hip_batch_copy() if host_copy else None
        if host_copy:
            # every rank moves its rows the same way, or a receiver waits for counts its peers raise elsewhere
            able = [None] * self.num_ranks
            dist.all_gather_object(able, self._batch_copy_fn is not None, group=self.group)
            if all(able):
                self.host_copy = True
                # rows per source of the worst-case dispatches so far (0: none yet, -1: not all alike)
                self._worst_stride = 0
                self._host_ptrs = self.buffer_ptrs.tolist()
                # the landed counts a dispatch writes when it has no rows (a pinned slot per dispatch epoch)
                self._landed_ring = torch.zeros(MAX_EPOCH + 1, dtype=torch.int64, pin_memory=True)
            else:
                warnings.warn(
                    "DeepEP v2 host copy needs hipExtMemcpyBatchAsync on every rank; using the kernels' copies"
                )

    def _init_state(self) -> None:
        _check(self.num_nvl_bytes > DATA_OFFSET, f"the V2 heap needs more than {DATA_OFFSET} bytes")
        # the combine's row flags hold epochs, which start at 1
        self.symm.get_buffer(
            self.rank, ((DATA_OFFSET - META_BYTES) // 4,), torch.int32, META_BYTES // 4
        ).zero_()
        self.dispatch_epoch = 0
        self.combine_epoch = 0
        # the combine's reduce queue; it only ever grows, each combine claims from where the
        # previous one left it
        self.reduce_counter = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.reduce_grabs = 0
        # a combine may push into a peer's combine region only once that peer is done reducing
        # the previous combine: the notify of a dispatch in between is a barrier that ensures it
        self.combine_needs_barrier = False
        # V2SdmaConfig: the engines carry the rows to the peers, through a pool with a queue per peer,
        # whose address the kernels find behind the heaps in their pointer table
        self.sdma = None
        self.kernel_ptrs = self.buffer_ptrs
        if self.sdma_config.enabled:
            _check(
                1 < self.num_ranks <= SDMA_MAX_RANKS,
                f"DeepEP v2 SDMA takes 2 to {SDMA_MAX_RANKS} ranks (a warp of one block per peer), "
                f"got {self.num_ranks}",
            )
            device = torch.cuda.current_device()
            # an engine is chosen from the KFD nodes of both ends; and every rank has to run the same
            # SDMA kernels, or a receiver waits for flags its peers raise elsewhere
            mine = (kfd_node(device), tuple(self.sdma_config))
            ranks = [None] * self.num_ranks
            dist.all_gather_object(ranks, mine, group=self.group)
            _check(
                all(config == mine[1] for _, config in ranks),
                "the DeepEP v2 SDMA settings (Buffer's v2_sdma, as (combine, dispatch) chunk rows) "
                f"differ between ranks: {[config for _, config in ranks]}",
            )
            nodes = [node for node, _ in ranks]
            # queue p serves the p-th peer: the ranks in order, without our own
            self.sdma = v2_sdma_queues(
                device, [nodes[p + (p >= self.rank)] for p in range(self.num_ranks - 1)]
            )
            queues = torch.tensor(
                [self.sdma.device_queues], dtype=torch.int64, device=self.buffer_ptrs.device
            )
            self.kernel_ptrs = torch.cat([self.buffer_ptrs, queues])
            assert self.kernel_ptrs.numel() == v2_sdma_table_words(self.num_ranks)

    @staticmethod
    def _check_not_capturing() -> None:
        # a V2 launch takes host state that every call advances (the epoch its flags carry, the base of
        # the reduce queue): a graph replay would rerun the old values and take stale flags as fresh
        _check(
            not torch.cuda.is_current_stream_capturing(),
            "DeepEP v2 cannot be captured in a CUDA graph: each call advances host-side epochs; "
            "to capture the MoE token exchange on MI455X, use the all-to-all (RCCL) token dispatcher",
        )

    def _num_channels(self, config) -> int:
        self._check_not_capturing()
        return config.num_sms

    def _notify_memset_ints(self, num_channels: int) -> int:
        # V2 has no channel queues to reset
        return 0

    def _host_copy_stride(self, args: _DispatchArgs) -> int:
        """The rows per source when this dispatch moves its rows with host copies (source ``s`` at
        ``[s * stride, ...)`` on every rank), else 0. A dispatch with worst-case receive takes
        ``num_worst_tokens // num_ranks``. A cached one (a combine's backward, no top-k) takes it from the
        dispatches before it: every rank runs the same dispatches, so every rank decides alike when all of them
        had worst-case receive with one stride and this one receives that many rows."""
        if not self.host_copy:
            return 0
        if args.topk_idx is None:
            stride = self._worst_stride
            if stride <= 0 or args.num_recv_tokens != stride * self.num_ranks or args.num_tokens > stride:
                return 0
            return stride
        if args.num_worst_tokens <= 0:
            self._worst_stride = -1
            return 0
        stride = args.num_worst_tokens // self.num_ranks
        _check(
            args.num_tokens <= stride,
            f"DeepEP v2 host copy: {args.num_tokens} tokens > num_worst_tokens / num_ranks = {stride}",
        )
        self._worst_stride = stride if self._worst_stride in (0, stride) else -1
        return stride

    def _launch_dispatch(self, args: _DispatchArgs, launch_stream: torch.cuda.Stream) -> None:
        stride = self._host_copy_stride(args)
        host_copy = stride > 0
        if host_copy:
            # the kernels and _copy_x take the rows per source from num_worst_tokens
            args = args._replace(num_worst_tokens=stride * self.num_ranks)
        layout, capacity = dispatch_v2_layout(
            self.num_nvl_bytes,
            args.hidden_bytes,
            args.num_topk,
            args.topk_idx_bytes,
            args.num_scales,
            host_copy,
        )
        _check(
            args.num_recv_tokens <= capacity,
            f"V2 dispatch receives {args.num_recv_tokens} tokens > the heap's {capacity}; raise num_nvl_bytes",
        )
        _check(
            (args.num_tokens + args.num_channels - 1) // args.num_channels < TAIL_DONE_BIT,
            f"V2 dispatch takes fewer than {TAIL_DONE_BIT} tokens per channel",
        )
        if self.sdma_config.dispatch_chunk_rows:
            self.sdma.check_stream(launch_stream)
            # a landed count covers a source's whole stream to a rank
            _check(
                args.num_tokens < TAIL_DONE_BIT, f"V2 SDMA dispatch takes fewer than {TAIL_DONE_BIT} tokens"
            )
        self.dispatch_epoch = self.dispatch_epoch % MAX_EPOCH + 1
        self.combine_needs_barrier = False
        if host_copy:
            _check(
                args.num_worst_tokens <= capacity,
                f"DeepEP v2 host copy: {args.num_worst_tokens} worst-case rows > the heap's {capacity}",
            )
            self._copy_x(args, layout, launch_stream)
        dummy_i32 = args.rank_prefix_matrix
        dummy_f32 = dummy_i32.view(torch.float32)
        # the other tensors' layouts follow from the checks and these values (a top-k tensor's
        # unit-stride axis from num_topk, the received scales' from num_scales)
        key = (
            launch_dispatch_v2,
            self.num_ranks,
            args.num_channels,
            args.hidden_bytes,
            args.num_topk,
            args.num_experts,
            args.num_scales,
            args.topk_idx_bytes,
            self.num_nvl_bytes,
            self.sdma_config.dispatch_chunk_rows,
            host_copy,
            args.topk_idx is None,
            _layout_key(args.x_scales),
        )
        self._launch(
            key,
            launch_dispatch_v2,
            args.recv_x.view(torch.uint8),
            args.recv_x_scales if args.recv_x_scales is not None else dummy_i32,
            args.recv_src_idx,
            args.recv_topk_idx if args.recv_topk_idx is not None else dummy_i32,
            args.recv_topk_weights if args.recv_topk_weights is not None else dummy_f32,
            args.recv_channel_prefix_matrix,
            args.send_head,
            args.x.view(torch.uint8),
            args.x_scales if args.x_scales is not None else dummy_i32,
            args.topk_idx if args.topk_idx is not None else dummy_i32,
            args.topk_weights if args.topk_weights is not None else dummy_f32,
            args.is_token_in_rank_u8,
            args.channel_prefix_matrix,
            args.rank_prefix_matrix,
            self.kernel_ptrs,
            args.num_tokens,
            args.num_worst_tokens,
            args.scale_token_stride,
            args.scale_hidden_stride,
            self.rank,
            self.dispatch_epoch,
            self.num_ranks,
            args.num_channels,
            args.hidden_bytes,
            args.num_topk,
            args.num_experts,
            args.num_scales,
            args.topk_idx_bytes,
            self.num_nvl_bytes,
            self.sdma_config.dispatch_chunk_rows,
            host_copy,
            launch_stream,
        )

    def _launch_combine(self, args: _CombineArgs, launch_stream: torch.cuda.Stream) -> None:
        num_ranks, num_recv_tokens, num_channels = self.num_ranks, args.num_recv_tokens, args.num_channels
        chunk_rows = self.sdma_config.combine_chunk_rows
        host_copy = self.host_copy
        layout, capacity = combine_v2_layout(
            self.num_nvl_bytes, args.hidden_bytes, args.num_topk, chunk_rows > 0 or host_copy
        )
        if host_copy:
            _check(
                num_recv_tokens * num_ranks * 4 * HOST_COPY_FLAG_WORDS
                <= COMBINE_FLAGS_BYTES - COMBINE_DONE_BYTES,
                f"DeepEP v2 host copy: a combine of {num_recv_tokens} tokens needs more flag bytes",
            )
        elif chunk_rows:
            self.sdma.check_stream(launch_stream)
            # a chunk's rows are one copy of i32 bytes, cut into packets
            _check(
                chunk_rows * args.hidden_bytes < 2**31 - SDMA_MAX_COPY_BYTES,
                f"V2SdmaConfig.combine_chunk_rows={chunk_rows} is too large for "
                f"{args.hidden_bytes}-byte rows",
            )
        # a token comes back from at most every rank
        _check(
            num_recv_tokens * num_ranks <= capacity,
            f"V2 combine may receive {num_recv_tokens * num_ranks} rows > the heap's {capacity}; "
            "raise num_nvl_bytes",
        )
        _check(
            num_recv_tokens * num_ranks * 4 <= COMBINE_FLAGS_BYTES,
            f"V2 combine of {num_recv_tokens} tokens needs more than {COMBINE_FLAGS_BYTES} flag bytes",
        )
        self.combine_epoch = self.combine_epoch % (2**31 - 1) + 1
        grab_base = self.reduce_grabs
        self.reduce_grabs += combine_v2_grabs(num_recv_tokens, num_channels)
        if self.combine_needs_barrier:
            self._launch(
                (launch_barrier, num_ranks),
                launch_barrier,
                self.barrier_ptrs,
                self.rank,
                num_ranks,
                launch_stream,
            )
        self.combine_needs_barrier = True
        if host_copy:
            self._copy_combine(args, layout, launch_stream)
        dummy_f32 = args.rank_prefix_matrix.view(torch.float32)
        key = (
            launch_combine_v2,
            num_ranks,
            num_channels,
            args.hidden,
            args.x.dtype,
            args.num_topk,
            args.bias_0 is not None,
            args.bias_1 is not None,
            self.num_nvl_bytes,
            chunk_rows,
            host_copy,
            args.topk_weights is None,
        )
        self._launch(
            key,
            launch_combine_v2,
            args.recv_x,
            args.recv_topk_weights if args.recv_topk_weights is not None else dummy_f32,
            args.x,
            args.topk_weights if args.topk_weights is not None else dummy_f32,
            args.bias_0 if args.bias_0 is not None else args.x,
            args.bias_1 if args.bias_1 is not None else args.x,
            args.rank_prefix_matrix,
            args.send_head,
            self.kernel_ptrs,
            self.reduce_counter,
            args.num_tokens,
            num_recv_tokens,
            self.rank,
            self.combine_epoch,
            _as_i32(grab_base),
            num_ranks,
            num_channels,
            args.hidden,
            args.x.element_size(),
            args.num_topk,
            args.bias_0 is not None,
            args.bias_1 is not None,
            self.num_nvl_bytes,
            chunk_rows,
            host_copy,
            launch_stream,
        )

    # ── host copy ────────────────────────────────────────────────────────────

    def _batch_copy(self, entries, stream: torch.cuda.Stream, what: str) -> None:
        """``entries`` of (dst, src, bytes, signal address or 0, signal value) as one hipExtMemcpyBatchAsync on
        the copy engines, in stream order; a signal writes its 8-byte value once its copy is done."""
        n = len(entries)
        if n == 0:
            return
        dsts = (ctypes.c_void_p * n)(*[e[0] for e in entries])
        srcs = (ctypes.c_void_p * n)(*[e[1] for e in entries])
        sizes = (ctypes.c_size_t * n)(*[e[2] for e in entries])
        signals = (_HipExtMemcpySignal * n)()
        for i, e in enumerate(entries):
            if e[3]:
                signals[i].addr = e[3]
                signals[i].data = e[4]
                signals[i].signalOp = _HIP_EXT_MEMCPY_SIGNAL_WRITE
        attrs = (_HipExtMemcpyAttributes * 1)()
        attrs[0].srcAccessOrder = _HIP_MEMCPY_SRC_ACCESS_ORDER_STREAM
        attrs[0].flags = _HIP_MEMCPY_FLAG_EXT_PREFER_CE
        attr_idxs = (ctypes.c_size_t * 1)(0)
        rc = self._batch_copy_fn(
            dsts,
            srcs,
            sizes,
            None,
            None,
            signals if any(e[3] for e in entries) else None,
            n,
            attrs,
            attr_idxs,
            1,
            ctypes.c_void_p(stream.cuda_stream),
        )
        _check(rc == 0, f"DeepEP v2 host copy: hipExtMemcpyBatchAsync ({what}, {n} copies) failed ({rc})")

    def _copy_x(self, args: _DispatchArgs, layout: dict, stream: torch.cuda.Stream) -> None:
        """Our whole x into rows ``[rank * stride, ...)`` of every peer's packed rows region, each copy then raising
        our landed count there to all rows of this dispatch."""
        stride = args.num_worst_tokens // self.num_ranks
        landed = (self.dispatch_epoch << TAIL_EPOCH_SHIFT) | TAIL_ROWS_MASK
        num_bytes = args.num_tokens * args.hidden_bytes
        entries = []
        for s in range(self.num_ranks):
            if s == self.rank:
                continue
            peer = self._host_ptrs[s]
            flag = peer + DISPATCH_LANDED_OFFSET + self.rank * 4 * HOST_COPY_FLAG_WORDS
            if num_bytes > 0:
                dst = peer + layout["x"] + self.rank * stride * args.hidden_bytes
                entries.append((dst, args.x.data_ptr(), num_bytes, flag, landed))
            else:
                self._landed_ring[self.dispatch_epoch] = landed
                entries.append((flag, self._landed_ring.data_ptr() + 8 * self.dispatch_epoch, 8, 0, 0))
        self._batch_copy(entries, stream, "dispatch")

    def _host_rank_prefix(self, rank_prefix_matrix: torch.Tensor) -> list:
        entry = _HOST_RANK_PREFIX.get(rank_prefix_matrix.data_ptr())
        if entry is None:
            if not getattr(self, "_warned_rank_prefix", False):
                warnings.warn(
                    "DeepEP v2 host copy: a combine's rank prefix matrix has no host copy; reading it synchronously"
                )
                self._warned_rank_prefix = True
            return rank_prefix_matrix.cpu().tolist()
        host_matrix, ready = entry
        ready.synchronize()
        return host_matrix.tolist()

    def _copy_combine(self, args: _CombineArgs, layout: dict, stream: torch.cuda.Stream) -> None:
        """Our rows of x for each peer ``s`` (consecutive: ``rank_prefix[s-1][rank]..rank_prefix[s][rank]``) and
        their top-k weights into ``s``'s packed combine regions where our rows start there, in blocks of
        HOST_COPY_CHUNK_ROWS rows: every weights copy first, then every rows copy, which raises its block's
        first flag to this combine's epoch (stream order puts the weights ahead of any flag)."""
        rp = self._host_rank_prefix(args.rank_prefix_matrix)
        me = self.rank

        def prefix(s, r):
            return 0 if s < 0 else rp[s][r]

        w_bytes = args.num_topk * 4
        weights, rows = [], []
        for s in range(self.num_ranks):
            if s == me:
                continue
            begin, end = prefix(s - 1, me), prefix(s, me)
            base = sum(prefix(s, r) - prefix(s - 1, r) for r in range(me))
            peer = self._host_ptrs[s]
            for first in range(begin, end, HOST_COPY_CHUNK_ROWS):
                count = min(HOST_COPY_CHUNK_ROWS, end - first)
                slot = base + first - begin
                if args.topk_weights is not None:
                    weights.append(
                        (
                            peer + layout["topk_weights"] + slot * w_bytes,
                            args.topk_weights.data_ptr() + first * w_bytes,
                            count * w_bytes,
                            0,
                            0,
                        )
                    )
                rows.append(
                    (
                        peer + layout["x"] + slot * args.hidden_bytes,
                        args.x.data_ptr() + first * args.hidden_bytes,
                        count * args.hidden_bytes,
                        peer + COMBINE_FLAGS_OFFSET + slot * 4 * HOST_COPY_FLAG_WORDS,
                        self.combine_epoch,
                    )
                )
        self._batch_copy(weights, stream, "combine weights")
        self._batch_copy(rows, stream, "combine rows")
