###############################################################################
# Copyright (c) 2025 DeepSeek. All rights reserved.
#
# Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# The host flow mirrors Buffer::intranode_dispatch / intranode_combine in csrc/pytorch/deep_ep/deep_ep.cpp,
# ported from DeepEP (https://github.com/deepseek-ai/DeepEP): FlyDSLIntranodeRuntime and FlyDSLIntranodeV1Runtime of
# primus_turbo/pytorch/deep_ep/flydsl_intranode.py and Buffer.dispatch / combine of
# primus_turbo/pytorch/deep_ep/buffer.py (upstream revision cacd0a7a).
#
# See LICENSE for license information.
###############################################################################

"""The DeepEP intranode V1 dispatch and combine (the channel rings of the HIP kernels) on the FlyDSL kernels.

``context(group, num_nvl_bytes, ...)`` makes the state, a symmetric uncached HIP-IPC heap shared by the ranks of the
group, collectively; ``Context.destroy()`` releases it, collectively. ``dispatch(context, ...)`` and
``combine(context, ...)`` take and return what main's ``Buffer.dispatch`` / ``Buffer.combine`` do on one node, but for
the event (an ``EventHandle`` or ``None``). The handles are those of the HIP kernels.
"""

import contextlib
from typing import Optional

import torch
import torch.distributed as dist

from primus_turbo.common.flydsl.launch_cache.launch_cache import run_launcher

from .config import combine_config, dispatch_config
from .intranode_v1_kernel import (
    combine_buffer_layout,
    combine_min_recv_buffer_tokens,
    dispatch_buffer_layout,
    launch_cached_notify_combine,
    launch_combine,
    launch_dispatch,
)
from .notify_kernel import launch_cached_notify_dispatch, launch_notify_dispatch
from .symm_mem import SymmetricMemory

KERNEL = "ep_dispatch_combine/generic/deepep_intranode_v1_flydsl"
NUM_MAX_NVL_PEERS = 8
NUM_MAX_LOCAL_EXPERTS = 1024

# What the tests cover; the entries refuse the rest (README rule 4). main also runs 8 ranks.
RANKS = (2, 4)
MAX_TOPK = 8
MAX_LOCAL_EXPERTS = 128
X_DTYPES = (torch.bfloat16, torch.float32, torch.float8_e4m3fn)  # dispatch; fp8 comes with fp32 scales
COMBINE_DTYPES = (torch.bfloat16, torch.float32)
# messages formatted once: a call formats nothing unless it is refused
_LOCAL_EXPERTS_MSG = f"1 to {MAX_LOCAL_EXPERTS} experts per rank"
_TOPK_MSG = f"1 to {MAX_TOPK} experts per token"
_X_DTYPES_MSG = f"x is one of {X_DTYPES}"


def _check(cond: bool, msg: str = "") -> None:
    if not cond:
        raise ValueError(f"{KERNEL}: {msg}")


class EventHandle:
    """``deep_ep::EventHandle``: an event recorded on ``stream`` (default: the current stream)."""

    def __init__(self, stream: Optional[torch.cuda.Stream] = None) -> None:
        self.event = torch.cuda.Event()
        self.event.record(torch.cuda.current_stream() if stream is None else stream)

    def current_stream_wait(self) -> None:
        torch.cuda.current_stream().wait_event(self.event)


def capture() -> EventHandle:
    """An event on the current stream, to pass as ``previous_event`` (``Buffer.capture``)."""
    return EventHandle()


class Context:
    """Intranode dispatch / combine on FlyDSL kernels over a symmetric uncached heap (V1: channel rings, a channel
    is a pair of blocks, ``num_sms // 2`` of them). Collective to make and to destroy: every rank of ``group`` calls
    both on its own GPU (the current device). ``comm_stream`` is where the kernels run (a new high-priority stream by
    default); ``force_current_stream`` runs them on the caller's current stream (main's
    ``PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM=1``)."""

    # notify_dispatch fills only this rank's column of the rank prefix matrix, as the HIP kernel
    FULL_RANK_MATRIX = False

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_nvl_bytes: int,
        comm_stream: Optional[torch.cuda.Stream] = None,
        force_current_stream: bool = False,
    ) -> None:
        self.symm = None
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        _check(self.num_ranks in RANKS, f"a group of {' or '.join(map(str, RANKS))} ranks, not {self.num_ranks}")
        _check(isinstance(num_nvl_bytes, int) and num_nvl_bytes > 0, "the FlyDSL intranode backend needs num_nvl_bytes > 0")
        self.num_nvl_bytes = num_nvl_bytes
        self.device = torch.cuda.current_device()
        self.comm_stream = torch.cuda.Stream(priority=-1) if comm_stream is None else comm_stream
        self.force_current_stream = bool(force_current_stream)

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
        torch.cuda.synchronize()
        group.barrier()

    def destroy(self) -> None:
        """Collective: every rank of the group calls it."""
        if self.symm is not None:
            torch.cuda.synchronize()
            # a peer's kernels may still write into this heap (the V1 receivers' queue head updates):
            # free it only once every rank's kernels are done
            dist.barrier(group=self.group)
            self.symm.destroy()
            self.symm = None

    def _check_open(self) -> None:
        _check(self.symm is not None, "the context was destroyed")
        _check(torch.cuda.current_device() == self.device, "call on the device the context was made on")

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
            _check(previous_event is not None and async_finish, "allocate_on_comm_stream needs previous_event + async")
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
    ):
        self._check_open()
        num_ranks, rank = self.num_ranks, self.rank
        cached_mode = cached_rank_prefix_matrix is not None
        _check(config.num_sms % 2 == 0 and config.num_sms >= 2, "config.num_sms is even and positive")
        num_channels = config.num_sms // 2
        _check(
            0 < config.num_max_nvl_chunked_send_tokens < config.num_max_nvl_chunked_recv_tokens,
            "0 < config's NVL chunked send tokens < its recv tokens (a smaller ring never frees a chunk)",
        )
        if cached_mode:
            _check(cached_channel_prefix_matrix is not None, "cached mode needs the channel prefix matrix")
            _check(
                cached_rank_prefix_matrix.dtype == torch.int32 and cached_channel_prefix_matrix.dtype == torch.int32
            )
            _check(tuple(cached_rank_prefix_matrix.shape) == (num_ranks, num_ranks))
            _check(tuple(cached_channel_prefix_matrix.shape) == (num_ranks, num_channels))
            _check(cached_rank_prefix_matrix.is_contiguous() and cached_channel_prefix_matrix.is_contiguous())
        else:
            _check(num_tokens_per_rank is not None and num_tokens_per_expert is not None, "the layout counts")
            _check(num_tokens_per_rank.dtype == torch.int32 and num_tokens_per_expert.dtype == torch.int32)
            _check(num_tokens_per_expert.dim() == 1 and num_tokens_per_expert.is_contiguous())
            _check(num_tokens_per_expert.size(0) % num_ranks == 0, "num_experts a multiple of the ranks")
            _check(0 < num_tokens_per_expert.size(0) // num_ranks <= MAX_LOCAL_EXPERTS, _LOCAL_EXPERTS_MSG)
            _check(num_tokens_per_rank.dim() == 1 and num_tokens_per_rank.is_contiguous())
            _check(num_tokens_per_rank.size(0) == num_ranks)
        _check(isinstance(x, torch.Tensor) and x.is_cuda and x.device.index == self.device, "x on the context's GPU")
        _check(is_token_in_rank.dtype == torch.bool and is_token_in_rank.is_contiguous())
        _check(x.dim() == 2 and x.is_contiguous(), "x must be a contiguous 2D tensor")
        _check(x.dtype in X_DTYPES, _X_DTYPES_MSG)
        _check((x.size(1) * x.element_size()) % 16 == 0, "hidden bytes must be a multiple of 16")
        _check(tuple(is_token_in_rank.shape) == (x.size(0), num_ranks))
        _check(expert_alignment >= 1 and num_worst_tokens >= 0, "expert_alignment >= 1, num_worst_tokens >= 0")

        num_tokens, hidden = x.shape
        hidden_bytes = hidden * x.element_size()
        num_experts = 0 if cached_mode else num_tokens_per_expert.size(0)
        num_local_experts = num_experts // num_ranks

        num_topk = 0
        _check((topk_idx is None) == (topk_weights is None))
        if topk_idx is not None:
            num_topk = topk_idx.size(1)
            _check(num_experts > 0)
            _check(topk_idx.dim() == 2 and topk_idx.is_contiguous() and topk_idx.dtype == torch.int64, "topk_idx")
            _check(topk_weights.dim() == 2 and topk_weights.is_contiguous())
            _check(topk_idx.size(0) == num_tokens and topk_weights.size(0) == num_tokens)
            _check(topk_weights.size(1) == num_topk and topk_weights.dtype == torch.float32)
            _check(1 <= num_topk <= MAX_TOPK, _TOPK_MSG)
        _check(num_worst_tokens == 0 or topk_idx is not None, "num_worst_tokens needs top-k")
        _check(not (cached_mode and topk_idx is not None), "a cached dispatch takes no top-k")
        topk_idx_bytes = topk_idx.element_size() if topk_idx is not None else 8

        num_scales = scale_token_stride = scale_hidden_stride = 0
        if x_scales is not None:
            _check(x.element_size() == 1, "x_scales comes with a 1-byte x")
            _check(x_scales.dtype == torch.float32 and x_scales.dim() == 2, "x_scales is a 2-D float32 tensor")
            _check(x_scales.size(0) == num_tokens)
            num_scales = x_scales.size(1)
            scale_token_stride, scale_hidden_stride = x_scales.stride()
        else:
            _check(x.element_size() != 1, "an FP8 x comes with x_scales")
        _, num_bytes = dispatch_buffer_layout(
            num_ranks,
            num_channels,
            config.num_max_nvl_chunked_recv_tokens,
            hidden_bytes,
            num_topk,
            topk_idx_bytes,
            num_scales,
        )
        if num_bytes > self.num_nvl_bytes:
            _check(False, f"dispatch needs {num_bytes} buffer bytes > {self.num_nvl_bytes}")

        compute_stream, launch_stream, cross = self._fork(previous_event, async_finish, allocate_on_comm_stream)
        device = x.device
        # the channel queues' start / end offsets and heads / tails
        num_memset_int = num_channels * num_ranks * 4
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
                channel_prefix_matrix = torch.empty((num_ranks, num_channels), dtype=torch.int32, device=device)
                recv_counters = torch.empty(1 + num_local_experts, dtype=torch.int32, device=device)
                _check(num_ranks * (num_ranks + num_local_experts) * 4 <= self.num_nvl_bytes, "buffer too small")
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
                else:
                    # the one D2H of the dispatch, like the C++ path's mapped counters
                    host_counters = self.host_counters[: recv_counters.numel()]
                    with torch.cuda.stream(launch_stream):
                        host_counters.copy_(recv_counters, non_blocking=True)
                    self.counters_ready.record(launch_stream)
                    self.counters_ready.synchronize()
                    num_recv_tokens = int(host_counters[0])
                    num_recv_tokens_per_expert_list = host_counters[1:].tolist()

            recv_x = torch.empty((num_recv_tokens, hidden), dtype=x.dtype, device=device)
            recv_src_idx = torch.empty(num_recv_tokens, dtype=torch.int32, device=device)
            recv_channel_prefix_matrix = torch.empty((num_ranks, num_channels), dtype=torch.int32, device=device)
            send_head = torch.empty((num_tokens, num_ranks), dtype=torch.int32, device=device)
            recv_topk_idx = recv_topk_weights = recv_x_scales = None
            if topk_idx is not None:
                recv_topk_idx = torch.empty((num_recv_tokens, num_topk), dtype=topk_idx.dtype, device=device)
                recv_topk_weights = torch.empty((num_recv_tokens, num_topk), dtype=torch.float32, device=device)
            if x_scales is not None:
                recv_x_scales = torch.empty((num_recv_tokens, num_scales), dtype=x_scales.dtype, device=device)

        # the kernel reads optional operands only when their count is non-zero
        dummy_i32 = rank_prefix_matrix
        dummy_f32 = dummy_i32.view(torch.float32)
        run_launcher(
            launch_dispatch,
            recv_x.view(torch.uint8),
            recv_x_scales if recv_x_scales is not None else dummy_i32,
            recv_src_idx,
            recv_topk_idx if recv_topk_idx is not None else dummy_i32,
            recv_topk_weights if recv_topk_weights is not None else dummy_f32,
            recv_channel_prefix_matrix,
            send_head,
            x.view(torch.uint8),
            x_scales if x_scales is not None else dummy_i32,
            topk_idx if topk_idx is not None else dummy_i32,
            topk_weights if topk_weights is not None else dummy_f32,
            is_token_in_rank_u8,
            channel_prefix_matrix,
            self.buffer_ptrs,
            num_tokens,
            num_worst_tokens,
            scale_token_stride,
            scale_hidden_stride,
            rank,
            num_ranks,
            num_channels,
            hidden_bytes,
            num_topk,
            num_experts,
            num_scales,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens,
            topk_idx_bytes,
            launch_stream,
        )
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
        self._check_open()
        num_ranks = self.num_ranks
        _check(isinstance(x, torch.Tensor) and x.is_cuda and x.device.index == self.device, "x on the context's GPU")
        _check(x.dim() == 2 and x.is_contiguous(), "x must be a contiguous 2D tensor")
        if x.dtype not in COMBINE_DTYPES:
            _check(False, f"combine supports bf16 / fp32, got {x.dtype}")
        _check(src_idx.dim() == 1 and src_idx.is_contiguous() and src_idx.dtype == torch.int32)
        _check(send_head.dim() == 2 and send_head.is_contiguous() and send_head.dtype == torch.int32)
        _check(rank_prefix_matrix.is_contiguous() and rank_prefix_matrix.dtype == torch.int32)
        _check(channel_prefix_matrix.is_contiguous() and channel_prefix_matrix.dtype == torch.int32)
        _check(config.num_sms % 2 == 0 and config.num_sms >= 2, "config.num_sms is even and positive")
        num_channels = config.num_sms // 2

        num_tokens, hidden = x.shape
        num_recv_tokens = send_head.size(0)
        _check(src_idx.size(0) == num_tokens and send_head.size(1) == num_ranks)
        _check(tuple(rank_prefix_matrix.shape) == (num_ranks, num_ranks))
        _check(tuple(channel_prefix_matrix.shape) == (num_ranks, num_channels))
        hidden_bytes = hidden * x.element_size()
        _check(hidden_bytes % 16 == 0, "hidden bytes must be a multiple of 16")
        min_recv_tokens = combine_min_recv_buffer_tokens(config.num_max_nvl_chunked_send_tokens)
        if config.num_max_nvl_chunked_recv_tokens < min_recv_tokens:
            _check(
                False,
                f"combine needs num_max_nvl_chunked_recv_tokens >= {min_recv_tokens} "
                f"for {config.num_max_nvl_chunked_send_tokens} send tokens, or it can deadlock",
            )

        num_topk = 0
        if topk_weights is not None:
            _check(topk_weights.dim() == 2 and topk_weights.is_contiguous())
            _check(topk_weights.size(0) == num_tokens and topk_weights.dtype == torch.float32)
            num_topk = topk_weights.size(1)
            _check(1 <= num_topk <= MAX_TOPK, _TOPK_MSG)
        for bias in (bias_0, bias_1):
            if bias is not None:
                _check(bias.dim() == 2 and bias.is_contiguous() and bias.dtype == x.dtype)
                _check(tuple(bias.shape) == (num_recv_tokens, hidden))
        _, num_bytes = combine_buffer_layout(
            num_ranks, num_channels, config.num_max_nvl_chunked_recv_tokens, hidden_bytes, num_topk
        )
        if num_bytes > self.num_nvl_bytes:
            _check(False, f"combine needs {num_bytes} buffer bytes > {self.num_nvl_bytes}")

        compute_stream, launch_stream, cross = self._fork(previous_event, async_finish, allocate_on_comm_stream)
        recv_topk_weights = None
        with self._alloc_stream(launch_stream, cross):
            if topk_weights is not None:
                recv_topk_weights = torch.empty((num_recv_tokens, num_topk), dtype=torch.float32, device=x.device)
            recv_x = torch.empty((num_recv_tokens, hidden), dtype=x.dtype, device=x.device)

        # barrier, reset the queue heads / tails, and patch send_head for skipped tokens
        run_launcher(
            launch_cached_notify_combine,
            send_head,
            self.buffer_ptrs,
            self.barrier_ptrs,
            num_recv_tokens,
            self.rank,
            num_ranks,
            num_channels,
            num_channels * num_ranks * 2,
            launch_stream,
        )
        if num_recv_tokens > 0 or num_tokens > 0:
            dummy_f32 = rank_prefix_matrix.view(torch.float32)
            run_launcher(
                launch_combine,
                recv_x,
                recv_topk_weights if recv_topk_weights is not None else dummy_f32,
                x,
                topk_weights if topk_weights is not None else dummy_f32,
                bias_0 if bias_0 is not None else x,
                bias_1 if bias_1 is not None else x,
                src_idx,
                rank_prefix_matrix,
                channel_prefix_matrix,
                send_head,
                self.buffer_ptrs,
                num_recv_tokens,
                self.rank,
                num_ranks,
                num_channels,
                hidden,
                x.element_size(),
                num_topk,
                config.num_max_nvl_chunked_send_tokens,
                config.num_max_nvl_chunked_recv_tokens,
                bias_0 is not None,
                bias_1 is not None,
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


# -- the entries ----------------------------------------------------------------------------------


def context(group, num_nvl_bytes, *, comm_stream=None, force_current_stream=False):
    """A ``Context`` of ``group`` with a heap of ``num_nvl_bytes`` (collective)."""
    return Context(group, num_nvl_bytes, comm_stream=comm_stream, force_current_stream=force_current_stream)


def _check_context(ctx) -> None:
    if not isinstance(ctx, Context):
        _check(False, f"the context of this Cell (the entry 'context'), not {type(ctx)}")


_DEFAULT_CONFIGS = {}


def _default_config(make, num_ranks):
    """main's default config of a group size, made once (the calls only read it)."""
    config = _DEFAULT_CONFIGS.get((make, num_ranks))
    if config is None:
        config = _DEFAULT_CONFIGS[(make, num_ranks)] = make(num_ranks)
    return config


def _unpack_bias(bias):
    if bias is None:
        return None, None
    if isinstance(bias, torch.Tensor):
        return bias, None
    _check(isinstance(bias, tuple) and len(bias) == 2, "bias is a tensor or a pair of tensors")
    return bias


def dispatch(
    context,
    x,
    handle=None,
    num_tokens_per_rank=None,
    is_token_in_rank=None,
    num_tokens_per_expert=None,
    topk_idx=None,
    topk_weights=None,
    expert_alignment=1,
    num_worst_tokens=0,
    config=None,
    previous_event=None,
    async_finish=False,
    allocate_on_comm_stream=False,
):
    """``Buffer.dispatch`` of main, intranode: ``(recv_x, recv_topk_idx, recv_topk_weights,
    num_recv_tokens_per_expert_list, handle, event)``. ``x`` is a tensor or an ``(fp8 x, scales)`` pair;
    ``handle`` (from an earlier dispatch) makes a cached dispatch without top-k; ``event`` is an
    ``EventHandle`` when ``async_finish``, else ``None``."""
    _check_context(context)
    config = _default_config(dispatch_config, context.num_ranks) if config is None else config
    x, x_scales = x if isinstance(x, tuple) else (x, None)
    if handle is not None:
        _check(topk_idx is None and topk_weights is None, "a cached dispatch takes no top-k")
        rank_prefix_matrix, channel_prefix_matrix, _, recv_src_idx, is_token_in_rank, _ = handle
        recv_x, recv_x_scales, *_, event = context.intranode_dispatch(
            x,
            x_scales,
            None,
            None,
            None,
            is_token_in_rank,
            None,
            recv_src_idx.size(0),
            rank_prefix_matrix,
            channel_prefix_matrix,
            expert_alignment,
            num_worst_tokens,
            config,
            previous_event,
            async_finish,
            allocate_on_comm_stream,
        )
        return (recv_x, recv_x_scales) if x_scales is not None else recv_x, None, None, None, None, event
    _check(
        num_tokens_per_rank is not None and is_token_in_rank is not None and num_tokens_per_expert is not None,
        "a dispatch without a handle takes the layout (num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert)",
    )
    (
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
    ) = context.intranode_dispatch(
        x,
        x_scales,
        topk_idx,
        topk_weights,
        num_tokens_per_rank,
        is_token_in_rank,
        num_tokens_per_expert,
        0,
        None,
        None,
        expert_alignment,
        num_worst_tokens,
        config,
        previous_event,
        async_finish,
        allocate_on_comm_stream,
    )
    handle = (
        rank_prefix_matrix,
        channel_prefix_matrix,
        recv_channel_prefix_matrix,
        recv_src_idx,
        is_token_in_rank,
        send_head,
    )
    return (
        (recv_x, recv_x_scales) if x_scales is not None else recv_x,
        recv_topk_idx,
        recv_topk_weights,
        num_recv_tokens_per_expert_list,
        handle,
        event,
    )


def combine(
    context,
    x,
    handle,
    topk_weights=None,
    bias=None,
    config=None,
    previous_event=None,
    async_finish=False,
    allocate_on_comm_stream=False,
):
    """``Buffer.combine`` of main, intranode: ``(combined_x, combined_topk_weights, event)``; the sum without
    weights of the rows each token sent, plus the biases."""
    _check_context(context)
    config = _default_config(combine_config, context.num_ranks) if config is None else config
    # the second entry of the handle is the sender's channel prefix matrix; the combine takes the receiver's
    rank_prefix_matrix, _, channel_prefix_matrix, src_idx, _, send_head = handle
    bias_0, bias_1 = _unpack_bias(bias)
    return context.intranode_combine(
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
    )
