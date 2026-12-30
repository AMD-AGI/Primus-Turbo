###############################################################################
# Copyright (c) 2025 DeepSeek. All rights reserved.
#
# Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# The host flow is Buffer::intranode_dispatch / intranode_combine of csrc/pytorch/deep_ep/deep_ep.cpp
# and Buffer.dispatch / combine of primus_turbo/pytorch/deep_ep/buffer.py (upstream revision cacd0a7a),
# ported from DeepEP (https://github.com/deepseek-ai/DeepEP).
#
# See LICENSE for license information.
###############################################################################

"""The DeepEP intranode (V1) dispatch and combine on the HIP kernels of this Cell.

``Context`` is the state the kernels share between calls and with the peers: made by the entry ``context``
(``src/bind.py``) for a process group, collectively, and released by ``Context.destroy()``, collectively. The
entries ``dispatch`` and ``combine`` take it first; their other arguments and results are those of main's
``Buffer.dispatch`` / ``Buffer.combine`` on one node, but for the event (an ``EventHandle`` or ``None``, not an
``EventOverlap``).
"""

import contextlib
from typing import Optional

import torch
import torch.distributed as dist

from .config import combine_config, dispatch_config

KERNEL = "ep_dispatch_combine/generic/deepep_intranode_hip"
NUM_MAX_NVL_PEERS = 8
NUM_MAX_LOCAL_EXPERTS = 1024  # configs.h
NOTIFY_THREADS = 128  # notify_dispatch: a rank's local experts and the ranks each fit one block
WARP_SIZE = 64
COMBINE_WARPS = 16  # combine: kNumThreads / kWarpSize; one warp moves the queue heads

# What the tests cover; the entries refuse the rest (README rule 4). main also runs 8 ranks.
RANKS = (2, 4)
MAX_TOPK = 8
MAX_LOCAL_EXPERTS = 128
X_DTYPES = (torch.bfloat16, torch.float32, torch.float8_e4m3fn)  # dispatch; fp8 comes with fp32 scales
COMBINE_DTYPES = {torch.bfloat16: 0, torch.float32: 1}
# messages formatted once: a call formats nothing unless it is refused
_LOCAL_EXPERTS_MSG = f"1 to {MAX_LOCAL_EXPERTS} experts per rank"
_TOPK_MSG = f"1 to {MAX_TOPK} experts per token"
_X_DTYPES_MSG = f"x is one of {X_DTYPES}"
_RING_MSG = f"config's NVL chunked recv tokens >= send tokens + {COMBINE_WARPS - 2} (a smaller ring can deadlock)"


def _current_raw_stream(device: int) -> int:
    """The handle of the caller's current stream on ``device`` (torch's own accessor, which Triton uses too)."""
    return torch._C._cuda_getCurrentRawStream(device)


def _refuse(cond: bool, msg: str) -> None:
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
    """The NVL buffer of one rank of an intranode group, open to its peers. Collective to make and to destroy:
    every rank of ``group`` calls both, on its own GPU (the current device). ``comm_stream`` is where the
    kernels run (a new high-priority stream by default, as the C++ Buffer took one from the pool);
    ``force_current_stream`` runs them on the caller's current stream instead (main's
    ``PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM=1``)."""

    def __init__(
        self,
        api,
        group: dist.ProcessGroup,
        num_nvl_bytes: int,
        comm_stream: Optional[torch.cuda.Stream] = None,
        force_current_stream: bool = False,
    ) -> None:
        self.api = api
        self.handle = None
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        _refuse(self.num_ranks in RANKS, f"a group of {' or '.join(map(str, RANKS))} ranks, not {self.num_ranks}")
        _refuse(
            isinstance(num_nvl_bytes, int) and 0 < num_nvl_bytes < 2**31 and num_nvl_bytes % 128 == 0,
            "num_nvl_bytes is positive, a multiple of 128 and below 2^31",
        )
        self.num_nvl_bytes = num_nvl_bytes
        self.device = torch.cuda.current_device()
        self.comm_stream = torch.cuda.Stream(priority=-1) if comm_stream is None else comm_stream
        self.force_current_stream = bool(force_current_stream)
        self.comm_handle = self.comm_stream.cuda_stream
        handle, ipc_handle = api.create(num_nvl_bytes, self.comm_stream.cuda_stream)
        self.comm_stream.synchronize()  # the barrier signals are zero before a peer can reach them
        handles = [None] * self.num_ranks
        dist.all_gather_object(handles, ipc_handle, group=group)
        try:
            api.open(handle, self.rank, self.num_ranks, b"".join(handles))
        except BaseException:
            api.destroy(handle, self.comm_stream.cuda_stream)
            raise
        self.handle = handle
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def destroy(self) -> None:
        """Collective: a barrier with the peers, then the memory is released."""
        if self.handle is not None:
            torch.cuda.synchronize()
            handle, self.handle = self.handle, None
            self.api.destroy(handle, self.comm_stream.cuda_stream)

    def _check_open(self) -> None:
        _refuse(self.handle is not None, "the context was destroyed")
        _refuse(torch.cuda.current_device() == self.device, "call on the device the context was made on")

    # -- stream plumbing (Buffer::maybe_fork_stream / maybe_join_stream) --------------------------
    # The launch stream waits for the caller's (the fork) at the first launch of a call, the caller's for the
    # launch stream (the join) after the last one; the C functions do both with the context's two events.

    def _fork(self, previous_event, async_finish: bool, allocate_on_comm_stream: bool):
        """``(compute, launch, fork, cross)``: the raw handles of the caller's and the launch stream (0 is the null
        stream), whether the first launch waits for the caller's stream, and whether the outputs are allocated on the
        launch stream."""
        compute = _current_raw_stream(self.device)
        if self.force_current_stream:
            return compute, compute, 0, False
        fork = 1
        if previous_event is not None:
            self.comm_stream.wait_event(previous_event.event)
            fork = 0
        if allocate_on_comm_stream:
            _refuse(previous_event is not None and async_finish, "allocate_on_comm_stream needs previous_event + async")
        return compute, self.comm_handle, fork, allocate_on_comm_stream

    def _finish(self, compute, launch, cross, async_finish, tensors):
        """The event of an async call (and the tensors recorded on the launch stream), else None: the join was the
        last launch's."""
        if not async_finish:
            return None
        launch_stream = self.comm_stream if launch != compute else torch.cuda.current_stream(self.device)
        event = EventHandle(launch_stream)
        compute_stream = torch.cuda.current_stream(self.device) if cross else None
        for t in tensors:
            if t is not None:
                t.record_stream(launch_stream)
                if cross:
                    t.record_stream(compute_stream)
        return event

    def _alloc_stream(self, cross):
        # allocations follow the launch stream only for allocate_on_comm_stream
        return torch.cuda.stream(self.comm_stream) if cross else contextlib.nullcontext()

    # -- dispatch (Buffer::intranode_dispatch) ------------------------------------------------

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
        # a channel is two blocks: even ones send, odd ones receive
        _refuse(config.num_sms % 2 == 0 and config.num_sms >= 2, "config.num_sms is even and positive")
        num_channels = config.num_sms // 2
        _refuse(
            0 < config.num_max_nvl_chunked_send_tokens < config.num_max_nvl_chunked_recv_tokens,
            "0 < config's NVL chunked send tokens < its recv tokens (a smaller ring never frees a chunk)",
        )
        i32 = torch.int32
        if cached_mode:
            _refuse(cached_channel_prefix_matrix is not None, "cached mode needs the channel prefix matrix")
            for m, cols in ((cached_rank_prefix_matrix, num_ranks), (cached_channel_prefix_matrix, num_channels)):
                _refuse(m.dtype == i32 and m.is_contiguous() and tuple(m.shape) == (num_ranks, cols), "the handle")
        else:
            _refuse(num_tokens_per_rank is not None and num_tokens_per_expert is not None, "the layout counts")
            _refuse(num_tokens_per_rank.dtype == i32 and num_tokens_per_expert.dtype == i32, "int32 counts")
            _refuse(num_tokens_per_expert.dim() == 1 and num_tokens_per_expert.is_contiguous(), "num_tokens_per_expert")
            _refuse(num_tokens_per_expert.size(0) % num_ranks == 0, "num_experts a multiple of the ranks")
            _refuse(0 < num_tokens_per_expert.size(0) // num_ranks <= MAX_LOCAL_EXPERTS, _LOCAL_EXPERTS_MSG)
            _refuse(
                num_tokens_per_rank.dim() == 1
                and num_tokens_per_rank.is_contiguous()
                and num_tokens_per_rank.size(0) == num_ranks,
                "num_tokens_per_rank is [num_ranks]",
            )
        _refuse(isinstance(x, torch.Tensor) and x.is_cuda and x.device.index == self.device, "x on the context's GPU")
        _refuse(x.dim() == 2 and x.is_contiguous(), "x is a contiguous 2-D tensor")
        _refuse(x.dtype in X_DTYPES, _X_DTYPES_MSG)
        _refuse((x.size(1) * x.element_size()) % 16 == 0, "a row of x is a multiple of 16 bytes")
        _refuse(is_token_in_rank.dtype == torch.bool and is_token_in_rank.is_contiguous(), "is_token_in_rank")
        _refuse(tuple(is_token_in_rank.shape) == (x.size(0), num_ranks), "is_token_in_rank is [num_tokens, num_ranks]")
        _refuse(expert_alignment >= 1 and num_worst_tokens >= 0, "expert_alignment >= 1, num_worst_tokens >= 0")

        num_tokens, hidden = x.shape
        num_experts = 0 if cached_mode else num_tokens_per_expert.size(0)
        num_local_experts = num_experts // num_ranks

        num_topk = 0
        _refuse((topk_idx is None) == (topk_weights is None), "topk_idx and topk_weights come together")
        if topk_idx is not None:
            num_topk = topk_idx.size(1)
            _refuse(num_experts > 0, "top-k needs the layout counts")
            _refuse(topk_idx.dim() == 2 and topk_idx.is_contiguous() and topk_idx.dtype == torch.int64, "topk_idx")
            _refuse(topk_weights.dim() == 2 and topk_weights.is_contiguous(), "topk_weights")
            _refuse(topk_idx.size(0) == num_tokens and topk_weights.size(0) == num_tokens, "top-k rows")
            _refuse(topk_weights.size(1) == num_topk and topk_weights.dtype == torch.float32, "topk_weights")
            _refuse(1 <= num_topk <= MAX_TOPK, _TOPK_MSG)
        _refuse(num_worst_tokens == 0 or topk_idx is not None, "num_worst_tokens needs top-k")
        _refuse(not (cached_mode and topk_idx is not None), "a cached dispatch takes no top-k")

        num_scales = scale_token_stride = scale_hidden_stride = 0
        if x_scales is not None:
            _refuse(x.element_size() == 1, "x_scales comes with an FP8 x")
            _refuse(x_scales.dtype == torch.float32 and x_scales.dim() == 2, "x_scales is a 2-D float32 tensor")
            _refuse(x_scales.size(0) == num_tokens, "x_scales has a row per token")
            num_scales = x_scales.size(1)
            scale_token_stride, scale_hidden_stride = x_scales.stride()
            _refuse(num_scales * scale_hidden_stride < 2**31 - 1, "x_scales' strides")
        else:
            _refuse(x.element_size() != 1, "an FP8 x comes with x_scales")

        hidden_bytes = hidden * x.element_size()
        # the receive buffer, as Buffer::intranode_dispatch checks it
        recv_tokens = num_channels * num_ranks * config.num_max_nvl_chunked_recv_tokens
        needed = (
            num_ranks * num_ranks * 4
            + num_channels * num_ranks * 4 * 4
            + recv_tokens * (hidden_bytes + 4 + num_topk * 8 + num_topk * 4 + 4 * num_scales)
        )
        if needed > self.num_nvl_bytes:
            _refuse(False, f"the dispatch needs {needed} buffer bytes > num_nvl_bytes")

        compute, stream, fork, cross = self._fork(previous_event, async_finish, allocate_on_comm_stream)
        join = int(not async_finish and stream != compute)
        device = x.device
        # to clean: the channels' start / end offsets, heads and tails
        num_memset_int = num_channels * num_ranks * 4
        num_recv_tokens_per_expert_list = []
        with self._alloc_stream(cross):
            if cached_mode:
                num_recv_tokens = cached_num_recv_tokens
                rank_prefix_matrix = cached_rank_prefix_matrix
                channel_prefix_matrix = cached_channel_prefix_matrix
            else:
                rank_prefix_matrix = torch.empty((num_ranks, num_ranks), dtype=i32, device=device)
                channel_prefix_matrix = torch.empty((num_ranks, num_channels), dtype=i32, device=device)
                _refuse(num_ranks * (num_ranks + num_local_experts) * 4 <= self.num_nvl_bytes, "buffer too small")
            # the outputs whose size does not wait for the receive counts
            recv_channel_prefix_matrix = torch.empty((num_ranks, num_channels), dtype=i32, device=device)
            send_head = torch.empty((num_tokens, num_ranks), dtype=i32, device=device)
            if not cached_mode:
                counts = self.api.notify_dispatch(
                    self.handle,
                    num_tokens_per_rank.data_ptr(),
                    num_tokens_per_expert.data_ptr(),
                    num_experts,
                    num_tokens,
                    is_token_in_rank.data_ptr(),
                    channel_prefix_matrix.data_ptr(),
                    rank_prefix_matrix.data_ptr(),
                    num_memset_int,
                    expert_alignment,
                    num_channels,
                    stream,
                    compute,
                    fork,
                    # no CPU sync for num_worst_tokens: the worst case is allocated
                    wait=num_worst_tokens == 0,
                    num_local_experts=num_local_experts,
                )
                if num_worst_tokens > 0:
                    num_recv_tokens = num_worst_tokens
                else:
                    num_recv_tokens, num_recv_tokens_per_expert_list = counts

            recv_x = torch.empty((num_recv_tokens, hidden), dtype=x.dtype, device=device)
            recv_src_idx = torch.empty(num_recv_tokens, dtype=i32, device=device)
            recv_topk_idx = recv_topk_weights = recv_x_scales = None
            if topk_idx is not None:
                recv_topk_idx = torch.empty((num_recv_tokens, num_topk), dtype=topk_idx.dtype, device=device)
                recv_topk_weights = torch.empty((num_recv_tokens, num_topk), dtype=torch.float32, device=device)
            if x_scales is not None:
                recv_x_scales = torch.empty((num_recv_tokens, num_scales), dtype=x_scales.dtype, device=device)

        def ptr(t):
            return 0 if t is None else t.data_ptr()

        # a cached dispatch first copies the rank prefix matrix and clears the queues (cached_notify_dispatch)
        self.api.dispatch(
            self.handle,
            rank_prefix_matrix.data_ptr() if cached_mode else 0,
            num_memset_int,
            recv_x.data_ptr(),
            ptr(recv_x_scales),
            recv_src_idx.data_ptr(),
            ptr(recv_topk_idx),
            ptr(recv_topk_weights),
            recv_channel_prefix_matrix.data_ptr(),
            send_head.data_ptr(),
            x.data_ptr(),
            ptr(x_scales),
            ptr(topk_idx),
            8,
            ptr(topk_weights),
            is_token_in_rank.data_ptr(),
            channel_prefix_matrix.data_ptr(),
            num_tokens,
            num_worst_tokens,
            hidden_bytes // 16,
            num_topk,
            num_experts,
            num_scales,
            scale_token_stride,
            scale_hidden_stride,
            config.num_sms,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens,
            stream,
            compute,
            fork if cached_mode else 0,
            compute,
            join,
        )
        event = self._finish(
            compute,
            stream,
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

    # -- combine (Buffer::intranode_combine) ----------------------------------------------------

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
        _refuse(isinstance(x, torch.Tensor) and x.is_cuda and x.device.index == self.device, "x on the context's GPU")
        _refuse(x.dim() == 2 and x.is_contiguous(), "x is a contiguous 2-D tensor")
        if x.dtype not in COMBINE_DTYPES:
            _refuse(False, f"the combine takes {tuple(COMBINE_DTYPES)}, not {x.dtype}")
        i32 = torch.int32
        _refuse(src_idx.dim() == 1 and src_idx.is_contiguous() and src_idx.dtype == i32, "src_idx")
        _refuse(send_head.dim() == 2 and send_head.is_contiguous() and send_head.dtype == i32, "send_head")
        _refuse(rank_prefix_matrix.is_contiguous() and rank_prefix_matrix.dtype == i32, "rank_prefix_matrix")
        _refuse(channel_prefix_matrix.is_contiguous() and channel_prefix_matrix.dtype == i32, "channel_prefix_matrix")
        _refuse(config.num_sms % 2 == 0 and config.num_sms >= 2, "config.num_sms is even and positive")
        num_channels = config.num_sms // 2
        send, recv = config.num_max_nvl_chunked_send_tokens, config.num_max_nvl_chunked_recv_tokens
        # a reducer warp moves its head only once its token is summed: the published head trails the oldest
        # pending token by up to a token per reducer warp, and the sender needs a whole chunk free past that
        _refuse(0 < send and recv >= send + COMBINE_WARPS - 2, _RING_MSG)
        num_tokens, hidden = x.shape
        num_recv_tokens = send_head.size(0)
        _refuse(src_idx.size(0) == num_tokens and send_head.size(1) == num_ranks, "src_idx / send_head shapes")
        _refuse(tuple(rank_prefix_matrix.shape) == (num_ranks, num_ranks), "rank_prefix_matrix shape")
        _refuse(tuple(channel_prefix_matrix.shape) == (num_ranks, num_channels), "channel_prefix_matrix shape")
        _refuse((hidden * x.element_size()) % 16 == 0, "a row of x is a multiple of 16 bytes")
        _refuse(WARP_SIZE * num_ranks <= 1024, "ranks")

        num_topk = 0
        if topk_weights is not None:
            _refuse(topk_weights.dim() == 2 and topk_weights.is_contiguous(), "topk_weights")
            _refuse(topk_weights.size(0) == num_tokens and topk_weights.dtype == torch.float32, "topk_weights")
            num_topk = topk_weights.size(1)
            _refuse(1 <= num_topk <= MAX_TOPK, _TOPK_MSG)
        for bias in (bias_0, bias_1):
            if bias is not None:
                _refuse(bias.dim() == 2 and bias.is_contiguous() and bias.dtype == x.dtype, "bias")
                _refuse(tuple(bias.shape) == (num_recv_tokens, hidden), "bias is [num_recv_tokens, hidden]")
        needed = num_channels * num_ranks * 4 * 2 + num_channels * num_ranks * recv * (
            hidden * x.element_size() + 4 + num_topk * 4
        )
        if needed > self.num_nvl_bytes:
            _refuse(False, f"the combine needs {needed} buffer bytes > num_nvl_bytes")

        compute, stream, fork, cross = self._fork(previous_event, async_finish, allocate_on_comm_stream)
        join = int(not async_finish and stream != compute)
        recv_topk_weights = None
        with self._alloc_stream(cross):
            if topk_weights is not None:
                recv_topk_weights = torch.empty((num_recv_tokens, num_topk), dtype=torch.float32, device=x.device)
            recv_x = torch.empty((num_recv_tokens, hidden), dtype=x.dtype, device=x.device)

        def ptr(t):
            return 0 if t is None else t.data_ptr()

        # a barrier, the queue heads and tails cleared, send_head patched for skipped tokens
        # (cached_notify_combine); then the combine kernel
        self.api.combine(
            self.handle,
            COMBINE_DTYPES[x.dtype],
            recv_x.data_ptr(),
            ptr(recv_topk_weights),
            x.data_ptr(),
            ptr(topk_weights),
            ptr(bias_0),
            ptr(bias_1),
            src_idx.data_ptr(),
            rank_prefix_matrix.data_ptr(),
            channel_prefix_matrix.data_ptr(),
            send_head.data_ptr(),
            num_tokens,
            num_recv_tokens,
            hidden,
            num_topk,
            config.num_sms,
            send,
            recv,
            stream,
            compute,
            fork,
            compute,
            join,
        )
        event = self._finish(
            compute,
            stream,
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


def _check_context(context) -> None:
    if not isinstance(context, Context):
        _refuse(False, f"the context of this Cell (the entry 'context'), not {type(context)}")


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
    _refuse(isinstance(bias, tuple) and len(bias) == 2, "bias is a tensor or a pair of tensors")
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
        _refuse(topk_idx is None and topk_weights is None, "a cached dispatch takes no top-k")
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
    _refuse(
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

