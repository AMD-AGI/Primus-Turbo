###############################################################################
# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from NVIDIA Megatron-LM (https://github.com/NVIDIA/Megatron-LM),
#   file megatron/core/transformer/moe/fused_a2a.py.
#
# See LICENSE for license information.
###############################################################################

import inspect
import warnings
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Protocol,
    Tuple,
    Type,
    Union,
    runtime_checkable,
)

import torch
import torch.distributed as dist

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)

# =========================================================================
# Buffer configuration
# =========================================================================


@dataclass
class EPBufferConfig:
    """Configuration for EP communication buffer initialization.

    Attributes:
        num_sms: Number of SMs to use in high-throughput kernels.
        dispatch_config: Optional user-provided dispatch config (from offline
            benchmarking). When ``None``, the backend's default for the current
            ``ep_size`` is used (``Buffer.get_dispatch_config(ep_size)``).
        combine_config: Optional user-provided combine config.  Same fallback
            behaviour as *dispatch_config*.
        num_max_tokens_per_rank: Tokens per rank to allocate up front for a
            version whose buffer holds whole batches (DeepEP ``v2``). ``0``
            sizes it from the group's largest first dispatch and grows it
            when a larger dispatch comes, as Megatron does for DeepEP V2.
            Ranks may dispatch different numbers of tokens, but a growth
            waits for every rank to grow; for counts that change per step,
            set this to their maximum.
        v2_sdma: DeepEP ``v2`` peer copies on the SDMA engines (gfx1250,
            experimental): a ``primus_turbo.pytorch.deep_ep.V2SdmaConfig``,
            passed to the in-tree backend's ``Buffer``; ``None`` (default)
            keeps them on the CUs.
        v2_host_copy: DeepEP ``v2``: the host moves the rows with batched copy-engine copies (see
            ``primus_turbo.pytorch.deep_ep.Buffer``); in-tree backend only.
    """

    num_sms: int = 32
    dispatch_config: Any = None
    combine_config: Any = None
    num_max_tokens_per_rank: int = 0
    v2_sdma: Any = None
    v2_host_copy: bool = False


_DEFAULT_BUFFER_CONFIG = EPBufferConfig(
    num_sms=32,
    dispatch_config=None,
    combine_config=None,
)

_buffer_config: EPBufferConfig = _DEFAULT_BUFFER_CONFIG


def set_buffer_global_config(
    num_use_cu: int = 32,
    autotune_config: Optional[tuple] = None,
    num_max_tokens_per_rank: int = 0,
    v2_sdma: Any = None,
    v2_host_copy: bool = False,
) -> None:
    """Store the SM count and optional per-operation configs.

    This is typically called once by the token dispatcher during ``__init__``.

    If a backend has already allocated a buffer against the previous config,
    we *warn* on any actual change: the live buffer is sized to the old config
    and may be referenced by a captured CUDA graph, so silently swapping in a
    new ``num_sms`` would either re-trigger reallocation on the next
    ``_ensure_buffer`` (invalidating the captured pointer) or be ignored
    entirely. Equal configs are a no-op.

    Args:
        num_use_cu: Number of SMs (compute units) for high-throughput kernels.
        autotune_config: Legacy parameter — a ``(dispatch_config, combine_config)``
            tuple obtained from offline benchmarking.  ``None`` means use the
            backend's built-in defaults for the current EP group size.
        num_max_tokens_per_rank: See ``EPBufferConfig``.
        v2_sdma: See ``EPBufferConfig``.
        v2_host_copy: See ``EPBufferConfig``.
    """
    global _buffer_config
    dispatch_cfg, combine_cfg = autotune_config if autotune_config is not None else (None, None)
    new_config = EPBufferConfig(
        num_sms=num_use_cu,
        dispatch_config=dispatch_cfg,
        combine_config=combine_cfg,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        v2_sdma=v2_sdma,
        v2_host_copy=v2_host_copy,
    )
    if new_config != _buffer_config:
        for name, backend in _backend_instances.items():
            if getattr(backend, "_buffer", None) is not None:
                warnings.warn(
                    f"set_buffer_global_config called with a different config after "
                    f"backend '{name}' was already initialized "
                    f"(old={_buffer_config!r}, new={new_config!r}). Previously-captured "
                    "CUDA graphs continue to reference the old buffer; the new config "
                    "only takes effect when the buffer is next reallocated.",
                    stacklevel=2,
                )
                break
    _buffer_config = new_config


# =========================================================================
# EPBackend Protocol
# =========================================================================


@runtime_checkable
class EPBackend(Protocol):
    """Structural (``typing.Protocol``) interface for Expert-Parallel
    communication backends.

    Each backend encapsulates a specific EP library (e.g. in-tree Turbo DeepEP,
    external ``deep_ep``, UCCL-EP, ...) and owns its own buffer lifecycle.
    Adding a new backend is a single-class change plus one
    ``register_ep_backend()`` call — any class that structurally conforms to
    this Protocol is accepted; no explicit inheritance is required.
    """

    @staticmethod
    def is_available() -> bool:
        """Return True if this backend's dependencies are importable."""
        ...

    def init_buffer(
        self,
        group: dist.ProcessGroup,
        hidden_bytes: int,
        config: EPBufferConfig,
    ) -> None:
        """(Re-)create the communication buffer if needed."""
        ...

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        handle: Optional[tuple] = None,
        topk_idx: Optional[torch.Tensor] = None,
        token_weights: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        num_worst_tokens: int = 0,
    ) -> Tuple[
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[Union[List[int], torch.Tensor]],
        Optional[tuple],
    ]:
        """Execute dispatch (layout + send) and return
        ``(recv_x, recv_topk_idx, recv_topk_weights, tokens_per_expert, handle)``.
        """
        ...

    def combine(
        self,
        x: torch.Tensor,
        handle: tuple,
        topk_weights: Optional[torch.Tensor] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Execute combine and return ``(combined_x, combined_topk_weights)``."""
        ...


# =========================================================================
# _DeepEPLikeBackend — shared implementation for DeepEP-compatible backends
# =========================================================================


class _DeepEPLikeBackend:
    """Shared logic for all backends that follow the DeepEP Buffer protocol
    (``get_dispatch_layout`` / ``dispatch`` / ``combine`` / ``set_num_sms`` /
    ``get_dispatch_config`` / ``get_combine_config``).

    This is a plain implementation base class — it does **not** inherit from
    ``EPBackend``. Conformance to the ``EPBackend`` Protocol is checked
    structurally by the type system.

    Subclasses only need to override ``is_available``, ``_get_module``, and
    optionally ``_make_buffer_kwargs`` to supply backend-specific constructor
    arguments.
    """

    def __init__(self) -> None:
        self._buffer = None
        # the largest dispatch seen so far, for buffers that hold whole batches
        self._num_max_tokens = 0
        self._num_topk = 0

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @staticmethod
    def is_available() -> bool:
        """Return True if this backend's dependencies are importable."""
        raise NotImplementedError

    @staticmethod
    def _get_module():
        """Return the Python module that exposes ``Buffer``, ``Config``,
        ``EventHandle``, ``EventOverlap`` (or a compatible ``utils`` sub-module).
        """
        raise NotImplementedError

    def _make_buffer_kwargs(self, group: dist.ProcessGroup, config: EPBufferConfig) -> dict:
        """Extra keyword arguments forwarded to ``BufferClass(group, nvl, rdma, **kwargs)``."""
        return {}

    # ------------------------------------------------------------------
    # EPBackend interface
    # ------------------------------------------------------------------

    def init_buffer(
        self,
        group: dist.ProcessGroup,
        hidden_bytes: int,
        config: EPBufferConfig,
        num_tokens: int = 0,
        num_topk: int = 0,
    ) -> None:
        """``num_tokens`` / ``num_topk`` describe the dispatch about to run (0 when unknown, e.g. for
        combine); backends whose buffer holds whole batches are sized from the largest seen."""
        # Every dispatch and combine calls this: arguments it already sized the current buffer for, with
        # the same config object and SM count, need no second look.
        key = (group, hidden_bytes, num_tokens, num_topk)
        checked = self.__dict__.get("_checked_init")
        if (
            checked is not None
            and checked[0] is self._buffer
            and checked[1] is config
            and checked[2].num_sms == config.num_sms
            and key in checked[3]
        ):
            return
        mod = self._get_module()
        BufferClass = mod.Buffer

        BufferClass.set_num_sms(config.num_sms)

        dispatch_config = config.dispatch_config or BufferClass.get_dispatch_config(group.size())
        combine_config = config.combine_config or BufferClass.get_combine_config(group.size())

        num_nvl_bytes, num_rdma_bytes = 0, 0
        for cfg in (dispatch_config, combine_config):
            num_nvl_bytes = max(
                cfg.get_nvl_buffer_size_hint(hidden_bytes, group.size()),
                num_nvl_bytes,
            )
            try:
                num_rdma_bytes = max(
                    cfg.get_rdma_buffer_size_hint(hidden_bytes, group.size()),
                    num_rdma_bytes,
                )
            except (RuntimeError, AttributeError):
                pass

        token_size_hint = getattr(BufferClass, "get_token_buffer_size_hint", None)
        num_token_bytes = 0
        if token_size_hint is not None:
            self._num_max_tokens = max(self._num_max_tokens, config.num_max_tokens_per_rank, num_tokens)
            self._num_topk = max(self._num_topk, num_topk)
            num_token_bytes = token_size_hint(
                self._num_max_tokens, hidden_bytes, group.size(), self._num_topk
            )
            num_nvl_bytes = max(num_nvl_bytes, num_token_bytes)

        buf_kwargs = self._make_buffer_kwargs(group, config)

        if (
            self._buffer is None
            or not isinstance(self._buffer, BufferClass)
            or self._buffer.group != group
            or self._buffer.num_nvl_bytes < num_nvl_bytes
            or self._buffer.num_rdma_bytes < num_rdma_bytes
        ):
            if self._buffer is not None and self._buffer.group == group:
                if self._buffer.num_nvl_bytes < num_token_bytes:
                    warnings.warn(
                        f"the DeepEP buffer grows for {self._num_max_tokens} tokens per rank and waits for "
                        "every rank of the group to grow it too, which a rank does when it dispatches more "
                        "tokens than its buffer holds; where ranks dispatch different numbers of tokens, "
                        "set_buffer_global_config(num_max_tokens_per_rank=...) allocates up front"
                    )
                # peers may still have kernels writing into this rank's old buffer
                torch.cuda.synchronize()
                dist.barrier(group=group)
            if num_token_bytes > 0:
                # every rank sizes its buffer from the group's largest dispatch: its peers write into it
                agreed = torch.tensor(
                    [self._num_max_tokens, self._num_topk],
                    dtype=torch.int64,
                    device=torch.cuda.current_device(),
                )
                dist.all_reduce(agreed, op=dist.ReduceOp.MAX, group=group)
                self._num_max_tokens, self._num_topk = agreed.tolist()
                num_token_bytes = token_size_hint(
                    self._num_max_tokens, hidden_bytes, group.size(), self._num_topk
                )
                num_nvl_bytes = max(num_nvl_bytes, num_token_bytes)
            self._buffer = BufferClass(group, num_nvl_bytes, num_rdma_bytes, **buf_kwargs)
        checked = self.__dict__.get("_checked_init")
        if checked is None or checked[0] is not self._buffer or checked[1] is not config:
            checked = self._checked_init = (self._buffer, config, BufferClass, set())
        checked[3].add(key)

    # ----- helpers ------------------------------------------------------

    def _get_event_classes(self):
        mod = self._get_module()
        EventOverlapClass = mod.utils.EventOverlap if hasattr(mod, "utils") else mod.EventOverlap
        EventHandleClass = mod.utils.EventHandle if hasattr(mod, "utils") else mod.EventHandle
        return EventOverlapClass, EventHandleClass

    def _new_event(self, EventOverlapClass, EventHandleClass):
        """The event the communication stream waits for before it reads the inputs.

        Recorded on the current stream (DeepEP / Turbo: the no-argument ``EventHandle()``).
        """
        return EventOverlapClass(EventHandleClass())

    def _launches_on_current_stream(self) -> bool:
        """Whether the buffer's kernels run on the caller's current stream (the FlyDSL runtime under
        ``PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM``): then its events and stream records order nothing, and
        an ``async_finish`` call only adds their host time."""
        return getattr(getattr(self._buffer, "intranode_runtime", None), "force_current_stream", False)

    # ----- dispatch / combine -------------------------------------------

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        handle: Optional[tuple] = None,
        topk_idx: Optional[torch.Tensor] = None,
        token_weights: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        num_worst_tokens: int = 0,
    ):
        EventOverlapClass, EventHandleClass = self._get_event_classes()
        buffer = self._buffer
        assert buffer is not None, "init_buffer() must be called before dispatch()"
        if async_finish and self._launches_on_current_stream():
            async_finish = allocate_on_comm_stream = False

        previous_event = self._new_event(EventOverlapClass, EventHandleClass) if async_finish else None

        if handle is None and getattr(buffer, "fuses_dispatch_layout", False):
            assert topk_idx is not None
            assert token_weights is not None
            # the layout comes out of the dispatch's notify kernel: no get_dispatch_layout launch
            (
                recv_x,
                recv_token_indices,
                recv_token_probs,
                tokens_per_expert,
                handle,
                after_event,
            ) = buffer.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=token_weights,
                num_experts=num_experts,
                previous_event=previous_event,
                async_finish=async_finish,
                allocate_on_comm_stream=allocate_on_comm_stream,
                num_worst_tokens=num_worst_tokens,
            )
        elif handle is None:
            assert topk_idx is not None
            assert token_weights is not None
            (
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                num_tokens_per_expert,
                is_token_in_rank,
                event,
            ) = buffer.get_dispatch_layout(
                topk_idx,
                num_experts,
                previous_event=previous_event,
                async_finish=async_finish,
                allocate_on_comm_stream=allocate_on_comm_stream,
            )

            (
                recv_x,
                recv_token_indices,
                recv_token_probs,
                tokens_per_expert,
                handle,
                after_event,
            ) = buffer.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=token_weights,
                num_tokens_per_rank=num_tokens_per_rank,
                num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                is_token_in_rank=is_token_in_rank,
                num_tokens_per_expert=num_tokens_per_expert,
                previous_event=event,
                async_finish=async_finish,
                allocate_on_comm_stream=allocate_on_comm_stream,
                num_worst_tokens=num_worst_tokens,
            )
        else:
            recv_x, recv_token_indices, recv_token_probs, tokens_per_expert, handle, after_event = (
                buffer.dispatch(
                    x,
                    handle=handle,
                    previous_event=previous_event,
                    async_finish=async_finish,
                    allocate_on_comm_stream=allocate_on_comm_stream,
                )
            )

        if async_finish:
            after_event.current_stream_wait()

        return recv_x, recv_token_indices, recv_token_probs, tokens_per_expert, handle

    def combine(
        self,
        x: torch.Tensor,
        handle: tuple,
        topk_weights: Optional[torch.Tensor] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ):
        EventOverlapClass, EventHandleClass = self._get_event_classes()
        buffer = self._buffer
        assert buffer is not None, "init_buffer() must be called before combine()"
        if async_finish and self._launches_on_current_stream():
            async_finish = allocate_on_comm_stream = False

        previous_event = self._new_event(EventOverlapClass, EventHandleClass) if async_finish else None

        combined_x, combined_topk_weights, after_event = buffer.combine(
            x,
            handle=handle,
            topk_weights=None if topk_weights is None else topk_weights.float(),
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
            previous_event=previous_event,
        )

        if async_finish:
            after_event.current_stream_wait()

        return combined_x, combined_topk_weights


# =========================================================================
# Concrete backends
# =========================================================================


class TurboEPBackend(_DeepEPLikeBackend):
    """In-tree Primus-Turbo DeepEP backend (always available)."""

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def _get_module():
        import primus_turbo.pytorch.deep_ep as turbo_ep

        return turbo_ep

    def _make_buffer_kwargs(self, group: dist.ProcessGroup, config: EPBufferConfig) -> dict:
        kwargs = {} if config.v2_sdma is None else {"v2_sdma": config.v2_sdma}
        if config.v2_host_copy:
            kwargs["v2_host_copy"] = True
        return kwargs


class DeepEPBackend(_DeepEPLikeBackend):
    """External ``deep_ep`` package backend (optional)."""

    @staticmethod
    def is_available() -> bool:
        try:
            import deep_ep  # noqa: F401

            return True
        except ImportError:
            return False

    @staticmethod
    def _get_module():
        import deep_ep

        return deep_ep

    def _make_buffer_kwargs(self, group: dist.ProcessGroup, config: EPBufferConfig) -> dict:
        if config.v2_sdma is not None:
            raise ValueError(
                "set_buffer_global_config(v2_sdma=...) takes the in-tree TURBO backend, not deep_ep"
            )
        if config.v2_host_copy:
            warnings.warn(
                "set_buffer_global_config(v2_host_copy=True) takes the in-tree TURBO backend; deep_ep copies"
            )
        BufferClass = self._get_module().Buffer
        try:
            param = inspect.signature(BufferClass).parameters.get("is_intranode")
        except (TypeError, ValueError):
            param = None
        if param is not None and param.default is False:
            # uccl-ep special handle
            return {"is_intranode": group.size() <= 8}
        return {}

    def _new_event(self, EventOverlapClass, EventHandleClass):
        # uccl-ep's no-argument EventHandle() records on the legacy default stream, which does not order
        # the work queued on a non-default current stream; uccl-ep takes the stream to record on.
        # DeepEP's EventHandle takes no argument (TypeError) and records on the current stream.
        try:
            handle = EventHandleClass(torch.cuda.current_stream().cuda_stream)
        except TypeError:
            handle = EventHandleClass()
        return EventOverlapClass(handle)


# =========================================================================
# Backend registry
# =========================================================================

_BACKEND_REGISTRY: Dict[str, Type[EPBackend]] = {
    "TURBO": TurboEPBackend,
    "DEEP_EP": DeepEPBackend,
}

_backend_instances: Dict[str, EPBackend] = {}


def clear_backend_instances():
    """Wipe cached backend singletons.

    Refuses to clear if any backend already has an initialized buffer — that
    buffer may be referenced by a captured CUDA graph or by an in-flight
    dispatch/combine on another stream. Call this only at process start, before
    any dispatch has run (or in tests after explicitly tearing down all
    captured graphs).
    """
    global _backend_instances
    for name, backend in _backend_instances.items():
        if getattr(backend, "_buffer", None) is not None:
            raise RuntimeError(
                f"Refusing to clear EP backend cache: backend '{name}' already has an "
                "initialized buffer. Dropping it now would invalidate buffer pointers "
                "referenced by captured CUDA graphs or in-flight kernels."
            )
    _backend_instances.clear()


def register_ep_backend(name: str, cls: Type[EPBackend]) -> None:
    """Register a new EP backend class (e.g. ``UCCL_EP``)."""
    _BACKEND_REGISTRY[name] = cls


def _get_backend_instance(name: str) -> EPBackend:
    """Lazily create and cache a backend singleton."""
    if name not in _backend_instances:
        if name not in _BACKEND_REGISTRY:
            raise ValueError(f"Unknown EP backend '{name}'. Available: {list(_BACKEND_REGISTRY.keys())}")
        cls = _BACKEND_REGISTRY[name]
        if not cls.is_available():
            raise RuntimeError(
                f"EP backend '{name}' is registered but its dependencies are not "
                f"installed. Please install the required package."
            )
        _backend_instances[name] = cls()
    return _backend_instances[name]


# =========================================================================
# Backend selection
# =========================================================================

_BACKEND_TYPE_TO_NAME: Dict[BackendType, str] = {
    BackendType.TURBO: "TURBO",
    BackendType.DEEP_EP: "DEEP_EP",
}


def _resolve_backend_name() -> str:
    """Determine which EP backend to use.

    Priority (high -> low):
      1. ``GlobalBackendManager`` code-level setting (via ``set_moe_dispatch_combine_backend``)
      2. ``PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND`` env var (supports names beyond ``BackendType``)
      3. Default: ``TURBO``
    """
    user_backend_choice = GlobalBackendManager.get_moe_dispatch_combine_backend(PrecisionType.BF16_FP16_FP32)
    if user_backend_choice is not None and user_backend_choice.backend is not None:
        user_backend = user_backend_choice.backend
        return _BACKEND_TYPE_TO_NAME.get(user_backend, user_backend.name)

    env_val = envs.PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND
    if env_val is not None:
        return env_val.strip().upper()

    return "TURBO"


# =========================================================================
# Utilities
# =========================================================================


def get_hidden_bytes(
    x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
) -> int:
    """Calculate the number of hidden bytes for a tensor.

    Uses at least 2 bytes (bf16 size) so buffers work for both fp8 and bf16
    without reallocation.
    """
    inp = x if isinstance(x, torch.Tensor) else x[0]
    return inp.size(1) * max(inp.element_size(), 2)


def _ensure_buffer(
    group: dist.ProcessGroup,
    hidden_bytes: int,
    backend: EPBackend,
    num_tokens: int = 0,
    num_topk: int = 0,
) -> None:
    """Make sure the backend's buffer is initialized."""
    if _buffer_config is None:
        raise RuntimeError(
            "set_buffer_global_config() must be called before dispatch/combine. "
            "This is typically done by the token dispatcher during __init__."
        )
    if isinstance(backend, _DeepEPLikeBackend):
        backend.init_buffer(group, hidden_bytes, _buffer_config, num_tokens=num_tokens, num_topk=num_topk)
    else:
        backend.init_buffer(group, hidden_bytes, _buffer_config)


# =========================================================================
# Public API — used by ``moe_dispatch_combine.py``
# =========================================================================


def moe_dispatch_impl(
    x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    group: dist.ProcessGroup,
    handle: Optional[tuple] = None,
    topk_idx: Optional[torch.Tensor] = None,
    token_weights: Optional[torch.Tensor] = None,
    num_experts: Optional[int] = None,
    async_finish: bool = False,
    allocate_on_comm_stream: bool = False,
    num_worst_tokens: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
    name = _resolve_backend_name()
    backend = _get_backend_instance(name)
    inp = x if isinstance(x, torch.Tensor) else x[0]
    _ensure_buffer(
        group,
        get_hidden_bytes(x),
        backend,
        num_tokens=inp.size(0),
        num_topk=topk_idx.size(1) if topk_idx is not None else 0,
    )
    return backend.dispatch(
        x,
        handle=handle,
        topk_idx=topk_idx,
        token_weights=token_weights,
        num_experts=num_experts,
        async_finish=async_finish,
        allocate_on_comm_stream=allocate_on_comm_stream,
        num_worst_tokens=num_worst_tokens,
    )


def moe_combine_impl(
    x: torch.Tensor,
    group: dist.ProcessGroup,
    handle: tuple,
    topk_weights: Optional[torch.Tensor] = None,
    async_finish: bool = False,
    allocate_on_comm_stream: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    name = _resolve_backend_name()
    backend = _get_backend_instance(name)
    _ensure_buffer(group, get_hidden_bytes(x), backend)
    return backend.combine(
        x,
        handle=handle,
        topk_weights=topk_weights,
        async_finish=async_finish,
        allocate_on_comm_stream=allocate_on_comm_stream,
    )
