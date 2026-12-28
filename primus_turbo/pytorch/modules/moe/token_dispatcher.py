###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import warnings
from abc import abstractmethod
from typing import Optional, Tuple

import torch
import torch.distributed as dist

import primus_turbo.common.envs as envs
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.deep_ep import Config, V2SdmaConfig
from primus_turbo.pytorch.kernels.moe.moe_dispatch_combine_impl import (
    clear_backend_instances,
    set_buffer_global_config,
)
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import (
    ZeroEPPool,
    zero_ep_combine_final,
    zero_ep_combine_post,
    zero_ep_dispatch_post,
    zero_ep_dispatch_wait,
)


class TokenDispatcher:
    def __init__(
        self,
        num_experts: int,
        router_topk: int,
        ep_group: dist.ProcessGroup,
        tp_group: Optional[dist.ProcessGroup],
        tp_ep_group: Optional[dist.ProcessGroup],
    ):

        self.ep_size = ep_group.size()
        if tp_group is None and tp_ep_group is None:
            # No-TP: reuse ep_group instead of leaking a per-rank singleton group.
            self.tp_group = None
            self.tp_ep_group = ep_group
            self.tp_size = 1
        else:
            assert tp_group and tp_ep_group, "tp_group or tp_ep_group is None"
            self.tp_group = tp_group
            self.tp_ep_group = tp_ep_group
            self.tp_size = tp_group.size()

        self.ep_group = ep_group
        self.tp_ep_size = self.ep_size * self.tp_size

        assert num_experts % self.ep_size == 0
        self.num_local_experts = num_experts // self.ep_size

        self.tp_expanded_num_experts = num_experts * self.tp_size
        self.router_topk = router_topk * self.tp_size

    def token_dispatch(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        routing_map: Optional[torch.Tensor] = None,
        indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states, probs = self._pre_dispatch(hidden_states, probs, routing_map, indices)
        dispatched_tokens, dispatched_probs = self._exec_dispatch(hidden_states, probs)
        dispatched_input, tokens_per_expert, permuted_probs = self._post_dispatch(
            dispatched_tokens, dispatched_probs
        )
        return dispatched_input, tokens_per_expert, permuted_probs

    def token_combine(self, hidden_states: torch.Tensor):
        output = self._pre_combine(hidden_states)
        combined_tokens = self._exec_combine(output)
        return self._post_combine(combined_tokens)

    @abstractmethod
    def _pre_dispatch(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        routing_map: Optional[torch.Tensor] = None,
        indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def _exec_dispatch(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        raise NotImplementedError

    @abstractmethod
    def _post_dispatch(
        self, hidden_states: torch.Tensor, probs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def _pre_combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def _exec_combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def _post_combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class DeepEPTokenDispatcher(TokenDispatcher):
    """Dispatch tokens to experts (autograd combines gradients on backward).

    ``tokens_per_expert`` always reflects ``pad_multiple`` padding; the host path
    pads DeepEP's already-synced counts to avoid a second device sync.

    Fully nosync / CUDA-graph capturable requires all three:
    ``deepep_num_worst_tokens > 0``, ``permute_max_token_num > 0``,
    ``deepep_use_cuda_num_tokens_per_expert=True``.

    Args:
        deepep_v2_max_tokens: common per-rank upper bound for the MI355X V2 expert-major
            layout. Actual local lengths may vary. Requires explicit v2, single-stream
            BF16 top-8 and one outstanding route. None keeps the usual separate permute.
        expert_capacity_factor: caller must pre-zero probs of routes to drop;
            this class only translates zero-prob into DeepEP's ``-1`` sentinel
            (mirrors Megatron's ``_DeepepManager``; capacity itself is upstream).
        permute_fusion: deprecated; ``moe_permute`` is always fused.
        pad_multiple: pad per-expert permuted count to this multiple
            (set to grouped-GEMM ``BLOCK_M``).
        permute_max_token_num: caller-provided cap removing the sum-item host sync;
            only consulted when DeepEP returns no host counts.
        deepep_use_comm_stream: when False, pin EP kernels to the current stream.
        deepep_num_worst_tokens: ``> 0`` enables worst-case allocation mode.
        deepep_use_cuda_num_tokens_per_expert: keep ``tokens_per_expert`` on device.
        deepep_v2_sdma: DeepEP ``v2`` peer copies on the SDMA engines (gfx1250 and
            gfx950, experimental); ``None`` (default) takes the architecture's
            default. See ``set_buffer_global_config``.
        deepep_intranode_backend: the DeepEP version, ``"v1"`` or ``"v2"``; ``None``
            (default) takes this GPU's one. See ``set_buffer_global_config``.
        permute_backend: ``moe_permute`` / ``moe_unpermute`` backend. TURBO (default) is the
            faster scatter / gather; it skips tokens past the routed count, which is safe
            here because DeepEP receives only routed tokens (worst-case padding rows trail).
    """

    # C++ helper caches the env once per process; first dispatcher wins, later
    # conflicting flags only warn (must not silently swap the cached backend).
    _ep_force_current_stream_locked: bool = False

    def __init__(
        self,
        num_experts: int,
        router_topk: int,
        ep_group: dist.ProcessGroup,
        tp_group: Optional[dist.ProcessGroup] = None,
        tp_ep_group: Optional[dist.ProcessGroup] = None,
        expert_capacity_factor: Optional[float] = None,
        permute_fusion: Optional[bool] = None,
        pad_multiple: int = 0,
        permute_max_token_num: int = -1,
        deepep_async_finish: bool = True,
        deepep_allocate_on_comm_stream: bool = True,
        deepep_use_comm_stream: bool = False,
        deepep_num_use_cu: int = 32,
        deepep_num_worst_tokens: int = 0,
        deepep_use_cuda_num_tokens_per_expert: Optional[bool] = False,
        deepep_autotune_config: Optional[Config] = None,
        deepep_v2_sdma: Optional[V2SdmaConfig] = None,
        deepep_intranode_backend: Optional[str] = None,
        permute_backend: BackendType = BackendType.TURBO,
        *,
        deepep_v2_max_tokens: Optional[int] = None,
    ):
        super().__init__(num_experts, router_topk, ep_group, tp_group, tp_ep_group)

        self._v2_layout = None
        self._check_v2_layout = deepep_intranode_backend == "v2"
        if deepep_v2_max_tokens is not None:
            from primus_turbo.pytorch.deep_ep.v2_expert import _ExpertLayout

            if type(deepep_v2_max_tokens) is not int or not 0 < deepep_v2_max_tokens <= 16384:
                raise ValueError("deepep_v2_max_tokens must be an integer in [1, 16384]")
            if (
                not self._check_v2_layout
                or self.tp_size != 1
                or self.ep_size not in (2, 4, 8)
                or not 8 <= num_experts <= 1024
                or self.router_topk != 8
                or expert_capacity_factor is not None
                or pad_multiple
                or deepep_num_worst_tokens
                or deepep_use_comm_stream
                or deepep_autotune_config is not None
                or deepep_v2_sdma not in (None, V2SdmaConfig(1024, 512))
            ):
                raise ValueError(
                    "deepep_v2_max_tokens needs explicit v2, EP2/4/8, TP1, top-8, "
                    "8-1024 experts, current stream, default MI355X SDMA and no padding or dropping"
                )
            self._v2_layout = _ExpertLayout(self.tp_ep_group, num_experts, deepep_v2_max_tokens)

        if deepep_num_worst_tokens > 0 and not deepep_use_cuda_num_tokens_per_expert:
            raise ValueError(
                "Please set deepep_use_cuda_num_tokens_per_expert=True when use deepep_num_worst_tokens"
            )

        if permute_fusion is not None:
            warnings.warn(
                "`permute_fusion` is deprecated and ignored: moe_permute is always "
                "fused now. Drop the argument to silence this warning.",
                DeprecationWarning,
                stacklevel=2,
            )

        if not deepep_use_comm_stream:
            if DeepEPTokenDispatcher._ep_force_current_stream_locked:
                if not envs.PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM:
                    warnings.warn(
                        "deepep_use_comm_stream=False requested on a later dispatcher, but a "
                        "prior dispatcher already locked the current-stream setting. The C++ "
                        "helper caches the env value once per process — set "
                        "PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM=1 before constructing any dispatcher "
                        "to apply this setting consistently.",
                        stacklevel=2,
                    )
            else:
                if not envs.PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM:
                    clear_backend_instances()
                    envs.set_env("PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM", "1")
                DeepEPTokenDispatcher._ep_force_current_stream_locked = True

        self.capacity_factor = expert_capacity_factor

        self.pad_multiple = pad_multiple
        self.permute_max_token_num = permute_max_token_num
        self.permute_backend = permute_backend

        self.deepep_async_finish = deepep_async_finish
        self.deepep_allocate_on_comm_stream = deepep_allocate_on_comm_stream
        self.deepep_use_cuda_num_tokens_per_expert = deepep_use_cuda_num_tokens_per_expert
        self.deepep_num_worst_tokens = deepep_num_worst_tokens

        if self._v2_layout is None:
            set_buffer_global_config(
                num_use_cu=deepep_num_use_cu,
                autotune_config=deepep_autotune_config,
                v2_sdma=deepep_v2_sdma,
                intranode_backend=deepep_intranode_backend,
            )

    def _pre_dispatch(self, hidden_states, probs, routing_map=None, token_indices=None):
        self.hidden_shape = hidden_states.shape

        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        num_tokens = hidden_states.shape[0]

        layout = self._v2_layout
        if self._check_v2_layout:
            # All users of this V2 entry point agree once, before selecting a protocol.
            # The actual number of rows is deliberately absent from this signature.
            spec = None
            if layout is not None:
                spec = (
                    layout.max_tokens,
                    layout.experts,
                    hidden_states.size(1),
                    hidden_states.dtype,
                    torch.is_grad_enabled() and (hidden_states.requires_grad or probs.requires_grad),
                )
            specs = [None] * self.tp_ep_size
            dist.all_gather_object(specs, spec, group=self.tp_ep_group)
            if len(set(specs)) != 1:
                raise ValueError("DeepEP V2 expert layout settings differ between ranks")
            self._check_v2_layout = False

        # Inputs must be in the pre-TP-expansion expert space; the reshape below
        # replicates across tp_size, so already-expanded inputs silently corrupt.
        original_num_experts = self.ep_size * self.num_local_experts
        assert probs.dim() == 2 and probs.shape == (num_tokens, original_num_experts), (
            f"probs must have shape [num_tokens={num_tokens}, "
            f"ep_size*num_local_experts={original_num_experts}], got {tuple(probs.shape)}"
        )
        if routing_map is not None:
            assert routing_map.shape == (num_tokens, original_num_experts), (
                f"routing_map must have shape [num_tokens={num_tokens}, "
                f"ep_size*num_local_experts={original_num_experts}], "
                f"got {tuple(routing_map.shape)}"
            )
        if token_indices is not None:
            expected_topk = self.router_topk // self.tp_size
            assert token_indices.shape == (num_tokens, expected_topk), (
                f"token_indices must have shape [num_tokens={num_tokens}, "
                f"router_topk={expected_topk}] in the pre-TP-expansion expert space, "
                f"got {tuple(token_indices.shape)}"
            )

        probs = (
            probs.reshape(num_tokens, self.ep_size, 1, self.num_local_experts)
            .expand(-1, -1, self.tp_size, -1)
            .reshape(num_tokens, self.tp_expanded_num_experts)
        ).contiguous()

        if token_indices is not None:
            if self.tp_size > 1:
                # Remap original-expert indices into the TP-replicated layout.
                ep_idx = token_indices // self.num_local_experts
                local_e = token_indices % self.num_local_experts
                base = ep_idx * (self.tp_size * self.num_local_experts) + local_e
                tp_offsets = (
                    torch.arange(
                        self.tp_size,
                        device=token_indices.device,
                        dtype=token_indices.dtype,
                    )
                    * self.num_local_experts
                )
                token_indices = (base.unsqueeze(-1) + tp_offsets).reshape(num_tokens, -1)
            # Bound only the temporary gather. The V2 kernel checks the original
            # indices on all ranks before posting any packets.
            gather_indices = (
                token_indices.clamp(0, original_num_experts - 1) if layout is not None else token_indices
            )
            token_probs = probs.gather(1, gather_indices)
        elif routing_map is not None:
            warnings.warn(
                "DeepEP only accepts the topk_idx format ([num_tokens, router_topk]); "
                "converting from routing_map incurs an extra TP expand + stable sort + "
                "gather per dispatch. For hot paths, precompute token_indices in the "
                "router and pass it directly to avoid this overhead.",
                stacklevel=2,
            )
            routing_map = (
                routing_map.reshape(num_tokens, self.ep_size, 1, self.num_local_experts)
                .expand(-1, -1, self.tp_size, -1)
                .reshape(num_tokens, self.tp_expanded_num_experts)
            ).contiguous()
            # Stable descending sort puts True first; mask short rows with -1.
            _, sorted_expert_ids = routing_map.to(torch.int8).sort(dim=-1, descending=True, stable=True)
            token_indices = sorted_expert_ids[:, : self.router_topk]
            valid = routing_map.gather(1, token_indices).to(torch.bool)
            token_probs = probs.gather(1, token_indices).masked_fill(~valid, 0.0)
            token_indices = token_indices.masked_fill(~valid, -1)
        else:
            token_probs, token_indices = torch.topk(probs, self.router_topk, dim=-1)

        self.token_indices = token_indices

        if self.capacity_factor is not None:
            mask = token_probs == 0
            self.token_indices = self.token_indices.masked_fill(mask, -1)

        return hidden_states, token_probs

    def _exec_dispatch(self, hidden_states, token_probs):
        if token_probs.dtype != torch.float32:
            if token_probs.dtype in (torch.bfloat16, torch.float16):
                warnings.warn("DeepEP only supports float32 probs!")
            token_probs = token_probs.float()

        layout = self._v2_layout
        if layout is not None:
            return layout.dispatch(hidden_states, self.token_indices, token_probs)

        # DeepEP already synced to build these host counts; reuse them in _post_dispatch.
        (
            hidden_states,
            dispatched_indices,
            dispatched_probs,
            tokens_per_expert,
            handle,
        ) = turbo.ops.moe_dispatch(
            hidden_states,
            token_indices=self.token_indices,
            token_probs=token_probs,
            num_experts=self.tp_expanded_num_experts,
            group=self.tp_ep_group,
            async_finish=self.deepep_async_finish,
            allocate_on_comm_stream=self.deepep_allocate_on_comm_stream,
            num_worst_tokens=self.deepep_num_worst_tokens,
        )

        self.handle = handle
        self.tokens_per_expert = tokens_per_expert
        self.dispatched_indices = dispatched_indices

        return hidden_states, dispatched_probs

    def _post_dispatch(self, hidden_states, dispatched_probs, quantize_dtype=None):
        """``quantize_dtype`` (FP8): return the permuted tokens as a grouped tensorwise
        ``QuantizedTensor`` (see ``moe_permute``); the experts must accept it."""
        if self._v2_layout is not None:
            if quantize_dtype is not None:
                raise ValueError("V2 expert layout does not quantize dispatched rows")
            layout = self._v2_layout
            counts = layout.lens.clone() if self.deepep_use_cuda_num_tokens_per_expert else layout.counts
            return hidden_states, counts, dispatched_probs

        # Empty when num_worst_tokens > 0; DeepEP skips the host count then.
        if self.tokens_per_expert.numel() > 0:
            if self.pad_multiple > 0:
                # moe_permute rounds each expert's count up to pad_multiple.
                self.tokens_per_expert = (
                    (self.tokens_per_expert + self.pad_multiple - 1) // self.pad_multiple
                ) * self.pad_multiple
            num_permuted_tokens = int(self.tokens_per_expert.sum().item())
        elif self.permute_max_token_num > 0:
            num_permuted_tokens = self.permute_max_token_num
            if self.pad_multiple > 0:
                num_permuted_tokens += self.num_local_experts * (self.pad_multiple - 1)
        else:
            # Will cause a cpu sync at permute phase.
            num_permuted_tokens = -1

        self.hidden_shape_before_permute = hidden_states.shape
        assert dispatched_probs.dtype == torch.float32, "DeepEP only supports float32 probs"

        (
            hidden_states,
            self.row_id_map,
            tokens_per_expert,
            _,
            _,
            permuted_probs,
        ) = turbo.ops.moe_permute(
            hidden_states,
            topk_indices=self.dispatched_indices,
            num_local_experts=self.num_local_experts,
            num_topk=self.router_topk,
            pad_multiple=self.pad_multiple,
            num_permuted_tokens=num_permuted_tokens,
            probs=dispatched_probs,
            probs_layout="topk",  # dispatched_probs is [num_dispatched, router_topk]
            backend=self.permute_backend,
            quantize_dtype=quantize_dtype,
        )

        if not self.deepep_use_cuda_num_tokens_per_expert:
            if self.tokens_per_expert.numel() > 0:
                tokens_per_expert = self.tokens_per_expert
            else:
                tokens_per_expert = tokens_per_expert.cpu()

        self.tokens_per_expert = None
        return hidden_states, tokens_per_expert, permuted_probs

    def _pre_combine(self, hidden_states, grad_quantize_dtype=None):
        """``grad_quantize_dtype`` (FP8): backward hands the experts their output gradient as
        a tensorwise ``QuantizedTensor`` (see ``moe_unpermute``); the experts must accept it."""
        if self._v2_layout is not None:
            if grad_quantize_dtype is not None:
                raise ValueError("V2 expert layout does not quantize gradients")
            return hidden_states
        hidden_states, _ = turbo.ops.moe_unpermute(
            hidden_states,
            self.row_id_map,
            restore_shape=self.hidden_shape_before_permute,
            num_local_experts=self.num_local_experts,
            pad_multiple=self.pad_multiple,
            backend=self.permute_backend,
            grad_quantize_dtype=grad_quantize_dtype,
        )
        return hidden_states

    def _exec_combine(self, hidden_states):
        if self._v2_layout is not None:
            self.token_indices = None
            return self._v2_layout.combine(hidden_states)
        hidden_states = turbo.ops.moe_combine(
            hidden_states,
            self.tp_ep_group,
            self.handle,
            async_finish=self.deepep_async_finish,
            allocate_on_comm_stream=self.deepep_allocate_on_comm_stream,
        )
        # Clear per-dispatch state; a second combine without re-dispatch must fail loudly.
        self.handle = None
        self.row_id_map = None
        self.dispatched_indices = None
        self.token_indices = None
        return hidden_states

    def _post_combine(self, hidden_states):
        return hidden_states.view(self.hidden_shape)


class ZeroEPTokenDispatcher(TokenDispatcher):
    """Dispatch tokens to experts over the SDMA copy engines (gfx1250, gfx950; autograd combines gradients
    on backward). See ``primus_turbo.pytorch.ops.moe.zero_ep_dispatch``.

    The received rows are already expert-contiguous, so there is no permute: the dispatched input
    is [sum(tokens_per_expert), hidden], copied out of a staging buffer of the group's shared
    ``ZeroEPPool`` (sized from a row count the dispatch kernel writes to host memory, no stream
    sync); ``tokens_per_expert`` (int64) stays on the device and ``permuted_probs`` is fp32
    [sum(tokens_per_expert)]. The experts must apply the probs. Expert-parallel only (no TP) and
    bf16. Every instance with the same shape on the group shares one pool, and any number of
    dispatches may be in flight (layers, pipeline micro-batches); each holds a small routing buffer
    until its backward.

    Args:
        hidden_size: row width of the dispatched tokens.
        max_tokens: most tokens of one dispatch on any rank.
        num_queues: SDMA queues (shared by every instance in the process): gfx1250 per rank
            (default 16), gfx950 per peer link (default 1); see ``ZeroEPPool``.
        recv_rows: rows of a staging buffer, overriding capacity_factor.
        overflow_check_interval: 0 (default): a dispatch that does not fit delivers nothing on every
            rank, and the training loop finds it with ``zero_ep_overflow_check`` (skip the step,
            ``zero_ep_grow_capacity``). n > 0: also raise at every n-th dispatch if one overflowed
            (one host sync each).
        capacity_factor: rows of a staging buffer, as a multiple of the mean rows per rank
            (max_tokens * router_topk).
    """

    def __init__(
        self,
        num_experts: int,
        router_topk: int,
        ep_group: dist.ProcessGroup,
        hidden_size: int,
        max_tokens: int,
        num_queues: Optional[int] = None,
        recv_rows: Optional[int] = None,
        overflow_check_interval: int = 0,
        capacity_factor: float = 1.5,
    ):
        super().__init__(num_experts, router_topk, ep_group, None, None)
        self.num_experts = num_experts
        self.pool = ZeroEPPool.get(
            ep_group,
            num_experts,
            router_topk,
            hidden_size,
            max_tokens,
            capacity_factor=capacity_factor,
            recv_rows=recv_rows,
            num_queues=num_queues,
        )
        self.dispatcher = self.pool
        self.overflow_check_interval = overflow_check_interval
        self._dispatches = 0
        self.handle = None

    def _pre_dispatch(self, hidden_states, probs, routing_map=None, token_indices=None):
        self.hidden_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        num_tokens = hidden_states.shape[0]
        assert probs.shape == (num_tokens, self.num_experts), (
            f"probs must have shape [num_tokens={num_tokens}, num_experts={self.num_experts}], "
            f"got {tuple(probs.shape)}"
        )
        if token_indices is not None:
            token_probs = probs.gather(1, token_indices)
        elif routing_map is not None:
            # Stable descending sort puts True first; mask short rows with -1.
            _, sorted_expert_ids = routing_map.to(torch.int8).sort(dim=-1, descending=True, stable=True)
            token_indices = sorted_expert_ids[:, : self.router_topk]
            valid = routing_map.gather(1, token_indices).to(torch.bool)
            token_probs = probs.gather(1, token_indices).masked_fill(~valid, 0.0)
            token_indices = token_indices.masked_fill(~valid, -1)
        else:
            token_probs, token_indices = torch.topk(probs, self.router_topk, dim=-1)
        self.token_indices = token_indices.to(torch.int64).contiguous()
        return hidden_states, token_probs

    def _exec_dispatch(self, hidden_states, token_probs):
        self._exec_dispatch_post(hidden_states, token_probs)
        return self._exec_dispatch_wait()

    def _exec_dispatch_post(self, hidden_states, token_probs):
        """First half of ``_exec_dispatch``: queues the copies. Work issued before
        ``_exec_dispatch_wait`` (e.g. a shared expert, in forward and in backward) runs on the CUs
        while the tokens move; see ``zero_ep_dispatch_post``."""
        self.handle = zero_ep_dispatch_post(
            self.pool,
            hidden_states.contiguous(),
            self.token_indices,
            token_probs.float().contiguous(),
        )
        self.token_indices = None

    def _exec_dispatch_wait(self):
        """Second half of ``_exec_dispatch``: returns the received rows and their probs."""
        recv_x, permuted_probs, self.tokens_per_expert, _ = zero_ep_dispatch_wait(self.handle)
        self._dispatches += 1
        if self.overflow_check_interval and self._dispatches % self.overflow_check_interval == 0:
            if self.pool.overflowed():
                raise RuntimeError(
                    f"ZeroEP: a dispatch needed more than capacity={self.pool.capacity} rows on some "
                    "rank; raise capacity_factor or recv_rows"
                )
        return recv_x, permuted_probs

    def _post_dispatch(self, hidden_states, probs):
        tokens_per_expert, self.tokens_per_expert = self.tokens_per_expert, None
        return hidden_states, tokens_per_expert, probs

    def _pre_combine(self, hidden_states):
        return hidden_states

    def _exec_combine(self, hidden_states):
        self._exec_combine_post(hidden_states)
        return self._exec_combine_final()

    def _exec_combine_post(self, hidden_states):
        """First half of ``_exec_combine``: queues the copies. Work issued before
        ``_exec_combine_final`` runs on the CUs while the partials move (in backward: while the
        output gradient is replayed); see ``zero_ep_combine_post``."""
        zero_ep_combine_post(hidden_states.contiguous(), self.handle)

    def _exec_combine_final(self):
        """Second half of ``_exec_combine``: returns the combined tokens."""
        out = zero_ep_combine_final(self.handle)
        # A second combine without re-dispatch must fail loudly.
        self.handle = None
        return out

    def _post_combine(self, hidden_states):
        return hidden_states.view(self.hidden_shape)
