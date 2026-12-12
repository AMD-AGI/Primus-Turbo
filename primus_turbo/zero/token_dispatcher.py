###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional

import torch
import torch.distributed as dist

from primus_turbo.pytorch.modules.moe.token_dispatcher import TokenDispatcher
from primus_turbo.zero.ep import (
    ZeroEPPool,
    zero_ep_combine_final,
    zero_ep_combine_post,
    zero_ep_dispatch_post,
    zero_ep_dispatch_wait,
)

__all__ = ["ZeroEPTokenDispatcher"]


class ZeroEPTokenDispatcher(TokenDispatcher):
    """Dispatch tokens to experts over the SDMA copy engines (gfx1250; autograd combines gradients
    on backward). See ``primus_turbo.zero.ep``.

    The received rows are already expert-contiguous, so there is no permute: the dispatched input
    is a payload slot of the group's shared ``ZeroEPPool``, [capacity, hidden] with rows past
    ``sum(tokens_per_expert)`` stale; ``tokens_per_expert`` (int64) stays on the device and
    ``permuted_probs`` is fp32 [capacity]. The experts must apply the probs and leave the trailing
    rows alone (as with DeepEP's worst-case token counts). Expert-parallel only (no TP) and bf16.
    Every instance with the same shape on the group shares one pool, and any number of dispatches
    may be in flight (layers, pipeline micro-batches); each holds its slots until its backward.

    Args:
        hidden_size: row width of the dispatched tokens.
        max_tokens: most tokens of one dispatch on any rank.
        num_queues: SDMA queues (shared by every instance in the process).
        recv_rows: rows of a payload slot, overriding capacity_factor.
        overflow_check_interval: 0 (default): a dispatch that does not fit delivers nothing on every
            rank, and the training loop finds it with ``zero_ep_overflow_check`` (skip the step,
            ``zero_ep_grow_capacity``). n > 0: also raise at every n-th dispatch if one overflowed
            (one host sync each).
        capacity_factor: rows of a payload slot, as a multiple of the mean rows per rank
            (max_tokens * router_topk).
        buffered: the payload slots only stage the rows: the dispatched input is a copy of exactly
            ``sum(tokens_per_expert)`` rows and ``permuted_probs`` as many (one host sync per
            dispatch), and the pool keeps two payload slots instead of one per dispatch in flight.
    """

    def __init__(
        self,
        num_experts: int,
        router_topk: int,
        ep_group: dist.ProcessGroup,
        hidden_size: int,
        max_tokens: int,
        num_queues: int = 16,
        recv_rows: Optional[int] = None,
        overflow_check_interval: int = 0,
        capacity_factor: float = 1.5,
        buffered: bool = False,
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
            combine=True,
            buffered=buffered,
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
