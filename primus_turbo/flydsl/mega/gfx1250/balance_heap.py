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

"""Per-layer symmetric heap for in-kernel expert balance.

Not the Mega MoE ``SymmBuffer``: that cache holds one heap, and switching balance on and off
rebuilds it. This one is keyed by ``(group_name, layer, R, E, B, H, I, dtype)`` so every rank
hits the same heap, and the first weights it sees are the only weights it accepts.
"""

from typing import Dict, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist

from primus_turbo.flydsl.mega.gfx1250.symm_buffer import SymBuffer, align


class PlanSummary(NamedTuple):
    """A weight generation's plan as the host sees it."""

    any_lent: bool  # some rank's slot holds an expert
    slots_used: int  # this rank's slots [0, slots_used) cover every slot that holds an expert
    lends: bool  # some slot holds one of this rank's experts


def _group_name(group: "dist.ProcessGroup") -> str:
    name = getattr(group, "group_name", None)
    if name:
        return str(name)
    return f"pg{group.size()}"


class BalanceWorkspace:
    """Byte layout of one balance heap. The first 32 bytes match ``Workspace``'s barrier header."""

    BARRIER_BYTES = 32
    ALIGN = 256

    def __init__(
        self, base: int, num_ranks: int, num_experts: int, slots: int, hidden: int, intermediate: int
    ):
        self.base = int(base)
        self.num_ranks = int(num_ranks)
        self.num_experts = int(num_experts)
        self.slots = int(slots)
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        off = align(self.BARRIER_BYTES, self.ALIGN)
        self.counts = off
        off = align(off + num_ranks * num_experts * 4, self.ALIGN)
        self.slot_expert = off
        off = align(off + num_ranks * slots * 4, self.ALIGN)
        self.alloc0 = off
        off = align(off + num_experts * num_ranks * 4, self.ALIGN)
        self.w1_ready = off
        off = align(off + slots * 8, self.ALIGN)
        self.w2_ready = off
        off = align(off + slots * 8, self.ALIGN)
        self.chunk_cnt = off
        off = align(off + num_ranks * slots * 2 * 8, self.ALIGN)
        self.push_count = off
        off = align(off + 8, self.ALIGN)
        self.timeouts = off
        off = align(off + 16 * 8, self.ALIGN)
        # One int64 after the timeout counters: planner start/end cycles.
        self.plan_cycles = off
        off = align(off + 8, self.ALIGN)
        self.w1_slots = off
        w1_bytes = slots * (2 * intermediate) * hidden * 2
        off = align(off + w1_bytes, self.ALIGN)
        self.w2_slots = off
        w2_bytes = slots * hidden * intermediate * 2
        off = align(off + w2_bytes, self.ALIGN)
        # fp32 gradient slots: this layer's helper-side share of dW1 / dW2, in the slot weights' layout
        self.dw1_slots = off
        off = align(off + w1_bytes * 2, self.ALIGN)
        self.dw2_slots = off
        off = align(off + w2_bytes * 2, self.ALIGN)
        # Gradient hand-off flags (primus_turbo/triton/moe/balance_grad_kernel.py). ``grad_ready[helper,
        # slot]`` is written by a helper into the owner's heap, ``grad_recv[slot]`` by the owner into the
        # helper's, ``grad_wrote[slot]`` and ``grad_done`` stay local.
        self.grad_ready = off
        off = align(off + num_ranks * slots * 8, self.ALIGN)
        self.grad_recv = off
        off = align(off + slots * 8, self.ALIGN)
        self.grad_wrote = off
        off = align(off + slots * 8, self.ALIGN)
        self.grad_done = off
        off = align(off + num_ranks * slots * 8, self.ALIGN)
        self.nbytes = off

    def get_grid_sync_count_ptr(self, index: int = 0):
        assert index < 4, "Grid sync index out of bounds"
        return self.base + index * 4

    def get_xgmi_barrier_counter_ptr(self):
        return self.base + 4 * 4

    def get_xgmi_barrier_signal_ptr(self, phase):
        return self.base + (4 + 1) * 4 + phase * 4


class BalanceHeap:
    """One layer's symmetric heap plus the host bookkeeping the kernel does not own."""

    def __init__(
        self,
        group: "dist.ProcessGroup",
        *,
        layer: int,
        num_experts: int,
        slots: int,
        hidden: int,
        intermediate: int,
        dtype: torch.dtype,
    ) -> None:
        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        self.layer = int(layer)
        self.num_experts = int(num_experts)
        self.slots = int(slots)
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.dtype = dtype
        self.key = (
            _group_name(group),
            self.layer,
            self.num_ranks,
            self.num_experts,
            self.slots,
            self.hidden,
            self.intermediate,
            dtype,
        )
        self.layout = BalanceWorkspace(
            0, self.num_ranks, self.num_experts, self.slots, self.hidden, self.intermediate
        )
        from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

        self.symm_mem = SymmetricMemory(group, self.layout.nbytes, signal_pad_size=0)
        self.buffer = self.symm_mem.get_buffer(self.rank, (self.layout.nbytes,), torch.int8)
        # Barrier header and ready flags start at 0. A later launch keeps the header's phase.
        self.buffer.zero_()
        torch.cuda.synchronize()
        self.group.barrier()
        self._sym_buffer = None
        self.w1_ptr: Optional[int] = None
        self.w2_ptr: Optional[int] = None
        # Sentinel, so generation 0 still counts as the first call.
        self.planned_gen = -1
        self.push_seq = 0
        self.gather_seq = 0
        self.call_seq = 0
        # Weight generation whose first backward overwrote the gradient slots; -1 before any.
        self.grad_gen = -1
        # Gradient slots hold a share of dW that ``gather_balance_grads`` has not added to the owners yet.
        self.grads_pending = False
        # Whether this generation's gradient hand-off runs on the device, fixed at its first backward so the
        # waits that backward queues and the gather that answers them are of one kind.
        self.device_gather = True
        # Whether the own share of a lent expert accumulates straight into an fp32 ``main_grad`` (no share
        # buffers), fixed at the generation's first backward like ``device_gather``.
        self.direct_share = False
        # fp32 buffers for the own share of the lent experts, ``(share1, share2, share_row)``, made on the
        # first backward; ``share_row[e]`` is the row of expert ``e`` in them, -1 for an expert not lent.
        self.share: Optional[tuple] = None
        self.w1: Optional[torch.Tensor] = None
        self.w2: Optional[torch.Tensor] = None
        self._views: Optional[dict] = None
        # ``run_balance``'s is-first flag as device scalars, so a call queues no host-to-device copy.
        self._first_flags: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        # A host copy of the plan's ``slot_expert``, taken without a sync when a generation is planned and read by
        # that generation's backward (long after the copy landed) to skip the work no slot or lent expert needs.
        self._plan_host: Optional[torch.Tensor] = None
        self._plan_event = None
        self._plan_gen = -1
        self._plan_summary: Optional["PlanSummary"] = None

    def first_flag(self, is_first: bool) -> torch.Tensor:
        if self._first_flags is None:
            self._first_flags = tuple(
                torch.tensor([v], dtype=torch.int32, device=self.buffer.device) for v in (0, 1)
            )
        return self._first_flags[1 if is_first else 0]

    def snapshot_plan(self, gen: int) -> None:
        """Queue a device-to-host copy of the plan just made for weight generation ``gen``, behind it on the
        current stream."""
        slot_expert = self.views()["slot_expert"]
        if self._plan_host is None:
            self._plan_host = torch.empty(slot_expert.shape, dtype=slot_expert.dtype, pin_memory=True)
            self._plan_event = torch.cuda.Event()
        self._plan_host.copy_(slot_expert, non_blocking=True)
        self._plan_event.record()
        self._plan_gen = gen
        self._plan_summary = None

    def plan_summary(self, gen: int) -> Optional["PlanSummary"]:
        """What generation ``gen``'s plan lends, or None when this heap has no host copy of it (then nothing
        may be skipped). The same on every rank: every rank computes the same plan."""
        if self._plan_gen != gen or self._plan_host is None:
            return None
        if self._plan_summary is None:
            self._plan_event.synchronize()
            local = self.num_experts // self.num_ranks
            plan = self._plan_host.tolist()
            mine = [s for s, e in enumerate(plan[self.rank]) if e >= 0]
            self._plan_summary = PlanSummary(
                any_lent=any(e >= 0 for row in plan for e in row),
                slots_used=(mine[-1] + 1) if mine else 0,
                lends=any(e >= 0 and e // local == self.rank for row in plan for e in row),
            )
        return self._plan_summary

    def get_sym_buffer(self) -> SymBuffer:
        if self._sym_buffer is None:
            sym = SymBuffer(self.symm_mem.buffer_ptrs, self.rank)
            sym._offsets_device_ptr()
            self._sym_buffer = sym
        return self._sym_buffer

    def _view(self, offset: int, shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        from primus_turbo.pytorch.core.symm_mem import _tensor_from_device_ptr

        if any(dim == 0 for dim in shape):
            return torch.empty(shape, dtype=dtype, device=self.buffer.device)
        return _tensor_from_device_ptr(
            int(self.buffer.data_ptr()) + offset, shape, dtype, self.buffer.device.index
        )

    def views(self) -> dict:
        if self._views is None:
            lay = self.layout
            r, e, b = self.num_ranks, self.num_experts, self.slots
            h, i = self.hidden, self.intermediate
            self._views = {
                "counts": self._view(lay.counts, (r, e), torch.int32),
                "slot_expert": self._view(lay.slot_expert, (r, b), torch.int32),
                "alloc0": self._view(lay.alloc0, (e, r), torch.int32),
                "w1_ready": self._view(lay.w1_ready, (b,), torch.int64),
                "w2_ready": self._view(lay.w2_ready, (b,), torch.int64),
                "chunk_cnt": self._view(lay.chunk_cnt, (r, b, 2), torch.int64),
                "push_count": self._view(lay.push_count, (1,), torch.int64),
                "timeouts": self._view(lay.timeouts, (16,), torch.int64),
                "plan_cycles": self._view(lay.plan_cycles, (1,), torch.int64),
                "w1_slots": self._view(lay.w1_slots, (b, 2 * i, h), torch.bfloat16),
                "w2_slots": self._view(lay.w2_slots, (b, h, i), torch.bfloat16),
                "dw1_slots": self._view(lay.dw1_slots, (b, 2 * i, h), torch.float32),
                "dw2_slots": self._view(lay.dw2_slots, (b, h, i), torch.float32),
                "grad_ready": self._view(lay.grad_ready, (r, b), torch.int64),
                "grad_recv": self._view(lay.grad_recv, (b,), torch.int64),
                "grad_wrote": self._view(lay.grad_wrote, (b,), torch.int64),
                "grad_done": self._view(lay.grad_done, (r, b), torch.int64),
            }
        return self._views

    def own_share(self, max_lend: int) -> tuple:
        local = self.num_experts // self.num_ranks
        # at least one row: a launch argument of address 0 is not a pointer to Triton
        max_lend = max(min(max_lend, local), 1)
        if self.share is None or self.share[0].shape[0] != max_lend:
            device, h, i = self.buffer.device, self.hidden, self.intermediate
            self.share = (
                torch.zeros(max_lend, 2 * i, h, dtype=torch.float32, device=device),
                torch.zeros(max_lend, h, i, dtype=torch.float32, device=device),
                torch.full((local,), -1, dtype=torch.int32, device=device),
            )
        return self.share

    def note_weights(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        """Remember the first weights, and reject a later tensor for the same layer."""
        p1, p2 = int(w1.data_ptr()), int(w2.data_ptr())
        if self.w1_ptr is None:
            self.w1_ptr, self.w2_ptr = p1, p2
            self.w1, self.w2 = w1, w2
            return
        if p1 != self.w1_ptr or p2 != self.w2_ptr:
            raise RuntimeError(f"balance: layer {self.layer} got different weights")

    def destroy(self) -> None:
        self._sym_buffer = None
        self._views = None
        self.w1 = self.w2 = None
        if self.symm_mem is not None:
            torch.cuda.synchronize()
            peers = self.num_ranks > 1 and self.group in dist.distributed_c10d._world.pg_map
            if peers:
                self.group.barrier()
            self.symm_mem.destroy()
            if peers:
                self.group.barrier()
        self.symm_mem = None
        self.buffer = None


_HEAPS: Dict[tuple, BalanceHeap] = {}


def get_balance_heap(
    group: "dist.ProcessGroup",
    *,
    layer: int,
    num_experts: int,
    slots: int,
    hidden: int,
    intermediate: int,
    dtype: torch.dtype = torch.bfloat16,
    w1: Optional[torch.Tensor] = None,
    w2: Optional[torch.Tensor] = None,
) -> BalanceHeap:
    """Cached per-layer heap. Ranks must pass the same ``layer`` or the rendezvous splits."""
    key = (
        _group_name(group),
        int(layer),
        group.size(),
        int(num_experts),
        int(slots),
        int(hidden),
        int(intermediate),
        dtype,
    )
    heap = _HEAPS.get(key)
    if heap is None or heap.group is not group or heap.symm_mem is None:
        heap = BalanceHeap(
            group,
            layer=layer,
            num_experts=num_experts,
            slots=slots,
            hidden=hidden,
            intermediate=intermediate,
            dtype=dtype,
        )
        _HEAPS[key] = heap
    if w1 is not None and w2 is not None:
        heap.note_weights(w1, w2)
    return heap


def _heaps(group, layers):
    heaps = [
        h
        for h in _HEAPS.values()
        if h.symm_mem is not None
        and (group is None or h.group is group)
        and (layers is None or h.layer in layers)
    ]
    return sorted(heaps, key=lambda h: (h.key[0], h.layer))


def check_grads_gathered() -> None:
    """Raise if a layer's gradient slots hold a share of dW that nobody added to the owner yet."""
    for heap in _heaps(None, None):
        if heap.grads_pending:
            raise RuntimeError(f"balance: layer {heap.layer} gradient slots not gathered")


def _grad_target(w: torch.Tensor) -> torch.Tensor:
    """Where a weight's gradient accumulates: ``main_grad`` when the parameter has one, else ``.grad``."""
    if hasattr(w, "main_grad"):
        if w.main_grad is None:
            raise RuntimeError(
                "balance: the parameter's main_grad is None, nowhere to gather the gradient to"
            )
        return w.main_grad
    if w.grad is None:
        w.grad = torch.zeros_like(w)
    return w.grad


# Tests set this to gather on the host with two group barriers, as a reference for the device gather.
# Read at the first backward of each weight generation, so a generation's backward and its gather agree.
_HOST_GATHER = False


def host_gather() -> bool:
    return _HOST_GATHER


def _gather_heap_device(heap: BalanceHeap) -> None:
    """The device-side gather: no barrier, the flags in the heaps order everything. The only host wait is on
    the event behind this generation's plan copy, queued in the first forward and long done by now."""
    from primus_turbo.triton.moe.balance_grad_kernel import gather_grads, publish_grad_ready

    plan = heap.plan_summary(heap.grad_gen)
    # A plan that lends nothing leaves no slot to publish or gather, on every rank alike. The tickets only
    # ever wait for "at least", so a generation without them does not hold up the next one.
    if plan is None or plan.any_lent:
        # every micro-batch's wgrad is on this stream by now, so one publish says the slots are complete
        # A replay can gather twice without changing the weights. Old ready/received flags
        # must not satisfy the second exchange. All ranks enter here for a nonempty plan.
        heap.gather_seq += 1
        publish_grad_ready(heap, heap.gather_seq)
        share = (None, None, None) if heap.direct_share else heap.share
        gather_grads(heap, heap.gather_seq, _grad_target(heap.w1), _grad_target(heap.w2), *share)
    heap.grads_pending = False
    heap.grad_gen = -1


def _gather_heap(heap: BalanceHeap) -> None:
    """Add the gradient slots of every helper to the owners' gradients, one rounding at the end.

    Two group barriers bracket the peer reads: the first one proves every helper finished its wgrad, the
    second one that no helper overwrites a slot in its next generation while an owner still reads it.
    """
    torch.cuda.synchronize()
    heap.group.barrier()
    views = heap.views()
    slot_expert = views["slot_expert"].cpu()
    local = heap.num_experts // heap.num_ranks
    lay = heap.layout
    share_row = None if heap.direct_share else heap.share[2].cpu()
    for plane, (name, offset, w) in enumerate(
        (("dw1_slots", lay.dw1_slots, heap.w1), ("dw2_slots", lay.dw2_slots, heap.w2))
    ):
        target = _grad_target(w)
        total: Dict[int, torch.Tensor] = {}
        for helper in range(heap.num_ranks):
            peer = heap.symm_mem.get_buffer(helper, tuple(views[name].shape), torch.float32, offset // 4)
            for slot in range(heap.slots):
                expert = int(slot_expert[helper, slot])
                if expert < 0 or expert // local != heap.rank:
                    continue
                own = expert % local
                if own not in total:
                    total[own] = (
                        torch.zeros_like(peer[slot])
                        if heap.direct_share
                        else heap.share[plane][int(share_row[own])].clone()
                    )
                total[own] += peer[slot]
        for own, value in total.items():
            target[own].copy_((target[own].float() + value).to(target.dtype))
    torch.cuda.synchronize()
    heap.group.barrier()
    heap.grads_pending = False
    # the slots were consumed: a later backward of this generation overwrites them again
    heap.grad_gen = -1


def gather_balance_grads(group=None, layers=None) -> None:
    """Add the lent experts' gradient shares from the helpers' slots to the owners' ``main_grad`` / ``.grad``.

    Call it once per optimizer step, after the last micro-batch's backward of every balanced layer and
    before the gradient reduction: nothing checks the order, a reduction that already ran leaves the
    owners short of the helpers' share, and only the next ``advance_weight_generation`` notices a layer
    that was never gathered. ``group`` / ``layers`` restrict it; a layer without a pending gradient slot
    is skipped, so a step with ``balance=None`` is a no-op.
    """
    for heap in _heaps(group, layers):
        if heap.grads_pending:
            (_gather_heap_device if heap.device_gather else _gather_heap)(heap)
