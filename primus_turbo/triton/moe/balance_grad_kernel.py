###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Device-side hand-off of the balance gradient slots, from the helpers back to the owners.

Three small kernels on the caller's stream, no host sync and no group barrier:

* ``wait_grad_received``: a helper that is about to overwrite a gradient slot waits until the owner
  has read what the slot held last time (``grad_recv`` reaches ``grad_wrote``).
* ``publish_grad_ready``: once the last backward of a generation wrote the slots, the helper tells each
  owner which ticket the slots hold (``grad_ready[helper, slot]`` in the owner's heap) and remembers it in
  ``grad_wrote``.
* ``gather_grads``: an owner waits for every helper of its lent experts, adds their fp32 slots to its
  own gradient in fp32 in helper rank order with one rounding at the end, and tells each helper
  (``grad_recv[slot]`` in the helper's heap) that the slot is free.

A ticket is the weight generation plus one, so the zero a fresh heap starts with never counts as ready.
Every wait counts its timeouts in ``timeouts[tag]`` and keeps waiting, like the in-kernel balance waits.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import memrealtime

# 100 MHz real-time counter; the in-kernel waits time out after the same 3e9 cycles
_SPIN_TICKS = 3_000_000_000
TAG_GRAD_RECV = tl.constexpr(4)
TAG_GRAD_READY = tl.constexpr(5)
_BLOCK = 2048
_PARTS = 1024


@triton.jit
def _spin_until(flag, ticket, timeouts, tag: tl.constexpr, ticks):
    """Wait until the i64 at ``flag`` is at least ``ticket``; count every ``ticks`` spent waiting.

    The polls are relaxed, so waiting wavefronts do not flush caches in a loop. The caller issues one
    acquire before it reads what the flag guards."""
    start = memrealtime()
    have = tl.atomic_add(flag, 0, sem="relaxed", scope="sys")
    while have < ticket:
        if memrealtime() - start > ticks:
            tl.atomic_add(timeouts + tag, 1, sem="relaxed", scope="gpu")
            tl.device_print("[balance_bwd] flag wait timeout: tag", tag)
            start = memrealtime()
        have = tl.atomic_add(flag, 0, sem="relaxed", scope="sys")


@triton.jit
def _wait_grad_received_kernel(recv, wrote, timeouts, ticks):
    slot = tl.program_id(0)
    _spin_until(recv + slot, tl.load(wrote + slot), timeouts, TAG_GRAD_RECV, ticks)
    tl.atomic_add(recv + slot, 0, sem="acquire", scope="sys")


@triton.jit
def _publish_grad_ready_kernel(
    peer_ptrs, slot_expert, wrote, off_ready, ticket, local_experts, RANK, SLOTS: tl.constexpr
):
    slot = tl.program_id(0)
    expert = tl.load(slot_expert + RANK * SLOTS + slot)
    if expert >= 0:
        owner = expert // local_experts
        base = tl.load(peer_ptrs + owner)
        flag = (base + off_ready + (RANK * SLOTS + slot) * 8).to(tl.pointer_type(tl.int64))
        tl.store(wrote + slot, ticket)
        tl.atomic_xchg(flag, ticket, sem="release", scope="sys")


@triton.jit
def _gather_plane(
    peer_ptrs,
    slot_expert,
    target_addr,
    share_addr,
    share_row,
    elems,
    plane_off,
    expert,
    part,
    gid,
    R: tl.constexpr,
    SLOTS: tl.constexpr,
    DT: tl.constexpr,
    HAS_SHARE: tl.constexpr,
    BLOCK: tl.constexpr,
    PARTS: tl.constexpr,
):
    """This program's strided share of one expert's gradient: the owner's fp32 share (none when it went
    straight into the target), then the helpers' fp32 slots in helper rank order, added to the target in one
    rounding to its dtype."""
    target = target_addr.to(tl.pointer_type(DT)) + expert.to(tl.int64) * elems
    if HAS_SHARE:
        own = share_addr.to(tl.pointer_type(tl.float32)) + tl.load(share_row + expert).to(tl.int64) * elems
    for start in range(part * BLOCK, elems, PARTS * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < elems
        if HAS_SHARE:
            acc = tl.load(own + offs, mask=mask, other=0.0)
        else:
            acc = tl.zeros([BLOCK], dtype=tl.float32)
        for helper in tl.static_range(R):
            base = tl.load(peer_ptrs + helper)
            for slot in tl.static_range(SLOTS):
                if tl.load(slot_expert + helper * SLOTS + slot) == gid:
                    src = (base + plane_off).to(tl.pointer_type(tl.float32)) + slot * elems
                    acc += tl.load(src + offs, mask=mask, other=0.0)
        old = tl.load(target + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(target + offs, (old + acc).to(DT), mask=mask)


@triton.jit
def _gather_grads_kernel(
    peer_ptrs,
    slot_expert,
    ready,
    done,
    timeouts,
    target1,
    target2,
    share1,
    share2,
    share_row,
    elems1,
    elems2,
    off_dw1,
    off_dw2,
    off_recv,
    ticket,
    ticks,
    RANK,
    R: tl.constexpr,
    SLOTS: tl.constexpr,
    LOCAL: tl.constexpr,
    DT: tl.constexpr,
    HAS_SHARE: tl.constexpr,
    BLOCK: tl.constexpr,
    PARTS: tl.constexpr,
):
    expert = tl.program_id(0)
    part = tl.program_id(1)
    gid = RANK * LOCAL + expert
    lent_slots = 0
    for helper in tl.static_range(R):
        for slot in tl.static_range(SLOTS):
            if tl.load(slot_expert + helper * SLOTS + slot) == gid:
                lent_slots += 1
                _spin_until(ready + helper * SLOTS + slot, ticket, timeouts, TAG_GRAD_READY, ticks)
    if lent_slots > 0:
        tl.atomic_add(ready, 0, sem="acquire", scope="sys")
        tl.debug_barrier()
        _gather_plane(
            peer_ptrs,
            slot_expert,
            target1,
            share1,
            share_row,
            elems1,
            off_dw1,
            expert,
            part,
            gid,
            R,
            SLOTS,
            DT,
            HAS_SHARE,
            BLOCK,
            PARTS,
        )
        _gather_plane(
            peer_ptrs,
            slot_expert,
            target2,
            share2,
            share_row,
            elems2,
            off_dw2,
            expert,
            part,
            gid,
            R,
            SLOTS,
            DT,
            HAS_SHARE,
            BLOCK,
            PARTS,
        )
        tl.debug_barrier()
        for helper in tl.static_range(R):
            for slot in tl.static_range(SLOTS):
                if tl.load(slot_expert + helper * SLOTS + slot) == gid:
                    counter = done + helper * SLOTS + slot
                    before = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
                    if before == PARTS - 1:
                        tl.store(counter, 0)
                        recv = (tl.load(peer_ptrs + helper) + off_recv + slot * 8).to(
                            tl.pointer_type(tl.int64)
                        )
                        tl.atomic_xchg(recv, ticket, sem="release", scope="sys")


def _offset(heap, name):
    return int(getattr(heap.layout, name))


def wait_grad_received(heap) -> None:
    views = heap.views()
    _wait_grad_received_kernel[(heap.slots,)](
        views["grad_recv"], views["grad_wrote"], views["timeouts"], _SPIN_TICKS
    )


def publish_grad_ready(heap, ticket: int) -> None:
    views = heap.views()
    _publish_grad_ready_kernel[(heap.slots,)](
        heap.symm_mem.buffer_ptrs_dev,
        views["slot_expert"],
        views["grad_wrote"],
        _offset(heap, "grad_ready"),
        ticket,
        heap.num_experts // heap.num_ranks,
        heap.rank,
        SLOTS=heap.slots,
    )


def gather_grads(heap, ticket, target1, target2, share1, share2, share_row) -> None:
    """Add the own share (``share1`` / ``share2`` / ``share_row``; None when it already went into the
    targets) and every helper's gradient slots of this rank's lent experts into ``target1`` (dW1) and
    ``target2`` (dW2)."""
    if target1.dtype != target2.dtype or target1.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"balance: gradients of {target1.dtype} and {target2.dtype} are not gathered")
    assert target1.is_contiguous() and target2.is_contiguous()
    views = heap.views()
    local = heap.num_experts // heap.num_ranks
    elems1, elems2 = target1[0].numel(), target2[0].numel()
    _gather_grads_kernel[(local, _PARTS)](
        heap.symm_mem.buffer_ptrs_dev,
        views["slot_expert"],
        views["grad_ready"],
        views["grad_done"],
        views["timeouts"],
        target1.data_ptr(),
        target2.data_ptr(),
        (target1 if share1 is None else share1).data_ptr(),
        (target2 if share2 is None else share2).data_ptr(),
        views["slot_expert"] if share_row is None else share_row,
        elems1,
        elems2,
        _offset(heap, "dw1_slots"),
        _offset(heap, "dw2_slots"),
        _offset(heap, "grad_recv"),
        ticket,
        _SPIN_TICKS,
        heap.rank,
        R=heap.num_ranks,
        SLOTS=heap.slots,
        LOCAL=local,
        DT=tl.float32 if target1.dtype == torch.float32 else tl.bfloat16,
        HAS_SHARE=share1 is not None,
        BLOCK=_BLOCK,
        PARTS=_PARTS,
    )
