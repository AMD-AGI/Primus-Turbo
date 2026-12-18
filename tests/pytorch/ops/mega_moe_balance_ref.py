###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU reference for the in-kernel balance planner.

``plan_ref`` is the UltraEP quota search in ``_ref_planner_ultraep.plan_ultraep`` with the
step-1 changes: a per-owner cap on distinct lent experts, an int64 ``min_gain``, and the
slot table filled in the order slots open (the remainder stays on the owner). ``resplit_ref``
re-splits a later micro-batch by the first plan's integer cumulative share. ``relabel_ref``
rewrites each route to the physical expert id ``rank * (L + B) + j``.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class BalancePlan:
    """``alloc[e, d]`` rows of expert ``e`` computed on rank ``d``; ``slot_expert[d, s]`` is the
    expert in slot ``s`` of rank ``d`` (-1 if empty)."""

    alloc: torch.Tensor
    slot_expert: torch.Tensor


def _owner_alloc(own: List[int], num_ranks: int) -> torch.Tensor:
    """Rows left on each owner, with no replica cells filled in yet."""
    num_experts = len(own)
    local = num_experts // num_ranks
    alloc = torch.zeros(num_experts, num_ranks, dtype=torch.int64)
    for expert, rows in enumerate(own):
        alloc[expert, expert // local] = rows
    return alloc


def _alloc_tensor(own: List[int], num_ranks: int, moves: Dict[Tuple[int, int], int]) -> torch.Tensor:
    alloc = _owner_alloc(own, num_ranks)
    for (expert, rank), rows in moves.items():
        alloc[expert, rank] = rows
    return alloc


def _shed(
    cnt: List[int],
    group: List[int],
    num_ranks: int,
    tau: int,
    slots: List[List[int]],
    new_replicas: bool,
    min_rows: int,
    block: int,
    replica_cost: int,
    max_lend: int,
) -> Optional[Tuple[List[int], Dict[Tuple[int, int], int], List[List[int]]]]:
    """Bring every rank to at most ``tau`` rows, or return None.

    ``max_lend`` caps how many distinct experts an owner may lend. An expert already placed on
    some helper in this attempt can open another replica without taking another unit. Both the
    cap counters and the "already lent" flags start empty on every call.
    """
    num_experts = len(cnt)
    local = num_experts // num_ranks
    own = list(cnt)
    moves: Dict[Tuple[int, int], int] = {}
    load = list(group)
    slots = [list(row) for row in slots]
    hosted = [set(expert for expert in row if expert >= 0) for row in slots]
    free = [row.count(-1) for row in slots]
    # Cleared on every call, including each probe of the binary search. An expert this attempt
    # has already opened may open another replica without taking another lend unit.
    hosted_any = [False] * num_experts
    lent = [0] * num_ranks
    over = sorted(
        (rank for rank in range(num_ranks) if load[rank] > tau),
        key=lambda rank: (-(load[rank] - tau), rank),
    )
    for rank in over:
        excess = load[rank] - tau
        experts = sorted(range(rank * local, (rank + 1) * local), key=lambda expert: (-own[expert], expert))
        for expert in experts:
            while excess > 0 and own[expert] > 0:
                dest, best = -1, None
                for cand in range(num_ranks):
                    if cand == rank:
                        continue
                    opens = expert not in hosted[cand]
                    if not (expert in hosted[cand] or (new_replicas and free[cand] > 0)):
                        continue
                    if opens and (not hosted_any[expert]) and lent[rank] >= max_lend:
                        continue
                    cand_load = load[cand] + (0 if expert in hosted[cand] else replica_cost)
                    if cand_load < tau and (best is None or load[cand] < best):
                        dest, best = cand, load[cand]
                if dest < 0:
                    break
                opens = expert not in hosted[dest]
                need = max(1, min_rows) if opens else 1
                room = tau - load[dest] - (replica_cost if opens else 0)
                delta = min(excess, room, own[expert])
                if delta < need:
                    # Past the excess rather than a remainder below min_rows, which would make tau
                    # non-monotone and break the binary search.
                    delta = min(need, room, own[expert])
                if block > 1 and delta < own[expert]:
                    delta -= delta % block
                if delta < need:
                    break
                if opens:
                    first = not hosted_any[expert]
                    slots[dest][slots[dest].index(-1)] = expert
                    hosted[dest].add(expert)
                    free[dest] -= 1
                    load[dest] += replica_cost
                    if first:
                        hosted_any[expert] = True
                        lent[rank] += 1
                own[expert] -= delta
                moves[(expert, dest)] = moves.get((expert, dest), 0) + delta
                load[rank] -= delta
                load[dest] += delta
                excess -= delta
            if excess <= 0:
                break
        if excess > 0:
            return None
    return own, moves, slots


def _smallest_tau(
    expert_count: List[int],
    num_ranks: int,
    slots: List[List[int]],
    new_replicas: bool,
    min_rows: int,
    block: int,
    replica_cost: int,
    max_lend: int,
) -> Tuple[torch.Tensor, List[List[int]]]:
    local = len(expert_count) // num_ranks
    group = [sum(expert_count[home * local : (home + 1) * local]) for home in range(num_ranks)]
    hi = max(group) if group else 0
    lo = -(-sum(expert_count) // num_ranks) if num_ranks else 0
    best = _shed(
        expert_count, group, num_ranks, hi, slots, new_replicas, min_rows, block, replica_cost, max_lend
    )
    if best is None:
        raise RuntimeError("balance: shedding the unplanned max load is infeasible")
    while lo < hi:
        mid = (lo + hi) // 2
        found = _shed(
            expert_count, group, num_ranks, mid, slots, new_replicas, min_rows, block, replica_cost, max_lend
        )
        if found is None:
            lo = mid + 1
        else:
            best, hi = found, mid
    own, moves, table = best
    return _alloc_tensor(own, num_ranks, moves), table


def plan_ref(
    counts: torch.Tensor,
    slots: int,
    max_lend: int = 8,
    min_rows: int = 1,
    block: int = 1,
    min_gain_permille: int = 0,
    replica_cost: int = 0,
) -> BalancePlan:
    """First micro-batch plan. ``counts`` is ``[R, E]`` int64 on CPU.

    ``min_gain_permille`` of 125 is the int64 form of a gain of 0.125. With ``max_lend`` at least
    the expert count and ``replica_cost`` 0, the result matches ``plan_ultraep`` at the same gain.
    """
    if counts.ndim != 2:
        raise ValueError(f"balance: counts must be [R, E], got {tuple(counts.shape)}")
    num_ranks, num_experts = counts.shape
    if num_ranks <= 0 or num_experts % num_ranks != 0:
        raise ValueError(f"balance: E={num_experts} is not divisible by R={num_ranks}")
    if slots < 0 or max_lend < 0:
        raise ValueError(f"balance: slots={slots} max_lend={max_lend} must be >= 0")
    expert_count = counts.sum(dim=0).to(torch.int64)
    cnt = [int(v) for v in expert_count.tolist()]
    local = num_experts // num_ranks
    empty = [[-1] * slots for _ in range(num_ranks)]
    alloc, table = _smallest_tau(cnt, num_ranks, empty, True, min_rows, block, replica_cost, max_lend)
    slot_expert = torch.tensor(table, dtype=torch.int64).view(num_ranks, slots)
    if min_gain_permille > 0 or replica_cost > 0:
        group = [sum(cnt[home * local : (home + 1) * local]) for home in range(num_ranks)]
        raw = max(group) if group else 0
        replicas = (slot_expert >= 0).sum(dim=1).tolist()
        row_load = alloc.sum(dim=0).tolist()
        cost_max = max(int(row_load[rank]) + replica_cost * int(replicas[rank]) for rank in range(num_ranks))
        total = sum(cnt)
        if min_gain_permille > 0:
            abandon = (raw - cost_max) * num_ranks * 1000 < min_gain_permille * total
        else:
            abandon = raw - cost_max <= 0
        if abandon:
            alloc = _owner_alloc(cnt, num_ranks)
            slot_expert = torch.full((num_ranks, slots), -1, dtype=torch.int64)
    return BalancePlan(alloc=alloc, slot_expert=slot_expert)


def resplit_ref(counts: torch.Tensor, alloc0: torch.Tensor) -> torch.Tensor:
    """Re-split ``counts`` by the first plan's per-expert share. Both tensors are int64 on CPU.

    Rank order is 0..R-1. A zero first-plan total sends every row to the owner. The last bound is
    forced to the new count so the rows sum exactly; a rank with a zero share stays at zero.
    """
    if counts.ndim != 2 or alloc0.ndim != 2:
        raise ValueError("balance: resplit expects counts [R, E] and alloc0 [E, R]")
    num_ranks, num_experts = counts.shape
    if alloc0.shape != (num_experts, num_ranks):
        raise ValueError(f"balance: alloc0 {tuple(alloc0.shape)} does not match counts {tuple(counts.shape)}")
    if num_experts % num_ranks != 0:
        raise ValueError(f"balance: E={num_experts} is not divisible by R={num_ranks}")
    local = num_experts // num_ranks
    expert_count = counts.sum(dim=0).to(torch.int64)
    share = alloc0.to(torch.int64)
    alloc = torch.zeros(num_experts, num_ranks, dtype=torch.int64)
    for expert in range(num_experts):
        cnt = int(expert_count[expert].item())
        row = [int(v) for v in share[expert].tolist()]
        total0 = sum(row)
        if total0 == 0:
            alloc[expert, expert // local] = cnt
            continue
        if cnt == total0:
            alloc[expert] = share[expert]
            continue
        cum = 0
        prev = 0
        for rank, rows in enumerate(row):
            cum += rows
            bound = cnt if rank == num_ranks - 1 else (cum * cnt) // total0
            alloc[expert, rank] = bound - prev
            prev = bound
    return alloc


def relabel_ref(
    topk_idx: List[torch.Tensor],
    alloc: torch.Tensor,
    slot_expert: torch.Tensor,
    num_local: int,
    slots: int,
) -> List[torch.Tensor]:
    """Rewrite each rank's routes to physical ids. Invalid routes (outside ``[0, E)``) become -1.

    The global ordinal of a route is the rows of the same expert from lower ranks, plus its
    position in this rank's (token, slot) scan. Rows go to the owner first, then to helpers in
    increasing rank. A helper's local index is ``L + slot``.
    """
    num_ranks = len(topk_idx)
    num_experts = alloc.shape[0]
    if alloc.shape != (num_experts, num_ranks):
        raise ValueError(f"balance: alloc {tuple(alloc.shape)} does not match {num_ranks} ranks")
    if slot_expert.shape != (num_ranks, slots):
        raise ValueError(f"balance: slot_expert {tuple(slot_expert.shape)} is not [{num_ranks}, {slots}]")
    if num_local <= 0 or num_experts != num_ranks * num_local:
        raise ValueError(f"balance: E={num_experts} is not R={num_ranks} times L={num_local}")
    width = num_local + slots
    slot_of: List[Dict[int, int]] = []
    for rank in range(num_ranks):
        found: Dict[int, int] = {}
        for slot in range(slots):
            expert = int(slot_expert[rank, slot].item())
            if expert >= 0:
                found[expert] = slot
        slot_of.append(found)

    counts = [torch.zeros(num_experts, dtype=torch.int64) for _ in range(num_ranks)]
    positions: List[torch.Tensor] = []
    for rank, idx in enumerate(topk_idx):
        if idx.ndim != 2:
            raise ValueError(f"balance: topk_idx[{rank}] must be [T, K]")
        pos = torch.full(idx.shape, -1, dtype=torch.int64)
        seen = [0] * num_experts
        tokens, choices = idx.shape
        values = idx.tolist()
        for token in range(tokens):
            for choice in range(choices):
                expert = int(values[token][choice])
                if 0 <= expert < num_experts:
                    pos[token, choice] = seen[expert]
                    seen[expert] += 1
                    counts[rank][expert] += 1
        positions.append(pos)

    prefix = [torch.zeros(num_experts, dtype=torch.int64) for _ in range(num_ranks)]
    running = [0] * num_experts
    for rank in range(num_ranks):
        prefix[rank] = torch.tensor(running, dtype=torch.int64)
        running = [running[expert] + int(counts[rank][expert].item()) for expert in range(num_experts)]

    alloc_rows = alloc.tolist()
    out: List[torch.Tensor] = []
    for rank, idx in enumerate(topk_idx):
        phys = torch.full(idx.shape, -1, dtype=torch.int64)
        values = idx.tolist()
        local_pos = positions[rank].tolist()
        src_prefix = prefix[rank].tolist()
        tokens, choices = idx.shape
        for token in range(tokens):
            for choice in range(choices):
                expert = int(values[token][choice])
                if not 0 <= expert < num_experts:
                    continue
                ordinal = int(src_prefix[expert]) + int(local_pos[token][choice])
                owner = expert // num_local
                order = [owner] + [dest for dest in range(num_ranks) if dest != owner]
                cursor = 0
                dest_rank = -1
                for dest in order:
                    rows = int(alloc_rows[expert][dest])
                    if ordinal < cursor + rows:
                        dest_rank = dest
                        break
                    cursor += rows
                if dest_rank < 0:
                    raise RuntimeError(f"balance: route ordinal {ordinal} of expert {expert} is past alloc")
                if dest_rank == owner:
                    phys[token, choice] = dest_rank * width + (expert % num_local)
                else:
                    slot = slot_of[dest_rank].get(expert)
                    if slot is None:
                        raise RuntimeError(
                            f"balance: expert {expert} has rows on rank {dest_rank} but no slot"
                        )
                    phys[token, choice] = dest_rank * width + num_local + slot
        out.append(phys)
    return out
