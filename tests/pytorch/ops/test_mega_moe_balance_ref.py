###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU checks for the balance reference. No device, no collectives.

The file name has no architecture tag, so the module marker opts the suite in on gfx1250.
"""

import pytest
import torch

from tests.pytorch.ops._ref_planner_ultraep import plan_ultraep
from tests.pytorch.ops.mega_moe_balance_ref import plan_ref, relabel_ref, resplit_ref

pytestmark = pytest.mark.gfx1250

_SEED = 20261211


def _skewed(num_ranks: int, num_experts: int, gen: torch.Generator) -> torch.Tensor:
    counts = torch.randint(0, 4, (num_ranks, num_experts), generator=gen, dtype=torch.int64)
    hot = max(1, num_experts // 32)
    expert = torch.randint(0, num_experts, (hot,), generator=gen)
    src = torch.randint(0, num_ranks, (hot,), generator=gen)
    extra = torch.randint(1, 24, (hot,), generator=gen)
    for i in range(hot):
        counts[int(src[i]), int(expert[i])] += int(extra[i])
    return counts


def _routes(counts: torch.Tensor) -> list:
    """One column of routes per rank, in expert order, plus an invalid and an out-of-range id."""
    num_ranks, num_experts = counts.shape
    out = []
    for rank in range(num_ranks):
        ids = []
        for expert, rows in enumerate(counts[rank].tolist()):
            ids.extend([expert] * int(rows))
        ids.extend([-1, num_experts + 5])
        out.append(torch.tensor(ids, dtype=torch.int64).view(-1, 1))
    return out


def _lent(slot_expert: torch.Tensor, num_local: int) -> torch.Tensor:
    num_ranks = slot_expert.shape[0]
    lent = torch.zeros(num_ranks, dtype=torch.int64)
    seen = [set() for _ in range(num_ranks)]
    for rank in range(num_ranks):
        for expert in slot_expert[rank].tolist():
            expert = int(expert)
            if expert < 0:
                continue
            owner = expert // num_local
            if expert not in seen[owner]:
                seen[owner].add(expert)
                lent[owner] += 1
    return lent


def _received(phys: list, width: int) -> torch.Tensor:
    num_ranks = len(phys)
    got = torch.zeros(num_ranks, dtype=torch.int64)
    for rows in phys:
        valid = rows.reshape(-1)
        valid = valid[valid >= 0]
        if valid.numel() == 0:
            continue
        dest = torch.div(valid, width, rounding_mode="floor")
        got += torch.bincount(dest.to(torch.int64), minlength=num_ranks)
    return got


def _expert_of(phys: torch.Tensor, slot_expert: torch.Tensor, num_local: int, slots: int) -> torch.Tensor:
    width = num_local + slots
    dest = torch.div(phys, width, rounding_mode="floor")
    local = torch.remainder(phys, width)
    expert = dest * num_local + local
    remote = local >= num_local
    if bool(remote.any()):
        slot = (local - num_local).clamp(min=0)
        gathered = slot_expert[dest.clamp(min=0), slot.clamp(min=0)]
        expert = torch.where(remote, gathered, expert)
    return expert


def test_plan_properties():
    gen = torch.Generator().manual_seed(_SEED)
    shapes = [(r, l, b, x) for r in (2, 4, 8) for l in (8, 32, 64) for b in (0, 1, 4) for x in (0, 1, 8)]
    for case in range(10000):
        num_ranks, num_local, slots, max_lend = shapes[case % len(shapes)]
        num_experts = num_ranks * num_local
        counts = _skewed(num_ranks, num_experts, gen)
        plan = plan_ref(counts, slots, max_lend=max_lend)
        expert_count = counts.sum(dim=0)
        assert torch.equal(plan.alloc.sum(dim=1), expert_count)
        assert int(_lent(plan.slot_expert, num_local).max()) <= max_lend
        unplanned = int(expert_count.view(num_ranks, num_local).sum(dim=1).max())
        assert int(plan.alloc.sum(dim=0).max()) <= unplanned
        if slots == 0 or max_lend == 0:
            assert torch.equal(plan.slot_expert, torch.full((num_ranks, slots), -1, dtype=torch.int64))
            owner = torch.arange(num_experts) // num_local
            expect = torch.zeros(num_experts, num_ranks, dtype=torch.int64)
            expect[torch.arange(num_experts), owner] = expert_count
            assert torch.equal(plan.alloc, expect)
        else:
            for rank in range(num_ranks):
                for expert in plan.slot_expert[rank].tolist():
                    if int(expert) >= 0:
                        assert int(plan.alloc[int(expert), rank]) > 0
                        assert int(expert) // num_local != rank
        routes = _routes(counts)
        phys = relabel_ref(routes, plan.alloc, plan.slot_expert, num_local, slots)
        assert _received(phys, num_local + slots).equal(plan.alloc.sum(dim=0))
        for src, (idx, rewritten) in enumerate(zip(routes, phys)):
            valid = (idx >= 0) & (idx < num_experts)
            assert torch.equal(rewritten < 0, ~valid)
            assert torch.equal(_expert_of(rewritten, plan.slot_expert, num_local, slots)[valid], idx[valid])
        # A later micro-batch keeps the first share, including the exact-count case.
        later = _skewed(num_ranks, num_experts, gen)
        again = resplit_ref(later, plan.alloc)
        assert torch.equal(again.sum(dim=1), later.sum(dim=0))
        same = resplit_ref(counts, plan.alloc)
        assert torch.equal(same, plan.alloc)
        for expert in range(num_experts):
            cnt = int(later.sum(dim=0)[expert])
            share = plan.alloc[expert]
            if int(share.sum()) == 0:
                owner = expert // num_local
                assert int(again[expert, owner]) == cnt
                assert int(again[expert].sum()) == cnt
            else:
                for rank in range(num_ranks):
                    if int(share[rank]) == 0:
                        assert int(again[expert, rank]) == 0


def test_resplit_bounds():
    """The integer cumulative share, including a remainder on the last positive rank."""
    counts = torch.tensor([[3, 0], [0, 5]], dtype=torch.int64)
    alloc0 = torch.tensor([[1, 1], [0, 0]], dtype=torch.int64)
    got = resplit_ref(counts, alloc0)
    # expert 0 has 3 rows against a 1:1 share: bounds (1*3)//2 = 1, then forced 3.
    assert torch.equal(got[0], torch.tensor([1, 2], dtype=torch.int64))
    # expert 1 had no first-plan rows. L = 1, so the owner is rank 1 and it takes all 5.
    assert torch.equal(got[1], torch.tensor([0, 5], dtype=torch.int64))
    same = resplit_ref(torch.tensor([[1, 0], [1, 0]], dtype=torch.int64), alloc0)
    assert torch.equal(same[0], alloc0[0])


def test_lend_cap_is_per_expert():
    """One lent expert may fill two helpers. A second expert of the same owner may not."""
    counts = torch.tensor([[9, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.int64)
    plan = plan_ref(counts, slots=1, max_lend=1)
    assert torch.equal(plan.alloc[0], torch.tensor([3, 3, 3], dtype=torch.int64))
    assert torch.equal(plan.slot_expert, torch.tensor([[-1], [0], [0]], dtype=torch.int64))

    counts = torch.tensor([[8, 8, 0, 0], [0, 0, 0, 0]], dtype=torch.int64)
    plan = plan_ref(counts, slots=2, max_lend=1)
    lent = {int(expert) for expert in plan.slot_expert[1].tolist() if int(expert) >= 0}
    assert lent == {0}
    assert int(plan.alloc[1, 1]) == 0


def test_relabel_scan_order():
    """Ordinals follow the (token, slot) scan, skip invalids, and count lower ranks first."""
    counts = torch.tensor([[5, 0], [0, 0]], dtype=torch.int64)
    plan = plan_ref(counts, slots=1, max_lend=1)
    assert torch.equal(plan.alloc, torch.tensor([[3, 2], [0, 0]], dtype=torch.int64))
    idx0 = torch.tensor([[0], [0], [-1], [0], [0], [0]], dtype=torch.int64)
    idx1 = torch.tensor([[-1]], dtype=torch.int64)
    phys = relabel_ref([idx0, idx1], plan.alloc, plan.slot_expert, 1, 1)
    # The invalid in the middle takes no ordinal, so the first three valids stay on the owner.
    assert torch.equal(phys[0], torch.tensor([[0], [0], [-1], [0], [3], [3]], dtype=torch.int64))

    counts = torch.tensor([[4, 0], [2, 0]], dtype=torch.int64)
    plan = plan_ref(counts, slots=1, max_lend=1)
    assert torch.equal(plan.alloc, torch.tensor([[3, 3], [0, 0]], dtype=torch.int64))
    phys = relabel_ref(
        [torch.tensor([[0], [0], [0], [0]]), torch.tensor([[0], [0]])],
        plan.alloc,
        plan.slot_expert,
        1,
        1,
    )
    # Rank 1 starts at global ordinal 4, which is already on the helper.
    assert torch.equal(phys[0], torch.tensor([[0], [0], [0], [3]], dtype=torch.int64))
    assert torch.equal(phys[1], torch.tensor([[3], [3]], dtype=torch.int64))


def test_matches_plan_ultraep():
    """A huge lend cap and no replica cost is the UltraEP planner, at gain 0 and at 0.125."""
    gen = torch.Generator().manual_seed(_SEED + 1)
    gains = ((0, 0.0), (125, 0.125))
    for case in range(2000):
        num_ranks = (2, 4, 8)[case % 3]
        num_local = (8, 32)[case % 2]
        slots = (1, 4)[case % 2]
        counts = _skewed(num_ranks, num_ranks * num_local, gen)
        permille, gain = gains[case % 2]
        got = plan_ref(
            counts,
            slots,
            max_lend=10**9,
            min_gain_permille=permille,
            replica_cost=0,
        )
        ref = plan_ultraep(counts, slots, min_gain=gain, replica_cost=0)
        assert torch.equal(got.alloc, ref.alloc), case
        assert torch.equal(got.slot_expert, ref.slot_expert), case
