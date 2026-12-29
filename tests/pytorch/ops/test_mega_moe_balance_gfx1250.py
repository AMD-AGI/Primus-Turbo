###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Device planner, identity relabel, and the forward slot push."""

import contextlib
import math
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.utils.checkpoint
import triton
import triton.language as tl
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import instantiate_parametrized_tests, run_tests
from triton.language.extra.hip import memrealtime

import primus_turbo.pytorch  # noqa: F401
from primus_turbo.flydsl.mega.gfx1250 import balance_heap
from primus_turbo.flydsl.mega.gfx1250.balance_heap import get_balance_heap
from primus_turbo.flydsl.mega.gfx1250.balance_kernel import run_balance
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.fused_mega_moe.mega_moe_fp8_weights import (
    _WEIGHT_GENERATION,
    advance_weight_generation,
    weight_generation,
)
from primus_turbo.pytorch.ops.moe.fused_mega_moe import (
    BalanceConfig,
    fused_mega_moe,
    gather_balance_grads,
)
from tests.pytorch.ops.mega_gfx1250_ep_utils import gather_rows, late_rank, poison_mega_heap
from tests.pytorch.ops.mega_moe_balance_ref import plan_ref, relabel_ref, resplit_ref
from tests.pytorch.ops.test_mega_bf16_gfx1250_fused_moe import _reference, _snr

if not is_gfx1250():
    pytest.skip("gfx1250 kernels", allow_module_level=True)

_MISMATCH = Path(tempfile.gettempdir())
_HIDDEN = 128
_INTER = 128


_RELEASE_TICKS = 300_000_000  # about 3 s of the 100 MHz real-time counter


def _lend_cfg(**kwargs):
    """The tests check the lending mechanism, so they plan with no gain threshold unless they set one."""
    kwargs.setdefault("min_gain_permille", 0)
    return BalanceConfig(**kwargs)


@triton.jit
def _release_ticket_late(ticket, value, count, ticks):
    start = memrealtime()
    while memrealtime() - start < ticks:
        pass
    offs = tl.arange(0, 16)
    mask = offs < count
    tl.store(ticket + offs, tl.load(value + offs, mask=mask), mask=mask)


def _print_errors(test):
    """Show a rank's exception at once: the other ranks wait in a collective for it until the run times out."""
    import functools
    import traceback

    @functools.wraps(test)
    def run(self, *args, **kwargs):
        try:
            return test(self, *args, **kwargs)
        except BaseException:
            print(f"rank {self.rank} {test.__name__} failed:\n{traceback.format_exc()}", flush=True)
            raise

    return run


@contextlib.contextmanager
def _no_host_sync():
    """Fail on a host sync while the body queues its kernels. A barrier lives in the host gather only."""

    def refuse(*args, **kwargs):
        raise AssertionError("the gather synchronised with the host")

    torch.cuda.set_sync_debug_mode("error")
    synchronize = torch.cuda.synchronize
    torch.cuda.synchronize = refuse
    try:
        yield
    finally:
        torch.cuda.synchronize = synchronize
        torch.cuda.set_sync_debug_mode("default")


def _only_world(*worlds, reason):
    """Skip in the main process: ``pytest.skip`` inside a worker counts as a failure and poisons the class."""
    return pytest.mark.skipif(torch.cuda.device_count() not in worlds, reason=reason)


def _same(got: torch.Tensor, ref: torch.Tensor) -> bool:
    return torch.equal(
        got.detach().to(dtype=torch.int64, device="cpu"), ref.to(dtype=torch.int64, device="cpu")
    )


def _make_topks(gen, num_ranks, num_experts, tokens, topk):
    """One [T, K] per rank, same on every caller of this seed, with one out-of-range id."""
    cap = tokens * topk
    topks = []
    for _rank in range(num_ranks):
        n_valid = int(torch.randint(0, cap, (1,), generator=gen).item())
        n_valid = min(n_valid, cap - 1)
        weights = torch.rand(num_experts, generator=gen).clamp_min(1e-6).pow(4)
        probs = weights / weights.sum()
        picks = (
            torch.multinomial(probs, n_valid, replacement=True, generator=gen).to(torch.int64)
            if n_valid
            else torch.empty(0, dtype=torch.int64)
        )
        flat = torch.full((cap,), -1, dtype=torch.int64)
        if n_valid:
            flat[:n_valid] = picks
        flat[n_valid] = num_experts + 5
        flat = flat[torch.randperm(cap, generator=gen)]
        topks.append(flat.view(tokens, topk).contiguous())
    return topks


def _counts_of(topks, num_experts):
    counts = torch.zeros(len(topks), num_experts, dtype=torch.int64)
    for rank, idx in enumerate(topks):
        valid = (idx >= 0) & (idx < num_experts)
        if bool(valid.any()):
            counts[rank] = torch.bincount(idx[valid].to(torch.int64), minlength=num_experts)
    return counts


def _save_mismatch(rank, tag, payload):
    _MISMATCH.mkdir(parents=True, exist_ok=True)
    path = _MISMATCH / f"mismatch_r{rank}_{tag}.pt"
    torch.save(payload, path)
    print(f"balance mismatch saved {path}", flush=True)


@instantiate_parametrized_tests
class MegaMoEBalanceGfx1250Test(MultiProcContinuousTest):
    timeout = timedelta(seconds=7000)

    @classmethod
    def backend_str(cls) -> str:
        return "nccl"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _flags(self, heap):
        gen = weight_generation()
        is_first = gen != heap.planned_gen
        if is_first:
            heap.planned_gen = gen
            heap.push_seq += 1
        return is_first, heap.push_seq

    def _check_calls(self, heap, cfg, topk_sets, num_local, tag):
        """Three micro-batches. The first plans; the next two resplit. One world barrier per launch."""
        num_ranks = self.world_size
        slots = cfg.slots
        ref_plan = None
        slot_ref = None
        device_slots = []
        for call, topks in enumerate(topk_sets):
            counts = _counts_of(topks, num_ranks * num_local)
            if call == 0:
                ref_plan = plan_ref(
                    counts,
                    slots,
                    max_lend=cfg.max_lend,
                    min_rows=cfg.min_rows,
                    block=cfg.block,
                    min_gain_permille=cfg.min_gain_permille,
                    replica_cost=cfg.replica_cost,
                )
                alloc_ref = ref_plan.alloc
                slot_ref = ref_plan.slot_expert
            else:
                alloc_ref = resplit_ref(counts, ref_plan.alloc)
            phys_ref = relabel_ref(topks, alloc_ref, slot_ref, num_local, slots)[self.rank]
            is_first, ticket = self._flags(heap)
            got = run_balance(topks[self.rank].to(self.device), dist.group.WORLD, cfg, heap, is_first, ticket)
            alloc_ok = _same(got.alloc, alloc_ref)
            slot_ok = _same(got.slot_expert, slot_ref)
            phys_ok = _same(got.phys_topk, phys_ref)
            device_slots.append(got.slot_expert.detach().to(dtype=torch.int64, device="cpu"))
            ok = alloc_ok and slot_ok and phys_ok
            if not ok:
                _save_mismatch(
                    self.rank,
                    f"{tag}_c{call}",
                    {
                        "call": call,
                        "topks": topks,
                        "alloc_ref": alloc_ref,
                        "alloc_got": got.alloc.cpu(),
                        "slot_ref": slot_ref,
                        "slot_got": got.slot_expert.cpu(),
                        "phys_ref": phys_ref,
                        "phys_got": got.phys_topk.cpu(),
                        "alloc_ok": alloc_ok,
                        "slot_ok": slot_ok,
                        "phys_ok": phys_ok,
                    },
                )
            flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=self.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if int(flag.item()) != 1:
                raise AssertionError(f"balance bitwise mismatch {tag} call {call}")
        same_slots = device_slots[0].equal(device_slots[1]) and device_slots[0].equal(device_slots[2])
        flag = torch.tensor([1 if same_slots else 0], dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if int(flag.item()) != 1:
            raise AssertionError(f"balance slot_expert changed across the step {tag}")

    def _random_groups(self, num_local, slots, max_lend, tokens, topk, groups, seed):
        torch.cuda.set_device(self.device)
        num_ranks = self.world_size
        num_experts = num_ranks * num_local
        heap = get_balance_heap(
            dist.group.WORLD,
            layer=num_local * 10 + max_lend,
            num_experts=num_experts,
            slots=slots,
            hidden=_HIDDEN,
            intermediate=_INTER,
        )
        cfg = _lend_cfg(layer=heap.layer, slots=slots, max_lend=max_lend)
        for group_i in range(groups):
            sets = []
            for call in range(3):
                gen = torch.Generator().manual_seed(seed + group_i * 10 + call)
                sets.append(_make_topks(gen, num_ranks, num_experts, tokens, topk))
            tag = f"L{num_local}_X{max_lend}_g{group_i}_t{tokens}"
            self._check_calls(heap, cfg, sets, num_local, tag)
            advance_weight_generation()
        print(
            f"balance bitwise ok world={num_ranks} L={num_local} X={max_lend} groups={groups} T={tokens}",
            flush=True,
        )

    @_only_world(2, reason="smoke runs on EP2")
    def test_plan_smoke(self):
        self._random_groups(num_local=8, slots=1, max_lend=1, tokens=32, topk=4, groups=2, seed=11)

    @_only_world(2, 4, reason="plan_bitwise is EP2 or EP4")
    def test_plan_bitwise(self):
        for num_local in (32, 64):
            for max_lend in (0, 1, 8):
                self._random_groups(
                    num_local=num_local,
                    slots=4,
                    max_lend=max_lend,
                    tokens=256,
                    topk=8,
                    groups=200,
                    seed=20261212 + num_local * 100 + max_lend,
                )

    @_only_world(2, 4, reason="plan_default_gain is EP2 or EP4")
    def test_plan_default_gain(self):
        """The default config's gain threshold on the device matches the reference, keeps the plan when it
        pays and drops it (nothing lent) when it does not, including near-uniform routing that would lend at 0."""
        torch.cuda.set_device(self.device)
        num_ranks = self.world_size
        num_local, slots, max_lend = 32, 4, 8
        num_experts = num_ranks * num_local
        heap = get_balance_heap(
            dist.group.WORLD,
            layer=870 + num_ranks,
            num_experts=num_experts,
            slots=slots,
            hidden=_HIDDEN,
            intermediate=_INTER,
        )
        cfg = BalanceConfig(layer=heap.layer, slots=slots, max_lend=max_lend)
        if cfg.min_gain_permille <= 0:
            raise AssertionError("the default config has no gain threshold")
        kept = dropped = 0
        for group_i in range(101):
            gen = torch.Generator().manual_seed(20261215 + group_i)
            if group_i == 100:
                uniform = [torch.randint(0, num_experts, (4096, 8), generator=gen) for _ in range(num_ranks)]
                sets = [uniform, uniform, uniform]
            else:
                sets = [_make_topks(gen, num_ranks, num_experts, 256, 8) for _ in range(3)]
            counts = _counts_of(sets[0], num_experts)
            lends_at_0 = bool(
                (plan_ref(counts, slots, max_lend=max_lend, min_gain_permille=0).slot_expert >= 0).any()
            )
            self._check_calls(heap, cfg, sets, num_local, f"T3c_g{group_i}")
            lends = bool((heap.views()["slot_expert"] >= 0).any())
            kept += int(lends)
            dropped += int(lends_at_0 and not lends)
            if group_i == 100 and (lends or not lends_at_0):
                raise AssertionError(f"uniform routing: lends={lends} lends_at_0={lends_at_0}")
            advance_weight_generation()
        if kept == 0 or dropped == 0:
            raise AssertionError(f"kept={kept} dropped={dropped}: both outcomes must occur")
        print(f"balance plan_default_gain ok world={num_ranks} kept={kept} dropped={dropped}", flush=True)

    @_only_world(4, reason="the first-batch timing is EP4")
    def test_plan_every_forward(self):
        """EP4 hotrank. A new weight generation before every forward, so each one plans and pushes."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        num_experts = local * self.world_size
        w1, w2 = self._weights(local, hidden, inter, 9100)
        logits = self._skew_logits("hotrank", 2.0, num_experts)
        cfg = _lend_cfg(layer=910, slots=4, max_lend=8)
        group = dist.group.WORLD
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)

        def once(balance, seed):
            advance_weight_generation()
            x = torch.randn(tokens, hidden, device=self.device).to(torch.bfloat16)
            idx, weight = self._sample_routes(logits, tokens, topk, seed=seed)
            self._sync()
            start.record()
            with torch.no_grad():
                fused_mega_moe(group, x, idx, weight, w1, w2, balance=balance)
            end.record()
            end.synchronize()
            return start.elapsed_time(end)

        def worst(balance, seed0):
            once(balance, seed0)
            return max(once(balance, seed0 + 1 + i) for i in range(20))

        local_ms = torch.tensor([worst(None, 9200), worst(cfg, 9400)], device=self.device)
        gathered = [torch.empty(2, device=self.device) for _ in range(self.world_size)]
        dist.all_gather(gathered, local_ms)
        heap = get_balance_heap(
            group,
            layer=cfg.layer,
            num_experts=num_experts,
            slots=4,
            hidden=hidden,
            intermediate=inter,
        )
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("every-forward timeouts")
        if self.rank == 0:
            off = sorted(float(row[0]) for row in gathered)
            on = sorted(float(row[1]) for row in gathered)
            mid = len(off) // 2
            print(
                f"balance every-forward off_ms={off} on_ms={on} "
                f"median_off={off[mid]:.3f} median_on={on[mid]:.3f}",
                flush=True,
            )

    def _skew_logits(self, kind, param, num_experts):
        """Same popularity as the layer benchmark: hotrank multiplies rank 0, zipf is 1/(order+1)**s."""
        local = num_experts // self.world_size
        if kind == "hotrank":
            logits = torch.zeros(num_experts, dtype=torch.float32)
            logits[:local] = math.log(param)
            return logits
        order = torch.empty(num_experts, dtype=torch.float64)
        perm = torch.randperm(num_experts, generator=torch.Generator().manual_seed(1234))
        order[perm] = torch.arange(num_experts, dtype=torch.float64)
        return (-param * torch.log(order + 1)).float()

    def _sample_routes(self, logits, num_tokens, num_topk, seed):
        gen = torch.Generator(device=self.device).manual_seed(seed + self.rank)
        u = torch.rand(num_tokens, logits.numel(), device=self.device, generator=gen).clamp_(min=1e-20)
        scores = logits.to(self.device) - torch.log(-torch.log(u))
        idx = scores.topk(num_topk, dim=-1).indices.to(torch.int64)
        weight = torch.rand(num_tokens, num_topk, device=self.device, generator=gen) + 0.5
        return idx, (weight / weight.sum(dim=-1, keepdim=True)).float()

    @_only_world(1, 2, 4, reason="identity runs on EP1, EP2 or EP4")
    def test_identity_rewrite(self):
        """max_lend 0 relabels onto the owner. The output matches balance=None on fresh inputs."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk, slots = 7168, 2048, 32, 4096, 8, 4
        num_experts = local * self.world_size
        group = dist.group.WORLD
        for kind_i, (kind, param) in enumerate((("hotrank", 2.0), ("zipf", 1.2))):
            gen = torch.Generator(device=self.device).manual_seed(50 + kind_i + self.rank)
            w1 = torch.randn(local, 2 * inter, hidden, device=self.device, generator=gen).to(torch.bfloat16)
            w2 = torch.randn(local, hidden, inter, device=self.device, generator=gen).to(torch.bfloat16)
            cfg = _lend_cfg(layer=300 + kind_i, slots=slots, max_lend=0)
            logits = self._skew_logits(kind, param, num_experts)
            saved = []
            for call in range(2):
                x = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
                idx, weight = self._sample_routes(logits, tokens, topk, seed=80 + kind_i * 10 + call)
                with torch.no_grad():
                    plain = fused_mega_moe(group, x, idx, weight, w1, w2)
                saved.append((x, idx, weight, plain))
            for call, (x, idx, weight, plain) in enumerate(saved):
                with torch.no_grad():
                    balanced = fused_mega_moe(group, x, idx, weight, w1, w2, balance=cfg)
                if not torch.equal(balanced, plain):
                    diff = (balanced.float() - plain.float()).abs()
                    raise AssertionError(
                        f"identity mismatch {kind} call {call} max {float(diff.max())} "
                        f"at {tuple(int(v) for v in (diff == diff.max()).nonzero()[0])}"
                    )
            heap = get_balance_heap(
                group,
                layer=cfg.layer,
                num_experts=num_experts,
                slots=slots,
                hidden=hidden,
                intermediate=inter,
            )
            if heap.call_seq != 2 or heap.push_seq != 1:
                raise AssertionError(
                    f"identity did not enter the planner {kind} call_seq={heap.call_seq} push_seq={heap.push_seq}"
                )
            print(f"balance identity ok world={self.world_size} {kind}:{param} calls=2", flush=True)

    def _proxy(self):
        return 7168, 2048, 32, 4096, 8

    def _weights(self, local, hidden, inter, seed):
        gen = torch.Generator(device=self.device).manual_seed(seed + self.rank)
        w1 = torch.randn(local, 2 * inter, hidden, device=self.device, generator=gen).to(torch.bfloat16)
        w2 = torch.randn(local, hidden, inter, device=self.device, generator=gen).to(torch.bfloat16)
        return w1, w2

    def _overload_routes(self, tokens, topk, num_experts, seed, hot=2):
        """80% of tokens route to global experts ``0 .. hot-1`` plus other distinct experts."""
        gen = torch.Generator(device=self.device).manual_seed(seed + self.rank)
        score = torch.rand(tokens, num_experts, device=self.device, generator=gen)
        idx = score.topk(topk, dim=-1).indices.to(torch.int64)
        take = torch.rand(tokens, device=self.device, generator=gen) < 0.8
        forced = idx.clone()
        forced[:, :hot] = torch.arange(hot, device=self.device)
        rest = torch.rand(tokens, num_experts - hot, device=self.device, generator=gen)
        forced[:, hot:] = rest.topk(topk - hot, dim=-1).indices + hot
        idx = torch.where(take[:, None], forced, idx)
        weight = torch.rand(tokens, topk, device=self.device, generator=gen) + 0.5
        return idx, (weight / weight.sum(dim=-1, keepdim=True)).float()

    def _logical_ref(self, x, idx, weight, w1, w2):
        gx, row0 = gather_rows(x.float())
        gidx = gather_rows(idx)[0]
        gw = gather_rows(weight)[0]
        gw1 = gather_rows(w1.float())[0]
        gw2 = gather_rows(w2.float())[0]
        got = _reference(gx, gidx, gw, gw1, gw2, None)
        return got[row0 : row0 + x.shape[0]].detach()

    def _min_snr(self, got, ref):
        value = float("-inf") if not torch.isfinite(got).all() else _snr(got, ref)
        packed = torch.tensor([value], device=self.device)
        dist.all_reduce(packed.nan_to_num_(nan=float("-inf")), op=dist.ReduceOp.MIN)
        return float(packed)

    def _reduced(self, value, op):
        packed = torch.tensor([value], dtype=torch.float64, device=self.device)
        dist.all_reduce(packed, op=op)
        return float(packed)

    def _check_pair(self, y_on, y_off, ref, label):
        on_db = self._min_snr(y_on, ref)
        off_db = self._min_snr(y_off, ref)
        if on_db < 40 or on_db < off_db - 6:
            raise AssertionError(f"{label} snr on {on_db:.1f} dB, off {off_db:.1f} dB")
        same = self._reduced(1.0 if torch.equal(y_on, y_off) else 0.0, dist.ReduceOp.MIN)
        return on_db, off_db, bool(same)

    def _layer_heap(self, layer, local, slots, hidden, inter):
        return get_balance_heap(
            dist.group.WORLD,
            layer=layer,
            num_experts=local * self.world_size,
            slots=slots,
            hidden=hidden,
            intermediate=inter,
        )

    @staticmethod
    def _poison_grad_buffers(heap):
        """NaN in the gradient slots and the own-share rows: a first backward must overwrite what it uses."""
        heap.views()["dw1_slots"].fill_(float("nan"))
        heap.views()["dw2_slots"].fill_(float("nan"))
        if heap.share is not None:
            heap.share[0].fill_(float("nan"))
            heap.share[1].fill_(float("nan"))

    def _sync(self):
        torch.cuda.synchronize()
        dist.barrier()

    @_print_errors
    @_only_world(2, reason="256 local experts plus slots need EP2")
    def test_forward_physical_expert_tail(self):
        """The 256-thread prologue must also build the tables for experts 256 through 259."""
        torch.cuda.set_device(self.device)
        from unittest.mock import patch

        from primus_turbo.flydsl.mega.gfx1250 import dispatch_prologue_kernel as prologue

        tuner = prologue._compiled_dispatch_prologue
        config = prologue.Config(num_cu=prologue._GRID_BLOCKS[0], num_threads=256)

        def launch(**kwargs):
            return tuner._run_config(config, (), kwargs)

        hidden, inter, local, slots = 512, 512, 256, 4
        w1, w2 = self._weights(local, hidden, inter, 79)
        idx, weight = self._overload_routes(512, 8, local * self.world_size, seed=82)
        x = torch.randn(512, hidden, device=self.device, dtype=torch.bfloat16)
        cfg = _lend_cfg(layer=471, slots=slots, max_lend=8, min_rows=1)
        group = dist.group.WORLD
        with torch.no_grad(), patch.object(prologue, "_compiled_dispatch_prologue", launch):
            ref = self._logical_ref(x, idx, weight, w1, w2)
            off = fused_mega_moe(group, x, idx, weight, w1, w2)
            on = fused_mega_moe(group, x, idx, weight, w1, w2, balance=cfg)
        heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
        if not (heap.views()["slot_expert"] >= 0).any():
            raise AssertionError("no expert lent")
        self._check_pair(on, off, ref, "physical expert tail")
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX):
            raise AssertionError("physical expert tail timeouts")

    @_only_world(2, reason="forward smoke is EP2")
    def test_forward_smoke(self):
        """One overloaded layer, two steps, two forwards each. The second step pushes again."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots, group = 1, dist.group.WORLD
        num_experts = local * self.world_size
        w1, w2 = self._weights(local, hidden, inter, 7)
        w1_b = torch.randn_like(w1)
        w2_b = torch.randn_like(w2)
        saved_w = [(w1.clone(), w2.clone()), (w1_b.clone(), w2_b.clone())]
        cfg = _lend_cfg(layer=410, slots=slots, max_lend=8, min_rows=1)
        cases = []
        for step in range(2):
            w1.copy_(saved_w[step][0])
            w2.copy_(saved_w[step][1])
            for call in range(2):
                gen = torch.Generator(device=self.device).manual_seed(1000 + step * 10 + call + self.rank)
                x = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
                idx, weight = self._overload_routes(tokens, topk, num_experts, seed=1100 + step * 10 + call)
                cases.append((step, call, x, idx, weight, w1.clone(), w2.clone()))

        def replay(balance, watch):
            outs, seen, before = [], False, 0
            for step, call, x, idx, weight, sw1, sw2 in cases:
                if seen and call == 0:
                    advance_weight_generation()
                seen = True
                w1.copy_(sw1)
                w2.copy_(sw2)
                with torch.no_grad():
                    y = fused_mega_moe(group, x, idx, weight, w1, w2, balance=balance)
                self._sync()
                outs.append(y)
                if not watch:
                    continue
                heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
                delta = int(heap.views()["push_count"][0]) - before
                before = int(heap.views()["push_count"][0])
                later = self._reduced(1.0 if call and delta else 0.0, dist.ReduceOp.MAX)
                if later:
                    raise AssertionError(f"step {step} later call moved push_count by {delta}")
                if step == 1 and call == 0 and self._reduced(delta, dist.ReduceOp.MAX) <= 0:
                    raise AssertionError("step 2 did not push")
                timeouts = int(heap.views()["timeouts"].sum())
                if self._reduced(timeouts, dist.ReduceOp.MAX) != 0:
                    raise AssertionError(f"timeouts {timeouts}")
            return outs

        plain = replay(None, False)
        pushed = replay(cfg, True)
        heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
        if self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX) < 1:
            raise AssertionError("smoke lent no expert")
        for i, ((_, _, x, idx, weight, sw1, sw2), y_off, y_on) in enumerate(zip(cases, plain, pushed)):
            ref = self._logical_ref(x, idx, weight, sw1, sw2)
            on_db, off_db, _same = self._check_pair(y_on, y_off, ref, f"smoke call {i}")
            if self.rank == 0:
                print(f"balance slot_push call {i} snr_on={on_db:.1f} snr_off={off_db:.1f}", flush=True)
        if self.rank == 0:
            print("balance slot_push smoke ok", flush=True)

    @_only_world(2, 4, reason="forward correctness is EP2 or EP4")
    def test_forward_correct(self):
        """Hotrank and zipf against the logical fp32 reference. EP4 hotrank also times 20 forwards."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots, group = 4, dist.group.WORLD
        num_experts = local * self.world_size
        for kind_i, (kind, param) in enumerate((("hotrank", 2.0), ("zipf", 1.2))):
            w1, w2 = self._weights(local, hidden, inter, 20 + kind_i)
            cfg = _lend_cfg(layer=500 + kind_i + 10 * self.world_size, slots=slots, max_lend=8, min_rows=1)
            logits = self._skew_logits(kind, param, num_experts)
            cases = []
            for call in range(2):
                gen = torch.Generator(device=self.device).manual_seed(30 + kind_i * 10 + call + self.rank)
                x = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
                idx, weight = self._sample_routes(logits, tokens, topk, seed=90 + kind_i * 10 + call)
                cases.append((x, idx, weight))
            plain = []
            for x, idx, weight in cases:
                with torch.no_grad():
                    plain.append(fused_mega_moe(group, x, idx, weight, w1, w2))
                self._sync()
            for call, ((x, idx, weight), y_off) in enumerate(zip(cases, plain)):
                with torch.no_grad():
                    y_on = fused_mega_moe(group, x, idx, weight, w1, w2, balance=cfg)
                self._sync()
                ref = self._logical_ref(x, idx, weight, w1, w2)
                on_db, off_db, same = self._check_pair(y_on, y_off, ref, f"forward_ref {kind} call {call}")
                if self.rank == 0:
                    print(
                        f"balance forward_ref world={self.world_size} {kind}:{param} call={call} "
                        f"snr_on={on_db:.1f} snr_off={off_db:.1f} bitwise={int(same)}",
                        flush=True,
                    )
            if self.world_size == 4 and kind == "hotrank":
                self._time_forwards(w1, w2, logits, cfg, tokens, topk, hidden)
        heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("timeouts")

    def _time_forwards(self, w1, w2, logits, cfg, tokens, topk, hidden):
        group = dist.group.WORLD
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)

        def once(balance, seed):
            x = torch.randn(tokens, hidden, device=self.device).to(torch.bfloat16)
            idx, weight = self._sample_routes(logits, tokens, topk, seed=seed)
            self._sync()
            start.record()
            with torch.no_grad():
                fused_mega_moe(group, x, idx, weight, w1, w2, balance=balance)
            end.record()
            end.synchronize()
            return start.elapsed_time(end)

        def median(balance, seed0):
            once(balance, seed0)
            samples = sorted(once(balance, seed0 + 1 + i) for i in range(20))
            return samples[len(samples) // 2]

        off_ms = self._reduced(median(None, 2000), dist.ReduceOp.MAX)
        on_ms = self._reduced(median(cfg, 3000), dist.ReduceOp.MAX)
        if self.rank == 0:
            print(
                f"balance forward_ref timing world=4 hotrank median_ms off={off_ms:.3f} on={on_ms:.3f}",
                flush=True,
            )

    @_only_world(2, reason="cross-layer push is EP2")
    def test_forward_layers(self):
        """Four layers, two steps. Slot bytes match the owner; a new tensor for the layer is refused."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots, group = 4, dist.group.WORLD
        num_experts = local * self.world_size
        for layer in range(4):
            w1, w2 = self._weights(local, hidden, inter, 40 + layer)
            w1_b, w2_b = torch.randn_like(w1), torch.randn_like(w2)
            held = [(w1.clone(), w2.clone()), (w1_b, w2_b)]
            cfg = _lend_cfg(layer=600 + layer, slots=slots, max_lend=8, min_rows=1)
            for step in range(2):
                w1.copy_(held[step][0])
                w2.copy_(held[step][1])
                if step:
                    self._sync()
                    advance_weight_generation()
                for call in range(2):
                    x = torch.randn(tokens, hidden, device=self.device).to(torch.bfloat16)
                    idx, weight = self._overload_routes(
                        tokens, topk, num_experts, seed=4000 + layer * 20 + step * 5 + call
                    )
                    heap = (
                        self._layer_heap(cfg.layer, local, slots, hidden, inter)
                        if call or step or layer
                        else None
                    )
                    before = 0 if heap is None else int(heap.views()["push_count"][0])
                    y_off = None
                    if call == 0:
                        with torch.no_grad():
                            y_off = fused_mega_moe(group, x, idx, weight, w1, w2)
                        self._sync()
                    with torch.no_grad():
                        y = fused_mega_moe(group, x, idx, weight, w1, w2, balance=cfg)
                    self._sync()
                    heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
                    delta = int(heap.views()["push_count"][0]) - before
                    views = heap.views()
                    se = views["slot_expert"]
                    n_lent = 0
                    for dest in range(self.world_size):
                        for slot in range(slots):
                            expert = int(se[dest, slot])
                            if expert >= 0 and expert // local == self.rank:
                                n_lent += 1
                    expect = 0 if call else n_lent
                    if self._reduced(0.0 if delta == expect else 1.0, dist.ReduceOp.MAX):
                        raise AssertionError(
                            f"layer {layer} step {step} call {call} push_count {delta}, lent slots {n_lent}"
                        )
                    self._slots_match(views, se, w1, w2, local, slots)
                    if call == 0:
                        ref = self._logical_ref(x, idx, weight, w1, w2)
                        on_db, off_db, _same = self._check_pair(
                            y, y_off, ref, f"slot_bytes layer {layer} step {step}"
                        )
                        if self.rank == 0:
                            print(
                                f"balance slot_bytes layer {layer} step {step} snr_on={on_db:.1f} "
                                f"snr_off={off_db:.1f} lent={n_lent}",
                                flush=True,
                            )
                if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
                    raise AssertionError(f"layer {layer} timeouts")
            fresh = torch.randn_like(w1)
            with self.assertRaises(RuntimeError) as caught:
                with torch.no_grad():
                    fused_mega_moe(group, x, idx, weight, fresh, w2, balance=cfg)
            if "got different weights" not in str(caught.exception):
                raise AssertionError(f"unexpected weight error: {caught.exception}")
        if self.rank == 0:
            print(
                "balance slot_bytes ok; WAR is by the enter barrier, this test does not prove it", flush=True
            )

    def _slots_match(self, views, slot_expert, w1, w2, local, slots):
        bad = 0.0
        for dest in range(self.world_size):
            for slot in range(slots):
                expert = int(slot_expert[dest, slot])
                if expert < 0:
                    continue
                owner = expert // local
                src1 = w1[expert % local].contiguous() if self.rank == owner else torch.empty_like(w1[0])
                src2 = w2[expert % local].contiguous() if self.rank == owner else torch.empty_like(w2[0])
                dist.broadcast(src1, src=owner)
                dist.broadcast(src2, src=owner)
                if self.rank == dest and (
                    not torch.equal(views["w1_slots"][slot], src1)
                    or not torch.equal(views["w2_slots"][slot], src2)
                ):
                    bad = 1.0
        if self._reduced(bad, dist.ReduceOp.MAX):
            raise AssertionError("a helper slot does not match the owner weight")

    @_print_errors
    @_only_world(2, reason="a rank's own W1 past 2^31 words needs 192 experts per rank, EP2")
    def test_forward_push_past_8gib(self):
        """A rank's own W1 of 192 experts at hidden 7168, intermediate 2048 is 10.5 GiB, past 2^31
        4-byte words. Routing every token to rank 0's last expert lends it; its slot must hold that
        expert's rows, whose source offset passes 2^31 words. Checks the push only, not the GEMM output."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk, slots = 7168, 2048, 192, 512, 8, 4
        num_experts, group = local * self.world_size, dist.group.WORLD
        hot = local - 1
        if (hot * 2 * inter * hidden * 2) // 4 < 2**31:
            raise AssertionError("the lent expert's W1 rows do not pass 2^31 words")
        w1, w2 = self._weights(local, hidden, inter, 77)
        cfg = _lend_cfg(layer=470, slots=slots, max_lend=8, min_rows=1)
        gen = torch.Generator(device=self.device).manual_seed(4700 + self.rank)
        x = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
        score = torch.rand(tokens, num_experts, device=self.device, generator=gen)
        score[:, hot] = 2.0
        idx = score.topk(topk, dim=-1).indices.to(torch.int64)
        weight = torch.full((tokens, topk), 1.0 / topk, device=self.device)
        heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
        heap.views()["w1_slots"].fill_(float("nan"))
        heap.views()["w2_slots"].fill_(float("nan"))
        self._sync()
        with torch.no_grad():
            fused_mega_moe(group, x, idx, weight, w1, w2, balance=cfg)
        self._sync()
        views = heap.views()
        se = views["slot_expert"]
        if self._reduced(0.0 if (se == hot).any() else 1.0, dist.ReduceOp.MAX):
            raise AssertionError(f"the plan did not lend expert {hot}: {se.tolist()}")
        if self._reduced(int(views["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("timeouts")
        self._slots_match(views, se, w1, w2, local, slots)
        if self.rank == 0:
            print(f"balance push_past_8gib ok slot_expert={se.tolist()}", flush=True)

    @_only_world(2, 4, reason="forward stress is EP2 or EP4")
    def test_forward_stress(self):
        """200 forwards, a late rank every 10, poisoned buffers and NaN slots across steps."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots, group = 4, dist.group.WORLD
        num_experts = local * self.world_size
        w1, w2 = self._weights(local, hidden, inter, 80)
        cfg = _lend_cfg(layer=800 + self.world_size, slots=slots, max_lend=8, min_rows=1)
        poison_mega_heap(group)
        for i in range(200):
            if i and i % 10 == 0:
                self._sync()
                heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
                heap.views()["w1_slots"].fill_(float("nan"))
                heap.views()["w2_slots"].fill_(float("nan"))
                w1.copy_(torch.randn_like(w1))
                w2.copy_(torch.randn_like(w2))
                self._sync()
                advance_weight_generation()
                if self.rank == 0:
                    print(f"balance forward_soak step {i // 10} push_seq will move", flush=True)
            if i % 10 == 0:
                late_rank(1, group)
            x = torch.randn(tokens, hidden, device=self.device).to(torch.bfloat16)
            idx, weight = self._overload_routes(tokens, topk, num_experts, seed=8000 + i)
            with torch.no_grad():
                y = fused_mega_moe(group, x, idx, weight, w1, w2, balance=cfg)
            self._sync()
            if self._reduced(0.0 if torch.isfinite(y).all() else 1.0, dist.ReduceOp.MAX):
                raise AssertionError(f"forward {i} is not finite")
            if i % 20 == 0:
                ref = self._logical_ref(x, idx, weight, w1, w2)
                on_db = self._min_snr(y, ref)
                if on_db < 40:
                    raise AssertionError(f"forward {i} snr {on_db:.1f} dB")
                if self.rank == 0:
                    print(f"balance forward_soak world={self.world_size} i={i} snr={on_db:.1f}", flush=True)
        heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("timeouts")
        if self.rank == 0:
            print(f"balance forward_soak ok world={self.world_size} push_seq={heap.push_seq}", flush=True)

    def _held_launch(self, heap, which, launch, name=None, lent=None):
        """Run ``launch`` with the W``which`` ticket of this rank's slots unmet until a side-stream kernel,
        started first, writes it back after about 3 s; say whether the launch was still waiting at 1.5 s.

        A kernel that waits on this ticket cannot finish before that. One that waits on another ticket, or
        on none, does: its numbers do not tell, so the pending launch is the check. Nothing queued behind a
        spinning launch can run, and a copy needs a free CU, so the release has to be running already.
        Ranks without a lent slot report waiting."""
        views = heap.views()
        ticket = views[name or f"{which}_ready"]
        if lent is None:
            lent = bool((views["slot_expert"][self.rank] >= 0).any())
        good = ticket.clone()
        ticket.zero_()
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            _release_ticket_late[(1,)](ticket, good, ticket.numel(), _RELEASE_TICKS)
        time.sleep(0.5)
        out = launch()
        launched = torch.cuda.Event()
        launched.record()
        time.sleep(1.5)
        waiting = launched.query() is False or not lent
        torch.cuda.synchronize()
        return out, waiting

    def _stage_step(self, x, idx, weight, grad_y, w1, w2, cfg, hold=None):
        """One forward and the two dgrads through the staged functions: ``(dx, grad topk weights)``.

        ``hold`` names a ticket (``"w2"`` for the first dgrad, ``"w1"`` for the second) to hold back from
        that dgrad; ``hold[name]`` then gets ``_held_launch``'s answer."""
        from primus_turbo.pytorch.kernels.fused_mega_moe import fused_mega_moe_gfx1250_impl as stage
        from primus_turbo.pytorch.kernels.fused_mega_moe.fused_mega_moe_forward_impl import (
            _with_balance,
        )
        from primus_turbo.pytorch.ops.moe.fused_mega_moe import pack_balance

        group = dist.group.WORLD
        route, w1_run, w2_run, push = idx, w1, w2, None
        if cfg is not None:
            route, w1_run, w2_run, push = _with_balance(x, w1, w2, group, idx, pack_balance(cfg))
        with torch.no_grad():
            l1, dispatch_w, handle = stage.stage1_forward(x, w1_run, group, route, weight, balance_push=push)
            stage.stage2_forward(l1, w2_run, handle, route, dispatch_w, None, balance_push=push)
            back = None if push is None else push._replace(is_first=False)
            heap = None if push is None else push.heap

            def run(name, launch):
                if hold is None or name not in hold:
                    return launch()
                out, hold[name] = self._held_launch(heap, name, launch)
                return out

            grad_l1, grad_gate, *_ = run(
                "w2",
                lambda: stage.stage2_backward(grad_y, l1, dispatch_w, w2_run, handle, None, balance=back),
            )
            dx, grad_weight, _ = run(
                "w1",
                lambda: stage.stage1_backward(grad_l1, x, w1_run, handle, route, grad_gate, balance=back),
            )
        self._sync()
        return dx, grad_weight

    @_only_world(2, reason="dgrad check is EP2")
    def test_backward_dgrad_reads_slots(self):
        """The dgrads of a balanced forward read the slot weights and match the unbalanced ones."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots = 1
        num_experts = local * self.world_size
        w1, w2 = self._weights(local, hidden, inter, 41)
        cfg = _lend_cfg(layer=1010, slots=slots, max_lend=8, min_rows=1)
        for call in range(2):
            gen = torch.Generator(device=self.device).manual_seed(60 + call + self.rank)
            x = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
            grad_y = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
            idx, weight = self._overload_routes(tokens, topk, num_experts, seed=70 + call)
            dx_off, gw_off = self._stage_step(x, idx, weight, grad_y, w1, w2, None)
            advance_weight_generation()
            dx_on, gw_on = self._stage_step(x, idx, weight, grad_y, w1, w2, cfg)
            heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
            lent = self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX)
            if lent < 1:
                raise AssertionError("no expert lent")
            dx_db = self._min_snr(dx_on, dx_off)
            gw_db = self._min_snr(gw_on, gw_off)
            if dx_db < 40 or gw_db < 40:
                raise AssertionError(f"dgrad call {call}: dx {dx_db:.1f} dB, grad weight {gw_db:.1f} dB")
            if self.rank == 0:
                print(f"balance dgrad call={call} dx_snr={dx_db:.1f} gw_snr={gw_db:.1f}", flush=True)
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("dgrad timeouts")

    @_only_world(2, reason="ticket check is EP2")
    def test_backward_ticket_wiring(self):
        """Each dgrad waits on the ticket of the plane it reads: W2 for the first, W1 for the second."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        num_experts = local * self.world_size
        w1, w2 = self._weights(local, hidden, inter, 43)
        cfg = _lend_cfg(layer=1011, slots=1, max_lend=8, min_rows=1)
        gen = torch.Generator(device=self.device).manual_seed(80 + self.rank)
        x = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
        grad_y = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
        idx, weight = self._overload_routes(tokens, topk, num_experts, seed=90)
        dx_off, gw_off = self._stage_step(x, idx, weight, grad_y, w1, w2, None)
        for which in ("w2", "w1"):
            advance_weight_generation()
            hold = {which: None}
            dx_on, gw_on = self._stage_step(x, idx, weight, grad_y, w1, w2, cfg, hold=hold)
            heap = self._layer_heap(cfg.layer, local, 1, hidden, inter)
            if self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX) < 1:
                raise AssertionError("no expert lent")
            if self._reduced(int(not hold[which]), dist.ReduceOp.MAX):
                raise AssertionError(f"the dgrad did not wait on the {which} ticket")
            dx_db, gw_db = self._min_snr(dx_on, dx_off), self._min_snr(gw_on, gw_off)
            if dx_db < 40 or gw_db < 40:
                raise AssertionError(f"held {which}: dx {dx_db:.1f} dB, grad weight {gw_db:.1f} dB")
            if self.rank == 0:
                print(f"balance hold={which} dx_snr={dx_db:.1f} gw_snr={gw_db:.1f}", flush=True)

    @_only_world(2, 4, reason="device gather needs EP2 or EP4")
    def test_backward_device_gather(self):
        """The device-side gather needs no host sync and adds up what the host path adds, bit for bit."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        cfg = _lend_cfg(layer=1012, slots=4, max_lend=8, min_rows=1)
        w1, w2 = self._weights(local, hidden, inter, 47)
        batches = self._micro_batches(3, 47)
        results = {}
        leaf1, leaf2 = w1.clone().requires_grad_(), w2.clone().requires_grad_()
        for mode in ("device", "host"):
            advance_weight_generation()
            if mode == "host":
                balance_heap._HOST_GATHER = True
            try:
                self._train_step(batches, leaf1, leaf2, cfg, gather=False)
                heap = self._layer_heap(cfg.layer, local, 4, hidden, inter)
                with _no_host_sync() if mode == "device" else contextlib.nullcontext():
                    gather_balance_grads()
            finally:
                balance_heap._HOST_GATHER = False
            self._sync()
            results[mode] = (leaf1.grad.float().clone(), leaf2.grad.float().clone())
        lent = self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX)
        if lent < 1:
            raise AssertionError("no expert lent")
        worst = max(float((results["device"][i] - results["host"][i]).abs().max()) for i in range(2))
        if self._reduced(worst, dist.ReduceOp.MAX) != 0.0:
            raise AssertionError(f"device gather differs from the host gather by {worst}")
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("gather timeouts")
        if self.rank == 0:
            print("balance device gather equals host gather, no host sync", flush=True)

    @_only_world(2, 4, reason="owner share needs EP2 or EP4")
    def test_backward_owner_share(self):
        """The own tokens of a lent expert go to the fp32 share buffer, its autograd dW rows stay zero,
        and the gather adds the share and the helpers' slots into the reference gradient."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        cfg = _lend_cfg(layer=1013, slots=4, max_lend=8, min_rows=1)
        w1, w2 = self._weights(local, hidden, inter, 53)
        batches = self._micro_batches(3, 53)
        ref = self._reference_step(batches, w1, w2)
        leaf1, leaf2 = w1.clone().requires_grad_(), w2.clone().requires_grad_()
        advance_weight_generation()
        got = self._train_step(batches, leaf1, leaf2, cfg, gather=False)
        heap = self._layer_heap(cfg.layer, local, 4, hidden, inter)
        lent = heap.share[2].cpu() >= 0
        zero = (
            all(float(got[name][lent].abs().max()) == 0.0 for name in ("dw1", "dw2")) if lent.any() else True
        )
        if self._reduced(int(not zero), dist.ReduceOp.MAX):
            raise AssertionError("a lent expert's autograd dW rows are not zero")
        if self._reduced(int(lent.any()), dist.ReduceOp.MAX) < 1:
            raise AssertionError("no expert lent")
        gather_balance_grads()
        self._sync()
        got = {**got, "dw1": leaf1.grad.float(), "dw2": leaf2.grad.float()}
        for name in ("dw1", "dw2"):
            db = self._min_snr(got[name], ref[name])
            if db < 40:
                raise AssertionError(f"{name} snr {db:.1f} dB")
            if self.rank == 0:
                print(
                    f"balance lent_share {name} snr={db:.1f} dB, lent rows zero before the gather", flush=True
                )
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("owner share timeouts")

    @_only_world(2, 4, reason="direct owner share needs EP2 or EP4")
    def test_backward_direct_share(self):
        """With an fp32 main_grad the own tokens of a lent expert accumulate straight into it (no share
        buffers); the result is as close to fp32 as the share buffer path and the device gather equals the
        host gather bit for bit."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        cfg = _lend_cfg(layer=1015, slots=4, max_lend=8, min_rows=1)
        w1, w2 = self._weights(local, hidden, inter, 61)
        batches = self._micro_batches(3, 61)
        ref = self._reference_step(batches, w1, w2)
        results = {}
        leaf1, leaf2 = w1.clone().requires_grad_(), w2.clone().requires_grad_()
        for mode in ("device", "host"):
            advance_weight_generation()
            if mode == "host":
                balance_heap._HOST_GATHER = True
            try:
                results[mode] = self._train_step(batches, leaf1, leaf2, cfg, main_grad=True)
            finally:
                balance_heap._HOST_GATHER = False
            heap = self._layer_heap(cfg.layer, local, 4, hidden, inter)
            if not heap.direct_share:
                raise AssertionError("an fp32 main_grad did not take the direct share path")
        if self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX) < 1:
            raise AssertionError("no expert lent")
        worst = max(float((results["device"][n] - results["host"][n]).abs().max()) for n in ("dw1", "dw2"))
        if self._reduced(worst, dist.ReduceOp.MAX) != 0.0:
            raise AssertionError(f"device gather differs from the host gather by {worst}")
        for name in ("dw1", "dw2"):
            db = self._min_snr(results["device"][name], ref[name])
            if db < 40:
                raise AssertionError(f"{name} snr {db:.1f} dB")
            if self.rank == 0:
                print(f"balance main_grad {name} snr={db:.1f} dB direct share into main_grad", flush=True)
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("direct share timeouts")

    @_only_world(2, 4, reason="balance needs EP2 or EP4")
    def test_backward_asserts_generation(self):
        """A backward in another weight generation than its forward fails before it launches anything."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        cfg = _lend_cfg(layer=1016, slots=4, max_lend=8, min_rows=1)
        w1, w2 = self._weights(local, hidden, inter, 67)
        w1.requires_grad_()
        w2.requires_grad_()
        x, idx, weight, grad_y = self._micro_batches(1, 67)[0]
        advance_weight_generation()
        out = fused_mega_moe(dist.group.WORLD, x.clone().requires_grad_(), idx, weight, w1, w2, balance=cfg)
        advance_weight_generation()
        failed = ""
        try:
            out.backward(grad_y)
        except RuntimeError as err:
            failed = str(err)
        self._sync()
        if self._reduced(int("weight generation" not in failed), dist.ReduceOp.MAX):
            raise AssertionError(f"the backward in the next generation did not fail: {failed!r}")
        advance_weight_generation()
        out = fused_mega_moe(dist.group.WORLD, x.clone().requires_grad_(), idx, weight, w1, w2, balance=cfg)
        out.backward(grad_y)
        self._sync()
        gather_balance_grads()
        if self.rank == 0:
            print(
                "balance main_grad backward in another generation fails, the same generation passes",
                flush=True,
            )

    @_only_world(2, 4, reason="balance needs EP2 or EP4")
    def test_backward_gather_flag(self):
        """``gather=True`` on the last micro-batch gathers inside its backward, for .grad and fp32 main_grad."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        w1, w2 = self._weights(local, hidden, inter, 71)
        batches = self._micro_batches(3, 71)
        ref = self._reference_step(batches, w1, w2)
        for layer, main in ((1017, False), (1018, True)):
            cfg = _lend_cfg(layer=layer, slots=4, max_lend=8, min_rows=1)
            leaf1, leaf2 = w1.clone().requires_grad_(), w2.clone().requires_grad_()
            leaf1.grad = leaf2.grad = None
            if main:
                leaf1.main_grad, leaf2.main_grad = (
                    torch.zeros_like(w, dtype=torch.float32) for w in (w1, w2)
                )
            advance_weight_generation()
            for m, (x, idx, weight, grad_y) in enumerate(batches):
                xl = x.detach().clone().requires_grad_()
                out = fused_mega_moe(
                    dist.group.WORLD, xl, idx, weight, leaf1, leaf2, balance=cfg, gather=m == len(batches) - 1
                )
                out.backward(grad_y)
                if main:
                    for w in (leaf1, leaf2):
                        w.main_grad += w.grad
                        w.grad = None
                self._sync()
            heap = self._layer_heap(cfg.layer, local, 4, hidden, inter)
            if self._reduced(int(heap.grads_pending), dist.ReduceOp.MAX):
                raise AssertionError("the marked backward did not gather")
            for name, w in (("dw1", leaf1), ("dw2", leaf2)):
                got = (w.main_grad if main else w.grad).float()
                db = self._min_snr(got, ref[name])
                if db < 40:
                    raise AssertionError(f"gather flag {name} snr {db:.1f} dB (main_grad {main})")
                if self.rank == 0:
                    print(
                        f"balance main_grad gather=True {name} snr={db:.1f} dB main_grad={main}", flush=True
                    )

    @_only_world(2, 4, reason="needs EP2 or EP4")
    def test_backward_recompute(self):
        """A reentrant checkpoint runs the forward twice, the first without grad (unbalanced); the replay
        in the backward is the balanced forward whose backward gathers."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        w1, w2 = self._weights(local, hidden, inter, 72)
        batches = self._micro_batches(3, 72)
        ref = self._reference_step(batches, w1, w2)
        for layer, main in ((1019, False), (1020, True)):
            cfg = _lend_cfg(layer=layer, slots=4, max_lend=8, min_rows=1)
            leaf1, leaf2 = w1.clone().requires_grad_(), w2.clone().requires_grad_()
            leaf1.grad = leaf2.grad = None
            if main:
                leaf1.main_grad, leaf2.main_grad = (
                    torch.zeros_like(w, dtype=torch.float32) for w in (w1, w2)
                )
            advance_weight_generation()

            def run(x, idx, weight, last, leaf1=leaf1, leaf2=leaf2, cfg=cfg):
                grad = torch.is_grad_enabled()
                return fused_mega_moe(
                    dist.group.WORLD,
                    x,
                    idx,
                    weight,
                    leaf1,
                    leaf2,
                    balance=cfg if grad else None,
                    gather=grad and last,
                )

            for m, (x, idx, weight, grad_y) in enumerate(batches):
                xl = x.detach().clone().requires_grad_()
                out = torch.utils.checkpoint.checkpoint(
                    run, xl, idx, weight, m == len(batches) - 1, use_reentrant=True
                )
                out.backward(grad_y)
                if main:
                    for w in (leaf1, leaf2):
                        w.main_grad += w.grad
                        w.grad = None
                self._sync()
            for name, w in (("dw1", leaf1), ("dw2", leaf2)):
                got = (w.main_grad if main else w.grad).float()
                db = self._min_snr(got, ref[name])
                if self.rank == 0:
                    print(f"balance recompute {name} snr={db:.1f} dB main_grad={main}", flush=True)
                if db < 40:
                    raise AssertionError(f"recompute {name} snr {db:.1f} dB (main_grad {main})")

    def _gather_pending_step(self, layer, seed):
        """One micro-batch's balanced backward without the gather: ``(heap, cfg, leaves, ref)``."""
        hidden, inter, local, _, _ = self._proxy()
        w1, w2 = self._weights(local, hidden, inter, seed)
        batches = self._micro_batches(1, seed)
        ref = self._reference_step(batches, w1, w2)
        cfg = _lend_cfg(layer=layer, slots=4, max_lend=8, min_rows=1)
        leaf1, leaf2 = w1.clone().requires_grad_(), w2.clone().requires_grad_()
        leaf1.grad = leaf2.grad = None
        advance_weight_generation()
        x, idx, weight, grad_y = batches[0]
        fused_mega_moe(
            dist.group.WORLD, x.detach().clone().requires_grad_(), idx, weight, leaf1, leaf2, balance=cfg
        ).backward(grad_y)
        self._sync()
        return self._layer_heap(layer, local, 4, hidden, inter), (leaf1, leaf2), ref

    def _check_gathered(self, label, leaves, ref):
        for name, w in zip(("dw1", "dw2"), leaves):
            db = self._min_snr(w.grad.float(), ref[name])
            if db < 40:
                raise AssertionError(f"{label} {name} snr {db:.1f} dB")

    @_print_errors
    @_only_world(2, 4, reason="needs helpers and owners on different ranks")
    def test_gather_waits_for_grad_ready(self):
        """An owner's gather does not read the helpers' slots before their ``grad_ready`` tickets arrive.
        The first rank that helps another is late: it gathers (and so publishes its tickets) 3 s late; an owner
        that has a slot of it must still be waiting 1.5 s after it launched, and its gradients must come out right."""
        torch.cuda.set_device(self.device)
        heap, leaves, _ = self._gather_pending_step(1030 + self.world_size, 74)
        gather_balance_grads()
        self._sync()
        # Replay with the same weights and a different gradient. The previous ready ticket
        # is still in memory when the owner starts waiting for the late helper below.
        batches = self._micro_batches(1, 75)
        ref = self._reference_step(batches, *(w.detach() for w in leaves))
        cfg = _lend_cfg(layer=heap.layer, slots=4, max_lend=8, min_rows=1)
        self._train_step(batches, *leaves, cfg, gather=False)
        local = heap.num_experts // heap.num_ranks
        slot_expert = heap.views()["slot_expert"]
        ranks = torch.arange(heap.num_ranks, device=slot_expert.device)[:, None]
        helping = ((slot_expert >= 0) & (slot_expert // local != ranks)).any(dim=1)
        if not bool(helping.any()):
            raise AssertionError("no rank helps another: the test saw no waiting owner")
        late = int(helping.nonzero()[0])
        waits_on_late = bool(((slot_expert[late] >= 0) & (slot_expert[late] // local == self.rank)).any())
        torch.cuda.synchronize()
        dist.barrier()
        waiting = True
        if self.rank == late:
            time.sleep(3.0)
            gather_balance_grads()
        else:
            gather_balance_grads()
            launched = torch.cuda.Event()
            launched.record()
            time.sleep(1.5)
            waiting = launched.query() is False or not waits_on_late
        torch.cuda.synchronize()
        if not waiting:
            raise AssertionError(
                "the gather ran past a grad_ready ticket that the late helper had not published"
            )
        self._check_gathered("grad_ready gather", leaves, ref)
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) > 1000:
            raise AssertionError("grad_ready wait spun for more than the hold")

    @_print_errors
    @_only_world(2, 4, reason="needs helpers and owners on different ranks")
    def test_slot_write_waits_for_grad_recv(self):
        """A helper's next write into its gradient slots waits until the owner has received the last ones."""
        from primus_turbo.triton.moe.balance_grad_kernel import wait_grad_received

        torch.cuda.set_device(self.device)
        heap, leaves, ref = self._gather_pending_step(1040 + self.world_size, 75)
        gather_balance_grads()
        self._sync()
        self._check_gathered("grad_recv step", leaves, ref)
        _, waiting = self._held_launch(heap, "grad", lambda: wait_grad_received(heap), name="grad_recv")
        if not waiting:
            raise AssertionError("the helper wrote its slots before the owner received the last gradient")
        self._sync()

    def _micro_batches(self, count, seed, logits=None):
        """``count`` micro-batches ``(x, idx, weight, grad_y)``: overloaded routes, or sampled from ``logits``."""
        hidden, _, local, tokens, topk = self._proxy()
        num_experts = local * self.world_size
        batches = []
        for m in range(count):
            gen = torch.Generator(device=self.device).manual_seed(seed * 100 + m * 7 + self.rank)
            x = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
            grad_y = torch.randn(tokens, hidden, device=self.device, generator=gen).to(torch.bfloat16)
            if logits is None:
                idx, weight = self._overload_routes(tokens, topk, num_experts, seed=seed * 100 + m)
            else:
                idx, weight = self._sample_routes(logits, tokens, topk, seed=seed * 100 + m)
            batches.append((x, idx, weight, grad_y))
        return batches

    def _logical_grads(self, x, idx, weight, w1, w2, grad_y):
        """fp32 autograd of the logical MoE over every rank's tokens: this rank's dx, d topk weights, dW1, dW2."""
        gx, row0 = gather_rows(x.float())
        gidx = gather_rows(idx)[0]
        gw = gather_rows(weight)[0].requires_grad_()
        gw1 = gather_rows(w1.float())[0].requires_grad_()
        gw2 = gather_rows(w2.float())[0].requires_grad_()
        gy = gather_rows(grad_y.float())[0]
        gx.requires_grad_()
        (_reference(gx, gidx, gw, gw1, gw2, None) * gy).sum().backward()
        rows = slice(row0, row0 + x.shape[0])
        local = slice(self.rank * w1.shape[0], (self.rank + 1) * w1.shape[0])
        return gx.grad[rows], gw.grad[rows], gw1.grad[local], gw2.grad[local]

    def _reference_step(self, batches, w1, w2):
        dxs, gws, dw1, dw2 = [], [], 0, 0
        for x, idx, weight, grad_y in batches:
            dx, gw, d1, d2 = self._logical_grads(x, idx, weight, w1, w2, grad_y)
            dxs.append(dx)
            gws.append(gw)
            dw1, dw2 = dw1 + d1, dw2 + d2
        return {"dx": torch.cat(dxs), "gw": torch.cat(gws), "dw1": dw1, "dw2": dw2}

    def _train_step(self, batches, w1, w2, cfg, gather=True, main_grad=False):
        """Forward and backward of each micro-batch through ``fused_mega_moe``, then (balanced) the gather.
        ``w1`` / ``w2`` are leaves whose ``.grad`` this step builds from None. With ``main_grad`` the
        gradients go into fp32 ``main_grad`` buffers the way a main-grad hook would, and the gather adds there."""
        w1.grad = w2.grad = None
        if not main_grad:
            for w in (w1, w2):
                w.__dict__.pop("main_grad", None)
        if main_grad:
            w1.main_grad, w2.main_grad = (
                torch.zeros_like(w1, dtype=torch.float32),
                torch.zeros_like(w2, dtype=torch.float32),
            )
        dxs, gws = [], []
        for x, idx, weight, grad_y in batches:
            xl = x.detach().clone().requires_grad_()
            wl = weight.detach().clone().requires_grad_()
            fused_mega_moe(dist.group.WORLD, xl, idx, wl, w1, w2, balance=cfg).backward(grad_y)
            self._sync()
            dxs.append(xl.grad)
            gws.append(wl.grad)
        if main_grad:
            for w in (w1, w2):
                w.main_grad += w.grad
                w.grad = None
        if cfg is not None and gather:
            gather_balance_grads()
        got = (w1.main_grad, w2.main_grad) if main_grad else (w1.grad, w2.grad)
        return {"dx": torch.cat(dxs), "gw": torch.cat(gws), "dw1": got[0].float(), "dw2": got[1].float()}

    def _check_grads(self, label, on, off, ref):
        """The sheet's bar: each gradient >= 40 dB against fp32 and no worse than 6 dB under ``balance=None``."""
        report = []
        for name in ("dx", "gw", "dw1", "dw2"):
            on_db, off_db = self._min_snr(on[name], ref[name]), self._min_snr(off[name], ref[name])
            report.append(f"{name} {on_db:.1f}/{off_db:.1f}")
            if on_db < 40 or on_db < off_db - 6:
                raise AssertionError(f"{label} {name} snr on {on_db:.1f} dB, off {off_db:.1f} dB")
        if self.rank == 0:
            print(f"balance {label} world={self.world_size} snr on/off {' '.join(report)}", flush=True)

    def _backward_case(self, label, layer, micro, seed, logits=None, slots=4, max_lend=8, main_grad=False):
        hidden, inter, local, _, _ = self._proxy()
        w1, w2 = self._weights(local, hidden, inter, seed)
        batches = self._micro_batches(micro, seed, logits)
        cfg = _lend_cfg(layer=layer, slots=slots, max_lend=max_lend, min_rows=1)
        off = self._train_step(
            batches, w1.clone().requires_grad_(), w2.clone().requires_grad_(), None, main_grad=main_grad
        )
        w1_on, w2_on = w1.clone().requires_grad_(), w2.clone().requires_grad_()
        advance_weight_generation()
        on = self._train_step(batches, w1_on, w2_on, cfg, main_grad=main_grad)
        return batches, w1, w2, cfg, on, off

    def _check_plan_summary(self, heap, tag, lent):
        """The host copy of the plan the backward skips work by says what the plan on the device says."""
        plan = heap.plan_summary(heap._plan_gen)
        if plan is None:
            raise AssertionError(f"{tag} no host copy of the plan")
        slot_expert = heap.views()["slot_expert"].cpu()
        local = heap.num_experts // heap.num_ranks
        mine = (slot_expert[self.rank] >= 0).nonzero().flatten().tolist()
        want = (
            bool((slot_expert >= 0).any()),
            (mine[-1] + 1) if mine else 0,
            bool(((slot_expert >= 0) & (slot_expert // local == self.rank)).any()),
        )
        if tuple(plan) != want:
            raise AssertionError(f"{tag} host plan {tuple(plan)} != device plan {want}")
        if plan.any_lent != lent:
            raise AssertionError(f"{tag} plan lends {plan.any_lent}, expected {lent}")

    @_only_world(2, 4, reason="identity needs EP2 or EP4")
    def test_backward_identity(self):
        """With nothing lent the balanced backward and the gather change no bit."""
        torch.cuda.set_device(self.device)
        for kind_i, (kind, param) in enumerate((("hotrank", 2.0), ("zipf", 1.2))):
            logits = self._skew_logits(kind, param, self._proxy()[2] * self.world_size)
            layer = 800 + 10 * self.world_size + kind_i
            _, _, _, cfg, on, off = self._backward_case(
                f"no_lend {kind}", layer, 1, 60 + kind_i, logits, max_lend=0
            )
            for name in on:
                if not self._reduced(float(torch.equal(on[name], off[name])), dist.ReduceOp.MIN):
                    raise AssertionError(f"{kind} {name} differs with max_lend=0")
            hidden, inter, local = self._proxy()[:3]
            self._check_plan_summary(
                self._layer_heap(layer, local, cfg.slots, hidden, inter), f"no_lend {kind}", False
            )
            if self.rank == 0:
                print(f"balance no_lend ok world={self.world_size} {kind}:{param}", flush=True)

    @_only_world(2, 4, reason="backward correctness is EP2 or EP4")
    def test_backward_correct(self):
        """Hotrank and zipf, one and three micro-batches per step, against the logical fp32 gradients."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        layer = 820 + 10 * self.world_size
        for kind_i, (kind, param) in enumerate((("hotrank", 2.0), ("zipf", 1.2))):
            logits = self._skew_logits(kind, param, local * self.world_size)
            for micro, main_grad in ((1, False), (3, False), (3, True)):
                layer += 1
                batches, w1, w2, cfg, on, off = self._backward_case(
                    f"grads {kind}", layer, micro, 70 + kind_i * 3 + micro, logits, main_grad=main_grad
                )
                ref = self._reference_step(batches, w1, w2)
                target = "main_grad" if main_grad else "grad"
                self._check_grads(f"grads {kind}:{param} micro={micro} {target}", on, off, ref)
                heap = self._layer_heap(layer, local, cfg.slots, hidden, inter)
                if self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX) < 1:
                    raise AssertionError("no expert lent")
                self._check_plan_summary(heap, f"grads {kind} micro={micro}", True)
                if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
                    raise AssertionError("timeouts")

    @_only_world(2, 4, reason="backward correctness is EP2 or EP4")
    def test_backward_generations_skip(self):
        """One layer through generations that lend, lend nothing, and lend other experts again, so the work the
        backward skips for an empty plan (slot wgrad, owner share, publish, gather) leaves nothing stale behind."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        for main_grad in (False, True):
            layer = 860 + 10 * self.world_size + int(main_grad)
            w1, w2 = self._weights(local, hidden, inter, 90 + int(main_grad))
            w1_on, w2_on = w1.clone().requires_grad_(), w2.clone().requires_grad_()
            steps = (
                ("hotrank", 2.0, 8, True),
                ("hotrank", 2.0, 0, False),
                ("zipf", 1.2, 8, True),
                ("zipf", 1.2, 0, False),
            )
            for step, (kind, param, max_lend, lent) in enumerate(steps):
                logits = self._skew_logits(kind, param, local * self.world_size)
                batches = self._micro_batches(2, 95 + step, logits)
                cfg = _lend_cfg(layer=layer, slots=4, max_lend=max_lend, min_rows=1)
                off = self._train_step(
                    batches,
                    w1.clone().requires_grad_(),
                    w2.clone().requires_grad_(),
                    None,
                    main_grad=main_grad,
                )
                advance_weight_generation()
                on = self._train_step(batches, w1_on, w2_on, cfg, main_grad=main_grad)
                tag = f"generations step={step} {kind} max_lend={max_lend} main_grad={main_grad}"
                self._check_grads(tag, on, off, self._reference_step(batches, w1, w2))
                heap = self._layer_heap(layer, local, cfg.slots, hidden, inter)
                if (
                    lent
                    and self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX) < 1
                ):
                    raise AssertionError(f"{tag} no expert lent")
                self._check_plan_summary(heap, tag, lent)
                if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
                    raise AssertionError(f"{tag} timeouts")

    @_only_world(2, 4, reason="layers need EP2 or EP4")
    def test_backward_layers(self):
        """Four layers lending the same experts, three steps of three micro-batches, weights changed
        between steps, gradient slots NaN-filled before each generation; the gather guards."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots, layers, steps, micro = 4, 4, 3, 3
        base = 900 + 10 * self.world_size
        leaves = []
        for layer in range(layers):
            w1, w2 = self._weights(local, hidden, inter, 100 + layer)
            leaves.append((w1.requires_grad_(), w2.requires_grad_()))
        cfgs = [_lend_cfg(layer=base + layer, slots=slots, max_lend=8, min_rows=1) for layer in range(layers)]
        heaps = [self._layer_heap(cfg.layer, local, slots, hidden, inter) for cfg in cfgs]
        for step in range(steps):
            self._sync()
            for heap in heaps:
                self._poison_grad_buffers(heap)
            advance_weight_generation()
            if step:
                with torch.no_grad():
                    for w1, w2 in leaves:
                        w1.add_(torch.randn_like(w1) * 0.01)
                        w2.add_(torch.randn_like(w2) * 0.01)
            batches = self._micro_batches(micro, 110 + step)
            for layer, ((w1, w2), cfg) in enumerate(zip(leaves, cfgs)):
                on = self._train_step(batches, w1, w2, cfg)
                ref = self._reference_step(batches, w1.detach(), w2.detach())
                report = []
                for name in ("dx", "gw", "dw1", "dw2"):
                    if self._reduced(0.0 if torch.isfinite(on[name]).all() else 1.0, dist.ReduceOp.MAX):
                        raise AssertionError(f"layer {layer} step {step} {name} is not finite")
                    db = self._min_snr(on[name], ref[name])
                    report.append(f"{name} {db:.1f}")
                    if db < 40:
                        raise AssertionError(f"layer {layer} step {step} {name} snr {db:.1f} dB")
                if self.rank == 0:
                    print(
                        f"balance layers world={self.world_size} step={step} layer={layer} {' '.join(report)}",
                        flush=True,
                    )
        for heap in heaps:
            if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
                raise AssertionError(f"layer {heap.layer} timeouts")
        self._train_step(batches[:1], *leaves[0], cfgs[0], gather=False)
        w1_leaf, w2_leaf = leaves[0]
        try:
            advance_weight_generation()
        except RuntimeError as err:
            if "gradient slots not gathered" not in str(err):
                raise
        else:
            raise AssertionError("advance_weight_generation did not reject ungathered gradient slots")
        gather_balance_grads()
        # a backward after a gather in the same generation overwrites the slots: nothing is counted twice
        self._train_step(batches[:1], w1_leaf, w2_leaf, cfgs[0])
        again = self._reference_step(batches[:1], w1_leaf.detach(), w2_leaf.detach())
        for name, got in (("dw1", w1_leaf.grad), ("dw2", w2_leaf.grad)):
            db = self._min_snr(got.float(), again[name])
            if db < 40:
                raise AssertionError(f"{name} after a second gather snr {db:.1f} dB")
        advance_weight_generation()
        generation = weight_generation()
        w1, w2 = self._weights(local, hidden, inter, 140)
        w1.grad = torch.zeros_like(w1)
        stale = _lend_cfg(layer=base + layers, slots=slots, max_lend=8, min_rows=1)
        x, idx, weight, _ = self._micro_batches(1, 150)[0]
        _WEIGHT_GENERATION[0] = 0
        try:
            with torch.no_grad():
                fused_mega_moe(dist.group.WORLD, x, idx, weight, w1, w2, balance=stale)
        except RuntimeError as err:
            if "weight generation 0" not in str(err):
                raise
        else:
            raise AssertionError("generation 0 with a gradient already there was accepted")
        finally:
            _WEIGHT_GENERATION[0] = generation
        if self.rank == 0:
            print(f"balance layers ok world={self.world_size}", flush=True)

    @_only_world(2, reason="smoke is EP2")
    def test_backward_smoke(self):
        """EP2, one layer, one slot, 80% of the tokens on rank 0's first two experts; forward and backward."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, _, _ = self._proxy()
        batches, w1, w2, cfg, on, off = self._backward_case("backward_smoke", 1100, 1, 160, slots=1)
        self._check_grads("backward_smoke", on, off, self._reference_step(batches, w1, w2))
        heap = self._layer_heap(cfg.layer, local, 1, hidden, inter)
        if self._reduced(int((heap.views()["slot_expert"] >= 0).any()), dist.ReduceOp.MAX) < 1:
            raise AssertionError("no expert lent")
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("timeouts")

    @_only_world(2, 4, reason="backward stress is EP2 or EP4")
    def test_backward_stress(self):
        """200 forward and backward passes in steps of several micro-batches, a late rank every 10,
        poisoned buffers, NaN gradient slots at each step; the gather at the end of every step."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots, group, micro = 4, dist.group.WORLD, 4
        w1, w2 = self._weights(local, hidden, inter, 170)
        w1.requires_grad_()
        w2.requires_grad_()
        cfg = _lend_cfg(layer=1200 + self.world_size, slots=slots, max_lend=8, min_rows=1)
        heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
        poison_mega_heap(group)
        for step in range(200 // micro):
            self._sync()
            self._poison_grad_buffers(heap)
            with torch.no_grad():
                w1.copy_(torch.randn_like(w1))
                w2.copy_(torch.randn_like(w2))
            self._sync()
            advance_weight_generation()
            if step % 10 == 0:
                late_rank(1, group)
            batches = self._micro_batches(micro, 180 + step)
            on = self._train_step(batches, w1, w2, cfg)
            for name, value in on.items():
                if self._reduced(0.0 if torch.isfinite(value).all() else 1.0, dist.ReduceOp.MAX):
                    raise AssertionError(f"step {step} {name} is not finite")
            if step % 5 == 0:
                ref = self._reference_step(batches, w1.detach(), w2.detach())
                report = []
                for name in on:
                    db = self._min_snr(on[name], ref[name])
                    report.append(f"{name} {db:.1f}")
                    if db < 40:
                        raise AssertionError(f"step {step} {name} snr {db:.1f} dB")
                if self.rank == 0:
                    print(
                        f"balance backward_soak world={self.world_size} step={step} {' '.join(report)}",
                        flush=True,
                    )
        if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
            raise AssertionError("timeouts")
        if self.rank == 0:
            print(f"balance backward_soak ok world={self.world_size} push_seq={heap.push_seq}", flush=True)

    @_only_world(4, reason="perf is EP4")
    def test_backward_perf(self):
        """EP4 hotrank, forward + backward + gather per step with balance on and
        off, one and four micro-batches per step, 20 steps; the gather timed alone. Max over ranks, median."""
        torch.cuda.set_device(self.device)
        hidden, inter, local, tokens, topk = self._proxy()
        slots, steps = 4, 20
        logits = self._skew_logits("hotrank", 2.0, local * self.world_size)
        w1, w2 = self._weights(local, hidden, inter, 190)
        w1.requires_grad_()
        w2.requires_grad_()
        for micro in (1, 4):
            cfg = _lend_cfg(layer=1300 + micro, slots=slots, max_lend=8, min_rows=1)
            for label, balance, main in (
                ("off", None, False),
                ("on", cfg, False),
                ("off_main_grad", None, True),
                ("on_main_grad", cfg, True),
            ):
                total, gather, read = [], [], []
                for step in range(steps + 2):
                    batches = self._micro_batches(micro, 200 + step, logits)
                    self._sync()
                    advance_weight_generation()
                    t0, t1, t2 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)
                    t0.record()
                    self._train_step(batches, w1, w2, balance, gather=False, main_grad=main)
                    t1.record()
                    if balance is not None:
                        gather_balance_grads()
                    t2.record()
                    torch.cuda.synchronize()
                    if step >= 2:
                        total.append(t0.elapsed_time(t2))
                        gather.append(t1.elapsed_time(t2))
                        if balance is not None:
                            lent = int(
                                (
                                    self._layer_heap(cfg.layer, local, slots, hidden, inter).views()[
                                        "slot_expert"
                                    ]
                                    >= 0
                                ).sum()
                            )
                            read.append(lent * (w1.numel() + w2.numel()) // w1.shape[0] * 4)
                worst = torch.tensor([total, gather], device=self.device)
                dist.all_reduce(worst, op=dist.ReduceOp.MAX)
                if self.rank == 0:
                    print(
                        f"balance step_timing micro={micro} {label} step_ms={worst[0].median().item():.1f} "
                        f"gather_ms={worst[1].median().item():.2f} helper_bytes={max(read, default=0) / 1e9:.2f}GB "
                        f"gather_GBps={max(read, default=0) / worst[1].median().item() / 1e6:.0f}",
                        flush=True,
                    )
                heap = self._layer_heap(cfg.layer, local, slots, hidden, inter)
                if self._reduced(int(heap.views()["timeouts"].sum()), dist.ReduceOp.MAX) != 0:
                    raise AssertionError(f"micro={micro} {label} timeouts")


if __name__ == "__main__":
    run_tests()
