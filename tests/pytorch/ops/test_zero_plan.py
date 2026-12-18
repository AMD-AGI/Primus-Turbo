###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The static plans of the Zero* SDMA calls (``primus_turbo.pytorch.kernels.zero.plan``), on the host only: every op's
plan passes the checks for every rank count, shape and architecture it takes; plans broken on purpose
(a missing signal, a flag raised twice, a wait cycle, a read with no signal after the write) fail them;
a launch resolves flags, banks and buffers as a direct call would.

    pytest tests/pytorch/ops/test_zero_plan.py
"""

import inspect

import pytest

from primus_turbo.pytorch.kernels.zero import plan as P
from primus_turbo.pytorch.kernels.zero.pusher import ZeroPusher
from primus_turbo.pytorch.kernels.zero.workspace import COLLECTIVES_FLAG_REGION, MAX_CHUNKS
from primus_turbo.pytorch.ops import zero_collective as C
from primus_turbo.pytorch.ops import zero_collective_gemm as O

# Host only; runs on gfx1250 machines too.
pytestmark = pytest.mark.gfx1250

MiB = 1 << 20


class FakePusher:
    """The parts of ZeroPusher a plan uses; records the posts."""

    def __init__(self, num_ranks, rank=0, num_queues=8, epoch=1, device=False):
        self.num_ranks, self.rank, self.num_queues = num_ranks, rank, num_queues
        self.peers = [(rank + i) % num_ranks for i in range(1, num_ranks)]
        self._epoch, self.device = epoch, device
        self.plans, self.calls = {}, []

    def bank_variant(self):
        return 2 if self.device else self._epoch & 1

    def call_bank(self, rank):
        return (rank + 1) << 40 | (1 << 62 if self.device else (self._epoch & 1) << 32)

    def flag_addr(self, rank, region):
        return (rank + 1) << 40 | (region + 1) << 20

    def __getattr__(self, method):
        if method in ("xfers", "push", "notify", "pull"):
            return lambda *a, **k: self.calls.append((method, _bind(method, a, k)))
        raise AttributeError(method)


def _bind(method, a, k):
    """A post's arguments by name, defaults included, as ZeroPusher takes them."""
    b = inspect.signature(getattr(ZeroPusher, method)).bind(None, *a, **k)
    b.apply_defaults()
    kw = dict(b.arguments)
    kw.pop("self")
    return kw


@pytest.fixture(autouse=True)
def arch(monkeypatch, request):
    name = getattr(request, "param", "gfx1250")
    monkeypatch.setattr(P, "_arch", lambda: name)
    monkeypatch.setattr(P, "_PLANS", {})
    return name


def _check(describe, R, num_queues=8, arch="gfx1250"):
    P.check([describe(r) for r in range(R)], num_queues, arch, "test")


def _check_op(describe, R, *args, num_queues=8):
    P.check([describe(r, R, *args) for r in range(R)], num_queues, "gfx1250", "test")


RANKS = [2, 3, 4, 8]


@pytest.mark.parametrize("R", RANKS)
@pytest.mark.parametrize("blocks_in", [False, True])
@pytest.mark.parametrize("own", [False, True])
def test_collectives_pass(R, blocks_in, own):
    sub = C.A2A_SUB if blocks_in else C.AG_SUB
    for M, chunks in [(3 * MiB, 1), (3 * MiB + 512, 3), (40 * MiB, 8)]:
        _check_op(C._one_hop_plan, R, M, chunks, sub, blocks_in, own)
    for mode in C.MODES:
        # b < chunks * 256: empty pieces, skipped with their fences on both sides
        for b, chunks in [(256, 4), (5000, 3), (64 * MiB, 8), (8 * MiB + 256, 64)]:
            _check_op(C._bank_plan, R, b, b, chunks, mode, sub, blocks_in, own)
            _check_op(C._bank_plan, R, b, b, chunks, mode, sub, blocks_in, own, num_queues=3)
    for b, chunks in [(256, 4), (6 * MiB + 2, 5)]:
        _check_op(C._rs_plan, R, 2 * b, b, chunks)


@pytest.mark.parametrize("R", RANKS)
@pytest.mark.parametrize("one_hop", [False, True])
def test_all_reduce_pass(R, one_hop):
    for b, chunks in [(256, 4), (5000, 3), (24 * MiB, 3), (3 * MiB, 64)]:
        _check_op(C._ar_plan, R, 2 * b, b, chunks, one_hop)
        _check_op(C._ar_plan, R, 2 * b, b, chunks, one_hop, num_queues=3)


@pytest.mark.parametrize("R", RANKS)
@pytest.mark.parametrize("arch", ["gfx1250", "gfx950"], indirect=True)
@pytest.mark.parametrize("parts", ["all", "comm"])
def test_collective_gemms_pass(R, arch, parts):
    p, wait = FakePusher(R, num_queues=8 if arch == "gfx1250" else R - 1), parts == "all"
    P.get_plan(p, O._ag_plan, ((1024, 512, 0, 0),), 2, wait)
    P.get_plan(p, O._ag_plan, ((512, 256, 0, 0), (1024, 256, 1 << 22, 4)), 4, wait)
    P.get_plan(p, O._rs_plan, ((2048, 768, 4, 0, 0),), 256, 256, wait)
    P.get_plan(p, O._rs_plan, ((1024, 384, 2, 0, 0), (2048, 768, 8, 1 << 24, 2)), 256, 256, wait)
    for M, chunks in [(2048, 8), (2048, 3), (1792, 5)]:
        P.get_plan(p, O._a2a_plan, M, 512, chunks, 256, False, wait)
    if R > 2:
        P.get_plan(p, O._a2a_plan, 256 * 2 * (R - 1), 512, 2 * (R - 1), 256, True, wait)
    P.get_plan(p, O._gemm_a2a_plan, 2048, 384, 4, 7 if wait else 0, arch == "gfx950")
    assert len(P._PLANS) == 8 + (R > 2)


def _ag_push(r, R, flag_chunk=0, signal=True):
    plan = P.Plan(r, R)
    plan.push(
        src=P.buf("a", r),
        src_peer_stride=0,
        chunk_bytes=1024,
        chunks=2,
        dst_off=r * 2048,
        region=0,
        flag_chunk=flag_chunk,
        signal=signal,
    )
    return plan


def test_missing_producer():
    def describe(r):
        plan = _ag_push(r, 2)
        plan.step("gemm", waits=[P.flag(r, 0, (1 - r) * MAX_CHUNKS + 2)])  # chunk 2 of 2
        return plan

    with pytest.raises(P.PlanError, match="nothing in the call raises"):
        _check(describe, 2)


def test_flag_raised_twice():
    def describe(r):
        plan = _ag_push(r, 2, signal=False)
        plan.posts += _ag_push(r, 2).posts  # the same flags again
        return plan

    with pytest.raises(P.PlanError, match="raised by both"):
        _check(describe, 2)


def test_wait_cycle():
    def describe(r):
        plan = P.Plan(r, 1)
        f = P.flag(r, COLLECTIVES_FLAG_REGION, 0)
        # one queue: the first item waits for the flag the second raises
        plan.xfers(1, [[0, 0, 256, f, 8, 1], [0, 0, 256, 0, 0, 1, f]], [])
        return plan

    with pytest.raises(P.PlanError, match="wait cycle"):
        _check(describe, 1, num_queues=1)


def test_cross_rank_cycle():
    def describe(r):  # each rank raises the other's flag only after its own is up
        plan = P.Plan(r, 2)
        plan.xfers(1, [[0, 0, 256, P.flag(r, 0, 0), 8, 1, P.flag(1 - r, 0, 0)]], [])
        return plan

    with pytest.raises(P.PlanError, match="wait cycle"):
        _check(describe, 2)


def test_read_without_signal():
    def describe(r):  # the push all-gather with the receivers not polling the flags
        plan = C._bank_plan(r, 2, 4096, 4096, 2, "push", C.AG_SUB, False, True)
        kind, kw = plan.posts[0]
        kw["recv"] = [x[:3] + [0, 0] + x[5:] for x in kw["recv"]]
        return plan

    with pytest.raises(P.PlanError, match="with no signal between them"):
        _check(describe, 2)


def test_gemm_reads_wrong_chunk():
    def describe(r):  # a GEMM step reading chunk 1 behind chunk 0's flag
        plan = _ag_push(r, 2)
        src = 1 - r
        plan.step(
            "gemm", waits=[P.flag(r, 0, src * MAX_CHUNKS)], reads=[(P.bank(r, src * 2048 + 1024), 1024)]
        )
        return plan

    with pytest.raises(P.PlanError, match="with no signal between them"):
        _check(describe, 2)


def test_overlapping_writes():
    def describe(r):  # two peers' pieces into the same bank slot
        plan = P.Plan(r, 3)
        send = [
            [P.buf("x", r), P.bank(p, 0), 4096, 0, 0, 0, P.flag(p, 5, r * MAX_CHUNKS)] for p in plan.peers
        ]
        plan.xfers(1, send, [])
        return plan

    with pytest.raises(P.PlanError, match="with no signal between them"):
        _check(describe, 3)


@pytest.mark.parametrize("device", [False, True])
def test_launch_resolves(device):
    R, M = 4, 4096
    p = FakePusher(R, rank=1, epoch=3, device=device)
    args = (M, M, 2, "push", C.AG_SUB, False, True)

    def flag(owner, src):
        return p.flag_addr(owner, COLLECTIVES_FLAG_REGION) + (C.AG_SUB + src * MAX_CHUNKS) * 8

    for xp, op in [(1 << 20, 1 << 24), (5 << 20, 9 << 24)]:
        p.calls.clear()
        P.launch(p, {"x": xp, "out": op}, C._bank_plan, *args)
        ((method, kw),) = p.calls
        send = [[xp, p.call_bank(q) + C._slot(q, 1, R) * M, M, 0, 0, 0, flag(q, 1)] for q in p.peers]
        recv = [[p.call_bank(1) + C._slot(1, q, R) * M, op + q * M, M, flag(1, q), 8, 0] for q in p.peers]
        assert method == "xfers" and kw == dict(chunks=2, send=send + [[xp, op + M, M, 0, 0, 0]], recv=recv)
    assert len(p.plans) == 1 and len(P._PLANS) == 1
    p._epoch += 1  # the other bank (eager), the same (device)
    P.launch(p, {"x": 0, "out": 0}, C._bank_plan, *args)
    assert len(p.plans) == (1 if device else 2) and len(P._PLANS) == 1


def test_launch_push_kwargs():
    p = FakePusher(3, rank=2)
    P.launch(p, {0: 7 << 30}, O._rs_plan, ((1024, 256, 2, 0, 0),), 256, 256, True)
    ((method, kw),) = p.calls
    assert method == "push"
    assert kw["src"] == 7 << 30 and kw["src_peer_stride"] == 1024 * 256 * 2 and kw["counter_add"] == 2 * 2 * 1
    assert kw["dst_off"] == 2 * 1024 * 256 * 2 and kw["chain"] is False and kw["signal"] is True
