###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250 SDMA queue registry (``csrc/kernels/zero/common/sdma/registry.cuh``) on one GPU, through the
collective poster: the lanes fit the active-queue budget, a lease and one launch's queues fit their lane,
posts on one lane run in post order across streams (another lane's do not wait), the per-engine budget
holds, a queue given back is reused and posts correctly, and the watchdog names the packet a stalled queue
waits on. Each case runs in a fresh process: the registry reads its settings once per process and GPU.
"""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import module as _module

pytestmark = [
    pytest.mark.gfx1250,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx1250() and _module() is not None),
        reason="the SDMA queue registry is gfx1250's; needs a build with Zero and a gfx1250 GPU",
    ),
]

_PRELUDE = """
import time
import torch
from primus_turbo.pytorch.kernels.zero.runtime import module
P = module().Poster

def refused(make, what):
    try:
        make()
    except RuntimeError as e:
        assert what in str(e), e
        return
    raise SystemExit(f"not refused: {what}")

def push(poster, src, value, counters=0, target=0):
    dst = torch.zeros_like(src)
    flag = torch.zeros(1, dtype=torch.int64, device="cuda")
    poster.post(1, src.data_ptr(), 0, src.numel(), [dst.data_ptr()], [flag.data_ptr()], counters,
                target, value)
    return dst, flag

def init_dist():
    import os, socket
    import torch.distributed as dist
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl")
    return dist
"""


def _run(body, **env):
    script = _PRELUDE + textwrap.dedent(body)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
        **{k: str(v) for k, v in env.items()},
    }
    r = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout + r.stderr


def test_lanes_fit_the_budget():
    _run(
        """
        refused(lambda: P("t/a", 1, 0), "main:12,ep:8: 20 queues exceed the 16 a process may have active")
        """,
        PRIMUS_TURBO_ZERO_SDMA_LANES="main:12,ep:8",
    )
    _run(
        """
        refused(lambda: P("t/a", 1, 0), "main:16: 16 queues exceed the 15 a process may have active")
        """,
        PRIMUS_TURBO_ZERO_SDMA_LANES="main:16",
        PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES=15,
    )
    _run(
        """
        refused(lambda: P("t/a", 1, 0), "lanes are name:queues")
        """,
        PRIMUS_TURBO_ZERO_SDMA_LANES="main:8,main:8",
    )
    # every owner but ZeroEP's and the collectives' goes on "main"
    _run(
        """
        refused(lambda: P("t/a", 1, 0), 'needs a "main" lane')
        assert module().lane_queues("zero_ep/g") == 10 and module().lane_queues("zero_collective/g") == 6
        """,
        PRIMUS_TURBO_ZERO_SDMA_LANES="ep:10,collective:6",
    )


def test_launch_fits_its_lane():
    """A lease fits its lane, and so do the two posters of one launch together (each alone may fill it)."""
    _run(
        """
        assert module().lane_queues("t/x") == 6
        a = P("t/a", 6, 0)
        refused(lambda: P("t/b", 7, 0), "t/b: 7 queues exceed lane main (6 queues")
        b = P("t/b", 6, 8)
        a.post_xfers(1, [], 1, True, 1, defer=True)
        refused(lambda: b.post_xfers(1, [], 1, True, 1, pair=a), "12 queues in one launch exceed lane main")
        c = P("zero_collective/t", 4, 0)
        d = P("zero_collective_recv/t", 4, 8)
        c.post_xfers(1, [], 1, True, 1, defer=True)
        d.post_xfers(1, [], 1, True, 1, pair=c)
        c.join()
        d.join()
        torch.cuda.synchronize()
        """,
        PRIMUS_TURBO_ZERO_SDMA_LANES="main:6,collective:8",
    )


def test_lanes_order_posts_across_streams():
    """A copy posted on one lane from another stream starts after what the lane's last stream had queued
    (here a ~200 ms sleep, then a fill of the copy's source); a copy on another lane does not wait."""
    _run(
        """
        src = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
        a, b = P("t/a", 4, 0), P("t/b", 4, 4)
        other = P("zero_collective/t", 4, 8)
        s1, s2, s3 = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(s1):
            push(a, src, 1)
            torch.cuda._sleep(20_000_000)
            src.fill_(7)
        with torch.cuda.stream(s2):
            dst_b, flag_b = push(b, src, 1)
            b.join()
        with torch.cuda.stream(s3):
            dst_o, flag_o = push(other, src, 1)
            other.join()
        torch.cuda.synchronize()
        assert int(flag_b) == 1 and bool((dst_b == 7).all()), "same lane: the copy did not wait"
        assert int(flag_o) == 1 and bool((dst_o == 0).all()), "another lane: the copy waited"
        """,
        PRIMUS_TURBO_ZERO_SDMA_LANES="main:8,collective:8",
    )


def test_engine_budget():
    _run(
        """
        held = [P(f"t/q{i}", 1, 5) for i in range(3)]
        refused(lambda: P("t/q3", 1, 5), "PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=3")
        refused(lambda: P("t/q3", 2, 4), "PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=3")
        held.pop().destroy()
        held.append(P("t/q3", 1, 5))
        """,
        PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=3,
    )


def test_ep_context_per_group():
    """ZeroEP: the pools of one process group share one lease, another group's pools get their own (with
    one queue per engine allowed, the second group fits only once the first gave its queues back)."""
    _run(
        """
        import os
        from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool

        dist = init_dist()
        world, other = dist.group.WORLD, dist.new_group([0])
        a = ZeroEPPool(world, 8, 2, 256, 64)
        b = ZeroEPPool(world, 8, 2, 512, 64)
        assert a.num_queues == 16, a.num_queues
        refused(lambda: ZeroEPPool(other, 8, 2, 256, 64), "PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=1")
        a.destroy()
        b.destroy()
        ZeroEPPool(other, 8, 2, 256, 64).destroy()
        torch.cuda.synchronize()
        os._exit(0)
        """,
        PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=1,
    )


def test_ep_lane():
    """ZeroEP on an "ep" lane: its default queues are the lane's, and more are refused."""
    _run(
        """
        import os
        from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool

        dist = init_dist()
        pool = ZeroEPPool(dist.group.WORLD, 8, 2, 256, 64)
        assert pool.num_queues == 6, pool.num_queues
        pool.destroy()
        refused(lambda: ZeroEPPool(dist.group.WORLD, 8, 2, 256, 64, num_queues=8), "8 queues exceed lane ep")
        torch.cuda.synchronize()
        os._exit(0)
        """,
        PRIMUS_TURBO_ZERO_SDMA_LANES="ep:6,main:10",
    )


def test_given_back_queues_are_reused():
    """A poster on queues an earlier one gave back starts where the engine stopped: its posts land, and
    taking the queues costs no queue creation (~7 ms each)."""
    _run(
        """
        src = torch.randint(0, 256, (3 << 20,), dtype=torch.uint8, device="cuda")
        took = []
        for i in range(4):
            t0 = time.perf_counter()
            p = P("t/reuse", 8, 0)
            took.append(time.perf_counter() - t0)
            for value in (1, 2, 3):
                dst, flag = push(p, src, value)
                p.join()
                torch.cuda.synchronize()
                assert torch.equal(dst, src) and int(flag) == value, (i, value)
            p.destroy()
        assert max(took[1:]) < took[0] / 2, took
        """
    )


def test_watchdog_names_the_stalled_poll():
    out = _run(
        """
        src = torch.ones(4096, dtype=torch.uint8, device="cuda")
        counters = torch.zeros(1, dtype=torch.int64, device="cuda")
        p = P("t/stalled", 1, 9)
        dst, flag = push(p, src, 1, counters.data_ptr(), 77)
        time.sleep(3)
        counters.fill_(77)
        p.join()
        torch.cuda.synchronize()
        assert torch.equal(dst, src) and int(flag) == 1
        """,
        PRIMUS_TURBO_ZERO_SDMA_WATCHDOG=1,
    )
    report = [l for l in out.splitlines() if "[primus_turbo zero watchdog]" in l]
    assert len(report) == 1, out
    assert "t/stalled queue 0 (SDMA engine 9)" in report[0], out
    assert "POLL_REGMEM until" in report[0] and "== 77, now 0" in report[0], out
