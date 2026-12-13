###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250 SDMA queue registry (``zero/csrc/runtime/sdma/registry.cuh``) on one GPU, through the
collective poster: wait and send queues never share an engine, the budgets hold, a queue given back
is reused and posts correctly, and the watchdog names the packet a stalled queue waits on. Each case
runs in a fresh process: the registry reads its budgets once per process and GPU.
"""

import os
import subprocess
import sys
import textwrap

import pytest
import torch
from primus_zero.runtime import is_gfx1250
from primus_zero.runtime import module as _module

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250() and _module() is not None),
    reason="the SDMA queue registry is gfx1250's; needs primus_zero._C and a gfx1250 GPU",
)

_PRELUDE = """
import time
import torch
from primus_zero.runtime import module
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


def test_classes_keep_their_engines():
    """Send queues on engines 0..7, wait queues on 8..15; one class may stack queues on an engine."""
    _run(
        """
        send = [P("t/send", 8, 0), P("t/send2", 8, 0)]
        wait = [P("t/wait", 8, 8, wait=True), P("t/wait2", 3, 13, wait=True)]
        msg = "send queues run on engines 0..7, wait queues on 8..15"
        refused(lambda: P("t/wide", 9, 0), msg)
        refused(lambda: P("t/late", 1, 8), msg)
        refused(lambda: P("t/early", 1, 7, wait=True), msg)
        refused(lambda: P("t/wrap", 3, 14, wait=True), msg)  # engines 14, 15, 0
        """
    )


def test_budgets():
    _run(
        """
        held = [P(f"t/q{i}", 1, 5) for i in range(3)]
        refused(lambda: P("t/q3", 1, 5), "PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=3")
        refused(lambda: P("t/q3", 2, 4), "PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=3")
        held.pop().destroy()
        held.append(P("t/q3", 1, 5))
        w = P("t/w", 2, 8, wait=True)
        refused(lambda: P("t/w2", 1, 10, wait=True), "PRIMUS_TURBO_ZERO_SDMA_WAIT_QUEUES=2")
        w.destroy()
        w2 = P("t/w2", 2, 10, wait=True)
        refused(lambda: P("t/w3", 1, 12, wait=True), "PRIMUS_TURBO_ZERO_SDMA_WAIT_QUEUES=2")
        """,
        PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=3,
        PRIMUS_TURBO_ZERO_SDMA_WAIT_QUEUES=2,
    )


def test_ep_context_per_group():
    """ZeroEP: the pools of one process group share one lease, another group's pools get their own (with
    one queue per engine allowed, the second group fits only once the first gave its queues back)."""
    _run(
        """
        import os, socket
        import torch.distributed as dist
        from primus_zero.ep import ZeroEPPool

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1")
        torch.cuda.set_device(0)
        dist.init_process_group("nccl")
        world, other = dist.group.WORLD, dist.new_group([0])
        a = ZeroEPPool(world, 8, 2, 256, 64, num_queues=8)
        b = ZeroEPPool(world, 8, 2, 512, 64, num_queues=8)
        refused(lambda: ZeroEPPool(other, 8, 2, 256, 64, num_queues=8),
                "PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=1")
        a.destroy()
        b.destroy()
        ZeroEPPool(other, 8, 2, 256, 64, num_queues=8).destroy()
        torch.cuda.synchronize()
        os._exit(0)
        """,
        PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE=1,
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
        p = P("t/stalled", 1, 9, wait=True)
        dst, flag = push(p, src, 1, counters.data_ptr(), 77)
        time.sleep(3)
        counters.fill_(77)
        p.join()
        torch.cuda.synchronize()
        assert torch.equal(dst, src) and int(flag) == 1
        """,
        PRIMUS_TURBO_ZERO_SDMA_WATCHDOG=1,
    )
    report = [l for l in out.splitlines() if "[primus_zero watchdog]" in l]
    assert len(report) == 1, out
    assert "t/stalled queue 0 (SDMA engine 9)" in report[0], out
    assert "POLL_REGMEM until" in report[0] and "== 77, now 0" in report[0], out
