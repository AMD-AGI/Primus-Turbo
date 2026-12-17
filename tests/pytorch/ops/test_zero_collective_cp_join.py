###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 join on the CP (GPU_STREAMOPS_CP_WAIT=1), in a process of its own: ROCclr reads the variable when
HIP starts."""

import os
import subprocess
import sys

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import module as _module

pytestmark = [
    pytest.mark.gfx1250,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx1250() and _module() is not None),
        reason="CP join is gfx1250's (needs a build with Zero)",
    ),
]

RESTART = 5


def _body():
    peers, chunk, rounds = 3, 32 << 20, 3 * RESTART + 2
    poster = _module().Poster("test_zero_collective_cp_join", peers, 0)
    src = torch.empty(chunk, dtype=torch.uint8, device="cuda")
    dst = torch.zeros(peers, chunk, dtype=torch.uint8, device="cuda")
    flags = torch.zeros(peers, 1, dtype=torch.int64, device="cuda")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for i in range(1, rounds + 1):
            src.fill_(i)
            poster.post(
                1,
                src.data_ptr(),
                0,
                chunk,
                [d.data_ptr() for d in dst],
                [f.data_ptr() for f in flags],
                0,
                0,
                i,
            )
            poster.join()
            src.zero_()  # past the join the copies have read src
            torch.cuda.synchronize()
            assert (dst == i).all(), (
                f"round {i}: the stream went past join before the copies read their source"
            )
            assert (flags == i).all()
    names = {e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA}
    assert any("post_kernel" in n for n in names), names
    assert not any("join_kernel" in n or "streamOpsWait" in n for n in names), names
    # the numbering started again: queue i's done value counts the posts since the last restart
    assert all(done == rounds % RESTART for _, _, done in poster.queue_state()), poster.queue_state()


def test_cp_join():
    """join waits on the CP, with no kernel; the stream may reuse the source past it, and the numbering
    starts again every PRIMUS_TURBO_ZERO_SEQ_RESTART posts without losing a wait."""
    env = dict(os.environ, GPU_STREAMOPS_CP_WAIT="1", PRIMUS_TURBO_ZERO_SEQ_RESTART=str(RESTART))
    r = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr


if __name__ == "__main__":
    _body()
