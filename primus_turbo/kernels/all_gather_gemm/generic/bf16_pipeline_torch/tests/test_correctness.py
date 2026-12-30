###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of all_gather_gemm/generic/bf16_pipeline_torch on 2, 3 and 4 GPUs (as many as are visible):

    python -m primus_turbo.kernels test all_gather_gemm/generic/bf16_pipeline_torch

Each size starts tests/_worker.py under torchrun, one process per GPU; see there for what is checked. Needs at least
two GPUs of gfx942 or gfx950 that nothing else uses, torch with RCCL and triton; skipped otherwise.
"""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_worker.py")
GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0


@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_ranks(ranks):
    if GPUS < ranks:
        pytest.skip(f"needs {ranks} GPUs, {GPUS} visible")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch not in ("gfx942", "gfx950"):
        pytest.skip(f"validated on gfx942 and gfx950, not {arch}")
    # the large shapes and the back-to-back calls of drifting ranks once, on all the GPUs
    extra = ["--stress", "32"] if ranks == GPUS else ["--quick"]
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ranks}", WORKER]
    run = subprocess.run(command + extra, capture_output=True, text=True, timeout=3600)
    print(run.stdout[-20000:])
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
