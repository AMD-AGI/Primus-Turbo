###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The environment variables Zero reads, each at every read.

PRIMUS_TURBO_ZERO_BANK_MB  MiB of the bank one segment of a standalone collective call may use
                           (primus_zero.collective); unset: 1 GiB.
HSA_ENABLE_SDMA            ROCr's; ZeroEP warns unless it is 0 (see ZeroEPPool).

Read once per process and GPU by the gfx1250 SDMA queue registry (csrc/runtime/sdma/registry.cuh):
PRIMUS_TURBO_ZERO_SDMA_LANES              lanes, "name:queues,..."; unset: "main:<active queues>".
                                          Posts on one lane run in post order across streams (every
                                          rank must post in the same order), and one launch's queues
                                          fit its lane. ZeroEP goes on "ep", the collectives on
                                          "collective" if those exist, else on "main".
PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES      the lanes' queues together at most; unset: 16 (also the
                                          most: a 17th active queue waits up to ~2.57 ms).
PRIMUS_TURBO_ZERO_SDMA_QUEUES_PER_ENGINE  queues leased on one engine at most; unset: 4 (KFD: 6).
PRIMUS_TURBO_ZERO_SDMA_WATCHDOG           seconds: report every leased queue whose engine has not
                                          moved that long, with the packet it stopped at; unset: off.

Read by every gfx1250 poster of the collectives when it is created (csrc/collective/zero_collective.cu):
GPU_STREAMOPS_CP_WAIT          ROCclr's, read when HIP starts; 1: join is one CP wait
                               (hipStreamWaitValue32), with no wave resident on a CU while the copies run
                               (docs/runtime/04 R7). Unset: a join kernel.
PRIMUS_TURBO_ZERO_SEQ_RESTART  with CP join, the sequence number at which a poster's numbering starts
                               again; unset: 2^30 (for tests).
"""

import os
from typing import Optional

__all__ = ["hsa_sdma_disabled", "zero_bank_mb"]


def zero_bank_mb() -> Optional[int]:
    name = "PRIMUS_TURBO_ZERO_BANK_MB"
    raw = os.getenv(name)
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{name}={raw!r}: must be a positive integer")
    return value


def hsa_sdma_disabled() -> bool:
    return os.environ.get("HSA_ENABLE_SDMA") == "0"
