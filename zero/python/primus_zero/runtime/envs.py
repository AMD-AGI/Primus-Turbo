###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The environment variables Zero reads, each at every read.

PRIMUS_TURBO_ZERO_BANK_MB  MiB of the bank one segment of a standalone collective call may use
                           (primus_zero.collective); unset: 1 GiB.
HSA_ENABLE_SDMA            ROCr's; ZeroEP warns unless it is 0 (see ZeroEPPool).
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
