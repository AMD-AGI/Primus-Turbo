###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Parameters of the in-kernel expert balance. Kept free of kernel imports so the op module can name the type
on every architecture; the balance kernels themselves load only on gfx1250."""

from typing import NamedTuple


class BalanceConfig(NamedTuple):
    """Static balance parameters. ``layer`` is the same on every rank of the group and differs per MoE layer.

    ``min_gain_permille``: a plan is kept only if it lowers the busiest rank's rows by at least this many
    thousandths of the mean rank load; otherwise nothing is lent. Lending has a fixed cost per layer (weight push,
    slot wgrad, gather) that a small gain does not pay back, so the default skips near-balanced layers. 0 lends
    whenever the busiest rank goes down at all."""

    layer: int
    slots: int
    max_lend: int = 8
    min_rows: int = 1
    block: int = 1
    min_gain_permille: int = 100
    replica_cost: int = 0
