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

"""FlyDSL causal GQA flash-attention forward for gfx1250 (MI455X), head dim 128: the gfx1250_mla forward's
generated tile schedules (fwd_sched, asm) ported from qk 192 to qk 128 (4 QK k-steps, 272-B K rows) with GQA K/V
addressing. Below: the MLA package's notes.


The kernels' tile math is generated code (fwd_sched and bwd_dkdv_sched on the assembly model asm), pinned by its
sha256 in tests/pytorch/ops/test_attention_flydsl_gfx1250_mla_codegen.py. A change to a generator or to the model
changes code that was validated on an MI455X: that test's docstring has the procedure (dump the regions and read the
difference, rerun the MLA tests and timings on the card, update the digests).
"""

import hashlib
import pathlib

NUM_XCD = 8  # XCDs of an MI455X: the hardware hands a launch's workgroups to them round robin

_PKG = pathlib.Path(__file__).resolve().parent
_UTILS = _PKG.parents[1] / "utils"
# FlyDSL's disk-cache key misses code reached via nested helpers or other directories; launchers read this.
SOURCE_DIGEST = hashlib.sha256(
    b"".join(
        p.read_bytes() for p in (*sorted(_PKG.glob("*.py")), _UTILS / "buffer_ops.py", _UTILS / "prims.py")
    )
).hexdigest()
