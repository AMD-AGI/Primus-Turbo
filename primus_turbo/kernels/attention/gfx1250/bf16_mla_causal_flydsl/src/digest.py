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

"""NUM_XCD and SOURCE_DIGEST, which main's package module ``primus_turbo/flydsl/attention/gfx1250/mla/__init__.py``
defines (see provenance in the manifest). The digest covers this Cell's sources and the two common components the
kernels import, where main's covers its package and ``primus_turbo/flydsl/utils/{buffer_ops,prims}.py``.

The kernels' tile math is generated code (fwd_sched and bwd_dkdv_sched on the assembly model asm), pinned by its
sha256 in tests/test_codegen.py. A change to a generator or to the model changes code that was validated on an
MI455X: that test's docstring has the procedure.
"""

import hashlib
import pathlib

NUM_XCD = 8  # XCDs of an MI455X: the hardware hands a launch's workgroups to them round robin

_SRC = pathlib.Path(__file__).resolve().parent
_COMMON = _SRC.parents[4] / "common" / "flydsl"  # primus_turbo/common/flydsl
# FlyDSL's disk-cache key misses code reached via nested helpers or other directories; launchers read this.
SOURCE_DIGEST = hashlib.sha256(
    b"".join(
        p.read_bytes()
        for p in (
            *sorted(_SRC.glob("*.py")),
            _COMMON / "buffer_ops" / "buffer_ops.py",
            _COMMON / "prims" / "prims.py",
        )
    )
).hexdigest()
