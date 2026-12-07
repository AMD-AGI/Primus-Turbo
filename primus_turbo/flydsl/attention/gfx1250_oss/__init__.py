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

"""FlyDSL GPT-OSS attention for gfx1250 (MI455X): head dim 64, GQA, learned per-head sink, causal. The gfx1250_gqa
package's generated-schedule kernels (fwd_sched / bwd_dkdv_sched on the assembly model asm) ported to head dim 64:

  fwd         fwd_sched / fwd_kernel: the sink as the online softmax's initial state; SUM_WMMA (row sums by a WMMA on a
              tile of ones), FOLD_M (c in the resident Q fragments, -m as QK's initial accumulator)
  bwd dK/dV   bwd_dkdv_sched / bwd_dkdv_kernel: 384-row kv blocks (96 rows per wave), no dS scratch, GQA_NATIVE
              (the q heads of a kv head back to back, dK / dV accumulated in registers), FOLD (c1 / scale in the resident
              K / V fragments, NL / ND as the S / dP initial accumulators)
  bwd dQ      bwd_dq_sched / bwd_dq_kernel: the k_dkdv generator with queries and keys swapped (S / dP recomputed)
  delta       bwd_delta (Triton): NL, ND, the sink gradient

Generator flags (debugging): PRIMUS_GPTOSS_FLY_FLAGS="FOLD=0,GQA_NATIVE=0,FOLD_M=0,SUM_WMMA=0,TRANS_PREF=0"; they
enter SOURCE_DIGEST (FlyDSL's disk-cache key).
"""

import hashlib
import pathlib

import os

NUM_XCD = 8  # XCDs of an MI455X: the hardware hands a launch's workgroups to them round robin
_FLAGS_ENV = os.environ.get("PRIMUS_GPTOSS_FLY_FLAGS", "")
FLAGS = {k.strip(): v.strip() != "0" for k, _, v in (x.partition("=") for x in _FLAGS_ENV.split(",") if x.strip())}


def flag(name, default=True):
    """A generator flag (PRIMUS_GPTOSS_FLY_FLAGS), default on."""
    return FLAGS.get(name, default)

_PKG = pathlib.Path(__file__).resolve().parent
_UTILS = _PKG.parents[1] / "utils"
# FlyDSL's disk-cache key misses code reached via nested helpers or other directories; launchers read this.
SOURCE_DIGEST = hashlib.sha256(
    b"".join(
        p.read_bytes() for p in (*sorted(_PKG.glob("*.py")), _UTILS / "buffer_ops.py", _UTILS / "prims.py")
    )
    + _FLAGS_ENV.encode()
).hexdigest()
