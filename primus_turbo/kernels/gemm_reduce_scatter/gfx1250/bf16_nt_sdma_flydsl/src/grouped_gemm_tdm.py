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

"""What the gfx1250 fused collective GEMMs use of main's ``primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel_gfx1250.py``
(cacd0a7a): its re-export of the device helpers and constants of ``gfx1250/_consts.py`` and
``gfx1250/_device_helpers.py`` (copied unchanged into ``tdm/``), and ``_gcn_arch``, ``_require_gfx1250`` and
``_as_ptr``, copied unchanged. The grouped GEMM itself is left out."""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .tdm._consts import *  # noqa: F401,F403,E402
from .tdm._device_helpers import *  # noqa: F401,F403,E402


@functools.lru_cache(maxsize=16)
def _gcn_arch(device_index: int) -> str:
    props = torch.cuda.get_device_properties(device_index)
    return str(getattr(props, "gcnArchName", "") or "")


def _require_gfx1250(device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError(
            f"the FlyDSL gfx1250 grouped GEMM needs ROCm device tensors, got device '{device}'"
        )
    index = device.index if device.index is not None else torch.cuda.current_device()
    arch = _gcn_arch(index)
    if "gfx1250" not in arch:
        raise RuntimeError(
            f"grouped_gemm_bf16_kernel_gfx1250 is built for gfx1250 only -- it uses "
            f"wave32, WMMA and the TDM engine, none of which exist elsewhere -- but device "
            f"{index} reports gcnArchName={arch!r}. Use "
            f"primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel (gfx950) or dispatch "
            f"through grouped_gemm_bf16_dispatch / BackendType.FLYDSL, which pick by arch."
        )


def _reject_cap_cu(cap_cu: int) -> None:
    if cap_cu:
        raise NotImplementedError(
            f"cap_cu={cap_cu} is not implemented on gfx1250: the kernel launches one workgroup per "
            f"output tile and has no persistent loop to bound. Pass cap_cu=0 (whole device)."
        )


def _as_ptr(t: torch.Tensor):
    return flyc.from_c_void_p(fx.Int8, t.data_ptr(), assumed_align=16)
