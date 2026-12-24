###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The operators' choice of a kernel for low-precision operands (``kernels/gemm/dispatch_fp8.py``, ``dispatch_fp4.py``,
``kernels/grouped_gemm/dispatch_fp8.py``): the defaults per architecture, and what a tuned choice may serve."""

import pytest
import torch

from primus_turbo.kernels.gemm import dispatch_fp4, dispatch_fp8
from primus_turbo.kernels.grouped_gemm import dispatch as dispatch_grouped
from primus_turbo.kernels.grouped_gemm import dispatch_fp8 as dispatch_grouped_fp8
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import (
    ScalingGranularity,
)

BF16 = torch.bfloat16
TENSORWISE, ROWWISE = ScalingGranularity.TENSORWISE, ScalingGranularity.ROWWISE
BLOCKWISE, MX = ScalingGranularity.BLOCKWISE, ScalingGranularity.MX_BLOCKWISE


@pytest.fixture
def arch(monkeypatch):
    """Sets the architecture the dispatch sees, with the CK kernels built."""

    def fake(name):
        for module in (dispatch_fp8, dispatch_fp4, dispatch_grouped, dispatch_grouped_fp8):
            for known in ("gfx942", "gfx950", "gfx1250"):
                if hasattr(module, f"is_{known}"):
                    monkeypatch.setattr(module, f"is_{known}", lambda known=known: known == name)
            for attr, value in (("arch_of", lambda index=None: name), ("build_ck", lambda: True)):
                if hasattr(module, attr):
                    monkeypatch.setattr(module, attr, value)

    return fake


@pytest.mark.parametrize("name", ["gfx942", "gfx950", "gfx1250"])
def test_the_default_backends(arch, name):
    """The dense GEMM's default follows the scales, and a config may name another one; gfx1250's MXFP8 GEMMs have one
    kernel. The grouped GEMM's is CK where it runs and accumulates nothing."""
    arch(name)
    dense = {g: dispatch_fp8._default(g, None).backend.name for g in ScalingGranularity}
    mx = "FLYDSL" if name == "gfx1250" else "HIPBLASLT"
    assert dense == {TENSORWISE: "HIPBLASLT", ROWWISE: "TRITON", BLOCKWISE: "TRITON", MX: mx}
    assert dispatch_fp8._default(TENSORWISE, BackendType.CK).backend is BackendType.CK
    turbo = dispatch_fp8._default(MX, BackendType.TURBO).backend
    assert turbo is (BackendType.FLYDSL if name == "gfx1250" else BackendType.TURBO)
    assert dispatch_fp8.prefers_nt() is (name != "gfx942")

    a = torch.zeros(1)
    grouped = lambda *args: dispatch_grouped_fp8._default(a, *args).backend.name  # noqa: E731
    library = "HIPBLASLT" if name == "gfx1250" else "CK"
    assert [grouped(TENSORWISE), grouped(ROWWISE), grouped(TENSORWISE, True)] == [library] * 2 + ["HIPBLASLT"]
    assert grouped(MX) == grouped(MX, True) == "FLYDSL"
