###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/generic/fp8_tensorwise_variable_k_ck against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/generic/fp8_tensorwise_variable_k_ck

Needs one GPU of its architectures and the library launcher of the package's extension; skipped with the reason
otherwise.
"""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import primus_turbo.pytorch  # noqa: E402, F401  loads the extension that holds the launcher
from primus_turbo import kernels  # noqa: E402
from primus_turbo.pytorch.ops.grouped_gemm.contracts import (
    grouped_gemm_fp8_tensorwise_variable_k as harness,  # noqa: E402
)

CELL = kernels.by_id("grouped_gemm/generic/fp8_tensorwise_variable_k_ck")
ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
if ARCH not in CELL.archs:
    pytest.skip(f"this Cell is for {CELL.archs}", allow_module_level=True)
if kernels.missing(CELL):
    pytest.skip(f"this installation has no {kernels.missing(CELL)}", allow_module_level=True)

LAYOUTS = ("TN",)
FORMS = [{"out": "fp16"}, {"trans_c": True}, {"cap_cu": True}]
FIELDS = ("g", "m", "n", "k")


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    return kernels.entry(CELL, layout if len(LAYOUTS) > 1 else None)


def _accepted(shape, layout, precision, form=None):
    request = kernels.request(CELL, dict(zip(FIELDS, shape)), layout, precision, True, form or {}, ARCH)
    return kernels.accepts(CELL, request)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", CELL.precisions)
@pytest.mark.parametrize("shape", harness.REQUIRED, ids=_name)
def test_matches_the_reference(shape, precision, layout):
    if not _accepted(shape, layout, precision):
        pytest.skip("outside what the Cell takes")
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", FORMS, ids=str)
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_forms(shape, form, layout):
    if not _accepted(shape, layout, CELL.precisions[0], form):
        pytest.skip("outside what the Cell takes")
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, CELL.precisions[0], form=form)
    assert result["status"] == "pass", result


def test_refuses_what_it_computes_wrong():
    """A required shape its supports function refuses here (n of 1000, or of 776, not a multiple of 128 on gfx950) is
    refused by the entry too, writing nothing."""
    shape, layout, precision = harness.REQUIRED[1], LAYOUTS[0], CELL.precisions[0]
    if _accepted(shape, layout, precision):
        pytest.skip(f"{ARCH} computes it")
    with pytest.raises(ValueError, match="multiples of 128"):
        harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, precision)
