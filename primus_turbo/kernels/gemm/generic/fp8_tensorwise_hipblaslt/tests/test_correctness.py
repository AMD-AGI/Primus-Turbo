###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/generic/fp8_tensorwise_hipblaslt against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/generic/fp8_tensorwise_hipblaslt

Needs one GPU of its architectures and the hipBLASLt launcher of the package's extension; skipped with the reason
otherwise.
"""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import primus_turbo.pytorch  # noqa: E402, F401  loads the extension that holds the launcher
from primus_turbo import kernels  # noqa: E402
from primus_turbo.pytorch.ops.gemm.contracts import gemm_fp8_tensorwise as harness  # noqa: E402

CELL = kernels.by_id("gemm/generic/fp8_tensorwise_hipblaslt")
ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
if ARCH not in CELL.archs:
    pytest.skip(f"this Cell is for {CELL.archs}", allow_module_level=True)
if kernels.missing(CELL):
    pytest.skip(f"this installation has no {kernels.missing(CELL)}", allow_module_level=True)

LAYOUTS = ("NT", "NN", "TN")
FORMS = [
    {"write": "overwrite", "out": "bf16"},
    {"write": "overwrite", "out": "fp16"},
    {"write": "overwrite", "out": "fp32"},
    {"write": "add", "out": "bf16"},
    {"write": "add", "out": "fp16"},
    {"write": "add", "out": "fp32"},
]


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    entry = kernels.entry(CELL, layout if len(LAYOUTS) > 1 else None)
    return entry


def _accepted(shape, layout, precision, form=None):
    request = kernels.request(
        CELL, dict(zip(("m", "n", "k"), shape)), layout, precision, True, form or {}, ARCH
    )
    return kernels.accepts(CELL, request)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED, ids=_name)
def test_matches_the_reference(shape, precision, layout):
    if not _accepted(shape, layout, precision):
        pytest.skip("outside what the Cell takes")
    result = harness.check(_entry(layout), dict(zip(("m", "n", "k"), shape)), layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", FORMS, ids=lambda f: "-".join(str(v) for v in f.values()))
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_forms(shape, form, layout):
    precision = harness.PRECISIONS[0]
    if not _accepted(shape, layout, precision, form):
        pytest.skip("outside what the Cell takes")
    result = harness.check(_entry(layout), dict(zip(("m", "n", "k"), shape)), layout, precision, form=form)
    assert result["status"] == "pass", result
