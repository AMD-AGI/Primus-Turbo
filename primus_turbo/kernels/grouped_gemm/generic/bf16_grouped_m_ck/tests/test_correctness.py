###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/generic/bf16_grouped_m_ck against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/generic/bf16_grouped_m_ck

Needs one GPU of its architectures and the library launcher of the package's extension; skipped with the reason
otherwise.
"""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import primus_turbo.pytorch  # noqa: E402, F401  loads the extension that holds the launcher
from primus_turbo import kernels  # noqa: E402
from primus_turbo.pytorch.ops.grouped_gemm.contracts import grouped_gemm as harness  # noqa: E402

CELL = kernels.by_id("grouped_gemm/generic/bf16_grouped_m_ck")
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in CELL.archs:
    pytest.skip(f"this Cell is for {CELL.archs}", allow_module_level=True)
if kernels.missing(CELL):
    pytest.skip(f"this installation has no {kernels.missing(CELL)}", allow_module_level=True)

LAYOUTS = ("NT", "NN")
FORMS = [{"cap_cu": True}]
FIELDS = ("g", "m", "n", "k")

# (n, k) at the limits of supports, and past them: CK computes the second ones wrong (measured on gfx950)
ALIGNED = {"NT": [(8, 64), (8, 128), (1000, 2880)], "NN": [(8, 2), (24, 6), (1000, 1000)]}
WRONG = {"NT": [(4, 64), (100, 64), (8, 96), (8, 1000)], "NN": [(4, 2), (100, 64), (8, 1), (8, 23)]}


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    return kernels.entry(CELL, layout if len(LAYOUTS) > 1 else None)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED, ids=_name)
def test_matches_the_reference(shape, precision, layout):
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", FORMS or [None], ids=str)
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_forms(shape, form, layout):
    if form is None:
        pytest.skip("the Cell takes the default form only")
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, harness.PRECISIONS[0], form=form)
    assert result["status"] == "pass", result


@pytest.mark.parametrize(
    "layout, n, k", [(layout, *nk) for layout, nks in ALIGNED.items() for nk in nks], ids=str
)
def test_the_shapes_at_its_limits(layout, n, k):
    result = harness.check(_entry(layout), {"g": 3, "m": 300, "n": n, "k": k}, layout, harness.PRECISIONS[0])
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
def test_refuses_the_shapes_ck_computes_wrong(layout):
    for n, k in WRONG[layout]:
        assert not kernels.accepts(CELL, kernels.request(CELL, {"g": 3, "m": 300, "n": n, "k": k}, layout)), (
            n,
            k,
        )
