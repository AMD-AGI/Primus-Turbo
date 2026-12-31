###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/generic/fp8_blockwise_ck against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/generic/fp8_blockwise_ck

Needs one GPU of its architectures and the CK launcher of the package's extension; skipped with the reason
otherwise.
"""

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import primus_turbo.pytorch  # noqa: E402, F401  loads the extension that holds the launcher
from primus_turbo import kernels  # noqa: E402
from primus_turbo.pytorch.ops.gemm.contracts import gemm_fp8_blockwise as harness  # noqa: E402

CELL = kernels.by_id("gemm/generic/fp8_blockwise_ck")
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in CELL.archs:
    pytest.skip(f"this Cell is for {CELL.archs}", allow_module_level=True)
if kernels.missing(CELL):
    pytest.skip(f"this installation has no {kernels.missing(CELL)}", allow_module_level=True)

LAYOUTS = ("NT", "NN", "TN")
FORMS = [{"out": out, "trans_c": trans_c} for trans_c in (False, True) for out in ("bf16", "fp16")]


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    entry = kernels.entry(CELL, layout if len(LAYOUTS) > 1 else None)
    return entry


def _accepted(shape, layout, precision, form=None):
    request = kernels.request(CELL, dict(zip(("m", "n", "k"), shape)), layout, precision, True, form or {})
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


@pytest.mark.parametrize("layout", LAYOUTS)
def test_refuses_scales_of_another_shape(layout):
    """CK would read past them or apply them to other blocks."""
    shape = {"m": 256, "n": 512, "k": 1024}
    a, a_scale, b, b_scale = harness.inputs(shape, layout)
    out = torch.full((256, 512), 7.0, dtype=torch.bfloat16, device="cuda")
    for scales in ((a_scale.T, b_scale), (a_scale, b_scale[:-1]), (a_scale.repeat(2, 1), b_scale)):
        with pytest.raises(ValueError, match="block scales"):
            _entry(layout)(a, scales[0], b, scales[1], out)
    assert (out == 7.0).all()
