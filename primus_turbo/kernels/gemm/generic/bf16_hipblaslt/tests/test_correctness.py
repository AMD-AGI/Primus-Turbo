###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/generic/bf16_hipblaslt against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/generic/bf16_hipblaslt

Needs one GPU of its architectures and the hipBLASLt launcher of the package's extension; skipped with the reason
otherwise.
"""

import functools

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import primus_turbo.pytorch  # noqa: E402, F401  loads the extension that holds the hipBLASLt launcher
from primus_turbo import kernels  # noqa: E402
from primus_turbo.kernels.gemm.generic.bf16_hipblaslt.src.entry import run  # noqa: E402
from primus_turbo.pytorch.ops.gemm.contracts import gemm as harness  # noqa: E402

CELL = kernels.by_id("gemm/generic/bf16_hipblaslt")
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in CELL.archs:
    pytest.skip(f"this Cell is for {CELL.archs}", allow_module_level=True)

LAYOUTS = ("NT", "NN", "TN")
PRECISIONS = ("bf16", "fp16", "fp32")
FORMS = [{"write": write, "out": out} for write in ("overwrite", "add") for out in ("same", "fp32")]


def _name(shape):
    return "x".join(map(str, shape))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", [*harness.REQUIRED, (1, 1, 1), (2048, 4096, 4096)], ids=_name)
def test_matches_the_reference(shape, precision, layout):
    m, n, k = shape
    entry = functools.partial(run, layout=layout)
    result = harness.check(entry, {"m": m, "n": n, "k": k}, layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", ("bf16", "fp16"))
@pytest.mark.parametrize("form", FORMS, ids=lambda f: f"{f['write']}-{f['out']}")
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_forms(shape, form, precision, layout):
    """Every form the Cell takes: out overwritten or added to, in the dtype of the operands or fp32."""
    m, n, k = shape
    entry = functools.partial(run, layout=layout)
    result = harness.check(entry, {"m": m, "n": n, "k": k}, layout, precision, form=form)
    assert result["status"] == "pass", result


def test_refuses_what_is_outside_the_contract():
    a = torch.ones((64, 32), dtype=torch.bfloat16, device="cuda")
    b = torch.ones((48, 32), dtype=torch.bfloat16, device="cuda")
    out = torch.full((64, 48), 7.0, dtype=torch.bfloat16, device="cuda")
    refused = {
        "layout TT": dict(a=a, b=b, out=out, layout="TT"),
        "another write": dict(a=a, b=b, out=out, layout="NT", write="accumulate"),
        "mixed dtypes": dict(a=a, b=b.half(), out=out, layout="NT"),
        "an fp16 output of bf16 operands": dict(a=a, b=b, out=out.half(), layout="NT"),
        "a strided operand": dict(
            a=torch.ones((64, 64), dtype=a.dtype, device="cuda")[:, ::2], b=b, out=out, layout="NT"
        ),
        "a strided output": dict(
            a=a, b=b, out=torch.ones((64, 96), dtype=a.dtype, device="cuda")[:, ::2], layout="NT"
        ),
        "k that does not agree": dict(a=a, b=b[:, :-1], out=out, layout="NT"),
        "an output of another shape": dict(a=a, b=b, out=out[:, :-1], layout="NT"),
        "operands not on a GPU": dict(a=a.cpu(), b=b.cpu(), out=out.cpu(), layout="NT"),
    }
    for what, kwargs in refused.items():
        with pytest.raises(ValueError):
            run(**kwargs)
            pytest.fail(f"accepted {what}")
    torch.cuda.synchronize()
    assert (out == 7.0).all()
