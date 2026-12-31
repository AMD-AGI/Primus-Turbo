###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx1250/bf16_persistent_triton against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx1250/bf16_persistent_triton

Needs one gfx1250 GPU, torch and triton; skipped with the reason otherwise.
"""

import functools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (12, 5):
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo.kernels.gemm.gfx1250.bf16_persistent_triton.src.entry import run  # noqa: E402
from primus_turbo.pytorch.ops.gemm.contracts import gemm as harness  # noqa: E402

LAYOUTS = ("NT", "NN", "TN", "TT")
PRECISIONS = ("bf16", "fp16")
FORMS = [
    {"write": write, "out": out} for write in ("overwrite", "add") for out in ("same", "fp32", "other16")
]
LO, HI = 1, 16777216  # the claimed range of m, n and k
BIG = 16384

SHAPES = [
    # one dimension at the top of the claimed range (all three do not fit a GPU), and every corner of
    # the range up to 16384
    (HI, 1, 1),
    (1, HI, 1),
    (1, 1, HI),
    (HI, 48, 40),
    (48, HI, 40),
    (40, 48, HI),
    *[(m, n, k) for m in (LO, BIG) for n in (LO, BIG) for k in (LO, BIG)],
    # above 16384: a vocabulary projection, and its transpose
    (2048, 128256, 4096),
    (131072, 2048, 512),
    # around the tile sizes (256 x 256, K blocks of 32 and 64): full, one short, one over
    (256, 256, 64),
    (255, 257, 63),
    (257, 255, 65),
    (33, 65, 17),
    (512, 1024, 32),
    # across the switches of the launch configuration
    (513, 1025, 3584),
    (513, 1025, 3585),
    (4608, 4608, 96),
    (4609, 4609, 96),
    (3840, 4096, 512),
    (4096, 4097, 512),
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


def _name(shape):
    return "x".join(map(str, shape))


def _dtype(precision):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def _entry(layout):
    return functools.partial(run, layout=layout)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", SHAPES, ids=_name)
def test_matches_the_reference(shape, precision, layout):
    m, n, k = shape
    result = harness.check(_entry(layout), {"m": m, "n": n, "k": k}, layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("form", FORMS, ids=lambda f: f"{f['write']}-{f['out']}")
@pytest.mark.parametrize("shape", [(300, 520, 100), (513, 1025, 3585)], ids=_name)
def test_forms(shape, form, precision, layout):
    """Every form the Cell takes: out overwritten or added to, in the dtype of the operands, fp32 or the other 16-bit
    one."""
    m, n, k = shape
    result = harness.check(_entry(layout), {"m": m, "n": n, "k": k}, layout, precision, form=form)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", [(300, 520, 100), (512, 768, 128)], ids=_name)
def test_operands_that_are_views(shape, precision, layout):
    """Strided, transposed-storage, misaligned and expanded operands, and a strided output, overwritten and added to."""
    m, n, k = shape
    dtype = _dtype(precision)
    a, b = harness.inputs({"m": m, "n": n, "k": k}, layout, precision, seed=3)
    ref = harness.reference(a, b, layout)

    def check(a, b, out=None, write="overwrite"):
        out = torch.full((m, n), float("nan"), dtype=dtype, device=a.device) if out is None else out
        before = out.double().nan_to_num() if write == "add" else 0
        run(a, b, out, layout=layout, write=write)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, ref + before, precision)
        assert all(checks.values()), (checks, metrics)

    wide_a = torch.zeros((2 * a.shape[0], 3 * a.shape[1]), dtype=dtype, device=a.device)
    wide_a[::2, ::3] = a
    check(wide_a[::2, ::3], b)  # a with steps in both dimensions
    check(a, b.t().contiguous().t())  # each operand stored transposed
    check(a.t().contiguous().t(), b)
    shifted = torch.zeros(a.numel() + 1, dtype=dtype, device=a.device)
    shifted[1:] = a.reshape(-1)
    check(shifted[1:].view_as(a), b)  # a base pointer that is not 16-element aligned
    for x, y in ((a[:1].expand_as(a), b), (a, b[:, :1].expand_as(b))):  # an expanded operand
        out = torch.full((m, n), float("nan"), dtype=dtype, device=a.device)
        run(x, y, out, layout=layout)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, harness.reference(x, y, layout), precision)
        assert all(checks.values()), (checks, metrics)
    wide_out = torch.full((m, 2 * n), float("nan"), dtype=dtype, device=a.device)
    check(a, b, wide_out[:, ::2])  # a strided output
    assert torch.isnan(wide_out[:, 1::2]).all()  # and nothing written between its elements
    wide_out[:, ::2] = 1.0
    check(a, b, wide_out[:, ::2], write="add")  # added to
    assert torch.isnan(wide_out[:, 1::2]).all()


def _operands(m=64, n=48, k=32, dtype=torch.bfloat16, device="cuda"):
    a = torch.ones((m, k), dtype=dtype, device=device)
    b = torch.ones((n, k), dtype=dtype, device=device)
    out = torch.full((m, n), 7.0, dtype=dtype, device=device)
    return a, b, out


def test_refuses_what_is_outside_the_contract():
    a, b, out = _operands()
    f32 = _operands(dtype=torch.float32)
    f16 = _operands(dtype=torch.float16)
    cpu = _operands(device="cpu")
    refused = {
        "fp32 operands": f32,
        "mixed dtypes": (a, f16[1], out),
        "an fp64 output": (a, b, out.double()),
        "k that does not agree": (a, b[:, :-1], out),
        "an output of another shape": (a, b, out[:, :-1]),
        "a 1-D operand": (a[0], b, out),
        "a 3-D operand": (a[None], b, out),
        "operands that are not on a GPU": cpu,
        "an output on another device": (a, b, cpu[2]),
        "k above the claimed range": (
            torch.ones((2, HI + 1), dtype=a.dtype, device=a.device),
            torch.ones((3, HI + 1), dtype=a.dtype, device=a.device),
            torch.full((2, 3), 7.0, dtype=a.dtype, device=a.device),
        ),
        "an empty dimension": (a[:0], b, out[:0]),
        "an expanded output": (a, b, out[:, :1].expand(-1, out.shape[1])),
    }
    for layout in LAYOUTS:
        for what, (x, y, o) in refused.items():
            x = x.mT if layout[0] == "T" and x.ndim > 1 else x  # a is [k, m]
            y = y.mT if layout[1] == "N" and y.ndim > 1 else y  # b is [k, n]
            for write in ("overwrite", "add"):
                with pytest.raises(ValueError):
                    run(x, y, o, layout=layout, write=write)
                    pytest.fail(f"accepted {what} ({layout}, {write})")
                torch.cuda.synchronize()
                assert (o == 7.0).all(), f"wrote to the output of {what} ({layout}, {write})"
    for what, form in {
        "another layout": {"layout": "TX"},
        "another write": {"layout": "NT", "write": "accumulate"},
    }.items():
        with pytest.raises(ValueError):
            run(a, b, out, **form)
            pytest.fail(f"accepted {what}")
    with pytest.raises(TypeError):
        run(a, b, out)  # the layout is an argument
    assert (out == 7.0).all()
