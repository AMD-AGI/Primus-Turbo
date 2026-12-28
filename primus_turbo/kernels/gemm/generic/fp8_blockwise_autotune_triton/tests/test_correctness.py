###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/generic/fp8_blockwise_autotune_triton against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/generic/fp8_blockwise_autotune_triton

Needs one GPU of an architecture the Cell lists (gfx942, gfx950, gfx1250), torch and triton; skipped with the reason
otherwise.
"""

import functools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from primus_turbo.kernels.gemm._harness import _fp8  # noqa: E402
from primus_turbo.kernels.gemm._harness import gemm_fp8_blockwise as harness  # noqa: E402
from primus_turbo.kernels.gemm.generic.fp8_blockwise_autotune_triton.src.entry import run  # noqa: E402
from primus_turbo.kernels.gemm.generic.fp8_blockwise_autotune_triton.src.gemm_kernel import arch  # noqa: E402

if arch(torch.cuda.current_device()) not in ("gfx942", "gfx950", "gfx1250"):
    pytest.skip("this Cell is written for gfx942, gfx950 and gfx1250", allow_module_level=True)

LAYOUTS = ("NT", "NN", "TN")
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
FORMS = [{"out": out, "trans_c": trans_c} for out in ("bf16", "fp16") for trans_c in (False, True)]
E4M3 = _fp8.dtype("e4m3", torch.cuda.current_device())
LO, HI = 1, 16384  # where the claim of m, n and k ended before it reached the entry's limit, 16777216

# Few: the first call of a shape compiles and times the whole search space.
SHAPES = [
    (256, 256, 128),  # one tile, one block of k
    (LO, LO, LO),
    (255, 257, 129),  # no dimension a multiple of a tile or a block
    (512, 1024, 384),
    (2048, 4096, 4096),
    (HI, LO, LO),  # the ends of the claimed range
    (LO, HI, LO),
    (LO, LO, HI),
    (HI, HI, HI),
    (2 * HI, 2 * HI, 2 * HI),  # past it in every dimension
    (LO, LO, 64 * HI),  # a long k, as of a weight gradient over a million tokens
]
TUNED = (255, 257, 129)  # one of SHAPES, which the tests of more than the default form use


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    return functools.partial(run, layout=layout)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES, ids=_name)
def test_matches_the_reference(shape, layout):
    m, n, k = shape
    result = harness.check(_entry(layout), {"m": m, "n": n, "k": k}, layout)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS[1:])
def test_precisions(precision, layout):
    """E5M2 operands, and one of each format."""
    result = harness.check(_entry(layout), dict(zip("mnk", TUNED)), layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", FORMS, ids=lambda f: f"{f['out']}{'-trans_c' if f['trans_c'] else ''}")
def test_forms(form, layout):
    """Every form the Cell takes: out in bfloat16 or float16, [m, n] or transposed."""
    result = harness.check(_entry(layout), dict(zip("mnk", TUNED)), layout, form=form)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
def test_operands_with_a_step_between_rows_and_a_transposed_output(layout):
    a, sa, b, sb = harness.inputs(dict(zip("mnk", TUNED)), layout, seed=3)
    ref = harness.reference(a, sa, b, sb, layout)

    def padded(x):
        wide = torch.zeros((x.shape[0], x.shape[1] + 24), dtype=x.dtype, device=x.device)
        wide[:, : x.shape[1]] = x
        return wide[:, : x.shape[1]]

    for x, y in ((padded(a), b), (a, padded(b))):
        for out in (torch.empty_like(ref), torch.empty_like(ref.T).T):
            out = out.to(torch.bfloat16).fill_(float("nan"))
            run(x, sa, y, sb, out, layout=layout)
            torch.cuda.synchronize()
            checks, metrics = harness.compare(out, ref)
            assert all(checks.values()), (checks, metrics)


def _operands(device="cuda"):
    m, n, k = 64, 48, 32
    a = torch.ones((m, k), dtype=E4M3, device=device)
    b = torch.ones((n, k), dtype=E4M3, device=device)
    sa = torch.ones((m, 1), dtype=torch.float32, device=device)
    sb = torch.ones((1, 1), dtype=torch.float32, device=device)
    return a, sa, b, sb, torch.full((m, n), 7.0, dtype=torch.bfloat16, device=device)


def test_refuses_what_is_outside_the_contract():
    a, sa, b, sb, out = _operands()
    cpu = _operands(device="cpu")
    refused = {
        "an operand that is not FP8": (a.to(torch.bfloat16), sa, b, sb, out),
        "an fp32 output": (a, sa, b, sb, out.float()),
        "an fp64 output": (a, sa, b, sb, out.double()),
        "a scale that is not float32": (a, sa.double(), b, sb, out),
        "a scale of another shape": (a, torch.cat([sa, sa]), b, sb, out),
        "a scale that is not a tensor": (a, 1.0, b, sb, out),
        "a scale on another device": (a, sa.cpu(), b, sb, out),
        "k that does not agree": (a, sa, b[:, :-1], sb, out),
        "an output of another shape": (a, sa, b, sb, out[:, :-1]),
        "a 1-D operand": (a[0], sa, b, sb, out),
        "a 3-D operand": (a[None], sa, b, sb, out),
        "operands that are not on a GPU": cpu,
        "an output on another device": (a, sa, b, sb, cpu[4]),
        "an empty dimension": (a[:0], sa[:0], b, sb, out[:0]),
        "an expanded output": (a, sa, b, sb, out[:, :1].expand(-1, out.shape[1])),
        "rows that are not contiguous": (a.t().contiguous().t(), sa, b, sb, out),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands, layout="NT")
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[4].float() == 7.0).all(), f"wrote to the output of {what}"
    for what, form in {
        "both operands transposed": {"layout": "TT"},
        "another layout": {"layout": "TX"},
        "flags that do not fit the shapes": {"layout": "TN"},
        "an output that is not transposed": {"layout": "NT", "trans_c": True},
    }.items():
        with pytest.raises(ValueError):
            run(a, sa, b, sb, out, **form)
            pytest.fail(f"accepted {what}")
    assert (out == 7.0).all()
