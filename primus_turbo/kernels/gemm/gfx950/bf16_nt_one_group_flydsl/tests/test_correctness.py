###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/bf16_nt_one_group_flydsl against the GEMM harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/bf16_nt_one_group_flydsl

Needs one gfx950 GPU, torch and flydsl; skipped with the reason otherwise.
"""

import functools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.gemm.gfx950.bf16_nt_one_group_flydsl.src.entry import (  # noqa: E402
    run,
)
from primus_turbo.pytorch.ops.gemm.contracts import gemm as harness  # noqa: E402

LAYOUT = "NT"
PRECISIONS = ("bf16", "fp16")
LO, HI = 1, 16384  # the claimed range of m and n
K_LO, K_HI = 128, 16384  # and of k, in multiples of 64

SHAPES = [
    # every corner of the claimed range
    *[(m, n, k) for m in (LO, HI) for n in (LO, HI) for k in (K_LO, K_HI)],
    # around the tile size (256 x 256): full, one short, one over, and much smaller
    (256, 256, 128),
    (255, 257, 192),
    (257, 255, 256),
    (33, 65, 128),
    (512, 1024, 320),
    (1000, 3000, 512),
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


def _dtype(precision):
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape, precision):
    m, n, k = shape
    result = harness.check(run, {"m": m, "n": n, "k": k}, LAYOUT, precision)
    assert result["status"] == "pass", result


def test_an_output_inside_a_larger_buffer(precision="bf16"):
    """A contiguous output that does not start at the beginning of its storage, and compiled
    launches reused for another m with the same number of tiles."""
    for m in (300, 301):
        a, b = harness.inputs({"m": m, "n": 520, "k": 128}, LAYOUT, precision, seed=3)
        buffer = torch.full((m + 2, 520), float("nan"), dtype=a.dtype, device=a.device)
        out = buffer[1:-1]
        run(a, b, out)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, harness.reference(a, b, LAYOUT), precision)
        assert all(checks.values()), (checks, metrics)
        assert torch.isnan(buffer[0]).all() and torch.isnan(buffer[-1]).all()


def _operands(m=64, n=48, k=128, dtype=torch.bfloat16, device="cuda"):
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
        "another dtype": f32,
        "mixed dtypes": (a, f16[1], out),
        "an output of another dtype": (a, b, f16[2]),
        "k that does not agree": (a, b[:, :64].contiguous(), out),
        "an output of another shape": (a, b, out[:-1]),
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
        "k that is not a multiple of 64": (
            torch.ones((64, 160), dtype=a.dtype, device=a.device),
            torch.ones((48, 160), dtype=a.dtype, device=a.device),
            out,
        ),
        "k below 128": (a[:, :64].contiguous(), b[:, :64].contiguous(), out),
        "an a that is not contiguous": (a.t().contiguous().t(), b, out),
        "a b that is not contiguous": (a, b.t().contiguous().t(), out),
        "an output that is not contiguous": (
            a,
            b,
            torch.full((48, 64), 7.0, dtype=a.dtype, device=a.device).t(),
        ),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[2] == 7.0).all(), f"wrote to the output of {what}"


def test_supports_agrees_with_the_kernel():
    from primus_turbo import kernels

    cell = kernels.by_id("gemm/gfx950/bf16_nt_one_group_flydsl")
    request = functools.partial(kernels.request, cell)
    harness.check_supports(
        cell,
        run,
        [
            request({"m": 300, "n": 520, "k": 128}),
            request({"m": 1, "n": 7, "k": 192}, precision="fp16"),
            request({"m": 300, "n": 520, "k": 200}),  # not a multiple of 64
            request({"m": 300, "n": 520, "k": 64}),  # below the declared range
            request({"m": 300, "n": 520, "k": 128}, contiguous=False),
        ],
    )
    assert not kernels.accepts(cell, request({"m": 300, "n": 520, "k": 128}, layout="NN"))
    assert not kernels.accepts(cell, request({"m": 300, "n": 520, "k": 128}, precision="fp32"))
