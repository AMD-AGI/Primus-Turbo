###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/bf16_nt_persistent_triton against the GEMM harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/bf16_nt_persistent_triton

Needs one gfx950 GPU, torch and triton; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.gemm._harness import gemm as harness  # noqa: E402
from primus_turbo.kernels.gemm.gfx950.bf16_nt_persistent_triton.src.entry import (  # noqa: E402
    gemm_nt,
    gemm_nt_into,
)

LAYOUT = "NT"
PRECISIONS = ("bf16", "fp16")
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
    # across the switches of the launch configuration (K > 3584, min(m, n) > 4608)
    (513, 1025, 3584),
    (513, 1025, 3585),
    (4608, 4608, 96),
    (4609, 4609, 96),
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
    result = harness.check(gemm_nt, {"m": m, "n": n, "k": k}, LAYOUT, precision)
    assert result["status"] == "pass", result


def _run(a, b, out, precision):
    gemm_nt(a, b, out)
    torch.cuda.synchronize()
    checks, metrics = harness.compare(out, harness.reference(a, b, LAYOUT), precision)
    assert all(checks.values()), (checks, metrics)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", [(300, 520, 100), (512, 768, 128)], ids=lambda s: "x".join(map(str, s)))
def test_operands_that_are_views(shape, precision):
    """Strided, transposed-storage, misaligned and expanded operands, and a strided output."""
    m, n, k = shape
    dtype = _dtype(precision)
    a, b = harness.inputs({"m": m, "n": n, "k": k}, LAYOUT, precision, seed=3)

    def out():
        return torch.full((m, n), float("nan"), dtype=dtype, device=a.device)

    wide_a = torch.zeros((2 * m, 3 * k), dtype=dtype, device=a.device)
    wide_a[::2, ::3] = a
    _run(wide_a[::2, ::3], b, out(), precision)  # a with steps in both dimensions

    b_kn = b.t().contiguous()
    _run(a, b_kn.t(), out(), precision)  # b stored [k, n]: K is not contiguous in b

    shifted = torch.zeros(m * k + 1, dtype=dtype, device=a.device)
    shifted[1:] = a.reshape(-1)
    _run(shifted[1:].view(m, k), b, out(), precision)  # a base pointer that is not 16-element aligned

    row = a[:1]
    _run(row.expand(m, k), b, out(), precision)  # an expanded a

    wide_out = torch.full((m, 2 * n), float("nan"), dtype=dtype, device=a.device)
    _run(a, b, wide_out[:, ::2], precision)  # a strided output
    assert torch.isnan(wide_out[:, 1::2]).all()  # and nothing written between its elements


def _operands(m=64, n=48, k=32, dtype=torch.bfloat16, device="cuda"):
    a = torch.ones((m, k), dtype=dtype, device=device)
    b = torch.ones((n, k), dtype=dtype, device=device)
    out = torch.full((m, n), 7.0, dtype=dtype, device=device)
    return a, b, out


@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("out_precision", ["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", [(300, 520, 100), (513, 1025, 3585)], ids=lambda s: "x".join(map(str, s)))
def test_the_second_entry(shape, precision, out_precision, beta):
    """gemm_nt_into: an output in a dtype of its own, overwritten or accumulated into."""
    m, n, k = shape
    a, b = harness.inputs({"m": m, "n": n, "k": k}, LAYOUT, precision, seed=5)
    dtype = {"fp32": torch.float32}.get(out_precision) or _dtype(out_precision)
    torch.manual_seed(1)
    before = torch.randn((m, n), device=a.device).mul_(k**0.5).to(dtype)
    wide = torch.full((m, 2 * n), 7.0, dtype=dtype, device=a.device)
    wide[:, ::2] = before if beta else float("nan")
    gemm_nt_into(a, b, wide[:, ::2], beta)
    torch.cuda.synchronize()
    reference = harness.reference(a, b, LAYOUT) + (before.double() if beta else 0)
    # the accumulation is in fp32; an fp32 output is held to it, not to the operands' precision
    checks, metrics = harness.compare(wide[:, ::2], reference, out_precision)
    assert all(checks.values()), (checks, metrics)
    assert (wide[:, 1::2] == 7.0).all()  # nothing between the elements of a strided output


def test_the_second_entry_refuses():
    a, b, out = _operands()
    for what, args in {
        "another beta": (a, b, out, 0.5),
        "mixed operands": (a, b.half(), out, 0.0),
        "an fp32 operand": (a.float(), b, out, 0.0),
        "an fp64 output": (a, b, out.double(), 0.0),
        "an output of another shape": (a, b, out[:, :-1], 1.0),
    }.items():
        with pytest.raises(ValueError):
            gemm_nt_into(*args)
            pytest.fail(f"accepted {what}")
    assert (out == 7.0).all()


def test_refuses_what_is_outside_the_contract():
    a, b, out = _operands()
    f32 = _operands(dtype=torch.float32)
    f16 = _operands(dtype=torch.float16)
    cpu = _operands(device="cpu")
    refused = {
        "another dtype": f32,
        "mixed dtypes": (a, f16[1], out),
        "an output of another dtype": (a, b, f16[2]),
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
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            gemm_nt(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[2] == 7.0).all(), f"wrote to the output of {what}"
