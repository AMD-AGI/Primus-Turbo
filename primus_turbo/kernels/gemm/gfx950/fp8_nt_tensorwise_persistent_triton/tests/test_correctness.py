###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/fp8_nt_tensorwise_persistent_triton against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/fp8_nt_tensorwise_persistent_triton

Needs one gfx950 GPU, torch and triton; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.gemm._harness import gemm_fp8_tensorwise as harness  # noqa: E402
from primus_turbo.kernels.gemm.gfx950.fp8_nt_tensorwise_persistent_triton.src.entry import (  # noqa: E402
    gemm_fp8_nt,
)

LAYOUT = "NT"
FP8 = torch.float8_e4m3fn
LO, HI = 1, 16384  # the claimed range of m and n
K_LO = 2  # and k from 2: k = 1 is refused

SHAPES = [
    # every corner of the claimed range
    *[(m, n, k) for m in (LO, HI) for n in (LO, HI) for k in (K_LO, HI)],
    (64, 48, 3),
    # around the tile sizes (256 x 256, K blocks of 128): full, one short, one over
    (256, 256, 128),
    (255, 257, 127),
    (257, 255, 129),
    (33, 65, 17),
    (512, 1024, 256),
    (128, 128, 384),
    # around the switch of the row grouping (16 tiles in the smaller dimension)
    (3840, 4096, 512),
    (4096, 4097, 512),
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    m, n, k = shape
    result = harness.check(gemm_fp8_nt, {"m": m, "n": n, "k": k}, LAYOUT)
    assert result["status"] == "pass", result


def _run(a, sa, b, sb, out):
    gemm_fp8_nt(a, sa, b, sb, out)
    torch.cuda.synchronize()
    checks, metrics = harness.compare(out, harness.reference(a, sa, b, sb, LAYOUT))
    assert all(checks.values()), (checks, metrics)


@pytest.mark.parametrize("shape", [(300, 520, 100), (512, 768, 128)], ids=lambda s: "x".join(map(str, s)))
def test_operands_that_are_views(shape):
    """Strided, transposed-storage, misaligned and expanded operands, and a strided output."""
    m, n, k = shape
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, LAYOUT, seed=3)

    def out():
        return torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=a.device)

    wide_a = torch.zeros((2 * m, 3 * k), dtype=FP8, device=a.device)
    wide_a[::2, ::3] = a
    _run(wide_a[::2, ::3], sa, b, sb, out())  # a with steps in both dimensions

    b_kn = b.t().contiguous()
    _run(a, sa, b_kn.t(), sb, out())  # b stored [k, n]: K is not contiguous in b

    shifted = torch.zeros(m * k + 1, dtype=FP8, device=a.device)
    shifted[1:] = a.reshape(-1)
    _run(shifted[1:].view(m, k), sa, b, sb, out())  # a base pointer that is not aligned

    row = a[:1]
    _run(row.expand(m, k), sa, b, sb, out())  # an expanded a

    wide_out = torch.full((m, 2 * n), float("nan"), dtype=torch.bfloat16, device=a.device)
    _run(a, sa, b, sb, wide_out[:, ::2])  # a strided output
    assert torch.isnan(wide_out[:, 1::2]).all()  # and nothing written between its elements


def test_scales_are_applied():
    """The same FP8 operands with other scales: the output follows the product of the scales."""
    shape = {"m": 300, "n": 520, "k": 200}
    a, sa, b, sb = harness.inputs(shape, LAYOUT, seed=5)
    for fa, fb in ((1.0, 1.0), (0.25, 8.0), (1e-3, 1.0), (37.0, 1 / 3)):
        out = torch.full((300, 520), float("nan"), dtype=torch.bfloat16, device=a.device)
        _run(a, sa * fa, b, sb * fb, out)


def _operands(m=64, n=48, k=32, device="cuda"):
    a = torch.ones((m, k), dtype=FP8, device=device)
    b = torch.ones((n, k), dtype=FP8, device=device)
    s = torch.ones(1, dtype=torch.float32, device=device)
    out = torch.full((m, n), 7.0, dtype=torch.bfloat16, device=device)
    return a, s, b, s.clone(), out


def test_refuses_what_is_outside_the_contract():
    a, sa, b, sb, out = _operands()
    cpu = _operands(device="cpu")
    bf16 = torch.ones((64, 32), dtype=torch.bfloat16, device=a.device)
    e5m2 = torch.ones((64, 32), dtype=torch.float8_e5m2, device=a.device)
    refused = {
        "an operand that is not FP8": (bf16, sa, b, sb, out),
        "an E5M2 operand": (e5m2, sa, b, sb, out),
        "an output that is not bfloat16": (a, sa, b, sb, out.to(torch.float16)),
        "a scale that is not float32": (a, sa.double(), b, sb, out),
        "a 0-d scale": (a, sa.reshape(()), b, sb, out),
        "a per-row scale": (a, sa.expand(64).contiguous(), b, sb, out),
        "a scale that is not a tensor": (a, 1.0, b, sb, out),
        "a scale on another device": (a, sa.cpu(), b, sb, out),
        "k that does not agree": (a, sa, b[:, :-1], sb, out),
        "an output of another shape": (a, sa, b, sb, out[:, :-1]),
        "a 1-D operand": (a[0], sa, b, sb, out),
        "a 3-D operand": (a[None], sa, b, sb, out),
        "operands that are not on a GPU": cpu,
        "an output on another device": (a, sa, b, sb, cpu[4]),
        "k above the claimed range": (
            torch.ones((2, HI + 1), dtype=FP8, device=a.device),
            sa,
            torch.ones((3, HI + 1), dtype=FP8, device=a.device),
            sb,
            torch.full((2, 3), 7.0, dtype=torch.bfloat16, device=a.device),
        ),
        "k = 1": (a[:, :1], sa, b[:, :1], sb, out),
        "an empty dimension": (a[:0], sa, b, sb, out[:0]),
        "an expanded output": (a, sa, b, sb, out[:, :1].expand(-1, out.shape[1])),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            gemm_fp8_nt(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[4].float() == 7.0).all(), f"wrote to the output of {what}"
