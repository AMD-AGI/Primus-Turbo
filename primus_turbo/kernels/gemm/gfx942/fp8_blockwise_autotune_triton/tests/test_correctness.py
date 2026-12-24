###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx942/fp8_blockwise_autotune_triton against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx942/fp8_blockwise_autotune_triton

Needs one gfx942 GPU, torch and triton; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 4):
    pytest.skip("this Cell is written for gfx942", allow_module_level=True)

from primus_turbo.kernels.gemm._harness import gemm as _gemm  # noqa: E402
from primus_turbo.kernels.gemm._harness import gemm_fp8_blockwise as harness  # noqa: E402
from primus_turbo.kernels.gemm.gfx942.fp8_blockwise_autotune_triton.src.entry import (  # noqa: E402
    gemm_fp8_into,
    gemm_fp8_nn,
    gemm_fp8_nt,
    gemm_fp8_tn,
)

ENTRY = {"NT": gemm_fp8_nt, "NN": gemm_fp8_nn, "TN": gemm_fp8_tn}
LAYOUTS = tuple(ENTRY)
E4M3, E5M2 = torch.float8_e4m3fnuz, torch.float8_e5m2fnuz
LO, HI = 1, 16384  # the claimed range of m, n and k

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
]


def _name(shape):
    return "x".join(map(str, shape))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES, ids=_name)
def test_matches_the_reference(shape, layout):
    m, n, k = shape
    result = harness.check(ENTRY[layout], {"m": m, "n": n, "k": k}, layout)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
def test_operands_with_a_step_between_rows_and_a_transposed_output(layout):
    shape = {"m": 255, "n": 257, "k": 129}  # one of SHAPES, so already tuned
    a, sa, b, sb = harness.inputs(shape, layout, seed=3)
    ref = harness.reference(a, sa, b, sb, layout)

    def padded(x):
        wide = torch.zeros((x.shape[0], x.shape[1] + 24), dtype=x.dtype, device=x.device)
        wide[:, : x.shape[1]] = x
        return wide[:, : x.shape[1]]

    for x, y in ((padded(a), b), (a, padded(b))):
        for out in (torch.empty_like(ref), torch.empty_like(ref.T).T):
            out = out.to(torch.bfloat16).fill_(float("nan"))
            ENTRY[layout](x, sa, y, sb, out)
            torch.cuda.synchronize()
            checks, metrics = harness.compare(out, ref)
            assert all(checks.values()), (checks, metrics)


@pytest.mark.parametrize("trans", [(False, True), (False, False), (True, False)])
@pytest.mark.parametrize("out_precision", ["bf16", "fp16"])
@pytest.mark.parametrize("dtypes", [(E4M3, E4M3), (E5M2, E5M2), (E4M3, E5M2), (E5M2, E4M3)])
def test_gemm_fp8_into(dtypes, out_precision, trans):
    """The formats, output dtypes and transpositions the harness has no form for."""
    m, n, k = (255, 257, 129)
    trans_a, trans_b = trans
    layout = {(False, True): "NT", (False, False): "NN", (True, False): "TN"}[trans]
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, layout, seed=7)
    a, b = (x.float().to(d) for x, d in zip((a, b), dtypes))  # inside the range of both formats
    ref = harness.reference(a, sa, b, sb, layout)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[out_precision]
    out = torch.full((m, n), float("nan"), dtype=dtype, device=a.device)
    gemm_fp8_into(a, sa, b, sb, out, trans_a, trans_b)
    torch.cuda.synchronize()
    checks, metrics = _gemm.compare(out, ref, out_precision)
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
        "an E5M2 operand": (a.float().to(E5M2), sa, b, sb, out),
        "an output that is not bfloat16": (a, sa, b, sb, out.to(torch.float16)),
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
            gemm_fp8_nt(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[4].float() == 7.0).all(), f"wrote to the output of {what}"
    bad = {
        "a bf16 operand": (a.to(torch.bfloat16), sa, b, sb, out),
        "an fp64 output": (a, sa, b, sb, out.double()),
        "flags that do not fit the shapes": (a, sa, b, sb, out, True, False),
        "an fp32 output": (a, sa, b, sb, out.float()),
        "both operands transposed": (a.t(), sa, b, sb, out, True, True),
    }
    for what, args in bad.items():
        with pytest.raises(ValueError):
            gemm_fp8_into(*args)
            pytest.fail(f"accepted {what}")
    assert (out == 7.0).all()
