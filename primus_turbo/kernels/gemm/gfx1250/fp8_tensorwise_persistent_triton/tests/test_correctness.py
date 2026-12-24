###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx1250/fp8_tensorwise_persistent_triton against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx1250/fp8_tensorwise_persistent_triton

Needs one gfx1250 GPU, torch and triton; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (12, 5):
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo.kernels.gemm._harness import gemm as _gemm  # noqa: E402
from primus_turbo.kernels.gemm._harness import gemm_fp8_tensorwise as harness  # noqa: E402
from primus_turbo.kernels.gemm.gfx1250.fp8_tensorwise_persistent_triton.src.entry import (  # noqa: E402
    gemm_fp8_into,
    gemm_fp8_nn,
    gemm_fp8_nt,
    gemm_fp8_tn,
)

ENTRY = {"NT": gemm_fp8_nt, "NN": gemm_fp8_nn, "TN": gemm_fp8_tn}
LAYOUTS = tuple(ENTRY)
E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
LO, HI, BIG = 1, 16777216, 16384  # the claimed range, and a large size that fits in every dimension
HI_K = 262144  # the largest k
FP32_RMS = 1e-3  # relative rms error of a float32 output

SHAPES = [
    # one dimension at the top of the claimed range, and every corner of the range up to 16384
    (HI, 48, 40),
    (48, HI, 40),
    (40, 48, HI_K),
    *[(m, n, k) for m in (LO, BIG) for n in (LO, BIG) for k in (LO, BIG)],
    (64, 48, 3),
    # around the tile sizes (256 x 256, K blocks of 64 and 128): full, one short, one over
    (256, 256, 128),
    (255, 257, 127),
    (257, 255, 129),
    (33, 65, 17),
    (512, 1024, 256),
    (128, 128, 384),
    # around the switches of the launch configuration
    (3840, 4096, 512),
    (4096, 4097, 512),
    (8192, 3584, 256),
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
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
@pytest.mark.parametrize("shape", [(300, 520, 100), (512, 768, 128)], ids=_name)
def test_operands_that_are_views(shape, layout):
    """Strided, transposed-storage, misaligned and expanded operands, and strided outputs."""
    m, n, k = shape
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, layout, seed=3)

    def run(a, b, out=None):
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=a.device) if out is None else out
        ENTRY[layout](a, sa, b, sb, out)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, harness.reference(a, sa, b, sb, layout))
        assert all(checks.values()), (checks, metrics)

    wide_a = torch.zeros((2 * a.shape[0], 3 * a.shape[1]), dtype=a.dtype, device=a.device)
    wide_a[::2, ::3] = a
    run(wide_a[::2, ::3], b)  # a with steps in both dimensions
    run(a, b.t().contiguous().t())  # each operand stored transposed
    run(a.t().contiguous().t(), b)
    shifted = torch.zeros(a.numel() + 1, dtype=a.dtype, device=a.device)
    shifted[1:] = a.reshape(-1)
    run(shifted[1:].view_as(a), b)  # a base pointer that is not aligned
    run(a[:1].expand_as(a), b)  # an expanded a
    run(a, b[:, :1].expand_as(b))  # an expanded b
    run(a, b, torch.full((n, m), float("nan"), dtype=torch.bfloat16, device=a.device).t())
    wide_out = torch.full((m, 2 * n), float("nan"), dtype=torch.bfloat16, device=a.device)
    run(a, b, wide_out[:, ::2])  # a strided output
    assert torch.isnan(wide_out[:, 1::2]).all()  # and nothing written between its elements


def test_scales_in_the_shape_the_quantizers_return():
    a, sa, b, sb = harness.inputs({"m": 300, "n": 520, "k": 200}, "NT", seed=4)
    want, out = (torch.empty((300, 520), dtype=torch.bfloat16, device=a.device) for _ in range(2))
    gemm_fp8_nt(a, sa, b, sb, want)
    gemm_fp8_nt(a, sa.reshape(()), b, sb.reshape(()), out)
    assert torch.equal(out, want)


def test_scales_are_applied():
    """The same FP8 operands with other scales: the output follows the product of the scales."""
    a, sa, b, sb = harness.inputs({"m": 300, "n": 520, "k": 200}, "NT", seed=5)
    for fa, fb in ((1.0, 1.0), (0.25, 8.0), (1e-3, 1.0), (37.0, 1 / 3)):
        out = torch.full((300, 520), float("nan"), dtype=torch.bfloat16, device=a.device)
        gemm_fp8_nt(a, sa * fa, b, sb * fb, out)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, harness.reference(a, sa * fa, b, sb * fb, "NT"))
        assert all(checks.values()), (checks, metrics)


@pytest.mark.parametrize("trans", [(False, True), (False, False), (True, False), (True, True)])
@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("out_precision", ["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("dtypes", [(E4M3, E4M3), (E5M2, E5M2), (E4M3, E5M2), (E5M2, E4M3)])
def test_gemm_fp8_into(dtypes, out_precision, beta, trans):
    """The formats, output dtypes and transpositions the harness has no form for."""
    m, n, k = (300, 520, 200)
    trans_a, trans_b = trans
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, "NT", seed=7)
    a, b = (x.float().to(d) for x, d in zip((a, b), dtypes))  # inside the range of both formats
    ref = harness.reference(a, sa, b, sb, "NT")
    a = a.t().contiguous() if trans_a else a
    b = b if trans_b else b.t().contiguous()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[out_precision]
    out = torch.full((m, n), 3.0 if beta else float("nan"), dtype=dtype, device=a.device)
    gemm_fp8_into(a, sa, b, sb, out, trans_a, trans_b, beta)
    ref = ref + 3.0 * beta
    torch.cuda.synchronize()
    if out_precision == "fp32":  # the FP8 matrix instructions round their products: no full fp32 accuracy
        assert float((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()) < FP32_RMS
    checks, metrics = _gemm.compare(out, ref, "bf16" if out_precision == "fp32" else out_precision)
    assert all(checks.values()), (checks, metrics)


def _operands(device="cuda"):
    m, n, k = 64, 48, 32
    a = torch.ones((m, k), dtype=E4M3, device=device)
    b = torch.ones((n, k), dtype=E4M3, device=device)
    sa = torch.ones(1, dtype=torch.float32, device=device)
    sb = torch.ones(1, dtype=torch.float32, device=device)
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
        "another beta": (a, sa, b, sb, out, False, True, 0.5),
    }
    for what, args in bad.items():
        with pytest.raises(ValueError):
            gemm_fp8_into(*args)
            pytest.fail(f"accepted {what}")
    assert (out == 7.0).all()
