###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx1250/fp8_tensorwise_persistent_triton against the harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx1250/fp8_tensorwise_persistent_triton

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

from primus_turbo.kernels.gemm._harness import gemm_fp8_tensorwise as harness  # noqa: E402
from primus_turbo.kernels.gemm.gfx1250.fp8_tensorwise_persistent_triton.src.entry import run  # noqa: E402

LAYOUTS = ("NT", "NN", "TN", "TT")
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
FORMS = [{"write": write, "out": out} for write in ("overwrite", "add") for out in ("bf16", "fp16", "fp32")]
E4M3 = torch.float8_e4m3fn
LO, HI, BIG = 1, 16777216, 16384  # the claimed range, and a large size that fits in every dimension
HI_K = 4194304  # the largest k: past it the signal-to-noise ratio, which falls with sqrt(k), nears its bound
FP32_RMS = 1e-3  # relative rms error of a float32 output

SHAPES = [
    # one dimension at the top of the claimed range, and every corner of the range up to 16384
    (HI, 48, 40),
    (48, HI, 40),
    (40, 48, HI_K),
    (256, 256, 2097152),  # a long k, as of a weight gradient: above 262144 the bound grows with sqrt(k)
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
@pytest.mark.parametrize("shape", [(300, 520, 200), (255, 257, 127), (512, 1024, 256)], ids=_name)
def test_precisions(shape, precision, layout):
    """E5M2 operands, and one of each format."""
    m, n, k = shape
    result = harness.check(_entry(layout), {"m": m, "n": n, "k": k}, layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("form", FORMS, ids=lambda f: f"{f['write']}-{f['out']}")
@pytest.mark.parametrize("shape", [(300, 520, 200), (513, 1025, 384)], ids=_name)
def test_forms(shape, form, layout):
    """Every form the Cell takes: out overwritten or added to, in bfloat16, float16 or float32."""
    m, n, k = shape
    result = harness.check(_entry(layout), {"m": m, "n": n, "k": k}, layout, form=form)
    assert result["status"] == "pass", result
    if form["out"] == "fp32":  # the FP8 matrix instructions round their products: no full fp32 accuracy
        assert float(result["metrics"]["rms_err_over_rms_ref"]) < FP32_RMS, result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", [(300, 520, 100), (512, 768, 128)], ids=_name)
def test_operands_that_are_views(shape, layout):
    """Strided, transposed-storage, misaligned and expanded operands, and strided outputs."""
    m, n, k = shape
    a, sa, b, sb = harness.inputs({"m": m, "n": n, "k": k}, layout, seed=3)

    def check(a, b, out=None):
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=a.device) if out is None else out
        run(a, sa, b, sb, out, layout=layout)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, harness.reference(a, sa, b, sb, layout))
        assert all(checks.values()), (checks, metrics)

    wide_a = torch.zeros((2 * a.shape[0], 3 * a.shape[1]), dtype=a.dtype, device=a.device)
    wide_a[::2, ::3] = a
    check(wide_a[::2, ::3], b)  # a with steps in both dimensions
    check(a, b.t().contiguous().t())  # each operand stored transposed
    check(a.t().contiguous().t(), b)
    shifted = torch.zeros(a.numel() + 1, dtype=a.dtype, device=a.device)
    shifted[1:] = a.reshape(-1)
    check(shifted[1:].view_as(a), b)  # a base pointer that is not aligned
    check(a[:1].expand_as(a), b)  # an expanded a
    check(a, b[:, :1].expand_as(b))  # an expanded b
    check(a, b, torch.full((n, m), float("nan"), dtype=torch.bfloat16, device=a.device).t())
    wide_out = torch.full((m, 2 * n), float("nan"), dtype=torch.bfloat16, device=a.device)
    check(a, b, wide_out[:, ::2])  # a strided output
    assert torch.isnan(wide_out[:, 1::2]).all()  # and nothing written between its elements


def test_scales_in_the_shape_the_quantizers_return():
    a, sa, b, sb = harness.inputs({"m": 300, "n": 520, "k": 200}, "NT", seed=4)
    want, out = (torch.empty((300, 520), dtype=torch.bfloat16, device=a.device) for _ in range(2))
    run(a, sa, b, sb, want, layout="NT")
    run(a, sa.reshape(()), b, sb.reshape(()), out, layout="NT")
    assert torch.equal(out, want)


def test_scales_are_applied():
    """The same FP8 operands with other scales: the output follows the product of the scales."""
    a, sa, b, sb = harness.inputs({"m": 300, "n": 520, "k": 200}, "NT", seed=5)
    for fa, fb in ((1.0, 1.0), (0.25, 8.0), (1e-3, 1.0), (37.0, 1 / 3)):
        out = torch.full((300, 520), float("nan"), dtype=torch.bfloat16, device=a.device)
        run(a, sa * fa, b, sb * fb, out, layout="NT")
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, harness.reference(a, sa * fa, b, sb * fb, "NT"))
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
    }
    for what, operands in refused.items():
        for write in ("overwrite", "add"):
            with pytest.raises(ValueError):
                run(*operands, layout="NT", write=write)
                pytest.fail(f"accepted {what} ({write})")
            torch.cuda.synchronize()
            assert (operands[4].float() == 7.0).all(), f"wrote to the output of {what} ({write})"
    for what, form in {
        "another layout": {"layout": "TX"},
        "flags that do not fit the shapes": {"layout": "TN"},
        "another write": {"layout": "NT", "write": "accumulate"},
    }.items():
        with pytest.raises(ValueError):
            run(a, sa, b, sb, out, **form)
            pytest.fail(f"accepted {what}")
    assert (out == 7.0).all()
