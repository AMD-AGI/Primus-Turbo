###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/general_hipblaslt against the GEMM harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/general_hipblaslt

Needs one gfx950 GPU, torch and hipcc (the Cell's library is built on first use); skipped with the
reason otherwise.
"""

import ctypes

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.kernels import _build  # noqa: E402
from primus_turbo.kernels.gemm._harness import gemm as harness  # noqa: E402

if _build.hipcc() is None and _build.built(kernels.by_id("gemm/gfx950/general_hipblaslt")) is None:
    pytest.skip("needs hipcc to build the Cell, or a shipped build", allow_module_level=True)

KERNEL = "gemm/gfx950/general_hipblaslt"
LAYOUTS = ("NT", "NN", "TN")
PRECISIONS = ("bf16", "fp16", "fp32")
LO, HI = 1, 16384  # the claimed range of m, n and k
ENTRY = {layout: kernels.entry(KERNEL, layout.lower()) for layout in LAYOUTS}

CORNERS = [(m, n, k) for m in (LO, HI) for n in (LO, HI) for k in (LO, HI)]
SHAPES = [
    (256, 256, 64),
    (255, 257, 63),
    (33, 65, 17),
    (7, 3, 5),  # every dimension different and odd: a swapped dimension cannot pass
    (1000, 3000, 500),
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


def _dtype(precision):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape, layout, precision):
    m, n, k = shape
    result = harness.check(ENTRY[layout], {"m": m, "n": n, "k": k}, layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", CORNERS, ids=lambda s: "x".join(map(str, s)))
def test_corners_of_the_claimed_range(shape, layout):
    m, n, k = shape
    result = harness.check(ENTRY[layout], {"m": m, "n": n, "k": k}, layout, "bf16")
    assert result["status"] == "pass", result


def test_two_streams_do_not_share_a_workspace():
    """The same GEMM on torch's default stream and on a second one, interleaved."""
    shape = {"m": 512, "n": 768, "k": 1024}
    a, b = harness.inputs(shape, "NT", "bf16", seed=5)
    ref = harness.reference(a, b, "NT")
    other = torch.cuda.Stream()
    outs = [torch.full((512, 768), float("nan"), dtype=a.dtype, device=a.device) for _ in range(8)]
    for i, out in enumerate(outs):
        if i % 2:
            with torch.cuda.stream(other):
                ENTRY["NT"](a, b, out)
        else:
            ENTRY["NT"](a, b, out)
    other.synchronize()
    torch.cuda.synchronize()
    for out in outs:
        checks, metrics = harness.compare(out, ref, "bf16")
        assert all(checks.values()), (checks, metrics)


def _operands(m=64, n=48, k=32, dtype=torch.bfloat16, device="cuda"):
    a = torch.ones((m, k), dtype=dtype, device=device)
    b = torch.ones((n, k), dtype=dtype, device=device)
    out = torch.full((m, n), 7.0, dtype=dtype, device=device)
    return a, b, out


def test_the_binding_refuses_what_is_outside_the_contract():
    a, b, out = _operands()
    f64 = _operands(dtype=torch.float64)
    f16 = _operands(dtype=torch.float16)
    cpu = _operands(device="cpu")
    wide = torch.ones((64, 64), dtype=a.dtype, device=a.device)
    refused = {
        "another dtype": f64,
        "mixed dtypes": (a, f16[1], out),
        "an output of another dtype": (a, b, f16[2]),
        "k that does not agree": (a, b[:, :-1].contiguous(), out),
        "an output of another shape": (a, b, out[:, :-1].contiguous()),
        "a 1-D operand": (a[0], b, out),
        "a 3-D operand": (a[None], b, out),
        "operands that are not on a GPU": cpu,
        "an output on another device": (a, b, cpu[2]),
        "an operand that is not contiguous": (wide[:, ::2], b, out),
        "an output that is not contiguous": (
            a,
            b,
            torch.full((64, 96), 7.0, dtype=a.dtype, device=a.device)[:, ::2],
        ),
        "an empty dimension": (a[:0], b, out[:0]),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            ENTRY["NT"](*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[2] == 7.0).all(), f"wrote to the output of {what}"


def test_the_library_refuses_what_is_outside_the_contract():
    """The C entries themselves: nonzero status, a message, and nothing written."""
    cell = kernels.by_id(KERNEL)
    library = _build.library(cell, "libgemm_hipblaslt.so")
    a, b, out = _operands()
    stream = torch.cuda.current_stream().cuda_stream
    error = ctypes.create_string_buffer(256)
    for symbol in ("gemm_nt", "gemm_nn", "gemm_tn"):
        function = getattr(library, symbol)
        function.restype = ctypes.c_int32
        function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_int32, ctypes.c_void_p]
        function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
        pointers = (a.data_ptr(), b.data_ptr(), out.data_ptr())
        cases = {
            "an unknown precision": (*pointers, 64, 48, 32, 3, stream),
            "a dimension above the range": (*pointers, 64, 48, HI + 1, 0, stream),
            "a dimension of zero": (*pointers, 0, 48, 32, 0, stream),
            "a null output": (pointers[0], pointers[1], None, 64, 48, 32, 0, stream),
        }
        for what, arguments in cases.items():
            status = function(*arguments, error, 256)
            assert status != 0 and error.value, f"{symbol} accepted {what}"
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id(KERNEL)
    shape = {"m": 300, "n": 520, "k": 100}
    requests = [
        kernels.request(cell, shape, layout, precision) for layout in LAYOUTS for precision in PRECISIONS
    ]
    requests += [kernels.request(cell, shape, layout, contiguous=False) for layout in LAYOUTS]
    harness.check_supports(cell, ENTRY, requests)
