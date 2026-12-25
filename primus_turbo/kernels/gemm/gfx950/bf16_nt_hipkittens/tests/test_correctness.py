###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/bf16_nt_hipkittens against the GEMM harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/bf16_nt_hipkittens

Needs one gfx950 GPU and torch, and either a shipped build of the Cell or hipcc and the
3rdparty/hipkittens submodule (the library is then built on first use); skipped with the reason
otherwise.
"""

import ctypes
import functools

import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.kernels import _build  # noqa: E402
from primus_turbo.kernels.gemm._harness import gemm as harness  # noqa: E402

KERNEL = "gemm/gfx950/bf16_nt_hipkittens"
CELL = kernels.by_id(KERNEL)
_HEADERS = CELL.root.parent / "3rdparty" / "hipkittens" / "include" / "cdna4" / "includes.cuh"
if _build.built(CELL) is None and (_build.hipcc() is None or not _HEADERS.is_file()):
    pytest.skip(
        "needs a build of the Cell, or hipcc and the 3rdparty/hipkittens submodule", allow_module_level=True
    )

LAYOUT, PRECISION = "NT", "bf16"
gemm_nt = kernels.entry(KERNEL)

SHAPES = [
    # every corner of the claimed range: m 256..16384 (multiples of 256), n 2..16384 (even), k 8..16384 (multiples of 8)
    *[(m, n, k) for m in (256, 16384) for n in (2, 16384) for k in (8, 16384)],
    # around the tile (256 x 256, K steps of 64, unmasked K loop when k is a multiple of 128)
    (256, 256, 64),
    (256, 256, 128),
    (512, 254, 72),
    (256, 258, 120),
    (768, 1000, 136),
    (1024, 6, 56),
    (4352, 4354, 200),  # more than one group of 16 m-blocks, a partial last tile in n
    # shapes consumers use: Llama-3 8B projections and MLP at 2048 tokens, a square 4096
    (2048, 4096, 4096),
    (2048, 14336, 4096),
    (2048, 4096, 14336),
    (4096, 4096, 4096),
]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    m, n, k = shape
    result = harness.check(gemm_nt, {"m": m, "n": n, "k": k}, LAYOUT, PRECISION)
    assert result["status"] == "pass", result


def test_operands_and_output_at_any_offset_of_an_allocation():
    """Contiguous buffers whose first element is not 16-byte aligned."""
    m, n, k = 512, 258, 136
    a, b = harness.inputs({"m": m, "n": n, "k": k}, LAYOUT, PRECISION, seed=3)
    ref = harness.reference(a, b, LAYOUT)

    def shifted(t, by):
        flat = torch.full((t.numel() + by,), float("nan"), dtype=t.dtype, device=t.device)
        flat[by:] = t.reshape(-1)
        return flat[by:].view(t.shape)

    for by_a, by_b, by_out in ((1, 0, 0), (0, 3, 0), (0, 0, 1), (5, 7, 3)):
        out = shifted(torch.full((m, n), float("nan"), dtype=a.dtype, device=a.device), by_out)
        gemm_nt(shifted(a, by_a), shifted(b, by_b), out)
        torch.cuda.synchronize()
        checks, metrics = harness.compare(out, ref, PRECISION)
        assert all(checks.values()), ((by_a, by_b, by_out), checks, metrics)


def _operands(m=256, n=48, k=32, dtype=torch.bfloat16, device="cuda"):
    a = torch.ones((m, k), dtype=dtype, device=device)
    b = torch.ones((n, k), dtype=dtype, device=device)
    out = torch.full((m, n), 7.0, dtype=dtype, device=device)
    return a, b, out


def test_refuses_what_is_outside_the_contract():
    a, b, out = _operands()
    f16 = _operands(dtype=torch.float16)
    cpu = _operands(device="cpu")
    wide = torch.ones((256, 64), dtype=a.dtype, device=a.device)
    by_the_binding = {  # ValueError before the library is called
        "fp16, which this Cell does not implement": f16,
        "mixed dtypes": (a, f16[1], out),
        "k that does not agree": (a, b[:, :-8].contiguous(), out),
        "an output of another shape": (a, b, out[:, :-2].contiguous()),
        "a 1-D operand": (a[0], b, out),
        "operands that are not on a GPU": cpu,
        "an operand that is not contiguous": (wide[:, ::2], b, out),
    }
    by_the_library = {  # status 2 (outside the contract), raised as ValueError too
        "m that is not a multiple of 256": _operands(m=255),
        "an odd n": _operands(n=47),
        "k that is not a multiple of 8": _operands(k=36),
        "k above the claimed range": _operands(k=16392),
    }
    for refused in (by_the_binding, by_the_library):
        for what, operands in refused.items():
            with pytest.raises(ValueError):
                gemm_nt(*operands)
                pytest.fail(f"accepted {what}")
            torch.cuda.synchronize()
            assert (operands[2] == 7.0).all(), f"wrote to the output of {what}"


def test_the_library_reports_a_status_and_a_message():
    function = _build.library(CELL, "libgemm_hipkittens.so").gemm_nt
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_int32, ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    a, b, out = _operands()
    stream = torch.cuda.current_stream().cuda_stream
    error = ctypes.create_string_buffer(256)
    pointers = (a.data_ptr(), b.data_ptr(), out.data_ptr())
    cases = {
        "fp16": ((*pointers, 256, 48, 32, 1, stream), 1),
        "a null output": ((pointers[0], pointers[1], None, 256, 48, 32, 0, stream), 1),
        "m of zero": ((*pointers, 0, 48, 32, 0, stream), 2),
        "an odd n": ((*pointers, 256, 47, 32, 0, stream), 2),
    }
    for what, (arguments, expected) in cases.items():
        assert function(*arguments, error, 256) == expected and error.value, what
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_supports_agrees_with_the_kernel():
    request = functools.partial(kernels.request, CELL)
    harness.check_supports(
        CELL,
        gemm_nt,
        [
            request({"m": 256, "n": 48, "k": 32}),
            request({"m": 512, "n": 258, "k": 136}),
            request({"m": 255, "n": 48, "k": 32}),  # m is not a multiple of 256
            request({"m": 256, "n": 47, "k": 32}),  # an odd n
            request({"m": 256, "n": 48, "k": 36}),  # k is not a multiple of 8
            request({"m": 256, "n": 48, "k": 32}, contiguous=False),
        ],
    )
    assert not kernels.accepts(CELL, request({"m": 256, "n": 48, "k": 32}, precision="fp16"))
    assert not kernels.accepts(CELL, request({"m": 256, "n": 48, "k": 32}, layout="NN"))
