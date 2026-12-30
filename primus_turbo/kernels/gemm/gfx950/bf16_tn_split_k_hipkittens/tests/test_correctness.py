###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of gemm/gfx950/bf16_tn_split_k_hipkittens against the GEMM harness (fp64 reference).

    pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/bf16_tn_split_k_hipkittens

Needs one gfx950 GPU and torch; skipped with the reason otherwise. The Cell's library is built
with the package; after an edit, in a checkout:

    python -m primus_turbo.kernels build gemm/gfx950/bf16_tn_split_k_hipkittens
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
from primus_turbo.dispatch.gemm.contracts import gemm as harness  # noqa: E402
from primus_turbo.kernels import _build  # noqa: E402
from primus_turbo.kernels.gemm.gfx950.bf16_tn_split_k_hipkittens.src import split as splits  # noqa: E402

KERNEL = "gemm/gfx950/bf16_tn_split_k_hipkittens"
CELL = kernels.by_id(KERNEL)

LAYOUT, PRECISION = "TN", "bf16"
gemm_tn = kernels.entry(KERNEL)
CUS = torch.cuda.get_device_properties(0).multi_processor_count

SHAPES = [
    # every corner of the claimed range: m, n 256..16384 (multiples of 256), k 64..65536 (multiples of 64)
    *[(m, n, k) for m in (256, 16384) for n in (256, 16384) for k in (64, 65536)],
    # one K step, a few K steps, uneven slices (k / 64 not a multiple of the split)
    (256, 512, 128),
    (512, 256, 1088),
    (768, 1280, 4160),
    # weight gradients of consumers: Llama-3 8B projections at 8192 / 32768 tokens, an MLP up
    (4096, 4096, 8192),
    (4096, 1024, 32768),
    (14336, 4096, 8192),
    (1024, 1024, 32768),  # few tiles, long k: the most slices
]


def _split(shape):
    return splits.default_split(*shape, CUS)


def test_the_shapes_cover_every_split_count_the_rule_gives_them():
    """The shapes above run 1 slice and several (the rule's maximum among them)."""
    assert {_split(s) for s in SHAPES} >= {1, 16}


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(shape):
    m, n, k = shape
    result = harness.check(gemm_tn, {"m": m, "n": n, "k": k}, LAYOUT, PRECISION)
    assert result["status"] == "pass", (_split(shape), result)
    assert result["observations"]["bitwise_repeatable"], "the split-K reduction is in a fixed order"


def _library():
    function = _build.library(CELL, "libgemm_wgrad_hipkittens.so").gemm_tn
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 6 + [ctypes.c_int32]
    function.argtypes += [ctypes.c_void_p] * 2 + [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int64,
    ]
    return function


def _run_split(a, b, out, split, counters=None):
    """The library on ``split`` slices, with its own workspace and counters (``counters`` to reuse a set)."""
    (k, m), n = a.shape, b.shape[1]
    ws = torch.empty(max(1, splits.workspace_values(m, n, split)), dtype=torch.float32, device=a.device)
    if counters is None:
        counters = torch.zeros((m // 256) * (n // 256), dtype=torch.int64, device=a.device)
    error = ctypes.create_string_buffer(256)
    status = _library()(
        a.data_ptr(), b.data_ptr(), out.data_ptr(), m, n, k, a.stride(0), b.stride(0), out.stride(0), split,
        ws.data_ptr(), counters.data_ptr(), 0, torch.cuda.current_stream().cuda_stream, error, 256,
    )  # fmt: skip
    assert status == 0, error.value
    return counters


@pytest.mark.parametrize("shape", [(256, 256, 64), (256, 512, 128), (512, 256, 1024), (768, 1536, 2048)])
def test_every_split_and_the_counters_come_back_to_zero(shape):
    """Production's test of the split-K kernel: every split from 1 to 16 and k / 64, three times each on one
    counter set, which every launch must leave zero."""
    m, n, k = shape
    a, b = harness.inputs({"m": m, "n": n, "k": k}, LAYOUT, PRECISION, seed=5)
    ref = harness.reference(a, b, LAYOUT)
    steps = k // 64
    for split in sorted({1, 2, 3, 7, 16, steps} & set(range(1, min(16, steps) + 1))):
        counters = None
        outs = []
        for _ in range(3):
            out = torch.full((m, n), float("nan"), dtype=a.dtype, device=a.device)
            counters = _run_split(a, b, out, split, counters)
            torch.cuda.synchronize()
            assert (counters == 0).all(), f"split {split}: counters left {counters.tolist()}"
            checks, metrics = harness.compare(out, ref, PRECISION)
            assert all(checks.values()), (split, checks, metrics)
            outs.append(out)
        assert all(torch.equal(outs[0], o) for o in outs[1:]), f"split {split} does not repeat bitwise"


def test_rows_further_apart_than_the_matrix_is_wide():
    """Slices of wider activations (production's use: rows 8k elements apart), and an output inside a wider one."""
    m, n, k = 512, 512, 2048
    g = torch.Generator(device="cuda").manual_seed(7)
    wide_a = torch.randn(k, 1024, generator=g, device="cuda").bfloat16()
    wide_b = torch.randn(k, 776, generator=g, device="cuda").bfloat16()
    a, b = wide_a[:, 256:768], wide_b[:, 8 : 8 + n]
    wide_out = torch.full((m, 1032), float("nan"), dtype=torch.bfloat16, device="cuda")
    out = wide_out[:, 520:]
    gemm_tn(a, b, out)
    torch.cuda.synchronize()
    checks, metrics = harness.compare(out, harness.reference(a, b, LAYOUT), PRECISION)
    assert all(checks.values()), (checks, metrics)
    assert wide_out[:, :520].isnan().all(), "wrote outside out"


def _operands(m=256, n=256, k=64, dtype=torch.bfloat16, device="cuda"):
    a = torch.ones((k, m), dtype=dtype, device=device)
    b = torch.ones((k, n), dtype=dtype, device=device)
    out = torch.full((m, n), 7.0, dtype=dtype, device=device)
    return a, b, out


def _shifted(t, by):
    flat = torch.full((t.numel() + by,), 7.0, dtype=t.dtype, device=t.device)
    flat[by:] = t.reshape(-1)
    return flat[by:].view(t.shape)


def test_refuses_what_is_outside_the_contract():
    a, b, out = _operands()
    f16 = _operands(dtype=torch.float16)
    cpu = _operands(device="cpu")
    wide = torch.ones((64, 512), dtype=a.dtype, device=a.device)
    odd_rows = torch.ones((64, 260), dtype=a.dtype, device=a.device)
    by_the_binding = {  # ValueError before the library is called
        "fp16, which this Cell does not implement": f16,
        "mixed dtypes": (a, f16[1], out),
        "k that does not agree": (a, b[:-1].contiguous(), out),
        "an output of another shape": (a, b, out[:, :-2].contiguous()),
        "a 1-D operand": (a[0], b, out),
        "operands that are not on a GPU": cpu,
        "an operand with a column stride of 2": (wide[:, ::2], b, out),
        "rows 260 elements apart": (odd_rows[:, :256], b, out),
        "an operand that starts 2 bytes into its buffer": (_shifted(a, 1), b, out),
        "m that is not a multiple of 256": _operands(m=255),
        "n that is not a multiple of 256": _operands(n=264),
        "k that is not a multiple of 64": _operands(k=96),
    }
    for what, operands in by_the_binding.items():
        with pytest.raises(ValueError):
            gemm_tn(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[2] == 7.0).all(), f"wrote to the output of {what}"


def test_the_library_reports_a_status_and_a_message():
    function = _library()
    a, b, out = _operands()
    stream = torch.cuda.current_stream().cuda_stream
    error = ctypes.create_string_buffer(256)
    p = (a.data_ptr(), b.data_ptr(), out.data_ptr())
    cases = {
        "fp16": ((*p, 256, 256, 64, 256, 256, 256, 1, None, None, 1, stream), 1),
        "a null output": ((p[0], p[1], None, 256, 256, 64, 256, 256, 256, 1, None, None, 0, stream), 1),
        "an unaligned operand": (
            (p[0] + 2, *p[1:], 256, 256, 64, 256, 256, 256, 1, None, None, 0, stream),
            1,
        ),
        "m of zero": ((*p, 0, 256, 64, 256, 256, 256, 1, None, None, 0, stream), 2),
        "m of 255": ((*p, 255, 256, 64, 256, 256, 256, 1, None, None, 0, stream), 2),
        "k of 96": ((*p, 256, 256, 96, 256, 256, 256, 1, None, None, 0, stream), 2),
        "rows closer than the matrix is wide": (
            (*p, 256, 256, 64, 248, 256, 256, 1, None, None, 0, stream),
            1,
        ),
        "a split of 0": ((*p, 256, 256, 64, 256, 256, 256, 0, None, None, 0, stream), 1),
        "a split above k / 64": ((*p, 256, 256, 64, 256, 256, 256, 2, None, None, 0, stream), 1),
        "a split above 16": ((*p, 256, 256, 2048, 256, 256, 256, 17, None, None, 0, stream), 1),
        "a split of 2 without a workspace": ((*p, 256, 256, 128, 256, 256, 256, 2, None, None, 0, stream), 1),
    }
    for what, (arguments, expected) in cases.items():
        assert function(*arguments, error, 256) == expected and error.value, what
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_supports_agrees_with_the_kernel():
    request = functools.partial(kernels.request, CELL)
    harness.check_supports(
        CELL,
        gemm_tn,
        [
            request({"m": 256, "n": 256, "k": 64}),
            request({"m": 512, "n": 768, "k": 1088}),
            request({"m": 255, "n": 256, "k": 64}),  # m is not a multiple of 256
            request({"m": 256, "n": 248, "k": 64}),  # n is not a multiple of 256
            request({"m": 256, "n": 256, "k": 72}),  # k is not a multiple of 64
            request({"m": 256, "n": 256, "k": 64}, contiguous=False),
            request({"m": 256, "n": 256, "k": 64}, precision="fp16"),
        ],
    )
    for other in (
        {"layout": "NT"},
        {"form": {"write": "add"}},
        {"form": {"out": "fp32"}},
        {"precision": "fp32"},
    ):  # what the manifest does not declare
        assert not kernels.accepts(CELL, request({"m": 256, "n": 256, "k": 64}, **other)), other
