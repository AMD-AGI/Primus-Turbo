###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/fp8_tensorwise_grouped_m_persistent_triton against the harness (fp64 reference).

    python -m primus_turbo.kernels test grouped_gemm/gfx1250/fp8_tensorwise_grouped_m_persistent_triton

Needs one gfx1250 GPU, torch and triton; skipped with the reason otherwise.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (12, 5):
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.dispatch.grouped_gemm.contracts import _quantized  # noqa: E402
from primus_turbo.dispatch.grouped_gemm.contracts import grouped_gemm_fp8_tensorwise as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.fp8_tensorwise_grouped_m_persistent_triton.src.entry import (
    run,  # noqa: E402
)
from primus_turbo.kernels.grouped_gemm.gfx1250.fp8_tensorwise_grouped_m_persistent_triton.src.supports import (  # noqa: E402
    MAX_FIELD,
    NN_N_MULTIPLE,
    PRECISIONS,
)

CELL = kernels.by_id("grouped_gemm/gfx1250/fp8_tensorwise_grouped_m_persistent_triton")
LAYOUTS = ("NT", "NN")
FIELDS = ("g", "m", "n", "k")

EDGES = [
    # every field at 1, and dimensions that are not multiples of the tiles (256 x 256, K steps of 64 / 128) nor of
    # the 16-byte vectors
    (1, 1, 1, 256),
    (3, 7, 5, 256),
    (2, 300, 100, 272),
    (4, 255, 257, 384),
    (4, 257, 255, 400),
    (3, 513, 1000, 1008),
    (16, 4096, 512, 256),
    # K at and above two K steps (64 / 128), which the K loop peels
    (4, 512, 512, 256),
    (4, 512, 512, 272),
    (4, 512, 512, 320),
    (4, 512, 512, 512),
    # many groups, most of them short
    (128, 2048, 256, 256),
]
# the upper end of each field, the others small; and m * k at the 32-bit bound
BOUNDS = [
    (1024, 4096, 128, 256),
    (2, 4194304, 64, 256),
    (2, 256, 65536, 256),
    (2, 256, 64, 65536),
    (1, 262144, 16, 8176),
    # n * k (one group's b) just below 2^31
    (1, 256, 65536, 32752),
]


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    return kernels.entry(CELL, layout)


def _nn(layout, shape):
    """NN takes n a multiple of NN_N_MULTIPLE (test_refuses_nn_with_n_not_a_multiple)."""
    g, m, n, k = shape
    if layout == "NN" and NN_N_MULTIPLE:
        n = -(-n // NN_N_MULTIPLE) * NN_N_MULTIPLE
    return dict(zip(FIELDS, (g, m, n, k)))


def _check_or_refused(shape, layout, precision, form=None):
    """The harness's verdict where the Cell takes the call; where its supports refuses it, the entry must refuse it
    too, writing nothing."""
    shape = dict(zip(FIELDS, shape))
    if kernels.accepts(CELL, kernels.request(CELL, shape, layout, precision, form=form)):
        result = harness.check(_entry(layout), shape, layout, precision, form=form)
        assert result["status"] == "pass", result
        return
    a, sa, b, sb, offs = harness.inputs(shape, layout, precision)
    dtype = torch.float16 if (form or {}).get("out") == "fp16" else torch.bfloat16
    out = torch.zeros((shape["m"], shape["n"]), dtype=dtype, device=a.device)
    with pytest.raises(ValueError):
        run(a, sa, b, sb, offs, out, layout=layout)
    assert not out.any()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED, ids=_name)
def test_matches_the_reference(shape, precision, layout):
    _check_or_refused(shape, layout, precision)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_fp16_out(shape, precision, layout):
    _check_or_refused(shape, layout, precision, {"out": "fp16"})


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", EDGES, ids=_name)
def test_edges(shape, precision, layout):
    result = harness.check(_entry(layout), _nn(layout, shape), layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", BOUNDS, ids=_name)
def test_bounds(shape, layout):
    assert kernels.accepts(CELL, kernels.request(CELL, dict(zip(FIELDS, shape)), layout))
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, PRECISIONS[0])
    assert result["status"] == "pass", result
    torch.cuda.empty_cache()


@pytest.mark.parametrize("k", [1, 31, 64, 128, 255, 260, 1000])
def test_refuses_k_below_256_or_not_a_multiple_of_16(k):
    """Small or unaligned k hang the GPU or give garbage: refused by the shapes or supports and by the entry, before
    anything is launched."""
    shape = {"g": 3, "m": 300, "n": 64, "k": k}
    for layout in LAYOUTS:
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, layout))
        a, sa, b, sb, offs = harness.inputs(shape, layout)
        out = torch.zeros((300, 64), dtype=torch.bfloat16, device=a.device)
        with pytest.raises(ValueError):
            run(a, sa, b, sb, offs, out, layout=layout)
        assert not out.any()


def test_refuses_nn_with_n_not_a_multiple():
    """The vectorized loads of b in NN read past a row where the last tile wraps around inside a vector: main's
    kernel writes wrong first columns there. Refused by supports and by the entry."""
    if not NN_N_MULTIPLE:
        pytest.skip("NN takes every n on this architecture")
    for n in (1, 5, 100, 255, 257, 1000):
        shape = {"g": 3, "m": 300, "n": n, "k": 256}
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, "NN")), n
        assert kernels.accepts(CELL, kernels.request(CELL, shape, "NT")), n
        a, sa, b, sb, offs = harness.inputs(shape, "NN")
        out = torch.zeros((300, n), dtype=torch.bfloat16, device=a.device)
        with pytest.raises(ValueError):
            run(a, sa, b, sb, offs, out, layout="NN")
        assert not out.any()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "view",
    [
        "a_expanded_rows",
        "a_expanded_11",
        "b_expanded_groups",
        "b_expanded_111",
        "a_transposed",
        "a_misaligned",
    ],
)
def test_operands_that_are_views(view, layout):
    """Operands with zero strides (expanded), transposed storage or a base that is not 16-byte aligned."""
    shape = dict(zip(FIELDS, (4, 600, 512, 256)))
    a, sa, b, sb, offs = harness.inputs(shape, layout, PRECISIONS[0])
    if view == "a_expanded_rows":
        a = a[:1].expand(a.shape)
    elif view == "a_expanded_11":
        a = a[:1, :1].expand(a.shape)
    elif view == "b_expanded_groups":
        b = b[:1].expand(b.shape)
    elif view == "b_expanded_111":
        b = b[:1, :1, :1].expand(b.shape)
    elif view == "a_transposed":
        a = a.T.contiguous().T
    else:
        flat = a.new_empty(a.numel() + 1)
        flat[1:] = a.flatten()
        a = flat[1:].view(a.shape)  # contiguous, one byte past an aligned start
        assert a.is_contiguous() and a.data_ptr() % 16
    refs = _quantized.grouped_m_reference(a, sa, b, sb, offs, layout)
    out = torch.full((600, 512), float("nan"), dtype=torch.bfloat16, device=a.device)
    run(a, sa, b, sb, offs, out, layout=layout)
    torch.cuda.synchronize()
    offs_ = offs.tolist()
    pairs = [(out[lo:hi], ref) for lo, hi, ref in zip(offs_, offs_[1:], refs)]
    from primus_turbo.dispatch.grouped_gemm.contracts import _groups

    checks, metrics = _groups.compare(pairs, _quantized.TOLERANCE["bf16"])
    assert all(checks.values()), (checks, metrics)


def test_refuses_what_it_cannot_compute():
    shape = dict(zip(FIELDS, (4, 600, 512, 256)))
    a, sa, b, sb, offs = harness.inputs(shape, "NT", PRECISIONS[0])
    out = torch.zeros((600, 512), dtype=torch.bfloat16, device=a.device)
    other = torch.float8_e4m3fn if a.dtype == torch.float8_e4m3fnuz else torch.float8_e4m3fnuz
    bad = [
        dict(layout="TN"),
        dict(a=a.view(torch.uint8)),
        dict(b=b.view(other)),
        dict(out=out.float()),
        dict(a=a[None]),
        dict(b=b[:, :-1]),
        dict(out=out[:, :-1]),
        dict(a_scale_inv=sa.double()),
        dict(b_scale_inv=torch.cat([sb.reshape(-1), sb.reshape(-1)])),
        dict(group_offs=offs.int()),
        dict(group_offs=offs[:-1]),
        dict(out=torch.zeros((512, 600), dtype=torch.bfloat16, device=a.device).T),
        dict(a=a.cpu()),
    ]
    for change in bad:
        call = {
            **dict(a=a, a_scale_inv=sa, b=b, b_scale_inv=sb, group_offs=offs, out=out, layout="NT"),
            **change,
        }
        with pytest.raises(ValueError):
            run(*[call.pop(x) for x in ("a", "a_scale_inv", "b", "b_scale_inv", "group_offs", "out")], **call)
        assert not out.any(), change


def test_refuses_past_its_bounds():
    for field in FIELDS:
        shape = {"g": 2, "m": 64, "n": 64, "k": 256, field: MAX_FIELD[field] + 1}
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, "NT")), field
    assert not kernels.accepts(CELL, kernels.request(CELL, {"g": 1, "m": 262144, "n": 16, "k": 8192}, "NT"))
    assert not kernels.accepts(CELL, kernels.request(CELL, {"g": 1, "m": 64, "n": 65536, "k": 32768}, "NT"))
    cap = {"cap_cu": True}
    assert not kernels.accepts(
        CELL, kernels.request(CELL, {"g": 2, "m": 64, "n": 64, "k": 256}, "NT", form=cap)
    )
