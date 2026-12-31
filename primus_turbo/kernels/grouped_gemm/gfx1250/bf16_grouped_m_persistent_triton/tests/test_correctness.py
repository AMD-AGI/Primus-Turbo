###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/bf16_grouped_m_persistent_triton against the harness (fp64 reference).

    python -m primus_turbo.kernels test grouped_gemm/gfx1250/bf16_grouped_m_persistent_triton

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
from primus_turbo.dispatch.grouped_gemm.contracts import _groups  # noqa: E402
from primus_turbo.dispatch.grouped_gemm.contracts import grouped_gemm as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_grouped_m_persistent_triton.src.entry import (
    run,  # noqa: E402
)
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_grouped_m_persistent_triton.src.supports import (  # noqa: E402
    MAX_FIELD,
    NN_N_MULTIPLE,
)

CELL = kernels.by_id("grouped_gemm/gfx1250/bf16_grouped_m_persistent_triton")
LAYOUTS = ("NT", "NN")
FIELDS = ("g", "m", "n", "k")

EDGES = [
    # every field at 1, and dimensions that are not multiples of the tiles (256 x 256, K steps of 32 / 64) nor of
    # the 16-byte vectors
    (1, 1, 1, 1),
    (3, 7, 5, 3),
    (2, 300, 100, 100),
    (4, 255, 257, 63),
    (4, 257, 255, 65),
    (3, 513, 1000, 1000),
    (2, 64, 64, 2),
    (16, 4096, 512, 31),
    # K below, at and above one tile step, which the K loop peels
    (4, 512, 512, 32),
    (4, 512, 512, 64),
    (4, 512, 512, 96),
    # many groups, most of them short
    (128, 2048, 256, 128),
]
# the upper end of each field, the others small; and m * k at the 32-bit bound
BOUNDS = [
    (1024, 4096, 128, 64),
    (2, 4194304, 64, 64),
    (2, 256, 65536, 64),
    (2, 256, 64, 65536),
    (1, 262144, 16, 8191),
    # n * k (one group's b) just below 2^31: b is 4 GB
    (1, 256, 65536, 32767),
]


def _name(shape):
    return "x".join(map(str, shape))


def _entry(layout):
    return kernels.entry(CELL, layout)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED, ids=_name)
def test_matches_the_reference(shape, precision, layout):
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_cap_cu(shape, layout):
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, "bf16", form={"cap_cu": True})
    assert result["status"] == "pass", result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", EDGES, ids=_name)
def test_edges(shape, precision, layout):
    g, m, n, k = shape
    if layout == "NN":  # NN takes n a multiple of 8 (test_refuses_nn_with_n_not_a_multiple_of_8)
        n = -(-n // NN_N_MULTIPLE) * NN_N_MULTIPLE
    result = harness.check(_entry(layout), dict(zip(FIELDS, (g, m, n, k))), layout, precision)
    assert result["status"] == "pass", result


def test_refuses_nn_with_n_not_a_multiple_of_8():
    """The vectorized loads of b in NN read past a row where the last tile wraps around inside a vector: main's
    kernel writes wrong first columns there. Refused by supports and by the entry."""
    for n in (1, 5, 100, 255, 257, 1001):
        shape = {"g": 3, "m": 300, "n": n, "k": 64}
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, "NN")), n
        assert kernels.accepts(CELL, kernels.request(CELL, shape, "NT")), n
        a, b, offs = harness.inputs(shape, "NN")
        out = torch.zeros((300, n), dtype=a.dtype, device=a.device)
        with pytest.raises(ValueError):
            run(a, b, offs, out, layout="NN")
        assert not out.any()


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("shape", BOUNDS, ids=_name)
def test_bounds(shape, layout):
    assert kernels.accepts(CELL, kernels.request(CELL, dict(zip(FIELDS, shape)), layout))
    result = harness.check(_entry(layout), dict(zip(FIELDS, shape)), layout, "bf16")
    assert result["status"] == "pass", result
    torch.cuda.empty_cache()


def _views(layout, dtype):
    g, m, n, k = 4, 600, 520, 200
    a, b, offs = harness.inputs(
        dict(zip(FIELDS, (g, m, n, k))), layout, "bf16" if dtype == torch.bfloat16 else "fp16"
    )
    return a, b, offs, (m, n)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "view",
    [
        "a_expanded_rows",
        "a_expanded_11",
        "b_expanded_groups",
        "b_expanded_111",
        "a_transposed",
        "b_transposed",
        "a_misaligned",
    ],
)
def test_operands_that_are_views(view, layout):
    """Operands with zero strides (expanded), transposed storage or a base that is not 16-byte aligned."""
    a, b, offs, (m, n) = _views(layout, torch.bfloat16)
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
    elif view == "b_transposed":
        b = b.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        flat = a.new_empty(a.numel() + 1)
        flat[1:] = a.flatten()
        a = flat[1:].view(a.shape)  # contiguous, two bytes past an aligned start
        assert a.is_contiguous() and a.data_ptr() % 16
    refs = harness.reference(a, b, offs, layout)
    out = torch.full((m, n), float("nan"), dtype=a.dtype, device=a.device)
    run(a, b, offs, out, layout=layout)
    torch.cuda.synchronize()
    pairs = [(out[lo:hi], ref) for (lo, hi), ref in zip(zip(offs.tolist(), offs.tolist()[1:]), refs)]
    checks, metrics = _groups.compare(pairs, _groups.TOLERANCE["bf16"])
    assert all(checks.values()), (checks, metrics)


def test_refuses_what_it_cannot_compute():
    a, b, offs, (m, n) = _views("NT", torch.bfloat16)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    bad = [
        dict(layout="TN"),
        dict(a=a.half()),
        dict(b=b.half()),
        dict(out=out.float()),
        dict(a=a[None]),
        dict(b=b[:, :-1]),
        dict(out=out[:, :-1]),
        dict(group_offs=offs.int()),
        dict(group_offs=offs[:-1]),
        dict(out=torch.empty((n, m), dtype=a.dtype, device=a.device).T),
        dict(cap_cu=-1),
        dict(a=a.cpu()),
    ]
    for change in bad:
        call = {**dict(a=a, b=b, group_offs=offs, out=out, layout="NT", cap_cu=0), **change}
        before = out.clone()
        with pytest.raises(ValueError):
            run(call.pop("a"), call.pop("b"), call.pop("group_offs"), call.pop("out"), **call)
        assert torch.equal(out.view(torch.int16), before.view(torch.int16)), change


def test_refuses_past_its_bounds():
    for field in FIELDS:
        shape = {"g": 2, "m": 64, "n": 64, "k": 64, field: MAX_FIELD[field] + 1}
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, "NT")), field
    assert not kernels.accepts(CELL, kernels.request(CELL, {"g": 1, "m": 262144, "n": 16, "k": 8192}, "NT"))
    assert not kernels.accepts(CELL, kernels.request(CELL, {"g": 1, "m": 64, "n": 65536, "k": 32768}, "NN"))
    g, m, n, k = 1, 300000, 8, 8192  # m * k past 2^31: refused before anything is allocated for it
    a = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
    b = torch.empty((g, n, k), dtype=torch.bfloat16, device="cuda")
    offs = torch.tensor([0, m], dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError):
        run(a, b, offs, torch.empty((m, n), dtype=torch.bfloat16, device="cuda"), layout="NT")
