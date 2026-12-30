###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/bf16_variable_k_persistent_triton against the harness (fp64 reference).

    python -m primus_turbo.kernels test grouped_gemm/gfx1250/bf16_variable_k_persistent_triton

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
from primus_turbo.dispatch.grouped_gemm.contracts import grouped_gemm_variable_k as harness  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_persistent_triton.src.entry import (
    run,  # noqa: E402
)
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_persistent_triton.src.supports import (  # noqa: E402
    ADD_N_MULTIPLE,
    MAX_FIELD,
)

CELL = kernels.by_id("grouped_gemm/gfx1250/bf16_variable_k_persistent_triton")
FIELDS = ("g", "m", "n", "k")
FORMS = [
    {"write": write, "out": out, "cap_cu": cap_cu}
    for write in ("overwrite", "add")
    for out in ("same", "fp32")
    for cap_cu in (False, True)
][1:]

EDGES = [
    # every field at 1, and dimensions that are not multiples of the tiles (256 x 256, K steps of 32 / 64) nor of
    # the 16-byte vectors
    (1, 1, 1, 1),
    (3, 5, 7, 3),
    (2, 100, 300, 100),
    (4, 257, 255, 63),
    (4, 255, 257, 65),
    (3, 1000, 513, 1000),
    (16, 512, 4096, 31),
    (2, 64, 64, 2),
    # group lengths below, at and above one K step
    (4, 512, 512, 128),
    (4, 512, 512, 256),
    (4, 512, 512, 384),
    # a grid of more than one round of tiles, where gfx942 may choose its smaller tile on the GPU
    (32, 2048, 1024, 65536),
    (64, 1024, 1024, 4096),
]
# the upper end of each field, the others small; and m * n at the 32-bit bound
BOUNDS = [
    (1024, 64, 64, 8192),
    (2, 65536, 64, 256),
    (2, 64, 65536, 256),
    (2, 64, 64, 4194304),
    (1, 32768, 65535, 32),
    # a and b with more than 2^31 elements: the rows of a group start past 2^31 elements of a
    (2, 65536, 64, 40000),
]


def _name(shape):
    return "x".join(map(str, shape))


def _form_id(form):
    return "-".join(f"{k}={v}" for k, v in form.items())


ENTRY = kernels.entry(CELL)


@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED, ids=_name)
def test_matches_the_reference(shape, precision):
    result = harness.check(ENTRY, dict(zip(FIELDS, shape)), "TN", precision)
    assert result["status"] == "pass", result


def _check_or_refused(shape, precision, form):
    """The harness's verdict where the Cell takes the call; where its supports refuses it, the entry must refuse it
    too, writing nothing."""
    shape = dict(zip(FIELDS, shape))
    if kernels.accepts(CELL, kernels.request(CELL, shape, "TN", precision, form=form)):
        result = harness.check(ENTRY, shape, "TN", precision, form=form)
        assert result["status"] == "pass", result
        return
    a, b, offs, lens = harness.inputs(shape, "TN", precision)
    g, m, n = shape["g"], shape["m"], shape["n"]
    dtype = torch.float32 if form.get("out") == "fp32" else a.dtype
    out = torch.zeros((g, m, n), dtype=dtype, device=a.device)
    with pytest.raises(ValueError):
        ENTRY(a, b, offs, lens, out, **harness.arguments(form))
    assert not out.any()


@pytest.mark.parametrize("form", FORMS, ids=_form_id)
@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_forms(shape, precision, form):
    _check_or_refused(shape, precision, form)


@pytest.mark.parametrize(
    "form", [{}, {"write": "add"}, {"out": "fp32"}, {"write": "add", "out": "fp32"}], ids=_form_id
)
@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("shape", EDGES, ids=_name)
def test_edges(shape, precision, form):
    _check_or_refused(shape, precision, form)


@pytest.mark.parametrize("n", [16, 48, 80, 112, 1008, 4112])
def test_add_where_n_is_a_multiple_of_16(n):
    _check_or_refused((3, 300, n, 1000), "bf16", {"write": "add"})
    _check_or_refused((3, 300, n, 1000), "fp16", {"write": "add", "out": "fp32"})


def test_add_refused_where_the_kernel_cannot_launch():
    """With ADD_N_MULTIPLE, write="add" on n not a multiple of it is refused (Triton could not launch it)."""
    if not ADD_N_MULTIPLE:
        pytest.skip("this architecture adds into out of any n")
    for n in (1, 8, 24, 100, 776, 1000):
        shape = {"g": 3, "m": 300, "n": n, "k": 1000}
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, "TN", form={"write": "add"})), n
        assert kernels.accepts(CELL, kernels.request(CELL, shape, "TN")), n


@pytest.mark.parametrize("shape", BOUNDS, ids=_name)
def test_bounds(shape):
    assert kernels.accepts(CELL, kernels.request(CELL, dict(zip(FIELDS, shape)), "TN"))
    result = harness.check(ENTRY, dict(zip(FIELDS, shape)), "TN", "bf16")
    assert result["status"] == "pass", result
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "view", ["a_expanded_rows", "a_expanded_11", "b_expanded_cols", "a_transposed", "b_misaligned"]
)
def test_operands_that_are_views(view):
    """Operands with zero strides (expanded), transposed storage or a base that is not 16-byte aligned."""
    shape = dict(zip(FIELDS, (4, 200, 120, 600)))
    a, b, offs, lens = harness.inputs(shape, "TN", "bf16")
    if view == "a_expanded_rows":
        a = a[:1].expand(a.shape)
    elif view == "a_expanded_11":
        a = a[:1, :1].expand(a.shape)
    elif view == "b_expanded_cols":
        b = b[:, :1].expand(b.shape)
    elif view == "a_transposed":
        a = a.T.contiguous().T
    else:
        flat = b.new_empty(b.numel() + 1)
        flat[1:] = b.flatten()
        b = flat[1:].view(b.shape)  # contiguous, two bytes past an aligned start
        assert b.is_contiguous() and b.data_ptr() % 16
    refs = harness.reference(a, b, offs, lens)
    out = torch.full((4, 200, 120), float("nan"), dtype=a.dtype, device=a.device)
    run(a, b, offs, lens, out)
    torch.cuda.synchronize()
    checks, metrics = _groups.compare(list(zip(out, refs)), _groups.TOLERANCE["bf16"])
    assert all(checks.values()), (checks, metrics)


def test_refuses_what_it_cannot_compute():
    shape = dict(zip(FIELDS, (4, 200, 120, 600)))
    a, b, offs, lens = harness.inputs(shape, "TN", "bf16")
    out = torch.zeros((4, 200, 120), dtype=a.dtype, device=a.device)
    bad = [
        dict(a=a.half()),
        dict(b=b.half()),
        dict(out=out.half()),
        dict(a=a[None]),
        dict(b=b[:-1]),
        dict(out=out[:, :-1]),
        dict(out=out[:-1]),
        dict(group_offs=offs.int()),
        dict(group_lens=lens[:-1]),
        dict(out=torch.zeros((4, 120, 200), dtype=a.dtype, device=a.device).transpose(1, 2)),
        dict(write="accumulate"),
        dict(cap_cu=-1),
        dict(b=b.cpu()),
    ]
    for change in bad:
        call = {
            **dict(a=a, b=b, group_offs=offs, group_lens=lens, out=out, write="overwrite", cap_cu=0),
            **change,
        }
        with pytest.raises(ValueError):
            run(*[call.pop(x) for x in ("a", "b", "group_offs", "group_lens", "out")], **call)
        assert not out.any(), change


def test_refuses_past_its_bounds():
    for field in FIELDS:
        shape = {"g": 2, "m": 64, "n": 64, "k": 64, field: MAX_FIELD[field] + 1}
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, "TN")), field
    assert not kernels.accepts(CELL, kernels.request(CELL, {"g": 1, "m": 32768, "n": 65536, "k": 32}, "TN"))
    assert not kernels.accepts(
        CELL, kernels.request(CELL, {"g": 2, "m": 64, "n": 64, "k": 64}, "TN", form={"trans_c": True})
    )
