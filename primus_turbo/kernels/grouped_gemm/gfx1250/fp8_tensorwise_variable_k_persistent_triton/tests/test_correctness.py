###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx1250/fp8_tensorwise_variable_k_persistent_triton against the harness (fp64 reference).

    python -m primus_turbo.kernels test grouped_gemm/gfx1250/fp8_tensorwise_variable_k_persistent_triton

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
from primus_turbo.dispatch.grouped_gemm.contracts import _groups, _quantized  # noqa: E402
from primus_turbo.dispatch.grouped_gemm.contracts import (
    grouped_gemm_fp8_tensorwise_variable_k as harness,  # noqa: E402
)
from primus_turbo.kernels.grouped_gemm.gfx1250.fp8_tensorwise_variable_k_persistent_triton.src.entry import (
    run,
)  # noqa: E402
from primus_turbo.kernels.grouped_gemm.gfx1250.fp8_tensorwise_variable_k_persistent_triton.src.supports import (  # noqa: E402
    ADD_N_MULTIPLE,
    MAX_FIELD,
    PRECISIONS,
)

CELL = kernels.by_id("grouped_gemm/gfx1250/fp8_tensorwise_variable_k_persistent_triton")
FIELDS = ("g", "m", "n", "k")
FORMS = [{"write": write, "out": out} for write in ("overwrite", "add") for out in ("bf16", "fp16", "fp32")][
    1:
]

EDGES = [
    # every field at 1, and dimensions that are not multiples of the tiles (256 x 256, K steps of 64 / 128) nor of
    # the 16-byte vectors
    (1, 1, 1, 1),
    (3, 5, 7, 3),
    (2, 100, 300, 100),
    (4, 257, 255, 127),
    (4, 255, 257, 129),
    (3, 1000, 513, 1000),
    (16, 512, 4096, 31),
    # group lengths below, at and above one K step
    (4, 512, 512, 256),
    (4, 512, 512, 512),
    (4, 512, 512, 768),
    # a grid of more than one round of tiles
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


@pytest.mark.parametrize("precision", PRECISIONS)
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
    a, sa, b, sb, offs, lens = harness.inputs(shape, "TN", precision)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[form.get("out", "bf16")]
    out = torch.zeros((shape["g"], shape["m"], shape["n"]), dtype=dtype, device=a.device)
    with pytest.raises(ValueError):
        ENTRY(a, sa, b, sb, offs, lens, out, **harness.arguments(form))
    assert not out.any()


@pytest.mark.parametrize("form", FORMS, ids=_form_id)
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", harness.REQUIRED_FORMS, ids=_name)
def test_forms(shape, precision, form):
    _check_or_refused(shape, precision, form)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", EDGES, ids=_name)
def test_edges(shape, precision):
    result = harness.check(ENTRY, dict(zip(FIELDS, shape)), "TN", precision)
    assert result["status"] == "pass", result


@pytest.mark.parametrize("form", FORMS, ids=_form_id)
@pytest.mark.parametrize("shape", EDGES[:7], ids=_name)
def test_edges_in_every_form(shape, form):
    _check_or_refused(shape, PRECISIONS[0], form)


@pytest.mark.parametrize("n", [16, 48, 1008])
def test_add_where_n_is_a_multiple_of_16(n):
    _check_or_refused((3, 300, n, 1000), PRECISIONS[0], {"write": "add"})
    _check_or_refused((3, 300, n, 1000), PRECISIONS[0], {"write": "add", "out": "fp32"})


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
    result = harness.check(ENTRY, dict(zip(FIELDS, shape)), "TN", PRECISIONS[0])
    assert result["status"] == "pass", result
    torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "view", ["a_expanded_rows", "a_expanded_11", "b_expanded_cols", "a_transposed", "b_misaligned"]
)
def test_operands_that_are_views(view):
    """Operands with zero strides (expanded), transposed storage or a base that is not 16-byte aligned."""
    shape = dict(zip(FIELDS, (4, 256, 128, 600)))
    a, sa, b, sb, offs, lens = harness.inputs(shape, "TN", PRECISIONS[0])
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
        b = flat[1:].view(b.shape)  # contiguous, one byte past an aligned start
        assert b.is_contiguous() and b.data_ptr() % 16
    refs = _quantized.variable_k_reference(a, sa, b, sb, offs, lens)
    out = torch.full((4, 256, 128), float("nan"), dtype=torch.bfloat16, device=a.device)
    run(a, sa, b, sb, offs, lens, out)
    torch.cuda.synchronize()
    checks, metrics = _groups.compare(list(zip(out, refs)), _quantized.TOLERANCE["bf16"])
    assert all(checks.values()), (checks, metrics)


def test_refuses_what_it_cannot_compute():
    shape = dict(zip(FIELDS, (4, 256, 128, 600)))
    a, sa, b, sb, offs, lens = harness.inputs(shape, "TN", PRECISIONS[0])
    out = torch.zeros((4, 256, 128), dtype=torch.bfloat16, device=a.device)
    other = torch.float8_e4m3fn if a.dtype == torch.float8_e4m3fnuz else torch.float8_e4m3fnuz
    bad = [
        dict(a=a.view(torch.uint8)),
        dict(b=b.view(other)),
        dict(out=out.double()),
        dict(a=a[None]),
        dict(b=b[:-1]),
        dict(out=out[:, :-1]),
        dict(a_scale_inv=sa.double()),
        dict(b_scale_inv=sb.repeat(2)),
        dict(group_offs=offs.int()),
        dict(group_lens=lens[:-1]),
        dict(out=torch.zeros((4, 128, 256), dtype=torch.bfloat16, device=a.device).transpose(1, 2)),
        dict(write="accumulate"),
        dict(b=b.cpu()),
    ]
    for change in bad:
        call = {
            **dict(a=a, a_scale_inv=sa, b=b, b_scale_inv=sb, group_offs=offs, group_lens=lens, out=out),
            **change,
        }
        names = ("a", "a_scale_inv", "b", "b_scale_inv", "group_offs", "group_lens", "out")
        with pytest.raises(ValueError):
            run(*[call.pop(x) for x in names], **call)
        assert not out.any(), change


def test_refuses_past_its_bounds():
    for field in FIELDS:
        shape = {"g": 2, "m": 64, "n": 64, "k": 64, field: MAX_FIELD[field] + 1}
        assert not kernels.accepts(CELL, kernels.request(CELL, shape, "TN")), field
    assert not kernels.accepts(CELL, kernels.request(CELL, {"g": 1, "m": 32768, "n": 65536, "k": 32}, "TN"))
    for form in ({"trans_c": True}, {"cap_cu": True}):
        assert not kernels.accepts(
            CELL, kernels.request(CELL, {"g": 2, "m": 64, "n": 64, "k": 64}, "TN", form=form)
        )
