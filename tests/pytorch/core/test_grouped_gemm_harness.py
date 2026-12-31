###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``pytorch/ops/grouped_gemm/contracts/``: each contract accepts a correct kernel and fails each kind of wrong one.
Needs one GPU of any architecture; the kernels here are torch expressions, not Cells."""

import functools
import itertools

import pytest
import torch

from primus_turbo.common.operand_format import mx as fmt
from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups
from primus_turbo.pytorch.ops.grouped_gemm.contracts import grouped_gemm as gm
from primus_turbo.pytorch.ops.grouped_gemm.contracts import grouped_gemm_mxfp8 as mx
from primus_turbo.pytorch.ops.grouped_gemm.contracts import (
    grouped_gemm_mxfp8_variable_k as mxvk,
)
from primus_turbo.pytorch.ops.grouped_gemm.contracts import grouped_gemm_variable_k as vk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SHAPE = {"g": 5, "m": 700, "n": 96, "k": 1280}
VK_SHAPE = {"g": 5, "m": 96, "n": 160, "k": 1280}


def _rows(out, offs, products):
    offs = offs.tolist()
    for lo, hi, p in zip(offs, offs[1:], products):
        out[lo:hi] = p.to(out.dtype)


def _slices(out, products, add=False):
    for i, p in enumerate(products):
        out[i] = (p + out[i].double() if add else p).to(out.dtype)


def _gm(layout="NT"):
    return lambda a, b, offs, out, cap_cu=0: _rows(out, offs, gm.reference(a, b, offs, layout))


def _row_major(a, sa, b, sb, operand_format):
    """The operands of an MXFP8 harness as ``common/operand_format/mx.py`` reads them back."""
    if operand_format == fmt.B_K_BLOCKED:
        return a, sa, fmt.unpack_k_blocked(b), sb
    if operand_format != fmt.BLOCK16:
        return a, sa, b, sb
    codes = [fmt.unpack_codes(x.reshape(-1, x.shape[-1])).view(x.shape) for x in (a, b)]
    scales = [
        fmt.unpack_scales(s.reshape(-1, *s.shape[-3:]), x[..., 0].numel()).view(*x.shape[:-1], -1)
        for x, s in ((a, sa), (b, sb))
    ]
    return codes[0], scales[0], codes[1], scales[1]


def _mx(a, sa, b, sb, offs, offs_out, out, operand_format="row_major", cap_cu=0):
    _rows(out, offs_out, mx.reference(*_row_major(a, sa, b, sb, operand_format), offs, offs_out))


def _vk(*args, write="overwrite", trans_c=False, cap_cu=0):
    products = vk.reference(*args[:-1])
    _slices(args[-1], [p.T for p in products] if trans_c else products, add=write == "add")


def _mxvk(a, sa, b, sb, offs, out, operand_format="row_major", write="overwrite"):
    products = mxvk.reference(*_row_major(a, sa, b, sb, operand_format), offs)
    _slices(out, products, add=write == "add")


@pytest.mark.parametrize("g", [1, 2, 7, 64])
@pytest.mark.parametrize("name", _groups.SPLITS)
def test_splits(name, g):
    for total in (1, 5, 1000, 4096):
        lens = _groups.split(name, total, g)
        assert len(lens) == g and sum(lens) == total and min(lens) >= 0
        assert lens == _groups.split(name, total, g)
    if g > 1 and name in ("empty", "single"):
        assert 0 in lens


@pytest.mark.parametrize("layout", gm.LAYOUTS)
@pytest.mark.parametrize("precision", gm.PRECISIONS)
def test_grouped_m_accepts_a_correct_kernel(layout, precision):
    for values in itertools.product(*gm.TAKES.values()):
        result = gm.check(_gm(layout), SHAPE, layout, precision, form=dict(zip(gm.TAKES, values)))
        assert result["status"] == "pass" and result["observations"]["bitwise_repeatable"], (values, result)


def test_the_entry_of_a_grouped_m_cell_is_told_the_form():
    """Nothing for the default one, so a baseline that knows no forms is called as before."""
    assert gm.arguments() == gm.arguments({"cap_cu": False}) == {}
    assert gm.arguments({"cap_cu": True}) == {"cap_cu": gm.CAP_CU}
    for unknown in ({"write": "add"}, {"cap_cu": 8}):
        with pytest.raises(ValueError, match="no form"):
            gm.arguments(unknown)


@pytest.mark.parametrize("precision", vk.PRECISIONS)
def test_variable_k_accepts_a_correct_kernel(precision):
    for values in itertools.product(*vk.TAKES.values()):
        result = vk.check(_vk, VK_SHAPE, precision=precision, form=dict(zip(vk.TAKES, values)))
        assert result["status"] == "pass", (values, result)


def test_the_entry_of_a_variable_k_cell_is_told_the_form():
    """Nothing for the default one, so a baseline that knows no forms is called as before; the dtype of ``out`` is
    the tensor's to say."""
    assert vk.arguments() == vk.arguments({"out": "fp32"}) == {}
    assert vk.arguments({"write": "add", "trans_c": True, "cap_cu": True}) == {
        "write": "add",
        "trans_c": True,
        "cap_cu": vk.CAP_CU,
    }
    for unknown in ({"alpha": 2}, {"write": "subtract"}):
        with pytest.raises(ValueError, match="no form"):
            vk.arguments(unknown)


@pytest.mark.parametrize("precision", mx.PRECISIONS)
def test_mxfp8_accepts_a_correct_kernel(precision):
    """In every form for one precision, in the default one for the others."""
    for harness, fn, shape in ((mx, _mx, SHAPE), (mxvk, _mxvk, VK_SHAPE)):
        every = itertools.product(*harness.TAKES.values()) if precision == "mxfp8_e4m3" else [()]
        for values in every:
            form = dict(zip(harness.TAKES, values))
            result = harness.check(fn, shape, precision=precision, form=form)
            assert result["status"] == "pass" and result["observations"]["bitwise_repeatable"], (form, result)


def test_an_fp32_out_of_mxfp8_variable_k_is_not_rounded_to_bf16():
    def through_bf16(a, sa, b, sb, offs, out):
        _slices(out, [p.to(torch.bfloat16) for p in mxvk.reference(a, sa, b, sb, offs)])

    result = mxvk.check(through_bf16, VK_SHAPE, form={"out": "fp32"})
    assert result["status"] == "fail" and not result["checks"]["elementwise_bound"], result


def test_mxfp8_operands_are_stored_as_their_format_defines():
    for harness, shape in ((mx, SHAPE), (mxvk, VK_SHAPE)):
        operands = harness.inputs(shape, split="ragged")
        for operand_format in harness.TAKES["operand_format"]:
            stored = harness.stored(operands, operand_format)
            back = _row_major(*stored[:4], operand_format)
            assert all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(back, operands))
            assert all(x is y for x, y in zip(stored[4:], operands[4:]))
        blocked = harness.stored(operands, fmt.BLOCK16, slack=0)
        assert blocked[0].untyped_storage().nbytes() == -(-blocked[0].shape[0] // 16) * 16 * shape["k"]


def test_the_entry_of_an_mxfp8_cell_is_told_the_form():
    """Nothing for the default one, so a baseline that knows no forms is called as before; the dtype of ``out`` is
    the tensor's to say."""
    assert mx.arguments() == mx.arguments({"out": "fp16", "cap_cu": False}) == {}
    assert mx.arguments({"operand_format": "b_k_blocked", "cap_cu": True}) == {
        "operand_format": "b_k_blocked",
        "cap_cu": mx.CAP_CU,
    }
    assert mxvk.arguments() == mxvk.arguments({"out": "fp32"}) == {}
    assert mxvk.arguments({"operand_format": "block16", "write": "add"}) == {
        "operand_format": "block16",
        "write": "add",
    }
    for harness, unknown in (
        (mx, {"write": "add"}),
        (mx, {"cap_cu": 8}),
        (mxvk, {"operand_format": "b_k_blocked"}),
    ):
        with pytest.raises(ValueError, match="no form"):
            harness.arguments(unknown)


def _after(correct, change):
    """``correct``, then ``change(args, out)``."""

    def fn(*args, **form):
        correct(*args, **form)
        change(args, args[-1])

    return fn


def _poke(offset):
    def change(args, out):
        at = out.storage_offset() + (out.numel() if offset > 0 else -1)
        out.as_strided((1,), (1,), at).zero_()

    return change


def _one_element(args, out):
    out.view(-1)[3] += 1e4


def _unwritten(args, out):
    out.view(-1)[7] = float("nan")


COMMON = {
    "scaled": (lambda args, out: out.mul_(1.03), "elementwise_bound"),
    "one_element": (_one_element, "elementwise_bound"),
    "unwritten": (_unwritten, "all_finite"),
    "past_the_end": (_poke(1), "guard_intact"),
    "before_the_start": (_poke(-1), "guard_intact"),
}
HARNESSES = {
    "grouped_m": (gm.check, _gm(), SHAPE),
    "grouped_m_capped": (functools.partial(gm.check, form={"cap_cu": True}), _gm(), SHAPE),
    "variable_k": (vk.check, _vk, VK_SHAPE),
    "variable_k_add": (functools.partial(vk.check, form={"write": "add"}), _vk, VK_SHAPE),
    "variable_k_transposed": (functools.partial(vk.check, form={"trans_c": True}), _vk, VK_SHAPE),
    "mxfp8": (mx.check, _mx, SHAPE),
    "mxfp8_block16": (functools.partial(mx.check, form={"operand_format": "block16"}), _mx, SHAPE),
    "mxfp8_b_k_blocked": (functools.partial(mx.check, form={"operand_format": "b_k_blocked"}), _mx, SHAPE),
    "mxfp8_variable_k": (mxvk.check, _mxvk, VK_SHAPE),
    "mxfp8_variable_k_add": (functools.partial(mxvk.check, form={"write": "add"}), _mxvk, VK_SHAPE),
    "mxfp8_variable_k_block16": (
        functools.partial(mxvk.check, form={"operand_format": "block16"}),
        _mxvk,
        VK_SHAPE,
    ),
}


@pytest.mark.parametrize("wrong", COMMON)
@pytest.mark.parametrize("name", HARNESSES)
def test_a_wrong_kernel_fails(name, wrong):
    check, correct, shape = HARNESSES[name]
    change, failed = COMMON[wrong]
    result = check(_after(correct, change), shape)
    assert result["status"] == "fail" and result["checks"][failed] is False and result["failed"], result


def _equal_offsets(offs):
    g = offs.numel() - 1
    return _groups.offsets(_groups.split("balanced", int(offs[-1]), g), offs.device)


def _ignoring_the_form(correct):
    """A kernel that takes the arguments of a form and does not act on them."""
    return lambda *args, **form: correct(*args)


def _codes_as_row_major(correct):
    """A kernel that unpacks the scales of ``block16`` and reads its codes as if they were row-major."""

    def fn(a, sa, b, sb, *rest, **form):
        _, sa, _, sb = _row_major(a, sa, b, sb, fmt.BLOCK16)
        correct(a, sa, b, sb, *rest)

    return fn


def _failed(check, fn, shape):
    result = check(fn, shape)
    assert result["status"] == "fail", result
    return set(result["failed"])


def test_what_only_a_grouped_kernel_gets_wrong():
    """Each defect is right for some splits: the harness must run the others."""

    def equal_groups(a, b, offs, out):
        _gm()(a, b, _equal_offsets(offs), out)

    failed = _failed(gm.check, equal_groups, SHAPE)
    assert "balanced" not in failed and {"ragged", "skewed", "empty", "single"} <= failed

    def stale_empty(*args):  # a group without rows is skipped instead of cleared
        for i, p in enumerate(vk.reference(*args[:-1])):
            if args[3][i]:
                args[-1][i] = p.to(args[-1].dtype)

    failed = _failed(vk.check, stale_empty, VK_SHAPE)
    assert "balanced" not in failed and {"empty", "single"} <= failed

    def reads_padding(a, b, offs, lens, out):
        _vk(a, b, offs, offs[1:] - offs[:-1], out)

    assert _failed(vk.check, reads_padding, VK_SHAPE) == {"padded"}

    def reads_the_last_columns(a, sa, b, sb, offs, out):
        offs = offs.clone()
        offs[-1] = a.shape[1]
        _mxvk(a, sa, b, sb, offs, out)

    assert _failed(mxvk.check, reads_the_last_columns, VK_SHAPE) == {"unfilled"}

    def tight_reads(a, sa, b, sb, offs, offs_out, out):  # ignores the padding of a
        _mx(a, sa, b, sb, offs_out, offs_out, out)

    assert "ragged" in _failed(mx.check, tight_reads, SHAPE)

    def needs_the_slack(correct):  # right only where the quantizer's storage follows the codes
        def fn(a, sa, b, sb, *rest, **form):
            correct(a, sa, b, sb, *rest, **form)
            end = a.storage_offset() + (a.shape[0] + 15) // 16 * 16 * a.shape[1]
            if a.untyped_storage().nbytes() < end + 2048:
                rest[-1].mul_(1.03)

        return fn

    for harness, correct, shape in ((mx, _mx, SHAPE), (mxvk, _mxvk, VK_SHAPE)):
        block16 = functools.partial(harness.check, form={"operand_format": "block16"})
        assert _failed(block16, needs_the_slack(correct), shape) == {"no_slack"}
        assert _failed(block16, _codes_as_row_major(correct), shape) >= set(_groups.SPLITS)
    assert _failed(
        functools.partial(mx.check, form={"operand_format": "b_k_blocked"}), _ignoring_the_form(_mx), SHAPE
    )
    assert _failed(functools.partial(mxvk.check, form={"write": "add"}), _ignoring_the_form(_mxvk), VK_SHAPE)
    assert _failed(mxvk.check, functools.partial(_mxvk, write="add"), VK_SHAPE)  # adds to what was there
    square = {**VK_SHAPE, "n": VK_SHAPE["m"]}
    for form in (
        {"write": "add"},
        {"trans_c": True},
    ):  # a kernel that takes the argument and does not act on it
        assert _failed(functools.partial(vk.check, form=form), lambda *args, **form: _vk(*args), square)
    assert _failed(vk.check, functools.partial(_vk, write="add"), VK_SHAPE)  # adds to what was there


@pytest.mark.parametrize("value", (float("nan"), float("inf")))
def test_a_reference_that_is_not_finite_is_no_pass(value):
    """Every comparison with NaN is false, so any output would be within the bounds."""
    out = torch.ones((4, 8), dtype=torch.bfloat16, device="cuda")
    ref = torch.ones((4, 8), dtype=torch.float64, device="cuda")
    ref[2, 3] = value
    with pytest.raises(RuntimeError, match="reference"):
        _groups.compare([(out, ref)], _groups.TOLERANCE["bf16"])


def test_parts_do_not_change_the_verdict(monkeypatch):
    """A reference formed and compared in parts of a few rows, as for a group of 2^31 elements."""
    a, b = (torch.randn(s, dtype=torch.float64, device="cuda") for s in ((101, 16), (16, 24)))
    whole = a @ b
    out = whole.to(torch.bfloat16)
    wrong = out.clone()
    wrong[-1, -1] += 1  # in the last part, which is a short one
    tolerance = _groups.TOLERANCE["bf16"]
    before = [_groups.compare([(x, whole)], tolerance)[0] for x in (out, wrong)]
    monkeypatch.setattr(_groups, "PART_ELEMENTS", 24 * 7)
    assert len(_groups._parts(101, 24)) == 15
    assert torch.allclose(_groups.product(a, b), whole, rtol=1e-12, atol=1e-12)
    assert _groups.product(a[:0], b).shape == (0, 24)
    after = [_groups.compare([(x, whole)], tolerance)[0] for x in (out, wrong)]
    assert after == before
    assert all(after[0].values()) and not after[1]["elementwise_bound"]


def test_requests_the_harness_does_not_define():
    with pytest.raises(ValueError):
        gm.inputs(SHAPE, "TN")
    with pytest.raises(ValueError):
        vk.inputs(VK_SHAPE, precision="fp32")
    with pytest.raises(ValueError):
        mx.inputs({**SHAPE, "k": 100})
    for harness, shape, n in (
        (mx, SHAPE, 48),
        (mxvk, VK_SHAPE, 40),
    ):  # n of no whole block of the packed scales
        with pytest.raises(ValueError):
            harness.check(_mx, {**shape, "n": n}, form={"operand_format": "block16"})
    with pytest.raises(ValueError):
        gm.inputs({"m": 1, "n": 1, "k": 1})


def test_bench_times_every_kernel():
    kernels = {
        gm: (lambda a, b, offs, out: out.zero_(), SHAPE),
        vk: (lambda *args: args[-1].zero_(), VK_SHAPE),
        mx: (lambda *args, **form: args[-1].zero_(), SHAPE),
        mxvk: (lambda *args, **form: args[-1].zero_(), VK_SHAPE),
    }
    for harness, (fn, shape) in kernels.items():
        form = {"operand_format": "block16"} if harness in (mx, mxvk) else None
        stats = harness.bench({"x": fn, "y": fn}, shape, form=form)
        assert sorted(stats) == ["x", "y"]
        assert all(
            len(s["samples_ns"]) == harness.PROTOCOL["rounds"] and s["median_ns"] > 0 for s in stats.values()
        )
