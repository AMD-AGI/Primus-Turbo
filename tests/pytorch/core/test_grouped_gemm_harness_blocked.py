###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The harnesses of ``kernels/grouped_gemm/_harness/`` for MXFP8 operands in 16x16 blocks: each accepts a correct
kernel and fails each kind of wrong one. Needs one GPU of any architecture; the kernels here are torch expressions,
not Cells."""

import pytest
import torch

from primus_turbo.kernels.grouped_gemm._harness import _groups
from primus_turbo.kernels.grouped_gemm._harness import (
    grouped_gemm_mxfp8 as plain,
)
from primus_turbo.kernels.grouped_gemm._harness import (
    grouped_gemm_mxfp8_blocked as mx,
)
from primus_turbo.kernels.grouped_gemm._harness import (
    grouped_gemm_mxfp8_blocked_variable_k as mxvk,
)
from primus_turbo.kernels.grouped_gemm._harness import (
    grouped_gemm_mxfp8_variable_k as plain_vk,
)

pytestmark = [pytest.mark.gfx1250, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

SHAPE = {"g": 5, "m": 700, "n": 96, "k": 1280}
VK_SHAPE = {"g": 5, "m": 90, "n": 160, "k": 1280}


def _unblock(x):
    """``[rows, k]`` of an operand in 16x16 blocks, written out here rather than taken from the harness."""
    rows, k = x.shape
    full = (rows + 15) // 16 * 16
    data = x.view(torch.uint8).as_strided((full * k,), (1,), x.storage_offset())
    out = torch.empty(full, k, dtype=torch.uint8, device=x.device)
    r = torch.arange(full, device=x.device)[:, None]
    c = torch.arange(k, device=x.device)[None]
    out[:] = data[(r // 16 * (k // 16) + c // 16) * 256 + r % 16 * 16 + c % 16]
    return out[:rows].view(x.dtype)


def _unpack(scale, rows):
    groups, k128 = scale.shape[:2]
    bytes_ = scale.view(torch.uint8)
    r = torch.arange(rows, device=scale.device)[:, None]
    c = torch.arange(k128 * 4, device=scale.device)[None]
    return bytes_[r // 32, c // 4, r % 32, c % 4].view(torch.float8_e8m0fnu)


def _plain_operands(a, sa, b, sb):
    g, n, k = b.shape
    flat = _unblock(b.view(g * n, k)).view(g, n, k)
    scale = _unpack(sb.reshape(-1, *sb.shape[2:]), g * n).view(g, n, -1)
    return _unblock(a), _unpack(sa, a.shape[0]), flat, scale


def _mx(a, sa, b, sb, offs, offs_out, out):
    rows = offs_out.tolist()
    products = plain.reference(*_plain_operands(a, sa, b, sb), offs, offs_out)
    for lo, hi, p in zip(rows, rows[1:], products):
        out[lo:hi] = p.to(out.dtype)


def _vk_products(a, sa, b, sb, offs):
    return plain_vk.reference(
        _unblock(a), _unpack(sa, a.shape[0]), _unblock(b), _unpack(sb, b.shape[0]), offs
    )


def _mxvk(*args):
    for i, p in enumerate(_vk_products(*args[:-1])):
        args[-1][i] = p.to(args[-1].dtype)


def _mxvk_add(*args):
    for i, p in enumerate(_vk_products(*args[:-1])):
        args[-1][i] = (p + args[-1][i].double()).to(args[-1].dtype)


def test_the_layout_is_the_one_documented():
    x = torch.arange(48 * 128, device="cuda").remainder(100).to(torch.uint8).view(torch.float8_e4m3fn)
    x = x.view(48, 128)
    for rows in (48, 41):
        blocks = mx.block(x[:rows])
        assert blocks.shape == (rows, 128) and blocks.untyped_storage().nbytes() == 48 * 128 + mx.SLACK
        assert torch.equal(_unblock(blocks).view(torch.uint8), x[:rows].view(torch.uint8))
        scale = x[:rows, :8].contiguous().view(torch.uint8).view(torch.float8_e8m0fnu)
        packed = mx.pack(scale)
        assert packed.shape == (2, 2, 32, 4) and packed.is_contiguous()
        assert torch.equal(_unpack(packed, rows).view(torch.uint8), scale.view(torch.uint8))


def test_accepts_a_correct_kernel():
    result = mx.check(_mx, SHAPE)
    assert result["status"] == "pass" and result["observations"]["bitwise_repeatable"], result
    result = mxvk.check(_mxvk, VK_SHAPE)
    assert result["status"] == "pass", result
    for out_precision in mxvk.OUT_PRECISIONS:
        result = mxvk.check_accumulate(_mxvk_add, VK_SHAPE, out_precision=out_precision)
        assert result["status"] == "pass", result


def _poke(offset):
    def change(out):
        at = out.storage_offset() + (out.numel() if offset > 0 else -1)
        out.as_strided((1,), (1,), at).zero_()

    return change


WRONG = {
    "scaled": (lambda out: out.mul_(1.03), "elementwise_bound"),
    "one_element": (lambda out: out.view(-1)[3].add_(1e4), "elementwise_bound"),
    "unwritten": (lambda out: out.view(-1)[7].fill_(float("nan")), "all_finite"),
    "past_the_end": (_poke(1), "guard_intact"),
    "before_the_start": (_poke(-1), "guard_intact"),
}
HARNESSES = {
    "grouped_m": (mx.check, _mx, SHAPE),
    "variable_k": (mxvk.check, _mxvk, VK_SHAPE),
    "variable_k_add": (mxvk.check_accumulate, _mxvk_add, VK_SHAPE),
}


@pytest.mark.parametrize("wrong", WRONG)
@pytest.mark.parametrize("name", HARNESSES)
def test_a_wrong_kernel_fails(name, wrong):
    check, correct, shape = HARNESSES[name]
    change, failed = WRONG[wrong]

    def fn(*args):
        correct(*args)
        change(args[-1])

    result = check(fn, shape)
    assert result["status"] == "fail" and result["checks"][failed] is False and result["failed"], result


def _failed(check, fn, shape):
    result = check(fn, shape)
    assert result["status"] == "fail", result
    return set(result["failed"])


def test_what_only_these_kernels_get_wrong():
    def needs_the_slack(correct):
        def fn(a, sa, b, sb, *rest):
            correct(a, sa, b, sb, *rest)
            end = a.storage_offset() + (a.shape[0] + 15) // 16 * 16 * a.shape[1]
            if a.untyped_storage().nbytes() < end + 2048:
                rest[-1].mul_(1.03)

        return fn

    assert _failed(mx.check, needs_the_slack(_mx), SHAPE) == {"no_slack"}
    assert _failed(mxvk.check, needs_the_slack(_mxvk), VK_SHAPE) == {"no_slack"}

    def reads_the_last_columns(a, sa, b, sb, offs, out):
        offs = offs.clone()
        offs[-1] = a.shape[1]
        _mxvk(a, sa, b, sb, offs, out)

    assert _failed(mxvk.check, reads_the_last_columns, VK_SHAPE) == {"unfilled"}

    def tight_reads(a, sa, b, sb, offs, offs_out, out):  # ignores the padding of a
        _mx(a, sa, b, sb, offs_out, offs_out, out)

    assert "ragged" in _failed(mx.check, tight_reads, SHAPE)

    def plain_operands(a, sa, b, sb, offs, offs_out, out):  # reads the codes in rows
        g, n, k = b.shape
        rows = offs_out.tolist()
        scales = _unpack(sa, a.shape[0]), _unpack(sb.reshape(-1, *sb.shape[2:]), g * n).view(g, n, -1)
        for lo, hi, p in zip(rows, rows[1:], plain.reference(a, scales[0], b, scales[1], offs, offs_out)):
            out[lo:hi] = p.to(out.dtype)

    assert _failed(mx.check, plain_operands, SHAPE) >= set(_groups.SPLITS)
    assert _failed(mxvk.check_accumulate, _mxvk, VK_SHAPE)  # overwrites
    assert _failed(mxvk.check, _mxvk_add, VK_SHAPE)  # adds to what was there


def test_requests_the_harness_does_not_define():
    for harness, shape in ((mx, SHAPE), (mxvk, VK_SHAPE)):
        for wrong in ({**shape, "k": 1248}, {**shape, "n": 90}):
            with pytest.raises(ValueError):
                harness.request(wrong)
            with pytest.raises(ValueError):
                harness.inputs(wrong)
        with pytest.raises(ValueError):
            harness.request(shape, "TN")
        with pytest.raises(ValueError):
            harness.request(shape, precision="mxfp8_e5m2")


def test_bench_times_every_kernel():
    for harness, shape in ((mx, SHAPE), (mxvk, VK_SHAPE)):
        fn = lambda *args: args[-1].zero_()  # noqa: E731
        stats = harness.bench({"x": fn, "y": fn}, shape)
        assert sorted(stats) == ["x", "y"]
        assert all(
            len(s["samples_ns"]) == harness.PROTOCOL["rounds"] and s["median_ns"] > 0 for s in stats.values()
        )
