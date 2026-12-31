###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``pytorch/ops/gemm/contracts/gemm.py``, the GEMM contract for Kernel Cells: it accepts a correct kernel in every
layout and precision, and fails each kind of wrong one. Needs one GPU of any architecture; the
kernels here are torch expressions, not Cells."""

import pytest
import torch

from primus_turbo.kernels import _records as records
from primus_turbo.pytorch.ops.gemm.contracts import _quantized
from primus_turbo.pytorch.ops.gemm.contracts import gemm as harness
from primus_turbo.pytorch.ops.gemm.contracts import gemm_fp8_tensorwise as fp8
from primus_turbo.pytorch.ops.gemm.contracts import gemm_mxfp8 as mx

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SHAPE = {"m": 96, "n": 160, "k": 224}
CASES = [(layout, precision) for layout in harness.LAYOUTS for precision in harness.PRECISIONS]


def _correct(layout):
    def fn(a, b, out):
        product = harness.reference(a, b, layout)  # fp64, rounded once to the precision
        out.copy_(product.to(out.dtype))

    return fn


@pytest.mark.parametrize("layout, precision", CASES)
def test_operands_have_the_shapes_of_the_layout(layout, precision):
    a, b = harness.inputs(SHAPE, layout, precision)
    assert tuple(a.shape) == tuple(SHAPE[f] for f in harness.LAYOUTS[layout]["a"])
    assert tuple(b.shape) == tuple(SHAPE[f] for f in harness.LAYOUTS[layout]["b"])
    assert (
        a.dtype
        == b.dtype
        == {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    )
    again = harness.inputs(SHAPE, layout, precision)
    assert torch.equal(a, again[0]) and torch.equal(b, again[1])
    assert tuple(harness.reference(a, b, layout).shape) == (SHAPE["m"], SHAPE["n"])


@pytest.mark.parametrize("layout, precision", CASES)
def test_a_correct_kernel_passes(layout, precision):
    result = harness.check(_correct(layout), SHAPE, layout, precision)
    assert result["status"] == "pass", result
    assert result["observations"]["bitwise_repeatable"] is True
    # rounding the exact product once leaves the SNR well above the threshold: the bound has margin
    assert float(result["metrics"]["snr_db"]) > harness.TOLERANCE[precision]["min_snr_db"] + 6


def _wrong_kernels(layout):
    correct = _correct(layout)

    def scaled(a, b, out):  # 3% off everywhere
        correct(a, b, out)
        out.mul_(1.03)

    def one_element(a, b, out):  # a single element far off: invisible to the SNR
        correct(a, b, out)
        out[3, 5] += 64.0

    def unwritten_element(a, b, out):
        keep = out[7, 11].clone()
        correct(a, b, out)
        out[7, 11] = keep

    def unwritten_tail(a, b, out):  # the last row and column, as a kernel forgetting partial tiles
        tail = out.clone()
        correct(a, b, out)
        out[-1, :] = tail[-1, :]
        out[:, -1] = tail[:, -1]

    def infinity(a, b, out):
        correct(a, b, out)
        out[0, 0] = float("inf")

    def writes_after_the_output(a, b, out):
        correct(a, b, out)
        out.as_strided((1,), (1,), out.storage_offset() + out.numel()).zero_()

    def writes_before_the_output(a, b, out):
        correct(a, b, out)
        out.as_strided((1,), (1,), out.storage_offset() - 1).zero_()

    def low_precision(a, b, out):  # accumulated in the output precision instead of fp32
        acc = torch.zeros_like(out)
        left = a if layout != "TN" else a.t()
        right = b.t() if layout == "NT" else b
        for i in range(left.shape[1]):
            acc += left[:, i : i + 1] * right[i : i + 1, :]
        out.copy_(acc)

    return {
        "scaled": (scaled, "elementwise_bound"),
        "one_element": (one_element, "elementwise_bound"),
        "unwritten_element": (unwritten_element, "all_finite"),
        "unwritten_tail": (unwritten_tail, "all_finite"),
        "infinity": (infinity, "all_finite"),
        "writes_after_the_output": (writes_after_the_output, "guard_intact"),
        "writes_before_the_output": (writes_before_the_output, "guard_intact"),
        "low_precision": (low_precision, "elementwise_bound"),
    }


@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("wrong", sorted(_wrong_kernels("NT")))
def test_a_wrong_kernel_fails(wrong, precision):
    if (wrong, precision) == ("low_precision", "fp32"):
        pytest.skip("accumulating an fp32 GEMM in fp32 is the operation, not a defect")
    fn, failed_check = _wrong_kernels("NT")[wrong]
    result = harness.check(fn, SHAPE, "NT", precision)
    assert result["status"] == "fail" and result["checks"][failed_check] is False, result


def test_the_product_of_another_layout_fails():
    square = {"m": 128, "n": 128, "k": 128}

    def as_nn(a, b, out):
        out.copy_((a.double() @ b.double()).to(out.dtype))

    assert harness.check(as_nn, square, "NT", "bf16")["status"] == "fail"
    assert harness.check(as_nn, square, "NN", "bf16")["status"] == "pass"


def test_an_exception_of_the_kernel_propagates():
    def refuses(a, b, out):
        raise ValueError("unsupported shape")

    with pytest.raises(ValueError, match="unsupported shape"):
        harness.check(refuses, SHAPE)


@pytest.mark.parametrize(
    "shape, layout, precision",
    [
        ({"m": 4, "n": 4}, "NT", "bf16"),
        ({"m": 4, "n": 4, "k": 0}, "NT", "bf16"),
        ({"m": 4, "n": 4, "k": 4, "batch": 2}, "NT", "bf16"),
        ({"m": 4, "n": 4, "k": 4}, "TX", "bf16"),
        ({"m": 4, "n": 4, "k": 4}, "NT", "fp8"),
    ],
)
def test_a_request_the_harness_does_not_define_is_refused(shape, layout, precision):
    with pytest.raises(ValueError):
        harness.inputs(shape, layout, precision)


def _correct_in_form(layout):
    def fn(a, b, out, write="overwrite"):
        product = harness.reference(a, b, layout)
        out.copy_((out.double() + product if write == "add" else product).to(out.dtype))

    return fn


@pytest.mark.parametrize(
    "form", [{"write": "add"}, {"out": "fp32"}, {"out": "other16"}, {"write": "add", "out": "fp32"}], ids=str
)
@pytest.mark.parametrize("layout", ["NT", "TT"])
def test_the_forms_of_a_call(layout, form):
    result = harness.check(_correct_in_form(layout), SHAPE, layout, "bf16", form=form)
    assert result["status"] == "pass", result
    if "write" in form:  # a kernel that overwrites what it is to add to fails

        def overwrites(a, b, out, write):
            _correct(layout)(a, b, out)

        assert harness.check(overwrites, SHAPE, layout, "bf16", form=form)["status"] == "fail"


def test_a_kernel_is_called_with_the_fields_of_its_form_that_are_not_the_default():
    seen = []

    def fn(a, b, out, **form):
        seen.append((out.dtype, form))
        _correct_in_form("NT")(a, b, out, **form)

    harness.check(fn, SHAPE, "NT", "bf16", form={"out": "fp32", "write": "overwrite"})
    harness.check(fn, SHAPE, "NT", "fp16", form={"write": "add", "out": "other16"})
    assert (
        seen == [(torch.float32, {})] * 2 + [(torch.bfloat16, {"write": "add"})] * 2
    )  # out: the tensor says it
    with pytest.raises(ValueError):
        harness.out_precision("fp32", {"out": "other16"})
    with pytest.raises(ValueError):
        harness.out_precision("bf16", {"write": "accumulate"})


def test_bench_times_the_kernels_in_one_interleaved_run():
    fns = {"exact": _correct("NT"), "matmul": lambda a, b, out: torch.matmul(a, b.t(), out=out)}
    stats = harness.bench(fns, SHAPE, "NT", "bf16")
    assert sorted(stats) == ["exact", "matmul"]
    for s in stats.values():
        assert len(s["samples_ns"]) == harness.PROTOCOL["rounds"]
        assert 0 < s["p25_ns"] <= s["median_ns"] <= s["p75_ns"]
        assert harness.PROTOCOL["min_batch"] <= s["batch"] <= harness.PROTOCOL["max_batch"]


def test_the_environment_of_a_record_names_the_gpu():
    environment = records.environment(libraries=("triton", "a_module_that_does_not_exist"))
    assert environment["gpu"] and environment["gpus_visible"] >= 1
    assert environment["arch"].startswith(("gfx", "capability"))
    assert environment["versions"]["torch"] == torch.__version__
    assert environment["versions"]["a_module_that_does_not_exist"] is None


# ---- the FP8 GEMM harness with per-tensor scales ----


def _fp8_correct(layout):
    def fn(a, a_scale_inv, b, b_scale_inv, out):
        out.copy_(fp8.reference(a, a_scale_inv, b, b_scale_inv, layout).to(out.dtype))

    return fn


@pytest.mark.parametrize("layout", sorted(fp8.LAYOUTS))
def test_fp8_operands_are_quantized_per_tensor(layout):
    a, sa, b, sb = fp8.inputs(SHAPE, layout)
    assert tuple(a.shape) == tuple(SHAPE[f] for f in fp8.LAYOUTS[layout]["a"])
    assert tuple(b.shape) == tuple(SHAPE[f] for f in fp8.LAYOUTS[layout]["b"])
    assert a.dtype == b.dtype == _quantized.dtype("e4m3", a.device)
    for s in (sa, sb):
        assert s.dtype == torch.float32 and tuple(s.shape) == (1,) and float(s) > 0
    assert float(a.float().abs().max()) == torch.finfo(a.dtype).max  # the whole range of E4M3 is used
    again = fp8.inputs(SHAPE, layout)
    assert all(torch.equal(x, y) for x, y in zip((a, sa, b, sb), again))
    assert tuple(fp8.reference(a, sa, b, sb, layout).shape) == (SHAPE["m"], SHAPE["n"])


@pytest.mark.parametrize("layout", sorted(fp8.LAYOUTS))
def test_fp8_a_correct_kernel_passes(layout):
    result = fp8.check(_fp8_correct(layout), SHAPE, layout)
    assert result["status"] == "pass", result
    assert float(result["metrics"]["snr_db"]) > fp8.TOLERANCE["bf16"]["min_snr_db"] + 6


def _fp8_wrong_kernels():
    correct = _fp8_correct("NT")

    def ignores_a_scale(a, a_scale_inv, b, b_scale_inv, out):
        correct(a, torch.ones_like(a_scale_inv), b, b_scale_inv, out)

    def ignores_b_scale(a, a_scale_inv, b, b_scale_inv, out):
        correct(a, a_scale_inv, b, torch.ones_like(b_scale_inv), out)

    def scaled(a, a_scale_inv, b, b_scale_inv, out):
        correct(a, a_scale_inv, b, b_scale_inv, out)
        out.mul_(1.03)

    def unwritten_tail(a, a_scale_inv, b, b_scale_inv, out):
        tail = out.clone()
        correct(a, a_scale_inv, b, b_scale_inv, out)
        out[-1, :] = tail[-1, :]

    def writes_after_the_output(a, a_scale_inv, b, b_scale_inv, out):
        correct(a, a_scale_inv, b, b_scale_inv, out)
        out.as_strided((1,), (1,), out.storage_offset() + out.numel()).zero_()

    return {
        "ignores_a_scale": (ignores_a_scale, "elementwise_bound"),
        "ignores_b_scale": (ignores_b_scale, "elementwise_bound"),
        "scaled": (scaled, "elementwise_bound"),
        "unwritten_tail": (unwritten_tail, "all_finite"),
        "writes_after_the_output": (writes_after_the_output, "guard_intact"),
    }


@pytest.mark.parametrize("wrong", sorted(_fp8_wrong_kernels()))
def test_fp8_a_wrong_kernel_fails(wrong):
    fn, failed_check = _fp8_wrong_kernels()[wrong]
    result = fp8.check(fn, SHAPE, "NT")
    assert result["status"] == "fail" and result["checks"][failed_check] is False, result


def test_fp8_bench_times_every_kernel():
    stats = fp8.bench({"one": _fp8_correct("NT"), "two": _fp8_correct("NT")}, SHAPE)
    assert sorted(stats) == ["one", "two"]
    for s in stats.values():
        assert len(s["samples_ns"]) == fp8.PROTOCOL["rounds"] and s["p25_ns"] <= s["median_ns"] <= s["p75_ns"]


def _unblocked(x, scale):
    """The fp64 values of a blocked operand and its packed scales, element by element as the contract
    indexes them."""
    rows, k = x.shape
    r, c = torch.meshgrid(
        torch.arange(rows, device=x.device), torch.arange(k, device=x.device), indexing="ij"
    )
    storage = torch.empty(0, dtype=torch.uint8, device=x.device).set_(x.untyped_storage())
    codes = storage[(r // 16 * (k // 16) + c // 16) * 256 + r % 16 * 16 + c % 16].view(torch.float8_e4m3fn)
    bits = scale.view(torch.uint8)[r // 32, c // 128, r % 32, c % 128 // 32]
    return codes.double() * torch.exp2(bits.double() - 127)


def _blocked_kernel(change):
    def kernel(a, a_scale, b, b_scale, out, *, operand_format):
        assert operand_format == "block16"
        x, y = _unblocked(a, a_scale), _unblocked(b, b_scale)
        change(x, y, out, (x @ y.T).to(out.dtype))

    return kernel


def _past_the_end(x, y, out, res):
    out.copy_(res)
    out.as_strided((1,), (1,), out.storage_offset() + out.numel()).fill_(0.0)


def _mx_kernel(write):
    def fn(x, x_scale, y, y_scale, out):
        write(out, mx.dequantize(x, x_scale) @ mx.dequantize(y, y_scale).T)

    return fn


@pytest.mark.parametrize("out_precision", mx.TAKES["out"])
@pytest.mark.parametrize("precision", mx.PRECISIONS)
def test_mxfp8_formats_and_outputs(precision, out_precision):
    """Every pair of operand formats, into every output: a correct kernel passes, one off by 2% does not."""
    shape, kw = {"m": 48, "n": 32, "k": 256}, {"precision": precision, "form": {"out": out_precision}}
    a, _, b, _ = mx.inputs(shape, precision=precision)
    assert (a.dtype, b.dtype) == tuple(mx._dtype(fmt) for fmt in mx.formats(precision))
    good = mx.check(_mx_kernel(lambda out, res: out.copy_(res)), shape, **kw)
    assert good["status"] == "pass", good
    assert mx.check(_mx_kernel(lambda out, res: out.copy_(res * 1.02)), shape, **kw)["status"] == "fail"


BLOCKED_SHAPE = {"m": 40, "n": 48, "k": 256}
BLOCK16 = {"operand_format": "block16"}


@pytest.mark.gfx1250
def test_blocked_a_correct_kernel_passes():
    kernel = _blocked_kernel(lambda x, y, out, res: out.copy_(res))
    result = mx.check(kernel, BLOCKED_SHAPE, form=BLOCK16)
    assert result["status"] == "pass", result
    assert all(result["checks"][f"no_slack.{name}"] for name in ("guard_intact", "all_finite")), result


@pytest.mark.gfx1250
@pytest.mark.parametrize(
    "wrong",
    [
        lambda x, y, out, res: out.copy_(res * 1.02),
        lambda x, y, out, res: out[:-1].copy_(res[:-1]),  # a row not written
        lambda x, y, out, res: out.copy_((x[:, :-32] @ y[:, :-32].T).to(out.dtype)),  # a block of k left out
        _past_the_end,
    ],
    ids=["scaled", "unwritten", "short_k", "past_the_end"],
)
def test_blocked_a_wrong_kernel_fails(wrong):
    assert mx.check(_blocked_kernel(wrong), BLOCKED_SHAPE, form=BLOCK16)["status"] == "fail"


@pytest.mark.gfx1250
def test_blocked_operands_are_what_the_quantizers_write():
    """The layout against the recipe reference of the gfx1250 MX quantizers, and NaN in the rows of a's last block
    past m."""
    from tests.pytorch.ref.mxfp8_ref import pack_scales, preshuffle_b16

    a, a_scale, b, b_scale = mx.inputs(BLOCKED_SHAPE)
    x, x_scale, y, y_scale = mx.stored((a, a_scale, b, b_scale), "block16")
    assert torch.equal(y.view(torch.uint8), preshuffle_b16(b).view(torch.uint8))
    for got, plain in ((x_scale, a_scale), (y_scale, b_scale)):
        assert torch.equal(got.view(torch.uint8), pack_scales(plain.view(torch.uint8)).view(torch.uint8))
    whole = torch.empty(0, dtype=torch.uint8, device=x.device).set_(x.untyped_storage())[: 48 * 256]
    rows = whole.view(3, 16, 16, 16).transpose(1, 2).reshape(48, 256)
    assert torch.equal(rows[:40], a.view(torch.uint8)) and (rows[40:] == 0x7F).all()


@pytest.mark.gfx1250
def test_blocked_bench_times_every_kernel():
    kernel = _blocked_kernel(lambda x, y, out, res: out.copy_(res))
    timed = mx.bench({"one": kernel, "two": kernel}, BLOCKED_SHAPE, form=BLOCK16)
    assert set(timed) == {"one", "two"} and all(t["median_ns"] > 0 for t in timed.values())
