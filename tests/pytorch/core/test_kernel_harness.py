###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo.ops.gemm``, the GEMM harness for Kernel Cells: it accepts a correct kernel in every
layout and precision, and fails each kind of wrong one. Needs one GPU of any architecture; the
kernels here are torch expressions, not Cells."""

import pytest
import torch

from primus_turbo.ops import gemm as harness
from primus_turbo.ops import records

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
    assert a.dtype == b.dtype == {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]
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
        ({"m": 4, "n": 4, "k": 4}, "TT", "bf16"),
        ({"m": 4, "n": 4, "k": 4}, "NT", "fp8"),
    ],
)
def test_a_request_the_harness_does_not_define_is_refused(shape, layout, precision):
    with pytest.raises(ValueError):
        harness.inputs(shape, layout, precision)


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


@pytest.mark.parametrize("name", ["buffer_ops", "prims"])
def test_the_legacy_name_of_a_moved_primitive_is_the_component_itself(name):
    """`primus_turbo.flydsl.utils.<name>` is an alias of the component module: the same object,
    private names included. Here, not in the CPU-only tests: FlyDSL needs the GPU runtime to import."""
    pytest.importorskip("flydsl")
    import importlib
    import sys

    new = importlib.import_module(f"primus_turbo.common.flydsl.{name}.{name}")
    old = importlib.import_module(f"primus_turbo.flydsl.utils.{name}")
    attribute = getattr(importlib.import_module("primus_turbo.flydsl.utils"), name)
    assert old is new and attribute is new and sys.modules[f"primus_turbo.flydsl.utils.{name}"] is new
    private = [n for n in vars(new) if n.startswith("_") and not n.startswith("__")]
    assert private and all(getattr(old, n) is getattr(new, n) for n in private)
