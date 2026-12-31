###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 GEMM contract with per-tensor scales: ``out[m, n] = (op(a) * sa) @ (op(b) * sb)``.

A Cell has one entry (``frameworks: [pytorch]``, ``abi: python``)::

    run(a, a_scale_inv, b, b_scale_inv, out, *, layout, write="overwrite") -> None

``a`` and ``b`` are 2-D torch tensors on one GPU in the FP8 formats that the precision names (``_quantized.py``), with the
shapes of the layout (``LAYOUTS``); ``a_scale_inv`` and ``b_scale_inv`` are float32 tensors with one element
on the same GPU, the factors that turn the stored FP8 values back into real ones; ``out`` is preallocated. The kernel is
enqueued on torch's current stream and does not synchronize. ``layout`` is an argument of a Cell with several.
Quantizing is not part of the operator: the kernel gets operands that are FP8 already.

The forms of a call are ``TAKES``, the default of each field first; how a Cell declares and is held to them is said
in ``gemm.py``:

``write``    ``overwrite``: every element of ``out`` is replaced; ``add``: ``out = round(out + fp32 product)``
``out``      its dtype. Not an argument: the entry sees the tensor

The reference is the same product in fp64 from the same FP8 operands and scales. Checks, bounds and timing are
those of ``_dense.py``; an fp32 ``out`` is held to the bounds of fp16, since the matrix instructions round their
products.

Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the literals below, as are the
shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without importing this module and
holds the manifests and the entries of the Cells to them, and the dispatch words a call in them.
"""

from primus_turbo.pytorch.ops.gemm.contracts import _dense, _quantized
from primus_turbo.pytorch.ops.gemm.contracts import gemm as _gemm

FIELDS = ("m", "n", "k")
OPERANDS = ("a", "a_scale_inv", "b", "b_scale_inv", "out")
# The shapes of a and b for an [m, n] output.
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
    "NN": {"a": ("m", "k"), "b": ("k", "n")},  # out = a @ b
    "TN": {"a": ("k", "m"), "b": ("k", "n")},  # out = a.T @ b
    "TT": {"a": ("k", "m"), "b": ("n", "k")},  # out = a.T @ b.T
}
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
TAKES = {
    "write": ("overwrite", "add"),
    "out": ("bf16", "fp16", "fp32"),
}

# (m, n, k), as in gemm.py
REQUIRED = ((256, 512, 1024), (1000, 776, 520), (128, 256, 8192), (4096, 2048, 64))
REQUIRED_FORMS = ((256, 512, 1024), (1000, 776, 520))
TOLERANCE = _dense.FP8_TOLERANCE  # by the precision of out
PROTOCOL = _dense.PROTOCOL


def quantize(x, fmt="e4m3"):
    """``(x_fp8, scale_inv)``: ``x`` scaled so that its largest magnitude is the largest finite value of the format and
    rounded to it, and the float32 factor of shape ``(1,)`` with ``x ~ x_fp8 * scale_inv``."""
    scale_inv = _quantized.scale_of(x.abs().max(), fmt).reshape(1)
    return _quantized.to_fp8(x, scale_inv, fmt), scale_inv


def inputs(shape, layout="NT", precision="fp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale_inv, b, b_scale_inv)`` of one shape: normally distributed values,
    quantized per tensor. The same arguments give the same operands."""
    import torch

    g, device = _quantized.seeded(shape, seed, device)
    operands = []
    dims = _dense.dims_of(shape, layout, LAYOUTS, FIELDS)
    for of, fmt in zip(dims, _quantized.formats(precision, PRECISIONS)):
        operands += quantize(torch.randn(of, generator=g, device=device, dtype=torch.float32), fmt)
    return tuple(operands)


def reference(a, a_scale_inv, b, b_scale_inv, layout="NT"):
    """``(op(a) * a_scale_inv) @ (op(b) * b_scale_inv)`` in fp64 from the FP8 operands."""
    return _gemm.reference(a, b, layout) * (a_scale_inv.double() * b_scale_inv.double())


def flops(shape):
    return _gemm.flops(shape)


def compare(out, ref, precision="bf16"):
    """The checks and metrics of one output of ``precision`` against its reference."""
    return _dense.compare(out, ref, TOLERANCE[precision])


def check(fn, shape, layout="NT", precision="fp8_e4m3", form=None, seed=20261222, device=None):
    """Run ``fn`` on the operands of ``shape``, in one form, and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    operands, out = inputs(shape, layout, precision, seed, device), _dense.form_of(form, TAKES)["out"]
    return _dense.check(fn, operands, reference(*operands, layout), out, form, TAKES, TOLERANCE, seed)


def bench(fns, shape, layout="NT", precision="fp8_e4m3", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run (``_dense.bench``)."""
    operands, out = inputs(shape, layout, precision, seed, device), _dense.form_of(form, TAKES)["out"]
    return _dense.bench(fns, operands, shape, out, form, TAKES, PROTOCOL)
