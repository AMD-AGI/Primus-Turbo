###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 GEMM harness with one scale per block of 128 along ``k``: ``out`` is the sum over the blocks
of the product of the blocks, each times the scales of its two operands.

A Cell has one entry (``frameworks: [pytorch]``, ``abi: python``)::

    run(a, a_scale_inv, b, b_scale_inv, out, *, layout, trans_c=False) -> None

``a`` and ``b`` are 2-D torch tensors on one GPU in the FP8 formats that the precision names (``_fp8.py``), with the
shapes of the layout (``LAYOUTS``); ``a_scale_inv`` and ``b_scale_inv`` are float32 with the shapes of
``SCALES``, where ``kb`` and ``nb`` are ``k`` and ``n`` in blocks of 128, rounded up: every vector of
``a`` along ``k`` has a scale per block, and so has ``b`` in TN (a gradient); the ``b`` of NT and NN (a
weight) has one per block of 128 x 128. ``out`` is preallocated and overwritten. The kernel
is enqueued on torch's current stream and does not synchronize; a Cell whose first call of a shape
tunes says so. ``layout`` is an argument of a Cell with several. Quantizing is not part of the operator.

The forms of a call are ``TAKES``, the default of each field first; how a Cell declares and is held to them is said
in ``gemm.py``:

``out``      its dtype. Not an argument: the entry sees the tensor
``trans_c``  ``out`` is ``[n, m]``, the product transposed. In the other harnesses the caller exchanges the operands
             instead; here their scales have different shapes, so that is another product

Checks, bounds and timing are those of ``_dense.py``, with an fp64 reference from the same FP8 operands and scales.
The operands are drawn with a different magnitude for every block, so a kernel that applies the scale of another
block fails.

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests and the entries of the Cells of this contract to them.
"""

from primus_turbo.kernels.gemm._harness import _dense, _fp8
from primus_turbo.kernels.gemm._harness import gemm as _gemm

FIELDS = ("m", "n", "k")
OPERANDS = ("a", "a_scale_inv", "b", "b_scale_inv", "out")
# The shapes of a and b for an [m, n] output.
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
    "NN": {"a": ("m", "k"), "b": ("k", "n")},  # out = a @ b
    "TN": {"a": ("k", "m"), "b": ("k", "n")},  # out = a.T @ b
}
# The shapes of the scales, in the order of the operand they belong to.
SCALES = {
    "NT": {"a": ("m", "kb"), "b": ("nb", "kb")},
    "NN": {"a": ("m", "kb"), "b": ("kb", "nb")},
    "TN": {"a": ("kb", "m"), "b": ("kb", "n")},
}
BLOCK = 128
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
TAKES = {
    "out": ("bf16", "fp16"),
    "trans_c": (False, True),
}
# (m, n, k), as in gemm.py: a last block of k that is not whole, and one block only
REQUIRED = ((256, 512, 1024), (1000, 776, 520), (128, 256, 8192), (4096, 2048, 64))
REQUIRED_FORMS = ((256, 512, 1024), (1000, 776, 520))
TOLERANCE = _dense.FP8_TOLERANCE  # by the precision of out
PROTOCOL = _dense.PROTOCOL


def _scale_dims(shape, layout, operand):
    size = {**shape, "kb": -(-shape["k"] // BLOCK), "nb": -(-shape["n"] // BLOCK)}
    return [size[f] for f in SCALES[layout][operand]]


def _spread(scale, dims):
    """``scale`` repeated to one value per element of an operand of shape ``dims``."""
    for axis in (0, 1):
        if scale.shape[axis] != dims[axis]:
            scale = scale.repeat_interleave(BLOCK, dim=axis).narrow(axis, 0, dims[axis])
    return scale


def quantize(x, scale_dims, fmt="e4m3"):
    """``(x_fp8, scale_inv)``: every block of ``x`` scaled so that its largest magnitude is the largest finite value of the
    format and rounded to it, and the float32 factors, one per block."""
    import torch

    amax = x.abs()
    for axis in (0, 1):
        blocks = scale_dims[axis]
        if blocks != x.shape[axis]:
            missing = blocks * BLOCK - amax.shape[axis]
            pad = [0, 0, 0, missing] if axis == 0 else [0, missing]
            amax = torch.nn.functional.pad(amax, pad).unflatten(axis, (blocks, BLOCK)).amax(dim=axis + 1)
    scale_inv = _fp8.scale_of(amax, fmt).contiguous()
    return _fp8.to_fp8(x, _spread(scale_inv, x.shape), fmt), scale_inv


def inputs(shape, layout="NT", precision="fp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale_inv, b, b_scale_inv)`` of one shape: normally distributed values
    whose magnitude differs from block to block (over a factor of 16), quantized per block. The same
    arguments give the same operands."""
    import torch

    g, device = _fp8.seeded(shape, seed, device)
    operands = []
    all_dims = _dense.dims_of(shape, layout, LAYOUTS, FIELDS)
    for dims, operand, fmt in zip(all_dims, ("a", "b"), _fp8.formats(precision, PRECISIONS)):
        x = torch.randn(dims, generator=g, device=device, dtype=torch.float32)
        scale_dims = _scale_dims(shape, layout, operand)
        gain = torch.exp2(4 * torch.rand(scale_dims, generator=g, device=device) - 2)
        operands += quantize(x * _spread(gain, dims), scale_dims, fmt)
    return tuple(operands)


def reference(a, a_scale_inv, b, b_scale_inv, layout="NT"):
    """The product of the dequantized operands in fp64: ``op(a * its scales) @ op(b * its scales)``."""
    a = a.double() * _spread(a_scale_inv, a.shape).double()
    b = b.double() * _spread(b_scale_inv, b.shape).double()
    return _gemm.reference(a, b, layout)


def request(shape, layout="NT", precision="fp8_e4m3", contiguous=True, form=None):
    """One call without its data, as a Cell's ``supports`` function receives it: the layout, the
    precision, the shape fields, whether both operands are contiguous, and the fields of its form."""
    _fp8.formats(precision, PRECISIONS)
    _dense.dims_of(shape, layout, LAYOUTS, FIELDS)
    form = _dense.form_of(form, TAKES)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous), **form}


def supported(cell, request):
    return _dense.supported(cell, request, FIELDS, TAKES)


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
