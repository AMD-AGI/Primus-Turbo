###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 GEMM harness with one scale per output row and per output column:
``out[i, j] = a_scale_inv[i] * b_scale_inv[j] * (op(a) @ op(b))[i, j]``.

A Cell has one entry (``frameworks: [pytorch]``, ``abi: python``)::

    run(a, a_scale_inv, b, b_scale_inv, out, *, layout) -> None

``a`` and ``b`` are 2-D torch tensors on one GPU in the FP8 formats that the precision names (``_fp8.py``), with the
shapes of the layout (``LAYOUTS``); ``a_scale_inv`` is float32 of shape ``(m,)``, one factor for each vector of ``a``
along ``k``, and ``b_scale_inv`` float32 of shape ``(n,)``, one for each vector of ``b`` along ``k``; ``out`` is
preallocated and overwritten. The kernel is enqueued on torch's current stream and does not synchronize. ``layout`` is
an argument of a Cell with several. Quantizing is not part of the operator.

A call has one form beside the default one (``TAKES``): ``out`` in fp16, which the entry sees by the tensor.

Checks, bounds and timing are those of ``_dense.py``, with an fp64 reference from the same FP8 operands and scales.
The operands are drawn with a different magnitude for every row, so a kernel that applies one scale to the whole
tensor, or the wrong scale to a row, fails.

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
    "TT": {"a": ("k", "m"), "b": ("n", "k")},  # out = a.T @ b.T
}
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
TAKES = {"out": ("bf16", "fp16")}
# (m, n, k), as in gemm.py
REQUIRED = ((256, 512, 1024), (1000, 776, 520), (128, 256, 8192), (4096, 2048, 64))
REQUIRED_FORMS = ((256, 512, 1024), (1000, 776, 520))
TOLERANCE = _dense.FP8_TOLERANCE  # by the precision of out
PROTOCOL = _dense.PROTOCOL


def _k_axis(layout, operand):
    return LAYOUTS[layout][operand].index("k")


def quantize(x, k_axis, fmt="e4m3"):
    """``(x_fp8, scale_inv)``: every vector of ``x`` along ``k_axis`` scaled so that its largest magnitude is the largest
    finite value of the format and rounded to it, and the float32 factors, one per vector."""
    scale_inv = _fp8.scale_of(x.abs().amax(dim=k_axis, keepdim=True), fmt)
    return _fp8.to_fp8(x, scale_inv, fmt), scale_inv.reshape(-1).contiguous()


def inputs(shape, layout="NT", precision="fp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale_inv, b, b_scale_inv)`` of one shape: normally distributed values
    whose magnitude differs from vector to vector (over a factor of 16), quantized per vector. The
    same arguments give the same operands."""
    import torch

    g, device = _fp8.seeded(shape, seed, device)
    operands = []
    all_dims = _dense.dims_of(shape, layout, LAYOUTS, FIELDS)
    for dims, operand, fmt in zip(all_dims, ("a", "b"), _fp8.formats(precision, PRECISIONS)):
        k_axis = _k_axis(layout, operand)
        x = torch.randn(dims, generator=g, device=device, dtype=torch.float32)
        gain = torch.exp2(4 * torch.rand(dims[1 - k_axis], generator=g, device=device) - 2)
        operands += quantize(x * (gain[:, None] if k_axis == 1 else gain[None, :]), k_axis, fmt)
    return tuple(operands)


def reference(a, a_scale_inv, b, b_scale_inv, layout="NT"):
    """``a_scale_inv[i] * b_scale_inv[j] * (op(a) @ op(b))[i, j]`` in fp64 from the FP8 operands."""
    return _gemm.reference(a, b, layout) * a_scale_inv.double()[:, None] * b_scale_inv.double()[None, :]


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


NATIVE_SIGNATURE = _fp8.NATIVE_SIGNATURE


def bind_native(function, cell, name="entry"):
    """``fn(a, a_scale_inv, b, b_scale_inv, out)`` for the C function of a Cell's native entry (``_fp8.bind_native``)."""
    return _fp8.bind_native(function, cell, name, LAYOUTS, per_row=True)
