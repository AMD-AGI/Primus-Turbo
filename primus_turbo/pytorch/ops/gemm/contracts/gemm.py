###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GEMM contract for Kernel Cells: ``out[m, n] = op(a) @ op(b)``, in and out in one precision.

A Cell has one entry (``frameworks: [pytorch]``, ``abi: python``)::

    run(a, b, out, *, layout, write="overwrite") -> None

``a``, ``b`` and ``out`` are 2-D torch tensors on one GPU, of the dtype of the precision, with the
shapes of the layout (``LAYOUTS``); ``out`` is preallocated. The kernel is enqueued on torch's current
stream and does not synchronize. ``layout`` is an argument of a Cell with several.

The forms of a call are ``TAKES``, the default of each field first. A Cell lists in ``takes`` of its manifest
what it runs, refuses the rest with ``ValueError``, has the arguments for what it lists and no others, and is
checked and recorded form by form:

``write``    ``overwrite``: every element of ``out`` is replaced; ``add``: ``out = round(out + fp32 product)``
``out``      its dtype: ``same`` as the operands, ``fp32``, or ``other16``: fp16 for bf16 operands, bf16 for
             fp16 ones. Not an argument: the entry sees the tensor

The reference is the same product computed in fp64 from the same inputs. The checks, the bounds, which are
those of the precision of ``out``, and the timing are the ones of ``_dense.py``. The evidence of every Cell
includes the shapes of ``REQUIRED`` in the first form it takes, and those of ``REQUIRED_FORMS`` in the others,
as far as the Cell takes them.

Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the literals below, as are the
shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without importing this module and
holds the manifests and the entries of the Cells to them, and the dispatch words a call in them.
"""

from primus_turbo.pytorch.ops.gemm.contracts import _dense

FIELDS = ("m", "n", "k")
OPERANDS = ("a", "b", "out")
# The shapes of a and b for an [m, n] output.
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
    "NN": {"a": ("m", "k"), "b": ("k", "n")},  # out = a @ b
    "TN": {"a": ("k", "m"), "b": ("k", "n")},  # out = a.T @ b
    "TT": {"a": ("k", "m"), "b": ("n", "k")},  # out = a.T @ b.T
}
PRECISIONS = ("bf16", "fp16", "fp32")
TAKES = {
    "write": ("overwrite", "add"),
    "out": ("same", "fp32", "other16"),
}

# (m, n, k): whole tiles; edges in every dimension; k much longer than the output, and the other way round
REQUIRED = ((256, 512, 1024), (1000, 776, 520), (128, 256, 8192), (4096, 2048, 64))
REQUIRED_FORMS = ((256, 512, 1024), (1000, 776, 520))
TOLERANCE = _dense.TOLERANCE
PROTOCOL = _dense.PROTOCOL
guarded_out, guard_intact = _dense.guarded_out, _dense.guard_intact


def _dtype(precision):
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, not {precision!r}")
    return _dense.dtype(precision)


def _dims(shape, layout):
    return _dense.dims_of(shape, layout, LAYOUTS, FIELDS)


def out_precision(precision, form=None):
    """The precision of ``out`` in a form."""
    out = _dense.form_of(form, TAKES)["out"]
    if out != "other16":
        return precision if out == "same" else out
    if precision not in ("bf16", "fp16"):
        raise ValueError(f"no other 16-bit format than that of {precision} operands")
    return "fp16" if precision == "bf16" else "bf16"


def check_supports(cell, entry, requests):
    """A Cell's answers against what its kernel does: for each request (``kernels.request``), ``kernels.accepts``
    must be true exactly when the entry takes a call of that request, and false exactly when it refuses
    it (``ValueError``). ``entry`` is the callable, or one per layout. Raises ``AssertionError``
    naming the requests where the two disagree."""
    import torch

    from primus_turbo import kernels

    wrong = []
    for item in requests:
        shape = {field: item[field] for field in FIELDS}
        form = {field: item[field] for field in TAKES if field in item}
        try:
            a, b = inputs(shape, item["layout"], item["precision"])
        except ValueError:  # a precision or layout the operator does not have
            assert not kernels.accepts(cell, item), f"{cell.kernel_id} supports {item}"
            continue
        if not item["contiguous"]:  # the same values behind a stride of 2
            wide = torch.zeros((a.shape[0], 2 * a.shape[1]), dtype=a.dtype, device=a.device)
            wide[:, ::2] = a
            a = wide[:, ::2]
        dtype = _dtype(out_precision(item["precision"], form))
        out = torch.zeros((shape["m"], shape["n"]), dtype=dtype, device=a.device)
        call = entry[item["layout"]] if isinstance(entry, dict) else entry
        try:
            call(a, b, out, **_dense.arguments(form, TAKES))
            taken = True
        except ValueError:
            taken = False
        torch.cuda.synchronize()
        if taken != kernels.accepts(cell, item):
            wrong.append(f"{item}: the kernel {'takes' if taken else 'refuses'} it")
    assert not wrong, f"{cell.kernel_id}: supports disagrees with the kernel on " + "; ".join(wrong)


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="NT", precision="bf16", seed=0, device=None):
    """The operands ``(a, b)`` of one shape: normally distributed values rounded to the precision.
    The same arguments give the same operands."""
    import torch

    device = torch.device("cuda" if device is None else device)
    a_dims, b_dims = _dims(shape, layout)
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1000003 + shape["m"] * 10007 + shape["n"] * 101 + shape["k"])
    dtype = _dtype(precision)
    a = torch.randn(a_dims, generator=g, device=device, dtype=torch.float32).to(dtype)
    b = torch.randn(b_dims, generator=g, device=device, dtype=torch.float32).to(dtype)
    return a, b


def reference(a, b, layout="NT"):
    """``op(a) @ op(b)`` in fp64: the product every kernel is compared with."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {list(LAYOUTS)}, not {layout!r}")
    a, b = a.double(), b.double()
    return (a.t() if layout[0] == "T" else a) @ (b.t() if layout[1] == "T" else b)


def compare(out, ref, precision="bf16"):
    """The checks and metrics of one output of ``precision`` against its reference (``reference(a, b, layout)``)."""
    return _dense.compare(out, ref, TOLERANCE[precision])


def check(fn, shape, layout="NT", precision="bf16", form=None, seed=20261222, device=None):
    """Run ``fn`` on the operands of ``shape``, in one form, and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    a, b = inputs(shape, layout, precision, seed, device)
    ref = reference(a, b, layout)
    return _dense.check(fn, (a, b), ref, out_precision(precision, form), form, TAKES, TOLERANCE, seed)


def bench(fns, shape, layout="NT", precision="bf16", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run (``_dense.bench``)."""
    operands = inputs(shape, layout, precision, seed, device)
    return _dense.bench(fns, operands, shape, out_precision(precision, form), form, TAKES, PROTOCOL)
