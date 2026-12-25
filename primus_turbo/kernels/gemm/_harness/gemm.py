###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GEMM harness for Kernel Cells: ``out[m, n] = op(a) @ op(b)``, in and out in one precision.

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

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests and the entries of the GEMM Cells to them.
"""

from primus_turbo.kernels.gemm._harness import _dense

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


def request(shape, layout="NT", precision="bf16", contiguous=True, form=None):
    """One GEMM call without its data, as a Cell's ``supports`` function receives it: the layout,
    the precision, the shape fields, whether both operands are contiguous, and the fields of its form."""
    _dims(shape, layout)
    _dtype(precision)
    out_precision(precision, form)
    form = _dense.form_of(form, TAKES)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous), **form}


def supported(cell, request):
    return _dense.supported(cell, request, FIELDS, TAKES)


def check_supports(cell, entry, requests):
    """A Cell's answers against what its kernel does: for each request, ``supported`` must be
    true exactly when the entry takes a call of that request, and false exactly when it refuses
    it (``ValueError``). ``entry`` is the callable, or one per layout. Raises ``AssertionError``
    naming the requests where the two disagree."""
    import torch

    wrong = []
    for item in requests:
        shape = {field: item[field] for field in FIELDS}
        form = {field: item[field] for field in TAKES if field in item}
        try:
            a, b = inputs(shape, item["layout"], item["precision"])
        except ValueError:  # a precision or layout the operator does not have
            assert not supported(cell, item), f"{cell.kernel_id} supports {item}"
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
        if taken != supported(cell, item):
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


# A native GEMM entry (``abi: c``) of a Cell has this C signature; one function per layout:
#
#   int32_t f(const void *a, const void *b, void *out, int64_t m, int64_t n, int64_t k,
#             int32_t precision, void *stream, char *error, int64_t error_size);
#
# a, b and out are dense row-major device buffers with the dimensions LAYOUTS gives for the layout
# of that entry and out [m, n]; precision is an index into PRECISIONS; stream is the hipStream_t to
# enqueue on, on the calling thread's current device. It returns 0 after enqueueing the work, or a
# nonzero status after writing nothing, with a message in error (NUL-terminated, at most
# error_size bytes): 1 for an invalid argument, 2 for a request outside the Cell's contract (both
# become ValueError, as a Python entry raises), any other value for a failure at run time
# (RuntimeError).
NATIVE_SIGNATURE = (
    "int32_t f(const void *a, const void *b, void *out, int64_t m, int64_t n, int64_t k, "
    "int32_t precision, void *stream, char *error, int64_t error_size)"
)


def bind_native(function, cell, name="entry"):
    """``fn(a, b, out)``, the GEMM kernel signature in its default form, for the C function of a Cell's native entry.

    The binding does what a C function cannot ask a framework: it takes the layout from the entry
    name (or the Cell's only layout), checks that the operands are dense 2-D tensors of one of the
    Cell's precisions on one GPU with agreeing shapes (``ValueError``, nothing written), and passes
    their addresses and torch's current stream. A nonzero status becomes ``ValueError`` (the
    request is outside the contract, nothing was written) or ``RuntimeError`` (a failure)."""
    import ctypes

    import torch

    layout = _dense.native_layout(cell, name, LAYOUTS)
    codes = {_dtype(p): PRECISIONS.index(p) for p in cell.precisions}
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_int32, ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    label = f"{cell.kernel_id} ({layout})"
    dims_of = _dense.native_dims(label, LAYOUTS[layout]["a"], LAYOUTS[layout]["b"])
    call = _dense.native_call(label, function)

    def fn(a, b, out):
        tensors = (a, b, out)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b and out are 2-D torch tensors")
        if not a.is_cuda or a.device != b.device or a.device != out.device:
            raise ValueError(f"{label}: a, b and out are on one GPU")
        if a.dtype not in codes or b.dtype != a.dtype or out.dtype != a.dtype:
            raise ValueError(f"{label}: a, b and out have one dtype of {cell.precisions}")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(f"{label}: a, b and out are contiguous")
        m, n, k = dims_of(a, b, out)
        call(a.device, a.data_ptr(), b.data_ptr(), out.data_ptr(), m, n, k, codes[a.dtype])

    fn.__name__ = f"gemm_{layout.lower()}"
    return fn
