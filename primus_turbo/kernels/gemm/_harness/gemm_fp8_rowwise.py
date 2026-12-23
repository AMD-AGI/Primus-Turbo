###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 GEMM harness with one scale per output row and per output column:
``out[i, j] = a_scale_inv[i] * b_scale_inv[j] * (op(a) @ op(b))[i, j]``.

Kernel signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale_inv, b, b_scale_inv, out) -> None

``a`` and ``b`` are 2-D torch tensors of dtype ``torch.float8_e4m3fn`` on one GPU, with the shapes
of the layout (``LAYOUTS``); ``a_scale_inv`` is float32 of shape ``(m,)``, one factor for each
vector of ``a`` along ``k``, and ``b_scale_inv`` float32 of shape ``(n,)``, one for each vector of
``b`` along ``k``; ``out`` is bfloat16, preallocated and overwritten. The kernel is enqueued on
torch's current stream and does not synchronize. Quantizing is not part of the operator.

Correctness, the guarded output and the timing are those of ``gemm_fp8_tensorwise.py``: an fp64
reference from the same FP8 operands and scales, the bounds of a bfloat16 result, protocol
``gemm-latency-v1``. The operands are drawn with a different magnitude for every row, so a kernel
that applies one scale to the whole tensor, or the wrong scale to a row, fails.

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests of the Cells of this operator to them.
"""

from primus_turbo.kernels.gemm._harness import _fp8
from primus_turbo.kernels.gemm._harness import gemm as _gemm

FIELDS = ("m", "n", "k")
# The shapes of a and b for an [m, n] output.
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
    "NN": {"a": ("m", "k"), "b": ("k", "n")},  # out = a @ b
    "TN": {"a": ("k", "m"), "b": ("k", "n")},  # out = a.T @ b
}
PRECISIONS = ("fp8_e4m3",)  # FP8 E4M3 operands, bfloat16 output
OUT_PRECISION = "bf16"
TOLERANCE = {"fp8_e4m3": {"rtol": 1 / 128, "atol_rms_fraction": 1 / 128, "min_snr_db": 40.0}}
PROTOCOL = {
    "name": "gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
FP8_MAX = 448.0  # the largest finite E4M3 value


def _precision(precision):
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, not {precision!r}")


def flops(shape):
    return _gemm.flops(shape)


def _k_axis(layout, operand):
    return LAYOUTS[layout][operand].index("k")


def quantize(x, k_axis):
    """``(x_fp8, scale_inv)``: every vector of ``x`` along ``k_axis`` scaled so that its largest
    magnitude is ``FP8_MAX`` and rounded to E4M3, and the float32 factors, one per vector."""
    scale_inv = _fp8.scale_of(x.abs().amax(dim=k_axis, keepdim=True))
    return _fp8.to_fp8(x, scale_inv), scale_inv.reshape(-1).contiguous()


def inputs(shape, layout="NT", precision="fp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale_inv, b, b_scale_inv)`` of one shape: normally distributed values
    whose magnitude differs from vector to vector (over a factor of 16), quantized per vector. The
    same arguments give the same operands."""
    import torch

    _precision(precision)
    g, device = _fp8.seeded(shape, seed, device)
    a_dims, b_dims = _gemm._dims(shape, layout)
    operands = []
    for dims, operand in ((a_dims, "a"), (b_dims, "b")):
        k_axis = _k_axis(layout, operand)
        x = torch.randn(dims, generator=g, device=device, dtype=torch.float32)
        vectors = dims[1 - k_axis]
        gain = torch.exp2(4 * torch.rand(vectors, generator=g, device=device) - 2)
        x = x * (gain[:, None] if k_axis == 1 else gain[None, :])
        operands += quantize(x, k_axis)
    return tuple(operands)


def reference(a, a_scale_inv, b, b_scale_inv, layout="NT"):
    """``a_scale_inv[i] * b_scale_inv[j] * (op(a) @ op(b))[i, j]`` in fp64 from the FP8 operands."""
    return _gemm.reference(a, b, layout) * a_scale_inv.double()[:, None] * b_scale_inv.double()[None, :]


def compare(out, ref, precision="fp8_e4m3"):
    """The checks and metrics of one bfloat16 output against its reference."""
    _precision(precision)
    return _gemm.compare(out, ref, OUT_PRECISION)


def check(fn, shape, layout="NT", precision="fp8_e4m3", seed=20261222, device=None):
    """Run ``fn`` on the operands of ``shape`` and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    operands = inputs(shape, layout, precision, seed, device)
    return _fp8.check(fn, operands, reference(*operands, layout), shape)


def bench(fns, shape, layout="NT", precision="fp8_e4m3", seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run.

    Returns ``{name: {"median_ns", "p25_ns", "p75_ns", "samples_ns", "batch"}}`` per call. Check the
    kernels first: this function does not look at what they compute."""
    return _fp8.bench(fns, inputs(shape, layout, precision, seed, device), shape, PROTOCOL)


def request(shape, layout="NT", precision="fp8_e4m3", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it: the layout, the
    precision, the shape fields, and whether both operands are contiguous."""
    _precision(precision)
    _gemm._dims(shape, layout)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


supported = _gemm.supported

# The C signature of a native entry (``abi: c``), one function per layout: ``a`` and ``b`` are
# dense row-major FP8 E4M3 device buffers, ``a_scale_inv`` ``[m]`` and ``b_scale_inv`` ``[n]``
# fp32 device buffers, ``out`` a preallocated bfloat16 ``[m, n]``. The work is enqueued on ``stream`` and
# not synchronized. Returns 0, 1 (an argument is wrong) or 2 (outside the contract), nothing
# written in either case, or another value for a failure at run time; ``error`` gets a message.
NATIVE_SIGNATURE = (
    "int32_t f(const void *a, const void *b, void *out, const void *a_scale_inv, "
    "const void *b_scale_inv, int64_t m, int64_t n, int64_t k, void *stream, char *error, "
    "int64_t error_size)"
)


def bind_native(function, cell, name="entry"):
    """``fn(a, a_scale_inv, b, b_scale_inv, out)``, the kernel signature of this operator, for
    the C function of a Cell's native entry. The binding takes the layout from the entry name,
    checks the tensors (``ValueError``, nothing written) and passes their addresses and torch's
    current stream. A nonzero status becomes ``ValueError`` (outside the contract) or
    ``RuntimeError`` (a failure)."""
    import ctypes

    import torch

    layouts = {layout.lower(): layout for layout in cell.layouts}
    layout = layouts.get(name) if len(layouts) > 1 else next(iter(layouts.values()), None)
    if layout not in LAYOUTS:
        raise ValueError(f"{cell.kernel_id}: entry {name} names no layout of {list(LAYOUTS)}")
    a_fields, b_fields = LAYOUTS[layout]["a"], LAYOUTS[layout]["b"]
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    label = f"{cell.kernel_id} ({layout})"
    fp8, error_size = torch.float8_e4m3fn, 512

    def fn(a, a_scale_inv, b, b_scale_inv, out):
        tensors = (a, b, out)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b and out are 2-D torch tensors")
        scales = (a_scale_inv, b_scale_inv)
        if not all(isinstance(s, torch.Tensor) and s.dim() == 1 and s.dtype == torch.float32 for s in scales):
            raise ValueError(f"{label}: a_scale_inv and b_scale_inv are 1-D float32 tensors")
        if not all(s.is_contiguous() for s in scales):
            raise ValueError(f"{label}: a_scale_inv and b_scale_inv are contiguous")
        if not a.is_cuda or any(t.device != a.device for t in (b, out, *scales)):
            raise ValueError(f"{label}: the operands, the scales and out are on one GPU")
        if a.dtype != fp8 or b.dtype != fp8 or out.dtype != torch.bfloat16:
            raise ValueError(f"{label}: a and b are float8_e4m3fn and out is bfloat16")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(f"{label}: a, b and out are contiguous")
        dims = dict(zip(a_fields, a.shape))
        if any(dims.setdefault(f, size) != size for f, size in zip(b_fields, b.shape)):
            raise ValueError(f"{label}: the shapes of a {tuple(a.shape)} and b {tuple(b.shape)} do not agree")
        if a_scale_inv.numel() != dims["m"] or b_scale_inv.numel() != dims["n"]:
            raise ValueError(f"{label}: a_scale_inv is [m] and b_scale_inv [n]")
        if tuple(out.shape) != (dims["m"], dims["n"]) or min(dims.values()) < 1:
            raise ValueError(f"{label}: out is [m, n] = [{dims['m']}, {dims['n']}], not {tuple(out.shape)}")
        error = ctypes.create_string_buffer(error_size)

        def call():
            return function(
                a.data_ptr(), b.data_ptr(), out.data_ptr(), a_scale_inv.data_ptr(), b_scale_inv.data_ptr(),
                dims["m"], dims["n"], dims["k"], torch.cuda.current_stream(a.device).cuda_stream,
                error, error_size,
            )  # fmt: skip

        if torch.cuda.current_device() == a.device.index:
            status = call()
        else:  # the C function works on the calling thread's current device
            with torch.cuda.device(a.device):
                status = call()
        if status:
            message = f"{label}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status in (1, 2) else RuntimeError(message)

    fn.__name__ = f"gemm_fp8_{layout.lower()}"
    return fn
