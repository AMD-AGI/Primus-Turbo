###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 GEMM harness with per-tensor scales: ``out[m, n] = (op(a) * sa) @ (op(b) * sb)``.

Kernel signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale_inv, b, b_scale_inv, out) -> None

``a`` and ``b`` are 2-D torch tensors of dtype ``torch.float8_e4m3fn`` on one GPU, with the shapes
of the layout (``LAYOUTS``); ``a_scale_inv`` and ``b_scale_inv`` are float32 tensors of shape
``(1,)`` on the same GPU, the factors that turn the stored FP8 values back into real ones; ``out``
is bfloat16, preallocated and overwritten. The kernel is enqueued on torch's current stream and
does not synchronize. Quantizing is not part of the operator: the kernel gets operands that are
FP8 already.

Correctness (``check``): the reference is the same product in fp64 from the same FP8 operands and
scales, so the quantization error is not in it and the bounds are those of a bfloat16 result
(``gemm/_harness/gemm.py``): every element finite and within
``rtol * |ref| + atol_rms_fraction * rms(ref)``, the signal-to-noise ratio of the whole output at
least ``min_snr_db``, ``out`` handed over filled with NaN between two guard regions that must come
back untouched.

Timing (``bench``): the protocol of ``gemm/_harness/gemm.py`` (``gemm-latency-v1``), with the
five arguments of this signature.

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests of the Cells of this operator to them.
"""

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


def quantize(x):
    """``(x_fp8, scale_inv)``: ``x`` scaled so that its largest magnitude is ``FP8_MAX`` and rounded
    to E4M3, and the float32 factor of shape ``(1,)`` with ``x ~ x_fp8 * scale_inv``."""
    import torch

    scale_inv = (x.abs().max().clamp_min(1e-12) / FP8_MAX).to(torch.float32).reshape(1)
    return (x / scale_inv).to(torch.float8_e4m3fn), scale_inv


def inputs(shape, layout="NT", precision="fp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale_inv, b, b_scale_inv)`` of one shape: normally distributed values,
    quantized per tensor. The same arguments give the same operands."""
    import torch

    _precision(precision)
    device = torch.device("cuda" if device is None else device)
    a_dims, b_dims = _gemm._dims(shape, layout)
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1000003 + shape["m"] * 10007 + shape["n"] * 101 + shape["k"])
    a, a_scale_inv = quantize(torch.randn(a_dims, generator=g, device=device, dtype=torch.float32))
    b, b_scale_inv = quantize(torch.randn(b_dims, generator=g, device=device, dtype=torch.float32))
    return a, a_scale_inv, b, b_scale_inv


def reference(a, a_scale_inv, b, b_scale_inv, layout="NT"):
    """``(op(a) * a_scale_inv) @ (op(b) * b_scale_inv)`` in fp64 from the FP8 operands."""
    return _gemm.reference(a, b, layout) * (a_scale_inv.double() * b_scale_inv.double())


def compare(out, ref, precision="fp8_e4m3"):
    """The checks and metrics of one bfloat16 output against its reference."""
    _precision(precision)
    return _gemm.compare(out, ref, OUT_PRECISION)


def check(fn, shape, layout="NT", precision="fp8_e4m3", seed=20261222, device=None):
    """Run ``fn`` on the operands of ``shape`` and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    import torch

    operands = inputs(shape, layout, precision, seed, device)
    ref = reference(*operands, layout)
    m, n = shape["m"], shape["n"]
    device = operands[0].device
    buf, out = _gemm.guarded_out(m, n, OUT_PRECISION, device)
    fn(*operands, out)
    torch.cuda.synchronize(device)
    checks, metrics = compare(out, ref, precision)
    checks = {"guard_intact": _gemm.guard_intact(buf, m * n), **checks}
    _, again = _gemm.guarded_out(m, n, OUT_PRECISION, device)
    fn(*operands, again)
    torch.cuda.synchronize(device)
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "metrics": metrics,
        "observations": {
            "bitwise_repeatable": bool(torch.equal(out.view(torch.int16), again.view(torch.int16)))
        },
    }


def _time_batch(fn, operands, out, calls):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        fn(*operands, out)
    end.record()
    end.synchronize()
    return int(start.elapsed_time(end) * 1e6 / calls)


def bench(fns, shape, layout="NT", precision="fp8_e4m3", seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run.

    Returns ``{name: {"median_ns", "p25_ns", "p75_ns", "samples_ns", "batch"}}`` per call. Check the
    kernels first: this function does not look at what they compute."""
    import torch

    p = PROTOCOL
    operands = inputs(shape, layout, precision, seed, device)
    device = operands[0].device
    outs = {name: torch.empty((shape["m"], shape["n"]), dtype=torch.bfloat16, device=device) for name in fns}
    order, batch = sorted(fns), {}
    for name in order:
        for _ in range(p["warmup_calls"]):
            fns[name](*operands, outs[name])
        torch.cuda.synchronize(device)
        estimate = max(_time_batch(fns[name], operands, outs[name], p["min_batch"]), 1)
        batch[name] = max(p["min_batch"], min(p["max_batch"], p["target_batch_ns"] // estimate))
    samples = {name: [] for name in order}
    for r in range(p["rounds"]):
        for name in order if r % 2 == 0 else order[::-1]:
            samples[name].append(_time_batch(fns[name], operands, outs[name], batch[name]))
    stats = {}
    for name in order:
        s = sorted(samples[name])
        stats[name] = {
            "median_ns": _gemm._quantile(s, 0.5),
            "p25_ns": _gemm._quantile(s, 0.25),
            "p75_ns": _gemm._quantile(s, 0.75),
            "samples_ns": samples[name],
            "batch": batch[name],
        }
    return stats


def request(shape, layout="NT", precision="fp8_e4m3", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it: the layout, the
    precision, the shape fields, and whether both operands are contiguous."""
    _precision(precision)
    _gemm._dims(shape, layout)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


supported = _gemm.supported

# The C signature of a native entry (``abi: c``), one function per layout: ``a`` and ``b`` are
# dense row-major FP8 E4M3 device buffers, ``a_scale_inv`` and ``b_scale_inv`` each one fp32 on
# the device, ``out`` a preallocated bfloat16 ``[m, n]``. The work is enqueued on ``stream`` and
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
        if not all(
            isinstance(s, torch.Tensor) and s.numel() == 1 and s.dtype == torch.float32 for s in scales
        ):
            raise ValueError(f"{label}: a_scale_inv and b_scale_inv are one float32 each")
        if not a.is_cuda or any(t.device != a.device for t in (b, out, *scales)):
            raise ValueError(f"{label}: the operands, the scales and out are on one GPU")
        if a.dtype != fp8 or b.dtype != fp8 or out.dtype != torch.bfloat16:
            raise ValueError(f"{label}: a and b are float8_e4m3fn and out is bfloat16")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(f"{label}: a, b and out are contiguous")
        dims = dict(zip(a_fields, a.shape))
        if any(dims.setdefault(f, size) != size for f, size in zip(b_fields, b.shape)):
            raise ValueError(f"{label}: the shapes of a {tuple(a.shape)} and b {tuple(b.shape)} do not agree")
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
