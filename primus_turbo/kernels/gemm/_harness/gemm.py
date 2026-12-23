###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GEMM harness for Kernel Cells: ``out[m, n] = op(a) @ op(b)``, in and out in one precision.

Kernel signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, b, out) -> None

``a``, ``b`` and ``out`` are 2-D torch tensors on one GPU, of the dtype of the precision, with the
shapes of the layout (``LAYOUTS``); ``out`` is preallocated and overwritten. The kernel is enqueued
on torch's current stream and does not synchronize.

Correctness (``check``): the reference is the same product computed in fp64 from the same inputs.
Every element must be finite and within ``rtol * |ref| + atol_rms_fraction * rms(ref)`` of it, and
the signal-to-noise ratio of the whole output must reach ``min_snr_db``. ``out`` is handed to the
kernel filled with NaN, so an element that is not written fails, between two guard regions that
must come back untouched. Whether a second call gives the same bits is recorded, not required.

Timing (``bench``, protocol ``gemm-latency-v1``): back-to-back calls from Python on one stream,
with reused inputs; device-side events around batches of about 2 ms (3 to 200 calls) after 5
warmup calls; 9 rounds, the kernels interleaved and their order reversed every round; median, p25
and p75 per call in integer nanoseconds. The time includes the Python launch. Numbers are only
comparable within one call of ``bench``.

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests of the GEMM Cells to them.
"""

import math

FIELDS = ("m", "n", "k")
# The shapes of a and b for an [m, n] output.
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
    "NN": {"a": ("m", "k"), "b": ("k", "n")},  # out = a @ b
    "TN": {"a": ("k", "m"), "b": ("k", "n")},  # out = a.T @ b
}
PRECISIONS = ("bf16", "fp16", "fp32")
# A bf16 result carries 8 significant bits and an fp16 result 11; the bounds leave about 4 ulp for
# the rounding of the result and the order of the fp32 accumulation. An fp32 result is the fp32
# accumulation itself: its bound is for the rounding of up to 16384 products in any order.
TOLERANCE = {
    "bf16": {"rtol": 1 / 128, "atol_rms_fraction": 1 / 128, "min_snr_db": 40.0},
    "fp16": {"rtol": 1 / 1024, "atol_rms_fraction": 1 / 1024, "min_snr_db": 58.0},
    "fp32": {"rtol": 1 / 16384, "atol_rms_fraction": 1 / 16384, "min_snr_db": 90.0},
}
PROTOCOL = {
    "name": "gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
GUARD = 4096  # elements on each side of the output
# Per precision: the bits of a guard element (a NaN payload no kernel computes) and of an output
# element before the kernel runs (a quiet NaN).
_GUARD_BITS = {"bf16": 0x7FA5, "fp16": 0x7FA5, "fp32": 0x7FA5A5A5}
_QUIET_NAN = {"bf16": 0x7FC0, "fp16": 0x7E00, "fp32": 0x7FC00000}


def _dtype_name(precision):
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, not {precision!r}")
    return precision


def _dtype(precision):
    import torch

    _dtype_name(precision)
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def _bits(precision):
    """The integer dtype with the element size of the precision."""
    import torch

    return torch.int32 if precision == "fp32" else torch.int16


def _dims(shape, layout):
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {list(LAYOUTS)}, not {layout!r}")
    if sorted(shape) != sorted(FIELDS) or not all(isinstance(shape[f], int) and shape[f] > 0 for f in FIELDS):
        raise ValueError(f"a GEMM shape gives a positive integer for each of {list(FIELDS)}, not {shape!r}")
    return ([shape[f] for f in LAYOUTS[layout][operand]] for operand in ("a", "b"))


REQUEST_FIELDS = ("layout", "precision", *FIELDS, "contiguous")


def request(shape, layout="NT", precision="bf16", contiguous=True):
    """One GEMM call without its data, as a Cell's ``supports`` function receives it: the layout,
    the precision, the shape fields, and whether both operands are contiguous."""
    _dims(shape, layout)
    _dtype_name(precision)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


def supported(cell, request):
    """Whether ``cell`` is a candidate for ``request``: it declares the layout and the precision,
    its ``shapes`` cover the shape, and its ``supports`` function, if it has one, agrees. Reads
    the manifest and that function only: no framework and no GPU."""
    from primus_turbo import kernels

    if request["layout"] not in cell.layouts or request["precision"] not in cell.precisions:
        return False
    if not cell.covers({field: request[field] for field in FIELDS}):
        return False
    supports = kernels.supports(cell)
    return supports is None or bool(supports(request))


def check_supports(cell, entry, requests):
    """A Cell's answers against what its kernel does: for each request, ``supported`` must be
    true exactly when the entry takes a call of that request, and false exactly when it refuses
    it (``ValueError``). ``entry`` is the callable, or one per layout. Raises ``AssertionError``
    naming the requests where the two disagree."""
    import torch

    wrong = []
    for item in requests:
        shape = {field: item[field] for field in FIELDS}
        try:
            a, b = inputs(shape, item["layout"], item["precision"])
        except ValueError:  # a precision or layout the operator does not have
            assert not supported(cell, item), f"{cell.kernel_id} supports {item}"
            continue
        if not item["contiguous"]:  # the same values behind a stride of 2
            wide = torch.zeros((a.shape[0], 2 * a.shape[1]), dtype=a.dtype, device=a.device)
            wide[:, ::2] = a
            a = wide[:, ::2]
        out = torch.empty((shape["m"], shape["n"]), dtype=a.dtype, device=a.device)
        call = entry[item["layout"]] if isinstance(entry, dict) else entry
        try:
            call(a, b, out)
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
    a, b = a.double(), b.double()
    if layout == "NT":
        return a @ b.t()
    if layout == "NN":
        return a @ b
    if layout == "TN":
        return a.t() @ b
    raise ValueError(f"layout must be one of {list(LAYOUTS)}, not {layout!r}")


def _sci(x):
    return "nan" if x != x else f"{x:.6e}"


def compare(out, ref, precision="bf16"):
    """The checks and metrics of one output against its reference (``reference(a, b, layout)``)."""
    import torch

    tolerance = TOLERANCE[precision]
    got = out.double()
    nonfinite = int((~torch.isfinite(got)).sum())
    err = got - ref
    rms_ref = float(ref.pow(2).mean().sqrt())
    if nonfinite:
        rms_err, violations, max_abs_err = math.inf, out.numel(), math.inf
    else:
        rms_err = float(err.pow(2).mean().sqrt())
        bound = tolerance["rtol"] * ref.abs() + tolerance["atol_rms_fraction"] * rms_ref
        violations, max_abs_err = int((err.abs() > bound).sum()), float(err.abs().max())
    if rms_err == 0:
        snr = math.inf
    elif rms_err == math.inf or rms_ref == 0:
        snr = -math.inf
    else:
        snr = 20 * math.log10(rms_ref / rms_err)
    checks = {
        "all_finite": nonfinite == 0,
        "elementwise_bound": violations == 0,
        "snr": snr >= tolerance["min_snr_db"],
    }
    metrics = {
        "elements": out.numel(),
        "nonfinite": nonfinite,
        "violations": violations,
        "snr_db": _sci(snr),
        "max_abs_err": _sci(max_abs_err),
        "rms_err_over_rms_ref": _sci(rms_err / rms_ref if rms_ref else math.inf),
    }
    return checks, metrics


def guarded_out(m, n, precision="bf16", device=None):
    """``(buffer, out)``: an [m, n] output filled with NaN inside a buffer with a guard region on
    each side. Give ``out`` to a kernel, then ask ``guard_intact(buffer, m * n)``."""
    import torch

    device = torch.device("cuda" if device is None else device)
    buf = torch.full((m * n + 2 * GUARD,), _GUARD_BITS[precision], dtype=_bits(precision), device=device)
    buf[GUARD : GUARD + m * n] = _QUIET_NAN[precision]
    return buf, buf[GUARD : GUARD + m * n].view(_dtype(precision)).view(m, n)


def guard_intact(buf, elements):
    bits = _GUARD_BITS["fp32" if buf.element_size() == 4 else "bf16"]
    return bool((buf[:GUARD] == bits).all() and (buf[GUARD + elements :] == bits).all())


def check(fn, shape, layout="NT", precision="bf16", seed=20261222, device=None):
    """Run ``fn`` on the operands of ``shape`` and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    import torch

    a, b = inputs(shape, layout, precision, seed, device)
    ref = reference(a, b, layout)
    m, n = shape["m"], shape["n"]
    buf, out = guarded_out(m, n, precision, a.device)
    fn(a, b, out)
    torch.cuda.synchronize(a.device)
    checks, metrics = compare(out, ref, precision)
    checks = {"guard_intact": guard_intact(buf, m * n), **checks}
    _, again = guarded_out(m, n, precision, a.device)
    fn(a, b, again)
    torch.cuda.synchronize(a.device)
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "metrics": metrics,
        "observations": {
            "bitwise_repeatable": bool(torch.equal(out.view(_bits(precision)), again.view(_bits(precision))))
        },
    }


def _time_batch(fn, a, b, out, calls):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        fn(a, b, out)
    end.record()
    end.synchronize()
    return int(start.elapsed_time(end) * 1e6 / calls)


def _quantile(ordered, fraction):
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def bench(fns, shape, layout="NT", precision="bf16", seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run.

    Returns ``{name: {"median_ns", "p25_ns", "p75_ns", "samples_ns", "batch"}}`` per call. Check the
    kernels first: this function does not look at what they compute."""
    import torch

    p = PROTOCOL
    a, b = inputs(shape, layout, precision, seed, device)
    dtype = _dtype(precision)
    outs = {name: torch.empty((shape["m"], shape["n"]), dtype=dtype, device=a.device) for name in fns}
    order, batch = sorted(fns), {}
    for name in order:
        for _ in range(p["warmup_calls"]):
            fns[name](a, b, outs[name])
        torch.cuda.synchronize(a.device)
        estimate = max(_time_batch(fns[name], a, b, outs[name], p["min_batch"]), 1)
        batch[name] = max(p["min_batch"], min(p["max_batch"], p["target_batch_ns"] // estimate))
    samples = {name: [] for name in order}
    for r in range(p["rounds"]):
        for name in order if r % 2 == 0 else order[::-1]:
            samples[name].append(_time_batch(fns[name], a, b, outs[name], batch[name]))
    stats = {}
    for name in order:
        s = sorted(samples[name])
        stats[name] = {
            "median_ns": _quantile(s, 0.5),
            "p25_ns": _quantile(s, 0.25),
            "p75_ns": _quantile(s, 0.75),
            "samples_ns": samples[name],
            "batch": batch[name],
        }
    return stats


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
STATUS_BAD_ARGUMENT, STATUS_OUT_OF_CONTRACT = 1, 2
NATIVE_SIGNATURE = (
    "int32_t f(const void *a, const void *b, void *out, int64_t m, int64_t n, int64_t k, "
    "int32_t precision, void *stream, char *error, int64_t error_size)"
)
_ERROR_SIZE = 512


def bind_native(function, cell, name="entry"):
    """``fn(a, b, out)``, the GEMM kernel signature, for the C function of a Cell's native entry.

    The binding does what a C function cannot ask a framework: it takes the layout from the entry
    name (or the Cell's only layout), checks that the operands are dense 2-D tensors of one of the
    Cell's precisions on one GPU with agreeing shapes (``ValueError``, nothing written), and passes
    their addresses and torch's current stream. A nonzero status becomes ``ValueError`` (the
    request is outside the contract, nothing was written) or ``RuntimeError`` (a failure)."""
    import ctypes

    import torch

    layouts = {layout.lower(): layout for layout in cell.layouts}
    layout = layouts.get(name) if len(layouts) > 1 else next(iter(layouts.values()), None)
    if layout not in LAYOUTS:
        raise ValueError(f"{cell.kernel_id}: entry {name} names no layout of {list(LAYOUTS)}")
    codes = {_dtype(p): PRECISIONS.index(p) for p in cell.precisions}
    a_fields, b_fields = LAYOUTS[layout]["a"], LAYOUTS[layout]["b"]
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_int32, ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    label = f"{cell.kernel_id} ({layout})"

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
        dims = dict(zip(a_fields, a.shape))
        if any(dims.setdefault(f, size) != size for f, size in zip(b_fields, b.shape)):
            raise ValueError(f"{label}: the shapes of a {tuple(a.shape)} and b {tuple(b.shape)} do not agree")
        if tuple(out.shape) != (dims["m"], dims["n"]) or min(dims.values()) < 1:
            raise ValueError(f"{label}: out is [m, n] = [{dims['m']}, {dims['n']}], not {tuple(out.shape)}")
        error = ctypes.create_string_buffer(_ERROR_SIZE)

        def call():
            return function(
                a.data_ptr(), b.data_ptr(), out.data_ptr(), dims["m"], dims["n"], dims["k"],
                codes[a.dtype], torch.cuda.current_stream(a.device).cuda_stream, error, _ERROR_SIZE,
            )  # fmt: skip

        if torch.cuda.current_device() == a.device.index:
            status = call()
        else:  # the C function works on the calling thread's current device
            with torch.cuda.device(a.device):
                status = call()
        if status:
            refused = status in (STATUS_BAD_ARGUMENT, STATUS_OUT_OF_CONTRACT)
            message = f"{label}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if refused else RuntimeError(message)

    fn.__name__ = f"gemm_{layout.lower()}"
    return fn
