###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the dense GEMM harnesses share: the forms of a call, the guarded output, the check of a kernel against a
reference, the timing, and the call of a native entry. Not a harness itself: the contracts are the modules beside it.

Every entry is called as ``fn(*operands, out, **form)``. ``form`` holds the fields of the harness's ``TAKES`` in which a
call differs from the default form, so a kernel, or a baseline, that has only the default one takes no keywords. ``out``
is not among them: the entry sees the dtype of the tensor.

A check hands ``out`` over filled with NaN, or for a call that adds to it with random values, between two guard regions
that must come back untouched, and compares it with an fp64 reference: every element finite and within ``rtol * |ref| +
atol_rms_fraction * rms(ref)``, the signal-to-noise ratio of the whole output at least ``min_snr_db``. Whether a second
call gives the same bits is recorded, not required.

Timing, protocol ``gemm-latency-v1``: back-to-back calls from Python on one stream, with reused inputs; device-side
events around batches of about 2 ms (3 to 200 calls) after 5 warmup calls; 9 rounds, the kernels interleaved and their
order reversed every round; median, p25 and p75 per call in integer nanoseconds. The time includes the Python launch.
Numbers are only comparable within one call of ``bench``.
"""

import functools
import math

# By the precision of the output. A bf16 result carries 8 significant bits and an fp16 result 11; the bounds leave about
# 4 ulp for the rounding of the result and the order of the fp32 accumulation. An fp32 result is the fp32 accumulation
# itself: its bound is for the rounding of up to 16384 products in any order.
TOLERANCE = {
    "bf16": {"rtol": 1 / 128, "atol_rms_fraction": 1 / 128, "min_snr_db": 40.0},
    "fp16": {"rtol": 1 / 1024, "atol_rms_fraction": 1 / 1024, "min_snr_db": 58.0},
    "fp32": {"rtol": 1 / 16384, "atol_rms_fraction": 1 / 16384, "min_snr_db": 90.0},
}
# Of FP8 operands: the matrix instructions round their products, so an fp32 sum of them is not accurate to fp32.
FP8_TOLERANCE = {**TOLERANCE, "fp32": TOLERANCE["fp16"]}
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


def dtype(precision):
    import torch

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {list(dtypes)}, not {precision!r}")
    return dtypes[precision]


def bits(precision):
    """The integer dtype with the element size of the precision."""
    import torch

    return torch.int32 if precision == "fp32" else torch.int16


# ---- the forms of a call ----


def form_of(form, takes):
    """``form`` with the default of every field of ``takes`` that it leaves out."""
    form = dict(form or {})
    for field, value in form.items():
        if field not in takes or value not in takes[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {takes}")
    return {**{field: values[0] for field, values in takes.items()}, **form}


def arguments(form, takes):
    """The keyword arguments of an entry for a form: the fields that differ from the default one, but for ``out``."""
    return {f: v for f, v in form_of(form, takes).items() if f != "out" and v != takes[f][0]}


# ---- check ----


def _sci(x):
    return "nan" if x != x else f"{x:.6e}"


def compare(out, ref, tolerance):
    """The checks and metrics of one output against its reference."""
    import torch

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


def guarded_out(m, n, precision="bf16", device=None, fill=None):
    """``(buffer, out)``: an [m, n] output inside a buffer with a guard region on each side, filled with NaN or with the
    values of ``fill``. Give ``out`` to a kernel, then ask ``guard_intact(buffer, m * n)``."""
    import torch

    device = torch.device("cuda" if device is None else device)
    buf = torch.full((m * n + 2 * GUARD,), _GUARD_BITS[precision], dtype=bits(precision), device=device)
    buf[GUARD : GUARD + m * n] = _QUIET_NAN[precision]
    out = buf[GUARD : GUARD + m * n].view(dtype(precision)).view(m, n)
    if fill is not None:
        out.copy_(fill)
    return buf, out


def guard_intact(buf, elements):
    guard = _GUARD_BITS["fp32" if buf.element_size() == 4 else "bf16"]
    return bool((buf[:GUARD] == guard).all() and (buf[GUARD + elements :] == guard).all())


def check(fn, operands, ref, out_precision, form, takes, tolerance=TOLERANCE, seed=0):
    """Run ``fn(*operands, out, **form)`` twice and compare with ``ref``, the product in fp64 before it is transposed or
    added; the result of a harness ``check``. An exception of the kernel propagates."""
    import torch

    form, device, old = form_of(form, takes), operands[0].device, None
    if form.get("trans_c"):
        ref = ref.T
    m, n = ref.shape
    if form.get("write") == "add":
        g = torch.Generator(device=device)
        g.manual_seed(seed * 7919 + m * 101 + n)
        scale = float(ref.pow(2).mean().sqrt())
        old = (torch.randn((m, n), generator=g, device=device) * scale).to(dtype(out_precision))
        ref = ref + old.double()
    runs, more = [], arguments(form, takes)
    for _ in range(2):
        buf, out = guarded_out(m, n, out_precision, device, old)
        fn(*operands, out, **more)
        torch.cuda.synchronize(device)
        runs.append((guard_intact(buf, m * n), out))
    checks, metrics = compare(runs[0][1], ref, tolerance[out_precision])
    checks = {"guard_intact": all(intact for intact, _ in runs), **checks}
    same = torch.equal(*(out.view(bits(out_precision)) for _, out in runs))
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "metrics": metrics,
        "observations": {"bitwise_repeatable": bool(same)},
    }


# ---- bench ----


def _time_batch(fn, operands, out, calls):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        fn(*operands, out)
    end.record()
    end.synchronize()
    return int(start.elapsed_time(end) * 1e6 / calls)


def _quantile(ordered, fraction):
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def bench(fns, operands, shape, out_precision, form, takes, protocol):
    """Time the kernels ``{name: fn}`` on ``operands``, in one form, in one interleaved run.

    Returns ``{name: {"median_ns", "p25_ns", "p75_ns", "samples_ns", "batch"}}`` per call. Check the
    kernels first: this function does not look at what they compute."""
    import torch

    p, device, form = protocol, operands[0].device, form_of(form, takes)
    more = arguments(form, takes)
    calls = {name: functools.partial(fn, **more) if more else fn for name, fn in fns.items()}
    dims = (shape["n"], shape["m"]) if form.get("trans_c") else (shape["m"], shape["n"])
    outs = {name: torch.zeros(dims, dtype=dtype(out_precision), device=device) for name in fns}
    order, batch = sorted(fns), {}
    for name in order:
        for _ in range(p["warmup_calls"]):
            calls[name](*operands, outs[name])
        torch.cuda.synchronize(device)
        estimate = max(_time_batch(calls[name], operands, outs[name], p["min_batch"]), 1)
        batch[name] = max(p["min_batch"], min(p["max_batch"], p["target_batch_ns"] // estimate))
    samples = {name: [] for name in order}
    for r in range(p["rounds"]):
        for name in order if r % 2 == 0 else order[::-1]:
            samples[name].append(_time_batch(calls[name], operands, outs[name], batch[name]))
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


# ---- requests ----


def dims_of(shape, layout, layouts, fields):
    """The shapes of ``a`` and of ``b``; ValueError for a shape or a layout the harness does not define."""
    if layout not in layouts:
        raise ValueError(f"layout must be one of {list(layouts)}, not {layout!r}")
    if sorted(shape) != sorted(fields) or not all(isinstance(shape[f], int) and shape[f] > 0 for f in fields):
        raise ValueError(f"a GEMM shape gives a positive integer for each of {list(fields)}, not {shape!r}")
    return [[shape[f] for f in layouts[layout][operand]] for operand in ("a", "b")]


def supported(cell, request, fields, takes):
    """Whether ``cell`` is a candidate for ``request``: it declares the layout, the precision and the form, its ``shapes``
    cover the shape, and its ``supports`` function, if it has one, agrees. Reads the manifest and that function only:
    no framework and no GPU."""
    from primus_turbo import kernels

    if request["layout"] not in cell.layouts or request["precision"] not in cell.precisions:
        return False
    if not all(request[f] in cell.takes.get(f, values[:1]) for f, values in takes.items()):
        return False
    if not cell.covers({field: request[field] for field in fields}):
        return False
    supports = kernels.supports(cell)
    return supports is None or bool(supports(request))


# ---- native entries ----

STATUS_BAD_ARGUMENT, STATUS_OUT_OF_CONTRACT = 1, 2
ERROR_SIZE = 512


def native_layout(cell, name, layouts):
    """The layout of a native entry: the one it is named after, or the Cell's only one."""
    named = {layout.lower(): layout for layout in cell.layouts}
    layout = named.get(name) if len(named) > 1 else next(iter(named.values()), None)
    if layout not in layouts:
        raise ValueError(f"{cell.kernel_id}: entry {name} names no layout of {list(layouts)}")
    return layout


def native_dims(label, fields_a, fields_b):
    """``dims(a, b, out) -> (m, n, k)`` for operands whose dimensions are ``fields_a`` and ``fields_b``; ValueError when the
    shapes do not agree. What does not change from call to call is worked out here, once: a small GEMM takes 10 us."""
    a_m, a_k = fields_a.index("m"), fields_a.index("k")
    b_n, b_k = fields_b.index("n"), fields_b.index("k")

    def dims(a, b, out):
        of_a, of_b = a.shape, b.shape
        m, n, k = of_a[a_m], of_b[b_n], of_a[a_k]
        if of_b[b_k] != k:
            raise ValueError(f"{label}: the shapes of a {tuple(of_a)} and b {tuple(of_b)} do not agree")
        if out.shape != (m, n) or min(m, n, k) < 1:
            raise ValueError(f"{label}: out is [m, n] = [{m}, {n}], not {tuple(out.shape)}")
        return m, n, k

    return dims


def native_call(label, function):
    """``call(device, *arguments)``: the C function with these arguments, torch's current stream on the device and an error
    buffer, on the GPU of the operands. Status 1 (an argument is wrong) and 2 (outside the contract) become
    ``ValueError``: nothing was written. Any other but 0 is a failure at run time (``RuntimeError``)."""
    import ctypes

    import torch

    current_device, current_stream = torch.cuda.current_device, torch.cuda.current_stream
    error_buffer = ctypes.create_string_buffer

    def call(device, *arguments):
        error = error_buffer(ERROR_SIZE)
        if current_device() == device.index:
            status = function(*arguments, current_stream(device).cuda_stream, error, ERROR_SIZE)
        else:  # the C function works on the calling thread's current device
            with torch.cuda.device(device):
                status = function(*arguments, current_stream(device).cuda_stream, error, ERROR_SIZE)
        if status:
            refused = status in (STATUS_BAD_ARGUMENT, STATUS_OUT_OF_CONTRACT)
            message = f"{label}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if refused else RuntimeError(message)

    return call
