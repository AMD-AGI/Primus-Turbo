###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 GEMM harness: ``out[m, n] = (a * sa) @ (b * sb).T`` with OCP MX block scales.

Kernel signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale, b, b_scale, out) -> None

``a`` ``[m, k]`` and ``b`` ``[n, k]`` are 2-D FP8 torch tensors on one
GPU; ``a_scale`` ``[m, k / 32]`` and ``b_scale`` ``[n, k / 32]`` are ``torch.float8_e8m0fnu``
tensors on the same GPU, one power of two per row and block of ``BLOCK`` (32) consecutive
elements along ``k``: the stored FP8 values of a block times ``2 ** (bits - 127)`` are the real
ones. ``k`` is a multiple of 32. ``out`` is bf16 or fp16, preallocated and overwritten. The kernel is
enqueued on torch's current stream and does not synchronize. Quantizing is not part of the
operator: the kernel gets operands that are MXFP8 already. One layout, NT.

The precision names the formats of ``a`` and ``b``: ``mxfp8_e4m3``, ``mxfp8_e5m2``, or
``mxfp8_e5m2xe4m3`` for an E5M2 ``a`` with an E4M3 ``b``, which the hybrid format gives the backward.

Correctness (``check``): the reference is the same product in fp64 from the same FP8 operands and
scales, so the quantization error is not in it and the bounds are those of a bf16 or fp16 result
(``gemm/_harness/gemm.py``); ``out`` is handed over filled with NaN between two guard regions
that must come back untouched.

Timing (``bench``): the protocol of ``gemm/_harness/gemm.py`` (``gemm-latency-v1``), with the
five arguments of this signature.

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests of the Cells of this operator to them.
"""

from primus_turbo.kernels.gemm._harness import gemm as _gemm

FIELDS = ("m", "n", "k")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
}
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
OUT_PRECISIONS = ("bf16", "fp16")  # the bounds are those of gemm.py for the output
PROTOCOL = {
    "name": "gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
BLOCK = 32  # elements along k that share one scale
FORMATS = ("e4m3", "e5m2")
FP8_MAX = {"e4m3": 448.0, "e5m2": 57344.0}  # the largest finite value
TOP_EXPONENT = {"e4m3": 8, "e5m2": 15}  # of the top binade
E8M0_BIAS = 127


def _precision(precision):
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, not {precision!r}")


def formats(precision):
    """``(format of a, format of b)`` of ``mxfp8_<a>`` or ``mxfp8_<a>x<b>``."""
    _precision(precision)
    names = precision.removeprefix("mxfp8_").split("x")
    return names[0], names[-1]


def _dtype(fmt):
    import torch

    return {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}[fmt]


def _out(out_precision):
    if out_precision not in OUT_PRECISIONS:
        raise ValueError(f"out is one of {list(OUT_PRECISIONS)}, not {out_precision!r}")
    return out_precision


def _shape(shape, layout):
    dims = _gemm._dims(shape, layout) if layout in LAYOUTS else None
    if dims is None:
        raise ValueError(f"layout must be one of {list(LAYOUTS)}, not {layout!r}")
    if shape["k"] % BLOCK:
        raise ValueError(f"k is a multiple of {BLOCK}, not {shape['k']}")
    return dims


def flops(shape):
    return _gemm.flops(shape)


def quantize(x, fmt="e4m3"):
    """``(x_fp8, scale)`` of a float ``[rows, k]``: per row and block of 32 the power of two that
    brings the block's largest magnitude into the top binade of the format (values above
    ``FP8_MAX`` saturate), as an E8M0 tensor ``[rows, k / 32]``, and the block divided by it, rounded."""
    import torch

    rows, k = x.shape
    blocks = x.reshape(rows, k // BLOCK, BLOCK)
    amax = blocks.abs().amax(dim=-1).clamp_min(2.0**-100)
    bits = (torch.floor(torch.log2(amax)) - TOP_EXPONENT[fmt] + E8M0_BIAS).clamp(0, 254)
    factor = torch.exp2(bits - E8M0_BIAS).unsqueeze(-1)
    q = (blocks / factor).clamp(-FP8_MAX[fmt], FP8_MAX[fmt]).reshape(rows, k).to(_dtype(fmt))
    return q, bits.to(torch.uint8).view(torch.float8_e8m0fnu)


def dequantize(x_fp8, scale):
    """The real values, in fp64, of an MXFP8 operand."""
    import torch

    factor = torch.exp2(scale.view(torch.uint8).double() - E8M0_BIAS)
    return x_fp8.double() * factor.repeat_interleave(BLOCK, dim=1)


def inputs(shape, layout="NT", precision="mxfp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale, b, b_scale)`` of one shape: normally distributed values whose
    magnitude varies from block to block, quantized per block. The same arguments give the same
    operands."""
    import torch

    fmt_a, fmt_b = formats(precision)
    device = torch.device("cuda" if device is None else device)
    a_dims, b_dims = _shape(shape, layout)
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1000003 + shape["m"] * 10007 + shape["n"] * 101 + shape["k"])

    def operand(dims, fmt):
        rows, k = dims
        x = torch.randn(dims, generator=g, device=device, dtype=torch.float32)
        spread = torch.randint(-3, 4, (rows, k // BLOCK), generator=g, device=device)
        return quantize(x * torch.exp2(spread.float()).repeat_interleave(BLOCK, dim=1), fmt)

    a, a_scale = operand(a_dims, fmt_a)
    b, b_scale = operand(b_dims, fmt_b)
    return a, a_scale, b, b_scale


def reference(a, a_scale, b, b_scale, layout="NT"):
    """``(a * sa) @ (b * sb).T`` in fp64 from the MXFP8 operands."""
    return dequantize(a, a_scale) @ dequantize(b, b_scale).T


def compare(out, ref, precision="mxfp8_e4m3", out_precision="bf16"):
    """The checks and metrics of one output against its reference."""
    _precision(precision)
    _out(out_precision)
    return _gemm.compare(out, ref, out_precision)


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", seed=20261222, device=None, out_precision="bf16"):
    """Run ``fn`` on the operands of ``shape`` and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    import torch

    _out(out_precision)
    operands = inputs(shape, layout, precision, seed, device)
    ref = reference(*operands, layout)
    m, n = shape["m"], shape["n"]
    device = operands[0].device
    buf, out = _gemm.guarded_out(m, n, out_precision, device)
    fn(*operands, out)
    torch.cuda.synchronize(device)
    checks, metrics = compare(out, ref, precision, out_precision)
    checks = {"guard_intact": _gemm.guard_intact(buf, m * n), **checks}
    _, again = _gemm.guarded_out(m, n, out_precision, device)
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


def bench(fns, shape, layout="NT", precision="mxfp8_e4m3", seed=7, device=None, out_precision="bf16"):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run.

    Returns ``{name: {"median_ns", "p25_ns", "p75_ns", "samples_ns", "batch"}}`` per call. Check the
    kernels first: this function does not look at what they compute."""
    import torch

    p = PROTOCOL
    operands = inputs(shape, layout, precision, seed, device)
    device = operands[0].device
    dtype = _gemm._dtype(_out(out_precision))
    outs = {name: torch.empty((shape["m"], shape["n"]), dtype=dtype, device=device) for name in fns}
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


def request(shape, layout="NT", precision="mxfp8_e4m3", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it: the layout, the
    precision, the shape fields, and whether both operands are contiguous."""
    _precision(precision)
    _shape(shape, layout)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


supported = _gemm.supported

# The C signature of a native entry (``abi: c``): ``a`` ``[m, k]`` and ``b`` ``[n, k]`` are dense
# row-major FP8 device buffers, ``a_scale`` ``[m, k / 32]`` and ``b_scale`` ``[n, k / 32]``
# dense row-major E8M0 device buffers, ``out`` a preallocated ``[m, n]``. ``a_format`` and
# ``b_format`` are indices into FORMATS, ``out_precision`` one into OUT_PRECISIONS. The work is
# enqueued on ``stream`` and not synchronized. Returns 0, 1 (an argument is wrong) or 2 (outside
# the contract), nothing written in either case, or another value for a failure at run time;
# ``error`` gets a message.
NATIVE_SIGNATURE = (
    "int32_t f(const void *a, const void *b, void *out, const void *a_scale, "
    "const void *b_scale, int64_t m, int64_t n, int64_t k, int32_t a_format, "
    "int32_t b_format, int32_t out_precision, void *stream, char *error, int64_t error_size)"
)


def bind_native(function, cell, name="entry"):
    """``fn(a, a_scale, b, b_scale, out)``, the kernel signature of this operator, for the C
    function of a Cell's native entry. The binding checks the tensors (``ValueError``, nothing
    written) and passes their addresses and torch's current stream. A nonzero status becomes
    ``ValueError`` (outside the contract) or ``RuntimeError`` (a failure)."""
    import ctypes

    import torch

    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3
    function.argtypes += [ctypes.c_int32] * 3 + [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
    label = f"{cell.kernel_id} (NT)"
    e8m0, error_size = torch.float8_e8m0fnu, 512
    operands = {}  # (dtype of a, dtype of b) -> their codes
    for precision in cell.precisions:
        fmt_a, fmt_b = formats(precision)
        operands[_dtype(fmt_a), _dtype(fmt_b)] = (FORMATS.index(fmt_a), FORMATS.index(fmt_b))
    results = {_gemm._dtype(p): code for code, p in enumerate(OUT_PRECISIONS)}

    def fn(a, a_scale, b, b_scale, out):
        tensors = (a, b, out, a_scale, b_scale)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b, out and the two scales are 2-D torch tensors")
        if not a.is_cuda or any(t.device != a.device for t in tensors):
            raise ValueError(f"{label}: the operands, the scales and out are on one GPU")
        codes, result = operands.get((a.dtype, b.dtype)), results.get(out.dtype)
        if codes is None or result is None:
            raise ValueError(f"{label}: takes {list(cell.precisions)} into {list(OUT_PRECISIONS)}")
        if a_scale.dtype != e8m0 or b_scale.dtype != e8m0:
            raise ValueError(f"{label}: a_scale and b_scale are float8_e8m0fnu")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(f"{label}: a, b, out and the two scales are contiguous")
        (m, k), n = a.shape, b.shape[0]
        if b.shape[1] != k or k % BLOCK or min(m, n, k) < 1:
            raise ValueError(f"{label}: a is [m, k] and b [n, k] with k a multiple of {BLOCK}")
        if tuple(a_scale.shape) != (m, k // BLOCK) or tuple(b_scale.shape) != (n, k // BLOCK):
            raise ValueError(f"{label}: a_scale is [m, k / {BLOCK}] and b_scale [n, k / {BLOCK}]")
        if tuple(out.shape) != (m, n):
            raise ValueError(f"{label}: out is [m, n] = [{m}, {n}], not {tuple(out.shape)}")
        error = ctypes.create_string_buffer(error_size)

        def call():
            return function(
                a.data_ptr(), b.data_ptr(), out.data_ptr(), a_scale.data_ptr(), b_scale.data_ptr(),
                m, n, k, *codes, result, torch.cuda.current_stream(a.device).cuda_stream, error, error_size,
            )  # fmt: skip

        if torch.cuda.current_device() == a.device.index:
            status = call()
        else:  # the C function works on the calling thread's current device
            with torch.cuda.device(a.device):
                status = call()
        if status:
            message = f"{label}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status in (1, 2) else RuntimeError(message)

    fn.__name__ = "gemm_mxfp8_nt"
    return fn
