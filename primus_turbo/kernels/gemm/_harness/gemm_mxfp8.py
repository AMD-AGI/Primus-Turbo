###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 GEMM harness: ``out[m, n] = (a * sa) @ (b * sb).T`` with OCP MX block scales.

A Cell has one entry (``frameworks: [pytorch]``, ``abi: python``)::

    run(a, a_scale, b, b_scale, out, *, operand_format="row_major", write="overwrite") -> None

``a`` ``[m, k]`` and ``b`` ``[n, k]`` are 2-D FP8 torch tensors on one GPU; ``a_scale`` and ``b_scale`` are
``torch.float8_e8m0fnu`` tensors on the same GPU, one power of two per row and block of 32 consecutive elements along
``k``: the stored FP8 values of a block times ``2 ** (bits - 127)`` are the real ones. ``k`` is a multiple of 32.
``out`` is preallocated. The kernel is enqueued on torch's current stream and does not synchronize. Quantizing is not
part of the operator: the kernel gets operands that are MXFP8 already. One layout, NT.

The precision names the formats of ``a`` and ``b``: ``mxfp8_e4m3``, ``mxfp8_e5m2``, or
``mxfp8_e5m2xe4m3`` for an E5M2 ``a`` with an E4M3 ``b``, which the hybrid format gives the backward.

The forms of a call are ``TAKES``, the default of each field first; how a Cell declares and is held to them is said
in ``gemm.py``:

``operand_format``  how the operands are stored, defined in ``primus_turbo/common/operand_format/mx.py``; a key of its
                    own in the manifest. ``row_major``: scales ``[rows, k / 32]``. ``block16``: codes in 16x16 blocks
                    and packed scales, ``n`` a multiple of 16 and ``k`` of 128; the rows of ``a`` past ``m`` in its
                    last block must not change the result; ``a``, ``b`` and ``out`` start at a multiple of 16 bytes
``write``           ``overwrite``: every element of ``out`` is replaced; ``add``: ``out = round(out + fp32 product)``
``out``             its dtype. Not an argument: the entry sees the tensor

The reference is the same product in fp64 from the row-major FP8 operands and scales, before they are packed, so the
quantization error is not in it. Checks, bounds and timing are those of ``_dense.py``; an fp32 ``out`` is held to the
bounds of fp16: the scaled dot products of the hardware round, so the sum is not accurate to fp32. ``block16`` operands
are checked twice, with the storage their quantizers allocate after them and without it, and the rows past ``m`` hold NaN.

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests and the entries of the Cells of this contract to them.
"""

from primus_turbo.common.operand_format import mx
from primus_turbo.kernels.gemm._harness import _dense, _fp8
from primus_turbo.kernels.gemm._harness import gemm as _gemm

FIELDS = ("m", "n", "k")
OPERANDS = ("a", "a_scale", "b", "b_scale", "out")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
}
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
TAKES = {
    "operand_format": ("row_major", "block16"),
    "write": ("overwrite", "add"),
    "out": ("bf16", "fp16", "fp32"),
}
# (m, n, k): whole tiles; edges in m and n with k an odd multiple of 128; k much longer than the output; k that is no
# multiple of 128
REQUIRED = ((256, 512, 1024), (1000, 784, 1152), (128, 256, 8192), (512, 256, 1056))
REQUIRED_FORMS = ((256, 512, 1024), (1000, 784, 1152))
TOLERANCE = _dense.FP8_TOLERANCE  # by the precision of out
PROTOCOL = _dense.PROTOCOL
BLOCK = mx.MX_BLOCK  # elements along k that share one scale
FORMATS = ("e4m3", "e5m2")
FP8_MAX = {"e4m3": 448.0, "e5m2": 57344.0}  # the largest finite value
TOP_EXPONENT = {"e4m3": 8, "e5m2": 15}  # of the top binade
E8M0_BIAS = 127


def formats(precision):
    """``(format of a, format of b)`` of ``mxfp8_<a>`` or ``mxfp8_<a>x<b>``."""
    return _fp8.formats(precision, PRECISIONS)


def _dtype(fmt):
    import torch

    return {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}[fmt]


def _shape(shape, layout, operand_format=mx.ROW_MAJOR):
    dims = _dense.dims_of(shape, layout, LAYOUTS, FIELDS)
    n_step, k_step = (mx.BLOCK, mx.K_STEP) if operand_format == mx.BLOCK16 else (1, BLOCK)
    if shape["n"] % n_step or shape["k"] % k_step:
        raise ValueError(
            f"{operand_format}: n is a multiple of {n_step} and k of {k_step}, not {shape['n']} and {shape['k']}"
        )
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
    """The real values, in fp64, of a row-major MXFP8 operand."""
    import torch

    factor = torch.exp2(scale.view(torch.uint8).double() - E8M0_BIAS)
    return x_fp8.double() * factor.repeat_interleave(BLOCK, dim=1)


def inputs(shape, layout="NT", precision="mxfp8_e4m3", seed=0, device=None):
    """The row-major operands ``(a, a_scale, b, b_scale)`` of one shape: normally distributed values whose
    magnitude varies from block to block, quantized per block. The same arguments give the same
    operands. ``stored`` gives them in another format."""
    import torch

    g, device = _fp8.seeded(shape, seed, device)

    def operand(dims, fmt):
        rows, k = dims
        x = torch.randn(dims, generator=g, device=device, dtype=torch.float32)
        spread = torch.randint(-3, 4, (rows, k // BLOCK), generator=g, device=device)
        return quantize(x * torch.exp2(spread.float()).repeat_interleave(BLOCK, dim=1), fmt)

    operands = []
    for dims, fmt in zip(_shape(shape, layout), formats(precision)):
        operands += operand(dims, fmt)
    return tuple(operands)


def stored(operands, operand_format, slack=mx.SLACK):
    """Row-major ``(a, a_scale, b, b_scale)`` as ``operand_format`` stores them, ``slack`` bytes after the codes."""
    if operand_format == mx.ROW_MAJOR:
        return operands
    a, a_scale, b, b_scale = operands
    return mx.pack_codes(a, slack), mx.pack_scales(a_scale), mx.pack_codes(b, slack), mx.pack_scales(b_scale)


def reference(a, a_scale, b, b_scale, layout="NT"):
    """``(a * sa) @ (b * sb).T`` in fp64 from the row-major operands."""
    return dequantize(a, a_scale) @ dequantize(b, b_scale).T


def compare(out, ref, precision="bf16"):
    """The checks and metrics of one output of ``precision`` against its reference."""
    return _dense.compare(out, ref, TOLERANCE[precision])


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", form=None, seed=20261222, device=None):
    """Run ``fn`` on the operands of ``shape``, in one form, and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    whole = _dense.form_of(form, TAKES)
    _shape(shape, layout, whole["operand_format"])
    operands = inputs(shape, layout, precision, seed, device)
    ref, results = reference(*operands, layout), []
    for slack in (mx.SLACK, 0) if whole["operand_format"] == mx.BLOCK16 else (0,):
        given = stored(operands, whole["operand_format"], slack)
        results.append(_dense.check(fn, given, ref, whole["out"], form, TAKES, TOLERANCE, seed))
    result = results[0]
    if len(results) > 1:
        checks = {f"no_slack.{name}": ok for name, ok in results[1]["checks"].items()}
        result["checks"].update(checks)
        result["status"] = "pass" if all(result["checks"].values()) else "fail"
    return result


def bench(fns, shape, layout="NT", precision="mxfp8_e4m3", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run (``_dense.bench``)."""
    whole = _dense.form_of(form, TAKES)
    _shape(shape, layout, whole["operand_format"])
    operands = stored(inputs(shape, layout, precision, seed, device), whole["operand_format"])
    return _dense.bench(fns, operands, shape, whole["out"], form, TAKES, PROTOCOL)


def request(shape, layout="NT", precision="mxfp8_e4m3", contiguous=True, form=None):
    """One call without its data, as a Cell's ``supports`` function receives it: the layout, the
    precision, the shape fields, whether both operands are contiguous, and the fields of its form."""
    formats(precision)
    form = _dense.form_of(form, TAKES)
    _shape(shape, layout, form["operand_format"])
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous), **form}


def supported(cell, request):
    return _dense.supported(cell, request, FIELDS, TAKES)


# The C signature of a native entry (``abi: c``): ``a`` ``[m, k]`` and ``b`` ``[n, k]`` are dense
# row-major FP8 device buffers, ``a_scale`` ``[m, k / 32]`` and ``b_scale`` ``[n, k / 32]``
# dense row-major E8M0 device buffers, ``out`` a preallocated ``[m, n]``. ``a_format`` and
# ``b_format`` are indices into FORMATS, ``out_precision`` one into NATIVE_OUT. The work is
# enqueued on ``stream`` and not synchronized. Returns 0, 1 (an argument is wrong) or 2 (outside
# the contract), nothing written in either case, or another value for a failure at run time;
# ``error`` gets a message.
NATIVE_SIGNATURE = (
    "int32_t f(const void *a, const void *b, void *out, const void *a_scale, "
    "const void *b_scale, int64_t m, int64_t n, int64_t k, int32_t a_format, "
    "int32_t b_format, int32_t out_precision, void *stream, char *error, int64_t error_size)"
)
NATIVE_OUT = ("bf16", "fp16")


def bind_native(function, cell, name="entry"):
    """``fn(a, a_scale, b, b_scale, out)``, the kernel signature of this contract for row-major operands and an ``out``
    that is overwritten, for the C function of a Cell's native entry. The binding checks the tensors (``ValueError``,
    nothing written) and passes their addresses and torch's current stream (``_dense.native_call``)."""
    import ctypes

    import torch

    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 3
    function.argtypes += [ctypes.c_int32] * 3 + [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
    layout, e8m0 = _dense.native_layout(cell, name, LAYOUTS), torch.float8_e8m0fnu
    label = f"{cell.kernel_id} ({layout})"
    codes = {}  # (dtype of a, dtype of b) -> their codes
    for precision in cell.precisions:
        fmt_a, fmt_b = formats(precision)
        codes[_dtype(fmt_a), _dtype(fmt_b)] = (FORMATS.index(fmt_a), FORMATS.index(fmt_b))
    written = [p for p in NATIVE_OUT if p in cell.takes.get("out", TAKES["out"][:1])]
    results = {_dense.dtype(p): NATIVE_OUT.index(p) for p in written}
    dims_of = _dense.native_dims(label, LAYOUTS[layout]["a"], LAYOUTS[layout]["b"])
    call = _dense.native_call(label, function)

    def fn(a, a_scale, b, b_scale, out):
        tensors = (a, b, out, a_scale, b_scale)
        if not all(isinstance(t, torch.Tensor) and t.dim() == 2 for t in tensors):
            raise ValueError(f"{label}: a, b, out and the two scales are 2-D torch tensors")
        if not a.is_cuda or any(t.device != a.device for t in tensors):
            raise ValueError(f"{label}: the operands, the scales and out are on one GPU")
        operands, result = codes.get((a.dtype, b.dtype)), results.get(out.dtype)
        if operands is None or result is None:
            raise ValueError(f"{label}: takes {list(cell.precisions)} into {written}")
        if a_scale.dtype != e8m0 or b_scale.dtype != e8m0:
            raise ValueError(f"{label}: a_scale and b_scale are float8_e8m0fnu")
        if not all(t.is_contiguous() for t in tensors):
            raise ValueError(f"{label}: a, b, out and the two scales are contiguous")
        m, n, k = dims_of(a, b, out)
        if k % BLOCK or a_scale.shape != (m, k // BLOCK) or b_scale.shape != (n, k // BLOCK):
            raise ValueError(
                f"{label}: k is a multiple of {BLOCK}, a_scale is [m, k / {BLOCK}] and b_scale [n, k / {BLOCK}]"
            )
        scales = a_scale.data_ptr(), b_scale.data_ptr()
        call(a.device, a.data_ptr(), b.data_ptr(), out.data_ptr(), *scales, m, n, k, *operands, result)

    fn.__name__ = "gemm_mxfp8_nt"
    return fn
