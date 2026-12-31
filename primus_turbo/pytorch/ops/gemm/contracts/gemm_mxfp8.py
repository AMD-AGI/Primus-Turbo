###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 GEMM contract: ``out[m, n] = (a * sa) @ (b * sb).T`` with OCP MX block scales.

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

Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the literals below, as are the
shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without importing this module and
holds the manifests and the entries of the Cells to them, and the dispatch words a call in them.
"""

from primus_turbo.common.operand_format import mx
from primus_turbo.pytorch.ops.gemm.contracts import _dense, _quantized
from primus_turbo.pytorch.ops.gemm.contracts import gemm as _gemm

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
    return _quantized.formats(precision, PRECISIONS)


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

    g, device = _quantized.seeded(shape, seed, device)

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
