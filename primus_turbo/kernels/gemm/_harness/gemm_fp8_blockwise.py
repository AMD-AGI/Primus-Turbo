###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FP8 GEMM harness with one scale per block of 128 along ``k``: ``out`` is the sum over the blocks
of the product of the blocks, each times the scales of its two operands.

Kernel signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale_inv, b, b_scale_inv, out) -> None

``a`` and ``b`` are 2-D torch tensors of dtype E4M3 (``_fp8.e4m3``) on one GPU, with the shapes
of the layout (``LAYOUTS``); ``a_scale_inv`` and ``b_scale_inv`` are float32 with the shapes of
``SCALES``, where ``kb`` and ``nb`` are ``k`` and ``n`` in blocks of 128, rounded up: every vector of
``a`` along ``k`` has a scale per block, and so has ``b`` in TN (a gradient); the ``b`` of NT and NN (a
weight) has one per block of 128 x 128. ``out`` is bfloat16, preallocated and overwritten. The kernel
is enqueued on torch's current stream and does not synchronize; a Cell whose first call of a shape
tunes says so. Quantizing is not part of the operator.

Correctness, the guarded output and the timing are those of ``gemm_fp8_tensorwise.py``: an fp64
reference from the same FP8 operands and scales, the bounds of a bfloat16 result, protocol
``gemm-latency-v1``. The operands are drawn with a different magnitude for every block, so a kernel
that applies the scale of another block fails.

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
# The shapes of the scales, in the order of the operand they belong to.
SCALES = {
    "NT": {"a": ("m", "kb"), "b": ("nb", "kb")},
    "NN": {"a": ("m", "kb"), "b": ("kb", "nb")},
    "TN": {"a": ("kb", "m"), "b": ("kb", "n")},
}
BLOCK = 128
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


def _precision(precision):
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, not {precision!r}")


def flops(shape):
    return _gemm.flops(shape)


def _scale_dims(shape, layout, operand):
    size = {**shape, "kb": -(-shape["k"] // BLOCK), "nb": -(-shape["n"] // BLOCK)}
    return [size[f] for f in SCALES[layout][operand]]


def _spread(scale, dims):
    """``scale`` repeated to one value per element of an operand of shape ``dims``."""
    for axis in (0, 1):
        if scale.shape[axis] != dims[axis]:
            scale = scale.repeat_interleave(BLOCK, dim=axis).narrow(axis, 0, dims[axis])
    return scale


def quantize(x, scale_dims):
    """``(x_fp8, scale_inv)``: every block of ``x`` scaled so that its largest magnitude is the largest finite E4M3 value
    and rounded to E4M3, and the float32 factors, one per block."""
    import torch

    amax = x.abs()
    for axis in (0, 1):
        blocks = scale_dims[axis]
        if blocks != x.shape[axis]:
            pad = (
                [0, 0, 0, blocks * BLOCK - amax.shape[0]]
                if axis == 0
                else [0, blocks * BLOCK - amax.shape[1]]
            )
            amax = torch.nn.functional.pad(amax, pad).unflatten(axis, (blocks, BLOCK)).amax(dim=axis + 1)
    scale_inv = _fp8.scale_of(amax).contiguous()
    return _fp8.to_fp8(x, _spread(scale_inv, x.shape)), scale_inv


def inputs(shape, layout="NT", precision="fp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale_inv, b, b_scale_inv)`` of one shape: normally distributed values
    whose magnitude differs from block to block (over a factor of 16), quantized per block. The same
    arguments give the same operands."""
    import torch

    _precision(precision)
    g, device = _fp8.seeded(shape, seed, device)
    a_dims, b_dims = _gemm._dims(shape, layout)
    operands = []
    for dims, operand in ((a_dims, "a"), (b_dims, "b")):
        x = torch.randn(dims, generator=g, device=device, dtype=torch.float32)
        scale_dims = _scale_dims(shape, layout, operand)
        gain = torch.exp2(4 * torch.rand(scale_dims, generator=g, device=device) - 2)
        operands += quantize(x * _spread(gain, dims), scale_dims)
    return tuple(operands)


def reference(a, a_scale_inv, b, b_scale_inv, layout="NT"):
    """The product of the dequantized operands in fp64: ``op(a * its scales) @ op(b * its scales)``."""
    a = a.double() * _spread(a_scale_inv, a.shape).double()
    b = b.double() * _spread(b_scale_inv, b.shape).double()
    return _gemm.reference(a, b, layout)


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
