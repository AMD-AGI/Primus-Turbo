###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 GEMM harness, blocked operands: ``out[m, n] = (a * sa) @ (b * sb).T`` with OCP MX block scales.

Kernel signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale, b, b_scale, out) -> None

The product and the values are those of ``gemm/_harness/gemm_mxfp8.py``; the operands are stored in
the order the gfx1250 MX quantizers write them:

- ``a`` ``[m, k]`` and ``b`` ``[n, k]``, dense ``torch.float8_e4m3fn``, hold their elements in 16x16
  blocks: read as ``[rows / 16][k / 16][16][16]``. ``k`` is a multiple of 128 and ``n`` of 16. ``m`` is
  any: the storage of ``a`` goes on to the end of its last 16-row block, and the rows past ``m`` there
  must not change the result.
- ``a_scale`` and ``b_scale``, E8M0 (``torch.float8_e8m0fnu``), are packed ``[ceil(rows / 32), k / 128,
  32, 4]``: element ``[g, t, r, j]`` scales row ``32 g + r`` over elements ``128 t + 32 j`` to
  ``128 t + 32 j + 31`` along ``k``.
- ``a``, ``b`` and ``out`` start at a multiple of 16 bytes. All tensors are on torch's current device.
- The quantizers allocate ``SLACK`` more bytes after ``a`` and ``b``, which a kernel may read (not
  rely on); it must also run without them.

``out`` is bfloat16, preallocated and overwritten. The kernel is enqueued on torch's current stream
and does not synchronize. One layout, NT.

Correctness (``check``): the reference is the same product in fp64 from the plain operands and scales,
before they are put in blocks; the bounds are those of a bfloat16 result (``gemm/_harness/gemm.py``).
The rows of ``a`` past ``m`` hold NaN. ``out`` is handed over filled with NaN between two guard regions
that must come back untouched. Timing (``bench``): ``gemm-latency-v1``, as in ``gemm.py``.

The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module, and holds the manifests of the Cells of this operator to them.
"""

from primus_turbo.kernels.gemm._harness import _fp8
from primus_turbo.kernels.gemm._harness import gemm as _gemm
from primus_turbo.kernels.gemm._harness import gemm_mxfp8 as _mx

FIELDS = ("m", "n", "k")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
}
PRECISIONS = ("mxfp8_e4m3",)  # FP8 E4M3 operands with E8M0 block scales, bfloat16 output
PROTOCOL = {
    "name": "gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
ROWS, K_STEP = 16, 128  # n is a multiple of ROWS, k of K_STEP
SCALE_ROWS = 32  # rows of one group of the packed scales
SLACK = 4096  # bytes the quantizers allocate after an operand


def _shape(shape, layout):
    dims = _mx._shape(shape, layout)
    if shape["n"] % ROWS or shape["k"] % K_STEP:
        raise ValueError(f"n is a multiple of {ROWS} and k of {K_STEP}, not {shape['n']} and {shape['k']}")
    return dims


def flops(shape):
    return _gemm.flops(shape)


def block(x_fp8, slack=SLACK):
    """A plain ``[rows, k]`` FP8 operand in 16x16 blocks: same shape, in a storage that holds its last
    block, the rows past the last one filled with NaN, and ``slack`` bytes after it."""
    import torch

    rows, k = x_fp8.shape
    full = -(-rows // ROWS) * ROWS
    storage = torch.full((full * k + slack,), 0x7F, dtype=torch.uint8, device=x_fp8.device)
    plain = torch.full((full, k), 0x7F, dtype=torch.uint8, device=x_fp8.device)
    plain[:rows] = x_fp8.view(torch.uint8)
    blocks = plain.view(full // ROWS, ROWS, k // ROWS, ROWS).transpose(1, 2)
    storage[: full * k] = blocks.reshape(-1)
    return storage[: rows * k].view(torch.float8_e4m3fn).view(rows, k)


def pack(scale):
    """Plain scales ``[rows, k / 32]`` as ``[ceil(rows / 32), k / 128, 32, 4]``, the rows past the last
    one zero bytes."""
    import torch

    rows, cols = scale.shape
    groups = -(-rows // SCALE_ROWS)
    plain = torch.zeros((groups * SCALE_ROWS, cols), dtype=torch.uint8, device=scale.device)
    plain[:rows] = scale.view(torch.uint8)
    packed = plain.view(groups, SCALE_ROWS, cols // 4, 4).transpose(1, 2).contiguous()
    return packed.view(torch.float8_e8m0fnu)


def arrange(a, a_scale, b, b_scale, slack=SLACK):
    """Plain operands (``gemm_mxfp8.inputs``) as this contract stores them."""
    return block(a, slack), pack(a_scale), block(b, slack), pack(b_scale)


def inputs(shape, layout="NT", precision="mxfp8_e4m3", seed=0, device=None):
    """The operands ``(a, a_scale, b, b_scale)`` of one shape, in blocks: those of ``gemm_mxfp8``."""
    _shape(shape, layout)
    return arrange(*_mx.inputs(shape, layout, precision, seed, device))


def compare(out, ref, precision="mxfp8_e4m3"):
    """The checks and metrics of one bfloat16 output against its reference."""
    return _mx.compare(out, ref, precision)


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", seed=20261222, device=None, slack=SLACK):
    """Run ``fn`` on the operands of ``shape`` and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks": {...}, "metrics": {...}, "observations": {...}}``;
    an exception of the kernel propagates."""
    _shape(shape, layout)
    plain = _mx.inputs(shape, layout, precision, seed, device)
    return _fp8.check(fn, arrange(*plain, slack=slack), _mx.reference(*plain, layout), shape)


def bench(fns, shape, layout="NT", precision="mxfp8_e4m3", seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run.

    Returns ``{name: {"median_ns", "p25_ns", "p75_ns", "samples_ns", "batch"}}`` per call. Check the
    kernels first: this function does not look at what they compute."""
    return _fp8.bench(fns, inputs(shape, layout, precision, seed, device), shape, PROTOCOL)


def request(shape, layout="NT", precision="mxfp8_e4m3", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it: the layout, the
    precision, the shape fields, and whether both operands are contiguous."""
    _shape(shape, layout)
    return _mx.request(shape, layout, precision, contiguous)


supported = _gemm.supported
