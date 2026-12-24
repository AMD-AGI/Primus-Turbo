###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped-M MXFP8 GEMM harness, blocked operands: ``out[rows of i] = (a * sa)[rows of i] @ (b[i] * sb[i]).T``.

The product, the values, the tables and the padding are those of ``grouped_gemm_mxfp8``; the operands are
stored in the order the gfx1250 MX quantizers write them. Kernel signature (``frameworks: [pytorch]``,
``abi: python``)::

    fn(a, a_scale, b, b_scale, group_offs, group_offs_out, out) -> None

- ``a`` ``[m_pad, k]`` and ``b`` ``[g, n, k]``, dense ``torch.float8_e4m3fn``, hold their elements in 16x16
  blocks: read as ``[rows / 16][k / 16][16][16]``, ``b`` with the rows of all groups one after the other. ``k`` is a
  multiple of 128 and ``n`` of 32. The storage of ``a`` goes on to the end of its last 16-row block.
- ``a_scale`` and ``b_scale``, E8M0 (``torch.float8_e8m0fnu``), are packed ``[ceil(m_pad / 32), k / 128, 32, 4]``
  and ``[g, n / 32, k / 128, 32, 4]``: element ``[s, t, r, j]`` scales row ``32 s + r`` over elements
  ``128 t + 32 j`` to ``128 t + 32 j + 31`` along ``k``.
- ``group_offs`` (where group ``i`` starts in ``a``: prefix sums of the lengths padded to multiples of 32) and
  ``group_offs_out`` (its rows in ``out``, without gaps) are int64 ``[g + 1]``.
- ``a``, ``b`` and ``out`` start at a multiple of 16 bytes. All tensors are on torch's current device.
- The quantizers allocate ``SLACK`` more bytes after ``a`` and ``b``, which a kernel may read (not rely
  on); it must also run without them.

``out`` ``[m, n]`` is bf16, preallocated. The lengths are known on the GPU only; the kernel does not
synchronize. One layout, NT: a dgrad passes the other copy of the weight.

Correctness: the reference is computed from the plain operands, before they are put in blocks. ``check``
runs every split of ``_groups.py``, and ``ragged`` once more without the slack; the padding rows hold NaN.
The constants below are literals: ``python -m primus_turbo.kernels check`` reads them.
"""

from primus_turbo.kernels.grouped_gemm._harness import _groups
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_mxfp8 as _plain

FIELDS = ("g", "m", "n", "k")  # groups, rows of out, columns of out, contraction
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("g", "n", "k")},
}
PRECISIONS = ("mxfp8_e4m3",)
PROTOCOL = {
    "name": "grouped-gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
BLOCK = 16
SCALE_ROWS = 32  # rows of one group of the packed scales
N_STEP = 32
SLACK = 4096  # bytes the quantizers allocate after an operand


def _check(shape, layout, precision):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)
    if shape["n"] % N_STEP or shape["k"] % _plain.K_STEP:
        raise ValueError(
            f"n is a multiple of {N_STEP} and k of {_plain.K_STEP}, not {shape['n']} and {shape['k']}"
        )


def flops(shape):
    return _plain.flops(shape)


def block(x_fp8, slack=SLACK):
    """A plain ``[rows, k]`` FP8 operand in 16x16 blocks: same shape, in a storage that holds its last
    block, the rows past the last one filled with NaN, and ``slack`` bytes after it."""
    import torch

    rows, k = x_fp8.shape
    full = -(-rows // BLOCK) * BLOCK
    storage = torch.full((full * k + slack,), 0x7F, dtype=torch.uint8, device=x_fp8.device)
    plain = torch.full((full, k), 0x7F, dtype=torch.uint8, device=x_fp8.device)
    plain[:rows] = x_fp8.view(torch.uint8)
    blocks = plain.view(full // BLOCK, BLOCK, k // BLOCK, BLOCK).transpose(1, 2)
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


def arrange(a, a_scale, b, b_scale, group_offs, group_offs_out, slack=SLACK):
    """The plain operands of ``grouped_gemm_mxfp8`` as this contract stores them."""
    g, n, k = b.shape
    b_packed = pack(b_scale.reshape(g * n, -1))
    return (
        block(a, slack),
        pack(a_scale),
        block(b.reshape(g * n, k), slack).view(g, n, k),
        b_packed.view(g, n // SCALE_ROWS, *b_packed.shape[1:]),
        group_offs,
        group_offs_out,
    )


def inputs(shape, layout="NT", precision="mxfp8_e4m3", split="ragged", seed=0, device=None):
    """``(a, a_scale, b, b_scale, group_offs, group_offs_out)``: those of ``grouped_gemm_mxfp8``, in blocks."""
    _check(shape, layout, precision)
    return arrange(*_plain.inputs(shape, layout, precision, split, seed, device))


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", seed=20261224, device=None):
    """Run ``fn`` on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    _check(shape, layout, precision)
    cases = {}
    for name, split, slack in [(s, s, SLACK) for s in _groups.SPLITS] + [("no_slack", "ragged", 0)]:
        plain = _plain.inputs(shape, layout, precision, split, seed, device)
        cases[name] = _groups.run(
            fn,
            arrange(*plain, slack=slack),
            _plain.reference(*plain),
            (shape["m"], shape["n"]),
            "bf16",
            _groups.TOLERANCE["bf16"],
            plain[-1].tolist(),
        )
    return _groups.verdict(cases)


def bench(fns, shape, layout="NT", precision="mxfp8_e4m3", split="ragged", seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run."""
    operands = inputs(shape, layout, precision, split, seed, device)
    return _groups.bench(fns, operands, (shape["m"], shape["n"]), "bf16", PROTOCOL)


def request(shape, layout="NT", precision="mxfp8_e4m3", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it."""
    _check(shape, layout, precision)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


def supported(cell, request):
    return _groups.supported(cell, request, FIELDS)
