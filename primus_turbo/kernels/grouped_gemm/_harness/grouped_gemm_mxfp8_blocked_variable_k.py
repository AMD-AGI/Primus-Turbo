###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Variable-K MXFP8 GEMM harness, blocked operands: ``out[i] = (a * sa)[:, cols of i] @ (b * sb)[:, cols of i].T``.

The product, the values and the offsets are those of ``grouped_gemm_mxfp8_variable_k``; the operands are
stored as in ``grouped_gemm_mxfp8_blocked``, the order the gfx1250 MX quantizers write them in. Kernel
signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale, b, b_scale, group_offs, out) -> None

- ``a`` ``[m, k]`` and ``b`` ``[n, k]``, dense ``torch.float8_e4m3fn``, hold their elements in 16x16 blocks:
  read as ``[rows / 16][k / 16][16][16]``. The contraction, the tokens of all groups one after the other, is the last
  dimension. ``n`` is a multiple of 16. ``m`` is any: the storage of ``a`` goes on to the end of its last
  16-row block, and the rows past ``m`` there must not change the result.
- ``a_scale`` and ``b_scale``, E8M0 (``torch.float8_e8m0fnu``), are packed ``[ceil(rows / 32), k / 128, 32, 4]``.
- ``group_offs`` is int64 ``[g + 1]``; every group is a multiple of 128 columns. ``k`` may be larger than
  ``group_offs[g]``; those columns belong to no group.
- ``a``, ``b`` and ``out`` start at a multiple of 16 bytes. All tensors are on torch's current device.
- The quantizers allocate ``SLACK`` more bytes after ``a`` and ``b``, which a kernel may read (not rely
  on); it must also run without them.

``out`` ``[g, m, n]`` is preallocated. Two forms, as in ``grouped_gemm_mxfp8_variable_k``: *overwrite* into bf16
(``check``; a group without columns gives zeros) and *accumulate* into bf16 or fp32 (``check_accumulate``),
``out = round(out + product)``. An fp32 ``out`` is held to the bounds of fp16, for the reason given there.

Correctness: the reference is computed from the plain operands, before they are put in blocks. Every check runs all
splits of ``_groups.py`` in units of 128 columns, ``ragged`` once more with 128 columns of NaN past the last
group, and once more without the slack. The constants below are literals: ``python -m primus_turbo.kernels
check`` reads them.
"""

from primus_turbo.kernels.grouped_gemm._harness import _groups
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_mxfp8_blocked as _blocked
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_mxfp8_variable_k as _plain

FIELDS = ("g", "m", "n", "k")  # groups, rows and columns of one group's out, columns of a and b
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},
}
PRECISIONS = ("mxfp8_e4m3",)
OUT_PRECISIONS = ("bf16", "fp32")
PROTOCOL = {
    "name": "grouped-gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
N_STEP = 16
SLACK = 4096  # bytes the quantizers allocate after an operand


def _check(shape, layout, precision):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)
    if shape["n"] % N_STEP or shape["k"] % _plain.K_STEP:
        raise ValueError(
            f"n is a multiple of {N_STEP} and k of {_plain.K_STEP}, not {shape['n']} and {shape['k']}"
        )


def flops(shape):
    return _plain.flops(shape)


def arrange(a, a_scale, b, b_scale, group_offs, slack=SLACK):
    """The plain operands of ``grouped_gemm_mxfp8_variable_k`` as this contract stores them."""
    return (
        _blocked.block(a, slack),
        _blocked.pack(a_scale),
        _blocked.block(b, slack),
        _blocked.pack(b_scale),
        group_offs,
    )


def inputs(shape, layout="NT", precision="mxfp8_e4m3", split="ragged", unfilled=0, seed=0, device=None):
    """``(a, a_scale, b, b_scale, group_offs)``: those of ``grouped_gemm_mxfp8_variable_k``, in blocks."""
    _check(shape, layout, precision)
    return arrange(*_plain.inputs(shape, layout, precision, split, unfilled, seed, device))


def _run(fn, shape, layout, precision, out_precision, accumulate, seed, device):
    import torch

    _check(shape, layout, precision)
    dims, cases = (shape["g"], shape["m"], shape["n"]), {}
    runs = [(name, name, 0, SLACK) for name in _groups.SPLITS] + [("no_slack", "ragged", 0, 0)]
    if shape["k"] > _plain.K_STEP:
        runs.append(("unfilled", "ragged", _plain.K_STEP, SLACK))
    tolerance = _groups.TOLERANCE["fp16" if out_precision == "fp32" else out_precision]
    for name, split, unfilled, slack in runs:
        plain = _plain.inputs(shape, layout, precision, split, unfilled, seed, device)
        refs, old = _plain.reference(*plain), None
        if accumulate:
            rng, dev = _groups.generator(shape, seed + 1, device)
            scale = max(float(r.pow(2).mean().sqrt()) for r in refs)
            old = (torch.randn(dims, generator=rng, device=dev) * scale).to(_groups.dtype(out_precision))
            refs = [r + o.double() for r, o in zip(refs, old)]
        cases[name] = _groups.run(
            fn, arrange(*plain, slack=slack), refs, dims, out_precision, tolerance, fill=old
        )
    return _groups.verdict(cases)


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", seed=20261224, device=None):
    """Run ``fn``, a kernel that overwrites ``out`` (bf16), on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    return _run(fn, shape, layout, precision, "bf16", False, seed, device)


def check_accumulate(
    fn, shape, layout="NT", precision="mxfp8_e4m3", out_precision="bf16", seed=20261224, device=None
):
    """``check`` of a kernel that adds to ``out``."""
    if out_precision not in OUT_PRECISIONS:
        raise ValueError(f"out is one of {list(OUT_PRECISIONS)}, not {out_precision!r}")
    return _run(fn, shape, layout, precision, out_precision, True, seed, device)


def bench(
    fns,
    shape,
    layout="NT",
    precision="mxfp8_e4m3",
    split="ragged",
    out_precision="bf16",
    seed=7,
    device=None,
):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run."""
    operands = inputs(shape, layout, precision, split, 0, seed, device)
    dims = (shape["g"], shape["m"], shape["n"])
    return _groups.bench(fns, operands, dims, out_precision, PROTOCOL)


def request(shape, layout="NT", precision="mxfp8_e4m3", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it."""
    _check(shape, layout, precision)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


def supported(cell, request):
    return _groups.supported(cell, request, FIELDS)
