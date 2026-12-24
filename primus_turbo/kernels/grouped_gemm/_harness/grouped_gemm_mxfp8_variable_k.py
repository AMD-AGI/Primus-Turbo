###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Variable-K MXFP8 GEMM harness, plain operands: ``out[i] = (a * sa)[:, cols of i] @ (b * sb)[:, cols of i].T``.

The gradient of the weights of an MXFP8 mixture of experts, on the copies of the operands that are
quantized along the contraction. Kernel signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale, b, b_scale, group_offs, out) -> None

``a`` ``[m, k]`` and ``b`` ``[n, k]`` are dense FP8 tensors in row-major order: the contraction, the tokens of
all groups one after the other, is the *last* dimension, unlike in ``grouped_gemm_variable_k``. ``a_scale``
``[m, k / 32]`` and ``b_scale`` ``[n, k / 32]`` are ``torch.float8_e8m0fnu``. ``group_offs`` is int64
``[g + 1]`` on the same GPU, starts at 0, and every group is a multiple of ``K_STEP`` (128) columns, the
padding of the quantizer included; its padding holds zeros, so nothing has to be told apart. ``k`` may be larger than
``group_offs[g]``; those columns belong to no group. ``out`` ``[g, m, n]`` is preallocated; a group
without columns gives zeros. Enqueued on torch's current stream, not synchronized.

Two forms, as in ``grouped_gemm_variable_k``: *overwrite* into bf16, fp16 (``check``) and *accumulate* into bf16,
fp16 or fp32 (``check_accumulate``), ``out = round(out + product)``.

An fp32 ``out`` is held to the bounds of fp16: the scaled dot products of the hardware round, so the sum is not
accurate to fp32. Precisions are named as in ``grouped_gemm_mxfp8``. ``check`` runs every split of ``_groups.py``, in
units of 128 columns, and ``ragged`` once more with 128 columns past the last group, which hold NaN. The constants
below are literals: ``python -m primus_turbo.kernels check`` reads them.
"""

from primus_turbo.kernels.grouped_gemm._harness import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows and columns of one group's out, columns of a and b
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},
}
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
OUT_PRECISIONS = ("bf16", "fp16", "fp32")
PROTOCOL = {
    "name": "grouped-gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
K_STEP = 128


def _check(shape, layout, precision):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)
    if shape["k"] % K_STEP:
        raise ValueError(f"k is a multiple of {K_STEP}, not {shape['k']}")


def _tolerance(out_precision):
    return _groups.TOLERANCE["fp16" if out_precision == "fp32" else out_precision]


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="NT", precision="mxfp8_e4m3", split="ragged", unfilled=0, seed=0, device=None):
    """``(a, a_scale, b, b_scale, group_offs)``; the last ``unfilled`` columns belong to no group and hold
    NaN."""
    import torch

    _check(shape, layout, precision)
    rng, device = _groups.generator(shape, seed, device)
    g, m, n, k = (shape[f] for f in FIELDS)
    fmt_a, fmt_b = _groups.mx_formats(precision)
    a, a_scale = _groups.mx_random(m, k, fmt_a, rng, device)
    b, b_scale = _groups.mx_random(n, k, fmt_b, rng, device)
    filled = k - unfilled
    a.view(torch.uint8)[:, filled:] = 0x7F
    b.view(torch.uint8)[:, filled:] = 0x7F
    lens = [K_STEP * x for x in _groups.split(split, filled // K_STEP, g, seed)]
    return a, a_scale, b, b_scale, _groups.offsets(lens, device)


def reference(a, a_scale, b, b_scale, group_offs):
    """The product of each group in fp64, a list."""
    offs, products = group_offs.tolist(), []
    for lo, hi in zip(offs, offs[1:]):
        scales = slice(lo // _groups.MX_BLOCK, hi // _groups.MX_BLOCK)
        left = _groups.mx_dequantize(a[:, lo:hi], a_scale[:, scales])
        products.append(_groups.product(left, _groups.mx_dequantize(b[:, lo:hi], b_scale[:, scales]).T))
    return products


def _run(fn, shape, layout, precision, out_precision, accumulate, seed, device):
    import torch

    cases = {}
    dims = (shape["g"], shape["m"], shape["n"])
    runs = [(name, name, 0) for name in _groups.SPLITS]
    if shape["k"] > K_STEP:
        runs.append(("unfilled", "ragged", K_STEP))
    for name, split, unfilled in runs:
        operands = inputs(shape, layout, precision, split, unfilled, seed, device)
        refs, old = reference(*operands), None
        if accumulate:
            rng, dev = _groups.generator(shape, seed + 1, device)
            scale = max(float(r.pow(2).mean().sqrt()) for r in refs)
            old = (torch.randn(dims, generator=rng, device=dev) * scale).to(_groups.dtype(out_precision))
            refs = [r + o.double() for r, o in zip(refs, old)]
        cases[name] = _groups.run(
            fn, operands, refs, dims, out_precision, _tolerance(out_precision), fill=old
        )
    return _groups.verdict(cases)


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", out_precision="bf16", seed=20261224, device=None):
    """Run ``fn``, a kernel that overwrites ``out``, on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    if out_precision not in OUT_PRECISIONS:
        raise ValueError(f"out is one of {list(OUT_PRECISIONS)}, not {out_precision!r}")
    return _run(fn, shape, layout, precision, out_precision, False, seed, device)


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
