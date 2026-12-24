###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped-M MXFP8 GEMM harness, plain operands: ``out[rows of i] = (a * sa)[rows of i] @ (b[i] * sb[i]).T``.

The forward and, with the other copy of the weight, the dgrad of an MXFP8 mixture of experts. Kernel
signature (``frameworks: [pytorch]``, ``abi: python``)::

    fn(a, a_scale, b, b_scale, group_offs, group_offs_out, out) -> None

``a`` ``[m_pad, k]`` and ``b`` ``[g, n, k]`` are dense FP8 tensors in row-major order; ``a_scale``
``[m_pad, k / 32]`` and ``b_scale`` ``[g, n, k / 32]`` are ``torch.float8_e8m0fnu``: one power of two per
row and 32 consecutive elements along ``k``. ``k`` is a multiple of 128. ``out`` ``[m, n]`` is bf16 or fp16.

Two int64 ``[g + 1]`` tables on the same GPU place group ``i``. ``group_offs_out`` are its rows in
``out``, without gaps, starting at 0. In ``a`` and ``a_scale`` it starts at ``group_offs[i]``: the quantizer pads
every group to a multiple of ``ROW_PAD`` (32) rows, so ``group_offs`` are the prefix sums of the padded lengths, and
``m_pad`` may be larger than their sum. The padding rows must not change ``out``. The lengths are known
on the GPU only; the kernel does not synchronize. It is enqueued on torch's current stream.

The precision names the formats of ``a`` and ``b``: ``mxfp8_e4m3``, ``mxfp8_e5m2``, or
``mxfp8_e5m2xe4m3`` for an E5M2 ``a`` with an E4M3 ``b`` (a dgrad in the hybrid format).

Correctness: the reference is computed from the quantized operands, so the quantization error is not in it.
``check`` runs every split of ``_groups.py``; the padding rows hold NaN. The constants below are literals:
``python -m primus_turbo.kernels check`` reads them. The blocked operands and packed scales
of gfx1250 are another contract, not this one.
"""

from primus_turbo.kernels.grouped_gemm._harness import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows of out, columns of out, contraction
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("g", "n", "k")},
}
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
OUT_PRECISIONS = ("bf16", "fp16")
PROTOCOL = {
    "name": "grouped-gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}
ROW_PAD = 32  # rows a group of a is padded to a multiple of
K_STEP = 128


def _check(shape, layout, precision):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)
    if shape["k"] % K_STEP:
        raise ValueError(f"k is a multiple of {K_STEP}, not {shape['k']}")


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="NT", precision="mxfp8_e4m3", split="ragged", seed=0, device=None):
    """``(a, a_scale, b, b_scale, group_offs, group_offs_out)``. ``a`` has ``m + g * ROW_PAD`` rows, more
    than any split needs, as the quantizer allocates it; those outside a group hold NaN."""
    import torch

    _check(shape, layout, precision)
    rng, device = _groups.generator(shape, seed, device)
    g, m, n, k = (shape[f] for f in FIELDS)
    fmt_a, fmt_b = _groups.mx_formats(precision)
    lens = _groups.split(split, m, g, seed)
    offs = _groups.offsets([-(-x // ROW_PAD) * ROW_PAD for x in lens], device)
    offs_out = _groups.offsets(lens, device)
    a, a_scale = _groups.mx_random(m + g * ROW_PAD, k, fmt_a, rng, device)
    b, b_scale = _groups.mx_random(g * n, k, fmt_b, rng, device)
    used = torch.zeros(a.shape[0], dtype=torch.bool, device=device)
    for lo, count in zip(offs.tolist(), lens):
        used[lo : lo + count] = True
    a.view(torch.uint8)[~used] = 0x7F  # a NaN in both formats
    return a, a_scale, b.view(g, n, k), b_scale.view(g, n, k // _groups.MX_BLOCK), offs, offs_out


def reference(a, a_scale, b, b_scale, group_offs, group_offs_out):
    """The product of each group in fp64, a list."""
    bounds, products = group_offs_out.tolist(), []
    for i, lo in enumerate(group_offs.tolist()[:-1]):
        rows = slice(lo, lo + bounds[i + 1] - bounds[i])
        left = _groups.mx_dequantize(a[rows], a_scale[rows])
        products.append(_groups.product(left, _groups.mx_dequantize(b[i], b_scale[i]).T))
    return products


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", out_precision="bf16", seed=20261224, device=None):
    """Run ``fn`` on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    if out_precision not in OUT_PRECISIONS:
        raise ValueError(f"out is one of {list(OUT_PRECISIONS)}, not {out_precision!r}")
    cases = {}
    for name in _groups.SPLITS:
        operands = inputs(shape, layout, precision, name, seed, device)
        refs = reference(*operands)
        cases[name] = _groups.run(
            fn,
            operands,
            refs,
            (shape["m"], shape["n"]),
            out_precision,
            _groups.TOLERANCE[out_precision],
            operands[-1].tolist(),
        )
    return _groups.verdict(cases)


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
    operands = inputs(shape, layout, precision, split, seed, device)
    return _groups.bench(fns, operands, (shape["m"], shape["n"]), out_precision, PROTOCOL)


def request(shape, layout="NT", precision="mxfp8_e4m3", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it."""
    _check(shape, layout, precision)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


def supported(cell, request):
    return _groups.supported(cell, request, FIELDS)
