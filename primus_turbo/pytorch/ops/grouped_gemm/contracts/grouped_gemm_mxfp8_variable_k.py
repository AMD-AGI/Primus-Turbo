###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Variable-K MXFP8 GEMM contract: ``out[i] = (a * sa)[:, cols of i] @ (b * sb)[:, cols of i].T`` for ``g`` groups.

The gradient of the weights of an MXFP8 mixture of experts, on the copies of the operands that are quantized along the
contraction. A Cell has one entry (``frameworks: [pytorch]``, ``abi: python``)::

    run(a, a_scale, b, b_scale, group_offs, out, *, operand_format="row_major", write="overwrite") -> None

``a`` ``[m, k]`` and ``b`` ``[n, k]`` are dense FP8 tensors: the contraction, the tokens of all groups one after the
other, is the *last* dimension, unlike in ``grouped_gemm_variable_k``. ``a_scale`` and ``b_scale`` are
``torch.float8_e8m0fnu``, one power of two per row and 32 consecutive elements along ``k``. ``group_offs`` is int64
``[g + 1]``, starts at 0, and every group is a multiple of ``K_STEP`` (128) columns, the padding of the quantizer
included; its padding holds zeros, so nothing has to be told apart. ``k`` may be larger than ``group_offs[g]``; those
columns belong to no group. ``out`` ``[g, m, n]`` is preallocated and contiguous. All tensors are on one GPU. Enqueued
on torch's current stream, not synchronized. Precisions are named as in ``grouped_gemm_mxfp8``.

The forms of a call are ``TAKES``, the default of each field first; how a Cell declares and is held to them is said in
``grouped_gemm_mxfp8.py``:

``operand_format``  how the operands are stored, defined in ``primus_turbo/common/operand_format/mx.py``.
                    ``row_major``: scales ``[rows, k / 32]``. ``block16``: codes in 16x16 blocks and packed scales,
                    ``n`` a multiple of 16; the rows of ``a`` past ``m`` in its last block must not change the result;
                    ``a``, ``b`` and ``out`` start at a multiple of 16 bytes
``write``           ``overwrite``: every element of ``out`` is replaced, a group without columns gives zeros;
                    ``add``: ``out = round(out + fp32 product)``, rounded once, a group without columns adds nothing
``out``             its dtype. Not an argument: the entry sees the tensor

An fp32 ``out`` is held to the relative bound and the signal-to-noise ratio of fp16, and to an absolute bound of 1/256
of its group's rms: the scaled dot products of the hardware round, so the sum is not accurate to fp32, and over a
billion elements a few err by up to 1/500 of the rms. The reference is computed from the row-major operands. Every check
runs all splits of ``_groups.py``, in units of 128 columns, and ``ragged`` once more with 128 columns past the last
group, which hold NaN; ``block16`` operands once more without the storage their quantizers allocate after them. The
evidence of every Cell includes the shapes of ``REQUIRED`` in the first form it takes, and those of ``REQUIRED_FORMS``
in the others, as far as the Cell takes them. Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and
``TAKES``, are the literals below, as are the shapes the evidence requires: ``python -m primus_turbo.kernels check``
reads them without importing this module and holds the manifests and the entries of the Cells to them, and the dispatch
words a call in them.
"""

import functools

from primus_turbo.common.operand_format import mx
from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows and columns of one group's out, columns of a and b
OPERANDS = ("a", "a_scale", "b", "b_scale", "group_offs", "out")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},
}
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
TAKES = {
    "operand_format": ("row_major", "block16"),
    "write": ("overwrite", "add"),
    "out": ("bf16", "fp16", "fp32"),
}

# (g, m, n, k): whole tiles; m and n that end inside a tile; a long contraction into a small out; many short groups
REQUIRED = ((8, 2048, 1024, 4096), (5, 1000, 784, 3072), (4, 256, 256, 65536), (32, 4096, 2048, 4096))
REQUIRED_FORMS = ((8, 2048, 1024, 4096), (5, 1000, 784, 3072))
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
N_STEP = {"block16": 16}  # n is a multiple of it in a format
FP32_TOLERANCE = {"rtol": 1 / 1024, "atol_rms_fraction": 1 / 256, "min_snr_db": 58.0}


def _check(shape, layout, precision, operand_format="row_major"):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)
    n_step = N_STEP.get(operand_format, 1)
    if shape["k"] % K_STEP or shape["n"] % n_step:
        raise ValueError(
            f"{operand_format}: k is a multiple of {K_STEP} and n of {n_step}, not {shape['k']} and {shape['n']}"
        )


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="NT", precision="mxfp8_e4m3", split="ragged", unfilled=0, seed=0, device=None):
    """The row-major ``(a, a_scale, b, b_scale, group_offs)``; the last ``unfilled`` columns belong to no group and hold
    NaN. ``stored`` gives them in another format."""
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


def stored(operands, operand_format, slack=mx.SLACK):
    """Row-major operands as ``operand_format`` stores them, ``slack`` bytes after the codes of ``block16``."""
    if operand_format != mx.BLOCK16:
        return operands
    a, a_scale, b, b_scale, group_offs = operands
    return (
        mx.pack_codes(a, slack),
        mx.pack_scales(a_scale),
        mx.pack_codes(b, slack),
        mx.pack_scales(b_scale),
        group_offs,
    )


def reference(a, a_scale, b, b_scale, group_offs):
    """The product of each group in fp64 from the row-major operands, a list."""
    offs, products = group_offs.tolist(), []
    for lo, hi in zip(offs, offs[1:]):
        scales = slice(lo // _groups.MX_BLOCK, hi // _groups.MX_BLOCK)
        left = _groups.mx_dequantize(a[:, lo:hi], a_scale[:, scales])
        products.append(_groups.product(left, _groups.mx_dequantize(b[:, lo:hi], b_scale[:, scales]).T))
    return products


def form_of(form=None):
    """``form`` with the default of every field it leaves out."""
    form = dict(form or {})
    for field, value in form.items():
        if field not in TAKES or value not in TAKES[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {TAKES}")
    return {**{field: values[0] for field, values in TAKES.items()}, **form}


def arguments(form=None):
    """The keyword arguments of the entry for a form, the dtype of ``out`` being the tensor's to say. None for the
    default one, which a baseline takes too."""
    form, more = form_of(form), {}
    if form["operand_format"] != mx.ROW_MAJOR:
        more["operand_format"] = form["operand_format"]
    if form["write"] != "overwrite":
        more["write"] = form["write"]
    return more


def _tolerance(out_precision):
    return FP32_TOLERANCE if out_precision == "fp32" else _groups.TOLERANCE[out_precision]


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", form=None, seed=20261224, device=None):
    """Run ``fn`` in one form on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    import torch

    whole = form_of(form)
    _check(shape, layout, precision, whole["operand_format"])
    call, out, cases = functools.partial(fn, **arguments(form)), whole["out"], {}
    dims = (shape["g"], shape["m"], shape["n"])
    runs = [(name, name, 0, mx.SLACK) for name in _groups.SPLITS]
    if shape["k"] > K_STEP:
        runs.append(("unfilled", "ragged", K_STEP, mx.SLACK))
    if whole["operand_format"] == mx.BLOCK16:
        runs.append(("no_slack", "ragged", 0, 0))
    for name, split, unfilled, slack in runs:
        operands = inputs(shape, layout, precision, split, unfilled, seed, device)
        refs, old = reference(*operands), None
        if whole["write"] == "add":
            rng, dev = _groups.generator(shape, seed + 1, device)
            scale = max(float(r.pow(2).mean().sqrt()) for r in refs)
            old = (torch.randn(dims, generator=rng, device=dev) * scale).to(_groups.dtype(out))
            refs = [r + o.double() for r, o in zip(refs, old)]
        cases[name] = _groups.run(
            call, stored(operands, whole["operand_format"], slack), refs, dims, out, _tolerance(out), fill=old
        )
    return _groups.verdict(cases)


def bench(fns, shape, layout="NT", precision="mxfp8_e4m3", split="ragged", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run."""
    whole = form_of(form)
    _check(shape, layout, precision, whole["operand_format"])
    operands = stored(inputs(shape, layout, precision, split, 0, seed, device), whole["operand_format"])
    calls = {name: functools.partial(fn, **arguments(form)) for name, fn in fns.items()}
    dims = (shape["g"], shape["m"], shape["n"])
    return _groups.bench(calls, operands, dims, whole["out"], PROTOCOL)
