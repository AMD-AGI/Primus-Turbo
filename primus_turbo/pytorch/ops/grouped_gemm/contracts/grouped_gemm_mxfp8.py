###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped-M MXFP8 GEMM contract: ``out[rows of i] = (a * sa)[rows of i] @ (b[i] * sb[i]).T`` for ``g`` groups.

The forward and, with the other copy of the weight, the gradient of ``a`` of an MXFP8 mixture of experts. A Cell has
one entry (``frameworks: [pytorch]``, ``abi: python``)::

    run(a, a_scale, b, b_scale, group_offs, group_offs_out, out, *, operand_format="row_major", cap_cu=0) -> None

``a`` ``[m_pad, k]`` and ``b`` ``[g, n, k]`` are dense FP8 tensors, ``a_scale`` and ``b_scale`` ``torch.float8_e8m0fnu``:
one power of two per row and 32 consecutive elements along ``k``. ``k`` is a multiple of 128. ``out`` ``[m, n]`` is
preallocated and contiguous. All tensors are on one GPU.

Two int64 ``[g + 1]`` tables place group ``i``. ``group_offs_out`` are its rows in ``out``, without gaps, starting at
0; the rows of ``out`` past the last group are left as they are. In ``a`` it starts at ``group_offs[i]``: the quantizer
pads every group to a multiple of ``ROW_PAD`` (32) rows, so ``group_offs`` are the prefix sums of the padded lengths,
and ``m_pad`` may be larger than their sum. The padding rows must not change ``out``. The lengths are known on the GPU
only; a kernel does not synchronize. It is enqueued on torch's current stream.

The precision names the formats of ``a`` and ``b``: ``mxfp8_e4m3``, ``mxfp8_e5m2``, or ``mxfp8_e5m2xe4m3`` for an E5M2
``a`` with an E4M3 ``b`` (a gradient in the hybrid format).

The forms of a call are ``TAKES``, the default of each field first. A Cell lists in ``takes`` of its manifest what it
runs, ``operand_format`` in a key of its own, refuses the rest with ``ValueError``, has the arguments for what it lists
and no others, and is checked and recorded form by form:

``operand_format``  how the operands are stored, defined in ``primus_turbo/common/operand_format/mx.py``.
                    ``row_major``: scales ``[rows, k / 32]``, those of ``b`` ``[g, n, k / 32]``. ``block16``: codes in
                    16x16 blocks, ``b`` as the rows of all groups one after the other, packed scales, those of ``b``
                    ``[g, n / 32, k / 128, 32, 4]``; ``n`` a multiple of 32, and ``a``, ``b`` and ``out`` start at a
                    multiple of 16 bytes. ``b_k_blocked``: the codes of each group of ``b`` in 128-wide blocks of ``k``
``out``             its dtype. Not an argument: the entry sees the tensor
``cap_cu``          the entry honours ``cap_cu`` > 0: it occupies at most that many CUs (0: no limit)

Correctness: the reference is computed from the row-major operands, before they are stored in a format, so neither the
quantization error nor the format is in it. ``check`` runs every split of ``_groups.py``, the padding rows holding NaN;
``block16`` operands once more without the storage their quantizers allocate after them. The evidence of every Cell
includes the shapes of ``REQUIRED`` in the first form it takes, and those of ``REQUIRED_FORMS`` in the others, as far as
the Cell takes them. Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the literals
below, as are the shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without importing
this module and holds the manifests and the entries of the Cells to them, and the dispatch words a call in them.
"""

import functools

from primus_turbo.common.operand_format import mx
from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows of out, columns of out, contraction
OPERANDS = ("a", "a_scale", "b", "b_scale", "group_offs", "group_offs_out", "out")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("g", "n", "k")},
}
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
TAKES = {
    "operand_format": ("row_major", "block16", "b_k_blocked"),
    "out": ("bf16", "fp16"),
    "cap_cu": (False, True),
}

CAP_CU = 32  # the limit a check gives a kernel that honours one
# (g, m, n, k): whole tiles; m and n that end inside a tile; k much longer than out is wide; many short groups
REQUIRED = ((8, 4096, 2048, 1024), (5, 3000, 1056, 512), (2, 512, 256, 8192), (64, 4096, 768, 256))
REQUIRED_FORMS = ((8, 4096, 2048, 1024), (5, 3000, 1056, 512))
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
N_STEP = {
    "block16": 32
}  # n is a multiple of it in a format: the packed scales of b hold 32 rows of one group


def _check(shape, layout, precision, operand_format="row_major"):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)
    n_step = N_STEP.get(operand_format, 1)
    if shape["k"] % K_STEP or shape["n"] % n_step:
        raise ValueError(
            f"{operand_format}: k is a multiple of {K_STEP} and n of {n_step}, not {shape['k']} and {shape['n']}"
        )


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="NT", precision="mxfp8_e4m3", split="ragged", seed=0, device=None):
    """The row-major ``(a, a_scale, b, b_scale, group_offs, group_offs_out)``. ``a`` has ``m + g * ROW_PAD`` rows, more
    than any split needs, as the quantizer allocates it; those outside a group hold NaN. ``stored`` gives them in
    another format."""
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


def stored(operands, operand_format, slack=mx.SLACK):
    """Row-major operands as ``operand_format`` stores them, ``slack`` bytes after the codes of ``block16``."""
    a, a_scale, b, b_scale, *tables = operands
    if operand_format == mx.B_K_BLOCKED:
        return (a, a_scale, mx.pack_k_blocked(b), b_scale, *tables)
    if operand_format != mx.BLOCK16:
        return operands
    g, n, k = b.shape
    b_scale = mx.pack_scales(b_scale.reshape(g * n, -1))
    return (
        mx.pack_codes(a, slack),
        mx.pack_scales(a_scale),
        mx.pack_codes(b.reshape(g * n, k), slack).view(g, n, k),
        b_scale.view(g, n // mx.SCALE_ROWS, *b_scale.shape[1:]),
        *tables,
    )


def reference(a, a_scale, b, b_scale, group_offs, group_offs_out):
    """The product of each group in fp64 from the row-major operands, a list."""
    bounds, products = group_offs_out.tolist(), []
    for i, lo in enumerate(group_offs.tolist()[:-1]):
        rows = slice(lo, lo + bounds[i + 1] - bounds[i])
        left = _groups.mx_dequantize(a[rows], a_scale[rows])
        products.append(_groups.product(left, _groups.mx_dequantize(b[i], b_scale[i]).T))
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
    if form["cap_cu"]:
        more["cap_cu"] = CAP_CU
    return more


def check(fn, shape, layout="NT", precision="mxfp8_e4m3", form=None, seed=20261224, device=None):
    """Run ``fn`` in one form on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    whole = form_of(form)
    _check(shape, layout, precision, whole["operand_format"])
    call, out, cases = functools.partial(fn, **arguments(form)), whole["out"], {}
    runs = [(name, name, mx.SLACK) for name in _groups.SPLITS]
    if whole["operand_format"] == mx.BLOCK16:
        runs.append(("no_slack", "ragged", 0))
    for name, split, slack in runs:
        operands = inputs(shape, layout, precision, split, seed, device)
        cases[name] = _groups.run(
            call,
            stored(operands, whole["operand_format"], slack),
            reference(*operands),
            (shape["m"], shape["n"]),
            out,
            _groups.TOLERANCE[out],
            operands[-1].tolist(),
        )
    return _groups.verdict(cases)


def bench(fns, shape, layout="NT", precision="mxfp8_e4m3", split="ragged", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run."""
    whole = form_of(form)
    _check(shape, layout, precision, whole["operand_format"])
    operands = stored(inputs(shape, layout, precision, split, seed, device), whole["operand_format"])
    calls = {name: functools.partial(fn, **arguments(form)) for name, fn in fns.items()}
    return _groups.bench(calls, operands, (shape["m"], shape["n"]), whole["out"], PROTOCOL)
