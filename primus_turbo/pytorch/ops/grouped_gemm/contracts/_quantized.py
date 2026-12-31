###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the grouped GEMM harnesses of FP8 scaled per tensor or per row share. Not a harness itself: the contracts are
``grouped_gemm_fp8_tensorwise.py``, ``grouped_gemm_fp8_rowwise.py`` and their ``_variable_k`` counterparts.

The precision names the formats of ``a`` and ``b``: ``fp8_e4m3``, ``fp8_e5m2``, ``fp8_e5m2xe4m3`` for an E5M2 ``a``
with an E4M3 ``b``, which the hybrid format gives the backward, and ``fp8_e4m3xe5m2``. The formats are those the
matrix instructions of the GPU read: ``fnuz`` on gfx942, OCP from gfx950 on.

The operands are drawn with a different magnitude for every vector the rowwise contracts scale (over a factor of 16),
so a kernel that applies the wrong scale to a row, or one scale to the whole tensor, fails. The reference is computed
in fp64 from the FP8 operands and their scales, so the quantization error is not in it. The bounds are those of the
output (``_groups.TOLERANCE``), but an fp16 or fp32 output is held to the relative bound and the signal-to-noise
ratio of fp16 and to an absolute bound of 1/256 of its group's rms, as the MXFP8 weight gradient is: the matrix
instructions round their scaled products, so over a long group a few elements err by up to 1/500 of the rms
(hipBLASLt on gfx1250). A wrong scale or group errs by the rms itself. Rows that belong to no group hold NaN.
"""

from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups

PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
_ROUNDED = {**_groups.TOLERANCE["fp16"], "atol_rms_fraction": 1 / 256}
TOLERANCE = {"bf16": _groups.TOLERANCE["bf16"], "fp16": _ROUNDED, "fp32": _ROUNDED}


def formats(precision):
    """``(format of a, format of b)`` of ``fp8_<a>`` or ``fp8_<a>x<b>``."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, not {precision!r}")
    names = precision.removeprefix("fp8_").split("x")
    return names[0], names[-1]


def dtype(fmt, device):
    """An FP8 format as the matrix instructions of the GPU read it: ``fnuz`` on gfx942, OCP from gfx950 on."""
    import torch

    fnuz = torch.cuda.get_device_capability(device) == (9, 4)
    if fmt == "e4m3":
        return torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn
    return torch.float8_e5m2fnuz if fnuz else torch.float8_e5m2


def quantize(x, fmt, dim=None):
    """``(codes, scale_inv)``: ``x`` divided by a float32 factor and rounded to the format, the factor bringing the
    largest magnitude of every vector along ``dim`` (of the whole tensor for None) to the largest finite value of the
    format; ``scale_inv`` keeps the reduced dimension (a scalar for None)."""
    import torch

    fp8 = dtype(fmt, x.device)
    amax = x.abs().amax() if dim is None else x.abs().amax(dim=dim, keepdim=True)
    scale_inv = (amax.clamp_min(1e-12) / torch.finfo(fp8).max).to(torch.float32)
    return (x / scale_inv).to(fp8), scale_inv


def poison(codes, rows):
    """Write NaN into ``codes[rows]``, rows that belong to no group."""
    import torch

    nan = torch.tensor(float("nan")).to(codes.dtype).view(torch.uint8).item()
    codes.view(torch.uint8)[rows] = nan


def _gains(count, rng, device):
    """A magnitude for each of ``count`` vectors, from 1/4 to 4."""
    import torch

    return torch.exp2(4 * torch.rand(count, generator=rng, device=device) - 2)


# ---- grouped-M: a [m, k], b [g, n, k] (NT) or [g, k, n] (NN), out [m, n] ----


def grouped_m_inputs(shape, layout, precision, rowwise, split, unfilled, seed, device):
    """``(a, a_scale_inv, b, b_scale_inv, group_offs)``; the last ``unfilled`` rows of ``a`` belong to no group and
    hold NaN. Scales are float32: one element each per tensor; ``(m,)`` and ``(g, n)`` per row."""
    import torch

    rng, device = _groups.generator(shape, seed, device)
    g, m, n, k = (shape[f] for f in ("g", "m", "n", "k"))
    fmt_a, fmt_b = formats(precision)
    filled = m - unfilled
    a = torch.randn((m, k), generator=rng, device=device) * _gains(m, rng, device)[:, None]
    a[filled:] = 0
    nt = layout == "NT"
    b = torch.randn((g, n, k) if nt else (g, k, n), generator=rng, device=device)
    gain = _gains(g * n, rng, device).view(g, n)
    b = b * (gain[:, :, None] if nt else gain[:, None, :])
    if rowwise:
        a, a_scale = quantize(a, fmt_a, 1)
        b, b_scale = quantize(b, fmt_b, 2 if nt else 1)
        a_scale, b_scale = a_scale.reshape(m), b_scale.reshape(g, n)
    else:
        (a, a_scale), (b, b_scale) = quantize(a, fmt_a), quantize(b, fmt_b)
    poison(a, slice(filled, m))
    offs = _groups.offsets(_groups.split(split, filled, g, seed), device)
    return a, a_scale.contiguous(), b, b_scale.contiguous(), offs


def grouped_m_reference(a, a_scale, b, b_scale, group_offs, layout):
    """The product of each group in fp64 from the FP8 operands and their scales, a list."""
    nt, offs = layout == "NT", group_offs.tolist()
    rows = a.double() * (a_scale.double()[:, None] if a_scale.dim() else a_scale.double())
    refs = []
    for i, (lo, hi) in enumerate(zip(offs, offs[1:])):
        weight = b[i].double()
        if b_scale.dim():
            weight = weight * (b_scale[i].double()[:, None] if nt else b_scale[i].double()[None, :])
        else:
            weight = weight * b_scale.double()
        refs.append(_groups.product(rows[lo:hi], weight.T if nt else weight))
    return refs


def grouped_m_check(fn, shape, layout, precision, rowwise, out, seed, device):
    """Every split, and ``ragged`` once more with rows past the last group that hold NaN."""
    cases = {}
    runs = [(name, name, 0) for name in _groups.SPLITS]
    if shape["m"] > 1:
        runs.append(("unfilled", "ragged", min(37, shape["m"] // 2)))
    for name, split, unfilled in runs:
        operands = grouped_m_inputs(shape, layout, precision, rowwise, split, unfilled, seed, device)
        refs = grouped_m_reference(*operands, layout)
        dims = (shape["m"], shape["n"])
        cases[name] = _groups.run(fn, operands, refs, dims, out, TOLERANCE[out], operands[4].tolist())
    return _groups.verdict(cases)


# ---- variable-K: a [k, m] and b [k, n], the rows of all groups one after the other; out [g, m, n] ----


def variable_k_inputs(shape, precision, rowwise, split, padded, seed, device):
    """``(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens)``. ``padded``: about a tenth of the rows are padding,
    spread over the ends of the groups, and hold NaN. Scales are float32: one element each per tensor; ``(m,)`` and
    ``(n,)`` per row of the output, over the rows of all groups."""
    import torch

    rng, device = _groups.generator(shape, seed, device)
    g, m, n, k = (shape[f] for f in ("g", "m", "n", "k"))
    fmt_a, fmt_b = formats(precision)
    a = torch.randn((k, m), generator=rng, device=device) * _gains(m, rng, device)[None, :]
    b = torch.randn((k, n), generator=rng, device=device) * _gains(n, rng, device)[None, :]
    pads = _groups.split("ragged", k // 10, g, seed + 1) if padded else [0] * g
    lens = _groups.split(split, k - sum(pads), g, seed)
    offs = _groups.offsets([length + pad for length, pad in zip(lens, pads)], device)
    padding = [slice(end - pad, end) for end, pad in zip(offs[1:].tolist(), pads) if pad]
    for rows in padding:
        a[rows], b[rows] = 0, 0
    if rowwise:
        (a, a_scale), (b, b_scale) = quantize(a, fmt_a, 0), quantize(b, fmt_b, 0)
        a_scale, b_scale = a_scale.reshape(m), b_scale.reshape(n)
    else:
        (a, a_scale), (b, b_scale) = quantize(a, fmt_a), quantize(b, fmt_b)
    for rows in padding:
        poison(a, rows)
        poison(b, rows)
    lens = torch.tensor(lens, dtype=torch.int64, device=device)
    return a, a_scale.contiguous(), b, b_scale.contiguous(), offs, lens


def variable_k_reference(a, a_scale, b, b_scale, group_offs, group_lens):
    """The product of each group in fp64 from the FP8 operands and their scales, a list."""
    lhs = a.double() * (a_scale.double()[None, :] if a_scale.dim() else a_scale.double())
    rhs = b.double() * (b_scale.double()[None, :] if b_scale.dim() else b_scale.double())
    rows = [(lo, lo + length) for lo, length in zip(group_offs.tolist(), group_lens.tolist())]
    return [_groups.product(lhs[lo:hi].T, rhs[lo:hi]) for lo, hi in rows]


def variable_k_dims(shape, form):
    """``(dims, precision)`` of the output of a form."""
    rows, cols = ("n", "m") if form["trans_c"] else ("m", "n")
    return (shape["g"], shape[rows], shape[cols]), form["out"]


def variable_k_check(fn, shape, precision, rowwise, form, seed, device):
    """Every split, and ``ragged`` once more with padding rows that hold NaN; for ``write="add"`` onto an ``out``
    that holds values already."""
    import torch

    dims, out = variable_k_dims(shape, form)
    cases, runs = {}, [(name, name, False) for name in _groups.SPLITS]
    if shape["k"] >= 10:
        runs.append(("padded", "ragged", True))
    for name, split, padded in runs:
        operands = variable_k_inputs(shape, precision, rowwise, split, padded, seed, device)
        refs, old = variable_k_reference(*operands), None
        if form["trans_c"]:
            refs = [r.T for r in refs]
        if form["write"] == "add":
            rng, dev = _groups.generator(shape, seed + 1, device)
            scale = max(float(r.pow(2).mean().sqrt()) for r in refs)
            old = (torch.randn(dims, generator=rng, device=dev) * scale).to(_groups.dtype(out))
            refs = [r + o.double() for r, o in zip(refs, old)]
        cases[name] = _groups.run(fn, operands, refs, dims, out, TOLERANCE[out], fill=old)
    return _groups.verdict(cases)


def form_of(form, takes):
    """``form`` with the default of every field of ``takes`` it leaves out."""
    form = dict(form or {})
    for field, value in form.items():
        if field not in takes or value not in takes[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {takes}")
    return {**{field: values[0] for field, values in takes.items()}, **form}
