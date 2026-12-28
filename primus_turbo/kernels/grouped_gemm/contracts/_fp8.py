###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contracts of the FP8 grouped GEMM as the dispatch reads them: the request metadata of a grouped-M and of a
variable-K call, and their words in the vocabulary of the harness of their scales, from the metadata alone, with what
of a call no harness has words for.

The harness of a call is that of its granularity (:data:`HARNESS`): per tensor ``grouped_gemm_fp8_tensorwise``, per
row ``grouped_gemm_fp8_rowwise``, MXFP8 ``grouped_gemm_mxfp8``, and their ``_variable_k`` counterparts. How the MXFP8
operands are stored (``common/operand_format/mx.py``) is a form of the call, told from the shapes of the scales."""

import functools
from typing import Optional, Tuple

import torch

from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.operand_format import mx
from primus_turbo.kernels._request import Call, dtype_name, meta_contiguous, shape_meta, tensor_meta
from primus_turbo.kernels.grouped_gemm.contracts._grouped import cap_cu

__all__ = ["HARNESS", "grouped_m_meta", "grouped_m_calls", "grouped_m_unsaid", "variable_k_meta"]

TENSORWISE, ROWWISE, MX = (
    ScalingGranularity.TENSORWISE,
    ScalingGranularity.ROWWISE,
    ScalingGranularity.MX_BLOCKWISE,
)
# (granularity, variable-K) -> the harness of the calls: kernels/grouped_gemm/_harness/<harness>.py
HARNESS = {
    (TENSORWISE, False): "grouped_gemm_fp8_tensorwise",
    (ROWWISE, False): "grouped_gemm_fp8_rowwise",
    (MX, False): "grouped_gemm_mxfp8",
    (TENSORWISE, True): "grouped_gemm_fp8_tensorwise_variable_k",
    (ROWWISE, True): "grouped_gemm_fp8_rowwise_variable_k",
    (MX, True): "grouped_gemm_mxfp8_variable_k",
}
_HARNESS_BY_NAME = {(g._name_, k): harness for (g, k), harness in HARNESS.items()}

# the dtypes as the request metadata names them
_FORMAT = {dtype_name(float8_e4m3): "e4m3", dtype_name(float8_e5m2): "e5m2"}
_E8M0 = (dtype_name(torch.float8_e8m0fnu), dtype_name(torch.uint8))  # the bytes of MX scales
_E4M3FN = dtype_name(torch.float8_e4m3fn)  # the codes of block16
_F32, _BF16, _F16 = (dtype_name(d) for d in (torch.float32, torch.bfloat16, torch.float16))
_OUT = {_BF16: (), _F16: (("out", "fp16"),), _F32: (("out", "fp32"),)}


def _precision(mx_: bool, a: str, b: str) -> str:
    """The precision as the harnesses name it, of operands of the dtypes ``a`` and ``b``."""
    fa, fb = _FORMAT[a], _FORMAT[b]
    return ("mxfp8_" if mx_ else "fp8_") + fa + ("" if fa == fb else f"x{fb}")


def _numel(shape) -> int:
    n = 1
    for size in shape:
        n *= size
    return n


def _write(write: str) -> tuple:
    return () if write == "overwrite" else (("write", write),)


def _harness_of(granularity: str, variable_k: bool) -> Optional[str]:
    return _HARNESS_BY_NAME.get((granularity, variable_k))


def _no_harness(granularity: str) -> str:
    return f"no harness has words for FP8 scaled {granularity}"


# ---- grouped-M: a [m, k], b [g, n, k] (NT) or [g, k, n] (NN) ----


def grouped_m_meta(
    a,
    b,
    a_scales,
    b_scales,
    group_lens,
    group_offs,
    trans_a,
    trans_b,
    out_dtype,
    granularity,
    num_cu,
    group_offs_out=None,
    b_k_blocked=False,
    **kwargs,
) -> tuple:
    """The request metadata of a grouped-M call: all that its words, the admission of its Cells and its keys read.
    The operands and scales are copied contiguous before a kernel reads them, so they have their shape, dtype, GPU and
    contiguity (``kernels._request.shape_meta``), and for MXFP8 whether the codes start at the alignment of ``block16``
    (:func:`_aligned`); the lengths of the groups are read by no admission."""
    a_meta = shape_meta(a)
    device = a_meta[2]
    return (
        arch_of(device) if device >= 0 else "",
        a_meta,
        shape_meta(b),
        shape_meta(a_scales),
        shape_meta(b_scales),
        shape_meta(group_offs),
        bool(trans_a),
        bool(trans_b),
        dtype_name(out_dtype),
        granularity._name_,
        num_cu,
        group_offs_out is not None,
        bool(b_k_blocked),
        _aligned(granularity, a, b),
    )


def _aligned(granularity, a, b) -> bool:
    """For MXFP8, whether the codes start at a multiple of ``mx.ALIGNMENT`` bytes, which ``block16`` asks; True
    otherwise, which nothing reads."""
    return granularity is not MX or (a.data_ptr() % mx.ALIGNMENT == 0 and b.data_ptr() % mx.ALIGNMENT == 0)


def _grouped_m_shapes(meta: tuple) -> Optional[str]:
    """What of a grouped-M call, the scales and the granularity aside, no harness has words for."""
    _, a, b, sa, sb, offs, trans_a, trans_b, out, granularity, _, _, _, _ = meta
    if trans_a or len(a[0]) != 2 or len(b[0]) != 3 or a[0][1] != b[0][2 if trans_b else 1]:
        return f"the operands are not a [m, k] and b {'[g, n, k]' if trans_b else '[g, k, n]'}"
    if a[2] < 0 or any(t[2] != a[2] for t in (b, sa, sb, offs)):
        return "the operands, their scales and the offsets are not on one GPU"
    if a[1] not in _FORMAT or b[1] not in _FORMAT:
        return f"the operands are {a[1]} and {b[1]}, not E4M3 or E5M2"
    if out not in (_BF16, _F16):
        return f"it writes {out}, not bfloat16 or float16"
    if min(b[0]) < 1:
        return "the product is empty"
    if _numel(offs[0]) != b[0][0] + 1:
        return f"group_offs has {_numel(offs[0])} offsets, not one more than the {b[0][0]} groups"
    return None


def _raw_scales(scale: tuple, lead: tuple, rows: int, k: int) -> bool:
    """Whether ``scale`` (its metadata) holds the row-major MX scales of ``[*lead, rows, k]`` codes."""
    return tuple(scale[0]) == (*lead, rows, k // mx.MX_BLOCK) and scale[1] in _E8M0


def _block16(a: tuple, sa: tuple, b: tuple, sb: tuple, aligned: bool, batch: tuple = ()) -> bool:
    """``mx.is_block16`` of the metadata of a pair (``shape_meta``): E4M3FN codes at the alignment of the format
    (``aligned``), dense, ``n`` in blocks, ``k`` in steps, the packed scales of ``mx.scale_shape``."""
    k = a[0][-1]
    ok = aligned and b[0][-1] == k and k % mx.K_STEP == 0 and b[0][-2] % mx.BLOCK == 0 and a[3] and b[3]
    for t, scale, lead in ((a, sa, ()), (b, sb, batch)):
        ok = ok and t[1] == _E4M3FN and scale[3]
        ok = ok and tuple(scale[0]) == (*lead, *mx.scale_shape(t[0][-2], k, mx.BLOCK16))
    return ok


def _grouped_m_mx_format(meta: tuple) -> Optional[str]:
    """How the MXFP8 operands of a grouped-M call are stored, or None for scales of none of the formats."""
    _, a, b, sa, sb, _, _, _, _, _, _, _, b_k_blocked, aligned = meta
    g, n, k = b[0]
    if len(sa[0]) == 4:
        # (n: the packed scales of b hold 32 of its rows of one group)
        block16 = not b_k_blocked and n % mx.SCALE_ROWS == 0 and _block16(a, sa, b, sb, aligned, (g,))
        return mx.BLOCK16 if block16 else None
    if not (_raw_scales(sa, (), a[0][0], k) and _raw_scales(sb, (g,), n, k)):
        return None
    return mx.B_K_BLOCKED if b_k_blocked else mx.ROW_MAJOR


def _scales_unsaid(granularity: str, sa: tuple, sb: tuple, a_count: int, b_count: int) -> Optional[str]:
    """What of the scales of a call per tensor or per row the harness has no words for: float32, one element each per
    tensor; ``a_count`` and ``b_count`` per row."""
    if sa[1] != _F32 or sb[1] != _F32:
        return f"the scales are {sa[1]} and {sb[1]}, not float32"
    want = (1, 1) if granularity == TENSORWISE._name_ else (a_count, b_count)
    if (_numel(sa[0]), _numel(sb[0])) != want:
        return f"a_scales {tuple(sa[0])} and b_scales {tuple(sb[0])} hold not {want[0]} and {want[1]}"
    return None


def grouped_m_unsaid(meta: tuple) -> Optional[str]:
    """Why a grouped-M call has no words (:func:`grouped_m_calls` is empty), or None."""
    _, a, b, sa, sb, _, _, trans_b, _, granularity, _, offs_out, b_k_blocked, _ = meta
    if _harness_of(granularity, False) is None:
        return _no_harness(granularity)
    unsaid = _grouped_m_shapes(meta)
    if unsaid is not None:
        return unsaid
    if granularity == MX._name_:
        if not trans_b:
            return "an MXFP8 b is [g, n, k]"
        if b[0][2] % mx.K_STEP:
            return f"k is {b[0][2]}, not a multiple of {mx.K_STEP}"
        if _grouped_m_mx_format(meta) is None:
            return (
                f"the scales a_scales {tuple(sa[0])} and b_scales {tuple(sb[0])} are of no format of "
                f"common/operand_format/mx.py for these operands, or n is not a multiple of {mx.SCALE_ROWS} for block16"
            )
        return None
    if offs_out or b_k_blocked:
        return (
            "it places the groups of out apart from those of a, or reads b K-blocked, which only MXFP8 does"
        )
    n = b[0][1] if trans_b else b[0][2]
    return _scales_unsaid(granularity, sa, sb, a[0][0], b[0][0] * n)


@functools.lru_cache(maxsize=4096)
def grouped_m_calls(meta: tuple) -> Tuple[Call, ...]:
    """The wordings of a grouped-M call from its metadata alone, in the words of the harness of its scales. A limit of
    the CUs is a hint: the call is worded with the form ``cap_cu`` first, for a Cell that honours it, and without it
    after. The operands are copied when they are not contiguous, and no Cell is called for ``a`` without rows."""
    if grouped_m_unsaid(meta) is not None:
        return ()
    arch, a, b, _, _, _, _, trans_b, out, granularity, num_cu, _, _, _ = meta
    mx_ = granularity == MX._name_
    g, n = b[0][0], b[0][1] if trans_b else b[0][2]
    shape = (("g", g), ("m", max(1, a[0][0])), ("n", n), ("k", a[0][1]))
    form = _OUT[out]
    if mx_:
        stored = _grouped_m_mx_format(meta)
        form = (() if stored == mx.ROW_MAJOR else (("operand_format", stored),)) + form
    harness = _harness_of(granularity, False)
    call = Call(arch, "NT" if trans_b else "NN", _precision(mx_, a[1], b[1]), shape, True, form, (), harness)
    if not cap_cu(num_cu, a[2]):
        return (call,)
    return (call._replace(form=form + (("cap_cu", True),)), call)


# ---- variable-K: per tensor or per row a [k, m] and b [k, n] (trans_a); MXFP8 the column copies a [m, k], b [n, k] ----


def variable_k_meta(
    a,
    b,
    a_scales,
    b_scales,
    group_lens,
    group_offs,
    trans_a,
    trans_b,
    trans_c,
    out_dtype,
    granularity,
    num_cu,
    inplace_add_to_out=False,
    out=None,
    may_store=False,
    **kwargs,
) -> tuple:
    """The request metadata of a variable-K call: all that its words, the admission of its Cells and its keys read.
    The operands, scales, lengths and offsets as for grouped-M (``shape_meta``, and :func:`_aligned`); ``out``, which is
    written in place, has its strides and alignment (``tensor_meta``)."""
    a_meta = shape_meta(a)
    device = a_meta[2]
    return (
        arch_of(device) if device >= 0 else "",
        a_meta,
        shape_meta(b),
        shape_meta(a_scales),
        shape_meta(b_scales),
        shape_meta(group_lens),
        shape_meta(group_offs),
        bool(trans_a),
        bool(trans_b),
        bool(trans_c),
        dtype_name(out_dtype),
        granularity._name_,
        num_cu,
        bool(inplace_add_to_out),
        tensor_meta(out) if inplace_add_to_out and out is not None else None,
        bool(may_store),
        _aligned(granularity, a, b),
    )


def _variable_k_out(meta: tuple, g: int, m: int, n: int) -> Optional[str]:
    """What of the output of a variable-K call the harness has no words for: its dtype, and the ``out`` of a call that
    writes into the caller's."""
    _, _, _, _, _, _, _, _, _, _, out_dtype, _, _, add, out, _, _ = meta
    if not add:
        return None if out_dtype in _OUT else f"it writes {out_dtype}, not bfloat16, float16 or float32"
    if out is None or tuple(out[0]) != (g, m, n) or not meta_contiguous(out[0], out[2]):
        return f"out is not a contiguous [{g}, {m}, {n}]"
    if out[1] not in _OUT:
        return f"it adds into {out[1]}, not bfloat16, float16 or float32"
    return None


def _variable_k_mx_format(meta: tuple) -> Optional[str]:
    """How the MXFP8 column copies of a variable-K call are stored, or None for scales of none of the formats."""
    _, a, b, sa, sb, _, _, _, _, trans_c, _, _, _, add, out, _, aligned = meta
    (lhs, lhs_s), (rhs, rhs_s) = ((b, sb), (a, sa)) if trans_c else ((a, sa), (b, sb))
    if len(lhs_s[0]) == 4:
        block16 = _block16(lhs, lhs_s, rhs, rhs_s, aligned) and not (add and out[3] < mx.ALIGNMENT)
        return mx.BLOCK16 if block16 else None
    k = lhs[0][1]
    raw = _raw_scales(lhs_s, (), lhs[0][0], k) and _raw_scales(rhs_s, (), rhs[0][0], k)
    return mx.ROW_MAJOR if raw else None


def variable_k_unsaid(meta: tuple) -> Optional[str]:
    """Why a variable-K call has no words (:func:`variable_k_calls` is empty), or None."""
    _, a, b, sa, sb, lens, offs, trans_a, trans_b, trans_c, _, granularity, _, _, _, _, _ = meta
    if _harness_of(granularity, True) is None:
        return _no_harness(granularity)
    if a[2] < 0 or any(t[2] != a[2] for t in (b, sa, sb, lens, offs)):
        return "the operands, their scales, the lengths and the offsets are not on one GPU"
    if a[1] not in _FORMAT or b[1] not in _FORMAT:
        return f"the operands are {a[1]} and {b[1]}, not E4M3 or E5M2"
    g = _groups(meta)
    if granularity == MX._name_:
        if trans_a or trans_b or len(a[0]) != 2 or len(b[0]) != 2 or a[0][1] != b[0][1]:
            return "the operands are not the column copies a [m, k] and b [n, k] over the same columns"
        if min(a[0][0], b[0][0], g) < 1 or a[0][1] % mx.K_STEP:
            return (
                f"a is {tuple(a[0])} and b {tuple(b[0])}: m and n are at least 1, k a multiple of {mx.K_STEP}"
            )
        m, n = (b[0][0], a[0][0]) if trans_c else (a[0][0], b[0][0])
        unsaid = _variable_k_out(meta, g, m, n)
        if unsaid is None and _variable_k_mx_format(meta) is None:
            unsaid = (
                f"the scales a_scales {tuple(sa[0])} and b_scales {tuple(sb[0])} are of no format of "
                f"common/operand_format/mx.py for these operands, or out does not start at a multiple of "
                f"{mx.ALIGNMENT} bytes for block16"
            )
        return unsaid
    if _numel(offs[0]) != g + 1:
        return f"group_offs has {_numel(offs[0])} offsets, not one more than the {g} groups"
    if not trans_a or trans_b or len(a[0]) != 2 or len(b[0]) != 2 or a[0][0] != b[0][0]:
        return "the operands are not a [k, m] and b [k, n] over the same rows"
    m, n = (b[0][1], a[0][1]) if trans_c else (a[0][1], b[0][1])
    return _variable_k_out(meta, g, m, n) or _scales_unsaid(granularity, sa, sb, a[0][1], b[0][1])


def _groups(meta: tuple) -> int:
    """The groups of a variable-K call: by its offsets for MXFP8, whose kernels read those alone, else its lengths."""
    lens, offs, granularity = meta[5], meta[6], meta[11]
    return _numel(offs[0]) - 1 if granularity == MX._name_ else _numel(lens[0])


@functools.lru_cache(maxsize=4096)
def variable_k_calls(meta: tuple) -> Tuple[Call, ...]:
    """The wordings of a variable-K call from its metadata alone, in the words of the harness of its scales. An fp32
    ``out`` that may be replaced is overwritten where a Cell can, which saves reading it.

    MXFP8: the column copies, ``out[g] = a[:, cols of g] @ b[:, cols of g].T`` (NT); a transposed product is that of
    the operands exchanged. Per tensor or per row: ``a.T @ b`` over the rows of each group (TN); a transposed product
    is worded with ``trans_c`` first, then as that of the operands and their scales exchanged, ``(A.T B).T = B.T A``,
    for a Cell without a transposed store; a limit of the CUs is a hint, every wording with ``cap_cu`` before the same
    without it."""
    if variable_k_unsaid(meta) is not None:
        return ()
    arch, a, b, _, _, _, _, _, _, trans_c, out_dtype, granularity, num_cu, add, out, may_store, _ = meta
    written = out[1] if add else out_dtype
    writes = ("overwrite",)
    if add:
        writes = ("overwrite", "add") if may_store and written == _F32 else ("add",)
    harness, g = _harness_of(granularity, True), _groups(meta)
    if granularity == MX._name_:
        stored = _variable_k_mx_format(meta)
        lhs, rhs = (b, a) if trans_c else (a, b)
        stored = () if stored == mx.ROW_MAJOR else (("operand_format", stored),)
        # (k: the columns, which every Cell takes none of)
        shape = (("g", g), ("m", lhs[0][0]), ("n", rhs[0][0]), ("k", lhs[0][1] or mx.K_STEP))
        precision = _precision(True, lhs[1], rhs[1])
        return tuple(
            Call(arch, "NT", precision, shape, True, stored + _write(w) + _OUT[written], (w,), harness)
            for w in writes
        )
    caps = (True, False) if cap_cu(num_cu, a[2]) > 0 else (False,)
    k, calls = max(1, a[0][0]), []
    for cap in caps:
        for write in writes:
            for exchanged in (False, True) if trans_c else (False,):
                lhs, rhs = (b, a) if exchanged else (a, b)
                form = _write(write) + _OUT[written]
                form += (("trans_c", True),) if trans_c and not exchanged else ()
                form += (("cap_cu", True),) if cap else ()
                shape = (("g", g), ("m", lhs[0][1]), ("n", rhs[0][1]), ("k", k))
                precision = _precision(False, lhs[1], rhs[1])
                calls.append(Call(arch, "TN", precision, shape, True, form, (write, exchanged), harness))
    return tuple(calls)
