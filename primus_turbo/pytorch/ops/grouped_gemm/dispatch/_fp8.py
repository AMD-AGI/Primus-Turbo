###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The grouped GEMM for FP8 operands (tensorwise, rowwise and MXFP8 scales), one GEMM per expert of a mixture of
experts: which kernel runs a call. The operands come quantized, as codes and inverse scales.

- :func:`grouped_gemm_fp8`: ``out[rows of g] = a[rows of g] @ op(b[g])``, the forward and the gradient of ``a``;
- :func:`grouped_gemm_fp8_variable_k`: one product per group over its own contraction length, the gradient of
  the weights;
- :func:`grouped_gemm_fp8_variable_k_into`: the same, added to ``out``, or stored where the caller allows it.

``api.py`` is the bf16 counterpart, and where the front ends call these. One expert is not special here: its rows run through the same kernels. A call is
worded for the Kernel Cells of the contract of its scales from its request metadata alone, with what of a call no
contract has words for; then here is how the chosen Cell is launched. Which Cell runs a call by default is in
``policies/``.

The contract of a call is that of its granularity (:data:`HARNESS`): per tensor ``grouped_gemm_fp8_tensorwise``, per
row ``grouped_gemm_fp8_rowwise``, MXFP8 ``grouped_gemm_mxfp8``, and their ``_variable_k`` counterparts. How the MXFP8
operands are stored (``common/operand_format/mx.py``) is a form of the call, told from the shapes of the scales.
"""

import functools
from typing import Dict, Optional, Tuple

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.operand_format import mx
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.pytorch.core.dispatch._cells import (
    Call,
    CellDispatcher,
    adds_into,
    dtype_name,
    meta_contiguous,
    operand_formats,
    shape_meta,
    tensor_meta,
)
from primus_turbo.pytorch.core.dispatch._select import BackendEntry, TuneCache, stores_allowed
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import policies
from primus_turbo.pytorch.ops.grouped_gemm.dispatch._cells import GroupedCells, cap_cu, int64
from primus_turbo.pytorch.ops.grouped_gemm.dispatch._shared import (
    GroupedDispatcher,
    library_default,
    pinned_for,
)

__all__ = [
    "GROUPED_M_FP8",
    "HARNESS",
    "VARIABLE_K_FP8",
    "adds_mx_into",
    "grouped_gemm_fp8",
    "grouped_gemm_fp8_variable_k",
    "grouped_gemm_fp8_variable_k_into",
    "mxfp8_operand_format",
    "mxfp8_reads_k_blocked",
]

TENSORWISE, ROWWISE, MX = (
    ScalingGranularity.TENSORWISE,
    ScalingGranularity.ROWWISE,
    ScalingGranularity.MX_BLOCKWISE,
)
_MX_ROW_PAD = 32
# (granularity, variable-K) -> the contract of the calls: contracts/<contract>.py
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
    contiguity (``dispatch._request.shape_meta``), and for MXFP8 whether the codes start at the alignment of ``block16``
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


_MX = ScalingGranularity.MX_BLOCKWISE


def _harness(granularity: ScalingGranularity, variable_k: bool) -> str:
    """The harness of the calls of a granularity; that of MXFP8 for one no harness has words for, which no Cell
    takes."""
    return HARNESS.get((granularity, variable_k)) or HARNESS[_MX, variable_k]


def _default(a: torch.Tensor, harness: str, accumulate: bool = False) -> BackendChoice:
    """The default backend of the calls of a ``harness`` on the GPU of ``a``: that of ``policies/``, else the
    library's (``_shared.library_default``)."""
    arch = arch_of(a.device.index)
    backend = policies.of(arch).backend.get(harness)
    return BackendChoice(backend=backend or library_default(arch, harness, accumulate))


def _scales_of(granularity, a_scales, b_scales, a_shape: tuple, b_shape: tuple) -> tuple:
    """The scales per tensor or per row as the harness shapes them: as they are per tensor, ``a_shape`` and
    ``b_shape`` per row."""
    if granularity == ScalingGranularity.TENSORWISE:
        return a_scales.contiguous(), b_scales.contiguous()
    return a_scales.reshape(a_shape).contiguous(), b_scales.reshape(b_shape).contiguous()


class _GroupedMFP8Cells(GroupedCells):
    """The Cells of the grouped-M FP8 calls: each call is worded for the harness of its scales
    (``contracts/_fp8.py``)."""

    mx_harness = HARNESS[_MX, False]
    harnesses = tuple(h for (_, k), h in HARNESS.items() if not k)

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        return grouped_m_calls(_meta if _meta is not None else grouped_m_meta(**kwargs))

    def why_no_call(self, cell, _meta=None, **kwargs) -> str:
        return grouped_m_unsaid(_meta if _meta is not None else grouped_m_meta(**kwargs)) or "it has words"

    def run(
        self,
        entry,
        call,
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        granularity,
        out_dtype,
        num_cu,
        group_offs_out=None,
        **kwargs,
    ):
        """MXFP8: ``a`` is read under ``group_offs`` and the result written tight under ``group_offs_out``."""
        shape, form = dict(call.shape), dict(call.form)
        out = torch.empty((a.shape[0], shape["n"]), dtype=out_dtype, device=a.device)
        if a.shape[0]:
            more = {"cap_cu": cap_cu(num_cu, a.device)} if "cap_cu" in form else {}
            if call.harness == self.mx_harness:
                if "operand_format" in form:
                    more["operand_format"] = form["operand_format"]
                offs_out = group_offs if group_offs_out is None else group_offs_out
                operands = (t.contiguous() for t in (a, a_scales, b, b_scales))
                entry(*operands, int64(group_offs), int64(offs_out), out, **more)
            else:
                sa, sb = _scales_of(granularity, a_scales, b_scales, (a.shape[0],), (shape["g"], shape["n"]))
                entry(a.contiguous(), sa, b.contiguous(), sb, int64(group_offs), out, **more)
        return out


class _VariableKFP8Cells(GroupedCells):
    """The Cells of the variable-K FP8 calls: each call is worded for the harness of its scales
    (``contracts/_fp8.py``)."""

    mx_harness = HARNESS[_MX, True]
    harnesses = tuple(h for (_, k), h in HARNESS.items() if k)

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        return variable_k_calls(_meta if _meta is not None else variable_k_meta(**kwargs))

    def why_no_call(self, cell, _meta=None, **kwargs) -> str:
        return variable_k_unsaid(_meta if _meta is not None else variable_k_meta(**kwargs)) or "it has words"

    def run(
        self,
        entry,
        call,
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_c,
        out_dtype,
        granularity,
        num_cu,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        """The product; or, for a call that is given ``out``, whether ``out`` was replaced and not added to."""
        form = dict(call.form)
        more = {"write": call.how[0]} if call.how[0] != "overwrite" else {}
        if call.harness == self.mx_harness:
            # the column copies: a transposed product is that of the operands exchanged
            lhs, lhs_scales, rhs, rhs_scales = (
                (b, b_scales, a, a_scales) if trans_c else (a, a_scales, b, b_scales)
            )
            if not inplace_add_to_out:
                shape = (group_offs.numel() - 1, lhs.shape[0], rhs.shape[0])
                out = torch.empty(shape, dtype=out_dtype, device=a.device)
            if "operand_format" in form:
                more["operand_format"] = form["operand_format"]
            operands = (t.contiguous() for t in (lhs, lhs_scales, rhs, rhs_scales))
            entry(*operands, int64(group_offs), out, **more)
        else:
            exchanged = call.how[1]
            a_scales, b_scales = _scales_of(granularity, a_scales, b_scales, (a.shape[1],), (b.shape[1],))
            lhs, lhs_scales, rhs, rhs_scales = (
                (b, b_scales, a, a_scales) if exchanged else (a, a_scales, b, b_scales)
            )
            if not inplace_add_to_out:
                rows, cols = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
                out = torch.empty((group_lens.numel(), rows, cols), dtype=out_dtype, device=a.device)
            if "trans_c" in form:
                more["trans_c"] = True
            if "cap_cu" in form:
                more["cap_cu"] = cap_cu(num_cu, a.device)
            operands = (lhs.contiguous(), lhs_scales, rhs.contiguous(), rhs_scales)
            entry(*operands, int64(group_offs), int64(group_lens), out, **more)
        return call.how[0] == "overwrite" if inplace_add_to_out else out


GROUPED_M_FP8 = _GroupedMFP8Cells()
VARIABLE_K_FP8 = _VariableKFP8Cells()


class GroupedGEMMFP8KernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = GROUPED_M_FP8
    _backends = {
        BackendType.CK: BackendEntry(GROUPED_M_FP8.backend("ck")),
        BackendType.HIPBLASLT: BackendEntry(GROUPED_M_FP8.backend("hipblaslt"), autotune=False),
        BackendType.FLYDSL: BackendEntry(GROUPED_M_FP8.backend("flydsl")),
    }
    _cache = TuneCache(1024)

    @staticmethod
    def _group_step(kwargs):
        """The rows an MXFP8 quantizer pads every group of ``a`` to (contracts/grouped_gemm_mxfp8.py)."""
        return _MX_ROW_PAD if kwargs["granularity"] == MX else 1

    @classmethod
    def request_meta(cls, **kwargs):
        return grouped_m_meta(**kwargs)

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, the admission of its Cells and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)


class GroupedGEMMFP8VariableKKernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = VARIABLE_K_FP8
    _backends = {
        BackendType.CK: BackendEntry(VARIABLE_K_FP8.backend("ck")),
        BackendType.HIPBLASLT: BackendEntry(VARIABLE_K_FP8.backend("hipblaslt")),
        BackendType.FLYDSL: BackendEntry(VARIABLE_K_FP8.backend("flydsl")),
    }
    _cache = TuneCache(1024)

    @staticmethod
    def _grouped_length(kwargs):
        """The rows of ``a``, or its columns for the column copies of the MX formats."""
        return int(kwargs["a"].size(0 if kwargs["trans_a"] else 1))

    @staticmethod
    def _group_step(kwargs):
        """The columns every MXFP8 group is a multiple of (contracts/grouped_gemm_mxfp8_variable_k.py)."""
        return mx.K_STEP if kwargs["granularity"] == MX else 1

    @classmethod
    def request_meta(cls, **kwargs):
        return variable_k_meta(**kwargs)

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, the admission of its Cells and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)


# ---- what the front ends ask before they quantize: the MXFP8 grouped GEMMs of a GPU ----


def _mxfp8_takes(dispatcher, arch: str) -> Optional[Dict[str, list]]:
    """What the kernel that the MXFP8 calls of a dispatcher run on ``arch`` for what the user set takes: a Cell's
    ``takes``, or a library's ``TAKES`` (``CellDispatcher.takes``)."""
    harness = dispatcher._cells.mx_harness
    return dispatcher.takes(arch, harness, "NT", pinned_for(harness, PrecisionType.FP8))


@torch.compiler.assume_constant_result
def mxfp8_operand_format(device_index: int) -> str:
    """How the MXFP8 grouped GEMMs of a GPU read the activations and gradients (``common/operand_format/mx.py``), so
    that a front end quantizes every operand into it: the first ``operand_format`` of the grouped-M kernel they run for
    what the user set (:func:`_mxfp8_takes`) where the variable-K one reads it too, else ``row_major``. A compiled
    graph keeps the answer it was traced with."""
    arch = arch_of(device_index)
    first = operand_formats(_mxfp8_takes(GroupedGEMMFP8KernelDispatcher, arch))[0]
    variable_k = operand_formats(_mxfp8_takes(GroupedGEMMFP8VariableKKernelDispatcher, arch))
    return first if first in variable_k else mx.ROW_MAJOR


def mxfp8_reads_k_blocked(device_index: int) -> bool:
    """Whether the MXFP8 grouped GEMM of a GPU reads expert weights stored K-blocked (``mx.B_K_BLOCKED``): the
    grouped-M Cell it runs for what the user set (:func:`_mxfp8_takes`) takes that format. Both copies of a weight
    are B operands of that GEMM; the variable-K one reads none."""
    takes = _mxfp8_takes(GroupedGEMMFP8KernelDispatcher, arch_of(device_index))
    return mx.B_K_BLOCKED in operand_formats(takes)


def adds_mx_into(out: torch.Tensor) -> bool:
    """Whether the MXFP8 weight gradient of the GPU of ``out`` (the current GPU for a tensor on the host) adds into it
    in its epilogue, for what the user set: the variable-K kernel it runs (:func:`_mxfp8_takes`) adds into ``out``
    (``_dispatch_cells.adds_into``). False where nothing runs it. Auto-tune times the candidates on a buffer of its
    own (``GroupedDispatcher``), so the caller's ``out`` is added into once."""
    return adds_into(_mxfp8_takes(GroupedGEMMFP8VariableKKernelDispatcher, arch_of(out.device.index)), out)


# ---- the calls ----


def grouped_gemm_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    num_cu: int | None = None,
    group_offs_out: torch.Tensor | None = None,
    b_k_blocked: bool = False,
) -> torch.Tensor:
    """``out[rows of g] = a[rows of g] @ op(b[g])``: ``a`` ``[M, K]``, ``b`` ``[G, N, K]`` when ``trans_b``, else
    ``[G, K, N]``; ``out`` ``[M, N]``, zero in the rows past the last group.

    ``group_offs_out``: where each group starts in ``out``, when ``a`` is padded per group and ``out`` is not (MXFP8).
    ``b_k_blocked``: ``b``'s codes are stored in blocks along K, a layout of gfx950's MXFP8 Cell."""
    harness = _harness(granularity, False)
    out = GroupedGEMMFP8KernelDispatcher.dispatch(
        _default(a, harness),
        pinned_for(harness, PrecisionType.FP8),
        a=a,
        b=b,
        a_scales=a_scales,
        b_scales=b_scales,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
        group_offs_out=group_offs_out,
        b_k_blocked=b_k_blocked,
    )
    # Over-allocated output: zero the unwritten tail past the tight write bound (group_offs_out for MX, group_offs
    # otherwise), so the caller's [:total_m] slice never exposes uninitialized rows.
    return grouped_gemm_output_tail_kernel(out, group_offs_out if group_offs_out is not None else group_offs)


def grouped_gemm_fp8_variable_k(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    num_cu: int | None = None,
) -> torch.Tensor:
    """``out[g] = op(a of g) @ op(b of g)``, each transposed when ``trans_c``: ``a`` and ``b`` hold the units each group
    contracts over, as rows (``trans_a``, not ``trans_b``: ``a.T @ b``) or, for MXFP8, as columns (neither:
    ``a @ b.T``)."""
    harness = _harness(granularity, True)
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, harness),
        pinned_for(harness, PrecisionType.FP8),
        a=a,
        b=b,
        a_scales=a_scales,
        b_scales=b_scales,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
    )


def grouped_gemm_fp8_variable_k_into(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    out: torch.Tensor,
    num_cu: int | None = None,
    may_store: bool = False,
) -> bool:
    """:func:`grouped_gemm_fp8_variable_k` added to ``out``, in one kernel.

    ``may_store``: ``out`` holds nothing the caller needs, so a kernel may store the product instead, which saves
    reading ``out``. Returns whether it did: ``True`` says that every element of ``out`` was replaced, ``False``
    that the product was added to what was there. A pinned MXFP8 Cell stores into an fp32 ``out`` where its
    harness's ``write`` form says it can (``_select.stores_allowed``)."""
    harness = _harness(granularity, True)
    pinned = pinned_for(harness, PrecisionType.FP8)
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, harness, accumulate=True),
        pinned,
        a=a,
        b=b,
        a_scales=a_scales,
        b_scales=b_scales,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
        inplace_add_to_out=True,
        out=out,
        may_store=stores_allowed(may_store, pinned),
    )
