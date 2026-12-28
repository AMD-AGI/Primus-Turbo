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

``api.py`` is the bf16 counterpart. One expert is not special here: its rows run through
the same kernels. An MXFP8 call is worded for the Kernel Cells of its harness (``_harness/grouped_gemm_mxfp8.py``,
``_harness/grouped_gemm_mxfp8_variable_k.py``), which no other backend runs; which Cell runs it by default is in
``policies/``. Tensorwise and rowwise calls have no harness: CK and hipBLASLt run them.
"""

from typing import Dict, Optional, Tuple

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.operand_format import mx
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.dispatch._cells import (
    Call,
    CellDispatcher,
    adds_into,
    dtype_name,
    operand_formats,
)
from primus_turbo.dispatch._select import BackendEntry, TuneCache, written_buffer_key
from primus_turbo.dispatch.grouped_gemm import policies
from primus_turbo.dispatch.grouped_gemm._cells import GroupedCells, int64
from primus_turbo.dispatch.grouped_gemm.api import GroupedDispatcher, library_default, pinned_for
from primus_turbo.kernels.grouped_gemm.contracts._grouped import cap_cu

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


_SCALED = (ScalingGranularity.TENSORWISE, ScalingGranularity.ROWWISE)
# (granularity, variable-K) -> the harness of the calls: kernels/grouped_gemm/_harness/<harness>.py
HARNESS = {
    (ScalingGranularity.TENSORWISE, False): "grouped_gemm_fp8_tensorwise",
    (ScalingGranularity.ROWWISE, False): "grouped_gemm_fp8_rowwise",
    (ScalingGranularity.MX_BLOCKWISE, False): "grouped_gemm_mxfp8",
    (ScalingGranularity.TENSORWISE, True): "grouped_gemm_fp8_tensorwise_variable_k",
    (ScalingGranularity.ROWWISE, True): "grouped_gemm_fp8_rowwise_variable_k",
    (ScalingGranularity.MX_BLOCKWISE, True): "grouped_gemm_mxfp8_variable_k",
}


def _harness(granularity: ScalingGranularity, variable_k: bool) -> str:
    """The harness of the calls of a granularity; that of MXFP8 for one no harness has words for, which no Cell
    takes."""
    return HARNESS.get((granularity, variable_k)) or HARNESS[ScalingGranularity.MX_BLOCKWISE, variable_k]


def _default(a: torch.Tensor, harness: str, accumulate: bool = False) -> BackendChoice:
    """The default backend of the calls of a ``harness`` on the GPU of ``a``: that of ``policies/``, else the
    library's (``api.library_default``)."""
    arch = arch_of(a.device.index)
    backend = policies.of(arch).backend.get(harness)
    return BackendChoice(backend=backend or library_default(arch, harness, accumulate))


def _scale_layout(a_scales, b_scales) -> tuple:
    """The scales' ranks, for the tune caches' keys: equal shapes and dtypes come in two MX formats (row-major scales,
    and the rank-4 ones of block16), and a cached choice runs without ``can_handle``."""
    return getattr(a_scales, "ndim", None), getattr(b_scales, "ndim", None)


# ---- an MXFP8 call in the words of its harnesses ----

_FORMAT = {float8_e4m3: "e4m3", float8_e5m2: "e5m2"}
# (dtype of a, dtype of b) -> the precision as the harnesses name it
_PRECISION = {
    (da, db): f"mxfp8_{fa}" + ("" if fa == fb else f"x{fb}")
    for da, fa in _FORMAT.items()
    for db, fb in _FORMAT.items()
}
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)  # the bytes of the scales
_OUT = {torch.bfloat16: (), torch.float16: (("out", "fp16"),), torch.float32: (("out", "fp32"),)}
_NOT_MX = "it is not an MXFP8 call"
# (dtype of a, dtype of b) -> the precision of FP8 scaled per tensor or per row, as the harnesses name it
_FP8_PRECISION = {
    (da, db): f"fp8_{fa}" + ("" if fa == fb else f"x{fb}")
    for da, fa in _FORMAT.items()
    for db, fb in _FORMAT.items()
}


def _raw_scales(scale: torch.Tensor, lead: tuple, rows: int, k: int) -> bool:
    """Whether ``scale`` holds the row-major scales of ``[*lead, rows, k]`` codes."""
    return scale.shape == (*lead, rows, k // mx.MX_BLOCK) and scale.dtype in _E8M0


class _GroupedMMX:
    """A grouped-M MXFP8 call in the words of its harness."""

    harness = HARNESS[ScalingGranularity.MX_BLOCKWISE, False]

    def calls(
        self,
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        trans_a,
        trans_b,
        out_dtype,
        granularity,
        num_cu,
        b_k_blocked=False,
        **kwargs,
    ) -> Tuple[Call, ...]:
        """NT, ``b`` ``[g, n, k]``, in the format its operands are stored in. A limit on the CUs is a hint: the call is
        worded with the form ``cap_cu`` first, and without it for a Cell that does not take it."""
        if self._unsaid(a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity):
            return ()
        stored = self._format(a, a_scales, b, b_scales, b_k_blocked)
        if stored is None:
            return ()
        g, n, k = b.shape
        form = (() if stored == mx.ROW_MAJOR else (("operand_format", stored),)) + _OUT[out_dtype]
        shape = (("g", g), ("m", max(1, a.shape[0])), ("n", n), ("k", k))
        call = Call(
            arch_of(a.device.index), "NT", _PRECISION[a.dtype, b.dtype], shape, True, form, (), self.harness
        )
        if not cap_cu(num_cu, a.device):
            return (call,)
        return (call._replace(form=form + (("cap_cu", True),)), call)

    @staticmethod
    def _unsaid(
        a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity
    ) -> Optional[str]:
        """What of a call, the scales aside, the harness has no words for."""
        if granularity != ScalingGranularity.MX_BLOCKWISE:
            return _NOT_MX
        if trans_a or not trans_b or a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[2]:
            return "the operands are not a [m, k] and b [g, n, k]"
        if not a.is_cuda or any(t.device != a.device for t in (b, a_scales, b_scales, group_offs)):
            return "the operands, their scales and the offsets are not on one GPU"
        if (a.dtype, b.dtype) not in _PRECISION:
            return f"the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}, not E4M3 or E5M2"
        if out_dtype not in (torch.bfloat16, torch.float16):
            return f"it writes {dtype_name(out_dtype)}, not bfloat16 or float16"
        if min(b.shape) < 1 or b.shape[2] % mx.K_STEP:
            return f"b is {tuple(b.shape)}: n and k are at least 1, and k is a multiple of {mx.K_STEP}"
        if group_offs.numel() != b.shape[0] + 1:
            return f"group_offs has {group_offs.numel()} offsets, not one more than the {b.shape[0]} groups"
        return None

    @staticmethod
    def _format(a, a_scales, b, b_scales, b_k_blocked) -> Optional[str]:
        """How the operands are stored (``common/operand_format/mx.py``), or None for scales of none of the formats."""
        g, n, k = b.shape
        if a_scales.dim() == 4:
            # (n: the packed scales of b hold 32 of its rows of one group)
            block16 = (
                not b_k_blocked and n % mx.SCALE_ROWS == 0 and mx.is_block16(a, a_scales, b, b_scales, (g,))
            )
            return mx.BLOCK16 if block16 else None
        if not (_raw_scales(a_scales, (), a.shape[0], k) and _raw_scales(b_scales, (g,), n, k)):
            return None
        return mx.B_K_BLOCKED if b_k_blocked else mx.ROW_MAJOR

    def why_no_call(
        self, cell, a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity, **kwargs
    ) -> str:
        return self._unsaid(
            a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity
        ) or (
            f"the scales a_scales {tuple(a_scales.shape)} and b_scales {tuple(b_scales.shape)} are of no format of "
            f"common/operand_format/mx.py for these operands, or n is not a multiple of {mx.SCALE_ROWS} for block16"
        )

    def run(
        self,
        entry,
        call,
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        out_dtype,
        num_cu,
        group_offs_out=None,
        **kwargs,
    ):
        """``a`` is read under ``group_offs`` and the result written tight under ``group_offs_out``."""
        form = dict(call.form)
        out = torch.empty((a.shape[0], dict(call.shape)["n"]), dtype=out_dtype, device=a.device)
        if a.shape[0]:
            more = {"operand_format": form["operand_format"]} if "operand_format" in form else {}
            if "cap_cu" in form:
                more["cap_cu"] = cap_cu(num_cu, a.device)
            offs_out = group_offs if group_offs_out is None else group_offs_out
            operands = (t.contiguous() for t in (a, a_scales, b, b_scales))
            entry(*operands, int64(group_offs), int64(offs_out), out, **more)
        return out


class _VariableKMX:
    """A variable-K MXFP8 call in the words of its harness."""

    harness = HARNESS[ScalingGranularity.MX_BLOCKWISE, True]

    def calls(
        self,
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        granularity,
        inplace_add_to_out=False,
        out=None,
        may_store=False,
        **kwargs,
    ) -> Tuple[Call, ...]:
        """The column copies, ``out[g] = a[:, cols of g] @ b[:, cols of g].T`` (NT); a transposed product is that of
        the operands exchanged. An fp32 ``out`` that may be replaced is overwritten where a Cell can, which saves
        reading it."""
        if self._unsaid(
            a,
            b,
            a_scales,
            b_scales,
            group_offs,
            trans_a,
            trans_b,
            trans_c,
            out_dtype,
            granularity,
            inplace_add_to_out,
            out,
        ):
            return ()
        lhs, lhs_scales, rhs, rhs_scales = (
            (b, b_scales, a, a_scales) if trans_c else (a, a_scales, b, b_scales)
        )
        stored = self._format(lhs, lhs_scales, rhs, rhs_scales)
        if stored is None or (stored == mx.BLOCK16 and inplace_add_to_out and out.data_ptr() % mx.ALIGNMENT):
            return ()
        written = out.dtype if inplace_add_to_out else out_dtype
        writes = ("overwrite",)
        if inplace_add_to_out:
            writes = ("overwrite", "add") if may_store and written == torch.float32 else ("add",)
        stored = () if stored == mx.ROW_MAJOR else (("operand_format", stored),)
        # (k: the columns, which every Cell takes none of)
        shape = (("g", group_offs.numel() - 1), ("m", lhs.shape[0]), ("n", rhs.shape[0]))
        shape += (("k", lhs.shape[1] or mx.K_STEP),)
        arch, precision = arch_of(a.device.index), _PRECISION[lhs.dtype, rhs.dtype]
        return tuple(
            Call(
                arch,
                "NT",
                precision,
                shape,
                True,
                stored + _write(write) + _OUT[written],
                (write,),
                self.harness,
            )
            for write in writes
        )

    @staticmethod
    def _unsaid(
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        granularity,
        inplace_add_to_out,
        out,
    ):
        """What of a call, the scales aside, the harness has no words for."""
        if granularity != ScalingGranularity.MX_BLOCKWISE:
            return _NOT_MX
        if trans_a or trans_b or a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[1]:
            return "the operands are not the column copies a [m, k] and b [n, k] over the same columns"
        if not a.is_cuda or any(t.device != a.device for t in (b, a_scales, b_scales, group_offs)):
            return "the operands, their scales and the offsets are not on one GPU"
        if (a.dtype, b.dtype) not in _PRECISION:
            return f"the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}, not E4M3 or E5M2"
        if min(a.shape[0], b.shape[0]) < 1 or a.shape[1] % mx.K_STEP or group_offs.numel() < 2:
            return f"a is {tuple(a.shape)} and b {tuple(b.shape)}: m and n are at least 1, k a multiple of {mx.K_STEP}"
        if inplace_add_to_out:
            g, m, n = (
                group_offs.numel() - 1,
                *((b.shape[0], a.shape[0]) if trans_c else (a.shape[0], b.shape[0])),
            )
            if out is None or tuple(out.shape) != (g, m, n) or not out.is_contiguous():
                return f"out is not a contiguous [{g}, {m}, {n}]"
            out_dtype = out.dtype
        if out_dtype not in _OUT:
            return f"it writes {dtype_name(out_dtype)}, not bfloat16, float16 or float32"
        return None

    @staticmethod
    def _format(lhs, lhs_scales, rhs, rhs_scales) -> Optional[str]:
        """How the operands are stored (``common/operand_format/mx.py``), or None for scales of none of the formats."""
        if lhs_scales.dim() == 4:
            return mx.BLOCK16 if mx.is_block16(lhs, lhs_scales, rhs, rhs_scales) else None
        k = lhs.shape[1]
        raw = _raw_scales(lhs_scales, (), lhs.shape[0], k) and _raw_scales(rhs_scales, (), rhs.shape[0], k)
        return mx.ROW_MAJOR if raw else None

    def why_no_call(
        self,
        cell,
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        granularity,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ) -> str:
        unsaid = self._unsaid(
            a,
            b,
            a_scales,
            b_scales,
            group_offs,
            trans_a,
            trans_b,
            trans_c,
            out_dtype,
            granularity,
            inplace_add_to_out,
            out,
        )
        return unsaid or (
            f"the scales a_scales {tuple(a_scales.shape)} and b_scales {tuple(b_scales.shape)} are of no format of "
            f"common/operand_format/mx.py for these operands, or out does not start at a multiple of {mx.ALIGNMENT} "
            "bytes for block16"
        )

    def run(
        self,
        entry,
        call,
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        trans_c,
        out_dtype,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        """The product; or, for a call that is given ``out``, whether ``out`` was replaced and not added to."""
        (write,) = call.how
        form = dict(call.form)
        lhs, lhs_scales, rhs, rhs_scales = (
            (b, b_scales, a, a_scales) if trans_c else (a, a_scales, b, b_scales)
        )
        if not inplace_add_to_out:
            shape = (group_offs.numel() - 1, lhs.shape[0], rhs.shape[0])
            out = torch.empty(shape, dtype=out_dtype, device=a.device)
        more = {"operand_format": form["operand_format"]} if "operand_format" in form else {}
        if write != "overwrite":
            more["write"] = write
        operands = (t.contiguous() for t in (lhs, lhs_scales, rhs, rhs_scales))
        entry(*operands, int64(group_offs), out, **more)
        return write == "overwrite" if inplace_add_to_out else out


def _write(write: str) -> tuple:
    return () if write == "overwrite" else (("write", write),)


# ---- a call scaled per tensor or per row in the words of its harness ----


def _scales_unsaid(granularity, a_scales, b_scales, a_count: int, b_count: int) -> Optional[str]:
    """What of the scales of a call scaled per tensor or per row the harness has no words for: float32, one element
    each per tensor; ``a_count`` and ``b_count`` per row."""
    if a_scales.dtype != torch.float32 or b_scales.dtype != torch.float32:
        return f"the scales are {dtype_name(a_scales.dtype)} and {dtype_name(b_scales.dtype)}, not float32"
    want = (1, 1) if granularity == ScalingGranularity.TENSORWISE else (a_count, b_count)
    if (a_scales.numel(), b_scales.numel()) != want:
        return f"a_scales {tuple(a_scales.shape)} and b_scales {tuple(b_scales.shape)} hold not {want[0]} and {want[1]}"
    return None


def _scales_of(granularity, a_scales, b_scales, a_shape: tuple, b_shape: tuple) -> tuple:
    """The scales as the harness shapes them: as they are per tensor, ``a_shape`` and ``b_shape`` per row."""
    if granularity == ScalingGranularity.TENSORWISE:
        return a_scales.contiguous(), b_scales.contiguous()
    return a_scales.reshape(a_shape).contiguous(), b_scales.reshape(b_shape).contiguous()


class _GroupedMScaled:
    """A grouped-M call scaled per tensor or per row in the words of its harness (``grouped_gemm_fp8_tensorwise``,
    ``grouped_gemm_fp8_rowwise``): ``a`` ``[m, k]``, ``b`` ``[g, n, k]`` (NT) or ``[g, k, n]`` (NN)."""

    @staticmethod
    def unsaid(
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        trans_a,
        trans_b,
        out_dtype,
        granularity,
        group_offs_out=None,
        b_k_blocked=False,
    ) -> Optional[str]:
        if trans_a or a.dim() != 2 or b.dim() != 3:
            return "the operands are not a [m, k] and b [g, n, k] or [g, k, n]"
        n, k = (b.shape[1], b.shape[2]) if trans_b else (b.shape[2], b.shape[1])
        if a.shape[1] != k:
            return f"a {tuple(a.shape)} and b {tuple(b.shape)} do not share k"
        if group_offs_out is not None or b_k_blocked:
            return "it places the groups of out apart from those of a, or reads b K-blocked, which only MXFP8 does"
        if not a.is_cuda or any(t.device != a.device for t in (b, a_scales, b_scales, group_offs)):
            return "the operands, their scales and the offsets are not on one GPU"
        if (a.dtype, b.dtype) not in _FP8_PRECISION:
            return f"the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}, not E4M3 or E5M2"
        if out_dtype not in (torch.bfloat16, torch.float16):
            return f"it writes {dtype_name(out_dtype)}, not bfloat16 or float16"
        if group_offs.numel() != b.shape[0] + 1:
            return f"group_offs has {group_offs.numel()} offsets, not one more than the {b.shape[0]} groups"
        return _scales_unsaid(granularity, a_scales, b_scales, a.shape[0], b.shape[0] * n)

    def calls(
        self, a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity, num_cu, **kwargs
    ) -> Tuple[Call, ...]:
        """A limit on the CUs is a hint: the call is worded with the form ``cap_cu`` first, and without it for a Cell
        that does not take it."""
        more = {f: kwargs[f] for f in ("group_offs_out", "b_k_blocked") if f in kwargs}
        if self.unsaid(
            a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity, **more
        ):
            return ()
        g, n, k = b.shape[0], b.shape[1] if trans_b else b.shape[2], a.shape[1]
        shape = (("g", g), ("m", max(1, a.shape[0])), ("n", n), ("k", k))
        harness = HARNESS[granularity, False]
        precision, form = _FP8_PRECISION[a.dtype, b.dtype], _OUT[out_dtype]
        call = Call(
            arch_of(a.device.index), "NT" if trans_b else "NN", precision, shape, True, form, (), harness
        )
        if not cap_cu(num_cu, a.device):
            return (call,)
        return (call._replace(form=form + (("cap_cu", True),)), call)

    def why_no_call(
        self, cell, a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity, **kwargs
    ):
        more = {f: kwargs[f] for f in ("group_offs_out", "b_k_blocked") if f in kwargs}
        return self.unsaid(
            a, b, a_scales, b_scales, group_offs, trans_a, trans_b, out_dtype, granularity, **more
        )

    @staticmethod
    def run(entry, call, a, b, a_scales, b_scales, group_offs, granularity, out_dtype, num_cu, **kwargs):
        shape = dict(call.shape)
        out = torch.empty((a.shape[0], shape["n"]), dtype=out_dtype, device=a.device)
        if a.shape[0]:
            more = {"cap_cu": cap_cu(num_cu, a.device)} if "cap_cu" in dict(call.form) else {}
            scales = _scales_of(granularity, a_scales, b_scales, (a.shape[0],), (shape["g"], shape["n"]))
            entry(a.contiguous(), scales[0], b.contiguous(), scales[1], int64(group_offs), out, **more)
        return out


class _VariableKScaled:
    """A variable-K call scaled per tensor or per row in the words of its harness
    (``grouped_gemm_fp8_tensorwise_variable_k``, ``grouped_gemm_fp8_rowwise_variable_k``): ``a`` ``[k, m]`` and ``b``
    ``[k, n]`` (``trans_a``, not ``trans_b``)."""

    @staticmethod
    def unsaid(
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
        inplace_add_to_out=False,
        out=None,
    ) -> Optional[str]:
        if not trans_a or trans_b or a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[0]:
            return "the operands are not a [k, m] and b [k, n] over the same rows"
        if not a.is_cuda or any(
            t.device != a.device for t in (b, a_scales, b_scales, group_lens, group_offs)
        ):
            return "the operands, their scales, the lengths and the offsets are not on one GPU"
        if (a.dtype, b.dtype) not in _FP8_PRECISION:
            return f"the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}, not E4M3 or E5M2"
        g = group_lens.numel()
        if group_offs.numel() != g + 1:
            return f"group_offs has {group_offs.numel()} offsets, not one more than the {g} groups"
        if inplace_add_to_out:
            m, n = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
            if out is None or tuple(out.shape) != (g, m, n) or not out.is_contiguous():
                return f"out is not a contiguous [{g}, {m}, {n}]"
            if out.dtype not in _OUT:
                return f"it adds into {dtype_name(out.dtype)}, not bfloat16, float16 or float32"
        elif out_dtype not in (torch.bfloat16, torch.float16):
            return f"it writes {dtype_name(out_dtype)}, not bfloat16 or float16"
        return _scales_unsaid(granularity, a_scales, b_scales, a.shape[1], b.shape[1])

    def calls(
        self,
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
    ) -> Tuple[Call, ...]:
        """A transposed product is that of the operands, and their scales, exchanged, ``(A.T B).T = B.T A``: a Cell
        that has no transposed store gets it worded that way. An fp32 ``out`` that may be replaced is overwritten
        where a Cell can, which saves reading it. A limit on the CUs is a hint: every wording with ``cap_cu`` comes
        before the same without it."""
        if self.unsaid(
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
            inplace_add_to_out,
            out,
        ):
            return ()
        written = out.dtype if inplace_add_to_out else out_dtype
        writes = ("overwrite",)
        if inplace_add_to_out:
            writes = ("overwrite", "add") if may_store and written == torch.float32 else ("add",)
        caps = (True, False) if cap_cu(num_cu, a.device) > 0 else (False,)
        arch, harness, k = arch_of(a.device.index), HARNESS[granularity, True], max(1, a.shape[0])
        calls = []
        for cap in caps:
            for write in writes:
                for exchanged in (False, True) if trans_c else (False,):
                    lhs, rhs = (b, a) if exchanged else (a, b)
                    form = _write(write) + _OUT[written]
                    form += (("trans_c", True),) if trans_c and not exchanged else ()
                    form += (("cap_cu", True),) if cap else ()
                    shape = (("g", group_lens.numel()), ("m", lhs.shape[1]), ("n", rhs.shape[1]), ("k", k))
                    precision = _FP8_PRECISION[lhs.dtype, rhs.dtype]
                    calls.append(Call(arch, "TN", precision, shape, True, form, (write, exchanged), harness))
        return tuple(calls)

    def why_no_call(
        self,
        cell,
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
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        return self.unsaid(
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
            inplace_add_to_out,
            out,
        )

    @staticmethod
    def run(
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
        write, exchanged = call.how
        form = dict(call.form)
        a_scales, b_scales = _scales_of(granularity, a_scales, b_scales, (a.shape[1],), (b.shape[1],))
        lhs, lhs_scales, rhs, rhs_scales = (
            (b, b_scales, a, a_scales) if exchanged else (a, a_scales, b, b_scales)
        )
        if not inplace_add_to_out:
            rows, cols = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
            out = torch.empty((group_lens.numel(), rows, cols), dtype=out_dtype, device=a.device)
        more = {}
        if write != "overwrite":
            more["write"] = write
        if "trans_c" in form:
            more["trans_c"] = True
        if "cap_cu" in form:
            more["cap_cu"] = cap_cu(num_cu, a.device)
        operands = (lhs.contiguous(), lhs_scales, rhs.contiguous(), rhs_scales)
        entry(*operands, int64(group_offs), int64(group_lens), out, **more)
        return write == "overwrite" if inplace_add_to_out else out


# ---- the FP8 Cells of a dispatcher: those of every harness, a call routed by its scales ----


class _FP8Cells(GroupedCells):
    """The Cells of the FP8 calls of one signature: each call is worded for the harness of its granularity
    (:data:`HARNESS`), MXFP8 by ``mx``, per tensor or per row by ``scaled``."""

    def __init__(self, variable_k: bool, mx_words, scaled_words):
        super().__init__()
        self._mx, self._scaled = mx_words, scaled_words
        self.mx_harness = mx_words.harness
        self.harnesses = tuple(h for (_, k), h in HARNESS.items() if k == variable_k)

    def _words(self, granularity):
        if granularity == ScalingGranularity.MX_BLOCKWISE:
            return self._mx
        return self._scaled if granularity in _SCALED else None

    def calls(self, granularity=None, **kwargs) -> Tuple[Call, ...]:
        words = self._words(granularity)
        return () if words is None else words.calls(granularity=granularity, **kwargs)

    def why_no_call(self, cell, granularity=None, **kwargs) -> str:
        words = self._words(granularity)
        if words is None:
            return f"no harness has words for FP8 scaled {getattr(granularity, 'name', granularity)}"
        return words.why_no_call(cell, granularity=granularity, **kwargs) or "it is not worded for this Cell"

    def run(self, entry, call, **kwargs):
        words = self._mx if call.harness == self.mx_harness else self._scaled
        return words.run(entry, call, **kwargs)


GROUPED_M_FP8 = _FP8Cells(False, _GroupedMMX(), _GroupedMScaled())
VARIABLE_K_FP8 = _FP8Cells(True, _VariableKMX(), _VariableKScaled())


class GroupedGEMMFP8KernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = GROUPED_M_FP8
    _backends = {
        BackendType.CK: BackendEntry(GROUPED_M_FP8.backend("ck")),
        BackendType.HIPBLASLT: BackendEntry(GROUPED_M_FP8.backend("hipblaslt"), autotune=False),
        BackendType.FLYDSL: BackendEntry(GROUPED_M_FP8.backend("flydsl")),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls,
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
        **kwargs,
    ):
        bs = b.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        b_k_blocked = kwargs.get("b_k_blocked", False)
        # bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity, b layout, scale layout
        key = (bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, False, granularity, b_k_blocked)
        return (*key, _scale_layout(a_scales, b_scales), num_cu)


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

    @classmethod
    def make_key(
        cls,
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
    ):
        bs = group_lens.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        if trans_c:
            m, n = n, m
        key = (bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity)
        into = written_buffer_key(inplace_add_to_out, out)
        return (*key, _scale_layout(a_scales, b_scales), into, bool(inplace_add_to_out and may_store))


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
    that the product was added to what was there. An MXFP8 Cell stores into an fp32 ``out`` where its harness's
    ``write`` form says it can; no other backend takes MXFP8 operands, so every write of one ``out`` runs on Cells."""
    harness = _harness(granularity, True)
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, harness, accumulate=True),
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
        inplace_add_to_out=True,
        out=out,
        may_store=may_store,
    )
