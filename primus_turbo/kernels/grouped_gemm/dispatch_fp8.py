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

``kernels/grouped_gemm/dispatch.py`` is the bf16 counterpart. One expert is not special here: its rows run through
the same kernels. An MXFP8 call is worded for the Kernel Cells of its harness (``_harness/grouped_gemm_mxfp8.py``,
``_harness/grouped_gemm_mxfp8_variable_k.py``), which no other backend runs; which Cell runs it by default is in
``defaults/``. Tensorwise and rowwise calls have no harness: CK and hipBLASLt run them.
"""

import functools
from typing import Dict, Optional, Tuple

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of, build_ck
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.operand_format import mx
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.kernels import CellError
from primus_turbo.kernels._cell import OPERAND_FORMAT
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache, written_buffer_key
from primus_turbo.kernels._dispatch_cells import Call, CellDispatcher, cell_of, dtype_name
from primus_turbo.kernels.grouped_gemm import defaults
from primus_turbo.kernels.grouped_gemm.dispatch import HIPBLASLT_WAITS, GroupedDispatcher, library_default
from primus_turbo.kernels.grouped_gemm.dispatch_cells import GroupedCells, cap_cu, int64

__all__ = [
    "GROUPED_M_MX",
    "VARIABLE_K_MX",
    "adds_mx_into",
    "grouped_gemm_fp8",
    "grouped_gemm_fp8_variable_k",
    "grouped_gemm_fp8_variable_k_into",
    "mxfp8_operand_format",
    "mxfp8_reads_k_blocked",
]


def _default(
    a: torch.Tensor, contract: str, granularity: ScalingGranularity, accumulate: bool = False
) -> BackendChoice:
    """The default backend: for MXFP8, that of its ``contract`` on the GPU of ``a`` (``defaults/``), and the library's
    elsewhere."""
    arch = arch_of(a.device.index)
    backend = None
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        backend = defaults.of(arch).backend.get(contract)
    return BackendChoice(backend=backend or library_default(arch, accumulate))


_COMMON_SUPPORTED_DTYPES = (
    (float8_e4m3, float8_e4m3, torch.float16),
    (float8_e4m3, float8_e4m3, torch.bfloat16),
    (float8_e5m2, float8_e5m2, torch.float16),
    (float8_e5m2, float8_e5m2, torch.bfloat16),
)

_HYBRID_SUPPORTED_DTYPES = (
    (float8_e4m3, float8_e5m2, torch.float16),
    (float8_e4m3, float8_e5m2, torch.bfloat16),
    (float8_e5m2, float8_e4m3, torch.float16),
    (float8_e5m2, float8_e4m3, torch.bfloat16),
)


class GroupedGEMMFP8CKBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

    @staticmethod
    def can_handle(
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
        num_cu: int | None,
        **kwargs,
    ) -> bool:
        supported = True
        # check the CK backend was compiled into this build
        supported &= build_ck()
        supported &= arch_of(a.device.index) != "gfx1250"
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8CKBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8CKBackend.SUPPORTED_GRANULARITIES
        supported &= not trans_a
        return supported

    @staticmethod
    def execute(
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
        num_cu: int | None,
        **kwargs,
    ):
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm_fp8(
            a,
            b,
            a_scales,
            b_scales,
            group_lens,
            group_offs,
            trans_a,
            trans_b,
            out_dtype,
            granularity.name,
            num_cu,
        )


class GroupedGEMMFP8VariableKCKBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

    @staticmethod
    def can_handle(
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
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        # check the CK backend was compiled into this build
        supported &= build_ck()
        supported &= arch_of(a.device.index) != "gfx1250"
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8VariableKCKBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8VariableKCKBackend.SUPPORTED_GRANULARITIES
        supported &= trans_a and not trans_b
        return supported

    @staticmethod
    def execute(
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
        num_cu: int | None,
        **kwargs,
    ):
        if trans_c:
            lhs, rhs = b, a
            lhs_scales, rhs_scales = b_scales, a_scales
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            lhs_scales, rhs_scales = a_scales, b_scales
            trans_lhs, trans_rhs = trans_a, trans_b
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm_fp8_variable_k(
            lhs,
            rhs,
            lhs_scales,
            rhs_scales,
            group_lens,
            group_offs,
            trans_lhs,
            trans_rhs,
            out_dtype,
            granularity.name,
            num_cu,
        )


class GroupedGEMMFP8HipblasltBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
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
        num_cu: int | None,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8HipblasltBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8HipblasltBackend.SUPPORTED_GRANULARITIES
        supported &= not trans_a
        return supported

    @staticmethod
    def execute(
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
        num_cu: int | None,
        **kwargs,
    ):
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm_fp8(
            a,
            b,
            a_scales,
            b_scales,
            group_lens,
            group_offs,
            trans_a,
            trans_b,
            out_dtype,
            granularity.name,
            HIPBLASLT_WAITS,
        )


class GroupedGEMMFP8VariableKHipblasltBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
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
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8VariableKHipblasltBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8VariableKHipblasltBackend.SUPPORTED_GRANULARITIES
        supported &= trans_a and not trans_b

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and out.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )

        return supported

    @staticmethod
    def execute(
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
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        if trans_c:
            lhs, rhs = b, a
            lhs_scales, rhs_scales = b_scales, a_scales
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            lhs_scales, rhs_scales = a_scales, b_scales
            trans_lhs, trans_rhs = trans_a, trans_b
        beta = 1.0 if inplace_add_to_out else 0.0
        out = torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm_fp8(
            lhs,
            rhs,
            lhs_scales,
            rhs_scales,
            group_lens,
            group_offs,
            trans_lhs,
            trans_rhs,
            out_dtype,
            granularity.name,
            HIPBLASLT_WAITS,
            beta,
            out,
        )
        return False if inplace_add_to_out else out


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
_NOT_MX = "it is not an MXFP8 call: no harness has words for FP8 scaled per tensor or per row"


def _raw_scales(scale: torch.Tensor, lead: tuple, rows: int, k: int) -> bool:
    """Whether ``scale`` holds the row-major scales of ``[*lead, rows, k]`` codes."""
    return scale.shape == (*lead, rows, k // mx.MX_BLOCK) and scale.dtype in _E8M0


class _GroupedMMXCells(GroupedCells):
    harness = "grouped_gemm_mxfp8"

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
        call = Call(arch_of(a.device.index), "NT", _PRECISION[a.dtype, b.dtype], shape, True, form)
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


GROUPED_M_MX = _GroupedMMXCells()


class _VariableKMXCells(GroupedCells):
    harness = "grouped_gemm_mxfp8_variable_k"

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
            Call(arch, "NT", precision, shape, True, stored + _write(write) + _OUT[written], (write,))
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


VARIABLE_K_MX = _VariableKMXCells()


class GroupedGEMMFP8KernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = GROUPED_M_MX
    _backends = {
        BackendType.CK: BackendEntry(GROUPED_M_MX.backend("ck", GroupedGEMMFP8CKBackend)),
        BackendType.HIPBLASLT: BackendEntry(
            GROUPED_M_MX.backend("hipblaslt", GroupedGEMMFP8HipblasltBackend), autotune=False
        ),
        BackendType.FLYDSL: BackendEntry(GROUPED_M_MX.backend("flydsl")),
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
    _cells = VARIABLE_K_MX
    _backends = {
        BackendType.CK: BackendEntry(VARIABLE_K_MX.backend("ck", GroupedGEMMFP8VariableKCKBackend)),
        BackendType.HIPBLASLT: BackendEntry(
            VARIABLE_K_MX.backend("hipblaslt", GroupedGEMMFP8VariableKHipblasltBackend)
        ),
        BackendType.FLYDSL: BackendEntry(VARIABLE_K_MX.backend("flydsl")),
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


# ---- the calls ----


def _pinned(harness: str | None = None) -> BackendChoice | None:
    """What the user pinned for the calls of a harness (``kernels/grouped_gemm/dispatch.py``'s ``_pinned``): a pinned
    Cell is that of the calls of its own harness, and the others go on as if nothing was. ``harness`` None: the
    setting itself."""
    pinned = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.FP8)
    if harness is None or pinned is None or pinned.kernel is None:
        return pinned
    try:
        return pinned if cell_of(pinned.kernel).harness == harness else None
    except CellError:
        return pinned  # no such Cell: the dispatcher says so


# ---- what the front ends ask before they quantize: the MXFP8 grouped GEMMs of a GPU ----


def _mxfp8_takes(arch: str, harness: str) -> Optional[Dict[str, list]]:
    """The ``takes`` of the Cell that the MXFP8 calls of ``harness`` run on ``arch`` for what the user set
    (:func:`_cell_takes`)."""
    pinned = _pinned(harness)
    return _cell_takes(arch, harness, getattr(pinned, "backend", None), getattr(pinned, "kernel", None))


@functools.lru_cache(maxsize=None)
def _cell_takes(
    arch: str, harness: str, backend: Optional[BackendType], kernel: Optional[str]
) -> Optional[Dict[str, list]]:
    """The ``takes`` of the Cell that the MXFP8 calls of ``harness`` run on ``arch``: the pinned ``kernel``, else the
    Cell of the pinned ``backend``, else of the default one (``defaults/<arch>.py``); None where that backend runs no
    Cell for them (a library). Kept per answer: manifests and defaults do not change in a process, and front ends ask
    at every call."""
    if kernel is not None:
        try:
            cell = cell_of(kernel)
        except CellError:  # the dispatcher says so when the call runs
            return None
        return cell.takes if cell.harness == harness else None
    if backend is None:
        backend = defaults.of(arch).backend.get(harness)
    entry = _MX_DISPATCHERS[harness]._backends.get(backend)
    found = None if entry is None else defaults.cell(arch, entry.impl.technology, harness, "NT")
    return None if found is None else cell_of(found[0]).takes


def _formats(takes: Optional[Dict[str, list]]) -> list:
    return [mx.ROW_MAJOR] if takes is None else takes.get(OPERAND_FORMAT, [mx.ROW_MAJOR])


@torch.compiler.assume_constant_result
def mxfp8_operand_format(device_index: int) -> str:
    """How the MXFP8 grouped GEMMs of a GPU read the activations and gradients (``common/operand_format/mx.py``), so
    that a front end quantizes every operand into it: the first ``operand_format`` of the grouped-M Cell they run for
    what the user set (:func:`_mxfp8_takes`) where the variable-K Cell reads it too, else ``row_major``, which the
    libraries read. A compiled graph keeps the answer it was traced with."""
    arch = arch_of(device_index)
    first = _formats(_mxfp8_takes(arch, GROUPED_M_MX.harness))[0]
    return first if first in _formats(_mxfp8_takes(arch, VARIABLE_K_MX.harness)) else mx.ROW_MAJOR


def mxfp8_reads_k_blocked(device_index: int) -> bool:
    """Whether the MXFP8 grouped GEMM of a GPU reads expert weights stored K-blocked (``mx.B_K_BLOCKED``): the
    grouped-M Cell it runs for what the user set (:func:`_mxfp8_takes`) takes that format. Both copies of a weight
    are B operands of that GEMM; the variable-K one reads none."""
    takes = _mxfp8_takes(arch_of(device_index), GROUPED_M_MX.harness)
    return mx.B_K_BLOCKED in _formats(takes)


def adds_mx_into(out: torch.Tensor) -> bool:
    """Whether the MXFP8 weight gradient of the GPU of ``out`` (the current GPU for a tensor on the host) adds into it
    in its epilogue, for what the user set: the ``takes`` of the variable-K Cell it runs (:func:`_mxfp8_takes`) name
    ``write: add`` and the dtype of ``out``, and ``out`` is contiguous and, for a Cell that reads ``block16``, aligned
    as that format has it. False where a library runs it. Auto-tune times the candidates on a buffer of its own
    (``GroupedDispatcher``), so the caller's ``out`` is added into once."""
    if not out.is_contiguous():
        return False
    takes = _mxfp8_takes(arch_of(out.device.index), VARIABLE_K_MX.harness)
    if takes is None:
        return False
    if "add" not in takes.get("write", ()) or _OUT_NAME.get(out.dtype) not in takes.get("out", ("bf16",)):
        return False
    return mx.BLOCK16 not in _formats(takes) or out.data_ptr() % mx.ALIGNMENT == 0


_MX_DISPATCHERS = {
    GROUPED_M_MX.harness: GroupedGEMMFP8KernelDispatcher,
    VARIABLE_K_MX.harness: GroupedGEMMFP8VariableKKernelDispatcher,
}
# the names of the harnesses' out
_OUT_NAME = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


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
    out = GroupedGEMMFP8KernelDispatcher.dispatch(
        _default(a, GROUPED_M_MX.harness, granularity),
        _pinned(GROUPED_M_MX.harness),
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
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, VARIABLE_K_MX.harness, granularity),
        _pinned(VARIABLE_K_MX.harness),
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
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, VARIABLE_K_MX.harness, granularity, accumulate=True),
        _pinned(VARIABLE_K_MX.harness),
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
