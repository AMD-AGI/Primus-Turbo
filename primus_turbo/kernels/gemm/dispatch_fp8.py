###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FP8 GEMM (tensorwise, rowwise, blockwise and MXFP8 scales): how a call reads in the words of the Kernel Cells'
harnesses, the backends, and the dispatcher that has them. ``dispatch.py`` chooses among them. A new Cell needs no
change here (``primus_turbo/kernels/gemm/README.md``).

The operands come quantized, as codes and inverse scales. The shape of the scales, not only the shape of the operands,
decides which harness a call belongs to and which kernels can read it.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.kernels._dispatch import BackendEntry, TuneCache
from primus_turbo.kernels._dispatch_cells import Call, CellDispatcher, dtype_name
from primus_turbo.kernels.gemm import defaults
from primus_turbo.kernels.gemm.contracts._fp8 import (
    _FORMS,
    _PRECISION,
    CONTRACT,
    _calls_of,
    contract_of,
    request_meta,
)
from primus_turbo.kernels.gemm.dispatch_request import GEMMCells
from primus_turbo.kernels.gemm.libraries.ck import GEMMFP8CKBackend
from primus_turbo.kernels.gemm.libraries.hipblaslt import GEMMFP8HipBLASLtBackend

__all__ = ["CELLS", "CONTRACT", "GEMMFP8KernelDispatcher", "contract_of", "prefers_nt", "request_meta"]


def prefers_nt() -> bool:
    """Whether the gradients of an NT product are better computed as NT products of transposed operands."""
    return defaults.of(arch_of(torch.cuda.current_device())).gradients_as_nt


class _GEMMFP8Cells(GEMMCells):
    harnesses = tuple(CONTRACT.values())

    @staticmethod
    def _precision(harness: str, a: torch.Tensor, b: torch.Tensor) -> Optional[str]:
        return _PRECISION.get((harness == "gemm_mxfp8", a.dtype, b.dtype))

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        """The words of a call (:func:`_calls_of`), from the metadata the dispatch worked out (``_meta``), else from the
        arguments."""
        return _calls_of(_meta if _meta is not None else request_meta(**kwargs))

    def why_no_call(
        self,
        cell,
        a,
        a_scale_inv,
        b,
        b_scale_inv,
        out_dtype,
        granularity,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ) -> str:
        if a.ndim != 2 or b.ndim != 2:
            return f"the operands are not 2-D ({a.ndim}-D and {b.ndim}-D)"
        if not a.is_cuda or any(t.device != a.device for t in (b, a_scale_inv, b_scale_inv)):
            return "the operands are not on one GPU"
        harness, written = CONTRACT[granularity], out.dtype if inplace_add_to_out else out_dtype
        if cell.harness != harness:
            return f"it is a Cell of {cell.operator} ({cell.harness}), and this call is of {harness}"
        if (harness, written, inplace_add_to_out) not in _FORMS:
            adds = (harness, torch.bfloat16, True) in _FORMS
            return (
                self.why_no_form("write", "add")
                if inplace_add_to_out and not adds
                else f"it does not write {dtype_name(written)}"
            )
        if self._precision(cell.harness, a, b) is None:
            return f"it takes {cell.precisions}, the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}"
        scales = f"a_scale_inv {tuple(a_scale_inv.shape)}, b_scale_inv {tuple(b_scale_inv.shape)}"
        return (
            f"the transpositions name no layout of {harness}, or the shapes of the operands, the scales and the output "
            f"are not those of its contract (a {tuple(a.shape)}, b {tuple(b.shape)}, {scales})"
        )

    def run(
        self,
        entry,
        call,
        a,
        a_scale_inv,
        trans_a,
        b,
        b_scale_inv,
        trans_b,
        out_dtype,
        trans_c,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        (_, m), (_, n), _ = call.shape
        form = (
            {field: value for field, value in call.form if field != "out"} if call.form else {}
        )  # out: the tensor
        if "trans_c" in form:
            sa, sb, m, n = a_scale_inv, b_scale_inv, n, m
        elif trans_c:
            a, sa, b, sb = b, b_scale_inv, a, a_scale_inv
        else:
            sa, sb = a_scale_inv, b_scale_inv
        if call.harness in ("gemm_fp8_tensorwise", "gemm_fp8_rowwise"):  # (a view costs half a microsecond)
            sa = sa if sa.ndim == 1 else sa.view(-1)
            sb = sb if sb.ndim == 1 else sb.view(-1)
        if not inplace_add_to_out:
            out = torch.empty((m, n), dtype=out_dtype, device=a.device)
            entry(a, sa, b, sb, out, **form)
            return out
        entry(a, sa, b, sb, out, **form)
        return "write" not in form  # an accumulation worded with out replaced stored the product


CELLS = _GEMMFP8Cells()


class GEMMFP8KernelDispatcher(CellDispatcher):
    """The FP8 GEMM. Auto-tune times every implementation that takes a call, the Kernel Cells of its harness included,
    keeps the winner in this process, and with a backend pinned times that backend's implementations alone."""

    _cells = CELLS
    # Each backend offers the Kernel Cells of its technology before its own kernel, as in dispatch_bf16.py. TURBO is the
    # hand-tuned HIP Cells, and like TRITON and FLYDSL it is Cells only.
    _backends = {
        BackendType.TURBO: BackendEntry(CELLS.backend("hip")),
        BackendType.HIPBLASLT: BackendEntry(CELLS.backend("hipblaslt", GEMMFP8HipBLASLtBackend)),
        BackendType.CK: BackendEntry(CELLS.backend("ck", GEMMFP8CKBackend)),
        BackendType.TRITON: BackendEntry(CELLS.backend("triton")),
        BackendType.FLYDSL: BackendEntry(CELLS.backend("flydsl")),
    }
    _cache = TuneCache(1024)

    @classmethod
    def request_meta(
        cls,
        a,
        a_scale_inv,
        trans_a,
        b,
        b_scale_inv,
        trans_b,
        out_dtype,
        trans_c,
        granularity,
        inplace_add_to_out=False,
        out=None,
        may_store=False,
        **kwargs,
    ) -> tuple:
        meta = request_meta(
            a,
            a_scale_inv,
            trans_a,
            b,
            b_scale_inv,
            trans_b,
            out_dtype,
            trans_c,
            granularity,
            inplace_add_to_out,
            out,
            may_store,
        )
        a_shape, b_shape = meta[1][0], meta[4][0]
        # two matrices over one contraction, as get_gemm_logical_shape asserts
        assert len(a_shape) == 2 and len(b_shape) == 2, (
            f"Expected both a and b to be 2D tensors, but got a.ndim={len(a_shape)}, b.ndim={len(b_shape)}"
        )
        ka, kb = a_shape[0 if trans_a else 1], b_shape[1 if trans_b else 0]
        assert ka == kb, f"GEMM K mismatch: a has K={ka}, b has K={kb}"
        return meta

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, the admission of its libraries and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)
