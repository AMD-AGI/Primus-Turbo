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

import functools
from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of, build_ck
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache
from primus_turbo.kernels._dispatch_cells import Call, CellDispatcher, dtype_name, meta_contiguous
from primus_turbo.kernels.gemm import defaults
from primus_turbo.kernels.gemm.contracts._fp8 import (
    _CONTRACT,
    _FORMS,
    _NAME,
    _PRECISION,
    CONTRACT,
    _calls_of,
    contract_of,
    request_meta,
)
from primus_turbo.kernels.gemm.dispatch_request import GEMMCells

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

# ---- the backends: what each technology runs outside its Cells, or for the calls no harness has words for ----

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


_ITEMSIZE = {"float32": 4, "bfloat16": 2, "float16": 2}
_LIBRARY_DTYPES = {
    (_NAME[a], _NAME[b], _NAME[c]) for a, b, c in _COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES
}


@functools.lru_cache(maxsize=4096)
def _hipblaslt_takes(meta: tuple) -> bool:
    """Whether hipBLASLt runs a call, from its request metadata alone (where it computes the contract is
    ``defaults.library``, asked apart)."""
    _, a, _, trans_a, b, _, trans_b, out_dtype, trans_c, granularity, add, into, _ = meta
    if len(a[0]) != 2 or len(b[0]) != 2:
        return False
    supported = True
    # the binding takes contiguous operands, and NN, NT or TN once trans_c has exchanged them
    exchanged = (not trans_b, not trans_a) if trans_c else (trans_a, trans_b)
    supported &= meta_contiguous(a[0], a[2]) and meta_contiguous(b[0], b[2]) and exchanged != (True, True)
    if granularity == "MX_BLOCKWISE":
        # NT, or the same with the operands exchanged, in whole blocks: the binding refuses the rest
        supported &= not trans_a and trans_b
        m, k = (a[0][1], a[0][0]) if trans_a else (a[0][0], a[0][1])
        n = b[0][0] if trans_b else b[0][1]
        supported &= m % 16 == 0 and n % 16 == 0 and k % 128 == 0
        # it finds no algorithm for an output of 2**32 bytes or more
        written = into[1] if add and into is not None else out_dtype
        supported &= m * n * _ITEMSIZE.get(written, 4) < 1 << 32
    supported &= granularity in ("TENSORWISE", "MX_BLOCKWISE")
    supported &= (a[1], b[1], out_dtype) in _LIBRARY_DTYPES
    if add:
        supported &= into is not None and meta_contiguous(into[0], into[2])
        supported &= into is not None and into[1] in _ITEMSIZE
    return supported


@functools.lru_cache(maxsize=4096)
def _ck_takes(meta: tuple) -> bool:
    """Whether CK runs a call, from its request metadata alone (whether it is built, and where it computes the
    contract, are asked apart)."""
    _, a, _, trans_a, b, _, trans_b, out_dtype, trans_c, granularity, add, _, _ = meta
    # This backend has no beta=1 accumulate epilogue.
    if add or len(a[0]) != 2 or len(b[0]) != 2:
        return False
    supported = granularity in ("TENSORWISE", "ROWWISE", "BLOCKWISE")
    supported &= (a[1], b[1], out_dtype) in _LIBRARY_DTYPES
    if trans_c:
        lhs, rhs = b[0], a[0]
        trans_lhs, trans_rhs = (not trans_b), (not trans_a)
    else:
        lhs, rhs = a[0], b[0]
        trans_lhs, trans_rhs = trans_a, trans_b
    k = lhs[0] if trans_lhs else lhs[1]
    n = rhs[0] if trans_rhs else rhs[1]
    # Measured on gfx950: outside these limits the kernel writes wrong or no values for part of
    # the output, and other ones from run to run.
    supported &= n % 8 == 0
    if trans_lhs:
        supported &= lhs[1] % 4 == 0
    # Both operands transposed: no instance, it raises at run time.
    supported &= not (trans_lhs and trans_rhs)
    # NT / NN layout (transA == False): the contraction dim k must be a multiple of 32.
    if not trans_lhs:
        supported &= k % 32 == 0
    if granularity == "BLOCKWISE":
        # n in whole blocks of 128 in every layout: TN with any other n is wrong on gfx942 and gfx950 (about 8 to
        # 18 dB), NT and NN refuse it. k too, for NT and NN.
        supported &= n % 128 == 0
        if not trans_lhs:
            supported &= k % 128 == 0
        # BLOCKWISE runs CK's ABQuant CompV3 pipeline built with its default
        # HasHotLoop = true, TailNum = Full variant, which computes at least two
        # K tiles (K_Tile = 128 in every BLOCKWISE tile config). With a single
        # K tile (k <= 128) it adds a second, out-of-range tile: wrong results
        # in the NT layout. Leave those shapes to another backend.
        supported &= k > 128
    return supported


class GEMMFP8HipBLASLtBackend(KernelBackend):
    # row-major operands; an fp32 out only to add into
    TAKES = {
        "gemm_fp8_tensorwise": {"write": ["overwrite", "add"], "out": ["bf16", "fp16", "fp32"]},
        "gemm_mxfp8": {"write": ["overwrite", "add"], "out": ["bf16", "fp16", "fp32"]},
    }

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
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
        _meta=None,
        **kwargs,
    ) -> bool:
        if _meta is None:
            _meta = request_meta(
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
            )
        arch = _meta[0]
        return (
            bool(arch)
            and defaults.library(arch, "hipblaslt", _CONTRACT[_meta[9]])
            and _hipblaslt_takes(_meta)
        )

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        beta = 1.0 if inplace_add_to_out else 0.0
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp8(
            a,
            a_scale_inv,
            b,
            b_scale_inv,
            out_dtype,
            trans_a,
            trans_b,
            trans_c,
            granularity.name,
            beta,
            out,
        )


class GEMMFP8CKBackend(KernelBackend):
    TAKES = {
        "gemm_fp8_tensorwise": {"out": ["bf16", "fp16"]},
        "gemm_fp8_rowwise": {"out": ["bf16", "fp16"]},
        "gemm_fp8_blockwise": {"out": ["bf16", "fp16"], "trans_c": [False, True]},
    }

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

    @staticmethod
    def can_handle(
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
        _meta=None,
        **kwargs,
    ) -> bool:
        if _meta is None:
            _meta = request_meta(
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
            )
        arch = _meta[0]
        # the CK backend compiled into this build, and computing the contract right here
        if not arch or not build_ck() or not defaults.library(arch, "ck", _CONTRACT[_meta[9]]):
            return False
        return _ck_takes(_meta)

    @staticmethod
    def execute(
        a: torch.Tensor,
        a_scale_inv: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        b_scale_inv: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        granularity: ScalingGranularity,
        **kwargs,
    ):
        if trans_c:
            lhs, rhs = b, a
            lhs_scale_inv, rhs_scale_inv = b_scale_inv, a_scale_inv
            trans_lhs = not trans_b
            trans_rhs = not trans_a
        else:
            lhs, rhs = a, b
            lhs_scale_inv, rhs_scale_inv = a_scale_inv, b_scale_inv
            trans_lhs = trans_a
            trans_rhs = trans_b

        return torch.ops.primus_turbo_cpp_extension.ck_gemm_fp8(
            lhs, rhs, lhs_scale_inv, rhs_scale_inv, trans_lhs, trans_rhs, out_dtype, granularity.name
        )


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
