###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FP8 GEMM (tensorwise, rowwise, blockwise and MXFP8 scales): which contract the scales of a call make it, its
request metadata, how a call reads in the words of its contract (``contracts/gemm_fp8_*.py``, ``gemm_mxfp8.py``), the
backends, and the dispatcher that has them. ``api.py`` chooses among them. A new Cell needs no change here
(``primus_turbo/kernels/gemm/README.md``).

The operands come quantized, as codes and inverse scales. The shape of the scales, not only the shape of the operands,
decides which contract a call belongs to and which kernels can read it.
"""

import functools
from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.operand_format import mx
from primus_turbo.dispatch._cells import Call, CellDispatcher, dtype_name, meta_contiguous, tensor_meta
from primus_turbo.dispatch._select import BackendEntry, TuneCache
from primus_turbo.dispatch.gemm import policies
from primus_turbo.dispatch.gemm._cells import LAYOUT, GEMMCells

__all__ = ["CELLS", "CONTRACT", "GEMMFP8KernelDispatcher", "contract_of", "prefers_nt", "request_meta"]

# The contract of a call (contracts/), told by how its operands are scaled.
CONTRACT = {
    ScalingGranularity.TENSORWISE: "gemm_fp8_tensorwise",
    ScalingGranularity.ROWWISE: "gemm_fp8_rowwise",
    ScalingGranularity.BLOCKWISE: "gemm_fp8_blockwise",
    ScalingGranularity.MX_BLOCKWISE: "gemm_mxfp8",
}


# ---- a call in the words of its contract (contracts/gemm_fp8_*.py, gemm_mxfp8.py) ----

_FORMAT = {float8_e4m3: "e4m3", float8_e5m2: "e5m2"}
_BLOCK, _MX_BLOCK = 128, 32  # elements of the contraction that share a scale


def _scale_shapes(granularity: str, layout: str, m: int, n: int, k: int):
    """The shapes of the two scale tensors as the contract of a granularity (by its name) has them; None where it has
    no such call."""
    if granularity == "TENSORWISE":
        return (1,), (1,)
    if granularity == "ROWWISE":
        return (m,), (n,)
    if granularity == "BLOCKWISE":
        kb, nb = -(-k // _BLOCK), -(-n // _BLOCK)
        shapes = {"NT": ((m, kb), (nb, kb)), "NN": ((m, kb), (kb, nb)), "TN": ((kb, m), (kb, n))}
        return shapes.get(layout)
    if layout == "NT" and k % _MX_BLOCK == 0:
        return (m, k // _MX_BLOCK), (n, k // _MX_BLOCK)
    return None


def _forms():
    """``{(contract, dtype written, whether it is added): form}``, for the dtypes that the contract has an output of."""
    found, names = (
        {},
        {torch.bfloat16: (), torch.float16: (("out", "fp16"),), torch.float32: (("out", "fp32"),)},
    )
    for contract in CONTRACT.values():
        adds = contract in ("gemm_fp8_tensorwise", "gemm_mxfp8")  # the contracts that say how
        for written, form in names.items():
            if written != torch.float32 or adds:
                found[contract, written, False] = form
                if adds:
                    found[contract, written, True] = (("write", "add"), *form)
    return found


_FORMS = _forms()
_BLOCK16 = (("operand_format", mx.BLOCK16),)
# CONTRACT by the name of the granularity: an Enum hashes slowly, and every call of the GEMM asks
_CONTRACT = {granularity._name_: contract for granularity, contract in CONTRACT.items()}
_new = tuple.__new__  # a Call without the Python __new__ of a NamedTuple: every call of the GEMM makes one


def contract_of(granularity: ScalingGranularity) -> str:
    """``CONTRACT[granularity]``, for the code every call passes."""
    return _CONTRACT[granularity._name_]


# (MX, dtype of a, dtype of b) -> the precision as the contracts name it
_PRECISION = {
    (mx_, da, db): f"{'mxfp8' if mx_ else 'fp8'}_{fa}" + ("" if fa == fb else f"x{fb}")
    for mx_ in (False, True)
    for da, fa in _FORMAT.items()
    for db, fb in _FORMAT.items()
}


_NAME = {
    dtype: dtype_name(dtype)
    for dtype in (torch.bfloat16, torch.float16, torch.float32, float8_e4m3, float8_e5m2, torch.float8_e4m3fn)
}
# _FORMS and _PRECISION by the names of the dtypes, as the request metadata has them
_FORMS_BY_NAME = {(c, _NAME[w], add): form for (c, w, add), form in _FORMS.items()}
_PRECISION_BY_NAME = {(mx_, _NAME[da], _NAME[db]): p for (mx_, da, db), p in _PRECISION.items()}
_SCALE_DTYPE = {True: dtype_name(torch.float8_e8m0fnu), False: "float32"}  # MX or not
_E4M3FN = _NAME[torch.float8_e4m3fn]  # the codes of block16


def _meta_of(t: Optional[torch.Tensor]) -> Optional[tuple]:
    return None if t is None else tensor_meta(t)


def request_meta(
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
    """The request metadata of a call (``kernels._request.tensor_meta``; None for a scale not given): all that its
    words, the admission of its Cells and its keys read. The architecture leads, worked out from the GPU of ``a``."""
    a_meta = tensor_meta(a)
    device = a_meta[4]
    return (
        arch_of(device) if device >= 0 else "",
        a_meta,
        _meta_of(a_scale_inv),
        bool(trans_a),
        tensor_meta(b),
        _meta_of(b_scale_inv),
        bool(trans_b),
        _NAME.get(out_dtype) or dtype_name(out_dtype),
        bool(trans_c),
        granularity._name_,
        bool(inplace_add_to_out),
        tensor_meta(out) if inplace_add_to_out and out is not None else None,
        bool(may_store),
    )


def _numel(shape) -> int:
    n = 1
    for size in shape:
        n *= size
    return n


def _block16(a, sa, b, sb) -> bool:
    """``mx.is_block16`` of the metadata of a dense pair: E4M3FN codes at the alignment of the format, ``n`` in blocks,
    ``k`` in steps, the packed scales of ``mx.scale_shape``."""
    k = a[0][-1]
    ok = b[0][-1] == k and k % mx.K_STEP == 0 and b[0][-2] % mx.BLOCK == 0
    ok = ok and meta_contiguous(a[0], a[2]) and meta_contiguous(b[0], b[2])
    for t, scale in ((a, sa), (b, sb)):
        ok = ok and t[1] == _E4M3FN and t[3] >= mx.ALIGNMENT and meta_contiguous(scale[0], scale[2])
        ok = ok and tuple(scale[0]) == mx.scale_shape(t[0][-2], k, mx.BLOCK16)
    return ok


@functools.lru_cache(maxsize=4096)
def _calls_of(meta: tuple) -> Tuple[Call, ...]:
    """The words of a call from its request metadata alone (:func:`request_meta`); none for a call no contract has words
    for: operands off the GPU or on two, a format, a transposition, scales or an output that no contract names, and
    accumulation where the contract has none. An accumulation that may store (``dispatch.gemm_fp8_add``) is worded with
    ``out`` replaced first, for the Cells that take that."""
    arch, a, sa, trans_a, b, sb, trans_b, out_dtype, trans_c, granularity, add, into, may_store = meta
    device = a[4]
    if device < 0 or len(a[0]) != 2 or len(b[0]) != 2 or sa is None or sb is None or (add and into is None):
        return ()
    harness = _CONTRACT[granularity]
    form = _FORMS_BY_NAME.get((harness, into[1] if add else out_dtype, add))
    if form is None:
        return ()
    if (
        harness == "gemm_fp8_blockwise"
    ):  # its two operands are scaled differently: a transposed output is a form
        if trans_c:
            form = form + (("trans_c", True),)
    elif trans_c:  # the same product with a plain output: (A B)^T = B^T A^T
        a, sa, trans_a, b, sb, trans_b = b, sb, not trans_b, a, sa, not trans_a
    mx_ = harness == "gemm_mxfp8"
    precision = _PRECISION_BY_NAME.get((mx_, a[1], b[1]))
    if precision is None or b[4] != device or sa[4] != device or sb[4] != device:
        return ()
    m, k = (a[0][1], a[0][0]) if trans_a else (a[0][0], a[0][1])
    n, b_k = (b[0][0], b[0][1]) if trans_b else (b[0][1], b[0][0])
    if b_k != k or m < 1 or n < 1 or k < 1:
        return ()
    contiguous = meta_contiguous(a[0], a[2]) and meta_contiguous(b[0], b[2])
    if add:
        if into[0] != (m, n):
            return ()
        contiguous = contiguous and meta_contiguous(into[0], into[2])
    layout = LAYOUT[trans_a, trans_b]
    if mx_ and len(sa[0]) == 4:  # the packed scales of block16 (common/operand_format/mx.py)
        if layout != "NT" or not _block16(a, sa, b, sb):
            return ()
        if add and into[3] < mx.ALIGNMENT:
            return ()
        form = _BLOCK16 + form
    else:
        shapes = _scale_shapes(granularity, layout, m, n, k)
        if shapes is None:
            return ()
        for scale, shape in ((sa, shapes[0]), (sb, shapes[1])):
            # a scale per tensor or per row may come with dimensions of 1 more: run() takes them away
            same = scale[0] == shape if len(shape) == 2 else _numel(scale[0]) == shape[0]
            if not same or scale[1] != _SCALE_DTYPE[mx_] or not meta_contiguous(scale[0], scale[2]):
                return ()
    shape = (("m", m), ("n", n), ("k", k))
    call = _new(Call, (arch, layout, precision, shape, contiguous, form, (), harness))
    if not may_store:
        return (call,)
    stored = tuple(field for field in form if field != ("write", "add"))
    return (_new(Call, (arch, layout, precision, shape, contiguous, stored, (), harness)), call)


def prefers_nt() -> bool:
    """Whether the gradients of an NT product are better computed as NT products of transposed operands."""
    return policies.of(arch_of(torch.cuda.current_device())).gradients_as_nt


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
    # Each backend offers the Kernel Cells of its technology before its own kernel, as in _bf16.py. TURBO is the
    # hand-tuned HIP Cells, and like TRITON and FLYDSL it is Cells only.
    _backends = {
        BackendType.TURBO: BackendEntry(CELLS.backend("hip")),
        BackendType.HIPBLASLT: BackendEntry(CELLS.backend("hipblaslt")),
        BackendType.CK: BackendEntry(CELLS.backend("ck")),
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
