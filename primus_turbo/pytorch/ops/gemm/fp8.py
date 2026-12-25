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
from primus_turbo.common.device import arch_of, build_ck
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.mxfp8 import mx1250_operands_ok, mx1250_out_ok
from primus_turbo.common.operand_format import mx
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache
from primus_turbo.kernels._dispatch_cells import Call, CellDispatcher, dtype_name
from primus_turbo.pytorch.ops.gemm import defaults
from primus_turbo.pytorch.ops.gemm.request import (
    LAYOUT,
    GEMMCells,
    get_gemm_logical_shape,
    tune_key,
)

__all__ = ["CELLS", "CONTRACT", "GEMMFP8KernelDispatcher", "prefers_nt"]

# The contract of a call (its harness, kernels/gemm/_harness), told by how its operands are scaled.
CONTRACT = {
    ScalingGranularity.TENSORWISE: "gemm_fp8_tensorwise",
    ScalingGranularity.ROWWISE: "gemm_fp8_rowwise",
    ScalingGranularity.BLOCKWISE: "gemm_fp8_blockwise",
    ScalingGranularity.MX_BLOCKWISE: "gemm_mxfp8",
}


def prefers_nt() -> bool:
    """Whether the gradients of an NT product are better computed as NT products of transposed operands."""
    return defaults.of(arch_of(torch.cuda.current_device())).gradients_as_nt


# ---- a call in the words of the harnesses (kernels/gemm/_harness/gemm_fp8_*.py, gemm_mxfp8*.py) ----

_FORMAT = {float8_e4m3: "e4m3", float8_e5m2: "e5m2"}
_BLOCK, _MX_BLOCK = 128, 32  # elements of the contraction that share a scale


def _scale_shapes(granularity: ScalingGranularity, layout: str, m: int, n: int, k: int):
    """The shapes of the two scale tensors as the harness of a granularity has them; None where it has no such call."""
    if granularity == ScalingGranularity.TENSORWISE:
        return (1,), (1,)
    if granularity == ScalingGranularity.ROWWISE:
        return (m,), (n,)
    if granularity == ScalingGranularity.BLOCKWISE:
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


# (MX, dtype of a, dtype of b) -> the precision as the harnesses name it
_PRECISION = {
    (mx_, da, db): f"{'mxfp8' if mx_ else 'fp8'}_{fa}" + ("" if fa == fb else f"x{fb}")
    for mx_ in (False, True)
    for da, fa in _FORMAT.items()
    for db, fb in _FORMAT.items()
}


class _GEMMFP8Cells(GEMMCells):
    harnesses = tuple(CONTRACT.values())

    @staticmethod
    def _precision(harness: str, a: torch.Tensor, b: torch.Tensor) -> Optional[str]:
        return _PRECISION.get((harness == "gemm_mxfp8", a.dtype, b.dtype))

    def calls(
        self,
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
        **kwargs,
    ) -> Tuple[Call, ...]:
        """None for a call no harness has words for: operands off the GPU, a format, a transposition, scales or an
        output that no harness names, and accumulation where the contract has none."""
        # Every call of the GEMM passes here: written for the time of the host (one read of each tensor attribute).
        device = a.get_device()
        if device < 0 or a.ndim != 2 or b.ndim != 2:
            return ()
        harness = contract_of(granularity)
        form = _FORMS.get((harness, out.dtype if inplace_add_to_out else out_dtype, inplace_add_to_out))
        if form is None:
            return ()
        if (
            harness == "gemm_fp8_blockwise"
        ):  # its two operands are scaled differently: a transposed output is a form
            sa, sb = a_scale_inv, b_scale_inv
            if trans_c:
                form = form + (("trans_c", True),)
        elif trans_c:  # the same product with a plain output: (A B)^T = B^T A^T
            a, sa, trans_a, b, sb, trans_b = b, b_scale_inv, not trans_b, a, a_scale_inv, not trans_a
        else:
            sa, sb = a_scale_inv, b_scale_inv
        precision = _PRECISION.get((harness == "gemm_mxfp8", a.dtype, b.dtype))
        if (
            precision is None
            or b.get_device() != device
            or sa.get_device() != device
            or sb.get_device() != device
        ):
            return ()
        sa_shape, sb_shape = a.shape, b.shape
        m, k = (sa_shape[1], sa_shape[0]) if trans_a else (sa_shape[0], sa_shape[1])
        n, b_k = (sb_shape[0], sb_shape[1]) if trans_b else (sb_shape[1], sb_shape[0])
        if b_k != k or m < 1 or n < 1 or k < 1:
            return ()
        contiguous = a.is_contiguous() and b.is_contiguous()
        if inplace_add_to_out:
            if out.shape != (m, n):
                return ()
            contiguous = contiguous and out.is_contiguous()
        layout = LAYOUT[trans_a, trans_b]
        if (
            harness == "gemm_mxfp8" and sa.ndim == 4
        ):  # the packed scales of block16 (common/operand_format/mx.py)
            if layout != "NT" or not mx1250_operands_ok(a, sa, b, sb):
                return ()
            if inplace_add_to_out and out.data_ptr() % mx.ALIGNMENT:
                return ()
            form = _BLOCK16 + form
        else:
            shapes = _scale_shapes(granularity, layout, m, n, k)
            if shapes is None:
                return ()
            want = torch.float8_e8m0fnu if harness == "gemm_mxfp8" else torch.float32
            for scale, shape in ((sa, shapes[0]), (sb, shapes[1])):
                # a scale per tensor or per row may come with dimensions of 1 more: run() takes them away
                same = scale.shape == shape if len(shape) == 2 else scale.numel() == shape[0]
                if not same or scale.dtype != want or not scale.is_contiguous():
                    return ()
        shape = (("m", m), ("n", n), ("k", k))
        return (_new(Call, (arch_of(device), layout, precision, shape, contiguous, form, (), harness)),)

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


class GEMMFP8HipBLASLtBackend(KernelBackend):
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = (
        (False, False, False),
        (False, True, False),
        (True, False, False),
    )

    @staticmethod
    def can_handle(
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
    ) -> bool:
        supported = True
        supported &= defaults.library(arch_of(a.device.index), "hipblaslt", CONTRACT[granularity])
        if granularity == ScalingGranularity.MX_BLOCKWISE:
            # NT, or the same with the operands exchanged, in whole blocks: the binding refuses the rest
            supported &= not trans_a and trans_b
            m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
            supported &= m % 16 == 0 and n % 16 == 0 and k % 128 == 0
            # it finds no algorithm for an output of 2**32 bytes or more
            written = out.dtype if inplace_add_to_out and out is not None else out_dtype
            supported &= m * n * written.itemsize < 1 << 32
        # check ScalingGranularity
        supported &= granularity in GEMMFP8HipBLASLtBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8HipBLASLtBackend.SUPPORTED_DTYPES

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and out.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )

        # TODO:
        # check layout
        # supported &= (trans_a, trans_b, trans_c) in GEMMFP8HipBLASLtBackend.SUPPORTED_LAYOUTS
        # TODO:
        # check shape

        return supported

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
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
        ScalingGranularity.BLOCKWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def can_handle(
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
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        # check the CK backend was compiled into this build
        supported &= build_ck()
        supported &= defaults.library(arch_of(a.device.index), "ck", CONTRACT[granularity])
        # check ScalingGranularity
        supported &= granularity in GEMMFP8CKBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8CKBackend.SUPPORTED_DTYPES

        if trans_c:
            lhs, rhs = b, a
            trans_lhs, trans_rhs = (not trans_b), (not trans_a)
        else:
            lhs, rhs = a, b
            trans_lhs, trans_rhs = trans_a, trans_b

        k = lhs.shape[0] if trans_lhs else lhs.shape[1]
        n = rhs.shape[0] if trans_rhs else rhs.shape[1]

        # Measured on gfx950: outside these limits the kernel writes wrong or no values for part of
        # the output, and other ones from run to run. They are the limits of the fp8_*_ck Cells.
        supported &= n % 8 == 0
        if trans_lhs:
            supported &= lhs.shape[1] % 4 == 0
        # Both operands transposed: no instance, it raises at run time.
        supported &= not (trans_lhs and trans_rhs)

        # NT / NN layout (transA == False): the contraction dim k must be a
        # multiple of 32.
        if not trans_lhs:
            supported &= k % 32 == 0
        if granularity == ScalingGranularity.BLOCKWISE:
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


class GEMMFP8TurboBackend(KernelBackend):
    """The hand-tuned MXFP8 GEMM of a Kernel Cell (``Defaults.compiled``) as it is compiled into the package.

    Supports MX_BLOCKWISE only. NT layout. Tile 256x256x128.
    Shape constraints: m,n % 16 == 0, k % 128 == 0, k >= 384.
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(a: torch.Tensor, **kwargs) -> Optional[str]:
        arch = arch_of(a.device.index)
        cell = defaults.of(arch).compiled.get("gemm_mxfp8")
        return cell and f"gemm/{arch}/{cell}"  # its source, compiled into the extension

    @staticmethod
    def can_handle(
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
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        supported &= "gemm_mxfp8" in defaults.of(arch_of(a.device.index)).compiled
        supported &= granularity in GEMMFP8TurboBackend.SUPPORTED_GRANULARITIES
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8TurboBackend.SUPPORTED_DTYPES
        supported &= not trans_a and trans_b and not trans_c
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        supported &= m % 16 == 0 and n % 16 == 0 and k % 128 == 0 and k >= 384
        return supported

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
        return torch.ops.primus_turbo_cpp_extension.turbo_gemm_fp8(
            a, a_scale_inv, b, b_scale_inv, out_dtype, trans_a, trans_b, trans_c, granularity.name
        )


def block16_takes(a, a_scale_inv, b, b_scale_inv, out_dtype, inplace_add_to_out, out) -> bool:
    """Whether the operands and the output are those of an NT MXFP8 GEMM in ``block16``: :meth:`_GEMMFP8Cells.calls`
    for the caller that knows the rest (``dispatch.gemm_mxfp8_direct``)."""
    if a.dim() != 2 or b.dim() != 2:
        return False
    shape = (a.shape[0], b.shape[0])
    ok = mx1250_operands_ok(a, a_scale_inv, b, b_scale_inv)
    return ok and mx1250_out_ok(shape, out_dtype, inplace_add_to_out, out)


def block16_run(entry, a, a_scale_inv, b, b_scale_inv, out_dtype, out=None, store=False) -> torch.Tensor:
    """A Cell's MXFP8 GEMM into a new tensor, or added to ``out``; ``store``: replacing what is in ``out``, by the
    accumulating kernel's config without the read, so it leaves the bits of an add into a cleared ``out``."""
    write = "add" if out is not None and not store else "overwrite"
    if out is None:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
    entry(a, a_scale_inv, b, b_scale_inv, out, operand_format=mx.BLOCK16, write=write)
    return out


class GEMMFP8KernelDispatcher(CellDispatcher):
    """The FP8 GEMM. Auto-tune times every implementation that takes a call, the Kernel Cells of its harness included,
    keeps the winner in this process, and with a backend pinned times that backend's implementations alone."""

    _cells = CELLS
    # Each backend offers the Kernel Cells of its technology before its own kernel, as in bf16.py. TURBO is the hand-tuned
    # HIP kernels of the package, so the Cells of technology "hip" are its. TRITON and FLYDSL are Cells only.
    _backends = {
        BackendType.TURBO: BackendEntry(CELLS.backend("hip", GEMMFP8TurboBackend)),
        BackendType.HIPBLASLT: BackendEntry(CELLS.backend("hipblaslt", GEMMFP8HipBLASLtBackend)),
        BackendType.CK: BackendEntry(CELLS.backend("ck", GEMMFP8CKBackend)),
        BackendType.TRITON: BackendEntry(CELLS.backend("triton")),
        BackendType.FLYDSL: BackendEntry(CELLS.backend("flydsl")),
    }
    _cache = TuneCache(1024)
    _chosen: dict = {}  # dispatch.py: the choice of each kind of call without auto-tune

    @classmethod
    def make_key(cls, a, b, trans_a, trans_b, trans_c, out_dtype, granularity, **kwargs):
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        # The scales of one granularity come in more than one layout (gfx1250's are 4-D).
        scales = tuple(kwargs[s].ndim for s in ("a_scale_inv", "b_scale_inv") if s in kwargs)
        key = (m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity, scales)
        return key + tune_key(a, b, **kwargs)
