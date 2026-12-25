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
import importlib
from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of, build_ck, is_gfx942, is_gfx950, is_gfx1250
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.mxfp8 import mx1250_operands_ok, mx1250_out_ok
from primus_turbo.common.operand_format import mx
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache
from primus_turbo.kernels._dispatch_cells import Call, CellDispatcher, Cells, dtype_name
from primus_turbo.pytorch.ops.gemm.request import (
    LAYOUT,
    TRANSPOSED,
    get_gemm_logical_shape,
    tune_key,
)

__all__ = ["CELLS", "GEMMFP8KernelDispatcher", "prefers_nt"]


def prefers_nt() -> bool:
    """Whether the gradients of an NT product are better computed as NT products of transposed operands: only
    gfx942 has kernels tuned for the other layouts."""
    return not is_gfx942()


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
        return {"NT": ((m, kb), (nb, kb)), "NN": ((m, kb), (kb, nb)), "TN": ((kb, m), (kb, n))}[layout]
    if layout == "NT" and k % _MX_BLOCK == 0:
        return (m, k // _MX_BLOCK), (n, k // _MX_BLOCK)
    return None


def _exchanged(a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, trans_c):
    """The operands of the same product with a plain output: ``(A B)^T = B^T A^T``."""
    if trans_c:
        return b, b_scale_inv, not trans_b, a, a_scale_inv, not trans_a
    return a, a_scale_inv, trans_a, b, b_scale_inv, trans_b


class _GEMMFP8Cells(Cells):
    operator = "gemm"
    # By the scales. MXFP8 operands come row-major or in block16 (common/operand_format/mx.py), as gfx1250's MX GEMM
    # reads them; the packed 4-D scales tell the second.
    harnesses = ("gemm_fp8_tensorwise", "gemm_fp8_rowwise", "gemm_fp8_blockwise", "gemm_mxfp8")
    _BLOCK16 = (("operand_format", mx.BLOCK16),)

    @staticmethod
    def _harness(granularity: ScalingGranularity, a_scale_inv: torch.Tensor) -> str:
        if granularity != ScalingGranularity.MX_BLOCKWISE:
            return f"gemm_fp8_{granularity.name.lower()}"
        return "gemm_mxfp8"

    @staticmethod
    def _precision(harness: str, a: torch.Tensor, b: torch.Tensor) -> Optional[str]:
        fa, fb = _FORMAT.get(a.dtype), _FORMAT.get(b.dtype)
        if fa is None or fb is None:
            return None
        if harness == "gemm_mxfp8":
            return f"mxfp8_{fa}" if fa == fb else f"mxfp8_{fa}x{fb}"
        return "fp8_e4m3" if (fa, fb) == ("e4m3", "e4m3") else None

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
        **kwargs,
    ) -> Tuple[Call, ...]:
        """None for a call no harness has words for: accumulation into ``out``, operands off the GPU, an output that is
        not bf16, a format, a transposition or scales that no harness names."""
        if inplace_add_to_out or a.ndim != 2 or b.ndim != 2 or not a.is_cuda or out_dtype != torch.bfloat16:
            return ()
        a, sa, trans_a, b, sb, trans_b = _exchanged(a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, trans_c)
        harness = self._harness(granularity, sa)
        precision, layout = self._precision(harness, a, b), LAYOUT.get((trans_a, trans_b))
        if precision is None or layout is None or any(t.device != a.device for t in (b, sa, sb)):
            return ()
        m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
        n, b_k = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
        if b_k != k or min(m, n, k) < 1:
            return ()
        form = ()
        if harness == "gemm_mxfp8" and sa.ndim == 4:
            if layout != "NT" or not mx1250_operands_ok(a, sa, b, sb):
                return ()
            form = self._BLOCK16
        else:
            shapes = _scale_shapes(granularity, layout, m, n, k)
            want = torch.float8_e8m0fnu if harness == "gemm_mxfp8" else torch.float32
            if shapes is None:
                return ()
            for scale, shape in zip((sa, sb), shapes):
                # a scale per tensor or per row may come with dimensions of 1 more: run() takes them away
                same = scale.shape == shape if len(shape) == 2 else scale.numel() == shape[0]
                if not same or scale.dtype != want or not scale.is_contiguous():
                    return ()
        shape = (("m", m), ("n", n), ("k", k))
        contiguous = a.is_contiguous() and b.is_contiguous()
        return (Call(arch_of(a.device.index), layout, precision, shape, contiguous, form, harness=harness),)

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
        **kwargs,
    ) -> str:
        if inplace_add_to_out:
            return (
                "it does not accumulate into an existing output (the fused weight gradient, "
                "fuse_bgrad_accum_pattern); turn the fusion off, or pin a backend"
            )
        if a.ndim != 2 or b.ndim != 2:
            return f"the operands are not 2-D ({a.ndim}-D and {b.ndim}-D)"
        if not a.is_cuda or any(t.device != a.device for t in (b, a_scale_inv, b_scale_inv)):
            return "the operands are not on one GPU"
        if out_dtype != torch.bfloat16:
            return f"it writes bfloat16, not {dtype_name(out_dtype)}"
        if self._precision(cell.harness, a, b) is None:
            return f"it takes {cell.precisions}, the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}"
        harness = self._harness(granularity, a_scale_inv)
        if cell.harness != harness:
            return f"it is a Cell of {cell.operator} ({cell.harness}), and this call is of {harness}"
        scales = f"a_scale_inv {tuple(a_scale_inv.shape)}, b_scale_inv {tuple(b_scale_inv.shape)}"
        return (
            f"the transpositions name no layout of {harness}, or the shapes of the operands and the scales are not "
            f"those of its contract (a {tuple(a.shape)}, b {tuple(b.shape)}, {scales})"
        )

    def run(self, entry, call, a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, trans_c, **kwargs):
        a, sa, _, b, sb, _ = _exchanged(a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, trans_c)
        if call.harness in ("gemm_fp8_tensorwise", "gemm_fp8_rowwise"):
            sa, sb = sa.view(-1), sb.view(-1)
        shape = dict(call.shape)
        out = torch.empty((shape["m"], shape["n"]), dtype=torch.bfloat16, device=a.device)
        entry(a, sa, b, sb, out, **dict(call.form))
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
        if granularity == ScalingGranularity.MX_BLOCKWISE:
            supported &= not is_gfx942()
            supported &= not is_gfx1250()  # its MX GEMM is not correct there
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
        supported &= not is_gfx1250()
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

        # NT / NN layout (transA == False): the contraction dim k must be a
        # multiple of 32.
        if not trans_lhs:
            supported &= k % 32 == 0
            # BLOCKWISE additionally requires k, n multiples of 128.
            if granularity == ScalingGranularity.BLOCKWISE:
                supported &= (k % 128 == 0) and (n % 128 == 0)

        # BLOCKWISE runs CK's ABQuant CompV3 pipeline built with its default
        # HasHotLoop = true, TailNum = Full variant, which computes at least two
        # K tiles (K_Tile = 128 in every BLOCKWISE tile config). With a single
        # K tile (k <= 128) it adds a second, out-of-range tile: wrong results
        # in the NT layout. Leave those shapes to another backend.
        if granularity == ScalingGranularity.BLOCKWISE:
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


_TRITON_CELLS = {
    ScalingGranularity.TENSORWISE: "fp8_tensorwise_persistent_triton",
    ScalingGranularity.ROWWISE: "fp8_rowwise_persistent_triton",
    ScalingGranularity.BLOCKWISE: "fp8_blockwise_autotune_triton",
}


@functools.lru_cache(maxsize=None)
def _triton_cell(granularity: ScalingGranularity, arch: str):
    # Imported at the first call, by module path: a manifest is not needed to run a Cell (nor PyYAML).
    cell = f"primus_turbo.kernels.gemm.{arch}.{_TRITON_CELLS[granularity]}"
    return importlib.import_module(f"{cell}.src.entry").run


class GEMMFP8TritonBackend(KernelBackend):
    """Triton persistent-kernel backend for FP8 GEMM: one Kernel Cell per granularity and architecture.

    Supports:
      - TENSORWISE: per-tensor scaling (all layouts), including HYBRID format
      - ROWWISE: per-row/per-col vector scaling (all layouts)
      - BLOCKWISE: block-wise scaling with three layouts:
          NT/RCR (forward), NN/RRR (grad_X), TN/CRR (grad_W)
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
        ScalingGranularity.BLOCKWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(a: torch.Tensor, granularity: ScalingGranularity, **kwargs) -> str:
        return f"gemm/{arch_of(a.device.index)}/{_TRITON_CELLS[granularity]}"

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
        supported &= granularity in GEMMFP8TritonBackend.SUPPORTED_GRANULARITIES
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP8TritonBackend.SUPPORTED_DTYPES
        # Only the TENSORWISE kernel implements the beta=1 epilogue; the ROWWISE /
        # BLOCKWISE ones would ignore `out` and silently produce no gradient.
        if inplace_add_to_out:
            supported &= granularity == ScalingGranularity.TENSORWISE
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
        kernel = _triton_cell(granularity, arch_of(a.device.index))
        if granularity == ScalingGranularity.TENSORWISE:
            if trans_c:  # C^T = op(B)^T @ op(A)^T: the kernel writes, and reads back, a row-major output
                a, a_scale_inv, b, b_scale_inv = b, b_scale_inv, a, a_scale_inv
                trans_a, trans_b = not trans_b, not trans_a
            if out is None:
                out = torch.empty(
                    get_gemm_logical_shape(a, b, trans_a, trans_b)[:2], dtype=out_dtype, device=a.device
                )
            write = "add" if inplace_add_to_out else "overwrite"
            kernel(a, a_scale_inv, b, b_scale_inv, out, layout=TRANSPOSED[trans_a, trans_b], write=write)
            return out

        assert not inplace_add_to_out, (
            f"Fused accumulation into `out` is only implemented for TENSORWISE, got {granularity}"
        )
        m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
        out = torch.empty((n, m) if trans_c else (m, n), dtype=out_dtype, device=a.device)
        layout = TRANSPOSED[trans_a, trans_b]
        if granularity == ScalingGranularity.BLOCKWISE:  # an out of [n, m] is a form of its contract
            kernel(a, a_scale_inv, b, b_scale_inv, out, layout=layout, trans_c=trans_c)
        else:
            kernel(a, a_scale_inv, b, b_scale_inv, out.T if trans_c else out, layout=layout)
        return out


class GEMMFP8TurboBackend(KernelBackend):
    """Hand-tuned MXFP8 GEMM kernel for GFX950 (MI350/MI355).

    Supports MX_BLOCKWISE only. NT layout. Tile 256x256x128.
    Shape constraints: m,n % 16 == 0, k % 128 == 0, k >= 384.
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "gemm/gfx950/mxfp8_nt_4wave_hip"  # its source, compiled into the extension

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
        supported &= is_gfx950()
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


# The Kernel Cell that runs every dense MXFP8 GEMM on gfx1250
MX1250_CELL = "gemm/gfx1250/mxfp8_nt_tdm_flydsl"


def mx1250_takes(a, a_scale_inv, b, b_scale_inv, out_dtype, inplace_add_to_out, out) -> bool:
    """Whether gfx1250's MX GEMM (``MX1250_CELL``) takes this NT GEMM."""
    if a.dim() != 2 or b.dim() != 2:
        return False
    shape = (a.shape[0], b.shape[0])
    ok = mx1250_operands_ok(a, a_scale_inv, b, b_scale_inv)
    return ok and mx1250_out_ok(shape, out_dtype, inplace_add_to_out, out)


def mx1250_run(a, a_scale_inv, b, b_scale_inv, out_dtype, out=None, store=False) -> torch.Tensor:
    """``MX1250_CELL`` into a new tensor, or added to ``out``; ``store``: replacing what is in ``out``, by the
    accumulating kernel's config without the read, so it leaves the bits of an add into a cleared ``out``."""
    from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.entry import run

    write = "add" if out is not None and not store else "overwrite"
    if out is None:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
    run(a, a_scale_inv, b, b_scale_inv, out, operand_format=mx.BLOCK16, write=write)
    return out


class GEMMFP8FlyDSLBackend(KernelBackend):
    """The dense MXFP8 GEMM of gfx1250 (``MX1250_CELL``): NT, operands in gfx1250's MX GEMM layout."""

    @staticmethod
    def kernel_id(**kwargs) -> str | None:
        return MX1250_CELL if is_gfx1250() else None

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
        if granularity != ScalingGranularity.MX_BLOCKWISE or not is_gfx1250():
            return False
        nt = not trans_a and trans_b and not trans_c
        return nt and mx1250_takes(a, a_scale_inv, b, b_scale_inv, out_dtype, inplace_add_to_out, out)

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
        return mx1250_run(a, a_scale_inv, b, b_scale_inv, out_dtype, out if inplace_add_to_out else None)


class GEMMFP8KernelDispatcher(CellDispatcher):
    """The FP8 GEMM. Auto-tune times every implementation that takes a call, the Kernel Cells of its harness included,
    keeps the winner in this process, and with a backend pinned times that backend's implementations alone."""

    _cells = CELLS
    # Each backend offers the Kernel Cells of its technology before its own kernel, as in bf16.py. TURBO is the hand-tuned
    # HIP kernels of the package, so the Cells of technology "hip" are its.
    _backends = {
        BackendType.TURBO: BackendEntry(CELLS.backend("hip", GEMMFP8TurboBackend)),
        BackendType.HIPBLASLT: BackendEntry(CELLS.backend("hipblaslt", GEMMFP8HipBLASLtBackend)),
        BackendType.CK: BackendEntry(CELLS.backend("ck", GEMMFP8CKBackend)),
        BackendType.TRITON: BackendEntry(CELLS.backend("triton", GEMMFP8TritonBackend)),
        BackendType.FLYDSL: BackendEntry(CELLS.backend("flydsl", GEMMFP8FlyDSLBackend)),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, a, b, trans_a, trans_b, trans_c, out_dtype, granularity, **kwargs):
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        # The scales of one granularity come in more than one layout (gfx1250's are 4-D).
        scales = tuple(kwargs[s].ndim for s in ("a_scale_inv", "b_scale_inv") if s in kwargs)
        key = (m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity, scales)
        return key + tune_key(a, b, **kwargs)
