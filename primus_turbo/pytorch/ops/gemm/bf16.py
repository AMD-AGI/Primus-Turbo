###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The bf16 / fp16 / fp32 GEMM: how a call reads in the words of the Kernel Cells' harness, the backends, and the
dispatcher that has them. ``dispatch.py`` chooses among them. A new Cell needs no change here
(``primus_turbo/kernels/gemm/README.md``)."""

import functools
import importlib
from typing import Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.kernels import _tune_store as tune_store
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache
from primus_turbo.kernels._dispatch_cells import Call, CellDispatcher, Cells, aligned, dtype_name
from primus_turbo.pytorch.ops.gemm.request import (
    LAYOUT,
    TRANSPOSED,
    get_gemm_logical_shape,
    tune_key,
)

__all__ = ["CELLS", "GEMMKernelDispatcher"]

# ---- a call in the words of the harness (kernels/gemm/_harness/gemm.py) ----

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _exchanged(a, trans_a, b, trans_b, trans_c):
    """The operands of the same product with a plain output: ``(A B)^T = B^T A^T``."""
    return (b, a, not trans_b, not trans_a) if trans_c else (a, b, trans_a, trans_b)


class _GEMMCells(Cells):
    operator = harness = "gemm"

    def calls(
        self, a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, **kwargs
    ) -> Tuple[Call, ...]:
        """None for a call the harness has no words for: accumulation into ``out``, operands off the GPU, an empty or
        inconsistent shape, a dtype or a transposition no layout names."""
        if inplace_add_to_out or a.ndim != 2 or b.ndim != 2 or not a.is_cuda:
            return ()
        if a.dtype not in _PRECISION or b.dtype != a.dtype or out_dtype != a.dtype:
            return ()
        a, b, trans_a, trans_b = _exchanged(a, trans_a, b, trans_b, trans_c)
        layout = LAYOUT.get((trans_a, trans_b))
        if layout is None:
            return ()
        m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
        n, b_k = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
        if b_k != k or min(m, n, k) < 1:
            return ()
        shape = (("m", m), ("n", n), ("k", k))
        contiguous = a.is_contiguous() and b.is_contiguous()
        return (Call(arch_of(a.device.index), layout, _PRECISION[a.dtype], shape, contiguous),)

    def why_no_call(self, cell, a, b, out_dtype, inplace_add_to_out=False, **kwargs) -> str:
        if inplace_add_to_out:
            return (
                "it does not accumulate into an existing output (the fused weight gradient, "
                "fuse_bgrad_accum_pattern); turn the fusion off, or pin a backend"
            )
        if a.ndim != 2 or b.ndim != 2:
            return f"the operands are not 2-D ({a.ndim}-D and {b.ndim}-D)"
        if not a.is_cuda or not b.is_cuda or a.device != b.device:
            return "the operands are not on one GPU"
        if a.dtype not in _PRECISION or b.dtype != a.dtype:
            return f"it takes {cell.precisions}, the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}"
        if out_dtype != a.dtype:
            return f"it writes the operands' precision ({dtype_name(a.dtype)}), not {dtype_name(out_dtype)}"
        return (
            "the transpositions name no GEMM layout (NT, NN, TN), or the shapes of the operands do not agree"
        )

    def run(self, entry, call, a, trans_a, b, trans_b, trans_c, **kwargs):
        a, b, _, _ = _exchanged(a, trans_a, b, trans_b, trans_c)
        shape = dict(call.shape)
        out = torch.empty((shape["m"], shape["n"]), dtype=a.dtype, device=a.device)
        entry(a, b, out, **dict(call.form))
        return out


CELLS = _GEMMCells()


# ---- the backends: what each technology runs outside its Cells, or for the calls the harness has no words for ----

_COMMON_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_HIPBLASLT_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


class GEMMHipBLASLtBackend(KernelBackend):
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.ndim == 2 and b.ndim == 2
        supported &= a.dtype in _HIPBLASLT_SUPPORTED_DTYPES and a.dtype == b.dtype

        d_dtype = out.dtype if (inplace_add_to_out and out is not None) else out_dtype
        supported &= d_dtype == a.dtype or d_dtype == torch.float32

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()

        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        beta = 1.0 if inplace_add_to_out else 0.0
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(
            a, b, out_dtype, trans_a, trans_b, trans_c, beta, out
        )


@functools.lru_cache(maxsize=None)
def _triton_cell(arch: str):
    # Imported at the first call, by module path: a manifest is not needed to run a Cell (nor PyYAML).
    return importlib.import_module(f"primus_turbo.kernels.gemm.{arch}.bf16_persistent_triton.src.entry").run


class GEMMTritonBackend(KernelBackend):
    """Persistent Triton GEMM for bf16 / fp16, every layout: the Kernel Cell of the architecture."""

    @staticmethod
    def kernel_id(a: torch.Tensor, **kwargs) -> str:
        return f"gemm/{arch_of(a.device.index)}/bf16_persistent_triton"

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.ndim == 2 and b.ndim == 2
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if trans_c:  # C^T = op(B)^T @ op(A)^T: the kernel writes a plain row-major output
            a, b, trans_a, trans_b = b, a, not trans_b, not trans_a
        if out is None:
            m, n = a.shape[1 if trans_a else 0], b.shape[0 if trans_b else 1]
            out = torch.empty((m, n), device=a.device, dtype=out_dtype)
        write = "add" if inplace_add_to_out else "overwrite"
        _triton_cell(arch_of(a.device.index))(a, b, out, layout=TRANSPOSED[trans_a, trans_b], write=write)
        return out


class GEMMFlyDSLBackend(KernelBackend):
    """FlyDSL bf16 dense GEMM on gfx1250, the Kernel Cell ``KERNEL``: NT only (``a`` ``[M, K]``,
    ``b`` ``[N, K]``, the forward of a linear layer), bf16 out, no beta=1 accumulate.

    The backward's NN (dgrad) and TN (wgrad) are declined, so pinning this backend for a whole
    training step fails there; auto-tune picks it per shape where it is the fastest.
    """

    KERNEL = "gemm/gfx1250/bf16_nt_tdm_flydsl"

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return GEMMFlyDSLBackend.KERNEL

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        supported = a.is_cuda and arch_of(a.device.index) == "gfx1250"
        supported &= not trans_a and trans_b and not trans_c
        supported &= not inplace_add_to_out and out_dtype == torch.bfloat16
        if not supported:
            return False
        from primus_turbo.kernels.gemm.gfx1250.bf16_nt_tdm_flydsl.src.entry import takes

        return takes(a, b)

    @staticmethod
    def execute(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        from primus_turbo.kernels.gemm.gfx1250.bf16_nt_tdm_flydsl.src.entry import run

        res = torch.empty((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
        run(a, b, res)
        return res


_GEMM_BACKENDS = {
    # Each backend offers the Kernel Cells of its technology before its own kernel (see kernels/_dispatch_cells.py). Outside
    # auto-tune, Cells are off unless PRIMUS_TURBO_KERNEL_CELLS turns them on; a wrapped backend is then the class it wraps.
    BackendType.HIPBLASLT: BackendEntry(CELLS.backend("hipblaslt", GEMMHipBLASLtBackend)),
    BackendType.TRITON: BackendEntry(CELLS.backend("triton", GEMMTritonBackend)),
    BackendType.FLYDSL: BackendEntry(CELLS.backend("flydsl", GEMMFlyDSLBackend)),
    # Cells only: with neither auto-tune nor the switch it handles nothing. Last: the fallback order above is unchanged.
    BackendType.HIPKITTENS: BackendEntry(CELLS.backend("hipkittens")),
}


def _signature(
    restrict,
    a,
    trans_a,
    b,
    trans_b,
    out_dtype,
    trans_c,
    inplace_add_to_out=False,
    out=None,
    **kwargs,
) -> dict:
    """The record key of a call in the tuning file: the dispatcher's key (shape, dtypes,
    transpositions) and :func:`~.request.tune_key` (architecture, strides, alignment, accumulation and the
    output it accumulates into), with the backend the user pinned (``restrict``), as JSON values."""
    m = a.shape[1] if trans_a else a.shape[0]
    k = a.shape[0] if trans_a else a.shape[1]
    n = b.shape[0] if trans_b else b.shape[1]
    into = None
    if inplace_add_to_out and out is not None:
        into = {"dtype": dtype_name(out.dtype), "stride": list(out.stride()), "aligned": aligned(out)}
    return {
        "m": m,
        "n": n,
        "k": k,
        "a_dtype": dtype_name(a.dtype),
        "b_dtype": dtype_name(b.dtype),
        "out_dtype": dtype_name(out_dtype),
        "trans_a": bool(trans_a),
        "trans_b": bool(trans_b),
        "trans_c": bool(trans_c),
        "arch": arch_of(a.device.index) if a.is_cuda else "",
        "a_stride": list(a.stride()),
        "b_stride": list(b.stride()),
        "a_aligned": aligned(a),
        "b_aligned": aligned(b),
        "accumulate": bool(inplace_add_to_out),
        "into": into,
        "backend": None if restrict is None else restrict.name,
    }


class GEMMKernelDispatcher(CellDispatcher):
    """The bf16 / fp16 / fp32 GEMM. Auto-tune times every implementation that takes a call, the Kernel
    Cells included (``_dispatch_cells.tune_selection``), keeps the winner in this process and in the tuning
    file (``tune_store``, ``PRIMUS_TURBO_AUTOTUNE_CACHE``), and with a backend pinned times that
    backend's implementations alone."""

    _cells = CELLS
    _backends = _GEMM_BACKENDS
    _cache = TuneCache(1024)
    _store = tune_store.TuneStore("gemm")

    @classmethod
    def make_key(cls, a, b, trans_a, trans_b, out_dtype, trans_c, **kwargs):
        M, N, Ka = get_gemm_logical_shape(a, b, trans_a, trans_b)
        # A Cell may take a call of this shape and not another one of it, and not every kernel accumulates into
        # ``out``: the key has the rest of what decides that (tune_key).
        return (M, N, Ka, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c) + tune_key(a, b, **kwargs)

    # The tuning file (tune_store).
    @classmethod
    def _signature(cls, kwargs, restrict):
        return _signature(restrict, **kwargs)
