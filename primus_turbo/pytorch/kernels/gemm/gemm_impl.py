###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
import importlib

import torch

_torch_custom_op_wrapper = torch.library.custom_op

from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendChoice,
    BackendEntry,
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
    TuneCache,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.gemm.gemm_cell import (
    arch_of,
    kernel_backend,
    kernel_cells,
    tune_candidates,
    tune_key,
    with_cells,
)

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
    return importlib.import_module(
        f"primus_turbo.kernels.gemm.{arch}.bf16_persistent_triton.src.entry"
    ).gemm_into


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
        _triton_cell(arch_of(a.device.index))(a, b, out, trans_a, trans_b, 1.0 if inplace_add_to_out else 0.0)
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
        supported = is_gfx1250()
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
        from primus_turbo.kernels.gemm.gfx1250.bf16_nt_tdm_flydsl.src.entry import gemm_nt

        res = torch.empty((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
        gemm_nt(a, b, res)
        return res


_GEMM_BACKENDS = {
    # Each backend offers the Kernel Cells of its technology before its own kernel (see gemm_cell.py). Cells are off
    # unless PRIMUS_TURBO_KERNEL_CELLS turns them on; while off, a wrapped backend is the class it wraps.
    BackendType.HIPBLASLT: BackendEntry(with_cells(GEMMHipBLASLtBackend, "hipblaslt")),
    BackendType.TRITON: BackendEntry(with_cells(GEMMTritonBackend, "triton")),
    BackendType.FLYDSL: BackendEntry(with_cells(GEMMFlyDSLBackend, "flydsl")),
    # Cells only, so it handles nothing while Cells are off. Last: the fallback order above is unchanged.
    BackendType.HIPKITTENS: BackendEntry(with_cells(None, "hipkittens")),
}


class GEMMKernelDispatcher(AutoKernelDispatcher):
    _backends = _GEMM_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, a, b, trans_a, trans_b, out_dtype, trans_c, **kwargs):
        M = a.shape[1] if trans_a else a.shape[0]
        Ka = a.shape[0] if trans_a else a.shape[1]
        N = b.shape[0] if trans_b else b.shape[1]
        key = (M, N, Ka, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c)
        # A Cell may take a call of this shape and not another one of it, so with Cells on the key has the rest.
        return key if kernel_cells() is None else key + tune_key(a, b, **kwargs)

    # Kernel Cells (see gemm_cell.py). With Cells off these are the base class's behaviour.
    @classmethod
    def _tune_candidates(cls, **kwargs):
        return tune_candidates(cls._backends, **kwargs)

    @classmethod
    def _kernel_backend(cls, kernel, **kwargs):
        return kernel_backend(kernel, **kwargs)

    @classmethod
    def _enum_for_impl(cls, impl):
        # An implementation timed or pinned by itself is reported under the backend of its technology.
        technology = getattr(impl, "technology", None)
        for backend_enum, entry in cls._backends.items():
            if entry.impl is impl or entry.impl.existing_kernel is impl:
                return backend_enum
            if technology is not None and entry.impl.technology == technology:
                return backend_enum
        return None


@_torch_custom_op_wrapper("primus_turbo::gemm_impl", mutates_args=(), device_types="cuda")
def gemm_impl(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    default_backend: int,
) -> torch.Tensor:
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.BF16_FP16_FP32)

    kwargs = dict(
        a=a,
        trans_a=trans_a,
        b=b,
        trans_b=trans_b,
        out_dtype=out_dtype,
        trans_c=trans_c,
    )

    return GEMMKernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@gemm_impl.register_fake
def gemm_impl_meta(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    default_backend: int,
) -> torch.Tensor:
    assert a.ndim == 2 and b.ndim == 2, (
        f"Expected both a and b to be 2D tensors, but got a.ndim={a.ndim}, b.ndim={b.ndim}"
    )
    M = a.shape[1] if trans_a else a.shape[0]
    N = b.shape[0] if trans_b else b.shape[1]
    if trans_c:
        M, N = N, M
    return torch.empty(M, N, dtype=out_dtype, device=a.device)


@_torch_custom_op_wrapper("primus_turbo::gemm_accum_impl", mutates_args={"out"}, device_types="cuda")
def gemm_accum_impl(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    out: torch.Tensor,
    default_backend: int,
) -> None:
    """BF16/FP16 GEMM that accumulates into ``out`` instead of returning.

    Computes ``out += op(A) @ op(B)``, folding the accumulation into the GEMM
    epilogue (beta=1)
    """
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.BF16_FP16_FP32)

    kwargs = dict(
        a=a,
        trans_a=trans_a,
        b=b,
        trans_b=trans_b,
        out_dtype=out_dtype,
        trans_c=trans_c,
        inplace_add_to_out=True,
        out=out,
    )

    # The tuner benchmarks a backend by launching it repeatedly, so letting it tune on
    # the caller's buffer would accumulate the wgrad once per warmup and timing
    # iteration. Prime the cache on a scratch buffer first: the tune key ignores `out`,
    # so the dispatch below hits that cache and runs exactly once on the real buffer.
    # Zeroed, not empty -- beta=1 reads the buffer back and NaNs would skew the timings.
    # Auto-tune may be on for this op alone (set_gemm_backend(auto_tune=True), "BF16:autotune").
    auto_tune = user_backend_choice is not None and user_backend_choice.auto_tune
    if (
        auto_tune or GlobalBackendManager.auto_tune_enabled()
    ) and not GEMMKernelDispatcher._is_graph_capturing():
        GEMMKernelDispatcher.tune(**{**kwargs, "out": torch.zeros_like(out)})

    GEMMKernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@gemm_accum_impl.register_fake
def gemm_accum_impl_meta(
    a: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    out: torch.Tensor,
    default_backend: int,
) -> None:
    assert a.ndim == 2 and b.ndim == 2, (
        f"Expected both a and b to be 2D tensors, but got a.ndim={a.ndim}, b.ndim={b.ndim}"
    )
    M = a.shape[1] if trans_a else a.shape[0]
    N = b.shape[0] if trans_b else b.shape[1]
    if trans_c:
        M, N = N, M
    assert tuple(out.shape) == (M, N), f"out shape {tuple(out.shape)} must equal {(M, N)}"
    return None
