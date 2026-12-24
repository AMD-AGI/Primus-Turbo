###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
import importlib
from pathlib import Path

import torch

_torch_custom_op_wrapper = torch.library.custom_op

import primus_turbo.pytorch.core.tune_store as tune_store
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
from primus_turbo.pytorch.kernels.gemm import gemm_cell
from primus_turbo.pytorch.kernels.gemm.gemm_cell import (
    arch_of,
    kernel_backend,
    signature,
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


def _native_libraries():
    """The compiled libraries of the package: the code of the existing kernels (``legacy/hipblaslt``)."""
    package = Path(__file__).resolve().parents[3]
    return sorted([*package.glob("lib/*.so"), *package.glob("pytorch/_C*.so")])


@functools.lru_cache(maxsize=None)
def _native_fingerprint() -> str:
    """Size and time of the package's compiled libraries: a rebuild makes another fingerprint."""
    stats = []
    for lib in _native_libraries():
        try:
            st = lib.stat()
            stats.append(f"{lib.name}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            stats.append(f"{lib.name}:missing")
    return ",".join(stats)


class GEMMKernelDispatcher(AutoKernelDispatcher):
    """The bf16 / fp16 / fp32 GEMM. Auto-tune times every implementation that takes a call, the Kernel
    Cells included (``gemm_cell.tune_selection``), keeps the winner in this process and in the tuning
    file (``tune_store``, ``PRIMUS_TURBO_AUTOTUNE_CACHE``), and with a backend pinned times that
    backend's implementations alone."""

    _backends = _GEMM_BACKENDS
    _cache = TuneCache(1024)
    _store = tune_store.TuneStore("gemm")
    _tune_pinned = True

    @classmethod
    def make_key(cls, a, b, trans_a, trans_b, out_dtype, trans_c, **kwargs):
        M = a.shape[1] if trans_a else a.shape[0]
        Ka = a.shape[0] if trans_a else a.shape[1]
        N = b.shape[0] if trans_b else b.shape[1]
        # A Cell may take a call of this shape and not another one of it, and not every kernel accumulates into
        # ``out``: the key has the rest of what decides that (tune_key).
        return (M, N, Ka, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c) + tune_key(a, b, **kwargs)

    # Kernel Cells (see gemm_cell.py).
    @classmethod
    def _tune_candidates(cls, **kwargs):
        return tune_candidates(cls._backends, **kwargs)

    @classmethod
    def _pinned_candidates(cls, backend, **kwargs):
        return tune_candidates({backend: cls._backends[backend]}, pinned=True, **kwargs)

    @classmethod
    def _tuning_inputs(cls, kwargs):
        # The race launches every candidate many times: an accumulating call (out += a @ b, the fused weight
        # gradient) is timed on a scratch buffer of the same dtype and strides, and the caller's ``out`` is
        # written once, by the winner. Zeroed, not empty: beta=1 reads it, and NaNs would skew the times.
        if kwargs.get("inplace_add_to_out") and kwargs.get("out") is not None:
            return {**kwargs, "out": torch.zeros_like(kwargs["out"])}
        return kwargs

    # The tuning file (tune_store).
    @classmethod
    def _signature(cls, kwargs, restrict):
        return signature(restrict, **kwargs)

    @classmethod
    def _selector_fingerprint(cls):
        core = Path(tune_store.__file__).parent
        files = (core / "backend.py", core / "tune_store.py", Path(gemm_cell.__file__), Path(__file__))
        return cls._files_fingerprint(*map(str, files))

    @classmethod
    def _impl_fingerprint(cls, impl, kwargs):
        # A Cell, or an existing kernel that runs one: the Cell's source hash. Another existing kernel is code of
        # the compiled libraries (hipBLASLt's version is part of the file's runtime profile).
        kernel = impl.kernel_id(**kwargs)
        return gemm_cell.source_fingerprint(kernel) or f"native:{_native_fingerprint()}"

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

    # Auto-tune times the candidates on a scratch buffer (GEMMKernelDispatcher._tuning_inputs): the
    # winner then runs once, on ``out``.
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
