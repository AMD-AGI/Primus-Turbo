###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
from typing import Optional, Tuple

import torch

# The flux selector loads this module for names the flux GEMM does not define
# (the GLU epilogues). Those two modules both register primus_turbo::gemm_fp4_impl.
# Defining that schema a second time corrupts the dispatcher, and torch.compile
# then segfaults inside the op instead of raising. Reuse the op already registered.
_SKIP_FAKE = set()


def _torch_custom_op_wrapper(name, mutates_args=(), device_types="cuda"):
    def deco(fn):
        short = name.split("::", 1)[1]
        ns = getattr(torch.ops, "primus_turbo", None)
        if ns is not None and hasattr(ns, short):
            _SKIP_FAKE.add(short)
            return getattr(ns, short)
        return torch.library.custom_op(name, mutates_args=mutates_args, device_types=device_types)(fn)

    return deco


def _register_fake(op, short):
    def deco(fn):
        if short in _SKIP_FAKE:
            return fn
        return op.register_fake(fn)

    return deco


from primus_turbo.common import envs as _envs
from primus_turbo.common.aiter_utils import get_aiter
from primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock import (
    dense_dglu_epi_quant_supported,
    dense_glu_epi_quant_supported,
    gemm_mxfp4_dglu_quant_flydsl_kernel,
    gemm_mxfp4_flydsl_kernel,
    gemm_mxfp4_glu_quant_flydsl_kernel,
    mxfp4_packed_scale_block_m,
    mxfp4_packed_scale_block_n,
    mxfp4_packed_scale_tile,
)

if _envs.PRIMUS_TURBO_MXFP4_GEMM_IMPL == "mlperf":
    # #842 binds these from the stock module, not the gemm_mxfp4_kernel shim, so under
    # PRIMUS_TURBO_MXFP4_GEMM_IMPL=mlperf the dense GEMM / glu / dglu calls would skip the fork.
    # Take the fork's kernels as the shim gave them before #842; the packed-scale layout
    # helpers (not in the fork) stay stock's, as the shim's fallback gave them.
    from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_mlperf as _mlperf_k

    dense_dglu_epi_quant_supported = _mlperf_k.dense_dglu_epi_quant_supported
    dense_glu_epi_quant_supported = _mlperf_k.dense_glu_epi_quant_supported
    gemm_mxfp4_dglu_quant_flydsl_kernel = _mlperf_k.gemm_mxfp4_dglu_quant_flydsl_kernel
    gemm_mxfp4_glu_quant_flydsl_kernel = _mlperf_k.gemm_mxfp4_glu_quant_flydsl_kernel
    _stock_gemm_mxfp4_flydsl_kernel = gemm_mxfp4_flydsl_kernel

    def gemm_mxfp4_flydsl_kernel(*args, allow_narrow_n_tile=True, **kwargs):
        # The fork predates #767: it always may pick the narrow N tile (= allow_narrow_n_tile=True,
        # the default). The contention-aware opt-in (False) runs stock's kernel.
        if not allow_narrow_n_tile:
            return _stock_gemm_mxfp4_flydsl_kernel(*args, allow_narrow_n_tile=False, **kwargs)
        return _mlperf_k.gemm_mxfp4_flydsl_kernel(*args, **kwargs)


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
from primus_turbo.pytorch.core.low_precision import MXFP4_BLOCK_SIZE, ScalingGranularity, float4_e2m1fn_x2
from primus_turbo.pytorch.core.utils import is_gfx942, is_gfx950


def ceil_div(a, b):
    return (a + b - 1) // b


def get_gemm_logical_shape(
    a: torch.Tensor, b: torch.Tensor, trans_a: bool, trans_b: bool
) -> Tuple[int, int, int]:
    assert a.ndim == 2 and b.ndim == 2, (
        f"Expected both a and b to be 2D tensors, but got a.ndim={a.ndim}, b.ndim={b.ndim}"
    )
    M = a.shape[1] if trans_a else a.shape[0]
    Ka = a.shape[0] if trans_a else a.shape[1]
    Kb = b.shape[1] if trans_b else b.shape[0]
    N = b.shape[0] if trans_b else b.shape[1]
    assert Ka == Kb, f"GEMM K mismatch: a has K={Ka}, b has K={Kb}"
    return M, N, Ka


_COMMON_SUPPORTED_DTYPES = (
    (float4_e2m1fn_x2, float4_e2m1fn_x2, torch.float16),
    (float4_e2m1fn_x2, float4_e2m1fn_x2, torch.bfloat16),
)


# The hipBLASLt and AITER FP4 GEMMs cannot write an output of 2**32 bytes or more: 2**31 elements of a 16-bit
# output, 2**30 of an fp32 one (hipBLASLt accumulating into an fp32 buffer). hipBLASLt finds no algorithm, and AITER
# writes wrong values into the rows of the tile that crosses the boundary. Both refuse such a GEMM, so dispatch runs
# it on FlyDSL, which writes it correctly (or raises where FlyDSL cannot take it).
FP4_GEMM_MAX_OUT_BYTES = 1 << 32


def fp4_gemm_out_fits(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> bool:
    """Whether the NT GEMM ``[M, N] = a [M, K] @ b [N, K]^T`` writes fewer than ``FP4_GEMM_MAX_OUT_BYTES`` bytes of
    ``out_dtype``. Plain arithmetic, safe inside compiled regions."""
    return a.size(0) * b.size(0) * out_dtype.itemsize < FP4_GEMM_MAX_OUT_BYTES


class GEMMFP4HipBLASLtBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = ((False, True, False),)

    HIPBLASLT_M_MULTIPLE = 16
    HIPBLASLT_N_MULTIPLE = 16
    HIPBLASLT_K_MULTIPLE = 128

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        # HipBLASLt vendor wrapper has no preshuffle plumbing (see
        # csrc/kernels/gemm/hipblaslt_gemm.cu) and would silently produce
        # garbage on AITER-preshuffled inputs. Refuse the layout cleanly.
        if preshuffled:
            return False
        # It returns a new tensor unless it accumulates: no plain store into a caller's buffer.
        if out is not None and not inplace_add_to_out:
            return False

        supported = True
        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and out.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )
        supported &= not is_gfx942()
        written_dtype = out.dtype if inplace_add_to_out and out is not None else out_dtype
        supported &= fp4_gemm_out_fits(a, b, written_dtype)
        # check ScalingGranularity
        supported &= granularity in GEMMFP4HipBLASLtBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP4HipBLASLtBackend.SUPPORTED_DTYPES
        supported &= (trans_a, trans_b, trans_c) in GEMMFP4HipBLASLtBackend.SUPPORTED_LAYOUTS

        # check dimension. Assume layout is NT.
        supported &= (
            a.size(0) % GEMMFP4HipBLASLtBackend.HIPBLASLT_M_MULTIPLE == 0
            and b.size(0) % GEMMFP4HipBLASLtBackend.HIPBLASLT_N_MULTIPLE == 0
        )

        # NOTE: The k dim is packed for FP4. So it need to multiply 2.
        supported &= (a.size(1) * 2) % GEMMFP4HipBLASLtBackend.HIPBLASLT_K_MULTIPLE == 0 and (
            b.size(1) * 2
        ) % GEMMFP4HipBLASLtBackend.HIPBLASLT_K_MULTIPLE == 0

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        # preshuffled is accepted only so the dispatcher's uniform
        # execute(**kwargs) call works; can_handle already rejected the
        # preshuffled=True case.
        del preshuffled
        # TODO(ruibin): Add padding
        # hipBLASLt takes the leading dimension off the shape: a row-pitched fp4 operand (the
        # FlyDSL dual quant's) has to be compacted first.
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp4(
            a.contiguous(),
            a_scale_inv,
            b.contiguous(),
            b_scale_inv,
            out_dtype,
            trans_a,
            trans_b,
            trans_c,
            granularity.name,
            1.0 if inplace_add_to_out else 0.0,
            out if inplace_add_to_out else None,
        )


def aiter_gemm_a4w4(a, b, a_scale_inv, b_scale_inv, out_dtype):
    """``aiter.gemm_a4w4`` on a shuffled ``b`` whose rows are padded to whole 256-wide N tiles.

    AITER's 192x256, 224x256, 256x256 and 128x512 asm kernels store the whole last N tile with no
    mask at N, so at a ragged N the extra columns overwrite the start of the next output row
    (ROCm/aiter#9151). Zero rows appended after the shuffle are zero 16-row shuffle blocks, and the
    shuffled scales already have 256-row padding.
    """
    n = b.size(0)
    n_pad = ceil_div(n, 256) * 256
    if n_pad != n:
        pad = b.new_zeros((n_pad - n, b.size(1)), dtype=torch.uint8)
        b = torch.cat((b.view(torch.uint8), pad)).view(b.dtype)
    out = get_aiter().gemm_a4w4(a, b, a_scale_inv, b_scale_inv, dtype=out_dtype, bpreshuffle=True)
    return out if n_pad == n else out[:, :n].contiguous()


class GEMMFP4AITERBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = ((False, True, False),)

    AITER_FP4GEMM_M_MULTIPLE = 16
    AITER_FP4GEMM_N_MULTIPLE = 16
    AITER_FP4GEMM_K_MULTIPLE = 32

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        packed_scale_tile: Optional[Tuple[int, int, int]] = None,
        **kwargs,
    ) -> bool:
        # Neither a store into a caller's buffer nor another backend's packed scale slab.
        if out is not None or packed_scale_tile is not None:
            return False
        # A pre-shuffled scale tensor is self-identifying: AITER's is the canonical shape in
        # uint8, another backend's packed layout is neither. Checking the tensor rather than
        # taking the caller's word also means a mislabelled one is refused, not misread.
        if preshuffled and not (
            a_scale_inv.ndim == 2 and a_scale_inv.element_size() == 1 and b_scale_inv.ndim == 2
        ):
            return False
        supported = True
        # TODO: this backend has no beta=1 accumulate epilogue yet.
        supported &= not inplace_add_to_out
        # TODO(ruibin): add gfx1250 support for aiter backend.
        supported &= is_gfx950()
        supported &= fp4_gemm_out_fits(a, b, out_dtype)
        # check ScalingGranularity
        supported &= granularity in GEMMFP4AITERBackend.SUPPORTED_GRANULARITIES
        # check dtype
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP4AITERBackend.SUPPORTED_DTYPES
        supported &= (trans_a, trans_b, trans_c) in GEMMFP4AITERBackend.SUPPORTED_LAYOUTS

        # check dimension
        supported &= (
            a.size(0) % GEMMFP4AITERBackend.AITER_FP4GEMM_M_MULTIPLE == 0
            and b.size(0) % GEMMFP4AITERBackend.AITER_FP4GEMM_N_MULTIPLE == 0
            and a.size(1) * 2 % GEMMFP4AITERBackend.AITER_FP4GEMM_K_MULTIPLE == 0
        )

        return supported

    @staticmethod
    def tuning_kwargs(**kwargs):
        # In deployment the quantiser hands this backend its own layout, so the three shuffle
        # launches the raw-E8M0 path pays are not part of its steady state. Time it without
        # them: the bytes are the wrong permutation, which costs nothing and is never read for
        # anything but their timing.
        return {**kwargs, "preshuffled": True}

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
        preshuffled: bool = False,
        **kwargs,
    ):
        a, b = a.contiguous(), b.contiguous()  # the row pitch is not an argument here
        if preshuffled:
            # Fast path: caller guarantees a_scale_inv, b_scale_inv, and b
            # were already produced in the AITER 16x16-tile layout (e.g. via
            # quantize_mxfp4{,_dual}(shuffle_scale=True, shuffle_out=True)).
            # Skip the 3 standalone shuffle kernel launches.
            return aiter_gemm_a4w4(a, b, a_scale_inv, b_scale_inv, out_dtype)

        # NOTE: AITER FP4 GEMM requires shuffled scale and B
        a_scale_inv_shuffled = torch.ops.primus_turbo_cpp_extension.shuffle_scale(a_scale_inv, [16, 16])
        b_scale_inv_shuffled = torch.ops.primus_turbo_cpp_extension.shuffle_scale(b_scale_inv, [16, 16])
        b_shuffled = torch.ops.primus_turbo_cpp_extension.shuffle_weight(b, [16, 16])
        return aiter_gemm_a4w4(a, b_shuffled, a_scale_inv_shuffled, b_scale_inv_shuffled, out_dtype)


class GEMMFP4FlyDSLBackend(KernelBackend):
    """FlyDSL 4-wave MXFP4 dense GEMM backend (gfx950 / CDNA4 only).

    NT only (trans_a=F, trans_b=T), E2M1 fp4 operands, bf16/fp16 out. Per-1x32 E8M0
    block scales [M,K//32]/[N,K//32] are passed straight to ``gemm_mxfp4_flydsl_kernel``,
    which repacks them into the lane-contiguous VGPR-direct layout via a separate
    FlyDSL preshuffle kernel (quant stays generic, mirroring the mxfp8 GEMM). The
    kernel is a whole-loop bare-asm path tuned for 256x256x256 tiles, so M/N/K must
    all be multiples of 256.
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype)
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES)

    # (trans_a, trans_b, trans_c)
    SUPPORTED_LAYOUTS = ((False, True, False),)

    FLYDSL_FP4_MN_MULTIPLE = 64
    FLYDSL_FP4_K_MULTIPLE = 64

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        packed_scale_tile: Optional[Tuple[int, int, int]] = None,
        **kwargs,
    ) -> bool:

        # `preshuffled` says the scales are already in some backend's layout; which one is
        # legible from the tensor itself, so no flag has to carry it. This GEMM's packed slab is
        # flat int32; AITER's is the canonical 2-D uint8 shape, and reading one as the other is
        # exactly the silent-corruption case, so the shape decides rather than the caller.
        if preshuffled and not (a_scale_inv.dtype == torch.int32 and a_scale_inv.ndim == 1):
            return False

        supported = True
        if inplace_add_to_out:
            supported &= out is not None and out.dtype == out_dtype
            supported &= out_dtype in (torch.bfloat16, torch.float16)
            supported &= not trans_c
        elif out is not None:
            # a beta=0 store into the caller's buffer
            supported &= out.dtype == out_dtype and out.is_contiguous() and not trans_c
        # gfx950 (CDNA4) only: mfma_scale_f32_16x16x128_f8f6f4 is absent below.
        supported &= is_gfx950()
        supported &= granularity in GEMMFP4FlyDSLBackend.SUPPORTED_GRANULARITIES
        supported &= a.ndim == 2 and b.ndim == 2
        supported &= (a.dtype, b.dtype, out_dtype) in GEMMFP4FlyDSLBackend.SUPPORTED_DTYPES
        supported &= (trans_a, trans_b, trans_c) in GEMMFP4FlyDSLBackend.SUPPORTED_LAYOUTS
        if not supported:
            return False

        m, n = a.size(0), b.size(0)
        k = a.size(1) * 2  # FP4 K dim is packed (2 values / byte)
        mn_mul = GEMMFP4FlyDSLBackend.FLYDSL_FP4_MN_MULTIPLE
        supported &= (m % mn_mul == 0) and (n % mn_mul == 0)
        supported &= k % GEMMFP4FlyDSLBackend.FLYDSL_FP4_K_MULTIPLE == 0

        if preshuffled:
            # One 256-row region per tile of the launch's own tile pick, K rounded up to 256 and
            # K/128 dwords per row -- the extent `_check_packed_scale_tile` enforces -- and no
            # longer carrying the contraction, hence the explicit `k=` at the call below, taken
            # off the fp4 data.
            allow_narrow = kwargs.get("allow_narrow_n_tile", True)
            k128 = (k + 255) // 256 * 2

            def _packed_ok(s, dim, tile):
                return s.dtype == torch.int32 and s.numel() == (dim + tile - 1) // tile * 256 * k128

            supported &= _packed_ok(a_scale_inv, m, mxfp4_packed_scale_block_m(m, n, k)) and _packed_ok(
                b_scale_inv, n, mxfp4_packed_scale_block_n(m, n, k, allow_narrow_n_tile=allow_narrow)
            )
            if supported and packed_scale_tile is not None:
                # Slabs packed for one tile (e.g. the MXFP6 packers' tilescale MXFP4 directions): this GEMM
                # reads them only where it tiles the shape the same way.
                accum = bool(inplace_add_to_out)
                narrow = kwargs.get("allow_narrow_n_tile", True)
                supported &= (
                    _flydsl_packed_tile(m, n, k, out_dtype == torch.float16, accum, narrow)
                    == packed_scale_tile
                )
            return supported
        if packed_scale_tile is not None:
            return False

        # Raw E8M0 block scales, 1 byte/elem, [DIM, K//32] (the GEMM wrapper preshuffles
        # them into its lane-contiguous layout).
        def _scale_ok(s, dim):
            return s.ndim == 2 and s.shape[0] == dim and s.shape[1] * 64 <= k * 2 and s.element_size() == 1

        supported &= _scale_ok(a_scale_inv, m)
        supported &= _scale_ok(b_scale_inv, n)
        return supported

    @staticmethod
    def tuning_kwargs(**kwargs):
        # Same reasoning as the AITER backend: the repack is an artefact of being handed raw
        # E8M0, not part of the steady state, so time this one on a slab of the packed shape.
        # Its contents are never read for anything but their timing.
        if kwargs.get("preshuffled"):
            return kwargs
        a, b = kwargs["a"], kwargs["b"]
        k = a.size(1) * 2
        k128 = (k + 255) // 256 * 2
        # The slab has the size the launch reads (its N tile, K on 256): the GEMM rejects packed
        # scales of another size.
        block_n = mxfp4_packed_scale_block_n(
            a.size(0), b.size(0), k, allow_narrow_n_tile=kwargs.get("allow_narrow_n_tile", True)
        )

        def _slab(dim, tile=256):
            return torch.empty((dim + tile - 1) // tile * 256 * k128, dtype=torch.int32, device=a.device)

        return {
            **kwargs,
            "a_scale_inv": _slab(a.size(0)),
            "b_scale_inv": _slab(b.size(0), block_n),
            "preshuffled": True,
        }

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
        preshuffled: bool = False,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        # Raw E8M0 block scales ([DIM, K/32], 1 byte/elem) are passed straight through; the
        # FlyDSL GEMM wrapper repacks them into its lane-contiguous layout via a separate
        # preshuffle kernel on the same stream (quant stays generic). The whole-loop kernel
        # consumes any K % 256 (KI//2 pairs + MFMA-only odd tail). Scales already in that
        # layout skip the repack, worth ~1.5% of the GEMM; being flat, they no longer carry
        # the contraction, so K comes off the fp4 data instead.
        return gemm_mxfp4_flydsl_kernel(
            a,
            a_scale_inv,
            b,
            b_scale_inv,
            out_dtype=out_dtype,
            trans_c=trans_c,
            beta=1.0 if inplace_add_to_out else 0.0,
            out=out,
            scales_prepacked=preshuffled,
            k=(a.size(1) * 2) if preshuffled else None,
            allow_narrow_n_tile=kwargs.get("allow_narrow_n_tile", True),
        )


@functools.lru_cache(maxsize=4096)
def _flydsl_packed_tile(
    m: int, n: int, k: int, out_fp16: bool, accum: bool, allow_narrow_n_tile: bool = True
) -> Tuple[int, int, int]:
    """(block_m, block_n, B interleave) of the packed scale layout FlyDSL's MXFP4 GEMM reads for this shape and
    N-tile option."""
    return mxfp4_packed_scale_tile(
        m,
        n,
        k,
        out_dtype=torch.float16 if out_fp16 else torch.bfloat16,
        accum=accum,
        allow_narrow_n_tile=allow_narrow_n_tile,
    )


# Both race on raw E8M0, where they take the same operands and each converts them its own way.
# AITER's three shuffle launches are its real cost under that contract; a caller that wants to
# skip them passes `preshuffled=True`, and is then AITER's alone to serve.
_GEMM_FP4_BACKENDS = {
    BackendType.AITER: BackendEntry(GEMMFP4AITERBackend),
    BackendType.HIPBLASLT: BackendEntry(GEMMFP4HipBLASLtBackend),
    BackendType.FLYDSL: BackendEntry(GEMMFP4FlyDSLBackend),
}


class GEMMFP4KernelDispatcher(AutoKernelDispatcher):
    _backends = _GEMM_FP4_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls,
        a,
        b,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        granularity,
        preshuffled=False,
        inplace_add_to_out=False,
        allow_narrow_n_tile=True,
        out=None,
        packed_scale_tile=None,
        **kwargs,
    ):
        m, n, k = get_gemm_logical_shape(a, b, trans_a, trans_b)
        # An fp4 row is K/2 bytes, so whether it starts on a 128-byte line is the caller's
        # allocation to decide, and the backends do not pay for the misaligned case equally.
        # Same logical shape, two allocations, two answers -- so the stride is part of the key.
        # Not every backend carries the beta=1 epilogue, so a choice tuned for the
        # plain GEMM must not be reused for the accumulating one (a cache hit skips
        # can_handle and would call a backend that ignores `out`).
        # FlyDSL launches a different kernel without the narrow N tile, so the race between the
        # backends can come out differently: the option is part of the key too.
        return (
            m,
            n,
            k,
            a.dtype,
            b.dtype,
            out_dtype,
            trans_a,
            trans_b,
            trans_c,
            granularity,
            preshuffled,
            inplace_add_to_out,
            allow_narrow_n_tile,
            # A plain store into a caller's buffer is FlyDSL's alone, as is a slab packed for one tile.
            out is not None and not inplace_add_to_out,
            packed_scale_tile,
            a.stride(0),
            b.stride(0),
        )


_FP4_BACKEND_FOR_SHAPE: dict = {}


def resolve_fp4_backend(
    m: int,
    n: int,
    k: int,
    *,
    out_dtype: torch.dtype,
    device: torch.device,
    granularity: ScalingGranularity = ScalingGranularity.MX_BLOCKWISE,
    default_backend: BackendType = BackendType.HIPBLASLT,
) -> BackendType:
    """Which backend will serve this GEMM, asked before there is anything to serve it with.

    The scale layout a quantiser emits decides which backends can read it, so asking after the
    fact only confirms a choice already made. This asks first, off the shapes alone: the race
    times each candidate on the layout it would be fed (see ``KernelBackend.tuning_kwargs``),
    and none of it reads the operands for anything but their timing, so empty ones will do.

    Cached per shape -- the answer cannot change between two calls with the same arguments, and
    running the race is not cheap.
    """
    key = (m, n, k, out_dtype, str(device), granularity, default_backend)
    hit = _FP4_BACKEND_FOR_SHAPE.get(key)
    if hit is not None:
        return hit

    def _fp4(rows):
        return torch.empty((rows, k // 2), dtype=float4_e2m1fn_x2, device=device)

    def _scale(rows):
        return torch.empty((rows, k // 32), dtype=torch.uint8, device=device)

    chosen = GEMMFP4KernelDispatcher.resolve(
        default_backend,
        GlobalBackendManager.get_gemm_backend(PrecisionType.FP4),
        a=_fp4(m),
        b=_fp4(n),
        a_scale_inv=_scale(m),
        b_scale_inv=_scale(n),
        out_dtype=out_dtype,
        trans_a=False,
        trans_b=True,
        trans_c=False,
        granularity=granularity,
        preshuffled=False,
    )
    _FP4_BACKEND_FOR_SHAPE[key] = chosen
    return chosen


@_torch_custom_op_wrapper("primus_turbo::gemm_fp4_impl", mutates_args=(), device_types="cuda")
def gemm_fp4_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    default_backend: int,
    preshuffled: bool = False,
    allow_narrow_n_tile: bool = True,
) -> torch.Tensor:
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
    granularity_enum = ScalingGranularity(granularity)

    kwargs = dict(
        a=a,
        b=b,
        a_scale_inv=a_scale_inv,
        b_scale_inv=b_scale_inv,
        out_dtype=out_dtype,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        granularity=granularity_enum,
        preshuffled=preshuffled,
        allow_narrow_n_tile=allow_narrow_n_tile,
    )

    return GEMMFP4KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@_register_fake(gemm_fp4_impl, "gemm_fp4_impl")
def gemm_fp4_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    default_backend: int,
    preshuffled: bool = False,
    allow_narrow_n_tile: bool = True,
) -> torch.Tensor:
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    return torch.empty(m, n, dtype=out_dtype, device=a.device)


@_torch_custom_op_wrapper("primus_turbo::gemm_fp4_accum_impl", mutates_args={"out"}, device_types="cuda")
def gemm_fp4_accum_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    out: torch.Tensor,
    default_backend: int,
    preshuffled: bool = False,
    allow_narrow_n_tile: bool = True,
) -> None:
    """Dense FP4 GEMM that accumulates into ``out`` instead of returning.

    Computes ``out += op(A) @ op(B)``, folding the accumulation into the GEMM
    epilogue (beta=1)
    """
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_gemm_backend(PrecisionType.FP4)
    granularity_enum = ScalingGranularity(granularity)

    kwargs = dict(
        a=a,
        b=b,
        a_scale_inv=a_scale_inv,
        b_scale_inv=b_scale_inv,
        out_dtype=out_dtype,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        granularity=granularity_enum,
        preshuffled=preshuffled,
        allow_narrow_n_tile=allow_narrow_n_tile,
        inplace_add_to_out=True,
        out=out,
    )

    # The tuner benchmarks a backend by launching it repeatedly, so letting it tune on
    # the caller's buffer would accumulate the wgrad once per warmup and timing
    # iteration. Prime the cache on a scratch buffer first: the tune key ignores `out`,
    # so the dispatch below hits that cache and runs exactly once on the real buffer.
    # Zeroed, not empty -- beta=1 reads the buffer back and NaNs would skew the timings.
    if GlobalBackendManager.auto_tune_enabled() and not GEMMFP4KernelDispatcher._is_graph_capturing():
        GEMMFP4KernelDispatcher.tune(**{**kwargs, "out": torch.zeros_like(out)})

    GEMMFP4KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


@_register_fake(gemm_fp4_accum_impl, "gemm_fp4_accum_impl")
def gemm_fp4_accum_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    out: torch.Tensor,
    default_backend: int,
    preshuffled: bool = False,
    allow_narrow_n_tile: bool = True,
) -> None:
    m, n, _ = get_gemm_logical_shape(a, b, trans_a, trans_b)
    if trans_c:
        m, n = n, m
    assert tuple(out.shape) == (m, n), f"out shape {tuple(out.shape)} must equal {(m, n)}"
    return None


def _alloc_dense_act_buffers(M: int, I: int, device):
    """Row/col MXFP4 pair matching :func:`quantize_fp4_with_trans` on ``[M, I]``."""
    e8 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    i_pad = -(-I // 128) * 128
    m_pad = -(-M // 256) * 256
    row_out = torch.empty((M, i_pad // 2), dtype=torch.uint8, device=device)
    row_sc = torch.empty((M, i_pad // MXFP4_BLOCK_SIZE), dtype=torch.uint8, device=device)
    if i_pad != I:
        row_out[:, I // 2 :].zero_()
        row_sc[:, I // MXFP4_BLOCK_SIZE :].zero_()
    col_out = torch.empty((I, m_pad // 2), dtype=torch.uint8, device=device)
    col_sc = torch.empty((I, m_pad // MXFP4_BLOCK_SIZE), dtype=torch.uint8, device=device)
    return (
        row_out.view(float4_e2m1fn_x2),
        row_sc.view(e8),
        col_out.view(float4_e2m1fn_x2),
        col_sc.view(e8),
    )


@_torch_custom_op_wrapper("primus_turbo::gemm_fp4_glu_quant_impl", mutates_args=(), device_types="cuda")
def gemm_fp4_glu_quant_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    probs: torch.Tensor,
    out_dtype: torch.dtype,
    row_use_sr: bool,
    col_use_sr: bool,
    scale_rounding_mode: int,
    activation: str,
    clamp_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense MXFP4 GEMM + SwiGLU + dual-quant of ``act``. ``l1`` stays BF16."""
    M, two_i = int(a.shape[0]), int(b.shape[0])
    assert two_i % 2 == 0
    I = two_i // 2
    K = int(a_scale_inv.shape[1]) * 32
    assert dense_glu_epi_quant_supported(K, I, M, out_dtype)
    l1 = torch.empty((M, two_i), device=a.device, dtype=out_dtype)
    row_out, row_sc, col_out, col_sc = _alloc_dense_act_buffers(M, I, a.device)
    gemm_mxfp4_glu_quant_flydsl_kernel(
        a,
        a_scale_inv,
        b,
        b_scale_inv,
        l1,
        probs,
        row_out,
        row_sc,
        col_out,
        col_sc,
        out_dtype=out_dtype,
        row_use_sr=row_use_sr,
        col_use_sr=col_use_sr,
        scale_rounding_mode=scale_rounding_mode,
        activation=activation,
        clamp_limit=clamp_limit,
    )
    return l1, row_out, row_sc, col_out, col_sc


@gemm_fp4_glu_quant_impl.register_fake
def gemm_fp4_glu_quant_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    probs: torch.Tensor,
    out_dtype: torch.dtype,
    row_use_sr: bool,
    col_use_sr: bool,
    scale_rounding_mode: int,
    activation: str,
    clamp_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del a_scale_inv, b_scale_inv, probs, row_use_sr, col_use_sr, scale_rounding_mode, activation, clamp_limit
    M, two_i = a.shape[0], b.shape[0]
    I = two_i // 2
    row_out, row_sc, col_out, col_sc = _alloc_dense_act_buffers(M, I, a.device)
    return (
        torch.empty((M, two_i), device=a.device, dtype=out_dtype),
        row_out,
        row_sc,
        col_out,
        col_sc,
    )


@_torch_custom_op_wrapper("primus_turbo::gemm_fp4_dglu_quant_impl", mutates_args=(), device_types="cuda")
def gemm_fp4_dglu_quant_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    l1: torch.Tensor,
    probs: torch.Tensor,
    out_dtype: torch.dtype,
    row_use_sr: bool,
    col_use_sr: bool,
    scale_rounding_mode: int,
    activation: str,
    clamp_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense MXFP4 fc2 dgrad + dSwiGLU + dual-quant of ``grad_l1``."""
    M, I = int(a.shape[0]), int(b.shape[0])
    K = int(a_scale_inv.shape[1]) * 32
    assert dense_dglu_epi_quant_supported(K, I, M, out_dtype)
    n_n = (I + 255) // 256
    grad_probs = torch.zeros((n_n, M), device=a.device, dtype=torch.float32)
    row_out, row_sc, col_out, col_sc = _alloc_dense_act_buffers(M, 2 * I, a.device)
    gemm_mxfp4_dglu_quant_flydsl_kernel(
        a,
        a_scale_inv,
        b,
        b_scale_inv,
        l1,
        probs,
        grad_probs,
        row_out,
        row_sc,
        col_out,
        col_sc,
        out_dtype=out_dtype,
        row_use_sr=row_use_sr,
        col_use_sr=col_use_sr,
        scale_rounding_mode=scale_rounding_mode,
        activation=activation,
        clamp_limit=clamp_limit,
    )
    return row_out, row_sc, col_out, col_sc


@gemm_fp4_dglu_quant_impl.register_fake
def gemm_fp4_dglu_quant_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    l1: torch.Tensor,
    probs: torch.Tensor,
    out_dtype: torch.dtype,
    row_use_sr: bool,
    col_use_sr: bool,
    scale_rounding_mode: int,
    activation: str,
    clamp_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del (
        a_scale_inv,
        b_scale_inv,
        l1,
        probs,
        out_dtype,
        row_use_sr,
        col_use_sr,
        scale_rounding_mode,
        activation,
        clamp_limit,
    )
    M, I = a.shape[0], b.shape[0]
    return _alloc_dense_act_buffers(M, 2 * I, a.device)
