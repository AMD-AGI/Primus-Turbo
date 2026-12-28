###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""AITER's low-precision GEMMs as Primus-Turbo launches them: what its kernels need and do not check themselves, and
the backends of the dense GEMM that run them (MXFP4 and MXFP6).

``aiter_gemm_a4w4`` (MXFP4) pads the N of an operand; ``aiter_gemm_a6w6`` (MXFP6) splits an output of 2 GiB or more
into launches the kernel can address and gives a bias to its store epilogue where the installed aiter has one. Which
calls reach them, and what every such call has to satisfy whoever runs it, is the operator's to say.
"""

import functools
import inspect
from typing import Optional

import torch

from primus_turbo.common.aiter_utils import get_aiter
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import MXFP6_TILE_SIZE, ScalingGranularity, float4_e2m1fn_x2
from primus_turbo.common.mxfp6 import mxfp6_pack_sizes
from primus_turbo.kernels._library import KernelBackend
from primus_turbo.kernels.gemm.contracts._fp4 import contract_of
from primus_turbo.kernels.gemm.libraries import computes, fp4_gemm_out_fits

__all__ = [
    "GEMMFP4AITERBackend",
    "GEMMFP6AITERBackend",
    "a6w6_in_range",
    "aiter_gemm_a4w4",
    "aiter_gemm_a6w6",
    "aiter_has_a6w6_bias_epilogue",
]


def aiter_gemm_a4w4(a, b, a_scale_inv, b_scale_inv, out_dtype):
    """``aiter.gemm_a4w4`` on a shuffled ``b`` whose rows are padded to whole 256-wide N tiles.

    AITER's 192x256, 224x256, 256x256 and 128x512 asm kernels store the whole last N tile with no
    mask at N, so at a ragged N the extra columns overwrite the start of the next output row
    (ROCm/aiter#9151). Zero rows appended after the shuffle are zero 16-row shuffle blocks, and the
    shuffled scales already have 256-row padding.
    """
    n = b.size(0)
    n_pad = -(-n // 256) * 256
    if n_pad != n:
        pad = b.new_zeros((n_pad - n, b.size(1)), dtype=torch.uint8)
        b = torch.cat((b.view(torch.uint8), pad)).view(b.dtype)
    out = get_aiter().gemm_a4w4(a, b, a_scale_inv, b_scale_inv, dtype=out_dtype, bpreshuffle=True)
    return out if n_pad == n else out[:, :n].contiguous()


@functools.lru_cache(maxsize=None)
def aiter_has_a6w6_bias_epilogue(entry_point: str = "gemm_a6w6") -> bool:
    """Whether aiter's ``entry_point`` takes a ``bias`` for its store epilogue.

    Probed by parameter rather than by symbol or version: the entry point exists either way,
    only its signature changes. Cached (it cannot change within a process); tests that fake an
    aiter must ``cache_clear()``. Never raises.
    """
    try:
        fn = getattr(get_aiter(), entry_point, None)
        return fn is not None and "bias" in inspect.signature(fn).parameters
    except (ImportError, TypeError, ValueError):
        return False


def _aiter_gemm_out(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    k: int,
    bias: Optional[torch.Tensor],
    tuned_m: Optional[int] = None,
) -> None:
    """AITER into a caller-owned ``[M, N]`` buffer.

    The tuned kernel for this shape (for ``tuned_m`` rows when given: a row chunk of a larger
    GEMM runs that GEMM's kernel), as ``gemm_a6w6`` itself would pick it; aiter's own default
    when the shape is untuned. M and N are tile multiples, so the launch needs no padding and
    stores straight into ``out``; K is a 128 multiple, i.e. already the padded K.
    """
    aiter = get_aiter()
    m, n = out.shape
    m = tuned_m if tuned_m is not None else m
    config = aiter.get_GEMM_A6W6_config(m, n, k) if hasattr(aiter, "get_GEMM_A6W6_config") else None
    kernel_name = str(config["kernelName"]) if config is not None else None
    if bias is not None and aiter_has_a6w6_bias_epilogue("gemm_a6w6_asm"):
        aiter.gemm_a6w6_asm(a, b, a_scale, b_scale, out, k, kernel_name, bias=bias)
    else:
        aiter.gemm_a6w6_asm(a, b, a_scale, b_scale, out, k, kernel_name)
        if bias is not None:
            out.add_(bias)


# AITER's A6W6 kernel addresses its output with 32-bit buffer offsets, so one launch writes less
# than 2 GiB of it. It does not refuse a larger output: it leaves every byte past 2 GiB unwritten
# (a 98304 x 12288 bf16 output keeps its last 11% as whatever the allocator handed out). A
# larger output is therefore computed in row chunks.
_MAX_OUT_BYTES = 1 << 31


def _chunk_rows(n: int) -> int:
    """The most output rows, a multiple of the 256-row tile, one A6W6 launch can write."""
    rows = (_MAX_OUT_BYTES - 1) // (n * 2)
    return rows // MXFP6_TILE_SIZE * MXFP6_TILE_SIZE


def _row_chunks(a: torch.Tensor, a_scale: torch.Tensor, m: int, n: int, k: int):
    """``(a, a_scale, m0, m1)`` per launch of a GEMM whose output reaches 2 GiB.

    A 256-row tile of the A blob and of its scales is a contiguous byte range, so a chunk of
    whole tiles is a slice of each; output rows do not depend on one another, so the chunks
    give the same bits as one launch would.
    """
    rows = _chunk_rows(n)
    tile_bytes, tile_scale_bytes = mxfp6_pack_sizes(MXFP6_TILE_SIZE, k)
    for m0 in range(0, m, rows):
        m1 = min(m, m0 + rows)
        t0, t1 = m0 // MXFP6_TILE_SIZE, m1 // MXFP6_TILE_SIZE  # M is a tile multiple
        yield (
            a[t0 * tile_bytes : t1 * tile_bytes],
            a_scale[t0 * tile_scale_bytes : t1 * tile_scale_bytes],
            m0,
            m1,
        )


def a6w6_in_range(m: int, n: int, k: int) -> bool:
    """Whether :func:`aiter_gemm_a6w6` can run an ``[M, N]`` GEMM: a row of tiles of its output, and every blob one
    launch reads, are below 2 GiB. The kernel addresses its operands with 32-bit buffer offsets as it does its output
    (and AITER's own packer refuses larger blobs), so it may read a larger blob wrong without an error. Every launch
    reads B and its scales whole, and A and its scales one row chunk (``_row_chunks``)."""
    rows = min(m, _chunk_rows(n))
    if rows <= 0:
        return False
    return max(*mxfp6_pack_sizes(rows, k), *mxfp6_pack_sizes(n, k)) < _MAX_OUT_BYTES


def aiter_gemm_a6w6(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``A[M, K] @ B[N, K].T (+ bias[N])`` on ``"aiter"`` packs (``common/mxfp6.py``), into ``out`` or a new bf16
    ``[M, N]`` tensor. M and N multiples of 256, K of 128, and :func:`a6w6_in_range`."""
    if m > _chunk_rows(n):
        if out is None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        for a_c, a_scale_c, m0, m1 in _row_chunks(a, a_scale, m, n, k):
            _aiter_gemm_out(a_c, a_scale_c, b, b_scale, out[m0:m1], k, bias, tuned_m=m)
        return out
    if out is not None:
        _aiter_gemm_out(a, a_scale, b, b_scale, out, k, bias)
        return out
    aiter = get_aiter()
    if bias is None:
        return aiter.gemm_a6w6(a, b, a_scale, b_scale, m, n, k)
    if aiter_has_a6w6_bias_epilogue("gemm_a6w6"):
        return aiter.gemm_a6w6(a, b, a_scale, b_scale, m, n, k, bias=bias)
    # One extra pass over the output. Rounds twice (GEMM to bf16, then the add) where an
    # epilogue rounds once, so the two differ by at most a last-bit step.
    return aiter.gemm_a6w6(a, b, a_scale, b_scale, m, n, k) + bias


# ---- the backends ----


class GEMMFP4AITERBackend(KernelBackend):
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/aiter"

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.MX_BLOCKWISE,
    }

    # (a_dtype, b_dtype, c_dtype): it writes bf16 only
    SUPPORTED_DTYPES = {(float4_e2m1fn_x2, float4_e2m1fn_x2, torch.bfloat16)}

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
        **kwargs,
    ) -> bool:
        # No store into a caller's buffer.
        if out is not None:
            return False
        # A pre-shuffled scale tensor keeps the canonical shape in uint8.
        if preshuffled and not (
            a_scale_inv.ndim == 2 and a_scale_inv.element_size() == 1 and b_scale_inv.ndim == 2
        ):
            return False
        supported = True
        # TODO: this backend has no beta=1 accumulate epilogue yet.
        supported &= not inplace_add_to_out
        # TODO(ruibin): add gfx1250 support for aiter backend.
        supported &= computes(arch_of(a.device.index), "aiter", contract_of(preshuffled))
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


class GEMMFP6AITERBackend(KernelBackend):
    """AITER's A6W6 GEMM (:func:`aiter_gemm_a6w6`), for calls that passed the contract (``dispatch.gemm._fp6.check``): what
    remains to be asked is whether its kernels can address them."""

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/aiter"

    @staticmethod
    def can_handle(**kwargs) -> bool:
        return GEMMFP6AITERBackend.why_not(**kwargs) is None

    @staticmethod
    def why_not(m: int, n: int, k: int, layout: str = "aiter", **kwargs) -> Optional[str]:
        if layout != "aiter":
            return f"it reads the pack layout 'aiter', not {layout!r}"
        if not a6w6_in_range(m, n, k):
            return (
                f"M={m} N={n} K={k}: a row of tiles of the output, or a packed operand one launch reads (B, or a row "
                "chunk of A), reaches 2 GiB, past the A6W6 kernels' 32-bit buffer offsets"
            )
        return None

    @staticmethod
    def execute(a, a_scale, b, b_scale, m, n, k, bias=None, out=None, **kwargs) -> torch.Tensor:
        return aiter_gemm_a6w6(a, a_scale, b, b_scale, m, n, k, bias, out)
