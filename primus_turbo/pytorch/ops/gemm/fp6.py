###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP6 (E2M3) GEMM on packed operands, ``out[M, N] = A[M, K] @ B[N, K].T``: what every call has to satisfy, the
backend that runs it, and its dispatcher. ``dispatch.py`` chooses (``gemm_fp6``, ``gemm_fp6_into``).

The arguments differ from the other precisions' because both operands are opaque 1-D byte buffers packed by the MXFP6
packers (``common/mxfp6.py``):

- M, N and K are passed explicitly. A buffer does not carry them, and a wrong value would make the GEMM read at the
  wrong strides, so :func:`check` compares every buffer's size with them before anything is chosen.
- There is no transpose option: each buffer already fixes its contraction axis when it is packed, so the caller picks
  the row or column pack per operand and this always computes ``A @ B.T``.

``layout`` is the pack layout of both operands (``MXFP6_LAYOUTS``):

- ``"aiter"``: AITER's packed A6W6 blob. AITER runs it, the only library with an MXFP6 GEMM. An optional ``bias[N]``
  goes into AITER's store epilogue when the installed aiter has one and otherwise into a separate elementwise pass,
  which rounds twice. Callers pass a bias unconditionally and never branch on the aiter version.
- ``"fp4"``: the same GEMM in MXFP4 (A4W4), on operands an MXFP6 packer wrote as MXFP4 directions -- for example a
  backward GEMM whose forward ran MXFP6, with its operands taken from the same dual packs. It is an MXFP4 GEMM like
  any other (:func:`fp4_operands`), with that precision's backends, setting and auto-tune. It has no bias epilogue, so
  a bias is added in a second pass.

A blob does not encode its layout, so the layout is an explicit argument, and part of the tune key. The packers also
record it as a Python attribute of each blob they return (``tag_mxfp6_pack``; MXFP6 packs are raw byte buffers, not
``QuantizedTensor`` s) and :func:`check` compares that too: operands packed for another layout raise, never misread the
bytes. The attribute is an eager-only extra that fails open: it is lost on a view, slice, clone or copy and never
exists under torch.compile, and a blob without it is judged by its size alone.

What only AITER's kernels cannot do, such as an operand of 2 GiB, is not in :func:`check`: AITER's backend refuses
those calls, and another MXFP6 backend may take them. There is no harness for MXFP6 GEMMs, so no Kernel Cells either.
"""

import functools
from typing import Dict, Optional

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import (
    MXFP6_K_TILE_SIZE,
    MXFP6_TILE_SIZE,
    ScalingGranularity,
    float4_e2m1fn_x2,
)
from primus_turbo.common.mxfp6 import MXFP6_LAYOUTS, mxfp6_pack_layout, mxfp6_pack_sizes
from primus_turbo.kernels._dispatch import AutoKernelDispatcher, BackendEntry, KernelBackend, TuneCache
from primus_turbo.pytorch.ops.gemm import defaults
from primus_turbo.pytorch.ops.gemm.aiter_gemm import a6w6_in_range, aiter_gemm_a6w6

__all__ = ["GEMMFP6KernelDispatcher", "check", "fp4_operands", "mxfp6_fp4_gemm_supported"]

# ---- the contract of every call, whichever backend runs it ----


def _pack_tags_mismatch(a, a_scale, b, b_scale, layout: str) -> Optional[str]:
    """What is wrong with the pack tags of a GEMM's operands in ``layout``, or None. A blob a packer tagged
    (``tag_mxfp6_pack``) must carry ``layout``; a blob with no tag (built by a caller,
    or through a compiled region) is judged by its size alone."""
    if layout not in MXFP6_LAYOUTS:
        return f"layout {layout!r} is not one of {sorted(MXFP6_LAYOUTS)}"
    for name, blob in (("a", a), ("a_scale", a_scale), ("b", b), ("b_scale", b_scale)):
        tag = mxfp6_pack_layout(blob)
        if tag is not None and tag != layout:
            return f"operand {name} is packed as {tag!r}, but the GEMM reads layout {layout!r}"
    return None


def mxfp6_fp4_gemm_supported(m: int, n: int, k: int) -> bool:
    """Whether ``layout="fp4"`` serves ``[m, n] = A[m, k] @ B[n, k]^T``: M, N and K multiples of 256 (the
    extents the packers' MXFP4 directions are written for), the output below 2 GiB and every operand below
    4 GiB. Plain arithmetic, safe inside compiled regions."""
    if m <= 0 or n <= 0 or k <= 0 or m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_TILE_SIZE:
        return False
    return m * n * 2 < 1 << 31 and max(m, n) * k // 2 < 1 << 32


def _check_bias(bias: Optional[torch.Tensor], n: int, device: torch.device) -> None:
    if bias is None:
        return
    if bias.ndim != 1 or bias.numel() != n:
        raise ValueError(f"MXFP6 GEMM bias must be a 1D tensor of length N={n}, got {tuple(bias.shape)}.")
    if bias.dtype != torch.bfloat16:
        raise TypeError(f"MXFP6 GEMM bias must be bf16 like the output, got {bias.dtype}.")
    if bias.device != device:
        raise ValueError(f"MXFP6 GEMM bias is on {bias.device}, operands on {device}.")
    if not bias.is_contiguous():
        raise ValueError("MXFP6 GEMM bias must be contiguous.")


def _check_out(out: torch.Tensor, m: int, n: int, device: torch.device) -> None:
    if out.dtype != torch.bfloat16:
        raise TypeError(f"MXFP6 out-GEMM writes bf16 only, got an out of dtype {out.dtype}.")
    if out.ndim != 2 or tuple(out.shape) != (m, n):
        raise ValueError(f"MXFP6 out-GEMM expects a 2-D [{m}, {n}] out, got {tuple(out.shape)}.")
    if not out.is_contiguous():
        raise ValueError("MXFP6 out-GEMM needs a contiguous out: the GEMM stores into it directly.")
    if out.device != device:
        raise ValueError(f"MXFP6 out-GEMM out is on {out.device}, operands on {device}.")


def _check_fp4(m: int, n: int, k: int) -> None:
    if not mxfp6_fp4_gemm_supported(m, n, k):
        raise ValueError(
            f"MXFP4 GEMM on the packers' MXFP4 operands needs M, N and K multiples of {MXFP6_TILE_SIZE} "
            f"(and the output below 2 GiB), got M={m} N={n} K={k}."
        )


# Byte alignment of every ``layout="fp4"`` operand and scale blob (the packers' allocations have it).
_FP4_ALIGN = 16


def _validate_blobs(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    layout: str = "aiter",
) -> None:
    """Reject malformed packed operands with a specific error before they reach a GEMM.

    The blobs carry neither shape nor dtype, so a wrong M/N/K is otherwise invisible: the
    GEMM derives its strides from the dimensions it is handed. Sizing every blob with the
    packer's own size arithmetic is the one place that is catchable.
    """
    for name, blob in (("a", a), ("a_scale", a_scale), ("b", b), ("b_scale", b_scale)):
        if blob.dtype != torch.uint8:
            raise TypeError(f"MXFP6 GEMM operand {name} must be a uint8 blob, got {blob.dtype}.")
        if blob.ndim != 1:
            raise ValueError(f"MXFP6 GEMM operand {name} must be a 1-D blob, got {blob.ndim}-D.")
        if not blob.is_contiguous():
            raise ValueError(f"MXFP6 GEMM operand {name} must be contiguous.")
    devices = {blob.device for blob in (a, a_scale, b, b_scale)}
    if len(devices) != 1:
        raise ValueError(f"MXFP6 GEMM operands must share one device, got {sorted(str(d) for d in devices)}.")
    for name, dim in (("M", m), ("N", n), ("K", k)):
        if dim <= 0:
            raise ValueError(f"MXFP6 GEMM needs positive dimensions, got {name}={dim}.")
    # a is the [M, K] operand and b the [N, K] one in every GEMM direction.
    if layout not in MXFP6_LAYOUTS:
        raise ValueError(f"MXFP6 GEMM layout must be one of {sorted(MXFP6_LAYOUTS)}, got {layout!r}")
    mismatch = _pack_tags_mismatch(a, a_scale, b, b_scale, layout)
    if mismatch is not None:
        raise ValueError(f"MXFP6 GEMM: {mismatch}.")
    if layout == "fp4" and k % MXFP6_TILE_SIZE:
        raise ValueError(f"MXFP6 {layout} GEMM needs K a multiple of {MXFP6_TILE_SIZE}, got K={k}.")
    for name, (operand, scale), (want_operand, want_scale) in (
        ("a", (a, a_scale), mxfp6_pack_sizes(m, k, layout)),
        ("b", (b, b_scale), mxfp6_pack_sizes(n, k, layout)),
    ):
        if operand.numel() != want_operand or scale.numel() != want_scale:
            raise ValueError(
                f"MXFP6 GEMM operand {name} does not match M={m} N={n} K={k}: expected "
                f"{want_operand} operand and {want_scale} scale bytes, got "
                f"{operand.numel()} and {scale.numel()}."
            )
    if layout == "fp4":
        for name, blob in (("a", a), ("a_scale", a_scale), ("b", b), ("b_scale", b_scale)):
            if blob.data_ptr() % _FP4_ALIGN:
                raise ValueError(f"MXFP6 fp4 GEMM operand {name} must start {_FP4_ALIGN}-byte aligned.")


def _check_shape_support(out_dtype: torch.dtype, granularity: ScalingGranularity, m: int, n: int, k: int):
    if granularity != ScalingGranularity.MX_BLOCKWISE:
        raise ValueError(f"MXFP6 GEMM needs MX_BLOCKWISE scaling, got {granularity}.")
    if out_dtype != torch.bfloat16:
        raise ValueError(f"MXFP6 GEMM writes bf16 only, got out_dtype={out_dtype}.")
    if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_K_TILE_SIZE:
        raise ValueError(
            f"MXFP6 GEMM needs M and N multiples of {MXFP6_TILE_SIZE} and K a multiple of "
            f"{MXFP6_K_TILE_SIZE}, got M={m} N={n} K={k}."
        )


_RUNS_BY_INDEX: Dict[int, bool] = {}  # CUDA device index -> _runs_on


def _runs_on(device: torch.device) -> bool:
    """Whether AITER, which has the only MXFP6 GEMM, computes it on this device."""
    return device.type == "cuda" and defaults.library(arch_of(device.index), "aiter", "gemm_mxfp6")


@functools.lru_cache(maxsize=4096)
def _blob_bytes(m: int, n: int, k: int, layout: str) -> Optional[tuple]:
    """Byte sizes (a, a_scale, b, b_scale) of a GEMM whose M, N, K and layout pass every arithmetic check of
    the contract (``_validate_blobs``, ``_check_shape_support``, ``_check_fp4``); None otherwise."""
    try:
        if layout not in MXFP6_LAYOUTS or m <= 0 or n <= 0 or k <= 0:
            return None
        if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_K_TILE_SIZE:
            return None
        if layout == "fp4" and not mxfp6_fp4_gemm_supported(m, n, k):
            return None
        return (*mxfp6_pack_sizes(m, k, layout), *mxfp6_pack_sizes(n, k, layout))
    except (TypeError, ValueError):
        return None


def _args_ok(a, a_scale, b, b_scale, m, n, k, granularity, bias, layout, out) -> bool:
    """Whether a call satisfies the contract (``_validate_blobs``, ``_check_shape_support``, ``_check_bias``,
    ``_check_out``, the GPU, ``_check_fp4``): the common case -- every buffer on one CUDA device --
    tested with integer compares and the shape arithmetic cached. False sends the call through those checks, which
    raise the specific error (or pass a case this test leaves out, such as CPU tensors in off-GPU tests)."""
    if granularity is not ScalingGranularity.MX_BLOCKWISE or type(layout) is not str or not a.is_cuda:
        return False
    sizes = _blob_bytes(m, n, k, layout)
    if sizes is None:
        return False
    dev = a.get_device()
    u8 = torch.uint8
    for t, size in zip((a, a_scale, b, b_scale), sizes):
        if (
            t.dtype != u8
            or t.dim() != 1
            or t.numel() != size
            or not t.is_contiguous()
            or t.get_device() != dev
        ):
            return False
    if (
        layout == "fp4"
        and (a.data_ptr() | a_scale.data_ptr() | b.data_ptr() | b_scale.data_ptr()) % _FP4_ALIGN
    ):
        return False
    bf16 = torch.bfloat16
    if bias is not None and (
        bias.dtype != bf16
        or bias.dim() != 1
        or bias.numel() != n
        or not bias.is_contiguous()
        or bias.get_device() != dev
    ):
        return False
    if out is not None and (
        out.dtype != bf16
        or out.dim() != 2
        or out.shape[0] != m
        or out.shape[1] != n
        or not out.is_contiguous()
        or out.get_device() != dev
    ):
        return False
    if _pack_tags_mismatch(a, a_scale, b, b_scale, layout) is not None:
        return False
    runs = _RUNS_BY_INDEX.get(dev)
    if runs is None:
        runs = _RUNS_BY_INDEX[dev] = _runs_on(a.device)
    return runs


def check(a, a_scale, b, b_scale, m, n, k, out_dtype, granularity, bias, layout, out=None) -> None:
    """Raise the specific error of a call outside the contract, before a backend is chosen."""
    if out_dtype == torch.bfloat16 and _args_ok(
        a, a_scale, b, b_scale, m, n, k, granularity, bias, layout, out
    ):
        return
    _validate_blobs(a, a_scale, b, b_scale, m, n, k, layout)
    _check_shape_support(out_dtype, granularity, m, n, k)
    _check_bias(bias, n, a.device)
    if out is not None:
        _check_out(out, m, n, a.device)
    if not _runs_on(a.device):
        where = arch_of(a.device.index) if a.device.type == "cuda" else a.device.type
        raise RuntimeError(
            f"MXFP6 GEMM does not run on {where} ({a.device}): AITER has the only one, and defaults/<arch>.py "
            "does not list it there."
        )
    if layout == "fp4":
        _check_fp4(m, n, k)


def fp4_operands(a, a_scale, b, b_scale, m: int, n: int, k: int) -> tuple:
    """The operands of a checked ``layout="fp4"`` call as an MXFP4 GEMM takes them, ``(a, a_scale, b, b_scale)``: views,
    the codes as ``[rows, K/2]`` E2M1 pairs and their raw E8M0 scales ``[rows, K/32]``."""
    return (
        a.view(m, k // 2).view(float4_e2m1fn_x2),
        a_scale.view(m, k // 32).view(torch.float8_e8m0fnu),
        b.view(n, k // 2).view(float4_e2m1fn_x2),
        b_scale.view(n, k // 32).view(torch.float8_e8m0fnu),
    )


# ---- the backend ----


class GEMMFP6AITERBackend(KernelBackend):
    """AITER's A6W6 GEMM (``aiter_gemm.py``), for calls that passed :func:`check`: what remains to be asked is
    whether its kernels can address them."""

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


class GEMMFP6KernelDispatcher(AutoKernelDispatcher):
    # AITER has the only A6W6 GEMM, registered with ``autotune=False``: an auto-tune request has nothing to race, and
    # it runs as the default.
    _backends = {BackendType.AITER: BackendEntry(GEMMFP6AITERBackend, autotune=False)}
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, m, n, k, out_dtype, granularity, bias=None, out=None, layout="aiter", **kwargs):
        # The blobs carry no shape, so the key is the explicit M, N, K.
        return (m, n, k, out_dtype, granularity, bias is not None, out is not None, layout)
