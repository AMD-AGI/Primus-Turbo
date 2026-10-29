###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 (E2M3) quantize + pack, in either or both contraction directions.

An MXFP6 GEMM operand is not a strided tensor plus a scale tensor. AITER's A6W6 GEMM reads
an opaque blob in its ``mxfp6_c0c1_256_padk2`` layout: 6-bit codes re-tiled into 256-row by
128-K tiles over two byte planes, with the 32-point Hadamard rotation applied along the
contraction axis, plus a packed E8M0 scale blob. Quantizing therefore produces that pair of
1-D uint8 blobs, and the logical shape travels separately because a blob does not encode it.

Training packs each tensor along two axes because the three GEMMs contract different
dimensions (``out = a @ b.T`` with ``a[M, K]``, ``b[N, K]``)::

    fprop  out    = a @ b.T        contract K  ->  row(a),  row(b)
    dgrad  grad_a = grad_out @ b   contract N  ->  row(g),  col(b)
    wgrad  grad_b = grad_out.T @ a contract M  ->  col(g),  col(a)

The dual packer reads the input once and emits both directions from one staged tile, so the
column direction never materialises ``x.t().contiguous()``. Its arithmetic is that of
AITER's own packer (``aiter.quant_mxfp6_gemm``) with the Hadamard normalised by fp32
``1/sqrt(32)``.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.common.aiter_utils import AITER_INSTALL_HINT, get_aiter
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_BLOCK_SIZE,
    MXFP6_GUARD_K_TILES,
    MXFP6_K_TILE_SIZE,
    MXFP6_PACKED_TILE_BYTES,
    MXFP6_SCALE_TILE_BYTES,
    MXFP6_TILE_SIZE,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device

__all__ = [
    "check_mxfp6_support",
    "mxfp6_pack_sizes",
    "mxfp6_data_region",
    "quantize_mxfp6_row",
    "quantize_mxfp6_col",
    "quantize_mxfp6_dual",
]

# The aiter entry points the MXFP6 path needs. All are in the aiter release Primus-Turbo pins.
_A6W6_REQUIRED_ATTRS = ("gemm_a6w6", "gemm_a6w6_asm", "mxfp6_gemm_pack_size")

_MISSING_PACKER_HINT = (
    "This Primus-Turbo build has no MXFP6 packer: it is built only when gfx950 is one of the "
    "offload archs (GPU_ARCHS)."
)


def _ceil(x: int, m: int) -> int:
    return -(-x // m) * m


def _check_aiter_a6w6() -> Tuple[bool, str]:
    """Whether the installed aiter has the A6W6 entry points. Never raises."""
    try:
        aiter = get_aiter()
    except ImportError as exc:
        return False, f"MXFP6 needs aiter. {AITER_INSTALL_HINT} ({exc})"
    missing = [name for name in _A6W6_REQUIRED_ATTRS if not hasattr(aiter, name)]
    if missing:
        return (
            False,
            f"The installed aiter has no A6W6 GEMM (missing: {', '.join(missing)}). {AITER_INSTALL_HINT}",
        )
    return True, ""


def check_mxfp6_support(device: Optional[torch.device] = None) -> Tuple[bool, str]:
    """Return whether MXFP6 can run on ``device`` (default: the current device), and why not.

    Unlike ``check_mxfp4_support`` this takes a device, so a caller can ask about the device
    an operand actually lives on. Never raises: an absent aiter or packer is an answer.
    """
    if not torch.cuda.is_available():
        return False, "MXFP6 requires a ROCm GPU, and torch reports none."
    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    if device.type != "cuda":
        return False, f"MXFP6 operands must live on a ROCm device, got {device}."
    if not is_gfx950_device(device):
        return False, f"MXFP6 requires gfx950 (the A6W6 GEMM and the packer are gfx950-only), got {device}."
    if not hasattr(torch.ops.primus_turbo_cpp_extension, "quantize_mxfp6_dual"):
        return False, _MISSING_PACKER_HINT
    return _check_aiter_a6w6()


def _require_supported(device: torch.device) -> None:
    supported, reason = check_mxfp6_support(device)
    if not supported:
        raise RuntimeError(reason)


def mxfp6_pack_sizes(rows: int, k: int) -> Tuple[int, int]:
    """Byte sizes of the (operand, scale) blobs for a ``[rows, k]`` operand contracting ``k``.

    Both include the ``MXFP6_GUARD_K_TILES`` trailing tiles per row of tiles: never read by the
    GEMM, but it derives its row-tile stride from ``ceil(k / 128) + 2``. Pure integer
    arithmetic, so it also works on SymInts inside a fake kernel.
    """
    n_row_tiles = _ceil(rows, MXFP6_TILE_SIZE) // MXFP6_TILE_SIZE
    n_k_tiles = _ceil(k, MXFP6_K_TILE_SIZE) // MXFP6_K_TILE_SIZE + MXFP6_GUARD_K_TILES
    return (
        n_row_tiles * n_k_tiles * MXFP6_PACKED_TILE_BYTES,
        n_row_tiles * n_k_tiles * MXFP6_SCALE_TILE_BYTES,
    )


def mxfp6_data_region(blob: torch.Tensor, rows: int, k: int, *, is_scale: bool = False) -> torch.Tensor:
    """View of a blob's meaningful tiles, ``[row_tiles, k_tiles, tile_bytes]``, guard tiles dropped.

    The packers leave the guard tiles uninitialised, so any comparison of two blobs has to go
    through this.
    """
    tile_bytes = MXFP6_SCALE_TILE_BYTES if is_scale else MXFP6_PACKED_TILE_BYTES
    n_row_tiles = _ceil(rows, MXFP6_TILE_SIZE) // MXFP6_TILE_SIZE
    n_k_tiles = _ceil(k, MXFP6_K_TILE_SIZE) // MXFP6_K_TILE_SIZE
    return blob.view(n_row_tiles, n_k_tiles + MXFP6_GUARD_K_TILES, tile_bytes)[:, :n_k_tiles, :]


def _check_input(x: torch.Tensor) -> None:
    if x.ndim != 2:
        raise ValueError(f"MXFP6 quantization expects a 2D tensor, got {x.ndim}D")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"MXFP6 quantization expects a bf16 or fp16 tensor, got {x.dtype}")
    rows, cols = x.shape
    if rows <= 0 or cols <= 0 or rows % MXFP6_BLOCK_SIZE or cols % MXFP6_BLOCK_SIZE:
        raise ValueError(
            f"MXFP6 quantization scales per 1x{MXFP6_BLOCK_SIZE} block along either axis, so both "
            f"dimensions must be positive multiples of {MXFP6_BLOCK_SIZE}, got {tuple(x.shape)}"
        )


def _normalize_axis(axis: int) -> int:
    if axis not in (-2, -1, 0, 1):
        raise ValueError(f"MXFP6 quantization axis must be one of -2, -1, 0, 1, got {axis}")
    return axis % 2


@torch.library.custom_op("primus_turbo::quantize_mxfp6_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_impl(x: torch.Tensor, axis: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting ``axis`` (1/-1: C, the row direction; 0/-2: R, the column one).

    Returns ``(packed, scale)`` 1-D uint8 blobs sized by ``mxfp6_pack_sizes``.
    """
    _normalize_axis(axis)
    _check_input(x)
    _require_supported(x.device)
    packed, scale = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6(x.contiguous(), axis)
    return packed, scale


@quantize_mxfp6_impl.register_fake
def _quantize_mxfp6_impl_fake(x: torch.Tensor, axis: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    packed_bytes, scale_bytes = (
        mxfp6_pack_sizes(rows, cols) if _normalize_axis(axis) == 1 else mxfp6_pack_sizes(cols, rows)
    )
    return (
        x.new_empty((packed_bytes,), dtype=torch.uint8),
        x.new_empty((scale_bytes,), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::quantize_mxfp6_dual_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_dual_impl(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``x[M, N]`` in both directions from one read.

    Returns ``(row_packed, row_scale, col_packed, col_scale)``: the row pair contracts N
    (sized ``mxfp6_pack_sizes(M, N)``), the column pair contracts M (``mxfp6_pack_sizes(N, M)``).
    """
    _check_input(x)
    _require_supported(x.device)
    row_p, row_s, col_p, col_s = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_dual(x.contiguous())
    return row_p, row_s, col_p, col_s


@quantize_mxfp6_dual_impl.register_fake
def _quantize_mxfp6_dual_impl_fake(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    row_p, row_s = mxfp6_pack_sizes(rows, cols)
    col_p, col_s = mxfp6_pack_sizes(cols, rows)
    return tuple(x.new_empty((size,), dtype=torch.uint8) for size in (row_p, row_s, col_p, col_s))


def quantize_mxfp6_row(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting C. Returns ``(packed, scale)``."""
    return quantize_mxfp6_impl(x, 1)


def quantize_mxfp6_col(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting R: ``quantize_mxfp6_row(x.T)`` without materialising ``x.T``."""
    return quantize_mxfp6_impl(x, 0)


def quantize_mxfp6_dual(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``x`` in both directions at once: ``(row_packed, row_scale, col_packed, col_scale)``."""
    return quantize_mxfp6_dual_impl(x)
