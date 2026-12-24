###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The packed operand of the MXFP6 (E2M3) GEMMs, which the packers write and the GEMMs read: its layouts, sizes and
regions, the record of the layout on a packed blob, and whether MXFP6 can run here.

A packed operand is not a strided tensor plus a scale tensor but a pair of 1-D uint8 blobs, and the logical shape
travels separately because a blob does not encode it. ``"aiter"`` is AITER's ``mxfp6_c0c1_256_padk2`` layout: 6-bit
codes re-tiled into 256-row by 128-K tiles over two byte planes, with the 32-point Hadamard rotation applied along the
contraction axis, plus a packed E8M0 scale blob. ``"fp4"`` is an MXFP4 (E2M1) operand: codes row-major ``[rows, K/2]``
and raw E8M0 scales row-major ``[rows, K/32]``, rows padded to 256, the contraction extent a multiple of 256.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.common.aiter_utils import AITER_INSTALL_HINT, get_aiter
from primus_turbo.common.device import is_gfx950_device
from primus_turbo.common.low_precision import (
    MXFP6_BLOCK_SIZE,
    MXFP6_GUARD_K_TILES,
    MXFP6_K_TILE_SIZE,
    MXFP6_PACKED_TILE_BYTES,
    MXFP6_SCALE_TILE_BYTES,
    MXFP6_TILE_SIZE,
)

__all__ = [
    "MXFP6_LAYOUTS",
    "check_mxfp6_support",
    "mxfp6_data_region",
    "mxfp6_layout_code",
    "mxfp6_pack_layout",
    "mxfp6_pack_sizes",
    "tag_mxfp6_pack",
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
    """Return whether ``gemm_fp6`` can run on ``device`` (default: the current device), and why not.

    The check ``gemm_fp6`` and the packers run before each call. Unlike ``check_mxfp4_support`` this takes a device,
    so a caller can ask about the device an operand actually lives on. Never raises: an absent aiter or packer is
    an answer.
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


# Packed operand layouts by name, and the code the packer kernel takes for each. An "fp4" direction is MXFP4.
MXFP6_LAYOUTS = {"aiter": 0, "fp4": 1}


def mxfp6_layout_code(layout: str, k: int) -> int:
    """The packer kernel's code for ``layout``, which must be able to hold the contraction extent ``k``."""
    if layout not in MXFP6_LAYOUTS:
        raise ValueError(f"MXFP6 pack layout must be one of {sorted(MXFP6_LAYOUTS)}, got {layout!r}")
    if layout != "aiter" and k % MXFP6_TILE_SIZE:
        raise ValueError(
            f"an MXFP4 direction needs the contraction extent a multiple of {MXFP6_TILE_SIZE}, got {k}"
        )
    return MXFP6_LAYOUTS[layout]


def mxfp6_pack_sizes(rows: int, k: int, layout: str = "aiter") -> Tuple[int, int]:
    """Byte sizes of the (operand, scale) blobs for a ``[rows, k]`` operand contracting ``k``.

    AITER's blob (``layout="aiter"``) includes the ``MXFP6_GUARD_K_TILES`` trailing tiles per row
    of tiles: never read by the GEMM, but it derives its row-tile stride from
    ``ceil(k / 128) + 2``. An MXFP4 pack (``"fp4"``) has rows padded to 256, no guard tiles, half
    a byte per code and one scale byte per 32 values. Pure integer arithmetic, so it also works
    on SymInts inside a fake kernel.
    """
    if layout != "aiter":
        mxfp6_layout_code(layout, k)
        rows_padded = _ceil(rows, MXFP6_TILE_SIZE)
        return rows_padded * k // 2, rows_padded * k // MXFP6_BLOCK_SIZE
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


# The pack layout a packer wrote, recorded on the blob as an extra, eager-only check. MXFP6 packs are raw
# uint8 byte buffers, not ``QuantizedTensor`` s, so the counterpart of #536's ``b_k_blocked`` kwarg is the
# explicit ``layout=`` argument of every MXFP6 impl op: it is in the tune key and AITER's ``can_handle``
# checks it. This attribute adds a check on top (``kernels/gemm/dispatch_fp6.py``, ``_pack_tags_ok``): a ``layout`` that does not
# match the packs is refused by name. It fails open: it is lost on a view, a slice, a clone or a copy, and
# never exists under torch.compile; a blob without it is judged by its size alone.
_PACK_LAYOUT_ATTR = "_mxfp6_pack_layout"


def tag_mxfp6_pack(layout: str, *blobs: torch.Tensor) -> None:
    """Record on each blob the pack layout (a key of ``MXFP6_LAYOUTS``) it is written in. A Python attribute of the
    tensor object: it follows the blob through the GEMM custom ops and ``save_for_backward`` in eager mode, and is not
    set while torch.compile traces (the checks then rely on the blob sizes alone)."""
    if torch.compiler.is_compiling():
        return
    for blob in blobs:
        setattr(blob, _PACK_LAYOUT_ATTR, layout)


def mxfp6_pack_layout(blob: torch.Tensor) -> Optional[str]:
    """The pack layout a packer recorded on ``blob``, or ``None`` for a blob with no record (one a caller built,
    or one that went through a compiled region): such a blob is judged by its size alone."""
    return getattr(blob, _PACK_LAYOUT_ATTR, None)
