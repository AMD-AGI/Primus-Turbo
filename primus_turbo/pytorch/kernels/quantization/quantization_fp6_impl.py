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

Each direction can instead be packed into the tilescale layout (``primus_turbo.pytorch.core.tilescale``) that
the tilescale GEMMs read, named per direction: ``"aiter"`` (the blob, the default), ``"ts_a"`` (tilescale, the
operand is the GEMM's A) or ``"ts_b"`` (tilescale, the GEMM's B). The codes and scales are the same either way;
only where the bytes go differs. A tilescale direction needs its contraction extent a multiple of 256. The
allocating packers (plain and fused prologue) take a layout per direction.

**Per-direction precision.** ``"fp4_a"`` / ``"fp4_b"`` pack a direction as MXFP4 (E2M1) instead, in the tilescale
layout of an A4W4 GEMM's A / B operand: codes row-major ``[rows, K/2]`` (rows padded to 256) and the scale slab of
that role, role B at the interleave ``tilescale.ts_b_ilv(K)``. That is the operand layout of the A4W4 GEMMs of
``gemm_fp6_impl(layout="fp4")``. So one read of a tensor gives MXFP6 rows for the forward and MXFP4 columns for a
backward GEMM (or MXFP4 both ways, a gradient for an A4W4 dgrad and wgrad). The MXFP4 quantization is AITER's
MXFP4 packer's -- the 32-point Hadamard along the contraction axis normalised *before* the butterfly, the rotated
values rounded to bf16, an RCEIL E8M0 scale (``ceil_pow2(amax / 6)``), round to nearest -- not the MXFP6 one with
fewer bits, so both operands of an A4W4 GEMM must come from these packers (or carry the same rotation).
"""

from enum import IntEnum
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
    "MXFP4_LAYOUTS",
    "MXFP6_LAYOUTS",
    "check_mxfp6_support",
    "mxfp6_pack_layout",
    "mxfp6_pack_sizes",
    "tag_mxfp6_pack",
    "mxfp6_data_region",
    "quantize_mxfp6_row",
    "quantize_mxfp6_col",
    "quantize_mxfp6_dual",
    "MXFP6Prologue",
    "mxfp6_col_sum_rows",
    "quantize_mxfp6_fused_dual",
]


class MXFP6Prologue(IntEnum):
    """Elementwise function the fused packer applies while staging its input.

    Values match ``enum class MXFP6Prologue`` in ``csrc/include/primus_turbo/quantization.h``.
    """

    IDENTITY = 0  # the input unchanged
    BIAS_GELU = 1  # gelu_tanh(input + bias)
    BIAS_GELU_BACKWARD = 2  # gelu_tanh'(input + bias) * aux, aux being the incoming gradient


# M rows summed into each row of the fused packer's column-sum partials (its M tile). Must
# match MXFP6_COL_SUM_TILE_M in quantization.h.
MXFP6_COL_SUM_TILE_M = 64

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


# Packed operand layouts by name, and the code the packer kernel takes for each. "fp4_*" directions are MXFP4.
MXFP6_LAYOUTS = {"aiter": 0, "ts_a": 1, "ts_b": 2, "fp4_a": 3, "fp4_b": 4}
MXFP4_LAYOUTS = ("fp4_a", "fp4_b")


def _layout_code(layout: str, k: int) -> int:
    if layout not in MXFP6_LAYOUTS:
        raise ValueError(f"MXFP6 pack layout must be one of {sorted(MXFP6_LAYOUTS)}, got {layout!r}")
    if layout != "aiter" and k % MXFP6_TILE_SIZE:
        raise ValueError(
            f"the tilescale layout needs the contraction extent a multiple of {MXFP6_TILE_SIZE}, got {k}"
        )
    return MXFP6_LAYOUTS[layout]


def mxfp6_pack_sizes(rows: int, k: int, layout: str = "aiter") -> Tuple[int, int]:
    """Byte sizes of the (operand, scale) blobs for a ``[rows, k]`` operand contracting ``k``.

    AITER's blob (``layout="aiter"``) includes the ``MXFP6_GUARD_K_TILES`` trailing tiles per row
    of tiles: never read by the GEMM, but it derives its row-tile stride from
    ``ceil(k / 128) + 2``. A tilescale pack ("ts_a" / "ts_b") has rows padded to 256 and no
    guard tiles; an MXFP4 one ("fp4_a" / "fp4_b") likewise, at half a byte per code. Pure
    integer arithmetic, so it also works on SymInts inside a fake kernel.
    """
    if layout != "aiter":
        _layout_code(layout, k)
        rows_padded = _ceil(rows, MXFP6_TILE_SIZE)
        code_bytes = rows_padded * k // 2 if layout in MXFP4_LAYOUTS else rows_padded * k * 3 // 4
        return code_bytes, rows_padded * k // MXFP6_BLOCK_SIZE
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


# The pack layout a packer wrote, recorded on the blob as an extra, eager-only check. MXFP6 packs are raw uint8 byte
# buffers, not ``QuantizedTensor`` s, so the counterpart of #536's ``b_k_blocked`` kwarg is the explicit ``layout=``
# argument of every MXFP6 impl op: it is in the tune key and every backend's ``can_handle`` checks it. This attribute
# adds a check on top (``gemm_fp6_impl._pack_tags_ok``) for what ``layout=`` and the blob sizes cannot tell apart (an A/B
# role swap when M == N, a ``layout`` string that does not match the packs). It fails open: it is lost on a view, a
# slice, a clone or a copy, and never exists under torch.compile; a blob without it is judged by its size as before.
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
def quantize_mxfp6_impl(
    x: torch.Tensor, axis: int, layout: str = "aiter"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting ``axis`` (1/-1: C, the row direction; 0/-2: R, the column one).

    Returns ``(packed, scale)`` 1-D uint8 blobs in ``layout``, sized by ``mxfp6_pack_sizes``.
    """
    is_row = _normalize_axis(axis) == 1
    _check_input(x)
    code = _layout_code(layout, x.shape[1] if is_row else x.shape[0])
    _require_supported(x.device)
    packed, scale = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6(x.contiguous(), axis, code)
    return packed, scale


@quantize_mxfp6_impl.register_fake
def _quantize_mxfp6_impl_fake(
    x: torch.Tensor, axis: int, layout: str = "aiter"
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    packed_bytes, scale_bytes = (
        mxfp6_pack_sizes(rows, cols, layout)
        if _normalize_axis(axis) == 1
        else mxfp6_pack_sizes(cols, rows, layout)
    )
    return (
        x.new_empty((packed_bytes,), dtype=torch.uint8),
        x.new_empty((scale_bytes,), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::quantize_mxfp6_dual_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_dual_impl(
    x: torch.Tensor,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``x[M, N]`` in both directions from one read.

    Returns ``(row_packed, row_scale, col_packed, col_scale)``: the row pair contracts N
    (sized ``mxfp6_pack_sizes(M, N, row_layout)``), the column pair contracts M
    (``mxfp6_pack_sizes(N, M, col_layout)``).
    """
    _check_input(x)
    row_code = _layout_code(row_layout, x.shape[1])
    col_code = _layout_code(col_layout, x.shape[0])
    _require_supported(x.device)
    row_p, row_s, col_p, col_s = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_dual(
        x.contiguous(), row_code, col_code
    )
    return row_p, row_s, col_p, col_s


@quantize_mxfp6_dual_impl.register_fake
def _quantize_mxfp6_dual_impl_fake(
    x: torch.Tensor,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    row_p, row_s = mxfp6_pack_sizes(rows, cols, row_layout)
    col_p, col_s = mxfp6_pack_sizes(cols, rows, col_layout)
    return tuple(x.new_empty((size,), dtype=torch.uint8) for size in (row_p, row_s, col_p, col_s))


def quantize_mxfp6_row(x: torch.Tensor, layout: str = "aiter") -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting C. Returns ``(packed, scale)``, tagged with ``layout`` (``tag_mxfp6_pack``)."""
    packs = quantize_mxfp6_impl(x, 1, layout)
    tag_mxfp6_pack(layout, *packs)
    return packs


def quantize_mxfp6_col(x: torch.Tensor, layout: str = "aiter") -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting R: ``quantize_mxfp6_row(x.T)`` without materialising ``x.T``."""
    packs = quantize_mxfp6_impl(x, 0, layout)
    tag_mxfp6_pack(layout, *packs)
    return packs


def quantize_mxfp6_dual(
    x: torch.Tensor, row_layout: str = "aiter", col_layout: str = "aiter"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``x`` in both directions at once: ``(row_packed, row_scale, col_packed, col_scale)``,
    each direction in its own layout (``MXFP6_LAYOUTS``), tagged with it (``tag_mxfp6_pack``)."""
    row_p, row_s, col_p, col_s = quantize_mxfp6_dual_impl(x, row_layout, col_layout)
    tag_mxfp6_pack(row_layout, row_p, row_s)
    tag_mxfp6_pack(col_layout, col_p, col_s)
    return row_p, row_s, col_p, col_s


def mxfp6_col_sum_rows(m: int) -> int:
    """Rows of the column-sum partials for an ``[m, n]`` input: one per 64-row tile of ``m``
    padded to whole 256-row tiles."""
    return _ceil(m, MXFP6_TILE_SIZE) // MXFP6_COL_SUM_TILE_M


def _check_fused_operands(
    x: torch.Tensor, aux: Optional[torch.Tensor], bias: Optional[torch.Tensor], prologue: int
) -> MXFP6Prologue:
    try:
        prologue = MXFP6Prologue(prologue)
    except ValueError:
        raise ValueError(
            f"unknown MXFP6 prologue {prologue}; expected one of {list(MXFP6Prologue)}"
        ) from None
    if (prologue == MXFP6Prologue.BIAS_GELU_BACKWARD) != (aux is not None):
        raise ValueError("aux (the incoming gradient) is required by BIAS_GELU_BACKWARD and unused otherwise")
    if prologue == MXFP6Prologue.IDENTITY and bias is not None:
        raise ValueError("the IDENTITY prologue takes no bias")
    for name, operand, shape in (("aux", aux, tuple(x.shape)), ("bias", bias, (x.shape[1],))):
        if operand is None:
            continue
        if operand.device != x.device:
            raise ValueError(f"MXFP6 fused pack: x is on {x.device} but {name} is on {operand.device}")
        if operand.dtype != x.dtype:
            raise TypeError(f"MXFP6 fused pack: {name} must have x's dtype {x.dtype}, got {operand.dtype}")
        if tuple(operand.shape) != shape:
            raise ValueError(f"MXFP6 fused pack: {name} must have shape {shape}, got {tuple(operand.shape)}")
    return prologue


@torch.library.custom_op("primus_turbo::quantize_mxfp6_fused_dual_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_fused_dual_impl(
    x: torch.Tensor,
    aux: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    prologue: int,
    want_col_sum: bool,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual pack of ``prologue(x, aux, bias)``; see :func:`quantize_mxfp6_fused_dual`."""
    _check_input(x)
    prologue = _check_fused_operands(x, aux, bias, prologue)
    row_code = _layout_code(row_layout, x.shape[1])
    col_code = _layout_code(col_layout, x.shape[0])
    _require_supported(x.device)
    blobs = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_fused_dual(
        x.contiguous(),
        None if aux is None else aux.contiguous(),
        None if bias is None else bias.contiguous(),
        int(prologue),
        want_col_sum,
        row_code,
        col_code,
    )
    return tuple(blobs)


@quantize_mxfp6_fused_dual_impl.register_fake
def _quantize_mxfp6_fused_dual_impl_fake(
    x: torch.Tensor,
    aux: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    prologue: int,
    want_col_sum: bool,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    row_p, row_s, col_p, col_s = _quantize_mxfp6_dual_impl_fake(x, row_layout, col_layout)
    col_sum_shape = (mxfp6_col_sum_rows(rows), cols) if want_col_sum else (0, 0)
    return row_p, row_s, col_p, col_s, x.new_empty(col_sum_shape, dtype=torch.float32)


def quantize_mxfp6_fused_dual(
    x: torch.Tensor,
    aux: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    prologue: MXFP6Prologue = MXFP6Prologue.IDENTITY,
    want_col_sum: bool = False,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual pack with an elementwise prologue applied while the input is staged.

    For an MLP, ``BIAS_GELU`` packs ``gelu_tanh(fc1_out + bias)`` for fc2's forward and wgrad
    without writing the activation to HBM, and ``BIAS_GELU_BACKWARD`` packs
    ``gelu_tanh'(fc1_out + bias) * grad`` (``aux`` = the gradient reaching the activation) for
    fc1's dgrad and wgrad. ``bias`` (``[N]``) is optional for both.

    The blobs are those of ``quantize_mxfp6_dual`` applied to the prologue's output rounded to
    ``x.dtype``, as a separate epilogue kernel would have stored it -- except that the kernel
    evaluates ``1 + tanh(u)`` as ``2 / (1 + exp(-2u))``, a different rounding of the
    activation than ATen's that changes a few packed codes per million by one step.

    ``want_col_sum`` also returns per-column sums of the prologue's output as
    ``[mxfp6_col_sum_rows(M), N]`` fp32 partials, to be finished with ``.sum(0)``: the bias
    gradient of the layer, whose source tensor the fusion keeps out of HBM. It is a different
    (fp32, tile-ordered) summation than an eager reduction. Otherwise the fifth output is empty.

    ``row_layout`` / ``col_layout``: each direction's layout (``MXFP6_LAYOUTS``), as for
    ``quantize_mxfp6_dual``; the column sums do not depend on them.

    Returns ``(row_packed, row_scale, col_packed, col_scale, col_sum)``; the four blobs are tagged with their layouts.
    """
    out = quantize_mxfp6_fused_dual_impl(x, aux, bias, int(prologue), want_col_sum, row_layout, col_layout)
    tag_mxfp6_pack(row_layout, out[0], out[1])
    tag_mxfp6_pack(col_layout, out[2], out[3])
    return out
