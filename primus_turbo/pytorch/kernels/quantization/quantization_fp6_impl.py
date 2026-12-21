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
from torch._subclasses.fake_tensor import is_fake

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
    "quantize_mxfp6_qk_norm_rope_bwd",
    "quantize_mxfp6_gate_mul",
    "MXFP6_PAIR_LAYOUTS",
    "mxfp6_pair_pack_error",
    "quantize_mxfp6_pair_dual",
    "mxfp6_joined_pack_error",
    "quantize_mxfp6_joined_dual",
]


class MXFP6Prologue(IntEnum):
    """Elementwise function the fused packer applies while staging its input.

    Values match ``enum class MXFP6Prologue`` in ``csrc/include/primus_turbo/quantization.h``.
    """

    IDENTITY = 0  # the input unchanged
    BIAS_GELU = 1  # gelu_tanh(input + bias)
    BIAS_GELU_BACKWARD = 2  # gelu_tanh'(input + bias) * aux, aux being the incoming gradient


# The kernel's MXFP6Prologue::QkNormRopeBackward (the QK-norm + RoPE backward of a QKV projection
# output). Not a member of MXFP6Prologue: it is not a prologue of the fused packer, whose operands are
# (aux, bias); its entry point is ``quantize_mxfp6_qk_norm_rope_bwd``.
MXFP6_QK_NORM_ROPE_BACKWARD = 3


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


def _tag_dual(out, row_layout: str, col_layout: str):
    """Tag the four blobs ``(row_packed, row_scale, col_packed, col_scale, ...)`` of a dual pack with their layouts."""
    tag_mxfp6_pack(row_layout, out[0], out[1])
    tag_mxfp6_pack(col_layout, out[2], out[3])
    return out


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


#: What the errors of the packers that read in place tell the caller to do: ``.contiguous()`` returns a contiguous tensor that
#: starts at an odd storage offset unchanged, so it does not align it.
_COPY_ADVICE = (
    "copy it with t.clone(memory_format=torch.contiguous_format) first: t.contiguous() returns a contiguous tensor "
    "unchanged, whatever its alignment"
)


def _base_16_aligned(t: torch.Tensor) -> bool:
    """Whether ``t``'s first element is on a 16-byte boundary. A fake tensor (a plain body that runs under a trace, as the
    composite ops' bodies do for a pre-quantized weight) has no readable address, and the packer that reads the real tensor later
    checks it again: its storage offset decides, a torch allocation being 512-byte aligned."""
    if is_fake(t):
        return t.storage_offset() * t.element_size() % 16 == 0
    return t.data_ptr() % 16 == 0


def _row_strided_ok(t: torch.Tensor) -> bool:
    """Whether the dual and fused packers can read ``t`` in place: a 2D view with unit column stride and a row stride
    that is at least its width, a multiple of 8 elements (the kernel reads 16-byte vectors) and below 2**24, based
    at a 16-byte boundary. A column slice of a wider contiguous matrix qualifies when the slice starts on a
    16-byte boundary; a contiguous tensor does when it is aligned."""
    return (
        t.ndim == 2
        and t.stride(1) == 1
        and t.stride(0) >= t.shape[1]
        and t.stride(0) % 8 == 0
        and t.stride(0) < (1 << 24)
        and _base_16_aligned(t)
    )


def _aligned_contiguous(t: torch.Tensor) -> torch.Tensor:
    """``t`` as a contiguous tensor whose base is 16-byte aligned, which the packers read 16-byte vectors from. ``t.contiguous()``
    returns an already contiguous tensor unchanged, also one that starts at an odd storage offset, so that case is copied here
    (:func:`_base_16_aligned` asks a fake tensor's storage offset, as it has no address)."""
    t = t.contiguous()
    return t if _base_16_aligned(t) else t.clone(memory_format=torch.contiguous_format)


def _packer_operand(t: torch.Tensor) -> torch.Tensor:
    """``t`` itself when the dual and fused packers read it in place (:func:`_row_strided_ok`), else an aligned contiguous copy
    (:func:`_aligned_contiguous`)."""
    return t if _row_strided_ok(t) else _aligned_contiguous(t)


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
    packed, scale = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6(_aligned_contiguous(x), axis, code)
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
        _packer_operand(x), row_code, col_code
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
    each direction in its own layout (``MXFP6_LAYOUTS``), tagged with it (``tag_mxfp6_pack``).

    ``x`` may be a row-strided view (a column slice of a wider matrix: unit column stride, row stride a multiple of
    8 elements, 16-byte aligned base): it is read in place, with no copy. Any other non-contiguous ``x`` is copied
    first, as before. The blobs are the same either way."""
    return _tag_dual(quantize_mxfp6_dual_impl(x, row_layout, col_layout), row_layout, col_layout)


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
        _packer_operand(x),
        None if aux is None else _packer_operand(aux),
        None if bias is None else _aligned_contiguous(bias),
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

    ``x`` and ``aux`` may be row-strided views, as for :func:`quantize_mxfp6_dual`: read in place, no copy.

    Returns ``(row_packed, row_scale, col_packed, col_scale, col_sum)``; the four blobs are tagged with their layouts.
    """
    out = quantize_mxfp6_fused_dual_impl(x, aux, bias, int(prologue), want_col_sum, row_layout, col_layout)
    return _tag_dual(out, row_layout, col_layout)


# ---------------------------------------------------------------------------
# QK-norm + RoPE backward prologue: the dgrad / wgrad pack of an attention's QKV projection when
# its output goes through a QK RMSNorm and a RoPE (interleaved or half-split) before the attention.
# ---------------------------------------------------------------------------

# The prologue's tile width is head_dim: the head dims it supports.
MXFP6_QK_NORM_ROPE_HEAD_DIMS = (128, 64)
# The kernel's MXFP6Prologue::QkNormRopeHalfBackward (half-split RoPE); reached through
# ``quantize_mxfp6_qk_norm_rope_bwd(rotary_interleaved=False)``.
MXFP6_QK_NORM_ROPE_HALF_BACKWARD = 6


def _check_qk_norm_rope_operands(x, dq, dk, dv, cos, sin, wq, wk, rstd_q, rstd_k) -> Tuple[int, int]:
    _check_input(x)
    m, n = x.shape
    if wq.ndim != 1 or wk.shape != wq.shape:
        raise ValueError("MXFP6 QK-norm + RoPE pack: wq and wk must be 1-D [head_dim]")
    d = wq.shape[0]
    if d not in MXFP6_QK_NORM_ROPE_HEAD_DIMS:
        raise ValueError(
            f"MXFP6 QK-norm + RoPE pack: head_dim must be one of {MXFP6_QK_NORM_ROPE_HEAD_DIMS}, got {d}"
        )
    # A block owns one (head, q / k / v) slice only if the launch has no padded column tile.
    if n % (3 * d) or n % MXFP6_TILE_SIZE:
        raise ValueError(
            f"MXFP6 QK-norm + RoPE pack: N = num_heads * 3 * head_dim must be a multiple of {MXFP6_TILE_SIZE} "
            f"(head_dim 128: an even head count; 64: a multiple of 4 heads), got N = {n}"
        )
    heads = n // (3 * d)
    for name, t, shape, dtype in (
        ("dq", dq, (m, heads * d), x.dtype),
        ("dk", dk, (m, heads * d), x.dtype),
        ("dv", dv, (m, heads * d), x.dtype),
        ("cos", cos, (m, d), x.dtype),
        ("sin", sin, (m, d), x.dtype),
        ("wq", wq, (d,), x.dtype),
        ("wk", wk, (d,), x.dtype),
        ("rstd_q", rstd_q, (m * heads,), torch.float32),
        ("rstd_k", rstd_k, (m * heads,), torch.float32),
    ):
        if t.device != x.device:
            raise ValueError(f"MXFP6 QK-norm + RoPE pack: {name} is on {t.device}, x on {x.device}")
        if t.dtype != dtype:
            raise TypeError(f"MXFP6 QK-norm + RoPE pack: {name} must be {dtype}, got {t.dtype}")
        if tuple(t.shape) != shape:
            raise ValueError(
                f"MXFP6 QK-norm + RoPE pack: {name} must have shape {shape}, got {tuple(t.shape)}"
            )
    return heads, d


@torch.library.custom_op(
    "primus_turbo::quantize_mxfp6_qk_norm_rope_bwd_impl", mutates_args=(), device_types="cuda"
)
def quantize_mxfp6_qk_norm_rope_bwd_impl(
    x: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    want_col_sum: bool,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
    rotary_interleaved: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """See :func:`quantize_mxfp6_qk_norm_rope_bwd`."""
    _check_qk_norm_rope_operands(x, dq, dk, dv, cos, sin, wq, wk, rstd_q, rstd_k)
    row_code = _layout_code(row_layout, x.shape[1])
    col_code = _layout_code(col_layout, x.shape[0])
    _require_supported(x.device)
    blobs = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_qk_norm_rope_bwd(
        *(_aligned_contiguous(t) for t in (x, dq, dk, dv, cos, sin, wq, wk, rstd_q, rstd_k)),
        want_col_sum,
        row_code,
        col_code,
        rotary_interleaved,
    )
    return tuple(blobs)


@quantize_mxfp6_qk_norm_rope_bwd_impl.register_fake
def _quantize_mxfp6_qk_norm_rope_bwd_impl_fake(
    x,
    dq,
    dk,
    dv,
    cos,
    sin,
    wq,
    wk,
    rstd_q,
    rstd_k,
    want_col_sum,
    row_layout="aiter",
    col_layout="aiter",
    rotary_interleaved=True,
):
    rows, cols = x.shape
    d = wq.shape[0]
    heads = cols // (3 * d)
    row_p, row_s, col_p, col_s = _quantize_mxfp6_dual_impl_fake(x, row_layout, col_layout)
    col_sum_shape = (mxfp6_col_sum_rows(rows), cols) if want_col_sum else (0, 0)
    dw_shape = (mxfp6_col_sum_rows(rows), heads, d)
    return (
        row_p,
        row_s,
        col_p,
        col_s,
        x.new_empty(col_sum_shape, dtype=torch.float32),
        x.new_empty(dw_shape, dtype=torch.float32),
        x.new_empty(dw_shape, dtype=torch.float32),
    )


def quantize_mxfp6_qk_norm_rope_bwd(
    x: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    want_col_sum: bool = False,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
    rotary_interleaved: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual pack of ``d(mixed_qkv)``, the gradient of a QKV projection output ``x`` that went
    through a QK RMSNorm and a RoPE, computed while the packer stages it -- the tensor itself never
    reaches HBM.

    ``x`` is the projection output ``[M, N]`` (``N = heads * 3 * head_dim``, each head's q, k, v
    adjacent: the ``[..., heads, 3 * head_dim]`` view a Megatron QKV splits), ``dq`` / ``dk`` /
    ``dv`` ``[M, heads * head_dim]`` the gradients of the rotated q, k and of v, ``cos`` / ``sin``
    ``[M, head_dim]`` the RoPE table per row, ``wq`` / ``wk`` ``[head_dim]`` the norm weights and
    ``rstd_q`` / ``rstd_k`` ``[M * heads]`` fp32 the norm's reciprocal RMS per (row, head). Per q / k
    head row, with ``dn`` the rotation's backward and ``u = x * rstd``::

        dx = rstd * (dn * w - u * mean(dn * w * u))        dw = sum over rows of dn * u

    and ``dv`` as it is for v.

    ``x`` must be the norm's input, including any bias added before the norm: the packer forms
    ``u = x * rstd`` from the ``x`` it is given and reads no bias. ``dit_qk_norm_rope(..., bias=b)``
    adds the QKV bias inside the op, so the ``rstd_q`` / ``rstd_k`` it returns (``return_rstd=True``)
    belong to ``qkv + b``, not to ``qkv``: pass ``qkv + b`` (added in the dtype of ``qkv``) as ``x``.
    With ``round_normed=True`` (the op's default) the op rounds ``qkv + b`` to ``qkv``'s dtype before
    the norm, so that ``x`` is its norm input exactly. With ``round_normed=False`` the op normalises
    the unrounded fp32 sum, and ``u`` formed from the rounded ``x`` differs from the op's by at most
    that one rounding of ``x``. ``rotary_interleaved`` (Megatron's name): the rotation pairs ``2i,
    2i + 1`` (True) or ``i, i + head_dim / 2`` (False, the half-split ``rotate_half`` RoPE). head_dim
    128 with N a multiple of 256 (an even head count), or 64 with N a multiple of 768 (a multiple of 4
    heads): N must leave the packer no padded column tile. The kernel forms these terms with fused
    multiply-adds, and sums the mean and ``dw`` in a fixed order (the result does not depend on the
    run).

    Returns ``(row_packed, row_scale, col_packed, col_scale, col_sum, dw_q, dw_k)``: the blobs in the
    given layouts (``MXFP6_LAYOUTS``, as for ``quantize_mxfp6_dual``, and tagged with them), the column-sum partials of
    ``d(mixed_qkv)`` (the QKV bias gradient, as for ``quantize_mxfp6_fused_dual``; empty unless
    ``want_col_sum``) and the two norm weights' gradient partials ``[mxfp6_col_sum_rows(M), heads,
    head_dim]`` fp32, to be summed over the first two axes.
    """
    out = quantize_mxfp6_qk_norm_rope_bwd_impl(
        x,
        dq,
        dk,
        dv,
        cos,
        sin,
        wq,
        wk,
        rstd_q,
        rstd_k,
        want_col_sum,
        row_layout,
        col_layout,
        rotary_interleaved,
    )
    return _tag_dual(out, row_layout, col_layout)


# ---------------------------------------------------------------------------
# Gate prologue: the dgrad / wgrad pack of the projections under a gated residual
# (out = x + gate * h): their gradient is gate * dy, formed while the packer stages dy.
# ---------------------------------------------------------------------------

# The kernel's MXFP6Prologue::GateMul. Not a member of MXFP6Prologue for the reason given for
# MXFP6_QK_NORM_ROPE_BACKWARD; its entry point is ``quantize_mxfp6_gate_mul``.
MXFP6_GATE_MUL = 4
# The kernel's MXFP6Prologue::GateMulRows: the gate prologue for any B and bshd rows (a gate row by a
# multiply-high division); ``quantize_mxfp6_gate_mul`` takes it where GATE_MUL does not serve the gate.
MXFP6_GATE_MUL_ROWS = 5
# Row orders of the gate prologue's input: sbhd (m = s * B + b, gate row m % B) or bshd (m = b * S + s,
# gate row m // S).
MXFP6_GATE_ROWS = ("sbhd", "bshd")


def _check_gate_mul_operands(x: torch.Tensor, gate: torch.Tensor, rows: str = "sbhd") -> None:
    _check_input(x)
    if rows not in MXFP6_GATE_ROWS:
        raise ValueError(f"MXFP6 gate pack: rows must be one of {MXFP6_GATE_ROWS}, got {rows!r}")
    if gate.device != x.device:
        raise ValueError(f"MXFP6 gate pack: gate is on {gate.device}, x on {x.device}")
    if gate.dtype != x.dtype:
        raise TypeError(f"MXFP6 gate pack: gate must be {x.dtype}, got {gate.dtype}")
    if gate.ndim != 2 or gate.shape[1] != x.shape[1]:
        raise ValueError(f"MXFP6 gate pack: gate must be [B, {x.shape[1]}], got {tuple(gate.shape)}")
    b = gate.shape[0]
    if b <= 0:
        raise ValueError("MXFP6 gate pack: the gate must have at least one row")
    if x.shape[0] % b:
        raise ValueError(f"MXFP6 gate pack: x's rows ({rows}) must be a multiple of B={b}, got {x.shape[0]}")
    # A non-contiguous gate is copied (aligned); a contiguous one is read in place with 16-byte loads.
    if gate.is_contiguous() and gate.data_ptr() % 16:
        raise ValueError(f"MXFP6 gate pack: gate must be 16-byte aligned ({_COPY_ADVICE})")


@torch.library.custom_op("primus_turbo::quantize_mxfp6_gate_mul_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_gate_mul_impl(
    x: torch.Tensor,
    gate: torch.Tensor,
    want_col_sum: bool,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
    rows: str = "sbhd",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """See :func:`quantize_mxfp6_gate_mul`."""
    _check_gate_mul_operands(x, gate, rows)
    row_code = _layout_code(row_layout, x.shape[1])
    col_code = _layout_code(col_layout, x.shape[0])
    _require_supported(x.device)
    blobs = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_gate_mul(
        _aligned_contiguous(x), gate.contiguous(), want_col_sum, row_code, col_code, rows == "bshd"
    )
    return tuple(blobs)


@quantize_mxfp6_gate_mul_impl.register_fake
def _quantize_mxfp6_gate_mul_impl_fake(
    x, gate, want_col_sum, row_layout="aiter", col_layout="aiter", rows="sbhd"
):
    rows, cols = x.shape
    row_p, row_s, col_p, col_s = _quantize_mxfp6_dual_impl_fake(x, row_layout, col_layout)
    col_sum_shape = (mxfp6_col_sum_rows(rows), cols) if want_col_sum else (0, 0)
    return row_p, row_s, col_p, col_s, x.new_empty(col_sum_shape, dtype=torch.float32)


def quantize_mxfp6_gate_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    want_col_sum: bool = False,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
    rows: str = "sbhd",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual pack of ``x * gate[batch(m)]``, the product formed while the packer stages ``x`` -- it
    never reaches HBM.

    ``x`` is ``[M, N]`` -- typically the gradient ``dy`` reaching a gated residual
    ``out = residual + gate * h`` -- and ``gate`` ``[B, N]`` (any B dividing M; any strides, it is made
    contiguous). ``rows`` is the order of x's rows: ``"sbhd"`` (``m = s * B + b``, gate row ``m % B``)
    or ``"bshd"`` (``m = b * S + s`` with ``S = M / B``, gate row ``m // S``). Each element is
    ``x * gate`` in fp32 rounded once to ``x.dtype``, which is what ``gate * dy`` stores as a tensor op.
    sbhd rows with B a power of two take the gate row from m's low bits; any other gate takes it with a
    multiply-high division (exact for every row index); the product is the same.

    Returns ``(row_packed, row_scale, col_packed, col_scale, col_sum)``: the blobs in the given layouts
    (``MXFP6_LAYOUTS``, as for ``quantize_mxfp6_dual``) and the column-sum partials of the product (a
    bias gradient on the gated side, as for ``quantize_mxfp6_fused_dual``; empty unless
    ``want_col_sum``).
    """
    out = quantize_mxfp6_gate_mul_impl(x, gate, want_col_sum, row_layout, col_layout, rows)
    return _tag_dual(out, row_layout, col_layout)


def _check_joined_operands(
    x0: torch.Tensor,
    x1: torch.Tensor,
    aux1: Optional[torch.Tensor],
    bias1: Optional[torch.Tensor],
    prologue1: int,
    row_layout: str,
    col_layout: str,
) -> MXFP6Prologue:
    """The validation of :func:`quantize_mxfp6_joined_dual`, before any device work. Returns the prologue."""
    for t in (x0, x1):
        _check_input(t)
    if x0.device != x1.device or x0.dtype != x1.dtype or x0.shape[0] != x1.shape[0]:
        raise ValueError(
            "MXFP6 joined pack: both legs need the same device, dtype and row count, got "
            f"{tuple(x0.shape)} {x0.dtype} on {x0.device} and {tuple(x1.shape)} {x1.dtype} on {x1.device}"
        )
    prologue = _check_fused_operands(x1, aux1, bias1, prologue1)
    why = mxfp6_joined_pack_error(x0.shape[0], x0.shape[1], x1.shape[1], row_layout, col_layout)
    if why:
        raise ValueError(why)
    for name, t in (("x0", x0), ("x1", x1), ("aux1", aux1)):
        if t is not None and not _row_strided_ok(t):
            raise ValueError(
                f"MXFP6 joined pack: {name} must be a row-strided 2D view (unit column stride, row stride a multiple "
                f"of 8 elements, 16-byte aligned base), got shape {tuple(t.shape)} strides {tuple(t.stride())} "
                f"data_ptr % 16 = {t.data_ptr() % 16} ({_COPY_ADVICE})"
            )
    return prologue


@torch.library.custom_op(
    "primus_turbo::quantize_mxfp6_joined_dual_impl", mutates_args=(), device_types="cuda"
)
def quantize_mxfp6_joined_dual_impl(
    x0: torch.Tensor,
    x1: torch.Tensor,
    aux1: Optional[torch.Tensor],
    bias1: Optional[torch.Tensor],
    prologue1: int,
    want_col_sum1: bool,
    row_layout: str = "ts_a",
    col_layout: str = "ts_b",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The dual pack of ``[x0 | prologue1(x1, aux1, bias1)]``; see :func:`quantize_mxfp6_joined_dual`."""
    prologue = _check_joined_operands(x0, x1, aux1, bias1, prologue1, row_layout, col_layout)
    _require_supported(x0.device)
    k = x0.shape[1] + x1.shape[1]
    blobs = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_joined_dual(
        x0,
        x1,
        aux1,
        None if bias1 is None else _aligned_contiguous(bias1),
        int(prologue),
        want_col_sum1,
        _layout_code(row_layout, k),
        _layout_code(col_layout, x0.shape[0]),
    )
    return tuple(blobs)


@quantize_mxfp6_joined_dual_impl.register_fake
def _quantize_mxfp6_joined_dual_impl_fake(
    x0: torch.Tensor,
    x1: torch.Tensor,
    aux1: Optional[torch.Tensor],
    bias1: Optional[torch.Tensor],
    prologue1: int,
    want_col_sum1: bool,
    row_layout: str = "ts_a",
    col_layout: str = "ts_b",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x0.shape[0]
    k = x0.shape[1] + x1.shape[1]
    row_p, row_s = mxfp6_pack_sizes(m, k, row_layout)
    col_p, col_s = mxfp6_pack_sizes(k, m, col_layout)
    blobs = tuple(x0.new_empty((size,), dtype=torch.uint8) for size in (row_p, row_s, col_p, col_s))
    col_sum_shape = (mxfp6_col_sum_rows(m), x1.shape[1]) if want_col_sum1 else (0, 0)
    return (*blobs, x0.new_empty(col_sum_shape, dtype=torch.float32))


def mxfp6_joined_pack_error(m: int, w0: int, w1: int, row_layout: str, col_layout: str) -> str:
    """Why the joined dual pack of ``[m, w0] | [m, w1]`` is unsupported, or ``""``. Tilescale layouts only (the
    layouts of every GEMM that reads a joined operand); the legs must start and end on 256-wide tiles."""
    for name, layout in (("row", row_layout), ("col", col_layout)):
        if layout not in MXFP6_LAYOUTS:
            return f"MXFP6 pack layout must be one of {sorted(MXFP6_LAYOUTS)}, got {layout!r}"
        if layout == "aiter":
            return f"MXFP6 joined pack: the {name} direction needs a tilescale layout, got 'aiter'"
    if w0 % MXFP6_TILE_SIZE or w1 % MXFP6_TILE_SIZE or m % MXFP6_TILE_SIZE:
        return (
            f"MXFP6 joined pack: both leg widths and the row count must be multiples of {MXFP6_TILE_SIZE}, got "
            f"widths {w0} and {w1}, {m} rows"
        )
    if m >= 1 << 24 or w0 + w1 >= 1 << 24:
        return "MXFP6 joined pack: dimensions must be below 2**24"
    return ""


def quantize_mxfp6_joined_dual(
    x0: torch.Tensor,
    x1: torch.Tensor,
    aux1: Optional[torch.Tensor] = None,
    bias1: Optional[torch.Tensor] = None,
    prologue1: MXFP6Prologue = MXFP6Prologue.IDENTITY,
    want_col_sum1: bool = False,
    row_layout: str = "ts_a",
    col_layout: str = "ts_b",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The dual pack of the joined operand ``[x0 | prologue1(x1, aux1, bias1)]`` (columns joined), written by two
    launches into one set of blobs: ``(row_packed, row_scale, col_packed, col_scale, col_sum)``.

    The four blobs are byte for byte those of :func:`quantize_mxfp6_dual` (``quantize_mxfp6_fused_dual`` for the
    prologue) applied to the contiguous matrix ``[x0 | act]``, where ``act`` is ``x1``'s prologue output rounded to
    its dtype: the joined contraction extent ``w0 + w1`` of the row pack and the joined rows of the column pack are
    what one K = ``w0 + w1`` GEMM reads, so no concatenated activation, no per-leg pack and no copy exist. Both
    inputs and ``aux1`` may be row-strided views (column slices of wider matrices) and are read in place;
    ``bias1`` is ``[w1]``. ``col_sum`` is the column-sum partials of ``x1``'s leg as for
    :func:`quantize_mxfp6_fused_dual` (empty unless ``want_col_sum1``): a bias gradient.

    The first leg takes the identity prologue; ``prologue1`` is any of :class:`MXFP6Prologue` (``BIAS_GELU`` for a
    forward joined ``[o | gelu(y + b)]``, ``BIAS_GELU_BACKWARD`` for a backward joined ``[d_qkv | dgelu(...)]``).
    Tilescale layouts only (``"ts_a"`` / ``"ts_b"`` / ``"fp4_a"`` / ``"fp4_b"``); both widths and the row count
    multiples of 256. gfx950 only.
    """
    out = quantize_mxfp6_joined_dual_impl(
        x0, x1, aux1, bias1, int(prologue1), want_col_sum1, row_layout, col_layout
    )
    tag_mxfp6_pack(row_layout, out[0], out[1])
    tag_mxfp6_pack(col_layout, out[2], out[3])
    return out


# The layout pair the pair packer writes: MXFP6 rows for a tilescale GEMM's A operand and MXFP4 columns for a tilescale
# A4W4 GEMM's B operand (the forward of an MXFP6 linear and the wgrad of its MXFP4 backward).
MXFP6_PAIR_LAYOUTS = ("ts_a", "fp4_b")


def mxfp6_pair_pack_error(m: int, w0: int, w1: int, joined: bool = False) -> Optional[str]:
    """Why :func:`quantize_mxfp6_pair_dual` cannot pack ``[m, w0]`` next to ``[m, w1]``, or ``None``: the packer's shape
    contract (M and both widths multiples of 256, M / 256 even and at least 4, each row pack below 2 GiB; with
    ``joined`` the one ``[m, w0 + w1]`` row pack below 2 GiB) and FlyDSL, which runs it, being installed. Pure integer
    arithmetic, so it is also a check for a caller that has not allocated anything."""
    try:
        from primus_turbo.flydsl.quantization.mxfp6_pair_dual import pair_dual_supported
    except ImportError as exc:
        return f"the pair packer is a FlyDSL kernel and FlyDSL is not importable ({exc})"
    ok, why = pair_dual_supported(m, w0, w1, joined)
    return None if ok else why


def _check_pair_operands(
    x: torch.Tensor,
    y: torch.Tensor,
    bias: Optional[torch.Tensor],
    row_layout: str,
    col_layout: str,
    joined: bool = False,
) -> None:
    if (row_layout, col_layout) != MXFP6_PAIR_LAYOUTS:
        raise ValueError(
            f"the MXFP6 pair pack writes row layout {MXFP6_PAIR_LAYOUTS[0]!r} and column layout "
            f"{MXFP6_PAIR_LAYOUTS[1]!r}, got {row_layout!r} and {col_layout!r}"
        )
    for name, t in (("x", x), ("y", y)):
        _check_input(t)
        if t.dtype != torch.bfloat16:
            raise TypeError(f"the MXFP6 pair pack takes bf16 operands, got {name}={t.dtype}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"the MXFP6 pair pack packs two activations of the same rows: x is {tuple(x.shape)}, y is {tuple(y.shape)}"
        )
    if y.device != x.device:
        raise ValueError(f"MXFP6 pair pack: x is on {x.device} but y is on {y.device}")
    if bias is not None:
        if bias.device != x.device or bias.dtype != y.dtype:
            raise ValueError(
                f"MXFP6 pair pack: bias must be {y.dtype} on {x.device}, got {bias.dtype} on {bias.device}"
            )
        if tuple(bias.shape) != (y.shape[1],):
            raise ValueError(
                f"MXFP6 pair pack: bias must have shape {(y.shape[1],)}, got {tuple(bias.shape)}"
            )
    m, w0, w1 = x.shape[0], x.shape[1], y.shape[1]
    problem = mxfp6_pair_pack_error(m, w0, w1, joined=True) if joined else mxfp6_pair_pack_error(m, w0, w1)
    if problem is not None:
        raise ValueError(f"MXFP6 pair pack: {problem}")
    if joined:
        # a joined pack reads its inputs in place (no copy): refuse a layout the kernel cannot read
        from primus_turbo.flydsl.quantization.mxfp6_pair_dual import input_stride_error

        for name, t in (("x", x), ("y", y)):
            why = input_stride_error(t.shape[1], t.stride(0), t.stride(1))
            if why:
                raise ValueError(f"MXFP6 joined pair pack: {name} {why} ({_COPY_ADVICE})")


def _pair_blob_sizes(m: int, w: int, row_layout: str, col_layout: str) -> Tuple[int, int, int, int]:
    """Byte sizes of ``(row codes, row scales, col codes, col scales)`` of an ``[m, w]`` activation."""
    row_p, row_s = mxfp6_pack_sizes(m, w, row_layout)
    col_p, col_s = mxfp6_pack_sizes(w, m, col_layout)
    return row_p, row_s, col_p, col_s


@torch.library.custom_op("primus_turbo::quantize_mxfp6_pair_dual_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_pair_dual_impl(
    x: torch.Tensor,
    y: torch.Tensor,
    bias: Optional[torch.Tensor],
    row_layout: str = "ts_a",
    col_layout: str = "fp4_b",
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Both dual packs of a single block's two activations in one launch; see :func:`quantize_mxfp6_pair_dual`."""
    _check_pair_operands(x, y, bias, row_layout, col_layout)
    _require_supported(x.device)
    from primus_turbo.flydsl.quantization.mxfp6_pair_dual import quant_mxfp6_pair_dual

    m, w0 = x.shape
    w1 = y.shape[1]
    x, y = _aligned_contiguous(x), _aligned_contiguous(y)
    bias = None if bias is None else _aligned_contiguous(bias)
    for name, t in (("x", x), ("y", y), ("bias", bias)):
        if t is not None and t.data_ptr() % 16:
            raise ValueError(f"MXFP6 pair pack: {name} must be 16-byte aligned")
    with torch.cuda.device(x.device):
        outs0 = tuple(
            torch.empty((n,), dtype=torch.uint8, device=x.device)
            for n in _pair_blob_sizes(m, w0, row_layout, col_layout)
        )
        outs1 = tuple(
            torch.empty((n,), dtype=torch.uint8, device=x.device)
            for n in _pair_blob_sizes(m, w1, row_layout, col_layout)
        )
        quant_mxfp6_pair_dual(x, y, bias, outs0, outs1)
    return (*outs0, *outs1)


@quantize_mxfp6_pair_dual_impl.register_fake
def _quantize_mxfp6_pair_dual_impl_fake(
    x: torch.Tensor,
    y: torch.Tensor,
    bias: Optional[torch.Tensor],
    row_layout: str = "ts_a",
    col_layout: str = "fp4_b",
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    m, w0 = x.shape
    w1 = y.shape[1]
    sizes = (
        *_pair_blob_sizes(m, w0, row_layout, col_layout),
        *_pair_blob_sizes(m, w1, row_layout, col_layout),
    )
    return tuple(x.new_empty((n,), dtype=torch.uint8) for n in sizes)


@torch.library.custom_op(
    "primus_turbo::quantize_mxfp6_pair_dual_joined_impl", mutates_args=(), device_types="cuda"
)
def quantize_mxfp6_pair_dual_joined_impl(
    x: torch.Tensor,
    y: torch.Tensor,
    bias: Optional[torch.Tensor],
    row_layout: str = "ts_a",
    col_layout: str = "fp4_b",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The dual pack of ``[x | gelu_tanh(y + bias)]`` from one launch, the two activations read in place; see
    :func:`quantize_mxfp6_pair_dual` with ``joined=True``."""
    _check_pair_operands(x, y, bias, row_layout, col_layout, joined=True)
    _require_supported(x.device)
    from primus_turbo.flydsl.quantization.mxfp6_pair_dual import quant_mxfp6_pair_dual

    m, w0 = x.shape
    w1 = y.shape[1]
    bias = None if bias is None else _aligned_contiguous(bias)
    for name, t in (("x", x), ("y", y), ("bias", bias)):
        if t is not None and t.data_ptr() % 16:
            raise ValueError(f"MXFP6 pair pack: {name} must be 16-byte aligned ({_COPY_ADVICE})")
    with torch.cuda.device(x.device):
        outs = tuple(
            torch.empty((n,), dtype=torch.uint8, device=x.device)
            for n in _pair_blob_sizes(m, w0 + w1, row_layout, col_layout)
        )
        quant_mxfp6_pair_dual(x, y, bias, outs, joined=True)
    return outs


@quantize_mxfp6_pair_dual_joined_impl.register_fake
def _quantize_mxfp6_pair_dual_joined_impl_fake(
    x: torch.Tensor,
    y: torch.Tensor,
    bias: Optional[torch.Tensor],
    row_layout: str = "ts_a",
    col_layout: str = "fp4_b",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, w0 = x.shape
    w1 = y.shape[1]
    return tuple(
        x.new_empty((n,), dtype=torch.uint8) for n in _pair_blob_sizes(m, w0 + w1, row_layout, col_layout)
    )


def quantize_mxfp6_pair_dual(
    x: torch.Tensor,
    y: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    row_layout: str = "ts_a",
    col_layout: str = "fp4_b",
    *,
    joined: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Dual packs of two activations of one block's rows, ``x [M, W0]`` as it is and ``gelu_tanh(y [M, W1] + bias)``,
    from one launch that reads each once.

    Returns ``(x_row, x_row_s, x_col, x_col_s, y_row, y_row_s, y_col, y_col_s)``: the bytes of
    ``quantize_mxfp6_dual(x, row_layout, col_layout)`` followed by those of
    ``quantize_mxfp6_fused_dual(y, None, bias, MXFP6Prologue.BIAS_GELU, False, row_layout, col_layout)[:4]``, the
    two packers it replaces (the same arithmetic, including the packer's GELU, which is not ATen's; byte for byte except
    the row-pack code bytes of a group that holds several infinities, whose NaN sign depends on the instruction that adds
    them; the scales and the column pack are equal); the eight blobs are tagged with their layouts. For a Flux single block these are the attention output
    and the MLP's pre-activation. FlyDSL kernel, gfx950 only; the layouts must be ``("ts_a", "fp4_b")``
    (``MXFP6_PAIR_LAYOUTS``): MXFP6 rows for the forward GEMM, MXFP4 columns for the backward's wgrad. ``bias`` is
    ``[W1]`` or ``None``; M and both widths must be multiples of 256 with M / 256 even and at least 4, bf16 only.

    ``joined=True`` packs the one operand ``[x | gelu_tanh(y + bias)]`` instead (``[M, W0 + W1]``, the first leg's
    columns first), from the same launch, and returns its four blobs ``(row, row_s, col, col_s)``: the bytes of
    ``quantize_mxfp6_dual`` of that matrix in ``(row_layout, col_layout)`` (byte for byte except the row-pack code
    bytes of a group that holds several infinities, as above), its second leg being the activation the
    packer's ``BIAS_GELU`` prologue computes (as above, not ATen's), tagged with their layouts; the row pack contracts
    ``W0 + W1`` (the K of ONE tilescale forward GEMM over both legs) and the column pack has ``W0 + W1`` rows (the
    wgrad's operand). ``x`` and ``y`` are read in
    place, so either may be a column slice of a wider matrix: columns adjacent, rows 16-byte aligned (a row stride that
    is a multiple of 8 elements); a layout the kernel cannot read is refused, never copied."""
    if joined:
        out = quantize_mxfp6_pair_dual_joined_impl(x, y, bias, row_layout, col_layout)
        tag_mxfp6_pack(row_layout, out[0], out[1])
        tag_mxfp6_pack(col_layout, out[2], out[3])
        return out
    out = quantize_mxfp6_pair_dual_impl(x, y, bias, row_layout, col_layout)
    for leg in (out[:4], out[4:]):
        tag_mxfp6_pack(row_layout, leg[0], leg[1])
        tag_mxfp6_pack(col_layout, leg[2], leg[3])
    return out
