###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Range-closed pre-quantized planes of a flat weight bucket: the owner pack and the dgrad re-layout.

A flat data-parallel bucket (ZeRO-1: one contiguous buffer, each rank owning an equal slice) can all-gather its linear
weights as the byte planes their GEMMs read instead of as bf16, if every byte of a plane depends on one row range of one
weight and nothing else. Then each rank packs the rows it owns straight into its slice of each plane, the planes are
all-gathered, and the gathered bytes are the GEMM operands. This module is the Turbo half: the plane table of a format,
the owner pack into plane views, and the re-layout of the one operand that is not closed (the dgrad codes, until the
K256-outer GEMM reads them as they arrive).

Quantization is per 1x32 block along a row (forward direction) or along 32 consecutive rows (dgrad direction), so a
weight cut at multiples of 32 rows has the same blocks in every cut. The bytes' *positions* are what a cut must keep, and
at 256-row cuts they are, for every plane the forward GEMM reads (``tests/pytorch/ops/test_mxfp6_range_planes.py``):

* MXFP6 codes, role B ``ts_b``: C0 ``[R/16, K/128, 16, 64]`` and C1 ``[R/32, K/128, 32, 32]`` have the rows outermost,
  so rows ``[ra, rb)`` of each plane are the byte range ``ra * K / 2`` (C0) and ``ra * K / 4`` (C1) onward;
* the role-B scale slab of the forward direction: tiles of 256 rows outermost (``core.tilescale.ts_scale_byte``: the
  64-row groups of a tile interleave, so a cut at 128 rows is not closed, one at 256 is): byte range ``ra * K / 32``.

The dgrad direction contracts the weight's rows, so a range's pack has contraction ``R`` and is not the slice of the full
pack: a range's codes are ``[K, R/2]`` (a column slab of the full ``[K, N/2]``) and its scale slab has contraction ``R``.
Packed range by range at the byte offsets ``ra * K / 2`` and ``ra * K / 32`` they are still *closed* (no byte of a range
lands in another's bytes), and :func:`mxfp6_dgrad_relayout` writes the full pack from them: the dgrad half of the FSDP2
gather's fix-up, for any 256-multiple ranges. A weight packed in one range needs none.

Planes of a format (weight elements per byte of the plane; a plane of ``n`` weight elements is ``n / density``
bytes):

========= ====== ====== ====== ====== ====== ===========
format    c0     c1     r4     rs     cc     cs
========= ====== ====== ====== ====== ====== ===========
a6w6      2      4      -      32     2      32          1.3125 B/el
a6w4h16   -      -      2      32     2      32          1.0625 B/el
========= ====== ====== ====== ====== ====== ===========

``c0`` / ``c1``: the forward MXFP6 codes; ``r4``: the forward MXFP4 codes (``a6w4h16`` only); ``rs``: the forward scale
slab; ``cc`` / ``cs``: the dgrad codes and scale slab (range order, see above). ``a6w6`` is the MXFP6 forward format the C++
packer writes (the ``ts_b`` row layout and the ``fp4_b`` dgrad layout).

``a6w4h16`` is the weight of the A6W4 recipe (``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2)``,
``gemm_fp6_a6w4``): ``r4`` / ``rs`` are the two outputs of ``a6w4_quant.quant_w_a6w4`` (the MXFP4 weight and its scales on
the 16-point Hadamard, in the layout ``gemm_a6w4`` reads: both are laid out with groups of 16 rows (codes) and 32 rows
(scales) outermost, so a cut at a multiple of 32 rows is a byte range, as it is for ``a6w6``) and ``cc`` / ``cs`` those of
``flydsl_quant_mxfp4_h16_col`` (the dgrad operand, canonical ``[K, N/2]`` and ``[K, N/32]``: a range of ``R`` rows is a
column slab ``[K, R/2]`` / ``[K, R/32]`` of the full pack, so :func:`mxfp6_a6w4_dgrad_relayout` is a strided copy, with no
permutation of the scales). Every plane is the pack's bytes, which the A6W4 GEMMs read in place as views (``MXFP6A6W4
PrequantizedWeight``, ``gemm_fp6_a6w4_prequant_impl``). The owner pack writes them by running those two packers into
temporaries and copying (:func:`quantize_a6w4h16_dual_out_impl`). It needs ``K`` a multiple of 1024 (the packers' tile).
"""

from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP6_TILE_SIZE, float4_e2m1fn_x2
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    _layout_code,
    _require_supported,
)

__all__ = [
    "MXFP6PlaneFormat",
    "MXFP6RangePacker",
    "PLANE_FORMATS",
    "RANGE_ROWS",
    "mxfp6_a6w4_dgrad_relayout",
    "mxfp6_dgrad_relayout",
    "mxfp6_dgrad_relayout_reference",
    "mxfp6_range_plane_bytes",
    "mxfp6_range_plane_views",
    "mxfp6_range_unsupported",
    "quantize_a6w4h16_dual_out_impl",
    "quantize_mxfp6_dual_out",
]

#: the unit a cut must be a multiple of: the planes are closed under cuts at this many rows
RANGE_ROWS = MXFP6_TILE_SIZE
#: the K the ``a6w4h16`` owner pack takes (the A6W4 packers' K chunk; ``gemm_fp6_a6w4_impl.A6W4_K_ALIGN``)
A6W4H16_K_MULTIPLE = 1024
#: the ``row_layout`` of the plane formats written by the A6W4 packers
_A6W4_ROW_LAYOUT = "a6w4_w"


class MXFP6PlaneFormat(NamedTuple):
    """The planes of one pre-quantized weight format: the forward direction's layout, the dgrad direction's, and each
    plane's density in weight elements per byte (in forward-then-dgrad order)."""

    name: str
    row_layout: str  # forward direction: "ts_b" (MXFP6 codes in C0 / C1)
    col_layout: str  # dgrad direction: "fp4_b"
    density: Tuple[Tuple[str, int], ...]

    @property
    def planes(self) -> Tuple[str, ...]:
        return tuple(name for name, _ in self.density)

    @property
    def fwd_planes(self) -> Tuple[str, ...]:
        """The planes the forward GEMM reads."""
        return tuple(name for name in self.planes if name not in ("cc", "cs"))

    @property
    def dgrad_planes(self) -> Tuple[str, ...]:
        """The planes the dgrad GEMM reads (after :func:`mxfp6_dgrad_relayout`)."""
        return ("cc", "cs")

    def elements_per_byte(self, plane: str) -> int:
        return dict(self.density)[plane]

    @property
    def bytes_per_element(self) -> float:
        return sum(1.0 / d for _, d in self.density)


PLANE_FORMATS: Dict[str, MXFP6PlaneFormat] = {
    # MXFP6 forward (E2M3, H32), MXFP4 dgrad: 1.3125 B/el
    "a6w6": MXFP6PlaneFormat(
        "a6w6", "ts_b", "fp4_b", (("c0", 2), ("c1", 4), ("rs", 32), ("cc", 2), ("cs", 32))
    ),
    # the A6W4 recipe's weight (MXFP4 forward in gemm_a6w4's shuffled layout, MXFP4 dgrad col pack on the 16-point Hadamard),
    # 1.0625 B/el
    "a6w4h16": MXFP6PlaneFormat(
        "a6w4h16", _A6W4_ROW_LAYOUT, "h16_col", (("r4", 2), ("rs", 32), ("cc", 2), ("cs", 32))
    ),
}


def _format(fmt) -> MXFP6PlaneFormat:
    if isinstance(fmt, MXFP6PlaneFormat):
        return fmt
    if fmt not in PLANE_FORMATS:
        raise ValueError(f"pre-quantized plane format must be one of {sorted(PLANE_FORMATS)}, got {fmt!r}")
    return PLANE_FORMATS[fmt]


def mxfp6_range_unsupported(rows: int, k: int, fmt="a6w6") -> Optional[str]:
    """Why a ``[rows, k]`` row range cannot be packed into planes of ``fmt``, or ``None``. Plain arithmetic."""
    fmt = _format(fmt)
    if rows <= 0 or k <= 0 or rows % RANGE_ROWS or k % RANGE_ROWS:
        return f"rows and K must be positive multiples of {RANGE_ROWS}, got rows={rows} K={k}"
    if fmt.row_layout == _A6W4_ROW_LAYOUT and k % A6W4H16_K_MULTIPLE:
        return f"K must be a multiple of {A6W4H16_K_MULTIPLE} for the A6W4 packers (format {fmt.name!r}), got K={k}"
    return None


def mxfp6_range_plane_bytes(fmt, nel: int) -> Dict[str, int]:
    """Bytes of each plane of ``fmt`` for ``nel`` weight elements (a range, a shard or a bucket)."""
    fmt = _format(fmt)
    out = {}
    for name, density in fmt.density:
        if nel % density:
            raise ValueError(
                f"{nel} elements are not whole bytes of plane {name!r} ({density} elements per byte)"
            )
        out[name] = nel // density
    return out


def mxfp6_range_plane_views(
    planes: Mapping[str, torch.Tensor], fmt, element_offset: int, nel: int
) -> Dict[str, torch.Tensor]:
    """The slices of every plane that hold weight elements ``[element_offset, element_offset + nel)``: the plane views
    :func:`quantize_mxfp6_dual_out` writes a range into (``planes``: plane name -> the 1-D uint8 plane of the bucket)."""
    fmt = _format(fmt)
    views = {}
    for name, density in fmt.density:
        if element_offset % density or nel % density:
            raise ValueError(
                f"elements [{element_offset}, {element_offset + nel}) are not whole bytes of plane {name!r}"
            )
        views[name] = planes[name][element_offset // density : (element_offset + nel) // density]
    return views


# ---------------------------------------------------------------------------------------------------------------------
# owner pack: one dual pack of a row range into plane views
# ---------------------------------------------------------------------------------------------------------------------


def _check_plane(name: str, t: Optional[torch.Tensor], nbytes: int, device, align: int) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"plane {name!r} must be a tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"plane {name!r} must be on the input's device {device}, got {t.device}")
    if t.dtype != torch.uint8 or t.ndim != 1 or not t.is_contiguous() or t.numel() != nbytes:
        raise ValueError(
            f"plane {name!r} must be a contiguous 1-D uint8 tensor of {nbytes} bytes, got {t.dtype} "
            f"{tuple(t.shape)}{'' if t.is_contiguous() else ' non-contiguous'}"
        )
    if align > 1 and t.data_ptr() % align:
        raise ValueError(f"plane {name!r} must be {align}-byte aligned")


def _check_disjoint(**named: Optional[torch.Tensor]) -> None:
    """No two of the tensors share a byte (a pack writes some of them while it reads the others)."""
    spans = sorted(
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size(), name)
        for name, t in named.items()
        if t is not None and t.numel()
    )
    for (_, end_a, name_a), (start_b, _, name_b) in zip(spans, spans[1:]):
        if start_b < end_a:  # sorted by start: an overlap shows between neighbours
            raise ValueError(f"{name_a!r} and {name_b!r} overlap in memory")


def _check_range_operands(
    x, row_c0, row_c1, row_s, col_q, col_s, row_layout: str, col_layout: str
) -> Tuple[int, int]:
    if x.ndim != 2:
        raise ValueError(f"the rows of a range pack must be 2D, got {x.ndim}D")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"a range pack takes a bf16 or fp16 range, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("a range pack takes a contiguous range (a row slice of a contiguous weight)")
    rows, k = x.shape
    reason = mxfp6_range_unsupported(rows, k)
    if reason is not None:
        raise ValueError(f"MXFP6 range pack: {reason}")
    if (row_layout, col_layout) != ("ts_b", "fp4_b"):
        raise ValueError(
            f"a range pack writes row layout 'ts_b' (MXFP6) and column layout 'fp4_b', got "
            f"{row_layout!r} and {col_layout!r}"
        )
    dev, el = x.device, rows * k
    _check_plane("row_c0", row_c0, el // 2, dev, 16)
    _check_plane("row_c1", row_c1, el // 4, dev, 16)
    _check_plane("row_s", row_s, el // 32, dev, 1)
    _check_plane("col_q", col_q, el // 2, dev, 16)
    _check_plane("col_s", col_s, el // 32, dev, 1)
    _check_disjoint(x=x, row_c0=row_c0, row_c1=row_c1, row_s=row_s, col_q=col_q, col_s=col_s)
    return rows, k


@torch.library.custom_op(
    "primus_turbo::quantize_mxfp6_dual_out_impl",
    mutates_args=("row_c0", "row_c1", "row_s", "col_q", "col_s"),
    device_types="cuda",
)
def quantize_mxfp6_dual_out_impl(
    x: torch.Tensor,
    row_c0: torch.Tensor,
    row_c1: torch.Tensor,
    row_s: torch.Tensor,
    col_q: torch.Tensor,
    col_s: torch.Tensor,
    row_layout: str = "ts_b",
    col_layout: str = "fp4_b",
) -> None:
    """Dual pack of the row range ``x[R, K]`` of a weight into plane buffers of the caller's: the bytes of
    ``quantize_mxfp6_dual(x, row_layout, col_layout)``, the forward codes as separate planes (``row_c0``: ``R*K/2``
    bytes, ``row_c1``: ``R*K/4``; the MXFP6 layout ``'ts_b'``), then ``row_s`` (``R*K/32``), ``col_q`` (``R*K/2``) and ``col_s`` (``R*K/32``). ``R`` and ``K`` are multiples of 256:
    nothing is padded, so the bytes are exactly the range's, which at a 256-row cut are the bytes of the same rows in the
    full weight's pack for every forward plane (module docstring)."""
    rows, k = _check_range_operands(x, row_c0, row_c1, row_s, col_q, col_s, row_layout, col_layout)
    _require_supported(x.device)
    torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_dual_out(
        x, row_c0, row_c1, row_s, col_q, col_s, _layout_code(row_layout, k), _layout_code(col_layout, rows)
    )


@quantize_mxfp6_dual_out_impl.register_fake
def _quantize_mxfp6_dual_out_impl_fake(
    x, row_c0, row_c1, row_s, col_q, col_s, row_layout="ts_b", col_layout="fp4_b"
):
    return None


def _check_a6w4h16_operands(x, r4, rs, cc, cs) -> Tuple[int, int]:
    """The operand checks of the ``a6w4h16`` owner pack: a contiguous bf16 / fp16 ``[rows, k]`` range (``rows`` a multiple of
    256, ``k`` of 1024) and four disjoint uint8 planes of the range's byte counts; returns ``(rows, k)``."""
    if x.ndim != 2:
        raise ValueError(f"the rows of a range pack must be 2D, got {x.ndim}D")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"the a6w4h16 range pack takes a bf16 range (the A6W4 packers' input), got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("a range pack takes a contiguous range (a row slice of a contiguous weight)")
    rows, k = x.shape
    reason = mxfp6_range_unsupported(rows, k, "a6w4h16")
    if reason is not None:
        raise ValueError(f"A6W4 range pack: {reason}")
    dev, el = x.device, rows * k
    _check_plane("r4", r4, el // 2, dev, 16)
    _check_plane("rs", rs, el // 32, dev, 1)
    _check_plane("cc", cc, el // 2, dev, 16)
    _check_plane("cs", cs, el // 32, dev, 1)
    _check_disjoint(x=x, r4=r4, rs=rs, cc=cc, cs=cs)
    return rows, k


@torch.library.custom_op(
    "primus_turbo::quantize_a6w4h16_dual_out_impl",
    mutates_args=("r4", "rs", "cc", "cs"),
    device_types="cuda",
)
def quantize_a6w4h16_dual_out_impl(
    x: torch.Tensor, r4: torch.Tensor, rs: torch.Tensor, cc: torch.Tensor, cs: torch.Tensor
) -> None:
    """Pack the row range ``x[R, K]`` of a weight into the four ``a6w4h16`` planes of the caller's: ``r4`` (``R*K/2``
    bytes) and ``rs`` (``R*K/32``) are the two outputs of ``a6w4_quant.quant_w_a6w4(x)``, ``cc`` (``R*K/2``) and ``cs``
    (``R*K/32``) those of ``flydsl_quant_mxfp4_h16_col(x)``, as bytes: what the A6W4 forward and dgrad GEMMs read of the
    weight. The packers allocate their outputs, so this runs them into temporaries and copies (a first version: the
    bytes are the contract, not the copies). ``R`` is a multiple of 256, ``K`` of 1024: at a 256-row cut the forward planes
    are the byte ranges of the same rows of the full weight's pack and ``cc`` / ``cs`` the range's column slab of its
    dgrad pack (:func:`mxfp6_a6w4_dgrad_relayout`)."""
    _check_a6w4h16_operands(x, r4, rs, cc, cs)
    if not is_gfx950_device(x.device):
        raise RuntimeError(f"the A6W4 packers are FlyDSL kernels of gfx950, got {x.device}")
    from primus_turbo.flydsl.quantization import a6w4_quant, mxfp4_h16_quant_kernel

    wq, sb = a6w4_quant.quant_w_a6w4(x)
    r4.copy_(wq.view(-1))
    rs.copy_(sb.view(-1))
    col_q, col_s = mxfp4_h16_quant_kernel.flydsl_quant_mxfp4_h16_col(x, float4_e2m1fn_x2)
    cc.copy_(col_q.view(torch.uint8).view(-1))
    cs.copy_(col_s.view(torch.uint8).view(-1))


@quantize_a6w4h16_dual_out_impl.register_fake
def _quantize_a6w4h16_dual_out_impl_fake(x, r4, rs, cc, cs):
    return None


def quantize_mxfp6_dual_out(
    x: torch.Tensor,
    planes: Mapping[str, torch.Tensor],
    fmt="a6w6",
    stage: Optional[torch.Tensor] = None,
) -> None:
    """Pack the row range ``x[R, K]`` of a weight into ``planes`` (plane name -> its 1-D uint8 slice for this range, see
    :func:`mxfp6_range_plane_views`) in format ``fmt``: one launch for ``a6w6``; ``a6w4h16`` runs its two packers
    (forward rows, dgrad columns) into temporaries, then four copies into the plane views. ``x`` may be fp32 (a master shard): it is rounded to
    bf16 first, into ``stage`` (a bf16 tensor of ``x``'s shape; allocated when omitted: pass one, or use
    :class:`MXFP6RangePacker`, in a loop or under a CUDA graph), as the bf16 weight the gather
    would have carried. A range packed here equals, plane for plane, the same rows of the full weight's pack
    (forward planes, ``rs``) or the range's block of the dgrad pack (``cc`` / ``cs``: :func:`mxfp6_dgrad_relayout`)."""
    fmt = _format(fmt)
    if x.dtype == torch.float32:
        if stage is None:
            stage = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        elif stage.shape != x.shape or stage.dtype != torch.bfloat16 or stage.device != x.device:
            raise ValueError(f"stage must be a bf16 tensor of shape {tuple(x.shape)} on {x.device}")
        stage.copy_(x)
        x = stage
    missing = [p for p in fmt.planes if p not in planes]
    extra = [p for p in planes if p not in fmt.planes]
    if missing or extra:
        raise ValueError(
            f"planes of format {fmt.name!r} are {list(fmt.planes)}; missing {missing}, unexpected {extra}"
        )
    if fmt.row_layout == _A6W4_ROW_LAYOUT:
        quantize_a6w4h16_dual_out_impl(x, planes["r4"], planes["rs"], planes["cc"], planes["cs"])
        return
    quantize_mxfp6_dual_out_impl(
        x,
        planes["c0"],
        planes["c1"],
        planes["rs"],
        planes["cc"],
        planes["cs"],
        fmt.row_layout,
        fmt.col_layout,
    )


class MXFP6RangePacker:
    """The owner pack of one ``[rows, k]`` range shape in a format, for a loop that packs ranges of that shape every step:
    the shape, format and device are checked once here, a call is the staging cast (an fp32 master range only), one packer
    launch and the operand checks of the op. Raises for a range of another shape, dtype or device. One packer serves one
    stream (the fp32 staging buffer is the packer's own): use one per stream."""

    __slots__ = ("fmt", "rows", "k", "dtype", "device", "_stage")

    def __init__(self, rows: int, k: int, fmt, dtype: torch.dtype, device) -> None:
        self.fmt = _format(fmt)
        reason = mxfp6_range_unsupported(rows, k, self.fmt)
        if reason is not None:
            raise ValueError(f"MXFP6 range pack: {reason}")
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"a range pack takes a bf16, fp16 or fp32 range, got {dtype}")
        if self.fmt.row_layout == _A6W4_ROW_LAYOUT and dtype == torch.float16:
            raise TypeError(
                f"the A6W4 packers take bf16 (or an fp32 master, rounded to bf16 first), got {dtype}"
            )
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        _require_supported(device)
        self.rows, self.k, self.dtype, self.device = rows, k, dtype, device
        self._stage = (
            torch.empty((rows, k), dtype=torch.bfloat16, device=device) if dtype == torch.float32 else None
        )

    def __call__(self, x: torch.Tensor, planes: Mapping[str, torch.Tensor]) -> None:
        if x.dtype != self.dtype or tuple(x.shape) != (self.rows, self.k) or x.device != self.device:
            raise ValueError(
                f"this packer is for {self.dtype} ranges ({self.rows}, {self.k}) on {self.device}, got {x.dtype} "
                f"{tuple(x.shape)} on {x.device}"
            )
        quantize_mxfp6_dual_out(x, planes, self.fmt, self._stage)


# ---------------------------------------------------------------------------------------------------------------------
# dgrad re-layout
# ---------------------------------------------------------------------------------------------------------------------


def _check_relayout_operands(g_col_q, g_col_s, out_col_q, out_col_s, n: int, k: int, fmt="a6w6") -> None:
    reason = mxfp6_range_unsupported(n, k, fmt)
    if reason is not None:
        raise ValueError(f"MXFP6 dgrad re-layout: {reason}")
    want = {
        "g_col_q": (g_col_q, n * k // 2, 4),
        "g_col_s": (g_col_s, n * k // 32, 1),
        "out_col_q": (out_col_q, n * k // 2, 4),
        "out_col_s": (out_col_s, n * k // 32, 1),
    }
    devices = {t.device for t, _, _ in want.values()}
    if len(devices) != 1:
        raise ValueError(
            f"MXFP6 dgrad re-layout operands must share one device, got {sorted(map(str, devices))}"
        )
    for name, (t, nbytes, align) in want.items():
        if t.numel() * t.element_size() != nbytes or not t.is_contiguous():
            raise ValueError(
                f"{name} must be a contiguous tensor of {nbytes} bytes for a [{n}, {k}] weight, got {t.dtype} "
                f"{tuple(t.shape)}"
            )
        if t.data_ptr() % align:
            raise ValueError(f"{name} must be {align}-byte aligned")
    if out_col_q.dtype != torch.uint8 or out_col_s.dtype != torch.uint8:
        raise TypeError("the re-layout outputs must be uint8")
    try:
        _check_disjoint(g_col_q=g_col_q, g_col_s=g_col_s, out_col_q=out_col_q, out_col_s=out_col_s)
    except ValueError as e:
        raise ValueError(
            f"the re-layout is not in place: the outputs must be buffers of their own ({e})"
        ) from None


@torch.library.custom_op(
    "primus_turbo::mxfp6_dgrad_relayout_impl",
    mutates_args=("out_col_q", "out_col_s"),
    device_types="cuda",
)
def mxfp6_dgrad_relayout_impl(
    g_col_q: torch.Tensor,
    g_col_s: torch.Tensor,
    out_col_q: torch.Tensor,
    out_col_s: torch.Tensor,
    n: int,
    k: int,
    cuts: List[int],
) -> None:
    """Write the full dgrad pack (MXFP4 role-B codes ``[k, n/2]`` and scale slab, ``out_col_q`` / ``out_col_s``) of an
    ``[n, k]`` weight from the dgrad packs of its row ranges ``[cuts[i], cuts[i+1])``, each packed alone by
    :func:`quantize_mxfp6_dual_out` and gathered at the byte offsets ``cuts[i] * k / 2`` (``g_col_q``) and
    ``cuts[i] * k / 32`` (``g_col_s``). The bytes are those of ``quantize_mxfp6_dual(w, ..., 'fp4_b')`` on the whole
    weight. ``cuts``: ``0 = cuts[0] < ... < cuts[-1] = n``, each a multiple of 256."""
    from primus_turbo.triton.quantization.mxfp6_dgrad_relayout import (
        check_cuts,
        dgrad_chunk_table,
        dgrad_relayout_launch,
    )

    _check_relayout_operands(g_col_q, g_col_s, out_col_q, out_col_s, n, k)
    cuts = check_cuts(n, cuts)
    table = dgrad_chunk_table(n, k, cuts, g_col_q.device)
    dgrad_relayout_launch(g_col_q, g_col_s, out_col_q, out_col_s, table, n, k)


@mxfp6_dgrad_relayout_impl.register_fake
def _mxfp6_dgrad_relayout_impl_fake(g_col_q, g_col_s, out_col_q, out_col_s, n, k, cuts):
    return None


def mxfp6_dgrad_relayout(
    g_col_q: torch.Tensor,
    g_col_s: torch.Tensor,
    out_col_q: torch.Tensor,
    out_col_s: torch.Tensor,
    n: int,
    k: int,
    cuts: Sequence[int],
) -> None:
    """The full dgrad pack of an ``[n, k]`` weight from its range-gathered dgrad packs; see
    :func:`mxfp6_dgrad_relayout_impl`. A weight in one range (``cuts == [0, n]``) needs no call: its gathered dgrad
    planes are the full pack."""
    mxfp6_dgrad_relayout_impl(g_col_q, g_col_s, out_col_q, out_col_s, n, k, [int(c) for c in cuts])


def mxfp6_a6w4_dgrad_relayout(
    g_col_q: torch.Tensor,
    g_col_s: torch.Tensor,
    out_col_q: torch.Tensor,
    out_col_s: torch.Tensor,
    n: int,
    k: int,
    cuts: Sequence[int],
) -> None:
    """The full dgrad pack of an ``[n, k]`` weight in the ``a6w4h16`` format (``flydsl_quant_mxfp4_h16_col`` of the whole
    weight: codes ``[k, n/2]``, scales ``[k, n/32]``, row-major, as the stock MXFP4 GEMM reads them) from the dgrad planes of
    its row ranges ``[cuts[i], cuts[i+1])``, each packed alone by :func:`quantize_mxfp6_dual_out` and gathered at the byte
    offsets ``cuts[i] * k / 2`` (``g_col_q``) and ``cuts[i] * k / 32`` (``g_col_s``). A range's block is ``[k, R/2]`` codes
    and ``[k, R/32]`` scales, a column slab of the full pack, so each is one strided copy: no permutation, no kernel of its
    own. ``cuts``: ``0 = cuts[0] < ... < cuts[-1] = n``, each a multiple of 256. A weight in one range (``cuts == [0, n]``)
    needs no call: its gathered dgrad planes are the full pack. The outputs are buffers of their own (not the gathered
    planes)."""
    from primus_turbo.triton.quantization.mxfp6_dgrad_relayout import check_cuts

    _check_relayout_operands(g_col_q, g_col_s, out_col_q, out_col_s, n, k, "a6w4h16")
    cuts = check_cuts(n, cuts)
    gq, gs = g_col_q.view(torch.uint8).reshape(-1), g_col_s.view(torch.uint8).reshape(-1)
    full_q, full_s = out_col_q.view(k, n // 2), out_col_s.view(k, n // 32)
    for ra, rb in zip(cuts, cuts[1:]):
        r = rb - ra
        full_q[:, ra // 2 : rb // 2].copy_(gq[ra * k // 2 : rb * k // 2].view(k, r // 2))
        full_s[:, ra // 32 : rb // 32].copy_(gs[ra * k // 32 : rb * k // 32].view(k, r // 32))


def mxfp6_dgrad_relayout_reference(
    g_col_q: torch.Tensor, g_col_s: torch.Tensor, n: int, k: int, cuts: Sequence[int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch re-layout (any device): ``(col_q, col_s)`` uint8 of an ``[n, k]`` weight from the range-gathered dgrad
    packs, written with ``core.tilescale.ts_scale_byte``. The definition of the maps the Triton kernel implements; slow,
    used as the test oracle."""
    from primus_turbo.pytorch.core.tilescale import ts_b_ilv, ts_scale_byte
    from primus_turbo.triton.quantization.mxfp6_dgrad_relayout import check_cuts

    cuts = check_cuts(n, cuts)
    dev = g_col_q.device
    gq = g_col_q.view(torch.uint8).reshape(-1)
    gs = g_col_s.view(torch.uint8).reshape(-1)
    col_q = torch.empty((k, n // 2), dtype=torch.uint8, device=dev)
    col_s = torch.empty(n * k // 32, dtype=torch.uint8, device=dev)
    rows = torch.arange(k, device=dev).view(-1, 1)
    for ra, rb in zip(cuts, cuts[1:]):
        r = rb - ra
        block = gq[ra * k // 2 : rb * k // 2].reshape(k, r // 2)
        col_q[:, ra // 2 : rb // 2] = block
        blk = torch.arange(r // 32, device=dev).view(1, -1)
        src = ra * k // 32 + ts_scale_byte(rows, blk, is_b=True, K=r, ilv=ts_b_ilv(r))
        dst = ts_scale_byte(rows, ra // 32 + blk, is_b=True, K=n, ilv=ts_b_ilv(n))
        col_s[dst.reshape(-1)] = gs[src.reshape(-1)]
    return col_q.reshape(-1), col_s
