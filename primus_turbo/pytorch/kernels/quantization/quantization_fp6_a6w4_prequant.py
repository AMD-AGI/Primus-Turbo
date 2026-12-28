###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shard packer and gather regroup for a pre-quantized A6W4 weight all-gather (FSDP2).

The A6W4 recipe (``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2)``) packs its weight ``W[N, K]`` twice per step on every rank after an
FSDP2 all-gather of the bf16 weight: the forward pack ``a6w4_quant.quant_w_a6w4(W)`` (MXFP4 codes ``r4`` in the shuffled layout of
``gemm_a6w4`` and their scales ``rs``) and the dgrad pack ``flydsl_quant_mxfp4_h16_col(W)`` (MXFP4 H16 codes ``[K, N/2]`` and scales
``[K, N/32]``). This module lets each rank pack only its shard ``W[N/world, K]`` and have the gathered bytes be exactly the full weight's packs
(plane format ``a6w4h16`` of :mod:`quantization_fp6_range`, whose weight tensor reads them):

* the forward planes: both packers store the row index outermost in blocks of 16 (codes) and 32 (scales) rows, so for a shard of whole 32-row
  blocks the shards' planes concatenated along dim 0 are the full planes, which is the order FSDP2 gathers them in: nothing to fix;
* the dgrad planes: a shard of whole 32-row blocks packs whole MX blocks, so its pack is a column slab ``[K, ns/2]`` / ``[K, ns/32]`` of the full
  ``[K, N/2]`` / ``[K, N/32]`` pack. Gathered rank-major they are ``[world, K, ns/2]``; the operand is ``[K, world, ns/2]``. A framework whose all-gather can
  concatenate a payload along dim 1 (FSDP2's ``AllGatherInput``) gets that K-major layout from the gather itself; otherwise
  :func:`mxfp6_a6w4_gather_regroup` writes it (two copies of the transposed leading dims).

Three payload formats, chosen by ``one_pass_copy_out`` and ``flat_payloads`` (:class:`A6W4ShardPacker`, :func:`mxfp6_a6w4_shard_unsupported`):

* ``one_pass_copy_out=False`` (the default): bf16 views of the bytes, which is what torch's default copy-out takes without a byte view of
  every output; a ``[K, x]`` bf16 view needs the row bytes even, so the dgrad scale rows (``ns / 32`` bytes) are even only for a shard of a
  multiple of 64 rows;
* ``one_pass_copy_out=True``: uint8 payloads with 2-D scale records of any row length, for a group whose copy-out is
  :class:`~primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_copy_out.A6W4CopyOut` (installed with ``install_a6w4_copy_out``):
  a shard holds whole 32-row MX blocks, so every Flux A6W4 weight splits over 32 ranks. With the dim-1 records on torch's default copy-out
  these payloads copy out slower than the bf16 ones, so do not build them without the installed function;
* ``flat_payloads=True``: four flat bf16 views of the bytes (the dgrad slabs flat, not 2-D), for a gather that cannot concatenate along dim 1
  (``col_layout="rank_major"`` of :meth:`MXFP6A6W4PrequantizedWeight.gather`: torch without ``AllGatherInput``). The row-bytes rule of the 2-D
  bf16 views is gone with the 2-D shape (each flat payload is an even number of bytes for a shard of whole 32-row blocks), so shards of 32
  rows are enough and torch's default copy-out takes them, with no installed function.

See ``tests/pytorch/ops/test_mxfp6_a6w4_fsdp2_gather.py`` and ``tests/pytorch/ops/test_mxfp6_a6w4_copy_out.py``.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP4_BLOCK_SIZE, float4_e2m1fn_x2
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_range import (
    mxfp6_range_unsupported,
)

__all__ = [
    "A6W4ShardPacker",
    "mxfp6_a6w4_gather_regroup",
    "mxfp6_a6w4_shard_unsupported",
    "quantize_a6w4_weight_shard",
]

#: rows of a shard: whole 32-row MX blocks (the packers' own rule)
SHARD_ROWS_MULTIPLE = MXFP4_BLOCK_SIZE
#: rows of a shard of bf16 payloads: also 64, so that the dgrad scale rows (ns / 32 bytes) are an even number of bytes (a bf16 view)
BF16_SHARD_ROWS_MULTIPLE = 2 * MXFP4_BLOCK_SIZE


def _shard_geometry_unsupported(n: int, k: int, world: int) -> Optional[str]:
    """What the packers, the gathered weight and the regroup need of a shard, whatever the payload format."""
    if world < 1:
        return f"world size must be positive, got {world}"
    reason = mxfp6_range_unsupported(n, k, "a6w4h16")
    if reason is not None:
        return reason
    if n % (world * SHARD_ROWS_MULTIPLE):
        return f"N={n} does not split into {world} shards of a multiple of {SHARD_ROWS_MULTIPLE} rows (whole MX blocks)"
    return None


def mxfp6_a6w4_shard_unsupported(
    n: int, k: int, world: int, *, one_pass_copy_out: bool = False, flat_payloads: bool = False
) -> Optional[str]:
    """Why an ``[n, k]`` weight cannot be pre-quantized in the A6W4 recipe over ``world`` FSDP2 shards, or ``None``: the packers' K rule and
    shards of whole 32-row MX blocks, and for the bf16 payloads (``one_pass_copy_out=False``) a multiple of 64 rows. With
    ``one_pass_copy_out=True`` (uint8 payloads, for a group that runs :class:`A6W4CopyOut`) or ``flat_payloads=True`` (flat bf16 payloads of a
    rank-major gather) 32 rows are enough. This is the one place a framework asks whether a weight takes the pre-quantized gather. Plain
    arithmetic."""
    reason = _shard_geometry_unsupported(n, k, world)
    if reason is not None or one_pass_copy_out or flat_payloads:
        return reason
    if n % (world * BF16_SHARD_ROWS_MULTIPLE):
        return (
            f"N={n} does not split into {world} shards of a multiple of {BF16_SHARD_ROWS_MULTIPLE} rows (whole 32-row MX blocks whose "
            "dgrad scale rows are an even number of bytes, as 2-D bf16 payloads need; a one-pass copy-out takes uint8 payloads and a rank-major "
            f"gather flat bf16 ones (flat_payloads), which need {SHARD_ROWS_MULTIPLE})"
        )
    return None


def _shard_checks(x: torch.Tensor, n: int, world: int) -> Tuple[int, int]:
    if x.ndim != 2:
        raise ValueError(f"an A6W4 weight shard must be 2D, got {x.ndim}D")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"an A6W4 weight shard must be bf16 or fp32 (a master shard), got {x.dtype}")
    ns, k = x.shape
    reason = _shard_geometry_unsupported(n, k, world)
    if reason is not None:
        raise ValueError(f"A6W4 pre-quantized gather: {reason}")
    if ns != n // world:
        raise ValueError(
            f"shard of an [{n}, {k}] weight over {world} ranks must have {n // world} rows, got {ns}"
        )
    return ns, k


@torch.library.custom_op(
    "primus_turbo::quantize_a6w4_weight_shard_impl", mutates_args=(), device_types="cuda"
)
def quantize_a6w4_weight_shard_impl(
    x: torch.Tensor, n: int, world: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack one rank's shard ``x[n / world, k]`` of an ``[n, k]`` weight with the two packers of the A6W4 recipe: the forward pack
    ``a6w4_quant.quant_w_a6w4`` and the dgrad pack ``flydsl_quant_mxfp4_h16_col`` (the calls ``quantize_a6w4h16_dual_out_impl`` makes, whose
    outputs it returns without the copies into plane views). ``x`` may be fp32 (a master shard): it is rounded to bf16 first, as FSDP2's bf16 gather casts it.

    Returns the four 1-D uint8 blobs ``(row_q, row_s, col_q, col_s)`` of ``ns * k / 2``, ``ns * k / 32``, ``k * ns / 2`` and ``k * ns / 32`` bytes: the
    shard's rows of the full pack's ``r4`` / ``rs`` planes, and the shard's column slab (``[k, ns/2]``, ``[k, ns/32]``) of the full dgrad pack."""
    ns, k = _shard_checks(x, n, world)
    if not is_gfx950_device(x.device):
        raise RuntimeError(f"the A6W4 packers are FlyDSL kernels of gfx950, got {x.device}")
    from primus_turbo.flydsl.quantization import a6w4_quant, mxfp4_h16_quant_kernel

    w = x.to(torch.bfloat16).contiguous()  # fp32 master shard: round to nearest, as the bf16 gather does
    wq, sb = a6w4_quant.quant_w_a6w4(w)
    col_q, col_s = mxfp4_h16_quant_kernel.flydsl_quant_mxfp4_h16_col(w, float4_e2m1fn_x2)
    return (
        wq.view(torch.uint8).reshape(-1),
        sb.view(torch.uint8).reshape(-1),
        col_q.view(torch.uint8).reshape(-1),
        col_s.view(torch.uint8).reshape(-1),
    )


@quantize_a6w4_weight_shard_impl.register_fake
def _quantize_a6w4_weight_shard_impl_fake(x: torch.Tensor, n: int, world: int):
    ns, k = _shard_checks(x, n, world)
    return (
        x.new_empty((ns * k // 2,), dtype=torch.uint8),
        x.new_empty((ns * k // 32,), dtype=torch.uint8),
        x.new_empty((k * ns // 2,), dtype=torch.uint8),
        x.new_empty((k * ns // 32,), dtype=torch.uint8),
    )


def quantize_a6w4_weight_shard(x: torch.Tensor, n: int, world: int):
    """Pack the shard ``x`` of an ``[n, k]`` weight for the A6W4 pre-quantized gather; see ``quantize_a6w4_weight_shard_impl``. Returns the four
    1-D uint8 blobs ``(row_q, row_s, col_q, col_s)``."""
    _shard_checks(x, n, world)
    return quantize_a6w4_weight_shard_impl(x, n, world)


class A6W4ShardPacker:
    """The shard packer of one ``[n, k]`` weight over ``world`` ranks, for a loop that packs the same shard every step: the weight's geometry, the
    device and the dtype are checked once here; a call is the packers' two launches and the payload views. Calling it on a tensor of another
    shape, dtype or device than it was made for raises.

    ``__call__(shard)`` returns the four all-gather payloads in the order ``MXFP6A6W4PrequantizedWeight.gather`` takes the gathered ones: ``row_q``
    and ``row_s`` 1-D (the forward planes, concatenated by the gather: dim 0), ``col_q`` and ``col_s`` 2-D (the dgrad slabs, so that a gather can
    concatenate them along dim 1 into the K-major ``[k, n / 2]`` and ``[k, n / 32]`` packs, as bytes). ``one_pass_copy_out=False``: bf16 views
    of the bytes (``col_q`` ``[k, ns/4]``, ``col_s`` ``[k, ns/64]``), for a shard of a multiple of 64 rows. ``one_pass_copy_out=True``: uint8
    (``col_q`` ``[k, ns/2]``, ``col_s`` ``[k, ns/32]``), for a shard of a multiple of 32 rows, only for a group whose copy-out is an installed
    :class:`A6W4CopyOut` (with dim-1 records on torch's default function uint8 payloads copy out slower than the bf16 ones).
    ``flat_payloads=True``: all four payloads flat bf16 views of the bytes, for a shard of a multiple of 32 rows and a rank-major gather
    (a framework whose all-gather cannot concatenate along dim 1: it stacks the slabs, which ``MXFP6A6W4PrequantizedWeight.gather(...,
    col_layout="rank_major")`` regroups); not with ``one_pass_copy_out``, whose uint8 records are for the K-major gather.
    :func:`mxfp6_a6w4_shard_unsupported` says which shards each format takes."""

    __slots__ = ("n", "k", "world", "ns", "one_pass_copy_out", "flat_payloads", "_shape", "_dtype", "_device")

    def __init__(
        self,
        n: int,
        k: int,
        world: int,
        dtype: torch.dtype,
        device,
        *,
        one_pass_copy_out: bool = False,
        flat_payloads: bool = False,
    ) -> None:
        if one_pass_copy_out and flat_payloads:
            raise ValueError(
                "A6W4 pre-quantized gather: one_pass_copy_out (uint8 dim-1 records) and flat_payloads (a rank-major gather) are exclusive"
            )
        reason = mxfp6_a6w4_shard_unsupported(
            n, k, world, one_pass_copy_out=one_pass_copy_out, flat_payloads=flat_payloads
        )
        if reason is not None:
            raise ValueError(f"A6W4 pre-quantized gather: {reason}")
        if dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"an A6W4 weight shard must be bf16 or fp32 (a master shard), got {dtype}")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device(
                "cuda", torch.cuda.current_device()
            )  # a tensor's own device always has an index
        if device.type != "cuda" or not is_gfx950_device(device):
            raise RuntimeError(f"the A6W4 packers are FlyDSL kernels of gfx950, got {device}")
        self.n, self.k, self.world, self.ns = n, k, world, n // world
        self.one_pass_copy_out, self.flat_payloads = one_pass_copy_out, flat_payloads
        self._shape = torch.Size((self.ns, k))
        self._dtype, self._device = dtype, device

    def _check(self, x: torch.Tensor) -> None:
        if x.dtype != self._dtype or x.shape != self._shape or x.device != self._device:
            raise ValueError(
                f"this packer is for {self._dtype} shards {tuple(self._shape)} on {self._device}, got {x.dtype} "
                f"{tuple(x.shape)} on {x.device}"
            )

    def __call__(self, x: torch.Tensor):
        self._check(x)
        row_q, row_s, col_q, col_s = quantize_a6w4_weight_shard_impl(x, self.n, self.world)
        k, ns = self.k, self.ns
        if self.one_pass_copy_out:
            return row_q, row_s, col_q.view(k, ns // 2), col_s.view(k, ns // 32)
        if self.flat_payloads:
            return tuple(t.view(torch.bfloat16) for t in (row_q, row_s, col_q, col_s))
        return (
            row_q.view(torch.bfloat16),
            row_s.view(torch.bfloat16),
            col_q.view(torch.bfloat16).view(k, ns // 4),
            col_s.view(torch.bfloat16).view(k, ns // 64),
        )


def mxfp6_a6w4_gather_regroup(
    g_col_q: torch.Tensor,
    g_col_s: torch.Tensor,
    out_col_q: torch.Tensor,
    out_col_s: torch.Tensor,
    n: int,
    k: int,
    world: int,
) -> None:
    """Write the full dgrad pack of an ``[n, k]`` weight (``out_col_q`` ``[k, n/2]``, ``out_col_s`` ``[k, n/32]``, bytes) from the dgrad slabs of its
    ``world`` shards gathered rank-major (``g_col_q`` ``[world, k, ns/2]``, ``g_col_s`` ``[world, k, ns/32]``, any dtype, read as bytes): rank ``r``'s slab
    is columns ``[r * ns/2, (r + 1) * ns/2)`` of the codes and ``[r * ns/32, (r + 1) * ns/32)`` of the scales. Two copies, pure data movement; the
    outputs are buffers of their own. What a gather that cannot concatenate along dim 1 needs, and the oracle of the K-major gather."""
    reason = _shard_geometry_unsupported(n, k, world)
    if reason is not None:
        raise ValueError(f"A6W4 pre-quantized gather: {reason}")
    ns = n // world
    for name, t, nbytes in (
        ("g_col_q", g_col_q, world * k * ns // 2),
        ("g_col_s", g_col_s, world * k * ns // 32),
        ("out_col_q", out_col_q, n * k // 2),
        ("out_col_s", out_col_s, n * k // 32),
    ):
        if t.numel() * t.element_size() != nbytes or not t.is_contiguous():
            raise ValueError(
                f"{name} must be a contiguous tensor of {nbytes} bytes for a [{n}, {k}] weight over {world} ranks, got {t.dtype} "
                f"{tuple(t.shape)}"
            )
    if out_col_q.dtype != torch.uint8 or out_col_s.dtype != torch.uint8:
        raise TypeError("the regroup outputs must be uint8")
    out_col_q.view(k, world, ns // 2).copy_(g_col_q.view(torch.uint8).view(world, k, ns // 2).transpose(0, 1))
    out_col_s.view(k, world, ns // 32).copy_(
        g_col_s.view(torch.uint8).view(world, k, ns // 32).transpose(0, 1)
    )
