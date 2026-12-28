###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shard packer and amax helper for a pre-quantized all-gather (FSDP2) of the tensorwise FP8 forward with an MXFP4 H16 backward.

The recipe of ``gemm_fp8`` with ``Float8QuantConfig(granularity=TENSORWISE, dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)``
(``quantization_fp8_h16_impl``) packs its weight ``W[N, K]`` twice per step on every rank after an FSDP2 all-gather of the bf16
weight: the FP8 row pack the forward GEMM reads and the MXFP4 column pack on the 16-point Hadamard (``[K, N/2]`` codes and
``[K, N/32]`` E8M0 scales) the data gradient reads. This module lets each rank pack only its shard ``W[N/world, K]`` and have the
gathered bytes be exactly the full weight's packs::

    scale     = 448 / max(amax, 1e-12)             one scale for the whole weight: ``amax`` is the weight's GLOBAL abs-max
    fp8       [ns, K]    e4m3 bytes = cast(w, scale)           the shard's rows of the full FP8 pack
    col_q     [K, ns/2]  MXFP4 H16 codes of the shard           a column slab of the full ``[K, N/2]`` pack
    col_s     [K, ns/32] E8M0 scales of the shard               a column slab of the full ``[K, N/32]`` pack
    scale_inv = 1 / scale                         0-d float32: the dequantization scale of the forward GEMM

A shard of whole 32-row MX blocks packs whole blocks, so its column pack is a column slab of the full pack. FSDP2 gathers the FP8
rows by concatenation (dim 0) and can concatenate each slab along dim 1 (``AllGatherInput(dim=1)``), which is the K-major layout
the backward GEMM reads (:class:`~primus_turbo.pytorch.kernels.gemm.gemm_fp8_h16_prequant_impl.FP8H16PrequantizedWeight`). The
payloads are uint8, which FSDP2 copies out of the gathered buffer with torch's own all-gather output function, for scale rows of ``ns / 32``
bytes of any length: nothing is installed on the group.

A torch without ``AllGatherInput`` cannot concatenate along dim 1: ``FP8H16ShardPacker(..., col_layout="rank_major")`` returns the three payloads as flat
bf16 views of their bytes instead, which any FSDP2 gathers (the 64-row rule of the A6W4 bf16 payloads does not apply: the bytes of each payload are
even for every shard of whole 32-row MX blocks). The gathered column planes are then stacked ``[world, K, ns/2]`` and ``[world, K, ns/32]``, and
:func:`fp8_h16_col_regroup` writes the K-major planes from them (two copies of pure data movement, so the bytes are the K-major gather's, bit for
bit); the gathered weight calls it where the data gradient reads the planes.

The global amax is the abs-max of the weight rounded to bf16, which is what the gather quantizes (rounding is monotonic, so
``bf16(max|w|) = max|bf16(w)|``): :func:`fp8_weight_amax` computes it for many weights with one fused norm and one all-reduce. It
is computed once per optimizer step, after the step and before the next forward, never inside a pre-all-gather hook.

Two packing paths write the shard: the fused dual packer (``fp8_dual_eligible``: ``ns`` a multiple of 128) and the tensorwise cast
plus the column packer (every other shard, e.g. ``ns = 96`` at 32 ranks). Both find the scale from the global amax as a tensor division
(``448 / max(amax, 1e-12)``); the GPU tests compare the gathered shards of both with the pack of the unsharded weight.

The kernels load when the op first runs: importing this module loads no FlyDSL kernel, and no environment variable selects one.
"""

from typing import Optional, Sequence, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    float4_e2m1fn_x2,
    float8_e4m3,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_impl import (
    FP8_H16_COL_ALIGN,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
    quantize_fp8_tensorwise_pad_impl,
)

__all__ = [
    "COL_LAYOUTS",
    "FP8H16ShardPacker",
    "fp8_h16_col_regroup",
    "fp8_h16_shard_unsupported",
    "fp8_weight_amax",
    "quantize_fp8_h16_weight_shard",
]

#: how the gathered column planes arrive: concatenated along dim 1 by the gather (``"k_major"``, FSDP2's ``AllGatherInput(dim=1)``) or stacked by
#: rank (``"rank_major"``, a gather of flat payloads)
COL_LAYOUTS = ("k_major", "rank_major")

#: ``N`` and ``K`` of the weight must be multiples of this (the packers' and the backward GEMMs' tiles)
WEIGHT_ALIGN = FP8_H16_COL_ALIGN
#: rows of a shard: whole 32-row MX blocks, so that its column pack is a slab of the full pack
SHARD_ROWS_MULTIPLE = MXFP4_BLOCK_SIZE


def fp8_h16_shard_unsupported(n: int, k: int, world: int) -> Optional[str]:
    """Why an ``[n, k]`` weight cannot be pre-quantized for the tensorwise FP8 forward with an MXFP4 H16 backward over ``world`` FSDP2 shards, or
    ``None``: ``n`` and ``k`` multiples of 256, ``n`` split evenly, and a shard of whole 32-row MX blocks. This is the one place a framework asks whether a weight takes the pre-quantized
    gather. Plain arithmetic."""
    if world < 1:
        return f"world size must be positive, got {world}"
    if n <= 0 or k <= 0 or n % WEIGHT_ALIGN or k % WEIGHT_ALIGN:
        return f"N and K must be positive multiples of {WEIGHT_ALIGN} (the packers' and the backward GEMMs' tiles), got N={n} K={k}"
    if n % world:
        return f"N={n} does not split into {world} equal shards"
    if (n // world) % SHARD_ROWS_MULTIPLE:
        return (
            f"N={n} does not split into {world} shards of a multiple of {SHARD_ROWS_MULTIPLE} rows (whole MX blocks, so that the "
            "shard's column pack is a slab of the full pack)"
        )
    return None


def _regroup_error(g_col_q, g_col_s, n: int, k: int, world: int) -> Optional[str]:
    """Why ``fp8_h16_col_regroup`` cannot take these operands, or ``None`` (shapes, dtypes and strides only: fake tensors have no pointers)."""
    reason = fp8_h16_shard_unsupported(n, k, world)
    if reason is not None:
        return reason
    ns = n // world
    for name, t, nbytes in (
        ("g_col_q", g_col_q, world * k * ns // 2),
        ("g_col_s", g_col_s, world * k * ns // 32),
    ):
        if t.numel() * t.element_size() != nbytes or not t.is_contiguous() or t.dim() != 1:
            return (
                f"{name} must be a flat contiguous tensor of {nbytes} bytes (the {world} ranks' [{k}, ...] slabs gathered rank-major) for a "
                f"[{n}, {k}] weight, got {t.dtype} {tuple(t.shape)}"
            )
    if g_col_q.device != g_col_s.device:
        return "the column planes must share one device"
    return None


def _regroup_impl(g_col_q: torch.Tensor, g_col_s: torch.Tensor, n: int, k: int, world: int):
    ns = n // world
    out_q = g_col_q.new_empty((k, n // 2), dtype=torch.uint8)
    out_s = g_col_s.new_empty((k, n // 32), dtype=torch.uint8)
    src_q, src_s = g_col_q.view(torch.uint8), g_col_s.view(torch.uint8)
    word = torch.int64.itemsize
    if src_q.data_ptr() % word == 0 and out_q.data_ptr() % word == 0 and (ns // 2) % word == 0:
        # a code slab row is ns/2 bytes, a multiple of 16: whole 8-byte words, an eighth of the copy's elements
        out_q.view(torch.int64).view(k, world, ns // 2 // word).copy_(
            src_q.view(torch.int64).view(world, k, ns // 2 // word).transpose(0, 1)
        )
    else:
        out_q.view(k, world, ns // 2).copy_(src_q.view(world, k, ns // 2).transpose(0, 1))
    # a scale slab row is ns/32 bytes (3 for ns = 96): bytes
    out_s.view(k, world, ns // 32).copy_(src_s.view(world, k, ns // 32).transpose(0, 1))
    return out_q, out_s


@torch.library.custom_op("primus_turbo::fp8_h16_col_regroup", mutates_args=())
def fp8_h16_col_regroup(
    g_col_q: torch.Tensor, g_col_s: torch.Tensor, n: int, k: int, world: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The K-major column planes of an ``[n, k]`` weight from its ranks' column slabs gathered rank-major (``FP8H16ShardPacker(...,
    col_layout="rank_major")``): ``g_col_q`` (``world * k * ns/2`` bytes, ``[world, k, ns/2]``) and ``g_col_s`` (``world * k * ns/32`` bytes,
    ``[world, k, ns/32]``), flat, contiguous, any dtype (read as bytes). Returns new uint8 tensors ``col_q [k, n/2]`` and ``col_s [k, n/32]``: rank
    ``r``'s slab is columns ``[r * ns/2, (r + 1) * ns/2)`` of the codes and ``[r * ns/32, (r + 1) * ns/32)`` of the scales, which is the concatenation
    along dim 1 that ``AllGatherInput(dim=1)`` makes. Pure data movement (the code plane in 8-byte words when its buffers are aligned for them)."""
    err = _regroup_error(g_col_q, g_col_s, n, k, world)
    if err is not None:
        raise ValueError(f"FP8 pre-quantized gather, rank-major regroup: {err}")
    return _regroup_impl(g_col_q, g_col_s, n, k, world)


@fp8_h16_col_regroup.register_fake
def _fp8_h16_col_regroup_fake(g_col_q: torch.Tensor, g_col_s: torch.Tensor, n: int, k: int, world: int):
    err = _regroup_error(g_col_q, g_col_s, n, k, world)
    if err is not None:
        raise ValueError(f"FP8 pre-quantized gather, rank-major regroup: {err}")
    return (
        g_col_q.new_empty((k, n // 2), dtype=torch.uint8),
        g_col_s.new_empty((k, n // 32), dtype=torch.uint8),
    )


def _check_amax(amax: Optional[torch.Tensor], like: torch.Tensor) -> None:
    if amax is None:
        raise ValueError(
            "the FP8 shard packer needs the weight's global amax (fp8_weight_amax(...), refreshed after every optimizer step and before "
            "the forward); it is not measured here, because a pre-all-gather hook cannot run the reduction"
        )
    if (
        not isinstance(amax, torch.Tensor)
        or amax.dtype != torch.float32
        or amax.numel() != 1
        or amax.device != like.device
        or not amax.is_contiguous()
    ):
        raise ValueError(
            "amax must be a one-element contiguous float32 tensor on the shard's device (a slice amax[i:i + 1] of the fp8_weight_amax "
            f"vector), got {getattr(amax, 'dtype', type(amax))} shape={tuple(getattr(amax, 'shape', ()))} "
            f"device={getattr(amax, 'device', None)}"
        )


def _shard_checks(x: torch.Tensor, amax: Optional[torch.Tensor]) -> Tuple[int, int]:
    if x.ndim != 2:
        raise ValueError(f"an FP8 weight shard must be 2D, got {x.ndim}D")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"an FP8 weight shard must be bf16 or fp32 (a master shard), got {x.dtype}")
    ns, k = x.shape
    if ns <= 0 or ns % SHARD_ROWS_MULTIPLE or k <= 0 or k % WEIGHT_ALIGN:
        raise ValueError(
            f"an FP8 weight shard must be [rows, K] with rows a multiple of {SHARD_ROWS_MULTIPLE} (whole MX blocks) and K of "
            f"{WEIGHT_ALIGN}, got {tuple(x.shape)}"
        )
    _check_amax(amax, x)
    return ns, k


@torch.library.custom_op(
    "primus_turbo::quantize_fp8_h16_weight_shard_impl", mutates_args=(), device_types="cuda"
)
def quantize_fp8_h16_weight_shard_impl(
    x: torch.Tensor, amax: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack one rank's shard ``x[ns, k]`` of a weight whose global abs-max (of its bf16 rounding) is ``amax`` (one float32 element) for the
    pre-quantized FP8 gather (module docstring). ``x`` may be fp32 (a master shard): it is rounded to bf16 first, as FSDP2's bf16 gather casts it.

    Returns ``(fp8 [ns, k], col_q [k, ns/2], col_s [k, ns/32], scale_inv)``: the uint8 bytes of the shard's E4M3 rows, of its MXFP4 H16 column
    codes and of their E8M0 scales, and the 0-d float32 ``scale_inv = 1 / scale`` of ``scale = 448 / max(amax, 1e-12)``. A shard whose rows are a
    multiple of 128 takes the fused dual packer, any other the tensorwise cast and the column packer; they write the same bytes."""
    ns, k = _shard_checks(x, amax)
    if not is_gfx950_device(x.device):
        raise RuntimeError(f"the FP8 + MXFP4 H16 packers are FlyDSL kernels of gfx950, got {x.device}")
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    w = x.to(torch.bfloat16).contiguous()  # fp32 master shard: round to nearest, as the bf16 gather does
    fp4, fp8 = float4_e2m1fn_x2, float8_e4m3
    if h16.fp8_dual_eligible(ns, k):
        # the tensorwise cast's arithmetic: a tensor division, not `448.0 / t`, which is reciprocal-then-multiply and differs by an ulp
        scale = torch.full_like(amax, torch.finfo(fp8).max) / amax.clamp(min=1e-12)
        q, col_q, col_s, _ = h16.flydsl_quant_fp8_mxfp4_dual(w, fp4, fp8, scale)
        scale_inv = (1.0 / scale).reshape(())
    else:
        # the cast reads the amax as its one partial (it is already the reduced value) and finds the scale itself
        q, scale_inv = quantize_fp8_tensorwise_pad_impl(w, fp8, k_align=1, amax_partials=amax)
        col_q, col_s = h16.flydsl_quant_mxfp4_h16_col(w, fp4)
    return q.view(torch.uint8), col_q.view(torch.uint8), col_s.view(torch.uint8), scale_inv


@quantize_fp8_h16_weight_shard_impl.register_fake
def _quantize_fp8_h16_weight_shard_impl_fake(x: torch.Tensor, amax: torch.Tensor):
    ns, k = _shard_checks(x, amax)
    return (
        x.new_empty((ns, k), dtype=torch.uint8),
        x.new_empty((k, ns // 2), dtype=torch.uint8),
        x.new_empty((k, ns // 32), dtype=torch.uint8),
        x.new_empty((), dtype=torch.float32),
    )


def quantize_fp8_h16_weight_shard(x: torch.Tensor, amax: torch.Tensor):
    """Pack the shard ``x`` for the pre-quantized FP8 gather; see ``quantize_fp8_h16_weight_shard_impl``. Returns ``(fp8, col_q, col_s, scale_inv)``."""
    _shard_checks(x, amax)
    return quantize_fp8_h16_weight_shard_impl(x, amax)


class FP8H16ShardPacker:
    """The shard packer of one ``[n, k]`` weight over ``world`` ranks, for a loop that packs the same shard every step: the weight's geometry, the
    device and the dtype are checked once here; a call is the packers' launches and nothing else. Calling it on a tensor of another shape, dtype or
    device than it was made for raises.

    ``__call__(shard, amax)`` returns ``(fp8, col_q, col_s, scale_inv)``: the FP8 rows flat, ``ns * k`` bytes (a plain payload, concatenated by
    the gather), the two column payloads 2-D, ``[k, ns/2]`` and ``[k, ns/32]``, so that a gather can concatenate them along dim 1 into the
    K-major ``[k, n/2]`` and ``[k, n/32]`` packs (``AllGatherInput(dim=1)``), all uint8, and the 0-d float32 ``scale_inv`` (not gathered: the
    weight's scale is the same on every rank, ``FP8H16PrequantizedWeight.gather`` takes it as it is). ``col_layout="rank_major"`` (a torch without
    ``AllGatherInput``): the three payloads are flat bf16 views of the same bytes (every shard this packer takes has an even byte count in each), which a
    plain all-gather stacks by rank and ``FP8H16PrequantizedWeight.gather(..., col_layout="rank_major")`` regroups. ``amax`` is this weight's global abs-max, a one-element slice of
    :func:`fp8_weight_amax`; a call without one raises. :func:`fp8_h16_shard_unsupported` says which shards the packer takes."""

    __slots__ = ("n", "k", "world", "ns", "col_layout", "_shape", "_dtype", "_device")

    def __init__(
        self, n: int, k: int, world: int, dtype: torch.dtype, device, *, col_layout: str = "k_major"
    ) -> None:
        if col_layout not in COL_LAYOUTS:
            raise ValueError(f"col_layout must be one of {COL_LAYOUTS}, got {col_layout!r}")
        reason = fp8_h16_shard_unsupported(n, k, world)
        if reason is not None:
            raise ValueError(f"FP8 pre-quantized gather: {reason}")
        if dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"an FP8 weight shard must be bf16 or fp32 (a master shard), got {dtype}")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device(
                "cuda", torch.cuda.current_device()
            )  # a tensor's own device always has an index
        if device.type != "cuda" or not is_gfx950_device(device):
            raise RuntimeError(f"the FP8 + MXFP4 H16 packers are FlyDSL kernels of gfx950, got {device}")
        self.n, self.k, self.world, self.ns = n, k, world, n // world
        self.col_layout = col_layout
        self._shape = torch.Size((self.ns, k))
        self._dtype, self._device = dtype, device

    def _check(self, x: torch.Tensor) -> None:
        if x.dtype != self._dtype or x.shape != self._shape or x.device != self._device:
            raise ValueError(
                f"this packer is for {self._dtype} shards {tuple(self._shape)} on {self._device}, got {x.dtype} "
                f"{tuple(x.shape)} on {x.device}"
            )

    def __call__(self, x: torch.Tensor, amax: Optional[torch.Tensor] = None):
        self._check(x)
        _check_amax(amax, x)
        fp8, col_q, col_s, scale_inv = quantize_fp8_h16_weight_shard_impl(x, amax)
        if self.col_layout == "rank_major":
            return tuple(t.view(-1).view(torch.bfloat16) for t in (fp8, col_q, col_s)) + (scale_inv,)
        return fp8.view(-1), col_q, col_s, scale_inv


def fp8_weight_amax(shards: Sequence[torch.Tensor], group=None) -> torch.Tensor:
    """The global abs-max of every weight, one float32 element each, as the pre-quantized gather needs it: ``[len(shards)]``.

    ``shards`` are the ranks' local shards (fp32 masters or bf16), one per weight, on one device. One fused ``inf``-norm over the list, rounded to
    bf16 (``max|bf16(w)| = bf16(max|w|)``: rounding is monotonic, so this is the abs-max of what the gather quantizes) and widened, then one
    ``all_reduce(MAX)`` on ``group`` (the FSDP shard group: replicas of an HSDP mesh hold equal shards; ``None``: the default group, and no
    reduction at all when no process group is initialised or the group has one rank). Slice ``result[i:i + 1]`` for the ``i``-th weight's
    packer call. Run it once per optimizer step, after the step and before the next forward, on every rank at the same point; it is a
    collective, so it never runs inside a pre-all-gather hook. A zero-element list returns an empty tensor."""
    shards = list(shards)
    if not shards:
        return torch.empty((0,), dtype=torch.float32)
    device = shards[0].device
    for s in shards:
        if s.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"an FP8 weight shard must be bf16 or fp32 (a master shard), got {s.dtype}")
        if s.device != device:
            raise ValueError(f"every shard must be on one device, got {device} and {s.device}")
    norms = torch._foreach_norm(shards, float("inf"))
    amax = torch.stack(norms).to(torch.bfloat16).float()
    import torch.distributed as dist

    if dist.is_available() and (group is not None or dist.is_initialized()):
        if dist.get_world_size(group) > 1:
            dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=group)
    return amax
