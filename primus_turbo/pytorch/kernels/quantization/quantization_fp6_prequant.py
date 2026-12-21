###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shard packer and gather fix-up for a pre-quantized MXFP6 weight all-gather.

``gemm_fp6`` packs its weight ``W[N, K]`` twice per step on every rank, after an FSDP2 all-gather of the bf16 weight: the
forward direction (MXFP6, role B, contraction K, ``"ts_b"``) and the dgrad direction (MXFP4, contraction N, ``"fp4_b"``).
This module lets each rank pack only its shard ``W[N/world, K]`` before the gather and have the gathered bytes be exactly
the full-weight packs. Quantization is per 1x32 block along the contraction axis and a shard holds whole blocks, so every
shard byte is the right byte; what differs is where it goes:

* the forward codes are two planes, ``C0 [N/16, K/128, 16, 64]`` and ``C1 [N/32, K/128, 32, 32]``: each plane of the full
  pack is the concatenation of the shards' planes (a prefix of each shard plane), but the one-buffer ``[C0, C1]`` concat is
  not. The planes are therefore gathered as two payloads and the GEMM reads them as two pointers
  (``gemm_fp6_planes_impl``): no copy;
* the dgrad codes ``[K, N/2]`` are the shards' ``[K, N/(2 world)]`` side by side, and both scale slabs are 256-row-tiled
  with row groups interleaved, so they are re-laid by :func:`mxfp6_prequant_fixup` (one launch, bytes only). The forward slab
  already is the concatenation when a shard holds whole 256-row tiles.

The existing C++ dual packer does the arithmetic on the shard, padded with zero rows to a multiple of 256 (its tilescale
layouts need that along the contraction axis of the dgrad direction), so the packed values are those of the full pack
bit for bit. See ``tests/pytorch/ops/test_mxfp6_prequant.py``.
"""

import warnings
from typing import NamedTuple, Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import MXFP6_BLOCK_SIZE, MXFP6_TILE_SIZE
from primus_turbo.pytorch.core.tilescale import ts_b_ilv, ts_scale_byte
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    _layout_code,
    _require_supported,
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
)

__all__ = [
    "MXFP6PrequantGeometry",
    "MXFP6ShardPacker",
    "MXFP6UnitShardPacker",
    "mxfp6_prequant_fixup",
    "mxfp6_prequant_fixup_reference",
    "mxfp6_prequant_geometry",
    "mxfp6_prequant_payloads",
    "mxfp6_prequant_unsupported",
    "mxfp6_shard_payloads",
    "quantize_mxfp6_weight_shard",
]

#: pack layouts of the weight the gather carries: the forward operand (MXFP6, role B) and dgrad's (MXFP4, role B)
ROW_LAYOUT = "ts_b"
COL_LAYOUT = "fp4_b"


def _ceil(x: int, m: int) -> int:
    return -(-x // m) * m


class MXFP6PrequantGeometry(NamedTuple):
    """Sizes of a ``[n, k]`` weight's gather payloads over ``world`` ranks (bytes; all integer arithmetic)."""

    n: int
    k: int
    world: int
    ns: int  # shard rows
    np_: int  # shard rows padded to 256 (what the packer takes)
    c0: int  # per-rank C0 plane bytes (ns * k / 2); the full plane is world times this
    c1: int  # per-rank C1 plane bytes (ns * k / 4)
    row_s: int  # per-rank forward scale slab bytes (np_ * k / 32)
    col_q: int  # per-rank dgrad code bytes (k * np_ / 2)
    col_s: int  # per-rank dgrad scale slab bytes (k * np_ / 32)
    fix_row: bool  # the forward slab needs the fix-up (a shard is not whole 256-row tiles)

    @property
    def payload_bytes(self) -> int:
        """Bytes one rank contributes to the all-gather."""
        return self.c0 + self.c1 + self.row_s + self.col_q + self.col_s

    @property
    def full_row_bytes(self) -> Tuple[int, int, int]:
        """Bytes of the gathered full ``(C0 plane, C1 plane, forward slab)``."""
        return self.world * self.c0, self.world * self.c1, self.n * self.k // MXFP6_BLOCK_SIZE

    @property
    def full_col_bytes(self) -> Tuple[int, int]:
        """Bytes of the full dgrad ``(codes, scale slab)``."""
        return self.k * self.n // 2, self.k * self.n // MXFP6_BLOCK_SIZE


def mxfp6_prequant_unsupported(n: int, k: int, world: int) -> Optional[str]:
    """Why a ``[n, k]`` weight cannot be pre-quantized over ``world`` shards, or ``None``. Plain arithmetic."""
    if world < 1:
        return f"world size must be positive, got {world}"
    if n <= 0 or k <= 0 or n % MXFP6_TILE_SIZE or k % MXFP6_TILE_SIZE:
        return f"N and K must be positive multiples of {MXFP6_TILE_SIZE}, got N={n} K={k}"
    if n % (world * 32):
        return (
            f"N={n} does not split into {world} shards of whole 32-row groups (the planes of a shard pack are a "
            "prefix of the full planes only then)"
        )
    return None


def mxfp6_prequant_geometry(n: int, k: int, world: int) -> MXFP6PrequantGeometry:
    """Payload sizes of a ``[n, k]`` weight over ``world`` shards; raises ``ValueError`` where unsupported."""
    reason = mxfp6_prequant_unsupported(n, k, world)
    if reason is not None:
        raise ValueError(f"MXFP6 pre-quantized gather: {reason}")
    ns = n // world
    np_ = _ceil(ns, MXFP6_TILE_SIZE)
    return MXFP6PrequantGeometry(
        n=n,
        k=k,
        world=world,
        ns=ns,
        np_=np_,
        c0=ns * k // 2,
        c1=ns * k // 4,
        row_s=np_ * k // MXFP6_BLOCK_SIZE,
        col_q=k * np_ // 2,
        col_s=k * np_ // MXFP6_BLOCK_SIZE,
        fix_row=ns % MXFP6_TILE_SIZE != 0,
    )


# ---------------------------------------------------------------------------------------------------------------------
# shard packer
# ---------------------------------------------------------------------------------------------------------------------


@torch.library.custom_op(
    "primus_turbo::quantize_mxfp6_weight_shard_impl", mutates_args=(), device_types="cuda"
)
def quantize_mxfp6_weight_shard_impl(
    x: torch.Tensor, n: int, world: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack one rank's shard ``x[n / world, k]`` of an ``[n, k]`` weight, as ``quantize_mxfp6_dual(w, "ts_b", "fp4_b")`` would
    pack the whole weight, over the shard padded with zero rows to a multiple of 256. ``x`` may be fp32 (a master shard): it is
    rounded to bf16 into the padded buffer first, as FSDP2's mixed precision casts the gather input.

    Returns the dual pack's four 1-D uint8 blobs of the padded shard ``(row_codes, row_scale, col_codes, col_scale)``; the
    payloads of the gather are slices of them (:func:`mxfp6_shard_payloads`)."""
    geo = _shard_geometry(x, n, world)
    if x.dtype in (torch.bfloat16, torch.float16) and geo.np_ == geo.ns:
        padded = x.contiguous()
    else:
        padded = torch.empty(
            (geo.np_, geo.k), dtype=torch.bfloat16 if x.dtype == torch.float32 else x.dtype, device=x.device
        )
        padded[: geo.ns].copy_(x)
        if geo.np_ > geo.ns:
            padded[geo.ns :].zero_()  # the pad rows only: the shard's own rows were just written
    return quantize_mxfp6_dual(padded, ROW_LAYOUT, COL_LAYOUT)


@quantize_mxfp6_weight_shard_impl.register_fake
def _quantize_mxfp6_weight_shard_impl_fake(x: torch.Tensor, n: int, world: int):
    geo = _shard_geometry(x, n, world)
    row_p, row_s = mxfp6_pack_sizes(geo.np_, geo.k, ROW_LAYOUT)
    col_p, col_s = mxfp6_pack_sizes(geo.k, geo.np_, COL_LAYOUT)
    return tuple(x.new_empty((size,), dtype=torch.uint8) for size in (row_p, row_s, col_p, col_s))


def _shard_geometry(x: torch.Tensor, n: int, world: int) -> MXFP6PrequantGeometry:
    if x.ndim != 2:
        raise ValueError(f"MXFP6 weight shard must be 2D, got {x.ndim}D")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"MXFP6 weight shard must be bf16, fp16 or fp32, got {x.dtype}")
    geo = mxfp6_prequant_geometry(n, x.shape[1], world)
    if x.shape[0] != geo.ns:
        raise ValueError(
            f"shard of an [{n}, {x.shape[1]}] weight over {world} ranks must have {geo.ns} rows, got {x.shape[0]}"
        )
    return geo


def quantize_mxfp6_weight_shard(x: torch.Tensor, n: int, world: int):
    """Pack the shard ``x`` of an ``[n, k]`` weight for the pre-quantized gather; see ``quantize_mxfp6_weight_shard_impl``.
    Returns ``(row_codes, row_scale, col_codes, col_scale)`` (blobs of the padded shard)."""
    _shard_geometry(x, n, world)
    _require_supported(x.device)
    return quantize_mxfp6_weight_shard_impl(x, n, world)


def mxfp6_shard_payloads(packs, geo: MXFP6PrequantGeometry):
    """The five all-gather payloads of a shard pack, as views (uint8, contiguous): the C0 and C1 plane prefixes, the padded
    forward slab, the dgrad codes ``[k, np/2]`` and the dgrad slab. ``packs`` is the result of
    :func:`quantize_mxfp6_weight_shard`."""
    row_codes, row_scale, col_codes, col_scale = packs
    c0_full = geo.np_ * geo.k // 2
    return (
        row_codes[: geo.c0],
        row_codes[c0_full : c0_full + geo.c1],
        row_scale,
        col_codes,
        col_scale,
    )


def mxfp6_prequant_payloads(x: torch.Tensor, n: int, world: int):
    """The five all-gather payloads of the shard ``x`` of an ``[n, k]`` weight (one packer launch): 1-D uint8 views, each
    an even number of bytes (viewable as bf16 for an all-gather whose other inputs are bf16), in the order
    ``MXFP6PrequantizedWeight.gather`` takes the gathered ones. ``x``: bf16, fp16 or fp32 (rounded to bf16 first)."""
    geo = _shard_geometry(x, n, world)
    return mxfp6_shard_payloads(quantize_mxfp6_weight_shard(x, n, world), geo)


class MXFP6ShardPacker:
    """The shard packer of one ``[n, k]`` weight over ``world`` ranks, for a loop that packs the same shard every step.

    Everything that does not change between calls is checked and resolved once here (the weight's geometry, the device and
    packer support, the layout codes, the payload bounds), so a call is the staging copy where one is needed, one packer
    launch and the payload views. It writes the bytes ``mxfp6_prequant_payloads`` writes. Calling it on a tensor of another
    shape, dtype or device than it was made for raises."""

    __slots__ = (
        "geo",
        "_shape",
        "_dtype",
        "_device",
        "_stage_dtype",
        "_pad_rows",
        "_ns",
        "_op",
        "_row_code",
        "_col_code",
        "_c0_end",
        "_c1_begin",
        "_c1_end",
    )

    def __init__(self, n: int, k: int, world: int, dtype: torch.dtype, device) -> None:
        self.geo = geo = mxfp6_prequant_geometry(n, k, world)
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"MXFP6 weight shard must be bf16, fp16 or fp32, got {dtype}")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device(
                "cuda", torch.cuda.current_device()
            )  # a tensor's own device always has an index
        self._device = device
        _require_supported(device)
        self._shape = torch.Size((geo.ns, k))
        self._dtype = dtype
        self._stage_dtype = torch.bfloat16 if dtype == torch.float32 else dtype
        self._ns = geo.ns
        self._pad_rows = geo.np_ - geo.ns
        self._op = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_dual.default
        self._row_code = _layout_code(ROW_LAYOUT, k)
        self._col_code = _layout_code(COL_LAYOUT, geo.np_)
        # bounds of the payload views, in bf16 elements of the plane blob (C0 then C1, each ``np * k`` codes wide)
        c0_full = geo.np_ * k // 2
        self._c0_end = geo.c0 // 2
        self._c1_begin = c0_full // 2
        self._c1_end = (c0_full + geo.c1) // 2

    def _check(self, x: torch.Tensor) -> None:
        if x.dtype != self._dtype or x.shape != self._shape or x.device != self._device:
            raise ValueError(
                f"this packer is for {self._dtype} shards {tuple(self._shape)} on {self._device}, got {x.dtype} "
                f"{tuple(x.shape)} on {x.device}"
            )

    def __call__(self, x: torch.Tensor):
        """The five all-gather payloads of the shard ``x`` as contiguous bf16 views, in the order
        ``MXFP6PrequantizedWeight.gather`` takes the gathered ones: the C0 and C1 plane prefixes, the padded forward slab, the
        dgrad codes and the dgrad slab."""
        self._check(x)
        if self._pad_rows:
            padded = torch.empty(
                (self._ns + self._pad_rows, self._shape[1]), dtype=self._stage_dtype, device=x.device
            )
            padded[: self._ns].copy_(x)
            padded[self._ns :].zero_()  # the pad rows only: the shard's own rows were just written
        elif x.dtype != self._stage_dtype:
            padded = x.to(self._stage_dtype)
        elif x.is_contiguous():
            padded = x
        else:
            padded = x.contiguous()
        row_p, row_s, col_p, col_s = self._op(padded, self._row_code, self._col_code)
        row_b = row_p.view(torch.bfloat16)
        return (
            row_b[: self._c0_end],
            row_b[self._c1_begin : self._c1_end],
            row_s.view(torch.bfloat16),
            col_p.view(torch.bfloat16),
            col_s.view(torch.bfloat16),
        )


class MXFP6UnitShardPacker:
    """The shard packs of the weights of one FSDP wrap unit from a single launch per call.

    One :class:`MXFP6ShardPacker` per weight, captured once into a CUDA graph over the shards' current addresses and the
    payload buffers the graph owns; a call replays the graph (a few microseconds of host time for the whole unit instead
    of a staging copy, a packer launch and six views for each weight) and returns those payloads. They are overwritten by
    the next call: hand them to the all-gather's copy-in before packing the unit again, as FSDP2 does (its copy-in runs
    on the stream the call ran on). The bytes are those of ``MXFP6ShardPacker`` (tested).

    The graph reads the shards where they were when it was captured: a call with a shard at another address captures
    again, and a unit that moves its shards every call falls back, with a warning, to one packer launch per weight (as
    does a device or driver that cannot capture the packer). The shards must not be resized or retyped between calls (a
    replay checks their addresses only); a shard of another shape, dtype or device is refused when the graph is captured."""

    #: captures a unit may make before it packs eagerly for good (a unit that moves its shards every call)
    MAX_CAPTURES = 4

    def __init__(self, specs, device) -> None:
        specs = tuple(specs)
        if not specs:
            raise ValueError("a unit packer needs at least one weight")
        self._packers = tuple(MXFP6ShardPacker(n, k, world, dtype, device) for n, k, world, dtype in specs)
        self._device = self._packers[0]._device
        self._graph = None
        self._static = None
        self._ptrs = None
        self._captures = 0
        self._eager = False
        self._side = None

    def __len__(self) -> int:
        return len(self._packers)

    def _run(self, shards):
        return tuple(packer(x) for packer, x in zip(self._packers, shards))

    def __call__(self, shards):
        """The payload tuples (see :meth:`MXFP6ShardPacker.__call__`) of every weight's shard, in order."""
        if len(shards) != len(self._packers):
            raise ValueError(f"this unit packer is for {len(self._packers)} shards, got {len(shards)}")
        graph = self._graph
        if graph is not None:
            for x, ptr in zip(shards, self._ptrs):
                if x.data_ptr() != ptr:
                    break
            else:
                graph.replay()
                return self._static
        if self._eager:
            return self._run(shards)
        return self._capture(shards)

    def _capture(self, shards):
        for packer, x in zip(self._packers, shards):
            packer._check(x)  # a wrong shard is the caller's error, not a reason to give up the graph
        self._graph = self._static = self._ptrs = None  # the old graph (and its payload buffers) go first
        if self._captures >= self.MAX_CAPTURES:
            warnings.warn(
                f"the MXFP6 shard packs of a unit moved {self._captures} times: packing them without a graph",
                RuntimeWarning,
                stacklevel=3,
            )
            self._eager = True
            return self._run(shards)
        self._captures += 1
        stream = torch.cuda.current_stream(self._device)
        if self._side is None:
            self._side = torch.cuda.Stream(self._device)
        side = self._side
        side.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(side):
                self._run(
                    shards
                )  # the first calls of a packer allocate and load; keep them out of the capture
                self._run(shards)
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    static = self._run(shards)
                finally:
                    graph.capture_end()
        except (
            Exception
        ) as exc:  # a device or driver that cannot capture the packer: one launch per weight instead
            stream.wait_stream(side)
            warnings.warn(
                f"capturing the MXFP6 shard packs into a CUDA graph failed ({type(exc).__name__}: {exc}); "
                "packing them without a graph",
                RuntimeWarning,
                stacklevel=3,
            )
            self._eager = True
            return self._run(shards)
        stream.wait_stream(side)
        self._graph, self._static, self._ptrs = graph, static, tuple(x.data_ptr() for x in shards)
        graph.replay()
        return static


# ---------------------------------------------------------------------------------------------------------------------
# gather fix-up
# ---------------------------------------------------------------------------------------------------------------------


def mxfp6_prequant_fixup_reference(
    g_row_s: torch.Tensor,
    g_col_q: torch.Tensor,
    g_col_s: torch.Tensor,
    geo: MXFP6PrequantGeometry,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-torch fix-up (any device): from the gathered forward slabs, dgrad codes and dgrad slabs (each rank's payload after
    the other, uint8) to the full ``(forward slab, dgrad codes, dgrad slab)``. The definition of the maps the Triton kernel
    implements; slow, used as the test oracle."""
    world, n, k, ns, np_ = geo.world, geo.n, geo.k, geo.ns, geo.np_
    dev = g_col_q.device
    # dgrad codes: [world, K, NP/2] -> [K, world, NS/2]
    col_q = (
        g_col_q.view(torch.uint8)
        .reshape(world, k, np_ // 2)[:, :, : ns // 2]
        .permute(1, 0, 2)
        .reshape(-1)
        .contiguous()
    )
    # dgrad scales: slab(NP, ilv(NP)) of each rank -> slab(N, ilv(N))
    kb = ns // 32
    rows = torch.arange(k, device=dev).view(1, -1, 1).expand(world, k, kb)
    blk = torch.arange(kb, device=dev).view(1, 1, -1).expand(world, k, kb)
    rank = torch.arange(world, device=dev).view(-1, 1, 1).expand(world, k, kb)
    src = rank * geo.col_s + ts_scale_byte(rows, blk, is_b=True, K=np_, ilv=ts_b_ilv(np_))
    dst = ts_scale_byte(rows, rank * kb + blk, is_b=True, K=n, ilv=ts_b_ilv(n))
    col_s = torch.empty(k * n // MXFP6_BLOCK_SIZE, dtype=torch.uint8, device=dev)
    col_s[dst.reshape(-1)] = g_col_s.view(torch.uint8).reshape(-1)[src.reshape(-1)]
    if not geo.fix_row:
        return g_row_s.view(torch.uint8).reshape(-1), col_q, col_s
    kbr = k // 32
    rows = torch.arange(ns, device=dev).view(1, -1, 1).expand(world, ns, kbr)
    blk = torch.arange(kbr, device=dev).view(1, 1, -1).expand(world, ns, kbr)
    rank = torch.arange(world, device=dev).view(-1, 1, 1).expand(world, ns, kbr)
    src = rank * geo.row_s + ts_scale_byte(rows, blk, is_b=True, K=k)
    dst = ts_scale_byte(rank * ns + rows, blk, is_b=True, K=k)
    row_s = torch.empty(n * k // MXFP6_BLOCK_SIZE, dtype=torch.uint8, device=dev)
    row_s[dst.reshape(-1)] = g_row_s.view(torch.uint8).reshape(-1)[src.reshape(-1)]
    return row_s, col_q, col_s


@torch.library.custom_op(
    "primus_turbo::mxfp6_prequant_fixup_impl",
    mutates_args=("out_row_s", "out_col_q", "out_col_s"),
    device_types="cuda",
)
def mxfp6_prequant_fixup_impl(
    g_row_s: torch.Tensor,
    g_col_q: torch.Tensor,
    g_col_s: torch.Tensor,
    out_row_s: Optional[torch.Tensor],
    out_col_q: torch.Tensor,
    out_col_s: torch.Tensor,
    n: int,
    k: int,
    world: int,
) -> None:
    """Write the full dgrad codes and dgrad scale slab (and the forward slab where a shard is not whole 256-row tiles) of an
    ``[n, k]`` weight from the all-gathered shard payloads; see the module docstring. ``out_row_s`` is ``None`` (and
    ``g_row_s`` is already the full forward slab) when a shard holds whole 256-row tiles, a buffer otherwise."""
    geo = mxfp6_prequant_geometry(n, k, world)
    _check_fixup_operands(g_row_s, g_col_q, g_col_s, out_row_s, out_col_q, out_col_s, geo)
    from primus_turbo.triton.quantization.mxfp6_prequant_fixup import (
        mxfp6_prequant_fixup_launch,
    )

    mxfp6_prequant_fixup_launch(g_row_s, g_col_q, g_col_s, out_row_s, out_col_q, out_col_s, n, k, world)


@mxfp6_prequant_fixup_impl.register_fake
def _mxfp6_prequant_fixup_impl_fake(g_row_s, g_col_q, g_col_s, out_row_s, out_col_q, out_col_s, n, k, world):
    return None


def _check_fixup_operands(
    g_row_s, g_col_q, g_col_s, out_row_s, out_col_q, out_col_s, geo: MXFP6PrequantGeometry
) -> None:
    want = {
        "g_col_q": (g_col_q, geo.world * geo.col_q),
        "g_col_s": (g_col_s, geo.world * geo.col_s),
        "out_col_q": (out_col_q, geo.full_col_bytes[0]),
        "out_col_s": (out_col_s, geo.full_col_bytes[1]),
    }
    if geo.fix_row:
        if out_row_s is None:
            raise ValueError(
                f"out_row_s is required: a shard of a [{geo.n}, {geo.k}] weight over {geo.world} ranks is not whole "
                f"{MXFP6_TILE_SIZE}-row tiles, so the gathered forward slab is re-laid"
            )
        want["g_row_s"] = (g_row_s, geo.world * geo.row_s)
        want["out_row_s"] = (out_row_s, geo.full_row_bytes[2])
    elif out_row_s is not None:
        raise ValueError(
            f"out_row_s must be None: a shard of a [{geo.n}, {geo.k}] weight over {geo.world} ranks is whole "
            f"{MXFP6_TILE_SIZE}-row tiles, so the gathered forward slab is the full slab"
        )
    for name, (t, nbytes) in want.items():
        if t.dtype != torch.uint8 or not t.is_contiguous() or t.numel() != nbytes:
            raise ValueError(
                f"{name} must be a contiguous uint8 tensor of {nbytes} bytes for a [{geo.n}, {geo.k}] weight over "
                f"{geo.world} ranks, got {t.dtype} {tuple(t.shape)}"
            )
        if t.data_ptr() % 4:
            raise ValueError(f"{name} must be 4-byte aligned")


def mxfp6_prequant_fixup(
    g_row_s: torch.Tensor,
    g_col_q: torch.Tensor,
    g_col_s: torch.Tensor,
    out_row_s: Optional[torch.Tensor],
    out_col_q: torch.Tensor,
    out_col_s: torch.Tensor,
    n: int,
    k: int,
    world: int,
) -> None:
    """Fix the positions of the gathered payloads of an ``[n, k]`` weight (see the module docstring) into ``out_*``, one
    Triton launch. Operands are contiguous uint8 buffers: the gathered ``g_row_s`` / ``g_col_q`` / ``g_col_s`` (the dgrad
    codes viewed as ``[world, k, np/2]``) and the destination ``out_col_q [k*n/2]``, ``out_col_s [k*n/32]``, and
    ``out_row_s [n*k/32]`` (a buffer when ``mxfp6_prequant_geometry(n, k, world).fix_row``, else ``None``)."""
    mxfp6_prequant_fixup_impl(g_row_s, g_col_q, g_col_s, out_row_s, out_col_q, out_col_s, n, k, world)
