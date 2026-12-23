###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-pass copy-out of an FSDP2 all-gather buffer into the gathered outputs of a payload group.

This is torch's "Note [All-gather output fn]" contract (``torch.distributed.fsdp._fully_shard._fsdp_collectives``)::

    fn(all_gather_output, outputs, *, split_sizes, outer_sizes, world_size)

``all_gather_output`` is the flat rank-major buffer of one FSDP group: row ``r`` of ``view(world, -1)`` is rank ``r``'s chunk, and
output ``i``'s piece of it is ``split_sizes[i]`` elements, back to back with the other pieces. ``outputs[i]`` is a flat buffer FSDP
allocated; viewed as ``(outer_sizes[i], -1)``, a rank's piece is ``outer`` rows of ``rb`` elements, and row ``k`` of the output is rank
0's row ``k``, then rank 1's row ``k``, and so on. In bytes (``PR`` = the bytes of one rank's chunk, ``off_i`` = the byte offset of
piece ``i`` in it)::

    out_i[(k * world + r) * rb + j] = ag[r * PR + off_i + k * rb + j]

``outer == 1`` is the plain dim-0 split (a contiguous run per rank); ``outer == K > 1`` is a K-major column-slab gather (an
``AllGatherInput(dim=1)`` record: the A6W4 dgrad slabs). A uint8 ``all_gather_output`` has its ``split_sizes`` in bytes while the outputs
keep their dtypes (a mixed-dtype group): everything here works in bytes.

Torch's default function makes two passes over a ``outer > 1`` piece (a split copy into a rank-major temporary, then a ``cat`` along dim
1). One launch of :func:`_ag_kernel` per group (per ``CopyOutConfig.max_pieces`` pieces) does the whole copy-out in ONE pass. Each piece is
a "segment": one row of a small int64 table, built once per layout (:func:`plan_copy_out`), from which a program finds its segment and
copies one tile: a run of one rank (``outer == 1``) or a ``[BR rows, BC columns]`` tile of the destination rows. The word size of a
segment is 8, 4 or 1 byte, whatever the offsets and the alignment of both pointers allow, so rows of 3 bytes (a 2-D uint8 scale slab at 32
ranks) work. The destination pointers are launch arguments: a call needs no host-to-device copy. Pure data movement, no arithmetic on
values.

Layouts this kernel does not cover (an output smaller than its gathered chunks, which torch trims for uneven sharding; a non-contiguous
output; an output whose pieces are not whole elements, which torch rejects; a run or destination row of 2**31 words or more, whose column
index the kernel keeps in 32 bits) get a reason from :func:`plan_copy_out`, and the caller hands them to torch's function.
"""

import contextlib
import dataclasses
from typing import List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

# ------------------------------------------------------------------------------------------------------------------ kernel


@triton.jit
def _run_copy(sp, dp, PRw, offw, rbw, p, ncb, BC: tl.constexpr):
    """``outer == 1``: program ``p`` copies block ``p % ncb`` of the run of rank ``p // ncb`` (``rbw`` words from ``ag[r * PR + off]`` to
    ``out[r * rbw]``)."""
    d = p // ncb
    jb = p - d * ncb
    j = jb.to(tl.int32) * BC + tl.arange(0, BC)
    m = j < rbw
    v = tl.load(sp + (d * PRw + offw) + j, mask=m)
    tl.store(dp + d * rbw + j, v, mask=m)


@triton.jit
def _rows_copy(sp, dp, PRw, offw, rbw, K, W, p, ncb, BR: tl.constexpr, BC: tl.constexpr):
    """``outer == K > 1``: program ``p`` writes the tile of destination rows ``[p // ncb * BR, +BR)`` x columns ``[p % ncb * BC, +BC)``. A
    destination row is ``W * rbw`` words; column ``c`` of it is rank ``c // rbw``'s word ``c % rbw`` of that row."""
    rbi = p // ncb
    cbi = p - rbi * ncb
    rw = rbw.to(tl.int32)
    c = cbi.to(tl.int32) * BC + tl.arange(0, BC)
    r = c // rw
    srcc = r.to(tl.int64) * PRw + (c - r * rw).to(tl.int64) + offw  # [BC]
    k = rbi.to(tl.int32) * BR + tl.arange(0, BR)
    srck = k.to(tl.int64) * rbw  # [BR]
    rowlen = W * rw
    m = (k[:, None] < K) & (c[None, :] < rowlen)
    v = tl.load(sp + (srck[:, None] + srcc[None, :]), mask=m)
    tl.store(dp + (k.to(tl.int64)[:, None] * rowlen + c[None, :]), v, mask=m)


@triton.jit
def _segment(
    src_addr,
    dst_addr,
    row,
    pid,
    PRb,
    W,
    T8C0: tl.constexpr,
    T8R1: tl.constexpr,
    T8C1: tl.constexpr,
    T4C0: tl.constexpr,
    T4R1: tl.constexpr,
    T4C1: tl.constexpr,
    T1C0: tl.constexpr,
    T1R1: tl.constexpr,
    T1C1: tl.constexpr,
):
    offw = tl.load(row + 1)
    rbw = tl.load(row + 2)
    K = tl.load(row + 3)
    flags = tl.load(row + 4)
    p = pid - tl.load(row + 5)
    ncb = tl.load(row + 6)
    mode = flags & 1
    cls = flags >> 1
    # 8-byte words (a distinct name per branch: Triton wants one type per name across the branches of an if)
    if cls == 0:
        sp8 = src_addr.to(tl.pointer_type(tl.int64))
        dp8 = dst_addr.to(tl.pointer_type(tl.int64))
        if mode == 0:
            _run_copy(sp8, dp8, PRb // 8, offw, rbw, p, ncb, BC=T8C0)
        else:
            _rows_copy(sp8, dp8, PRb // 8, offw, rbw, K, W, p, ncb, BR=T8R1, BC=T8C1)
    elif cls == 1:  # 4-byte words
        sp4 = src_addr.to(tl.pointer_type(tl.int32))
        dp4 = dst_addr.to(tl.pointer_type(tl.int32))
        if mode == 0:
            _run_copy(sp4, dp4, PRb // 4, offw, rbw, p, ncb, BC=T4C0)
        else:
            _rows_copy(sp4, dp4, PRb // 4, offw, rbw, K, W, p, ncb, BR=T4R1, BC=T4C1)
    else:  # bytes
        sp1 = src_addr.to(tl.pointer_type(tl.int8))
        dp1 = dst_addr.to(tl.pointer_type(tl.int8))
        if mode == 0:
            _run_copy(sp1, dp1, PRb, offw, rbw, p, ncb, BC=T1C0)
        else:
            _rows_copy(sp1, dp1, PRb, offw, rbw, K, W, p, ncb, BR=T1R1, BC=T1C1)


@triton.jit
def _ag_kernel(
    src_addr,
    tab,
    PRb,
    W,
    NSEG,
    dsts,
    NSEG_P2: tl.constexpr,
    T8C0: tl.constexpr,
    T8R1: tl.constexpr,
    T8C1: tl.constexpr,
    T4C0: tl.constexpr,
    T4R1: tl.constexpr,
    T4C1: tl.constexpr,
    T1C0: tl.constexpr,
    T1R1: tl.constexpr,
    T1C1: tl.constexpr,
):
    """One launch for the pieces of a chunk: the program id picks the piece from the segment table, ``dsts`` are the addresses of the
    chunk's outputs (launch arguments)."""
    pid = tl.program_id(0)
    segs = tl.arange(0, NSEG_P2)
    starts = tl.load(tab + segs * 8 + 5, mask=segs < NSEG, other=1 << 62)
    s = tl.sum((starts <= pid).to(tl.int32)) - 1
    row = tab + s * 8
    di = tl.load(row)
    addr = dsts[0].to(tl.int64)
    for i in tl.static_range(1, len(dsts)):
        addr = tl.where(di == i, dsts[i].to(tl.int64), addr)
    _segment(src_addr, addr, row, pid, PRb, W, T8C0, T8R1, T8C1, T4C0, T4R1, T4C1, T1C0, T1R1, T1C1)


# ------------------------------------------------------------------------------------------------------------------ plan


@dataclasses.dataclass(frozen=True)
class CopyOutConfig:
    """The word sizes the kernel may use (largest first) and the tile shapes per word size, ``(BC0, BR1, BC1)`` = (run block for ``outer
    == 1``, rows and columns of a row tile for ``outer > 1``), in words."""

    words: Tuple[int, ...] = (8, 4, 1)
    t8: Tuple[int, int, int] = (2048, 8, 256)
    t4: Tuple[int, int, int] = (4096, 8, 512)
    t1: Tuple[int, int, int] = (4096, 16, 256)
    num_warps: int = 4
    max_pieces: int = 64  # pieces per launch: the table search and the pointer arguments grow with it

    def __post_init__(self):
        if not self.words or self.words[-1] != 1 or any(w not in (8, 4, 1) for w in self.words):
            raise ValueError(
                f"words must be a descending choice of 8, 4 and 1 that ends in 1, got {self.words}"
            )
        if list(self.words) != sorted(set(self.words), reverse=True):
            raise ValueError(f"words must be descending without repeats, got {self.words}")
        if self.max_pieces < 1:
            raise ValueError(f"max_pieces must be positive, got {self.max_pieces}")


_TILES = {8: "t8", 4: "t4", 1: "t1"}
_CLASS = {8: 0, 4: 1, 1: 2}
_TABLE_COLS = 8  # int64 per segment row of the table (7 used)
_INDEX_LIMIT = (
    1 << 31
)  # the kernel's column and row indices are int32 (a destination row's words, or a run's, and the rows of a slab)


@dataclasses.dataclass(frozen=True, eq=False)
class _Chunk:
    table: torch.Tensor  # int64 [pieces, 8] on the device: output slot, word offset, row words, rows, mode | class << 1, first program, column blocks
    pieces: int
    pieces_p2: int  # the table search is over this many (a power of two)
    outputs: Tuple[int, ...]  # the output index of each piece
    grid: int


@dataclasses.dataclass(frozen=True, eq=False)
class CopyOutPlan:
    """The launches of one layout. It depends on the layout and on the alignment of the pointers, not on the pointers themselves."""

    chunks: Tuple[_Chunk, ...]
    chunk_bytes: int  # PR: the bytes of one rank's chunk


def pointer_alignment(ptr: int) -> int:
    """The largest of 8, 4, 2, 1 that divides ``ptr``."""
    if ptr == 0:
        return 8
    return min(ptr & -ptr, 8)


def copy_out_segments(
    cfg: CopyOutConfig,
    world: int,
    elem_bytes: int,
    split_sizes: Sequence[int],
    outer_sizes: Sequence[int],
    out_nbytes: Sequence[int],
    out_elem_bytes: Sequence[int],
    src_align: int,
    dst_aligns: Sequence[int],
) -> Tuple[Optional[List[Tuple[int, int, int, int, int]]], int, Optional[str]]:
    """The pieces of a layout as ``(output index, byte offset in a rank's chunk, row bytes, rows, word bytes)``, the bytes of a rank's chunk,
    and ``None`` as the reason; or ``(None, 0, reason)`` when the kernel does not cover the layout (the caller hands it to torch's function,
    which also raises on what torch rejects: pieces that are not whole elements of their output). Plain arithmetic."""
    chunk_bytes = sum(split_sizes) * elem_bytes
    segs: List[Tuple[int, int, int, int, int]] = []
    off = 0
    for i, (ss, outer, onb, item, da) in enumerate(
        zip(split_sizes, outer_sizes, out_nbytes, out_elem_bytes, dst_aligns)
    ):
        cb = ss * elem_bytes  # one rank's piece, bytes
        if cb == 0:
            continue
        gb = world * cb
        if onb < gb:
            return (
                None,
                0,
                f"output {i} holds {onb} bytes, fewer than the {gb} gathered (an uneven shard: torch trims it)",
            )
        if outer <= 1:
            if cb % item:
                return None, 0, f"output {i}: a piece of {cb} bytes is not whole {item}-byte elements"
            # a plain split: a run per rank; an output larger than the gathered bytes is filled at its start
            k, rb = 1, cb
        else:
            if onb != gb:
                return None, 0, f"output {i} has {outer} rows and {onb} bytes for {gb} gathered"
            if cb % (outer * item):
                return (
                    None,
                    0,
                    f"output {i}: a piece of {cb} bytes is not {outer} whole rows of {item}-byte elements",
                )
            k, rb = outer, cb // outer
        word = 1
        for cand in cfg.words:
            if cand > 1 and all(v % cand == 0 for v in (off, rb, chunk_bytes, src_align, da)):
                word = cand
                break
        # the kernel's column index is int32: a run (outer == 1) or a destination row (outer > 1: the ranks' rows side by side) with its last
        # tile's padding, and the rows of a slab, must stay below 2**31; torch's function takes what is beyond
        tile = getattr(cfg, _TILES[word])  # (BC0, BR1, BC1)
        bc, br = (tile[0], 1) if k == 1 else (tile[2], tile[1])
        cols = (world if k > 1 else 1) * (rb // word)
        if triton.cdiv(cols, bc) * bc >= _INDEX_LIMIT or (k > 1 and triton.cdiv(k, br) * br >= _INDEX_LIMIT):
            return (
                None,
                0,
                f"output {i}: {cols} words per {'destination row' if k > 1 else 'run'} and {k} rows reach the kernel's 32-bit indices (2**31 words)",
            )
        segs.append((i, off, rb, k, word))
        off += cb
    return segs, chunk_bytes, None


def plan_copy_out(
    cfg: CopyOutConfig,
    world: int,
    elem_bytes: int,
    split_sizes: Sequence[int],
    outer_sizes: Sequence[int],
    out_nbytes: Sequence[int],
    out_elem_bytes: Sequence[int],
    src_align: int,
    dst_aligns: Sequence[int],
    device,
) -> Tuple[Optional[CopyOutPlan], Optional[str]]:
    """The plan of a layout on ``device``, or ``(None, reason)`` when the kernel does not cover it. Sizes are in elements of the all-gather
    buffer (``elem_bytes`` each) for ``split_sizes`` and in bytes for the outputs. Build it before a CUDA-graph capture."""
    segs, chunk_bytes, reason = copy_out_segments(
        cfg, world, elem_bytes, split_sizes, outer_sizes, out_nbytes, out_elem_bytes, src_align, dst_aligns
    )
    if segs is None:
        return None, reason
    chunks = []
    for c0 in range(0, len(segs), cfg.max_pieces):
        part = segs[c0 : c0 + cfg.max_pieces]
        rows, outputs, prog = [], [], 0
        for slot, (i, off, rb, k, word) in enumerate(part):
            bc0, br1, bc1 = getattr(cfg, _TILES[word])
            rbw = rb // word
            if k == 1:
                ncb = triton.cdiv(rbw, bc0)
                n, mode = world * ncb, 0
            else:
                ncb = triton.cdiv(world * rbw, bc1)
                n, mode = triton.cdiv(k, br1) * ncb, 1
            rows.append([slot, off // word, rbw, k, mode | (_CLASS[word] << 1), prog, ncb, 0])
            outputs.append(i)
            prog += n
        chunks.append(
            _Chunk(
                table=torch.tensor(rows, dtype=torch.int64).to(device),
                pieces=len(rows),
                pieces_p2=max(2, triton.next_power_of_2(len(rows))),
                outputs=tuple(outputs),
                grid=prog,
            )
        )
    return CopyOutPlan(tuple(chunks), chunk_bytes), None


def launch_copy_out(
    plan: CopyOutPlan,
    cfg: CopyOutConfig,
    all_gather_output: torch.Tensor,
    outputs: Sequence[torch.Tensor],
    world: int,
) -> None:
    """Run the plan on the current stream of the buffer's device: ``all_gather_output`` and ``outputs`` are the tensors the plan was made
    for (contiguous, at the alignments the plan assumed)."""
    dev = all_gather_output.device
    t8, t4, t1 = cfg.t8, cfg.t4, cfg.t1
    tiles = dict(
        T8C0=t8[0],
        T8R1=t8[1],
        T8C1=t8[2],
        T4C0=t4[0],
        T4R1=t4[1],
        T4C1=t4[2],
        T1C0=t1[0],
        T1R1=t1[1],
        T1C1=t1[2],
    )
    with torch.cuda.device(dev) if torch.cuda.current_device() != dev.index else contextlib.nullcontext():
        for ch in plan.chunks:
            dsts = tuple(outputs[i].data_ptr() for i in ch.outputs)
            _ag_kernel[(ch.grid,)](
                all_gather_output,
                ch.table,
                plan.chunk_bytes,
                world,
                ch.pieces,
                dsts,
                NSEG_P2=ch.pieces_p2,
                num_warps=cfg.num_warps,
                **tiles,
            )
