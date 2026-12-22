###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Zero* collective GEMMs for gfx1250 (MI455X) and gfx950 (MI355X), in HIP: the collective on the SDMA
copy engines, posted by the GPU; the GEMM on the HipKittens-derived tile of ``csrc/kernels/zero/gemm``.

Zero: neither a compute unit nor the host moves the collective's data. A small kernel ahead of the
GEMM on the current stream writes the SDMA packets into user-mode queues and rings their doorbells
(``csrc/kernels/zero/collective``):

    ``zero_ag_gemm``  ``all_gather(a) @ b.T``: each of ``chunks`` pieces of ``a`` goes to every peer's
                      bank, followed by a FENCE raising the flag ``(src, piece)`` that the GEMM tiles
                      on those rows wait for.
    ``zero_gemm_rs``  ``reduce_scatter(a @ b.T)``: each row chunk of the staged peer partials goes to
                      its peer's bank, held in the engine by a POLL_REGMEM until the GEMM's tiles have
                      bumped the chunk's counter by its tile count; the own tiles wait for the peers'
                      partials and add them.
    ``zero_a2a_gemm`` ``all_to_all(a) @ b.T`` (Ulysses attention out -> o_proj): each peer's row block
                      of ``a`` goes to that peer's bank in pieces, each raising a flag; a GEMM tile walks
                      K from its own columns on and waits for a peer's piece before its columns.
    ``zero_gemm_a2a`` ``all_to_all(a @ b.T)`` (Ulysses qkv_proj -> attention in): the GEMM stages the
                      peer columns in this rank's bank; once its tiles have bumped a row chunk's
                      counter, an engine raises the chunk's flag on every peer (no data), and each
                      receiver's own engines, held by a POLL_REGMEM on that flag, copy the piece from
                      the sender's bank straight into the output.

A join kernel after the GEMM waits until this rank's copies have completed, so the caller may reuse
``a`` and the output is complete once the stream moves on. On every rank, issue all calls on one
group in the same stream order. Set ``HSA_ENABLE_SDMA=0``: ROCr's own SDMA copies share the engines.

Primus-Turbo's FlyDSL backend (``primus_turbo.flydsl.fused_collective_gemm.gfx1250.zero_collective_gemm``) runs
its GEMM over the same workspace and pusher, so both backends may be mixed on one group.
"""

from typing import Optional, Sequence

import torch
import torch.distributed as dist

from primus_turbo.pytorch.kernels.zero.plan import Plan, bank, buf, counter, flag, launch
from primus_turbo.pytorch.kernels.zero.pusher import DEFAULT_NUM_QUEUES, get_zero_pusher
from primus_turbo.pytorch.kernels.zero.runtime import arch as _arch
from primus_turbo.pytorch.kernels.zero.runtime import max_copy_bytes as _max_copy_bytes
from primus_turbo.pytorch.kernels.zero.runtime import require as _require_module
from primus_turbo.pytorch.kernels.zero.workspace import (
    A2A_GEMM_FLAG_REGION,
    AG_FLAG_REGION,
    EB,
    FLAGS_PER_REGION,
    GEMM_A2A_FLAG_REGION,
    MAX_CHUNKS,
    RS_FLAG_REGION,
    _align,
)
from primus_turbo.pytorch.ops.zero_gemm import _check_operands, _num_cus, _tile, zero_gemm_wgrad

__all__ = [
    "default_a2a_gemm_chunks",
    "default_gemm_a2a_chunks",
    "default_rs_chunks",
    "zero_a2a_gemm",
    "zero_ag_gemm",
    "zero_ag_gemm_group",
    "zero_gemm_a2a",
    "zero_gemm_rs",
    "zero_gemm_rs_group",
]


def default_rs_chunks(M: int, K: int, tile_m: int = 256) -> int:
    """Copies per peer of ``zero_gemm_rs``: one per 2048 rows (at least 2) when ``K`` (per rank) is at
    least 2048, else 2 (``gemm_rs_sdma``'s rule), lowered until ``M`` splits into whole ``tile_m``
    blocks per chunk."""
    chunks = max(2, M // 2048) if K >= 2048 else 2
    chunks = min(chunks, MAX_CHUNKS)
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def _fit_chunks(chunks: int, M: int, tile_m: int) -> int:
    chunks = min(chunks, MAX_CHUNKS)
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def _a2a_gemm_stagger_chunks(M: int, N: int, K: int, tile: Sequence[int], num_ranks: int) -> int:
    """``(num_ranks - 1) * waves`` when the staggered schedule pays, else 0. A wave's tiles start
    together, so each wave gets its own round of ``num_ranks - 1`` need-ordered pieces per link; beyond
    two waves the start-up wait it removes is amortised and the serial pieces only cost. A wave's tiles
    then read up to ``num_ranks - 1`` peers' ``[N, K]`` weight segments at once, which stops paying
    above 32 MiB per segment."""
    if num_ranks <= 2 or N * K * EB > 32 << 20:
        return 0
    blocks = M // tile[0]
    tiles = blocks * -(-N // tile[1])
    waves = -(-tiles // _num_cus())
    chunks = (num_ranks - 1) * waves
    if (
        waves > 2
        or chunks > min(blocks, MAX_CHUNKS)
        or -(-blocks // chunks) * tile[0] * K * EB > _max_copy_bytes()
    ):
        return 0
    return chunks


def default_a2a_gemm_chunks(M: int, N: int, K: int, tile: Sequence[int], num_ranks: int) -> int:
    """Pieces per peer of ``zero_a2a_gemm`` (``K`` per rank): ``num_ranks - 1`` per wave of tiles,
    staggered, when that pays (``_a2a_gemm_stagger_chunks``), else 8 (lowered until ``M`` splits into
    whole ``tile_m`` blocks per chunk) so the first wave starts on an early piece."""
    return _a2a_gemm_stagger_chunks(M, N, K, tile, num_ranks) or _fit_chunks(8, M, tile[0])


def default_gemm_a2a_chunks(M: int, tile_m: int = 256) -> int:
    """Copies per peer of ``zero_gemm_a2a``: 4 (gfx950: 8), lowered until ``M`` splits into whole ``tile_m``
    blocks per chunk. gfx950 pushes and then copies each chunk out of the receiver's bank, so the op ends
    one chunk's local copy after the last piece lands: 8 chunks halve that tail for ~5 us more per piece
    (fwd QKV, 4 ranks: op geomean 905 -> 842 us against 4 chunks)."""
    return _fit_chunks(8 if _arch() == "gfx950" else 4, M, tile_m)


def zero_ag_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: int = 2,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    seg_swizzle: int = -1,
    parts: str = "all",
) -> torch.Tensor:
    """``all_gather(a) @ b.T`` over ``group``: ``a`` ``[M, K]`` per rank, ``b`` ``[N, K]``, the result
    ``[R * M, N]`` in rank-major row order. ``chunks`` pieces per peer (``M`` a multiple of
    ``chunks * tile_m``) over ``num_queues`` SDMA queues. ``seg_swizzle`` (-1: when ``N <= 8192``) keeps
    each GROUP_M super-tile inside one arrival segment.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no tile waiting (peer
    rows are whatever the bank holds), ``"comm"`` only the pushes; either leaves ``out`` wrong."""
    assert parts in ("all", "gemm", "comm")
    a, b = _check_operands(a, b)
    (M, K), N = a.shape, b.shape[0]
    R, rank = group.size(), group.rank()
    tile = _tile(tile, group_m)
    assert M % (chunks * tile[0]) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile[0]}"
    assert 1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, R * M * K * EB, num_queues)
    if parts != "gemm":
        pusher.start()
        launch(pusher, {0: a.data_ptr()}, _ag_plan, ((M, K, 0, 0),), chunks, parts == "all")
    bank_addr, epoch, dev = pusher.gemm_args(parts == "all")
    if parts != "comm":
        _require_module("collective_gemm").ag_gemm(
            a,
            b,
            out,
            bank_addr,
            pusher.flag_addr(rank, AG_FLAG_REGION),
            epoch,
            R,
            rank,
            chunks,
            bool(N <= 8192 if seg_swizzle < 0 else seg_swizzle),
            tile,
            **dev,
        )
    if parts != "gemm":
        pusher.join()
    return out


def zero_ag_gemm_group(
    ops: Sequence[Sequence[Optional[torch.Tensor]]],
    group: dist.ProcessGroup,
    *,
    chunks: int = 2,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    seg_swizzle: int = -1,
    parts: str = "all",
    by_size: bool = True,
) -> list:
    """Several ``zero_ag_gemm`` over ``group`` as one op: ``ops`` a list of ``(a, b)`` or ``(a, b, out)``,
    each ``out = all_gather(a) @ b.T`` (e.g. the MLA q and kv up-projections of the gathered latents);
    returns the outputs in the order of ``ops``. Every op's pushes go out first, one after the other on
    each link (a push's post does not wait for the previous push's copies), then the GEMMs in the same
    order, so the later ops' rows arrive while the earlier GEMMs run. ``by_size`` takes the ops with the
    fewest bytes to gather first (MLA, 4 x MI355X: kv then q 826 us, q then kv 943, two zero_ag_gemm 963),
    else in the order given. One epoch: each op's rows at its own offset of the bank, its flags after the
    earlier ops' chunks (``len(ops) * chunks <= MAX_CHUNKS``). ``parts`` as ``zero_ag_gemm``."""
    assert parts in ("all", "gemm", "comm")
    R, rank = group.size(), group.rank()
    tile = _tile(tile, group_m)
    assert 1 <= chunks and len(ops) * chunks <= MAX_CHUNKS, f"{len(ops)} ops of {chunks} chunks"
    order = list(range(len(ops)))
    if by_size:
        order.sort(key=lambda i: ops[i][0].shape[0] * ops[i][0].shape[1])
    entries, bank_bytes = [], 0
    for op in (ops[i] for i in order):
        a, b = _check_operands(op[0], op[1])
        (M, K), N = a.shape, b.shape[0]
        assert M % (chunks * tile[0]) == 0, (
            f"M={M} must be a multiple of chunks * tile_m = {chunks * tile[0]}"
        )
        out = (
            op[2]
            if len(op) > 2 and op[2] is not None
            else torch.empty(R * M, N, dtype=a.dtype, device=a.device)
        )
        entries.append((a, b, out, M, N, K, bank_bytes, len(entries) * chunks))
        bank_bytes += _align(R * M * K * EB, 256)
    pusher = get_zero_pusher(group, bank_bytes, num_queues)
    if parts != "gemm":
        pusher.start()
        spec = tuple((e[3], e[5], e[6], e[7]) for e in entries)
        launch(
            pusher,
            {i: e[0].data_ptr() for i, e in enumerate(entries)},
            _ag_plan,
            spec,
            chunks,
            parts == "all",
        )
    bank_addr, epoch, dev = pusher.gemm_args(parts == "all")
    if parts != "comm":
        for a, b, out, M, N, K, off, base in entries:
            _require_module("collective_gemm").ag_gemm(
                a,
                b,
                out,
                bank_addr + off,
                pusher.flag_addr(rank, AG_FLAG_REGION) + base * 8,
                epoch,
                R,
                rank,
                chunks,
                bool(N <= 8192 if seg_swizzle < 0 else seg_swizzle),
                tile,
                **dev,
            )
    if parts != "gemm":
        pusher.join()
    outs = [None] * len(ops)
    for i, e in zip(order, entries):
        outs[i] = e[2]
    return outs


def zero_gemm_rs(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    parts: str = "all",
    wgrad: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """``reduce_scatter(a @ b.T)`` over ``group``: ``a`` ``[R * M, K]``, ``b`` ``[N, K]``, the result this
    rank's ``[M, N]`` rows of the sum. ``chunks`` copies per peer (``M`` a multiple of
    ``chunks * tile_m``; None picks ``default_rs_chunks``), each started by its engine as soon as the
    GEMM has finished that row chunk of every peer.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no waiting or counting
    (the received partials are whatever the bank holds), ``"comm"`` only the copies, not gated on the
    GEMM; either leaves ``out`` wrong.

    ``wgrad=(wa, wb, dw)`` (gfx950) also computes the weight gradient ``dw = wa.T @ wb``
    (``zero_gemm_wgrad``) in the op, between the tiles of the peers' rows, whose partials go out, and the
    own tiles, which wait for the peers' partials: it runs while the copies are in flight."""
    assert parts in ("all", "gemm", "comm")
    a, b = _check_operands(a, b)
    (rows, K), N = a.shape, b.shape[0]
    R, rank = group.size(), group.rank()
    assert rows % R == 0, f"a has {rows} rows, not a multiple of {R} ranks"
    M = rows // R
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    if chunks is None:
        chunks = default_rs_chunks(M, K, tile_m)
    assert M % (chunks * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert 1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, R * M * N * EB, num_queues)
    if parts != "gemm":
        pusher.start()
    bank_addr, epoch, dev = pusher.gemm_args(parts == "all")
    stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device) if R > 1 else None
    if parts != "gemm" and stage is not None:
        launch(
            pusher, {0: stage.data_ptr()}, _rs_plan, ((M, N, chunks, 0, 0),), tile_m, tile_n, parts == "all"
        )
    if parts != "comm":
        args = (
            a,
            b,
            out,
            stage,
            bank_addr,
            pusher.flag_addr(rank, RS_FLAG_REGION),
            pusher.counters(chunks).data_ptr() if parts == "all" else 0,
            epoch,
            R,
            rank,
            chunks,
            tile,
        )
        if wgrad is None:
            _require_module("collective_gemm").gemm_rs(*args, **dev)
        else:
            peer_tiles = (R - 1) * (M // tile_m) * ((N + tile_n - 1) // tile_n)
            if peer_tiles:
                _require_module("collective_gemm").gemm_rs(*args, first_tile=0, num_tiles=peer_tiles, **dev)
            zero_gemm_wgrad(wgrad[0], wgrad[1], out=wgrad[2])
            _require_module("collective_gemm").gemm_rs(*args, first_tile=peer_tiles, num_tiles=0, **dev)
    if parts != "gemm":
        pusher.join()
    return out


def zero_gemm_rs_group(
    ops: Sequence[Sequence[Optional[torch.Tensor]]],
    group: dist.ProcessGroup,
    *,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    parts: str = "all",
    wgrads: Optional[Sequence[Optional[Sequence[torch.Tensor]]]] = None,
    by_size: bool = True,
) -> list:
    """Several ``zero_gemm_rs`` over ``group`` as one op: ``ops`` a list of ``(a, b)`` or ``(a, b, out)``,
    each ``out = reduce_scatter(a @ b.T)`` (e.g. the MLA q and kv latent gradients); returns the outputs in
    the order of ``ops``. Every op's pushes are posted first (chained: none waits for the previous one's
    copies), then the tiles of the peers' rows of every op, then the weight gradients (``wgrads``: per op
    ``(wa, wb, dw)``, ``dw = wa.T @ wb``, or None), then the own tiles of every op, which wait for the
    peers' partials: every op's copies run behind every op's peer tiles. ``by_size`` takes the ops with
    the smallest outputs first. One epoch; each op its own bank offset, flags (after the earlier ops'
    chunks) and counter set. ``chunks`` per op (None: ``default_rs_chunks``)."""
    assert parts in ("all", "gemm", "comm")
    R, rank = group.size(), group.rank()
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    wgrads = list(wgrads) if wgrads is not None else [None] * len(ops)
    assert len(wgrads) == len(ops)
    order = list(range(len(ops)))
    if by_size:
        order.sort(key=lambda i: ops[i][0].shape[0] * ops[i][1].shape[0])
    entries, bank_bytes, base = [], 0, 0
    for i in order:
        a, b = _check_operands(ops[i][0], ops[i][1])
        (rows, K), N = a.shape, b.shape[0]
        assert rows % R == 0, f"a has {rows} rows, not a multiple of {R} ranks"
        M = rows // R
        ch = default_rs_chunks(M, K, tile_m) if chunks is None else chunks
        assert M % (ch * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {ch * tile_m}"
        out = ops[i][2] if len(ops[i]) > 2 and ops[i][2] is not None else None
        if out is None:
            out = torch.empty(M, N, dtype=a.dtype, device=a.device)
        stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device) if R > 1 else None
        entries.append(dict(a=a, b=b, out=out, stage=stage, M=M, N=N, K=K, ch=ch, off=bank_bytes, base=base))
        bank_bytes += _align(R * M * N * EB, 256)
        base += ch
    assert base <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION, f"{base} chunks in all"
    pusher = get_zero_pusher(group, bank_bytes, num_queues)
    if parts != "gemm":
        pusher.start()
    bank_addr, epoch, dev = pusher.gemm_args(parts == "all")
    if parts != "gemm" and R > 1:
        spec = tuple((e["M"], e["N"], e["ch"], e["off"], e["base"]) for e in entries)
        bufs = {slot: e["stage"].data_ptr() for slot, e in enumerate(entries)}
        launch(pusher, bufs, _rs_plan, spec, tile_m, tile_n, parts == "all")
    if parts != "comm":
        mod = _require_module("collective_gemm")
        for slot, e in enumerate(entries):
            e["args"] = (
                e["a"],
                e["b"],
                e["out"],
                e["stage"],
                bank_addr + e["off"],
                pusher.flag_addr(rank, RS_FLAG_REGION) + e["base"] * 8,
                pusher.counters(e["ch"], slot).data_ptr() if parts == "all" else 0,
                epoch,
                R,
                rank,
                e["ch"],
                tile,
            )
            e["peer_tiles"] = (R - 1) * (e["M"] // tile_m) * -(-e["N"] // tile_n)
        for e in entries:
            if e["peer_tiles"]:
                mod.gemm_rs(*e["args"], first_tile=0, num_tiles=e["peer_tiles"], **dev)
        for i in order:
            if wgrads[i] is not None:
                zero_gemm_wgrad(wgrads[i][0], wgrads[i][1], out=wgrads[i][2])
        for e in entries:
            mod.gemm_rs(*e["args"], first_tile=e["peer_tiles"], num_tiles=0, **dev)
    if parts != "gemm" and R > 1:
        pusher.join()
    outs = [None] * len(ops)
    for i, e in zip(order, entries):
        outs[i] = e["out"]
    return outs


def zero_a2a_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    stagger: Optional[bool] = None,
    parts: str = "all",
    wgrad: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """``all_to_all(a) @ b.T`` over ``group`` (Ulysses: attention output over the full sequence for this
    rank's heads -> o_proj on this rank's sequence): ``a`` ``[R * M, K]`` per rank, row block ``d`` bound
    for rank ``d``; ``b`` ``[N, R * K]`` with rank ``src``'s columns at ``src * K``. The result ``[M, N]``
    is ``A @ b.T`` where ``A``'s columns ``[src * K, (src + 1) * K)`` are rank ``src``'s rows
    ``[rank * M, (rank + 1) * M)``. ``chunks`` pieces per peer (``chunks <= M / tile_m``, uneven when
    it does not divide it; ``K`` a multiple of ``tile_k``; None picks ``default_a2a_gemm_chunks``).
    ``stagger`` (None: as ``default_a2a_gemm_chunks`` decides) has chunk ``c``'s tiles visit the peers from
    ``rank + 1 + c % (R - 1)`` on and each link send its pieces one after the other in that order of
    need, so a tile's peer segments arrive one K step apart rather than all at the end (``chunks`` a
    multiple of ``R - 1``).

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no waiting (the peers'
    columns are whatever the bank holds), ``"comm"`` only the pushes, ``"nowait"`` both with no waiting
    (what the overlap costs without the dependencies); all but ``"all"`` leave ``out`` wrong.

    ``wgrad=(x, dw)`` (gfx950) also computes the weight gradient ``dw = A.T @ x`` (``x`` ``[M, Nx]``, ``dw``
    ``[R * K, Nx]``; ``K`` a multiple of 256) in the op, after the GEMM: one ``zero_gemm_wgrad`` over the
    segments of ``A`` (this rank's rows of ``a``, the peers' in the bank)."""
    assert parts in ("all", "gemm", "comm", "nowait")
    assert a.dtype == b.dtype == torch.bfloat16 and a.dim() == b.dim() == 2
    a, b = a.contiguous(), b.contiguous()
    R, rank = group.size(), group.rank()
    (rows, K), N = a.shape, b.shape[0]
    assert rows % R == 0 and b.shape[1] == R * K, f"a {tuple(a.shape)}, b {tuple(b.shape)}, {R} ranks"
    M = rows // R
    tile = _tile(tile, group_m)
    if chunks is None:
        chunks = default_a2a_gemm_chunks(M, N, K, tile, R)
    if stagger is None:
        stagger = _a2a_gemm_stagger_chunks(M, N, K, tile, R) > 0 and chunks % (R - 1) == 0
    stagger = stagger and R > 1  # the order of the peers' segments; one rank has none
    blocks = M // tile[0]
    even = blocks % chunks == 0
    assert 1 <= chunks <= min(blocks, MAX_CHUNKS) and R * MAX_CHUNKS <= FLAGS_PER_REGION, f"chunks={chunks}"
    assert even or -(-blocks // chunks) * tile[0] * K * EB <= _max_copy_bytes(), (
        "uneven pieces above one COPY_LINEAR"
    )
    assert not stagger or chunks % (R - 1) == 0, f"stagger needs chunks a multiple of {R - 1}"
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, R * M * K * EB, num_queues)
    if parts != "gemm":
        pusher.start()
        launch(pusher, {0: a.data_ptr()}, _a2a_plan, M, K, chunks, tile[0], bool(stagger), parts == "all")
    bank_addr, epoch, dev = pusher.gemm_args(parts == "all")
    if parts != "comm":
        _require_module("collective_gemm").a2a_gemm(
            a,
            b,
            out,
            bank_addr,
            pusher.flag_addr(rank, A2A_GEMM_FLAG_REGION),
            epoch,
            R,
            rank,
            chunks,
            bool(stagger),
            tile,
            **dev,
        )
        if wgrad is not None:
            x, dw = wgrad
            assert dw.shape[0] == R * K and x.shape[0] == M, f"wgrad x {tuple(x.shape)}, dw {tuple(dw.shape)}"
            rows = pusher.ws.bank(pusher.epoch, R * M, K)  # rank src's rows of this rank at row src * M
            segs = [(a if s == rank else rows)[s * M : (s + 1) * M] for s in range(R)]
            zero_gemm_wgrad(segs, x, out=dw)
    if parts != "gemm":
        pusher.join()
    return out


def zero_gemm_a2a(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    parts: str = "all",
    wgrad: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """``all_to_all(a @ b.T)`` over ``group`` (Ulysses: qkv_proj on this rank's sequence -> the full
    sequence for this rank's heads): ``a`` ``[M, K]`` per rank, ``b`` ``[R * N, K]`` whose row block ``d``
    makes the columns bound for rank ``d``. The result ``[R * M, N]`` holds rank ``src``'s
    ``(a @ b.T)[:, rank * N:(rank + 1) * N]`` at row ``src * M``. ``chunks`` copies per peer (``M`` a
    multiple of ``chunks * tile_m``; None picks ``default_gemm_a2a_chunks``), each moved as soon as the
    sender's GEMM has finished that row chunk of every peer's columns: pulled by the receiver (gfx1250),
    or pushed into the receiver's bank and copied out of it there (gfx950).

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no counting and no
    receiving, ``"comm"`` only the copies, not gated on the GEMM, ``"nowait"`` both, the copies not gated
    (what the overlap costs without the dependencies); all but ``"all"`` leave ``out`` wrong.

    ``wgrad=(wa, wb, dw)`` (gfx950) also computes the weight gradient ``dw = wa.T @ wb``
    (``zero_gemm_wgrad``) in the op, after the GEMM, while the copies of its last chunks are in flight."""
    assert parts in ("all", "gemm", "comm", "nowait")
    a, b = _check_operands(a, b)
    R, rank = group.size(), group.rank()
    M, NR = a.shape[0], b.shape[0]
    assert NR % R == 0, f"b has {NR} rows, not a multiple of {R} ranks"
    N = NR // R
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    if chunks is None:
        chunks = default_gemm_a2a_chunks(M, tile_m)
    assert M % (chunks * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert 1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, (R - 1) * M * N * EB, num_queues)
    if parts != "gemm":
        pusher.start()
    _, epoch, dev = pusher.gemm_args(parts == "all")
    # gfx1250: the receivers pull (an engine reads a peer at link speed there). gfx950: an engine reads a
    # peer slowly and the reads slow the GEMMs beside them, so the senders push and the receivers copy
    # out of their own banks (two copies, the second local).
    push = _arch() == "gfx950"
    if R == 1:
        stage = None
    elif push:
        # peer d's columns, pushed into slot (rank - d - 1) % R of d's bank
        stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device)
    else:
        # peer d's columns at slot (d - rank - 1) % R of the bank; peers read it until they finish this call
        # (gfx1250 waiting: bank 0, the kernel picks the call's)
        stage = pusher.ws.bank(0 if dev else pusher.epoch, (R - 1) * M, N)
    if parts != "gemm" and stage is not None:
        tiles_per_chunk = (R - 1) * (M // chunks // tile_m) * ((N + tile_n - 1) // tile_n)
        gate = tiles_per_chunk if parts == "all" else 0
        bufs = {"out": out.data_ptr(), "stage": stage.data_ptr()}
        launch(pusher, bufs, _gemm_a2a_plan, M, N, chunks, gate, push)
    if parts != "comm":
        _require_module("collective_gemm").gemm_a2a(
            a,
            b,
            out,
            stage,
            pusher.counters(chunks).data_ptr() if parts == "all" else 0,
            R,
            rank,
            chunks,
            tile,
            **dev,
        )
        if wgrad is not None:
            zero_gemm_wgrad(wgrad[0], wgrad[1], out=wgrad[2])
    if parts != "gemm":
        pusher.join()
    return out


# ---- the plans of the collective GEMMs' posts (primus_turbo.pytorch.kernels.zero.plan) ----


def _ag_plan(r: int, R: int, entries: tuple, chunks: int, wait: bool) -> Plan:
    """``zero_ag_gemm(_group)``: per op ``i`` (``entries[i] = (M, K, bank offset, first flag chunk)``, rows
    from buffer ``i``) each chunk of rank ``r``'s rows to every peer's bank, chained after the first op;
    ``wait``: the GEMM tiles of a chunk of rank ``src``'s rows wait for its flag and read it from the bank."""
    plan = Plan(r, R)
    for i, (M, K, off, base) in enumerate(entries):
        cb = M // chunks * K * EB
        plan.push(
            src=buf(i, r),
            src_peer_stride=0,
            chunk_bytes=cb,
            chunks=chunks,
            dst_off=off + r * M * K * EB,
            region=AG_FLAG_REGION,
            flag_chunk=base,
            chain=i > 0,
            signal=i == len(entries) - 1,
        )
        if wait:
            for c in range(chunks):
                for src in plan.peers:
                    plan.step(
                        f"ag_gemm {i} tiles of rank {src}'s chunk {c}",
                        waits=[flag(r, AG_FLAG_REGION, src * MAX_CHUNKS + base + c)],
                        reads=[(bank(r, off + src * M * K * EB + c * cb), cb)],
                    )
    return plan


def _rs_plan(r: int, R: int, entries: tuple, tile_m: int, tile_n: int, wait: bool) -> Plan:
    """``zero_gemm_rs(_group)``: per op ``slot`` (``entries[slot] = (M, N, chunks, bank offset, first flag
    chunk)``, peer partials staged in buffer ``slot``) each row chunk of every peer's partial to that peer's
    bank, chained after the first op; ``wait``: once the GEMM's peer tiles of the chunk have bumped its
    counter (set ``slot``), and the own tiles of a chunk wait for each peer's partial and read it."""
    plan = Plan(r, R)
    for slot, (M, N, ch, off, base) in enumerate(entries):
        cr = M // ch
        cb = cr * N * EB
        plan.push(
            src=buf(slot, r),
            src_peer_stride=M * N * EB,
            chunk_bytes=cb,
            chunks=ch,
            dst_off=off + r * M * N * EB,
            region=RS_FLAG_REGION,
            counter_add=(R - 1) * (cr // tile_m) * -(-N // tile_n) if wait else 0,
            flag_chunk=base,
            chain=slot > 0,
            counter_slot=slot,
            signal=slot == len(entries) - 1,
        )
        if wait:
            for c in range(ch):
                plan.step(
                    f"gemm_rs {slot} peer tiles of chunk {c}",
                    writes=[(buf(slot, r, j * M * N * EB + c * cb), cb) for j in range(R - 1)],
                    produces=[counter(r, ch, slot) + 8 * c],
                )
                for src in plan.peers:
                    plan.step(
                        f"gemm_rs {slot} own tiles of chunk {c}, rank {src}'s partial",
                        waits=[flag(r, RS_FLAG_REGION, src * MAX_CHUNKS + base + c)],
                        reads=[(bank(r, off + src * M * N * EB + c * cb), cb)],
                    )
    return plan


def _a2a_plan(r: int, R: int, M: int, K: int, chunks: int, tile_m: int, stagger: bool, wait: bool) -> Plan:
    """``zero_a2a_gemm``: row block ``p`` of ``a`` (buffer 0) to peer ``p``'s bank in ``chunks`` pieces (whole
    ``tile_m`` blocks each, uneven when they do not split evenly; ``stagger``: each link's pieces in the
    receiver's order of need); ``wait``: the GEMM tiles of a chunk wait for each peer's piece and read it."""
    plan = Plan(r, R)
    block, blocks = M * K * EB, M // tile_m
    even = blocks % chunks == 0
    cb = block // chunks if even else tile_m * K * EB
    plan.push(
        src=0,
        src_peer_stride=0,
        chunk_bytes=cb,
        chunks=chunks,
        dst_off=r * block,
        region=A2A_GEMM_FLAG_REGION,
        srcs=[buf(0, r, p * block) for p in plan.peers],
        blocks=0 if even else blocks,
        # the receiver p sees this rank at offset (r - p) % R, needed first by its chunks c with
        # c % (R - 1) == that offset - 1
        order_rot=[(r - p) % R - 1 for p in plan.peers] if stagger else None,
    )
    if wait:
        for c in range(chunks):
            if even:
                off, size = c * cb, cb
            else:
                b0, b1 = -(-c * blocks // chunks), -(-(c + 1) * blocks // chunks)
                off, size = b0 * cb, (b1 - b0) * cb
            for src in plan.peers:
                plan.step(
                    f"a2a_gemm tiles of chunk {c}, rank {src}'s columns",
                    waits=[flag(r, A2A_GEMM_FLAG_REGION, src * MAX_CHUNKS + c)],
                    reads=[(bank(r, src * block + off), size)],
                )
    return plan


def _gemm_a2a_plan(r: int, R: int, M: int, N: int, chunks: int, gate: int, push: bool) -> Plan:
    """``zero_gemm_a2a``: once the GEMM's tiles have bumped a row chunk's counter by ``gate`` (0: at once),
    gfx1250 raises the chunk's flag on every peer and each receiver pulls the piece from the sender's bank
    (where the GEMM staged it) into ``out``; ``push`` (gfx950) pushes the piece from buffer ``stage`` into
    the receiver's bank, which the receiver copies into ``out``."""
    plan = Plan(r, R)
    peers = plan.peers
    block, cb = M * N * EB, M // chunks * N * EB
    dsts = [buf("out", r, p * block) for p in peers]
    if push:
        plan.push(
            src=0,
            src_peer_stride=0,
            chunk_bytes=cb,
            chunks=chunks,
            dst_off=0,
            region=GEMM_A2A_FLAG_REGION,
            counter_add=gate,
            srcs=[buf("stage", r, j * block) for j in range(R - 1)],
            dst_offs=[(r - p - 1) % R * block for p in peers],
            defer=True,
        )
        srcs = [bank(r, j * block) for j in range(R - 1)]
        plan.pull(
            chunk_bytes=cb, chunks=chunks, srcs=srcs, dsts=dsts, region=GEMM_A2A_FLAG_REGION, local=True
        )
        staged = [buf("stage", r, j * block) for j in range(R - 1)]
    else:
        plan.notify(chunks=chunks, region=GEMM_A2A_FLAG_REGION, counter_add=gate, defer=True)
        srcs = [bank(p, (r - p - 1) % R * block) for p in peers]
        plan.pull(chunk_bytes=cb, chunks=chunks, srcs=srcs, dsts=dsts, region=GEMM_A2A_FLAG_REGION)
        staged = [bank(r, j * block) for j in range(R - 1)]
    if gate:
        for c in range(chunks):
            plan.step(
                f"gemm_a2a tiles of chunk {c}",
                writes=[(s + c * cb, cb) for s in staged],
                produces=[counter(r, chunks) + 8 * c],
            )
    return plan
