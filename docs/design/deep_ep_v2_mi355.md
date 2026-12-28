# DeepEP V2 on MI355X (gfx950)

## Overview

DeepEP V2's intranode kernels ([DeepEP V2 on MI455X](deep_ep_v2_mi455.md)) also run on gfx942 / gfx950,
where the GPU has no TDM: rows move through VGPRs. V1 stays the version these GPUs run; V2 is selected
there through the `intranode_backend` argument of `Buffer` (or `set_buffer_global_config` /
`DeepEPTokenDispatcher`, see [DeepEP](../features/deep_ep.md#summary)). It is tested on gfx950 only.
This page covers what differs from gfx1250.

### Key points

- **Same kernels** — one source with a compile-time `USE_TDM` switch; on gfx1250 the kernels compile to
  the same ISA as before.
- **Register copy** — a warp moves a row in 1 KiB pieces to the peers and in 8 KiB pieces out of its own
  heap.
- **Rows copied as they land** — without TDM a received row has its own flag, so a channel copies each
  row out as soon as it is there instead of after the whole stream.
- **SDMA path (on by default with V2)** — the rows of the combine and of the dispatch to the other ranks
  move with the GPU's SDMA engines instead of the CUs, each by its own switch of `V2SdmaConfig`; a V2
  buffer on gfx950 without `v2_sdma` turns both on (`V2SdmaConfig(1024, 512)`), and falls back to the CUs
  with a warning where the queues cannot be made. `V2SdmaConfig(0, 0)` turns both off, and then the
  kernels are unchanged. V2 itself stays opt-in on gfx950 (`intranode_backend="v2"`; the default is `v1`).
- **On par with V1** — on the CUs (`V2SdmaConfig(0, 0)`), at EP8 on the DeepSeek-V3 shape, V2 combine is
  9-16% faster than V1 at 32-128 CUs; dispatch is within 3% of V1.

## Background

On gfx1250 V2 stages rows through LDS with TDM loads and stores. gfx942 / gfx950 have no TDM, and the
kernel's non-TDM path (`USE_TDM = False`) had not run on them: `FlyDSLIntranodeV2Runtime` refused it.
Running V2 there lets the same tests cover both GPUs and is the base of the SDMA work on MI355X.

## Core Design

### 1. Copies without TDM

- **To the peers**: one warp per token loads its row once and stores it to every rank it goes to
  (`_fanout_row`), `ArchTraits.v2_copy_piece_bytes` at a time: 1 KiB on gfx9, where `vmcnt` counts loads
  and stores together and a small piece keeps a warp streaming; 8 KiB on gfx1250, which does not use it.
- **Out of the heap**: `RECV_COPY_PIECE_BYTES` (8 KiB), since a warp there only waits for local stores and
  a larger piece keeps more loads in flight.

### 2. Row flags (`ROW_FLAGS = not USE_TDM`)

With TDM a channel learns from each source's tail how many rows have landed. Without TDM the copy out of
the heap would then run after the channel's own send, which already keeps the links busy. Instead:

- a sender raises a row's flag on the peer, an int32 in a region of its own (`DISPATCH_FLAGS_OFFSET`,
  4 MiB, one word per received row), to the call's epoch once the row and its metadata slot have landed
  (`wait_mem_all` first);
- the channel start offsets carry the epoch as well, so a receiver knows each source's rows of the
  channel before any tail;
- in a channel of one tile (1024 tokens), every warp, done sending, claims rows from per-source counters in
  LDS and copies each one as its flag comes up (`_drain_received`); a channel of more tiles waits for the
  tails as with TDM;
- a receiver clears every flag it consumes, so all flags are 0 when a dispatch starts and an 11-bit epoch
  that wraps cannot match a stale one.

The flags cannot live in the metadata slot: the slots move with every call's row stride (the row bytes
plus a metadata slot sized by the top-k and the scales), so a slot's first word may hold the payload of an
earlier call, which matches the epoch about once every 4096 rows.

### 3. The metadata slot on wave64

The metadata slot is whole 128-byte lines, written and read a word a lane. A wave64 pass covers 256
bytes, so the passes round up (`_meta_steps`) and the stores of the last one stop at the slot's end.

### 4. SDMA path

The kernels write SDMA packets into user-mode queues and ring their doorbells themselves; the host only
creates the queues.

- **Queues**: one process-level pool per device and set of peers
  (`csrc/kernels/deep_ep/v2_sdma_queues.cu`, built on Zero's `sdma::SdmaQueue`), queue `p` to the
  `p`-th peer, each with a 4 MiB ring on the even SDMA engine KFD recommends for the link to that peer
  (`RecSdmaEngIdMask`; a doorbell a kernel writes does not start the queues of an odd engine). The ring
  is larger than the 2 MiB block ROCr suballocates from, so it is a GPU mapping of its own, as KFD
  requires of a ring. A gfx950 build carries the pool together with Zero, which links the KFD thunk;
  without it the build warns and leaves both out, after which a passed `v2_sdma` raises and the
  default falls back to the CUs.
- **Packets**: SDMA 4.x `COPY_LINEAR` (7 dwords) and `FENCE` (4 dwords), written tightly packed with
  system-scope stores (`sdma.py`, `ArchTraits.sdma_packets = "sdma4"`). Warp `p` of block 0 is the only
  producer of queue `p` and one kernel at a time posts on a pool, so a queue needs no reservation: a launch
  from another stream than the pool's last one first waits for that stream.
- **Combine**: the rows for a peer and their slots there are consecutive, so a chunk of
  `combine_chunk_rows` rows (1024) is one copy of the rows, one of their top-k weights
  and a fence raising the chunk's first flag, which the reducers wait for. Every warp reduces.
- **Dispatch**: the driving warp walks the tokens 64 at a time and writes one copy per routed row into its
  slot on the peer; every `dispatch_chunk_rows` rows a fence raises our landed count there. The blocks
  still write the metadata slots and raise the row flags, without the rows;
  a receiver copies a row out once the landed count has passed it and its flag is up, whatever the
  channel's tiles.
- **Completion**: each push ends with a fence of a sent mark of our own, which the kernel waits for before
  it ends, so its inputs may be reused.

## Performance

### Test Configuration

- **Device:** 8 × MI355X (`gfx950`) of one node (EP8)
- **Shape:** 8192 tokens per rank, hidden 7168 bf16, top-8 of 128 experts, uniform routing
- **Stack:** `rocm/primus:v26.9` (torch 2.16 with ROCm 10.2), FlyDSL 0.3.4.1
- **Timing:** a 512 MB L2 flush before every iteration, the slowest rank of each iteration, median of 30
  iterations, mean of 3 rounds; `Buffer` interface with `PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM=1`

### V2 and V1

µs at 32 / 64 / 128 CUs. "dispatch" includes the notify and its host wait; "cached" reuses the handle.

| | dispatch | cached dispatch | combine |
|---|---|---|---|
| V1 | 2139 / 1839 / 1801 | 2050 / 1780 / 1744 | 2165 / 1881 / 1818 |
| V2 | 2126 / 1885 / 1775 | 2022 / 1790 / 1698 | 1905 / 1705 / 1536 |

### V2 on the CUs and on SDMA

Same shape and timing, another session; the mean of two runs of each, in ABBA order, µs at 32 / 64 /
128 CUs, with the change against the CUs.

| | dispatch | cached dispatch | combine |
|---|---|---|---|
| V2, CUs (`V2SdmaConfig(0, 0)`) | 2107 / 1888 / 1786 | 2007 / 1782 / 1695 | 1912 / 1706 / 1540 |
| V2, combine on SDMA (`V2SdmaConfig(1024, 0)`) | 2105 / 1888 / 1785 | 2006 / 1781 / 1696 | 1467 / 1451 / 1461 (-23.2 / -14.9 / -5.2%) |
| V2, both on SDMA (`V2SdmaConfig(1024, 512)`, the default) | 2082 / 1782 / 1640 (-1.2 / -5.6 / -8.2%) | 2006 / 1715 / 1577 (0.0 / -3.7 / -7.0%) | 1467 / 1451 / 1459 (-23.3 / -15.0 / -5.3%) |

Other shapes, the default (`V2SdmaConfig(1024, 512)`) against the CUs (`V2SdmaConfig(0, 0)`), the same timing
in ABBA order, change at 32 / 64 / 128 CUs:

| shape | dispatch | cached dispatch | combine |
|---|---|---|---|
| EP8, 4096 tokens | -0.0 / -4.0 / -6.3% | +1.8 / -2.3 / -5.4% | -17.5 / -11.8 / -2.3% |
| EP8, 8192 tokens | -1.4 / -5.6 / -8.2% | -0.1 / -3.6 / -6.9% | -23.2 / -15.0 / -5.5% |
| EP8, 16384 tokens | -2.2 / -4.6 / -6.9% | -0.8 / -3.2 / -5.8% | -24.7 / -16.5 / -6.8% |
| EP8, 8192 tokens, hidden 4096 | -1.6 / -3.6 / -5.6% | +2.6 / -0.9 / -3.4% | -23.4 / -13.9 / -3.3% |
| EP4, 8192 tokens | -3.6 / -5.0 / -6.0% | -3.8 / -3.9 / -5.5% | -9.8 / -6.5 / -7.4% |

## Implementation Map

| Component | File |
| --- | --- |
| Copy pieces (`v2_copy_piece_bytes`) | `primus_turbo/flydsl/deep_ep/arch.py` |
| Row flags, `_drain_received`, `_meta_to_outputs`, `_meta_steps`, `DISPATCH_FLAGS_OFFSET` | `primus_turbo/flydsl/deep_ep/intranode_v2_kernel.py` |
| The one-time warning when V2 runs on gfx942 / gfx950 | `primus_turbo/pytorch/deep_ep/flydsl_intranode.py` |
| SDMA queue pool, engine choice | `csrc/kernels/deep_ep/v2_sdma_queues.cu`, `primus_turbo/pytorch/deep_ep/v2_sdma.py` |
| SDMA packets, ring cursor, `ArchTraits.sdma_packets` | `primus_turbo/flydsl/deep_ep/sdma.py`, `primus_turbo/flydsl/deep_ep/arch.py` |
| KFD thunk link of a gfx950 build (with Zero) | `setup.py` (`zero_link_args`, `v2_sdma_queues_enabled`) |
| Tests (V1 and V2 on every GPU, channels of several tiles, SDMA against the CU path) | `tests/pytorch/deep_ep/test_intranode.py` |

## Expert-major receive layout on MI355X

For BF16 top-8 training with known per-rank capacity, pass the same upper
bound to the V2 dispatcher on all ranks:

```python
from primus_turbo.pytorch.modules.moe.token_dispatcher import DeepEPTokenDispatcher

dispatcher = DeepEPTokenDispatcher(
    256, 8, ep_group, deepep_intranode_backend="v2", deepep_v2_max_tokens=8192
)
rows, counts, weights = dispatcher.token_dispatch(x, probs, indices=indices)
# Apply weights exactly once in the local experts.
out = dispatcher.token_combine(local_experts(rows, counts, weights))
```

The limit is the largest input on any rank, not a promise of identical input
lengths. Each dispatch publishes the local length, including zero. Ranks may
change lengths between steps. Each received token has one V2 slot at
`source_rank * max_tokens + token`. One copy crosses the link even if the
token selects several experts on the same peer. As SDMA progress arrives,
the wait expands the row directly to its expert destinations. The return
path posts reduced rows as chunks become ready. The backward pass replays
the same placement and returns both activation and probability gradients.

Before dispatch, a block checks the token bound and expert indices, then
exchanges an error bit with each peer in the V2 control region. A rejected
call consumes a validation tag but no dispatch epoch. The two validation
banks alternate so even consecutive rejected calls cannot overwrite an
unread result. All ranks must still enter each operation in the same order.

The V2 translation unit shares the ZeroEP device algorithms. It specializes
peer numbering for V2 queues, uses the V2 heap stride and a single combine
region, and publishes host counts with the receive size. It does not create
a ZeroEP pool. Each dispatcher owns its heap, routing state and partials.
The device queues are shared and ordered through V2. Budget for these
allocations per live dispatcher. At EP8, hidden 7168 and 8192 tokens, the
partial buffer alone needs about 898 MiB per GPU.

Use a gfx950 build with the KFD thunk, one host, EP2/4/8, TP1, the current
stream, top-8 with distinct valid expert indices, 8 to 1024 experts evenly
divided over ranks, and a fixed hidden size divisible by 64 up to 16384.
The upper bound is 1 to 16384 tokens. Use the default MI355X SDMA settings.
All ranks must agree on protocol, model configuration and training mode
and stay within the limit. Finish combine and, when training, backward
before reusing an instance. Keep instances alive until the group has
finished. No graph capture, activation recomputation, overlapping routes
on one instance, quantization, capacity dropping or padding. Leave the
argument unset for the separate permute path.
