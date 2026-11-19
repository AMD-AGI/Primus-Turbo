# DeepEP V2 on MI355X (gfx950)

## Overview

DeepEP V2's intranode kernels ([DeepEP V2 on MI455X](deep_ep_v2_mi455.md)) also run on gfx942 / gfx950,
where the GPU has no TDM: rows move through VGPRs. V1 stays the version these GPUs run; V2 is selected
there only through the test-only `intranode_backend` argument of `Buffer`, for the tests and the
benchmarks. It is tested on gfx950 only. This page covers what differs from gfx1250.

### Key points

- **Same kernels** — one source with a compile-time `USE_TDM` switch; on gfx1250 the kernels compile to
  the same ISA as before.
- **Register copy** — a warp moves a row in 1 KiB pieces to the peers and in 8 KiB pieces out of its own
  heap.
- **Rows copied as they land** — without TDM a received row has its own flag, so a channel copies each
  row out as soon as it is there instead of after the whole stream.
- **SDMA, opt-in** — `PRIMUS_TURBO_DEEPEP_V2_SDMA=1` hands the combine's transfers to the GPU's SDMA
  engines, `PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH=1` also the dispatch's; outputs stay bit-identical, and
  at 32 CUs the SDMA combine is faster than the CU combine at 128 (1468 against 1539 µs).
- **On par with V1** — at EP8 on the DeepSeek-V3 shape, V2 combine is 9-16% faster than V1 at 32-128
  CUs; dispatch is within 3% of V1.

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

### 4. SDMA (opt-in, gfx950)

A V2 kernel spends most of its CUs copying rows over XGMI, which the SDMA engines can do on their own.
With `PRIMUS_TURBO_DEEPEP_V2_SDMA=1` the combine pushes each peer's rows through an SDMA queue to that peer;
with `PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH=1` as well, the dispatch sends its rows the same way. Both are
read when the runtime is created; with both off, the kernels compile to the same LLVM IR as without SDMA.

- **Queues** (`deep_ep.SdmaQueues`, C++, `csrc/pytorch/deep_ep/sdma_queue.cpp`): one KFD SDMA queue per peer,
  created with hsakmt on the even engine KFD recommends for the XGMI link (a doorbell written by a kernel
  does not start the queues of odd engines), with a 256 KiB uncached ring. `SdmaQueues` exposes the ring,
  read and write pointers and doorbell of each queue to the kernels. The queues of a device are one set per
  process, shared by every `Buffer`, since KFD gives each engine only a few user queues across all
  processes. `_C` is built with them only when ROCm has `libhsakmt.a` and `hsakmt/hsakmt.h`, as rocSHMEM
  is found (`tools/build_utils.py`); without them, setting the variable raises.
- **Packets** (`primus_turbo/flydsl/deep_ep/sdma.py`): a lane writes COPY_LINEAR (7 dwords) and FENCE (4
  dwords) packets back to back; the engine executes zero-dword padding as one-dword NOPs of about 2 µs each,
  so packets are only padded at the ring's end. Any number of producers share a queue, as in rocSHMEM's
  anvil: a producer reserves ring bytes with a compare-and-swap on a reserve cursor, writes its packets, and
  publishes them once the committed cursor reaches its start. The cursors and the sent marks are uncached
  memory, since concurrent kernels may run on different XCDs.
- **Combine**: warp `p` of block 0 drives the queue to the `p`-th peer. A peer's rows are consecutive in
  `x` and so are their slots on the peer, so every `PRIMUS_TURBO_DEEPEP_V2_SDMA_CHUNK_ROWS` rows (1024) are
  one copy of the rows, one of their top-k weights (a region of its own in the receive area under SDMA)
  and a fence that raises the chunk's first flag. All warps reduce, as without SDMA. The kernel ends once
  a fence of its own queue says the engine has read every row.
- **Dispatch**: the same warps walk the tokens 64 at a time and write one copy per row routed to the peer
  into the row's slot there; every `PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH_CHUNK_ROWS` rows (512) a fence
  raises this rank's landed count on the peer (`DISPATCH_LANDED_OFFSET`). The blocks still write the
  metadata slots and raise the row flags, without the rows. A receiver copies a row out once the count has
  passed it and its flag is up, in every channel, whatever its tiles.
- **Limits**: gfx950 only (`_SDMA_ARCHS`; gfx942 parts differ in their engines). At 8192 tokens a rank the
  transfer is bound by the links: about 61 GB/s per peer for each engine.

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

### SDMA

µs at 32 / 64 / 128 CUs, same configuration, the three rows measured together; "CU" is V2 without SDMA.

| | dispatch | cached dispatch | combine |
|---|---|---|---|
| CU | 2106 / 1887 / 1786 | 2012 / 1780 / 1694 | 1912 / 1705 / 1539 |
| `PRIMUS_TURBO_DEEPEP_V2_SDMA=1` | 2109 / 1886 / 1786 | 2015 / 1781 / 1695 | 1468 / 1452 / 1460 |
| also `PRIMUS_TURBO_DEEPEP_V2_SDMA_DISPATCH=1` | 2088 / 1789 / 1645 | 2009 / 1722 / 1581 | 1469 / 1456 / 1463 |

## Implementation Map

| Component | File |
| --- | --- |
| Copy pieces (`v2_copy_piece_bytes`) | `primus_turbo/flydsl/deep_ep/arch.py` |
| Row flags, `_drain_received`, `_meta_to_outputs`, `_meta_steps`, `DISPATCH_FLAGS_OFFSET` | `primus_turbo/flydsl/deep_ep/intranode_v2_kernel.py` |
| The one-time warning when V2 runs on gfx942 / gfx950 | `primus_turbo/pytorch/deep_ep/flydsl_intranode.py` |
| SDMA queues (C++) and their binding | `csrc/pytorch/deep_ep/sdma_queue.{hpp,cpp}`, `csrc/pytorch/bindings_pytorch.cpp` |
| hsakmt discovery and link flags | `tools/build_utils.py`, `setup.py` |
| SDMA packets, reserve / commit, waits | `primus_turbo/flydsl/deep_ep/sdma.py` |
| SDMA combine and dispatch (`_sdma_push`, `_sdma_dispatch_push`) | `primus_turbo/flydsl/deep_ep/intranode_v2_kernel.py` |
| The process-wide queue set (`_SharedSdmaQueues`) | `primus_turbo/pytorch/deep_ep/flydsl_intranode.py` |
| Tests (V1 and V2 on every GPU, channels of several tiles, SDMA against the CU path) | `tests/pytorch/deep_ep/test_intranode.py` |

## Acknowledgements

- [**rocSHMEM**](https://github.com/ROCm/rocSHMEM) (AMD, MIT License) — the multi-producer SDMA queue protocol
  (its `anvil` queues) and the optional hsakmt discovery follow it.
