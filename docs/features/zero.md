# Zero

## Summary

Zero moves the communication of distributed training onto the SDMA copy engines of AMD GPUs, so that
compute units stay on compute. The GPU posts the copies itself: kernels write SDMA packets into
user-mode queues (created through the KFD thunk, `libhsakmt`) and ring the doorbells, and copies and
compute synchronize through flags in memory, with no host round trip and no copy kernels on the CUs.
(The name is unrelated to DeepSpeed's ZeRO.)

Zero is a family of modules over one shared SDMA layer:

| Module | What it provides | gfx1250 (MI455X) | gfx950 (MI355X) | Status |
| --- | --- | --- | --- | --- |
| common | user-mode SDMA queues and packets, the gfx1250 queue registry, system-scope sync | yes | yes | available |
| [ZeroEP](#zeroep) | MoE expert-parallel dispatch, replay and combine through a shared staging pool (`ZeroEPPool`) | yes | yes | available |
| [Zero collectives](#zero-collectives) | standalone all-gather, reduce-scatter, all-reduce, all-to-all; the SDMA pusher and workspace the fused ops share | yes | pusher only | available |
| [Zero GEMM](#zero-gemm) | the Zero GEMM tile (HipKittens-based, HIP) and its split-K weight gradient | GEMM | GEMM, weight gradient | available |
| Zero collective GEMMs | fused AG+GEMM, GEMM+RS, A2A+GEMM, GEMM+A2A and their group variants | yes | yes | planned |

Modules depend on `common` and on each other only downward: collective GEMMs on collectives and the
GEMM, the others on `common` alone. No module is available on gfx942.

All Zero modules run on one node, one process per GPU, with `HSA_ENABLE_SDMA=0` (ROCr's own copies
would share the engines and stall Zero's).

## Layout

```
csrc/kernels/zero/
  common/   arch/ (arch.cuh, target.h, gfx1250/, gfx950/)   wave width, store waits, the ordering
                                                           around a doorbell, engine-row accesses
            sdma/ (sdma_queue.cuh, registry.cuh, ring.cuh,  user-mode SDMA queues, the gfx1250 queue
                   gfx1250/packets.cuh, gfx950/packets.cuh) registry, packet encodings
            sync/sys_sync.cuh                               system-scope flag loads, stores, waits
  ep/       ZeroEP kernels (see ZeroEP below)
  collective/  the collective poster and the reduce (see Zero collectives below)
  gemm/     the GEMM tile and the weight gradient (see Zero GEMM below)
  <module>/ one directory per module; what the two archs do differently is under <module>/<arch>/
csrc/include/primus_turbo/zero_*.h                          C++ APIs
csrc/pytorch/zero_*/                                        primus_turbo.pytorch._C.zero_* bindings
```

`common/` holds what the modules share and nothing protocol-specific: queues, packets, the engines'
memory ordering. Flag layouts, slots and generations belong to the module that uses them.

## Build

Zero is part of `libprimus_turbo_kernels.so` and `primus_turbo.pytorch._C`, built by the top-level
`setup.py` like every other kernel. A build compiles it for one architecture (`zero_arch()` in
`setup.py`, and `common/arch/target.h` from the `PRIMUS_TURBO_<ARCH>` defines): gfx1250 when
`GPU_ARCHS` lists it, else gfx950; a gfx942-only build has no Zero. Sources under a `gfx1250/` or
`gfx950/` directory of `csrc/kernels/zero` build for that architecture only, and in a build for more
architectures the device passes of the others compile no Zero code. `BUILD_ZERO_BACKEND` gates the
torch entry points on it.

Zero links the static `libhsakmt.a` of ROCm (symbols hidden) with `libdrm`, `libdrm_amdgpu` and
`libnuma`. A gfx1250 build without them fails; a gfx950 build leaves Zero out with a warning.

## ZeroEP

ZeroEP is Zero's MoE expert-parallel dispatch and combine. The GPU writes one SDMA copy per (token,
other rank) row from the token buffer into a staging buffer on the receiving rank; the receiver's wait
copies each row out as it lands into all of the token's entries, expert-contiguous, so what it returns
is already the grouped-GEMM operand (no permute). Combine sums each rank's expert outputs per source
token on the CUs, the engines move those partial rows back in large blocks, and the source adds them.
Backward replays the routing of a dispatch for the output gradient and combines the input gradient
back, with the permuted-prob gradients.

```
csrc/kernels/zero/ep/                                       zero_ep.cu, common/dispatch/combine/wait.cuh,
                                                            <arch>/{tuning,queues,post,expand}.cuh
csrc/include/primus_turbo/zero_ep.h                         the C++ API (Engine)
csrc/pytorch/zero_ep/                                       primus_turbo.pytorch._C.zero_ep.Engine
primus_turbo/pytorch/kernels/moe/zero_ep_impl.py            ZeroEPPool: buffers, queues, launches
primus_turbo/pytorch/ops/moe/zero_ep_dispatch.py            autograd ops
primus_turbo/pytorch/modules/moe/token_dispatcher.py        ZeroEPTokenDispatcher
```

`primus_turbo.pytorch.ops.moe.zero_ep_dispatch.zero_ep_arch()` reports the architecture a build has
ZeroEP for, `zero_ep_available()` whether that is the current device's.

### Use

`ZeroEPPool` holds the buffers of one expert-parallel group and shape, shared by every layer on it
(`ZeroEPPool.get`). Each dispatch or replay takes a staging buffer of `capacity` rows until its wait
and each dispatch a routing buffer until `release`, so any number of dispatches may be in flight
(layers, pipeline micro-batches) on two staging buffers:

```python
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool, zero_ep_dispatch, zero_ep_combine

pool = ZeroEPPool.get(group, num_experts=256, num_topk=8, hidden=7168, max_tokens=4096)
recv_x, permuted_probs, group_lens, group_offs, handle = zero_ep_dispatch(pool, x, topk_idx, probs)
out = zero_ep_combine(expert_mlp(recv_x, permuted_probs, group_lens, group_offs), handle)
```

The wait returns exactly the rows received, copied out of the staging buffer as they land (one host
sync per dispatch, up to the end of its dispatch kernel, to size them). `zero_ep_dispatch_post` /
`_wait` and `zero_ep_combine_post` / `_final` split the ops so that work issued in between (a shared
expert) runs on the CUs while the engines move the rows.

Capacity: a dispatch that would deliver more than `capacity` rows to some rank is dropped on every rank
alike and sets the pool's overflow flag. A training loop calls `zero_ep_overflow_check()` once per
iteration (one all-reduce), skips the optimizer step if it is set and calls `zero_ep_grow_capacity()`.

`ZeroEPTokenDispatcher` adapts Turbo's MoE `TokenDispatcher` to the shared pool (`capacity_factor`,
`recv_rows`; `overflow_check_interval` > 0 also raises on an overflow every n dispatches).

Environment: `HSA_ENABLE_SDMA=0`; the gfx1250 queue registry's `PRIMUS_TURBO_ZERO_SDMA_*` (lanes,
active queues, queues per engine, watchdog) in [env.md](../env.md).

### Performance against DeepEP

4x MI455X (gfx1250), EP4, hidden 7168, 256 experts, top-8, bf16, uniform routing,
`HSA_ENABLE_SDMA=0`; `benchmark/ops/training/bench_zero_ep_dispatch.py`, µs per op, the rank max of the
mean over 100 iterations. Both sides end at the expert-contiguous grouped-GEMM operand: ZeroEP is
`dispatch` + `wait` (16 queues, the permute fused into the wait), DeepEP is
`DeepEPTokenDispatcher.token_dispatch` with its defaults (dispatch + permute, a host sync for the
counts).

| Tokens per rank | ZeroEP dispatch | DeepEP dispatch | Speedup |
| ---: | ---: | ---: | ---: |
| 1024 | 94.1 | 343.0 | 3.65x |
| 2048 | 130.9 | 397.0 | 3.03x |
| 4096 | 199.7 | 550.6 | 2.76x |
| 8192 | 343.0 | 981.8 | 2.86x |

Dispatch followed by the expert grouped GEMM on one stream (the next step's dispatch issued before this
step's wait and GEMM):

| Tokens per rank | GEMM alone | ZeroEP + GEMM | DeepEP + GEMM |
| ---: | ---: | ---: | ---: |
| 1024 | 776 | 786 | 1061 |
| 2048 | 1093 | 1271 | 1575 |
| 4096 | 1853 | 2088 | 2356 |
| 8192 | 3289 | 3670 | 4163 |

Only the engines' copies run beside the GEMM; the dispatch kernel, the wait's copy-out and its host
sync do not, so from 2048 tokens on ZeroEP adds about one dispatch to the GEMM: the gain is the faster
dispatch, not overlap. ZeroEP's dispatch + combine round trip is 168.9 / 236.4 / 357.4 / 624.6 µs at
1024 / 2048 / 4096 / 8192 tokens (the benchmark has no DeepEP combine). The rows move on the copy
engines, but the wait and combine kernels occupy the GPU while they run.

### Tests and benchmarks

```bash
HSA_ENABLE_SDMA=0 pytest tests/pytorch/ops/test_zero_ep_dispatch.py \
    tests/pytorch/modules/test_zero_ep_token_dispatcher.py
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_ep_dispatch.py
```

## Zero collectives

`zero_all_gather`, `zero_reduce_scatter`, `zero_all_reduce` and `zero_all_to_all` (even splits) have the
semantics of `all_gather_into_tensor`, `reduce_scatter_tensor`, `all_reduce` and `all_to_all_single`, but
only the SDMA copy engines move the data: a post kernel writes the packets of a call into the user-mode
queues and rings their doorbells, and a join at the end of the call waits for the copies on the stream.
The reduce of reduce-scatter and all-reduce runs on CUs (`num_cus` workgroups) and reads this GPU's memory only. gfx1250
only; on gfx950 the module provides the pusher and workspace that the fused ops build on.

Two paths per call:

- **Two hops** (any `out`): the peers' rows go through this rank's bank of the Zero workspace (`push`:
  the senders' engines write into the receiver's bank; `pull`: the receiver's engines read from the
  sender's bank), and the receiver's engines copy them into `out`.
- **One hop** (`out` in a buffer from `zero_symmetric_empty`, at the same offset on every rank, above
  2 MiB per peer): the peers' engines write straight into `out`, after this rank's engines have told
  them it entered the call.

Reduce-scatter is one hop by nature: the peers push their partials into this rank's bank and the reduce
adds them in fp32 in src order `0 .. R - 1`, so the result is bitwise reproducible. All-reduce is a
reduce-scatter whose reduced pieces go on to every rank as they are reduced. A message larger than the
bank (1 GiB, `PRIMUS_TURBO_ZERO_BANK_MB`) runs in segments.

```
csrc/kernels/zero/collective/zero_collective.cu         the poster: post kernels, CP / kernel join
csrc/kernels/zero/collective/gfx1250/zero_reduce.cu     the reduce of reduce-scatter / all-reduce
csrc/include/primus_turbo/zero_collective.h             the C++ API (Poster, Xfer posts, reduce)
csrc/pytorch/zero_collective/                           primus_turbo.pytorch._C.zero_collective
primus_turbo/pytorch/kernels/zero/workspace.py          ZeroWorkspace: the group's symmetric heap, flags, banks
primus_turbo/pytorch/kernels/zero/pusher.py             ZeroPusher: the group's posters, epochs, join
primus_turbo/pytorch/kernels/zero/plan.py               the static plan of a call, checked once per shape
primus_turbo/pytorch/ops/zero_collective.py             the ops
```

### Use

```python
from primus_turbo.pytorch.ops.zero_collective import (
    zero_all_gather, zero_all_reduce, zero_all_to_all, zero_reduce_scatter, zero_symmetric_empty)

y = zero_all_gather(x, group)                          # [M, ...] -> [R * M, ...]
y = zero_reduce_scatter(x, group)                      # [R * M, ...] -> [M, ...], bf16 / fp32
out = zero_symmetric_empty((R * M, H), x.dtype, group)  # once: the one-hop path
zero_all_to_all(x, group, out=out)
```

Every call queues its work on the current stream; once the stream passes it, `out` is complete and `x`
may be reused. Issue the calls of one group in the same stream order on every rank. They share the
workspace, pusher and epochs with the Zero collective GEMMs, so both may be mixed. A call can be captured
into a CUDA graph after one eager call of the same shape (the first creates the SDMA queues and grows the
workspace); from then on the epochs live on the device, so replays and eager calls may alternate.

Options: `chunks` (pieces per peer, pipelining the copies with the reduce), `num_queues` (at most 8 for
all-gather / all-to-all), `mode` (`"push"` or `"pull"` for the two-hop path) and `num_cus` (the reduce).
Environment: `HSA_ENABLE_SDMA=0`; `PRIMUS_TURBO_ZERO_BANK_MB`, and ROCclr's `GPU_STREAMOPS_CP_WAIT=1`
for a join on the CP with no wave resident while the copies run ([env.md](../env.md)).

### Overlap with a GEMM

What Zero collectives are for: overlapped with compute, they disturb it much less than RCCL, whose copy
kernels take CUs from the GEMM beside them. 4x MI455X (gfx1250), `HSA_ENABLE_SDMA=0`;
`benchmark/ops/training/bench_zero_collectives.py --suite concurrent`: the collective on one stream, a bf16
GEMM 16384 x 7168 x 8192 (~895 µs alone) on another, started together.

| Collective (message per rank) | RCCL: GEMM, slowdown | Zero: GEMM, slowdown | Both done, RCCL | Both done, Zero |
| --- | --- | --- | ---: | ---: |
| all-reduce 256 MiB (one hop) | 1232.9 µs, +36.8% | 965.0 µs, +7.1% | 1249.3 | 1019.7 |
| all-gather 64 MiB (one hop) | 1081.4 µs, +20.7% | 984.5 µs, +9.9% | 1097.4 | 999.1 |
| all-gather 64 MiB (two hops) | 1080.4 µs, +20.9% | 1063.9 µs, +19.1% | 1095.6 | 1081.0 |
| reduce-scatter 256 MiB | 1075.1 µs, +20.7% | 1037.2 µs, +16.5% | 1092.5 | 1053.0 |
| all-to-all 64 MiB (one hop) | 942.9 µs, +5.4% | 917.0 µs, +2.5% | 959.4 | 931.4 |

Only the post and join kernels and, for reduce-scatter and all-reduce, the reduce (`num_cus` workgroups,
default 192) run on CUs. What is left of the slowdown is the copies' memory traffic; the two-hop path
moves the peers' rows through local memory twice, so its interference stays close to RCCL's. Use the
one-hop path (`out` from `zero_symmetric_empty`) where a collective overlaps compute.

### Standalone latency

µs per call (median of the iterations, max over the ranks), the message is the send buffer per rank. Two
hops: `mode="push"` into any `out`; one hop: `out` from `zero_symmetric_empty`.

| Op | Message | RCCL | Zero, two hops | Zero, one hop |
| --- | ---: | ---: | ---: | ---: |
| all-gather | 4 MiB | 32.6 | 43.0 | 38.3 |
| | 64 MiB | 210.2 | 325.2 | 184.1 |
| | 1 GiB | 2278.9 | 4798.0 | 2485.8 |
| reduce-scatter | 4 MiB | 23.3 | 30.8 | |
| | 64 MiB | 60.9 | 66.7 | |
| | 1 GiB | 614.8 | 622.5 | |
| all-reduce | 4 MiB | 29.6 | 43.2 | 42.1 |
| | 256 MiB | 358.5 | 443.7 | 297.7 |
| | 1 GiB | 1140.2 | 1699.4 | 1069.1 |
| all-to-all | 4 MiB | 24.1 | 31.5 | 30.8 |
| | 64 MiB | 79.8 | 108.3 | 72.2 |
| | 1 GiB | 638.1 | 1204.7 | 644.8 |

A post and its join cost ~10-20 µs, so RCCL is faster below ~32 MiB; on the two-hop path the receiver's
engines copy every row once more, and the engines' local writes top out at ~1.1 TB/s.

### Tests and benchmarks

```bash
HSA_ENABLE_SDMA=0 pytest tests/pytorch/ops/test_zero_plan.py tests/pytorch/ops/test_zero_collective_poster.py \
    tests/pytorch/ops/test_zero_collective_cp_join.py tests/pytorch/ops/test_zero_collective_push.py \
    tests/pytorch/ops/test_zero_collectives.py tests/pytorch/ops/test_zero_sdma_registry.py
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_collectives.py
```

## Zero GEMM

`zero_gemm(a, b)` is `a @ b.T` (bf16 in and out, fp32 accumulation) on one HIP tile, the tile the Zero
collective GEMMs launch with their own schedules and epilogues; `zero_gemm_wgrad(a, b)` is the weight
gradient `a.T @ b` with K split across workgroups (gfx950).

- **gfx1250.** HipKittens' CDNA5 bf16 GEMM (rung 12 of its gfx1250 ladder): a 256 x 256 tile, 8 waves
  (2 x 4), K steps of 128, operands moved into LDS by the Tensor Data Mover. Zero adds one primitive, a
  TDM fill from a tile's own base address: a schedule hands each workgroup the address of its A rows,
  which may lie in this rank's bank (where the peers' rows land) rather than in one global matrix;
  that is what lets the collective GEMMs compute on rows as they arrive.
- **gfx950.** HipKittens' CDNA4 bf16 GEMM: 256 x 256 tile, 8 waves (4 x 2), K steps of 64.
- Launch order: GROUP_M super-tiles (`group_m`, default 16 m-blocks) for L2 reuse. Shapes: M a multiple
  of 256, K of 8 (tails read as zero), N even (tails masked).
- **Weight gradient** (gfx950): `dw [M, N] = a [K, M]^T @ b [K, N]`, K (the tokens) cut into `split_k`
  slices, one workgroup per (tile, slice); the slices leave fp32 partials and the last one to arrive sums
  them in a fixed order, so the result is bitwise reproducible. `default_wgrad_split` picks the split
  from the waves of workgroups. `a` may be a list of segments (columns side by side, e.g. an exchanged
  operand in several buffers).

HipKittens comes from the `3rdparty/hipkittens` submodule (`cdna5/includes.cuh`, `cdna4/includes.cuh`
included directly); `csrc/kernels/zero/gemm/<arch>/hk.cuh` only names the tile types Zero uses.

| Code | What it does |
| --- | --- |
| `csrc/kernels/zero/gemm/<arch>/{hk,tile_config,mainloop,kernel}.cuh` | the HipKittens tile types, the tile geometry, the K loop, the kernel |
| `csrc/kernels/zero/gemm/{schedule,epilogue,operand,launch}.cuh` | the plain GEMM's schedule and store epilogue, the tile registry and launch shared with the collective GEMMs |
| `csrc/kernels/zero/gemm/gfx950/wgrad.cuh` | the split-K weight gradient |
| `primus_turbo/pytorch/ops/zero_gemm.py` | `zero_gemm`, `zero_gemm_wgrad`, `gemm_tiles`, `default_wgrad_split` |

### Use

```python
from primus_turbo.pytorch.ops import zero_gemm, zero_gemm_wgrad

c = zero_gemm(a, w)  # a [M, K], w [N, K] -> [M, N]
dw = zero_gemm_wgrad(x, dy)  # x [K, M], dy [K, N] -> [M, N] (gfx950)
```

### Performance

4x MI455X (gfx1250), one GPU; `benchmark/ops/training/bench_zero_gemm.py`, µs (median, the launch queued
behind a GPU sleep), the GEMMs of the tensor-parallel AG / RS layers at TP 4. FlyDSL is Turbo's grouped
NT GEMM on one group.

| Layer (M x N x K) | Zero GEMM | FlyDSL | hipBLASLt | Zero TFLOPS |
| --- | ---: | ---: | ---: | ---: |
| llama3-70b qkv (32768 x 2560 x 8192) | 495.1 | 523.7 | 632.0 | 2776 |
| llama3-70b gate_up (32768 x 14336 x 8192) | 2715.6 | 2832.5 | 2812.0 | 2834 |
| llama3-8b qkv (16384 x 1536 x 4096) | 102.5 | 108.5 | 90.9 | 2012 |
| llama3-8b gate_up (32768 x 7168 x 4096) | 707.9 | 728.3 | 965.5 | 2718 |
| llama3-70b o_proj (32768 x 8192 x 2048) | 443.3 | 452.1 | 764.8 | 2480 |
| llama3-70b down (32768 x 8192 x 7168) | 1356.2 | 1428.0 | 1334.2 | 2837 |
| qwen2.5-32b down (32768 x 5120 x 6912) | 830.5 | 864.8 | 1063.8 | 2793 |
| geomean, 20 shapes | 440.8 | 457.6 | 550.2 | 2545 |

The Zero GEMM is 1.25x hipBLASLt (geomean) and 4% ahead of FlyDSL on these shapes; hipBLASLt is
faster on the smallest (llama3-8b qkv) and on par at the largest K.

### Tests and benchmarks

```bash
pytest tests/pytorch/ops/test_zero_gemm.py tests/pytorch/ops/test_zero_gemm_wgrad.py
python benchmark/ops/training/bench_zero_gemm.py [--tp 4] [--seq 16384 32768]
```

## Known limits

- The Zero modules open their own SDMA queues on the same engines; the gfx1250 registry bounds them
  per process, nothing balances them.
- The device posting sequence (reserve, write packets, advance the write pointer, ring the doorbell) is
  open-coded per module and architecture; `common/sdma` provides the packets and queues, not the loop.
- C++ namespaces are `primus_turbo::zero_*` and `primus_turbo::sdma` (which also holds
  `sys_sync.cuh`).
