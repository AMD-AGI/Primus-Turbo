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
| Zero collectives | standalone all-gather, reduce-scatter, all-to-all; the SDMA pusher and workspace the fused ops share | yes | pusher only | planned |
| Zero GEMM | the Zero GEMM tile (HipKittens-based, HIP) and its split-K weight gradient | yes | yes | planned |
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

## Known limits

- The Zero modules open their own SDMA queues on the same engines; the gfx1250 registry bounds them
  per process, nothing balances them.
- The device posting sequence (reserve, write packets, advance the write pointer, ring the doorbell) is
  open-coded per module and architecture; `common/sdma` provides the packets and queues, not the loop.
- C++ namespaces are `primus_turbo::zero_*` and `primus_turbo::sdma` (which also holds
  `sys_sync.cuh`).
