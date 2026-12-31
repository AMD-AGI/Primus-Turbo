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
| [ZeroEP](#zeroep) | MoE expert-parallel dispatch, replay and combine through a shared staging pool (`ZeroEPPool`); dispatch + grouped GEMM and grouped GEMM + combine | yes | dispatch / combine only | available |
| [Zero collectives](#zero-collectives) | standalone all-gather, reduce-scatter, all-reduce, all-to-all; the SDMA pusher and workspace the fused ops share | yes | pusher only | available |
| [Zero GEMM](#zero-gemm) | the Zero GEMM tile (HipKittens-based, HIP) and its split-K weight gradient | GEMM | GEMM, weight gradient | available |
| [Zero collective GEMMs](#zero-collective-gemms) | fused AG+GEMM, GEMM+RS, A2A+GEMM, GEMM+A2A and their group variants | yes | yes, with in-op weight gradients | available |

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
  collective_gemm/  the fused ops' schedules and epilogues (see Zero collective GEMMs below)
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
csrc/kernels/zero/ep/                                       zero_ep.cu, common/dispatch/combine/wait/placed.cuh,
                                                            <arch>/{tuning,queues,post,expand}.cuh,
                                                            gfx1250/post_placed.cuh
csrc/include/primus_turbo/zero_ep.h                         the C++ API (Engine)
csrc/pytorch/zero_ep/                                       primus_turbo.pytorch._C.zero_ep.Engine
primus_turbo/pytorch/kernels/moe/zero_ep_impl.py            ZeroEPPool: buffers, queues, launches
primus_turbo/pytorch/kernels/moe/zero_ep_grouped_gemm_impl.py   the grouped GEMMs over placed transfers
primus_turbo/flydsl/zero_ep/gfx1250/grouped_gemm_kernel.py  their FlyDSL grouped GEMM (chunk wait, m-block counters)
primus_turbo/pytorch/ops/moe/zero_ep_dispatch.py            autograd ops
primus_turbo/pytorch/ops/moe/zero_ep_grouped_gemm.py        autograd ops: dispatch + grouped GEMM, grouped GEMM + combine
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

The wait returns exactly the rows received, copied out of the staging buffer as they land; to size
them, the host waits until the dispatch kernel has every rank's counts and writes this rank's total to
host memory, without syncing a stream. `zero_ep_dispatch_post` /
`_wait` and `zero_ep_combine_post` / `_final` split the ops so that work issued in between (a shared
expert) runs on the CUs while the engines move the rows.

Capacity: a dispatch that would deliver more than `capacity` rows to some rank is dropped on every rank
alike and sets the pool's overflow flag. A training loop calls `zero_ep_overflow_check()` once per
iteration (one all-reduce), skips the optimizer step if it is set and calls `zero_ep_grow_capacity()`.

`ZeroEPTokenDispatcher` adapts Turbo's MoE `TokenDispatcher` to the shared pool (`capacity_factor`,
`recv_rows`; `overflow_check_interval` > 0 also raises on an overflow every n dispatches).

Environment: `HSA_ENABLE_SDMA=0`; the gfx1250 queue registry's `PRIMUS_TURBO_ZERO_SDMA_*` (lanes,
active queues, queues per engine, watchdog) in [env.md](../env.md).

### ZeroEP grouped GEMMs (gfx1250)

`zero_ep_dispatch_grouped_gemm` runs an expert MLP's first grouped GEMM on the tokens' rows while the
engines land them, and `zero_ep_grouped_gemm_combine` runs the second and sends each 256-row m-block of
its output back to the tokens' ranks as soon as it is stored:

```python
from primus_turbo.pytorch.ops.moe.zero_ep_grouped_gemm import (
    zero_ep_dispatch_grouped_gemm, zero_ep_grouped_gemm_combine)

# w1 [El, 2F, H], w2 [El, H, F] (trans_b=True), or [El, H, 2F] / [El, F, H], as turbo.ops.grouped_gemm
h, permuted_probs, group_lens, group_offs, handle = zero_ep_dispatch_grouped_gemm(
    pool, x, topk_idx, probs, w1)
a = act(h) * permuted_probs[:, None]                 # the experts apply the probs (Megatron)
out = zero_ep_grouped_gemm_combine(a, w2, handle)    # weighted=True: the combine applies them instead
```

- The dispatch is *placed*: every (token, expert) row goes by its own SDMA copy straight to its row of
  the expert-contiguous layout in the receiver's staging buffer, which is the GEMM's A as it stands (no
  copy-out). The local experts are split into `chunks` (default 8) of about equal rows; each queue
  signals a chunk as it lands, and each GEMM m-block waits only for its chunk. `h` has the layout of
  `zero_ep_dispatch`'s `recv_x`.
- The combine: the GEMM bumps a counter per m-block as its tiles are stored; the engines, held by a
  `POLL_REGMEM` on it, copy the m-block's rows to their (token, k) slots at the source, and the final
  sums the K slots of each token in fp32 in the order of k.
- Backward: the combine's replays the output gradient as a placed transfer under the dgrad
  `grad_a = dY @ w2` (NN, no transposed weights), then runs the wgrad on the replayed rows; the
  dispatch's replays `x` (the forward keeps no `[rows, hidden]` activation), runs `grad_X = dh @ w1`
  with the gradient combine moving each m-block as it is stored, and the wgrad of w1 on the replayed
  rows while the combine moves. `_post` / `_wait` and `_post` / `_final` halves as for ZeroEP.
- Placed transfers send a row per (token, expert) rather than per (token, rank), about 2.2x the bytes
  at EP4 under uniform routing, and need `hidden * 2` to be a multiple of 256 bytes. The combine's K
  slots per token are allocated at the first fused combine: `2 * max_tokens * num_topk` rows per rank
  (940 MB at 4096 tokens, hidden 7168).

One layer (fc1, SwiGLU x probs, fc2) on 4x MI455X, EP4, E = 256, top-8, hidden 7168, FFN 2048, uniform
routing (`bench_zero_ep_grouped_gemm.py`, µs, rank max, median of 5 interleaved repeats):

| Tokens per rank | Fused forward | ZeroEP + Turbo grouped GEMM | Fused fwd + bwd | ZeroEP + Turbo grouped GEMM |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1643 | 2136 (fused 0.77x) | 6682 | 7435 (fused 0.90x) |
| 4096 | 2499 | 3502 (0.71x) | 9809 | 11169 (0.88x) |
| 8192 | 4467 | 6204 (0.72x) | 16584 | 19793 (0.84x) |

Against the same FlyDSL GEMM tile after a ZeroEP dispatch / before a ZeroEP combine, the fused forward
ops are 2-13% faster (the dispatch side) and 8-13% (the combine side); the measurements, including the
placed transfers alone, are in `docs/design/zero_ep_grouped_gemm.md` §1.5.

### Performance against DeepEP

Hidden 7168, 256 experts, top-8, bf16, `HSA_ENABLE_SDMA=0`;
`benchmark/ops/training/bench_zero_ep_dispatch.py`, µs per op, the rank max of the mean over 100
iterations. Both sides end at the expert-contiguous grouped-GEMM operand: ZeroEP is `dispatch` + `wait`
(the permute fused into the wait), DeepEP is `DeepEPTokenDispatcher.token_dispatch` with its defaults
(dispatch + permute, a host sync for the counts).

#### MI455X (gfx1250)

4x MI455X, EP4, ZeroEP on 16 queues; `--tokens 1024 2048 4096 8192 --routing uniform router hot`, the
median of three runs. The routings: `uniform` (random top-8), `router` (softmax top-8 with a
per-expert bias, expert loads 0.26x to 2.7x the mean, a capacity factor of 1.25 drops ~10% of the
routes) and `hot` (60% of the tokens to one expert).

| Tokens per rank | Routing | ZeroEP dispatch | DeepEP dispatch | Speedup |
| ---: | :--- | ---: | ---: | ---: |
| 1024 | uniform | 93.9 | 373.6 | 3.98x |
| 1024 | router | 92.4 | 368.3 | 3.99x |
| 1024 | hot | 95.9 | 366.5 | 3.82x |
| 2048 | uniform | 130.5 | 412.1 | 3.16x |
| 2048 | router | 126.0 | 400.9 | 3.18x |
| 2048 | hot | 132.8 | 405.3 | 3.05x |
| 4096 | uniform | 200.7 | 559.8 | 2.79x |
| 4096 | router | 196.2 | 547.4 | 2.79x |
| 4096 | hot | 207.7 | 557.2 | 2.68x |
| 8192 | uniform | 344.0 | 864.3 | 2.51x |
| 8192 | router | 333.8 | 842.5 | 2.52x |
| 8192 | hot | 366.9 | 870.8 | 2.37x |

Dispatch followed by the expert grouped GEMM on one stream (the next step's dispatch issued before this
step's wait and GEMM):

| Tokens per rank | Routing | GEMM alone | ZeroEP + GEMM | DeepEP + GEMM |
| ---: | :--- | ---: | ---: | ---: |
| 1024 | uniform | 740 | 785 | 1071 |
| 1024 | router | 775 | 780 | 1064 |
| 1024 | hot | 849 | 895 | 1159 |
| 2048 | uniform | 1196 | 1274 | 1598 |
| 2048 | router | 1186 | 1250 | 1724 |
| 2048 | hot | 1055 | 1132 | 1447 |
| 4096 | uniform | 1835 | 2065 | 2434 |
| 4096 | router | 1764 | 1965 | 2353 |
| 4096 | hot | 1886 | 2019 | 2352 |
| 8192 | uniform | 3270 | 3502 | 4108 |
| 8192 | router | 2999 | 3291 | 3854 |
| 8192 | hot | 3585 | 3869 | 4467 |

Only the engines' copies run beside the GEMM; the dispatch kernel and the wait's copy-out do not. Up
to 2048 tokens ZeroEP adds 5-80 µs to the GEMM, less than its dispatch: the wait's copy of a rank's
rows to itself runs in the wait kernel beside the copy-out of the rows that have landed. From 4096
tokens on it adds 130-290 µs, about one dispatch, the copy-out at close to HBM bandwidth: the gain
there is the faster dispatch, not overlap. ZeroEP's dispatch + combine round trip is 165-169 /
230-239 / 351-371 / 614-660 µs at 1024 / 2048 / 4096 / 8192 tokens (the benchmark has no DeepEP
combine). The rows move on the copy engines, but the wait and combine kernels occupy the GPU while
they run.

#### MI355X (gfx950)

8x MI355X in one xGMI hive, uniform routing, ZeroEP on one queue per peer link (the gfx950 default of
`ZeroEPPool`; `--queues 1` in the benchmark). The queue of a link is on the SDMA engine KFD recommends for it, so the
rows to one peer move on one engine; only the even engines are used (a doorbell rung from a kernel does
not start a queue on an odd one).

| Ranks | Tokens per rank | ZeroEP dispatch | DeepEP dispatch | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1024 | 203.6 | 468.0 | 2.30x |
| 8 | 2048 | 380.9 | 749.3 | 1.97x |
| 8 | 4096 | 706.1 | 1359.0 | 1.92x |
| 8 | 8192 | 1357.6 | 2489.5 | 1.83x |
| 4 | 1024 | 252.7 | 550.1 | 2.18x |
| 4 | 2048 | 479.1 | 848.5 | 1.77x |
| 4 | 4096 | 924.9 | 1474.2 | 1.59x |
| 4 | 8192 | 1812.5 | 2677.9 | 1.48x |

Dispatch followed by the expert grouped GEMM on one stream, as above:

| Ranks | Tokens per rank | GEMM alone | ZeroEP + GEMM | DeepEP + GEMM |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1024 | 876 | 1054 | 1355 |
| 8 | 2048 | 1262 | 1544 | 2044 |
| 8 | 4096 | 2112 | 2588 | 3567 |
| 8 | 8192 | 3768 | 4544 | 6580 |
| 4 | 1024 | 1001 | 1142 | 1554 |
| 4 | 2048 | 1439 | 1645 | 2282 |
| 4 | 4096 | 2408 | 2805 | 3966 |
| 4 | 8192 | 4130 | 4908 | 7098 |

With one engine per link the dispatch time grows with the rows, so the lead over DeepEP narrows as the
tokens grow, but beside the GEMM ZeroEP adds a quarter to a third of what DeepEP adds (776 against
2812 µs at 8 ranks and 8192 tokens). More queues per link do not help: 2 or 4 make the dispatch alone
20-30% slower and the step with the GEMM 1-2% faster.

DeepEP's dispatch and combine against ZeroEP's round trip, measured outside the benchmark script (the
same shapes, `token_dispatch` then `token_combine`, each step finished before the next) with DeepEP's
CU count swept (`deepep_num_use_cu`: 16, 32, 64, 96, 128). At 8 ranks 128 CUs are best (10-15% over the
default 32); at 4 ranks 32 and above are within 2% of each other. 192 and 256 CUs fault at 8 ranks. The
table has DeepEP at 128 CUs for 8 ranks and at 64 for 4.

| Ranks | Tokens per rank | ZeroEP dispatch | DeepEP dispatch | ZeroEP round trip | DeepEP round trip |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1024 | 238.4 | 416.9 | 476.0 | 731.1 |
| 8 | 2048 | 409.5 | 660.5 | 824.0 | 1239.8 |
| 8 | 4096 | 742.7 | 1156.1 | 1509.1 | 2203.9 |
| 8 | 8192 | 1401.7 | 2134.7 | 2858.9 | 4165.6 |
| 4 | 1024 | 291.7 | 542.8 | 567.3 | 884.2 |
| 4 | 2048 | 518.3 | 846.8 | 1025.2 | 1483.6 |
| 4 | 4096 | 965.0 | 1444.9 | 1933.2 | 2662.4 |
| 4 | 8192 | 1858.0 | 2653.2 | 3751.5 | 5015.5 |

Against the tuned DeepEP, ZeroEP's dispatch is 1.4-1.9x and its round trip 1.3-1.6x faster.

Memory: a pool for 8192 tokens holds 6296 MiB per rank at 8 ranks and 4492 MiB at 4, most of it from
its creation on. On gfx950 DeepEP runs its v1 backend, whose channel buffers are small and grow with the
CU count, not the tokens: after a round trip at 8192 tokens a rank's device memory has grown by 9072 MiB
with ZeroEP and by 3972 MiB (32 CUs) or 5508 MiB (128 CUs) with DeepEP at 8 ranks, by 6796 MiB against
2202 / 2970 MiB at 4. (On gfx1250 DeepEP's v2 backend reserves the whole batch, as ZeroEP does.)

End to end, DeepSeek-V3 training in Primus (4 layers, EP8, sequence 4096 x micro-batch 2 = 8192 tokens
per rank, bf16, Turbo grouped GEMM for the experts), ms per iteration, the median from iteration 11 of
60. ZeroEP runs through Primus' `use_turbo_zero_ep` (branch `feature/xiaoming/zero-ep-e2e`, not in
Primus main yet) with `--turbo_zero_ep_num_queues 1`; the loss and gradient norms of the variants agree.

| Token dispatcher | No shared expert, forced uniform routing (two runs) | With the shared expert | The router's decisions |
| --- | ---: | ---: | ---: |
| all-to-all | 410.4 / 410.6 | 423.3 | |
| DeepEP, 32 CUs | 385.6 / 384.2 | | |
| DeepEP, 128 CUs | 378.8 / 380.0 | 391.9 | 387.8 |
| ZeroEP | 370.2 / 372.6 | 386.4 | 380.6 |
| ZeroEP, `--moe_shared_expert_overlap` | | 381.9 | |
| MegaMoE | 346.8 / 332.9 | | |

ZeroEP is about 2% faster than the tuned DeepEP and 10% faster than all-to-all: dispatch and combine are
a small part of an iteration of this model. MegaMoE stays the fastest on MI355X. A rank holds 137.2 GB
with ZeroEP, 134.2 GB with DeepEP at 128 CUs and 141.1 GB with all-to-all.

### Tests and benchmarks

```bash
HSA_ENABLE_SDMA=0 pytest tests/pytorch/ops/test_zero_ep_dispatch.py \
    tests/pytorch/modules/test_zero_ep_token_dispatcher.py tests/pytorch/ops/test_zero_ep_grouped_gemm.py
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_ep_dispatch.py
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_ep_grouped_gemm.py
# gfx950: queues are per peer link
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 8 benchmark/ops/training/bench_zero_ep_dispatch.py --queues 1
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

## Zero collective GEMMs

One op runs a collective and the GEMM that consumes or produces it, overlapped: the copies go on the
SDMA engines (posted by the GPU through the Zero collectives' pusher and workspace), the GEMM on the
Zero GEMM tile, and they meet through flags and counters in memory rather than at a kernel boundary.

| Op | Computes | Overlap |
| --- | --- | --- |
| `zero_ag_gemm` | `all_gather(a) @ b.T` (column-parallel QKV / gate-up under sequence parallelism) | each of `chunks` pieces of `a` goes to every peer's bank followed by a FENCE raising the flag `(src, piece)`; the GEMM computes this rank's rows first, then each peer tile waits for its piece's flag and reads its rows from the bank |
| `zero_gemm_rs` | `reduce_scatter(a @ b.T)` (row-parallel o_proj / down) | the GEMM computes the peers' rows first and stages them, bumping a counter per row chunk; an engine held by a POLL_REGMEM on that counter sends the chunk as soon as it is complete; this rank's own tiles come last, wait for the peers' partials and add them in fp32 |
| `zero_a2a_gemm` | `all_to_all(a) @ b.T` (Ulysses attention out to o_proj) | each peer's row block goes to that peer's bank in pieces, each raising a flag; a tile walks K from its own columns on and waits for a peer's piece before its columns (`stagger` spreads the arrivals one K step apart) |
| `zero_gemm_a2a` | `all_to_all(a @ b.T)` (Ulysses qkv_proj to attention in) | the GEMM stages the peers' columns in its bank and bumps a row chunk's counter; an engine then raises the chunk's flag on every peer, and each receiver's engines, held by a POLL_REGMEM on it, pull the piece straight into the output (gfx950: pushed into the receiver's bank, copied out there) |
| `zero_ag_gemm_group`, `zero_gemm_rs_group` | several AG / RS GEMMs as one op (e.g. the MLA q and kv projections) | every op's copies are posted first, then the GEMMs, so the later ops' rows move while the earlier GEMMs run |

A join kernel after the GEMM waits until this rank's copies are complete, so `a` may be reused and the
output is complete once the stream moves on. On gfx950, `zero_gemm_rs`, `zero_gemm_a2a`,
`zero_a2a_gemm` and the RS group also take `wgrad=`: the layer's weight gradient (`zero_gemm_wgrad`)
runs inside the op while the copies are in flight. The fused ops share the workspace, pusher and
epochs with the Zero collectives and with the FlyDSL GEMM backend
(`primus_turbo.flydsl.fused_collective_gemm.gfx1250.zero_collective_gemm`, the same protocol with a
FlyDSL GEMM), so all may be mixed on one group.

| Code | What it does |
| --- | --- |
| `csrc/kernels/zero/collective_gemm/{schedule,epilogue,operand}.cuh` | which tile a workgroup computes, where its A rows come from and what it waits for; the stage-and-count, add-partials and a2a epilogues; the a2a operand walks |
| `csrc/kernels/zero/collective_gemm/launch.cuh`, `<arch>/zero_collective_gemm.cu` | the launchers of the four ops on the Zero GEMM tile, per architecture |
| `csrc/include/primus_turbo/zero_collective_gemm.h`, `csrc/pytorch/zero_collective_gemm/` | the C++ API, `primus_turbo.pytorch._C.zero_collective_gemm` |
| `primus_turbo/pytorch/ops/zero_collective_gemm.py` | the ops and the static plans of their copies |
| `primus_turbo/flydsl/fused_collective_gemm/gfx1250/` | the FlyDSL GEMM backend of the same ops, and the host-issued SDMA AG / RS GEMMs (`ag_gemm_sdma`, `gemm_rs_sdma`) |

### Use

```python
from primus_turbo.pytorch.ops import zero_a2a_gemm, zero_ag_gemm, zero_gemm_a2a, zero_gemm_rs

y = zero_ag_gemm(x, w_qkv, group)  # x [M, K] per rank -> [R * M, N]
y = zero_gemm_rs(h, w_down, group)  # h [R * M, K] -> this rank's [M, N] of the sum
y = zero_a2a_gemm(attn_out, w_o, group)  # [R * M, K] -> [M, N]
qkv = zero_gemm_a2a(x, w_qkv, group)  # [M, K] -> [R * M, N]
```

Shapes: bf16, M a multiple of `chunks * 256` (AG / RS / GEMM-A2A), K of 8, N even. Environment as for
the Zero collectives (`HSA_ENABLE_SDMA=0`).

### Performance

4x MI455X (gfx1250), `HSA_ENABLE_SDMA=0`; µs (ranks aligned by a barrier, the launch queued behind a GPU
sleep, median, max over the ranks). Serial is the RCCL collective, then the hipBLASLt GEMM (for
`zero_gemm_rs`, the GEMM then the reduce-scatter). AG / RS: the tensor-parallel layers at TP 4,
sequence 16K and 32K (`bench_ag_gemm_gfx1250.py`, `bench_gemm_rs_gfx1250.py`, `--op zero_hip`); A2A:
Ulysses at 32K tokens (`bench_zero_a2a_gemm.py`).

| Op | Shapes | Serial (geomean) | Zero (geomean) | Speedup (geomean) | Range |
| --- | ---: | ---: | ---: | ---: | --- |
| `zero_ag_gemm` | 10 | 948.1 | 692.5 | 1.37x | 1.19x (llama3-70b gate_up, 32K) - 1.62x (llama3-8b gate_up, 32K) |
| `zero_gemm_rs` | 10 | 704.0 | 530.2 | 1.33x | 1.04x (llama3-70b down, 32K) - 1.68x (llama3-8b o_proj, 32K) |
| `zero_a2a_gemm` | 7 | 432.1 | 256.7 | 1.68x | 1.43x (llama3.1-70b) - 1.94x (qwen3-30b-a3b) |
| `zero_gemm_a2a` | 6 | 495.9 | 276.4 | 1.79x | 1.46x (llama3.1-8b) - 2.12x (minimax-m2.5) |

| Layer (M x N x K per rank) | Serial | Zero | Speedup |
| --- | ---: | ---: | ---: |
| AG llama3-70b qkv, 32K (8192 x 2560 x 8192) | 1012.6 | 679.9 | 1.49x |
| AG llama3-8b gate_up, 32K (8192 x 7168 x 4096) | 1212.8 | 747.5 | 1.62x |
| RS llama3-70b o_proj, 32K (8192 x 8192 x 2048) | 1149.5 | 704.1 | 1.63x |
| RS qwen2.5-32b down, 32K (8192 x 5120 x 6912) | 1350.5 | 1055.8 | 1.28x |
| A2A-GEMM deepseek-v3 (8192 x 7168 x 16384) | 1186.1 | 795.0 | 1.49x |
| GEMM-A2A glm-4.7 (8192 x 14336 x 5120) | 912.4 | 509.9 | 1.79x |

The speedup has two parts: the collective runs under the GEMM, and the Zero GEMM is faster than
hipBLASLt on most of these shapes (llama3-8b gate_up: 708 vs 966 µs on one GPU, see Zero GEMM). It is
smallest where hipBLASLt is on par and the GEMM long: on llama3-70b down at 32K (GEMM 1418 µs,
reduce-scatter 340 µs) the fused op takes 1712 µs, the reduce-scatter's copies and the staging of the
peer tiles slowing the GEMM by about as much as they hide. With the FlyDSL GEMM backend (`--op zero`)
the same protocol gives 1.40x on AG and 1.60x on RS (llama3-70b down 32K: 1516 µs); its RS GEMM
stages the peer tiles faster than the HIP epilogue.

### Tests and benchmarks

```bash
HSA_ENABLE_SDMA=0 pytest tests/pytorch/ops/test_zero_collective_gemm.py tests/pytorch/ops/test_zero_a2a_gemm.py \
    tests/pytorch/ops/test_zero_ag_gemm_group.py tests/pytorch/ops/test_zero_gemm_rs_group.py \
    tests/pytorch/ops/test_zero_collective_gemm_wgrad.py tests/pytorch/ops/test_zero_ep_collective_interleave.py
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_ag_gemm_gfx1250.py --op zero_hip
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_gemm_rs_gfx1250.py --op zero_hip
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_a2a_gemm.py --op a2a_gemm
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 benchmark/ops/training/bench_zero_collective_gemm.py  # Zero vs the CU-pushed ops
```

`test_ag_gemm_gfx1250.py` and `test_gemm_rs_gfx1250.py` cover the host-issued SDMA ops, whose copies run
on ROCr's own SDMA queues (the AG test sets `HSA_ENABLE_SDMA=1` for its ranks).

## Known limits

- The Zero modules open their own SDMA queues on the same engines; the gfx1250 registry bounds them
  per process, nothing balances them.
- The device posting sequence (reserve, write packets, advance the write pointer, ring the doorbell) is
  open-coded per module and architecture; `common/sdma` provides the packets and queues, not the loop.
- C++ namespaces are `primus_turbo::zero_*` and `primus_turbo::sdma` (which also holds
  `sys_sync.cuh`).
