# Collectives fused with a GEMM

The operators here compute a collective and a GEMM as one call: `all_gather(a) @ b.T`, for example, instead of an
all-gather followed by a GEMM. The GEMM works on the part of the data that is ready while the rest is still moving.

Not here: the collectives alone ([`all_gather/`](../all_gather/README.md), [`all_reduce/`](../all_reduce/README.md),
[`all_to_all/`](../all_to_all/README.md), [`reduce_scatter/`](../reduce_scatter/README.md)), the plain GEMM
([`gemm/`](../gemm/README.md)) and the grouped GEMM ([`grouped_gemm/`](../grouped_gemm/README.md)).

This directory only groups operators. It is no part of a kernel ID, which stays `<operator>/<arch>/<cell>`:
`all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl` is in
`fused_collective_gemm/all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl/`.

## Operators

`R` ranks, one GPU each. `x_s` is the tensor `x` that rank `s` holds; `r` is the rank whose output is shown. Every
operand is rank-local: only what the collective names crosses ranks, and `b` never does.

| Operator | Order | Rank `r` computes | Rank-local inputs | Architectures |
|---|---|---|---|---|
| [`all_gather_gemm`](all_gather_gemm/README.md) | collective, then GEMM | `out_r = [a_0; ...; a_(R-1)] @ op(b_r)`, the `a_s` stacked by rows | `a_s [m, k]`, `b_r [n, k]` | gfx942, gfx950, gfx1250 |
| [`all_to_all_gemm`](all_to_all_gemm/README.md) | collective, then GEMM | `out_r = A_r @ b_r.T`, where columns `s*k : (s+1)*k` of `A_r` are rows `r*m : (r+1)*m` of `a_s` | `a_s [R*m, k]`, `b_r [n, R*k]` | gfx950, gfx1250 |
| [`gemm_all_to_all`](gemm_all_to_all/README.md) | GEMM, then collective | rows `s*m : (s+1)*m` of `out_r` are columns `r*n : (r+1)*n` of `a_s @ b_s.T` | `a_s [m, k]`, `b_s [R*n, k]` | gfx950, gfx1250 |
| [`gemm_reduce_scatter`](gemm_reduce_scatter/README.md) | GEMM, then collective | `out_r` = rows `r*m : (r+1)*m` of the sum over `s` of `a_s @ op(b_s)` | `a_s [R*m, k]`, `b_s [n, k]` | gfx942, gfx950, gfx1250 |
| [`mla_latent_all_gather_gemm`](mla_latent_all_gather_gemm/README.md) | collective, then GEMMs | the latent rows `[q_latent \| c_kv \| k_pe]` of all ranks, stacked, times the q, k and v up-projections of rank `r`'s heads (`k_pe` is copied into `k`, not multiplied) | the latents of `t` tokens; the weights of its heads | gfx950 |
| [`mla_latent_gemm_reduce_scatter`](mla_latent_gemm_reduce_scatter/README.md) | GEMMs, then collective | rows `r*t : (r+1)*t` of the sum over `s` of rank `s`'s partial latent gradients | the q, k and v gradients of its heads over all `R*t` tokens; the weights of its heads | gfx950 |

`op(b)` is `b.T` (NT), in the generic Cells also `b` (NN, `b [k, n]`). The exact operands, shapes and limits are in
the `contract` of each Cell's manifest.

`Architectures` says what a Cell is written for. No gfx1250 Cell here has run since it was migrated into a Cell, as
their manifests say; the manifests of the other architectures say what they were validated on.

`python -m primus_turbo.kernels list --operator <operator>` lists the Cells of an operator.

## Why they are together

They solve one problem: let the GEMM and the communication overlap without either reading what the other has not
written. The Cells of
[`all_gather_gemm/gfx1250/`](all_gather_gemm/gfx1250) show how.

### How the data moves, and when the GEMM may read it

Every rank maps a symmetric heap of the group (HIP IPC): receive banks that the peers write into, and flags. A rank's
rows go to every peer's bank in pieces, and each piece is followed by its flag, set to the number of the call (its
*epoch*). The bank alternates between two from call to call.

The GEMM is one launch, one output tile per workgroup, and does not wait for the all-gather to end:

1. Tiles of the rank's own rows run first. They read `a` directly and wait for nothing.
2. Tiles of the peers' rows follow, in the order the pieces are expected. A tile spins until the flag of its piece
   (or the flags, for a piece pushed in parts) reaches the call's epoch, then reads the rows from the bank.

So a tile depends on one piece, not on the whole collective. The code is `_ag_tile` in
[`ag_gemm_kernel.py`](all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl/src/ag_gemm_kernel.py).

In the operators whose GEMM comes first the dependency turns around: tiles count themselves into a counter per piece,
or raise a flag, and the copy of a piece starts once all of its tiles are written.

### Chunked pipeline, or fused into one GPU kernel

Both overlap the two halves. They differ in what moves the data.

| | Chunked pipeline | Fused into the GEMM's kernel |
|---|---|---|
| Moves the data | copies outside the GEMM's kernel, on the SDMA copy engines | workgroups of the GEMM's own launch |
| `all_gather_gemm` on gfx1250 | `bf16_nt_sdma_flydsl`, `bf16_zero_sdma_flydsl`, `bf16_zero_sdma_hip` | `bf16_nt_cu_flydsl`: the first 48 workgroups push the rows into the peers' banks with the Tensor Data Mover, the others are GEMM tiles |
| Compute units | all left to the GEMM, but for the short kernels some Cells use to post copies and wait for them | shared between the pushes and the GEMM |

The names of the other Cells follow this: `sdma` for the copy engines, `cu` for compute units of the same launch. The
generic Cells differ:

- `bf16_pipeline_torch` is a chunked pipeline of separate kernels: one `torch.mm` per piece, ordered by streams.
- `gemm_reduce_scatter/generic/bf16_scatter_triton` stores the GEMM's tiles straight into the peers' buffers, but sums
  them in a second kernel after a barrier. Only the scatter is fused, and nothing is pipelined.

### Two ways to issue the SDMA copies

| | HIP batch | Packets posted by the GPU |
|---|---|---|
| Cells | `bf16_nt_sdma_flydsl` | `bf16_zero_sdma_flydsl`, `bf16_zero_sdma_hip` |
| Issued by | the host: `hipMemcpyBatchAsync` on a copy stream of the context | a small kernel on the caller's stream, before the GEMM: it writes the packets into user-mode SDMA queues and rings their doorbells |
| A piece | one batch from one source to all peers | `COPY_LINEAR` packets for each peer |
| Its flag | a second batch on the same stream copies the epoch, so it lands after the piece | a `FENCE` packet behind the copy writes the epoch |
| End of the call | the caller's stream waits for an event of the copy stream | a join kernel on the caller's stream waits until this rank's copies are done |
| When the GEMM comes first | the copy stream waits for the counter with `hipStreamWaitValue64` | a `POLL_REGMEM` packet holds the copy in the queue |
| CUDA graph capture | unsafe: the epochs are the host's | claimed by `bf16_zero_sdma_hip`, after one eager call of each shape |
| Needs | `hipMemcpyBatchAsync` in the HIP runtime | `HSA_ENABLE_SDMA=0`, as the copies of ROCr share the engines; a native build |

In neither does a compute unit move the data. `bf16_zero_sdma_flydsl` runs the GEMM launch of `bf16_nt_sdma_flydsl`, so
these two differ in how the copies are issued, not in the GEMM; `bf16_zero_sdma_hip` has a HipKittens GEMM tile. The code is
[`sdma.py`](all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl/src/sdma.py) for the first way and
[`zero_pusher.py`](all_gather_gemm/gfx1250/bf16_zero_sdma_flydsl/src/zero_pusher.py) with
[`zero_collective.cu`](all_gather_gemm/gfx1250/bf16_zero_sdma_flydsl/src/zero/collective/zero_collective.cu) for the
second.

No Cell here has a `results.jsonl` yet, so nothing on record says which is faster. The figures in the changelog are of
`main`'s operators, before they became Cells.

## Where a new implementation goes

| You have | Put it in |
|---|---|
| another implementation of an operator above: a new architecture, precision, technology or way to move the data | `<operator>/<arch>/<cell>/`, a new Cell; nothing else changes |
| a fused operator that computes something else: another collective, another order, other operands | a new `<operator>/` in this directory, with a `README.md` |
| a collective alone, or a GEMM that does not communicate | not here: `kernels/<operator>/` |

A faster way to compute the same result is a Cell, not an operator. The name of an operator is unique in all of
`kernels/`, inside this directory or not, as the kernel ID does not say where it is; `check` enforces it.

Two parts outside this directory belong to each operator:

- **Its harness** validates a Cell you name and compares it with the baselines. It is part of the operator's contract,
  `primus_turbo/dispatch/<operator>/contracts/`. No operator here has one yet, so `run` and `bench` do not work on
  these Cells: their `tests/` check them, and their `benchmark/bench.py` is started with `torchrun`.
- **Its dispatch** chooses the Cell a production call runs, in `primus_turbo/dispatch/<operator>/`. Adding a Cell here
  does not change what production runs. No operator here has a dispatch yet.

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules), then:

```bash
cell=all_gather_gemm/gfx950/bf16_zero_sdma_hip       # the kernel ID, without fused_collective_gemm/
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build "$cell"         # native Cells only, after an edit
python -m primus_turbo.kernels test "$cell"          # needs one visible GPU per rank
```
