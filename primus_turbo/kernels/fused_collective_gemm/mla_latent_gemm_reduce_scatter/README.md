# MLA latent-gradient GEMMs fused with a reduce-scatter

A GEMM whose communication over the ranks of a `torch.distributed` group (one GPU each) is overlapped with, or
inside, the GEMM kernels: the GEMMs of the latent gradients of MLA's up-projections for this rank's heads, fused
with the reduce-scatter of their partial sums over the sequence. Used for MLA under Ulysses sequence parallelism,
backward.

Not here: the plain GEMM ([`gemm/`](../../gemm/README.md)) and the collectives alone.

The operators of this kind, how they work and where a new one goes: [`fused_collective_gemm/`](../README.md).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`mla_latent_gemm_reduce_scatter` does not have yet.

## Calls

A Cell has the entries `context` and `run`; `run` is collective. The layouts, the number of pieces the exchange is
cut into, and which engines move the data (copy engines, compute units, streams) are in each Cell's `contract`.

## State

A call of this operator needs state shared by the ranks or kept from one call to the next (symmetric buffers mapped
over HIP IPC, flags, call epochs, streams or copy-engine queues). A Cell keeps what it needs in an explicit context:
the caller creates it, collectively on every rank of an initialized `torch.distributed` group (one GPU per rank),
passes it to every call, and releases it, collectively, when done (README rule 7). Every rank makes the same calls
in the same order.

## No contract yet

There is no `dispatch/mla_latent_gemm_reduce_scatter/contracts/` yet, so the Cells name no `harness`: `bench` cannot
time them and they have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what
a call means. `check` holds every Cell of the operator to the same shape fields (t, cq, ckv, heads, dn, dr, dv,
ranks). A contract would define the operands and layouts, the context, the forms of the exchange (pieces, engines),
a harness that runs several ranks, and the shapes every Cell's evidence includes.

## Layout

```text
fused_collective_gemm/mla_latent_gemm_reduce_scatter/<gfx ID>/<cell>/   # written for one architecture
fused_collective_gemm/mla_latent_gemm_reduce_scatter/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator mla_latent_gemm_reduce_scatter` lists the Cells from their
manifests. Adding one edits nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build mla_latent_gemm_reduce_scatter/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  mla_latent_gemm_reduce_scatter/<arch>/<cell>
```

A Cell of several ranks needs several GPUs visible to its tests (`HIP_VISIBLE_DEVICES`); its tests say how many and
how they start the ranks. Communication is validated on one node only.
