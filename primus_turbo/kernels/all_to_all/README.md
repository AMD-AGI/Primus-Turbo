# All-to-all kernels

The collective on its own, over the ranks of a `torch.distributed` group, one GPU each: with even splits:
`out [ranks * m, n]` holds at rows `src * m` the rows of rank `src`'s `x` bound for this rank.

Not here: collectives fused with a GEMM (`all_gather_gemm/`, `gemm_reduce_scatter/`, `all_to_all_gemm/`,
`gemm_all_to_all/`).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`all_to_all` does not have yet.

## Calls

A Cell has the entries `context` and `run`; `run` is collective. Which engines move the data (copy engines, compute
units) and how buffers outside the context are treated are in each Cell's `contract`.

## State

A call of this operator needs state shared by the ranks or kept from one call to the next (symmetric buffers mapped
over HIP IPC, flags, call epochs, copy-engine queues where a Cell uses them). A Cell keeps what it needs in an
explicit context: the caller creates it, collectively on every rank of an initialized `torch.distributed` group (one
GPU per rank), passes it to every call, and releases it, collectively, when done (README rule 7). Every rank makes
the same calls in the same order.

## No contract yet

There is no `dispatch/all_to_all/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them and they
have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call means.
`check` holds every Cell of the operator to the same shape fields (m, n, ranks). A contract would define the
operands and dtypes, the context, the order of the reduction where there is one, a harness that runs several ranks,
and the shapes every Cell's evidence includes.

## Layout

```text
all_to_all/<gfx ID>/<cell>/   # written for one architecture
all_to_all/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator all_to_all` lists the Cells from their manifests. Adding one edits
nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build all_to_all/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  all_to_all/<arch>/<cell>
```

A Cell of several ranks needs several GPUs visible to its tests (`HIP_VISIBLE_DEVICES`); its tests say how many and
how they start the ranks. Communication is validated on one node only.
