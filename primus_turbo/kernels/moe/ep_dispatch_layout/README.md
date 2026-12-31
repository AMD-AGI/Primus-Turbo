# Expert-parallel dispatch layout

The counts an expert-parallel dispatch needs, from the routing alone: for `topk_idx [tokens, topk]` (an expert, or
-1 for none) and experts split evenly over the ranks, the tokens per rank, the tokens per expert and which ranks
each token goes to. Exact integer results.

Not here: the dispatch and combine themselves ([`ep_dispatch_combine/`](../ep_dispatch_combine/README.md)), which
take these counts.

All operators of a mixture of experts: [`moe/`](../README.md).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`ep_dispatch_layout` does not have yet.

## Calls

A Cell has one entry; it runs on one GPU and needs no state.

## No contract yet

There is no `dispatch/ep_dispatch_layout/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them
and they have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call
means. `check` holds every Cell of the operator to the same shape fields (tokens, experts, topk, ranks). A contract
would define the operands and outputs and the shapes every Cell's evidence includes.

## Layout

```text
moe/ep_dispatch_layout/<gfx ID>/<cell>/   # written for one architecture
moe/ep_dispatch_layout/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator ep_dispatch_layout` lists the Cells from their manifests. Adding one
edits nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build ep_dispatch_layout/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  ep_dispatch_layout/<arch>/<cell>
```
