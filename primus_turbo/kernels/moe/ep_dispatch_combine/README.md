# Expert-parallel dispatch and combine

Mixture-of-experts token exchange over the ranks of an expert-parallel group: `dispatch` sends each token (and its
scales, top-k indices and weights) to the ranks of its experts; `combine` returns the experts' outputs to the token
owners and sums them with the routing weights.

Not here: the dispatch layout ([`ep_dispatch_layout/`](../ep_dispatch_layout/README.md)).

All operators of a mixture of experts: [`moe/`](../README.md).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`ep_dispatch_combine` does not have yet.

## Calls

A Cell has the entries `context`, `dispatch` and `combine`, which work together: `combine` takes the handle of a
`dispatch` of the same context. Options (cached handles, worst-case token counts, asynchronous completion events,
streams) are in each Cell's `contract`.

## State

A call of this operator needs state shared by the ranks or kept from one call to the next (symmetric buffers mapped
over HIP IPC, flags, call epochs, receive counters or SDMA queues). A Cell keeps what it needs in an explicit
context: the caller creates it, collectively on every rank of an initialized `torch.distributed` group (one GPU per
rank), passes it to every call, and releases it, collectively, when done (README rule 7). Every rank makes the same
calls in the same order.

## No contract yet

There is no `dispatch/ep_dispatch_combine/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them
and they have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call
means. `check` holds every Cell of the operator to the same shape fields (tokens, hidden, experts, topk, ranks). A
contract would define the three entries and the handle, the context, the precisions of the tokens and scales, a
harness that runs several ranks, and the shapes every Cell's evidence includes.

## Layout

```text
moe/ep_dispatch_combine/<gfx ID>/<cell>/   # written for one architecture
moe/ep_dispatch_combine/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator ep_dispatch_combine` lists the Cells from their manifests. Adding
one edits nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build ep_dispatch_combine/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  ep_dispatch_combine/<arch>/<cell>
```

A Cell of several ranks needs several GPUs visible to its tests (`HIP_VISIBLE_DEVICES`); its tests say how many and
how they start the ranks. Communication is validated on one node only.
