# Attention with an all-gather of K and V

Causal context-parallel attention in which the ranks exchange K and V inside the attention kernels: each rank holds
chunks of the sequence (zigzag order) with every head, pushes its K / V to the peers and attends while theirs
arrive; the backward returns the gradients of the remote keys to their owners.

Not here: attention on one GPU ([`attention/`](../attention/README.md)), the head-parallel (Ulysses) scheme
([`attention_all_to_all/`](../attention_all_to_all/README.md)).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`attention_all_gather_kv` does not have yet.

## Calls

A Cell has the entries `create_context`, `forward` and `backward`; `backward` takes what `forward` saved.

## State

A call of this operator needs state shared by the ranks or kept from one call to the next (symmetric buffers mapped
over HIP IPC, flags, call epochs, per-direction call counters). A Cell keeps what it needs in an explicit context:
the caller creates it, collectively on every rank of an initialized `torch.distributed` group (one GPU per rank),
passes it to every call, and releases it, collectively, when done (README rule 7). Every rank makes the same calls
in the same order.

## No contract yet

There is no `dispatch/attention_all_gather_kv/contracts/` yet, so the Cells name no `harness`: `bench` cannot time
them and they have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a
call means. `check` holds every Cell of the operator to the same shape fields (b, s, hq, hk, d, ranks). A contract
would define the entries, the placement of the sequence chunks over the ranks, the context and its size, a harness
that runs several ranks, and the shapes every Cell's evidence includes.

## Layout

```text
attention_all_gather_kv/<gfx ID>/<cell>/   # written for one architecture
attention_all_gather_kv/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator attention_all_gather_kv` lists the Cells from their manifests.
Adding one edits nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build attention_all_gather_kv/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  attention_all_gather_kv/<arch>/<cell>
```

A Cell of several ranks needs several GPUs visible to its tests (`HIP_VISIBLE_DEVICES`); its tests say how many and
how they start the ranks. Communication is validated on one node only.
