# Attention with its all-to-alls inside (Ulysses)

Head-parallel (Ulysses) causal attention in which the all-to-alls are inside the kernels: the forward pulls q / k /
v of this rank's heads from the token owners, attends and pushes the output back; the backward does the same for the
gradients.

Not here: attention on one GPU ([`attention/`](../attention/README.md)), the all-gather-KV scheme
([`attention_all_gather_kv/`](../attention_all_gather_kv/README.md)), and the GEMMs fused with an all-to-all around
attention ([`gemm_all_to_all/`](../gemm_all_to_all/README.md), [`all_to_all_gemm/`](../all_to_all_gemm/README.md)).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`attention_all_to_all` does not have yet.

## Calls

A Cell has the entries `create_context`, `forward` and `backward`; `backward` takes what `forward` saved.

## State

A call of this operator needs state shared by the ranks or kept from one call to the next (symmetric buffers mapped
over HIP IPC, flags, call epochs, two banks). A Cell keeps what it needs in an explicit context: the caller creates
it, collectively on every rank of an initialized `torch.distributed` group (one GPU per rank), passes it to every
call, and releases it, collectively, when done (README rule 7). Every rank makes the same calls in the same order.

## No contract yet

There is no `dispatch/attention_all_to_all/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them
and they have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call
means. `check` holds every Cell of the operator to the same shape fields (s, hq, hk, dqk, dv, ranks). A contract
would define the entries, the token and head placement over the ranks, the context and its size, a harness that runs
several ranks, and the shapes every Cell's evidence includes.

## Layout

```text
attention_all_to_all/<gfx ID>/<cell>/   # written for one architecture
attention_all_to_all/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator attention_all_to_all` lists the Cells from their manifests. Adding
one edits nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build attention_all_to_all/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  attention_all_to_all/<arch>/<cell>
```

A Cell of several ranks needs several GPUs visible to its tests (`HIP_VISIBLE_DEVICES`); its tests say how many and
how they start the ranks. Communication is validated on one node only.
