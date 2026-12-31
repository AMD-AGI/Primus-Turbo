# Sparse MLA kernels

Single-latent sparse MLA attention (DeepSeek style), forward and backward: every query token attends to the `topk`
rows of a shared latent `kv` that `topk_indices` names (-1 for none), with an optional per-head attention sink.

```text
out[t, h] = softmax(scale * q[t, h] @ kv[idx[t]].T) @ kv[idx[t], :dv]        lse[t, h] in fp32
```

Not here: dense attention, including MLA-shaped dense heads ([`attention/`](../attention/README.md)).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`sparse_mla` does not have yet.

## Calls

A Cell has one entry, `fwd` or `bwd`. They are separate Cells because they are replaceable on their own: a backward
takes `o` and `lse` as any forward of this operator returns them (natural log, sink included), as its `contract`
states.

## No contract yet

There is no `dispatch/sparse_mla/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them and they
have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call means.
`check` holds every Cell of the operator to the same shape fields (tokens, heads, kv_rows, topk, dqk, dv). A
contract would define the operands of the forward and of the backward, the index and sink conventions, the shape of
`lse`, and the shapes every Cell's evidence includes.

## Layout

```text
sparse_mla/<gfx ID>/<cell>/   # written for one architecture
sparse_mla/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator sparse_mla` lists the Cells from their manifests. Adding one edits
nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build sparse_mla/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  sparse_mla/<arch>/<cell>
```
