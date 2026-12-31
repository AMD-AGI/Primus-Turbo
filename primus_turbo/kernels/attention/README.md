# Attention kernels

Dense softmax attention, forward and backward: multi-head, grouped-query and multi-query (`hq` a multiple of `hk`),
and MLA-shaped heads whose value width differs from the query/key width (`dqk` 192, `dv` 128), with the options a
Cell claims (causal, sliding window, attention sink, softmax scale, deterministic backward).

```text
out = softmax(scale * q @ k.T + mask) @ v          lse = logsumexp of the scaled scores (fp32)
```

Not here: sparse MLA ([`sparse_mla/`](../sparse_mla/README.md)), flex attention with mask and score mods
([`flex_attention/`](../flex_attention/README.md)), and attention with the context-parallel exchange inside its
kernels ([`attention_all_gather_kv/`](../attention_all_gather_kv/README.md),
[`attention_all_to_all/`](../attention_all_to_all/README.md)).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which `attention`
does not have yet.

## Calls

A Cell has the entries `fwd` and `bwd`, used together: `bwd` takes the `out` and the saved state (`lse`) of one
`fwd` call of the same Cell, with the same options. A forward and a backward are one Cell when the backward reads
what that forward saved; a Cell with only `fwd` or only `bwd` says in its `contract` which saved state it produces
or reads. How q, k and v are stored (bshd, sbhd, thd, ...) is part of each Cell's contract.

## No contract yet

There is no `dispatch/attention/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them and they
have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call means.
`check` holds every Cell of the operator to the same shape fields (b, sq, sk, hq, hk, dqk, dv). A contract would
define the operands of `fwd` and `bwd` (two entries; the tools allow one `run` entry per Cell once a contract states
`OPERANDS`), the storage orders as layouts, the options as forms (causal, window, sink, softmax scale,
deterministic, dropout state), one definition of `lse` that every Cell's backward can read, and the shapes every
Cell's evidence includes; FP8 and variable-length calls would be contracts of their own.

## Layout

```text
attention/<gfx ID>/<cell>/   # written for one architecture
attention/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator attention` lists the Cells from their manifests. Adding one edits
nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build attention/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  attention/<arch>/<cell>
```
