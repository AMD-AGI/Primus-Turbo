# Flex attention kernels

Attention with a mask and a score modification chosen from a fixed menu (causal, sliding window, document masks;
soft-capping, relative bias...), forward and backward, over dense or variable-length sequences. A user's arbitrary
Python mod is not a kernel's input: a Cell lists the masks and mods it runs and refuses every other one.

Not here: plain softmax attention ([`attention/`](../attention/README.md)).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`flex_attention` does not have yet.

## Calls

A Cell has three entries used together: `prepare` builds the explicit mask context (block lists or the kernels'
causal / window flags) that the caller keeps while it runs calls with that mask, `forward` and `backward` take it.
The menu of masks and mods, and what `backward` reads of `forward`, are in each Cell's `contract`.

## No contract yet

There is no `dispatch/flex_attention/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them and
they have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call means.
`check` holds every Cell of the operator to the same shape fields (b, sq, sk, hq, hk, dqk, dv). A contract would
define the three entries, the menu of masks and score mods as forms, the mask context, and the shapes every Cell's
evidence includes.

## Layout

```text
flex_attention/<gfx ID>/<cell>/   # written for one architecture
flex_attention/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator flex_attention` lists the Cells from their manifests. Adding one
edits nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build flex_attention/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  flex_attention/<arch>/<cell>
```
