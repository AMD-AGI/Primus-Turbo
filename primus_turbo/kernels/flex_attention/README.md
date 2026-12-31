# Flex attention kernels

Attention with a mask and a score modification chosen from a fixed menu (causal, sliding window and document masks;
soft-capping), forward and backward. A user's arbitrary Python mod is not a kernel's input: a Cell lists the masks
and mods it runs and refuses every other one.

Not here: plain softmax attention ([`attention/`](../attention/README.md)).

This directory is for people who write kernels. Which Cell runs a call would be the operator's dispatch, which flex
attention does not have yet: the front ends call their own kernels.

## Layout

```text
flex_attention/<gfx ID>/<cell>/   # written for one architecture
flex_attention/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator flex_attention` lists the Cells from their manifests. Adding one
edits nothing in this file.

## Contract

The Cells implement [`pytorch/ops/flex_attention/contracts/flex_attention.py`](../../pytorch/ops/flex_attention/contracts/flex_attention.py):
dense calls, bf16 / fp16, operands stored `bshd` or `bhsd`. A call has three entries used together (the contract's
`ENTRIES`): `prepare` makes the explicit mask context of a mask spec, which the caller keeps while it runs calls with
it and releases by dropping it; `forward` writes `out` and `lse`, `backward` writes `dq`, `dk` and `dv`, all of them
preallocated by the caller. More keywords of a Cell's own, with defaults, are allowed (the variable-length arguments,
for instance).

**Forms.** The `mask` (`none`, `causal`, `sliding_window`, `document`) and the `score_mod` (`none`, `softcap`) are forms
(`TAKES`): a Cell lists under `takes` what it runs, refuses the rest with `ValueError`, and is checked against an fp32
reference and recorded form by form. The masks are aligned to the top left.

Variable-length calls (`cu_seqlens`) and the relative-bias score mod are not in the contract yet.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels test  flex_attention/<arch>/<cell>
python -m primus_turbo.kernels bench flex_attention/<arch>/<cell> --record    # nothing else on the GPU
python -m primus_turbo.kernels evidence flex_attention/<arch>/<cell>
```
