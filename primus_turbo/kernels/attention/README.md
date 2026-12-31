# Attention kernels

Dense softmax attention, forward and backward: multi-head, grouped-query and multi-query (`hq` a multiple of `hk`),
and MLA-shaped heads whose value width differs from the query / key width (`dqk` 192, `dv` 128), with the options a
Cell claims (causal, sliding window, attention sink).

```text
out = softmax(softmax_scale * q @ k.T + mask) @ v
```

Not here: flex attention with mask and score mods ([`flex_attention/`](../flex_attention/README.md)); sparse MLA and
attention with a context-parallel exchange inside its kernels would be operators of their own.

This directory is for people who write kernels. Which Cell runs a call would be the operator's dispatch, which
attention does not have yet: the front ends call their own kernels.

## Layout

```text
attention/<gfx ID>/<cell>/   # written for one architecture
attention/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator attention` lists the Cells from their manifests. Adding one edits
nothing in this file.

## Contract

A Cell implements one contract, a module of
[`pytorch/ops/attention/contracts/`](../../pytorch/ops/attention/contracts/__init__.py), and names it with `harness`:

| Contract | Operands |
|---|---|
| `attention` | bf16 / fp16, stored `bshd`, `sbhd` or `bhsd` (the layouts) |
| `attention_fp8` | FP8 E4M3 with one scale per block of 64 rows, stored `bshd` |

A call is a forward and the backward that reads what it saved, so a Cell has two entries, `fwd` and `bwd` (the
contract's `ENTRIES`), with the arguments the contract lists (`OPERANDS`, then the keywords `causal`, `softmax_scale`,
`window`, `sink`); more keywords of its own, with defaults, are allowed. What `lse` holds between them is the Cell's
own: the harness hands the `out` and `lse` of a Cell's `fwd` to the same Cell's `bwd`, and compares `out`, `dq`, `dk`,
`dv` (and `dsink`) with an fp32 reference. A forward and a backward that are not used together, or that read another
Cell's saved state, do not fit these contracts.

**Forms.** `causal`, a `window` and a `sink` are forms (`TAKES`): a Cell lists under `takes` in its manifest what it
runs beside the default (no mask, no sink), refuses the rest with `ValueError`, and is checked and recorded form by
form. The mask is aligned to the bottom right.

Variable-length (THD) calls would be a contract of their own.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same contract and technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build attention/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  attention/<arch>/<cell>
python -m primus_turbo.kernels bench attention/<arch>/<cell> --record    # nothing else on the GPU
python -m primus_turbo.kernels evidence attention/<arch>/<cell>
```
