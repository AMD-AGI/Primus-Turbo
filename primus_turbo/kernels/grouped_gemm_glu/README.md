# Grouped GEMMs fused with a GLU

The grouped GEMMs of a mixture-of-experts MLP with the gated linear unit fused into their epilogue, one launch per
call:

| Kernel | Computes | Used for |
|---|---|---|
| GLU | `act = f(gate) * up` of the fc1 product per group; stores the pre-activation | fc1 forward |
| dGLU | the gradients of the pre-activation and of the routing probabilities | fc2 dgrad |

`f` is SiLU or GELU, with an optional clamp; the output can be quantized as it is stored. Operands are FP8 scaled
per tensor, MXFP8 or MXFP4.

Not here: plain grouped GEMMs ([`grouped_gemm/`](../grouped_gemm/README.md)).

This directory is for people who write kernels; which Cell runs a call is the operator's dispatch, which
`grouped_gemm_glu` does not have yet.

## Calls

A Cell has one entry, `run`. GLU and dGLU are separate Cells: they meet only through the plain tensor `intermediate`
that the GLU stores, so each is replaceable on its own.

## No contract yet

There is no `dispatch/grouped_gemm_glu/contracts/` yet, so the Cells name no `harness`: `bench` cannot time them and
they have no records; each Cell's own tests are its evidence, and its manifest's `contract` says what a call means.
`check` holds every Cell of the operator to the same shape fields (g, m, i, k). A contract would define the operands
of GLU and dGLU per precision (the scales, `probs`, `intermediate`, the optional quantized outputs and abs-max), the
activation and clamp as forms, the tolerance of the quantized outputs, and the shapes every Cell's evidence
includes.

## Layout

```text
grouped_gemm_glu/<gfx ID>/<cell>/   # written for one architecture
grouped_gemm_glu/generic/<cell>/    # source that fits several; the manifest lists those validated
```

`python -m primus_turbo.kernels list --operator grouped_gemm_glu` lists the Cells from their manifests. Adding one
edits nothing in this file.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules); use an existing Cell of the same technology as a reference.

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels build grouped_gemm_glu/<arch>/<cell>   # native Cells only, after an edit
python -m primus_turbo.kernels test  grouped_gemm_glu/<arch>/<cell>
```
