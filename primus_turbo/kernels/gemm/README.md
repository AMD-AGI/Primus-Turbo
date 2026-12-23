# Dense GEMM kernels

The kernels that compute `out[m, n] = op(a) @ op(b)` for one pair of matrices, in every operand format
(bf16, fp16, fp32, FP8, MX formats). Not here: grouped GEMM, and GEMMs fused with communication or an
activation; each is an operator of its own.

This directory is for people who write kernels. To call the GEMM, see
[`docs/operators/gemm.md`](../../../docs/operators/gemm.md).

## Layout

```text
gemm/<gfx ID>/<cell>/     # Cells written for one architecture
gemm/generic/<cell>/      # Cells whose source fits several; the manifest names them
gemm/_harness/            # the contracts the Cells implement and are judged by
```

## Finding a kernel

```bash
python -m primus_turbo.kernels list --operator gemm [--arch gfx950] [--json]
```

This reads the manifests, which are the only place where a kernel's precision, layout, shapes and backend
are stated. A new Cell shows up by itself: nothing in this file or above it is edited.

## Contract

A Cell implements one harness: its call signature, operand layouts, reference result, tolerances and
timing. The manifest names it with `harness`, by default `gemm`. They are the `gemm*.py` modules of
[`_harness/`](_harness/__init__.py); each module's docstring is the contract.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules). For one Cell, on a GPU of its architecture:

```bash
python -m primus_turbo.kernels check
pytest --import-mode=importlib primus_turbo/kernels/gemm/<arch>/<cell>
python -m primus_turbo.kernels.gemm.<arch>.<cell>.benchmark.bench --record    # nothing else on the GPU
python -m primus_turbo.kernels evidence gemm/<arch>/<cell>
```
