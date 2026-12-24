# Grouped GEMM kernels

The kernels that compute one GEMM per group (expert) in one launch, where the length of each group is
known on the GPU only. Not here: the dense GEMM ([`gemm/`](../gemm/README.md)), and grouped GEMMs fused
with an activation (grouped MLP), with quantization of the output or with communication (MegaMoE); each is an
operator of its own.

This directory is for people who write kernels. To call the grouped GEMM, see
[`docs/examples.md`](../../../docs/examples.md).

## Two families

| Family | Computes | Used for | Lengths that vary |
|---|---|---|---|
| grouped-M | `out[rows of i] = a[rows of i] @ op(b[i])` | forward, gradient of `a` | rows of the output |
| variable-K | `out[i] = a[rows of i].T @ b[rows of i]` | gradient of `b` | contraction |

They are separate contracts and separate Cells: a kernel of one can be replaced without the other.

## Layout

```text
grouped_gemm/<gfx ID>/<cell>/     # Cells written for one architecture
grouped_gemm/_harness/            # the contracts the Cells implement and are judged by
```

`python -m primus_turbo.kernels list --operator grouped_gemm` lists the Cells from their manifests.
Adding one edits nothing in this file.

## Contract

A Cell implements one harness, a module of [`_harness/`](_harness/__init__.py) whose docstring is the
contract, and names it with `harness` (by default `grouped_gemm`). What decides the module:

- **the family**, as above;
- **how the operands are stored.** bf16 / fp16 have one form on every architecture. MXFP8 has plain
  row-major operands with raw scales on gfx950, and blocked operands with packed scales on gfx1250: two
  harnesses, because no kernel can take both. Neither is converted into the other to share one;
- **which offsets there are.** bf16 grouped-M has one table; MXFP8 grouped-M reads padded rows and writes tight
  ones, with a table for each; bf16 variable-K has offsets and true lengths.

What they have in common is in `_groups.py`: the splits of the rows that every check runs (balanced, ragged,
skewed, empty groups, a single group), the guarded output, the verdict per group, the timing protocol.
Overwriting is the call of every harness. Accumulating into `out` is a second entry of a variable-K
Cell, judged by `check_accumulate`.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules). For one Cell, on a GPU of its architecture:

```bash
python -m primus_turbo.kernels check
pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/<arch>/<cell>
python -m primus_turbo.kernels.grouped_gemm.<arch>.<cell>.benchmark.bench --record    # nothing else on the GPU
python -m primus_turbo.kernels evidence grouped_gemm/<arch>/<cell>
```
