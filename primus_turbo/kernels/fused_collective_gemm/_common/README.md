# Components of the collective + GEMM kernels

Code that several Cells of `fused_collective_gemm/` are built from. Code that kernels outside this directory use too
is in [`primus_turbo/common/`](../../../common/README.md).

| Component | Provides | Used by |
|---|---|---|
| `hip/zero_gemm` | the bf16 GEMM on HipKittens for gfx950 and gfx1250: the tile (`tile/`), and its schedules and epilogues around a collective (`collective/`) | the `bf16_zero_sdma_hip` Cells |

## Use a component

In the Cell's `manifest.yaml`, name it by its path under `kernels/`:

```yaml
common_deps: [hip/base, fused_collective_gemm/_common/hip/zero_gemm]
```

In its `build.sh`, `$GROUP_COMMON` is this directory:

```bash
-I"$GROUP_COMMON/hip/zero_gemm" "$GROUP_COMMON/hip/zero_gemm/collective/gfx950/zero_collective_gemm.cu"
```

Each Cell compiles the component into its own library with its own flags. A change to a component rebuilds every Cell
that names it, so test all of them.

## Add a component

Put it in `<technology>/<component>/` with a `component.yaml` (`owner`, `description`, `common_deps`), once two Cells
here are built from the same code. It may use components of `primus_turbo/common/` and of this directory, never a Cell.
Which tile a shape runs, how operands are cut into pieces and other tuning stay in the Cell.
