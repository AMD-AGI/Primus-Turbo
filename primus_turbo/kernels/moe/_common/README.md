# Components of the mixture-of-experts kernels

Code that several Cells of `moe/` are built from. Code that kernels outside this directory use too is in
[`primus_turbo/common/`](../../../common/README.md).

| Component | Provides | Used by |
|---|---|---|
| `hip/zero_ep` | ZeroEP for gfx950 and gfx1250: its kernels and its host engine, over the SDMA queues of `hip/sdma` | the `bf16_zero_sdma_hip` Cells of `ep_dispatch_combine` |

## Use a component

In the Cell's `manifest.yaml`, name it by its path under `kernels/`:

```yaml
common_deps: [hip/base, hip/sdma, moe/_common/hip/zero_ep]
```

In its `build.sh`, `$GROUP_COMMON` is this directory:

```bash
-I"$GROUP_COMMON/hip/zero_ep" "$GROUP_COMMON/hip/zero_ep/ep/zero_ep.cu"
```

Each Cell compiles the component into its own library with its own flags. A change to a component rebuilds every Cell
that names it, so test all of them.

## Add a component

Put it in `<technology>/<component>/` with a `component.yaml` (`owner`, `description`, `common_deps`), once two Cells
here are built from the same code. It may use components of `primus_turbo/common/` and of this directory, never a Cell.
