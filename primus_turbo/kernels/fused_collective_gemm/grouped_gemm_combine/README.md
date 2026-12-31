# Grouped GEMM fused with the expert combine

The grouped GEMM of each rank's experts, whose rows go back to the ranks of their tokens as they are computed and are
summed there:

`y[t]` = sum of `a[p] @ op(w[e(p)])` over the rows `p` with `token(p) = t`, on any rank

`token(p)` is the token of row `p` and `e(p)` its expert. `op(w)` is `w.T` (NT) or `w` (NN). `a` and the weights `w` of
the rank's own experts are rank-local. A routing weight is in `a` already.

The rows and their tokens are given by the routing tables that
[`dispatch_grouped_gemm`](../dispatch_grouped_gemm/README.md) made.

Not here: the combine without a GEMM ([`ep_dispatch_combine/`](../../ep_dispatch_combine/README.md)).

## Where MegaMoE uses it

| Pass | Stage 1 (`w1`) | Stage 2 (`w2`) |
|---|---|---|
| forward | [`dispatch_grouped_gemm`](../dispatch_grouped_gemm/README.md), NT: tokens to `l1` | **this**, NT: activated `l1` to `y` |
| backward | **this**, NN: gradient of `l1` to that of `x` | [`dispatch_grouped_gemm`](../dispatch_grouped_gemm/README.md), NN: gradient of `y` to that of the activated `l1` |

The activation between the stages and the gradients of `w1` and `w2` are not part of this operator: see
[`grouped_gemm_glu/`](../../grouped_gemm_glu/README.md) and [`grouped_gemm/`](../../grouped_gemm/README.md).

## Layout

```text
grouped_gemm_combine/
  gfx950/
    bf16_cu_flydsl/      # src/, tests/, benchmark/
    mxfp8_cu_flydsl/
  gfx1250/
    bf16_cu_flydsl/
    bf16_zero_sdma_flydsl/
    bf16_zero_sdma_hip/
    mxfp8_cu_flydsl/
```

The directories are empty: there is no Cell yet. One becomes a Cell when it has a `manifest.yaml`; the `.gitkeep`
files go then. `cu` says that compute units move the tokens, `zero_sdma` that the copy engines do, from packets the GPU
posts itself.
