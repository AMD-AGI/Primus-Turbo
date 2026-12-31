# Expert dispatch fused with a grouped GEMM

Each rank sends its tokens to the ranks of their experts, and the grouped GEMM of an expert starts once that expert's
tokens are there:

`out[p] = x[token(p)] @ op(w[e(p)])` for every row `p` routed to this rank's experts

`token(p)` is the token of row `p`, on any rank, and `e(p)` its expert. `op(w)` is `w.T` (NT) or `w` (NN). `x`, its
routing and the weights `w` of the rank's own experts are rank-local.

The dispatch also makes the routing tables (which token and expert each row belongs to, and where it came from).
[`grouped_gemm_combine`](../grouped_gemm_combine/README.md) takes them to send the rows back.

Not here: the dispatch without a GEMM ([`ep_dispatch_combine/`](../../ep_dispatch_combine/README.md)).

## Where MegaMoE uses it

| Pass | Stage 1 (`w1`) | Stage 2 (`w2`) |
|---|---|---|
| forward | **this**, NT: tokens to `l1` | [`grouped_gemm_combine`](../grouped_gemm_combine/README.md), NT: activated `l1` to `y` |
| backward | [`grouped_gemm_combine`](../grouped_gemm_combine/README.md), NN: gradient of `l1` to that of `x` | **this**, NN: gradient of `y` to that of the activated `l1` |

The activation between the stages and the gradients of `w1` and `w2` are not part of this operator: see
[`grouped_gemm_glu/`](../../grouped_gemm_glu/README.md) and [`grouped_gemm/`](../../grouped_gemm/README.md).

## Layout

```text
dispatch_grouped_gemm/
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
