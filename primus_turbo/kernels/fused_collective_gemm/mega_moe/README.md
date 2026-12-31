# Mixture-of-experts layer with fused dispatch and combine

The expert layer of a mixture of experts over the `R` ranks of an expert-parallel group: the token exchange runs in the
same kernels as the grouped GEMMs. There is no Cell yet.

| Stage | Order | Rank `r` computes |
|---|---|---|
| `stage1` | dispatch, then grouped GEMM | `l1[p] = x[token(p)] @ w1[e(p)].T` for every row `p` routed to its experts |
| `stage2` | grouped GEMM, then combine | `y[t] = sum over the routes p of its token t of weight(p) * (act(l1[p]) @ w2[e(p)].T)` |

`token(p)` is the token of row `p`, on any rank, `e(p)` its expert and `weight(p)` its routing weight; `act` is the
gated activation. `x`, `y`, the routing (`topk_idx`, `topk_weights`) and the weights `w1`, `w2` of the rank's own
experts are rank-local.

Not here: dispatch and combine without a GEMM ([`ep_dispatch_combine/`](../../ep_dispatch_combine/README.md)), and the
grouped GEMM with its activation on one rank ([`grouped_gemm_glu/`](../../grouped_gemm_glu/README.md)).

## Calls

One Cell holds both stages and their backward, because `stage2` and the backward passes read the routing tables that
`stage1` makes:

| Entry | Does |
|---|---|
| `context` | creates the state the ranks share (symmetric buffers, flags), collectively; the caller releases it |
| `stage1`, `stage2` | the forward; `stage1` returns the handle that `stage2` takes |
| `stage1_backward`, `stage2_backward` | the gradients of `x`, `w1` and `w2`, from the handle of the forward |

## Layout

```text
mega_moe/<gfx ID>/<cell>/   # one per precision and technology, e.g. gfx950/bf16_flydsl
```
