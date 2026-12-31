# Mixture-of-experts kernels

The Cells here move the tokens of a mixture of experts between the `R` ranks of an expert-parallel group, one GPU each,
as the routing says; some compute the experts' grouped GEMM in the same call.

`x_s` is the tensor `x` that rank `s` holds; `r` is the rank whose output is shown. A row `p` is one token routed to one
expert: `token(p)` is its token, on any rank, `e(p)` its expert and `weight(p)` its routing weight.

| Operator | Rank `r` computes | Rank-local inputs | Architectures |
|---|---|---|---|
| [`ep_dispatch_layout`](ep_dispatch_layout/README.md) | the counts a dispatch needs: tokens per rank and per expert, and the ranks each token goes to | the routing of its tokens | gfx942, gfx950 |
| [`ep_dispatch_combine`](ep_dispatch_combine/README.md) | dispatch: `out_r[p] = x[token(p)]` for every row `p` of its experts; combine: `y_r[t]` = sum of `weight(p) * a[p]` over the rows `p` of its token `t` | dispatch: the tokens `x_r` and their routing; combine: the rows `a_r` of its experts | gfx942, gfx950, gfx1250 |
| [`dispatch_grouped_gemm`](dispatch_grouped_gemm/README.md) | dispatch, then grouped GEMM: `out_r[p] = x[token(p)] @ op(w[e(p)])` for every row `p` of its experts | the tokens `x_r` and their routing; the weights `w` of its experts | no Cell yet |
| [`grouped_gemm_combine`](grouped_gemm_combine/README.md) | grouped GEMM, then combine: `y_r[t]` = sum of `a[p] @ op(w[e(p)])` over the rows `p` of its token `t` | the rows `a_r` and the weights `w` of its experts | no Cell yet |

`op(w)` is `w.T` (NT) or `w` (NN).

ZeroEP and DeepEP are Cells of `ep_dispatch_combine`. MegaMoE is built from `dispatch_grouped_gemm` and
`grouped_gemm_combine`: stage 1 dispatches and stage 2 combines in the forward, the other way round in the backward.

Each Cell's `manifest.yaml` has the rest: the exact operands, shapes and limits, how the data moves, and what the Cell
was validated on.

Not here: the GEMMs of the experts on one GPU ([`grouped_gemm/`](../grouped_gemm/README.md),
[`grouped_gemm_glu/`](../grouped_gemm_glu/README.md)) and the other collectives fused with a GEMM
([`fused_collective_gemm/`](../fused_collective_gemm/README.md)).

## Test a Cell

A kernel ID is `<operator>/<arch>/<cell>`, without `moe/`:

```bash
python -m primus_turbo.kernels list --operator ep_dispatch_combine
cell=ep_dispatch_combine/gfx950/bf16_zero_sdma_hip
python -m primus_turbo.kernels build "$cell"    # native Cells only, after an edit
python -m primus_turbo.kernels test "$cell"     # needs one visible GPU per rank
```

These operators have no harness yet, so `run` and `bench` do not take their Cells; start a Cell's `benchmark/bench.py`
with `torchrun`.

## Add a kernel

| You have | Put it in |
|---|---|
| another implementation of an operator above: a new architecture, precision, technology or way to move the tokens | `<operator>/<arch>/<cell>/` |
| an operator that moves tokens by their routing and computes something else | a new `<operator>/` here, with a `README.md` |

Which Cell production runs is chosen in `primus_turbo/dispatch/`, not here.

Follow the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the [rules](../README.md#rules).
