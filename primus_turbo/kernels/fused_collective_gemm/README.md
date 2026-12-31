# Collective + GEMM kernels

A Cell here computes a collective and a GEMM as one call over `R` ranks, one GPU each.

`x_s` is the tensor `x` that rank `s` holds; `r` is the rank whose output is shown. Every operand is rank-local: only
what the collective names crosses ranks, and `b` never does.

| Operator | Order | Rank `r` computes | Rank-local inputs | Architectures |
|---|---|---|---|---|
| [`all_gather_gemm`](all_gather_gemm/README.md) | collective, then GEMM | `out_r = [a_0; ...; a_(R-1)] @ op(b_r)`, the `a_s` stacked by rows | `a_s [m, k]`, `b_r [n, k]` | gfx942, gfx950, gfx1250 |
| [`all_to_all_gemm`](all_to_all_gemm/README.md) | collective, then GEMM | `out_r = A_r @ b_r.T`, where columns `s*k : (s+1)*k` of `A_r` are rows `r*m : (r+1)*m` of `a_s` | `a_s [R*m, k]`, `b_r [n, R*k]` | gfx950, gfx1250 |
| [`gemm_all_to_all`](gemm_all_to_all/README.md) | GEMM, then collective | rows `s*m : (s+1)*m` of `out_r` are columns `r*n : (r+1)*n` of `a_s @ b_s.T` | `a_s [m, k]`, `b_s [R*n, k]` | gfx950, gfx1250 |
| [`gemm_reduce_scatter`](gemm_reduce_scatter/README.md) | GEMM, then collective | `out_r` = rows `r*m : (r+1)*m` of the sum over `s` of `a_s @ op(b_s)` | `a_s [R*m, k]`, `b_s [n, k]` | gfx942, gfx950, gfx1250 |
| [`mla_latent_all_gather_gemm`](mla_latent_all_gather_gemm/README.md) | collective, then GEMMs | the latent rows `[q_latent \| c_kv \| k_pe]` of all ranks, stacked, times the q, k and v up-projections of rank `r`'s heads (`k_pe` is copied into `k`, not multiplied) | the latents of `t` tokens; the weights of its heads | gfx950 |
| [`mla_latent_gemm_reduce_scatter`](mla_latent_gemm_reduce_scatter/README.md) | GEMMs, then collective | rows `r*t : (r+1)*t` of the sum over `s` of rank `s`'s partial latent gradients | the q, k and v gradients of its heads over all `R*t` tokens; the weights of its heads | gfx950 |
| [`mega_moe`](mega_moe/README.md) | dispatch, then grouped GEMM; grouped GEMM, then combine | the expert layer of a mixture of experts: its tokens go to the ranks of their experts and the weighted outputs come back | the tokens and their routing; the weights of its experts | no Cell yet |

`op(b)` is `b.T` (NT), in the generic Cells also `b` (NN, `b [k, n]`).

Each Cell's `manifest.yaml` has the rest: the exact operands, shapes and limits, how the data moves, when the GEMM
reads it, and what the Cell was validated on.

## Test a Cell

A kernel ID is `<operator>/<arch>/<cell>`, without `fused_collective_gemm/`:

```bash
python -m primus_turbo.kernels list --operator all_gather_gemm
cell=all_gather_gemm/gfx950/bf16_zero_sdma_hip
python -m primus_turbo.kernels build "$cell"    # native Cells only, after an edit
python -m primus_turbo.kernels test "$cell"     # needs one visible GPU per rank
```

These operators have no harness yet, so `run` and `bench` do not take their Cells; start a Cell's
`benchmark/bench.py` with `torchrun`.

## Add a kernel

| You have | Put it in |
|---|---|
| another implementation of an operator above: a new architecture, precision, technology or way to move the data | `<operator>/<arch>/<cell>/` |
| a fused operator that computes something else: another collective, another order, other operands | a new `<operator>/` here, with a `README.md` |
| code that several Cells here are built from | [`_common/`](_common/README.md) |

An operator's harness (`primus_turbo/dispatch/<operator>/contracts/`) validates and compares the Cells you name.
Which Cell production runs is chosen in `primus_turbo/dispatch/`, not here.

Follow the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the [rules](../README.md#rules).
