# Supported operators

The operators of this branch: dense GEMM and grouped GEMM, with the quantizers their low-precision
forms need. Every operator below implements backward unless marked "fwd only".

Legend: ✅ supported · — not supported or not validated. GPUs: gfx942 (MI300X / MI325X), gfx950
(MI350X / MI355X), gfx1250 (MI455X).

## PyTorch operators

Available as `turbo.ops.<name>` (`import primus_turbo.pytorch as turbo`).

### Dense GEMM

Usage and backends: [Dense GEMM](operators/gemm.md).

| Op | Precision | gfx942 | gfx950 | gfx1250 |
|---|---|:-:|:-:|:-:|
| `gemm` | BF16 / FP16 / FP32 | ✅ | ✅ | ✅ |
| `gemm_fp8` | FP8 tensorwise, rowwise, blockwise | ✅ | ✅ | ✅ |
| | MXFP8 | — | ✅ | ✅ |
| `gemm_fp6` | MXFP6 | — | ✅ | — |
| `gemm_fp4` | MXFP4 | — | ✅ | — |

### Grouped GEMM

Usage and backends: [Grouped GEMM](operators/grouped_gemm.md). Each has a grouped-M kernel for the
forward and the gradient of `a`, and a variable-K kernel for the gradient of `b`.

| Op | Precision | gfx942 | gfx950 | gfx1250 |
|---|---|:-:|:-:|:-:|
| `grouped_gemm` | BF16 / FP16 | ✅ | ✅ | ✅ |
| `grouped_gemm_fp8` | FP8 tensorwise | ✅ | ✅ | ✅ |
| | FP8 rowwise | ✅ | ✅ | — |
| | MXFP8 | — | ✅ | ✅ |

### Quantization

Forward-only utilities that produce the operands of the low-precision GEMMs; the `_with_trans`
forms also emit the transposed copy the backward needs.

| Op | Precision | gfx942 | gfx950 | gfx1250 |
|---|---|:-:|:-:|:-:|
| `quantize_fp8`, `dequantize_fp8` | FP8 tensorwise, rowwise, blockwise | ✅ | ✅ | ✅ |
| | MXFP8 | — | ✅ | ✅ |
| `quantize_fp8_with_trans` | FP8 blockwise | ✅ | ✅ | ✅ |
| | MXFP8 | — | ✅ | ✅ |
| `quantize_fp8_with_fp4_trans` | MXFP8 rows with an MXFP4 column copy | — | ✅ | — |
| `grouped_quantize_fp8` / `_with_trans`, `grouped_dequantize_fp8` | MXFP8 | — | ✅ | ✅ |
| `quantize_fp4`, `quantize_fp4_with_trans`, `dequantize_fp4` | MXFP4 | — | ✅ | ✅ |
| `grouped_quantize_fp4` / `_with_trans`, `grouped_dequantize_fp4` | MXFP4 | — | ✅ | ✅ |

`set_sr_seed` and `sr_step_seed` seed the stochastic rounding of gradients.

## PyTorch modules

`primus_turbo.pytorch.modules`:

| Module | Wraps |
|---|---|
| `Linear` | `gemm` |
| `Float8Linear` | `gemm_fp8` |
| `GroupedLinear` | `grouped_gemm` |

## JAX operators

`primus_turbo.jax.lax`:

| Op | Fwd / Bwd |
|---|---|
| `grouped_gemm` | ✅ / ✅ |
| `grouped_gemm_fp8` | ✅ / ✅ |
| `grouped_gemm_hipblaslt` | ✅ / ✅ |
| `compute_group_offs` | ✅ / – (index helper) |
| `quantize_fp8`, `dequantize_fp8`, `quantize_fp8_tensorwise_rows` | ✅ / – |

## Kernels

The kernels behind these operators, with their architecture, precision, layout and shapes, are
listed from their manifests:

```bash
python -m primus_turbo.kernels list [--operator gemm|grouped_gemm] [--arch gfx950]
```

Another repository asks what an installed Primus-Turbo has with `primus_turbo.capabilities`
(`python -m primus_turbo.capabilities --arch gfx1250` prints the features). With the architecture
named, the query needs no GPU and imports no framework.
