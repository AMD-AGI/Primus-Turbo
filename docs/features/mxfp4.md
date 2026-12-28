# MXFP4 quantization

## Summary

The MXFP4 quantizers write values in FP4 (E2M1, two per byte) with one E8M0 scale per block of 32 elements,
the operands of an MXFP4 GEMM. Their recipe options, after [arXiv:2509.25149](https://arxiv.org/pdf/2509.25149),
are in `ScalingRecipe`:

- 32 × 32 blocks (2D block quantization), so a weight and its transpose share scales;
- a random Hadamard transform (RHT) before quantizing, for the column-wise copy of the activations;
- stochastic rounding, for gradients.

This branch has no MXFP4 GEMM: `gemm_fp4`, and `gemm_fp8`'s MXFP4 backward, were removed and are to come back as
kernel implementations of the GEMM operator.

## Support matrix

| | gfx942 (MI300X / MI325X) | gfx950 (MI350X / MI355X) | gfx1250 (MI455X) |
|---|:-:|:-:|:-:|
| `quantize_fp4` / `quantize_fp4_with_trans`, `dequantize_fp4` | — | ✅ | ✅ |
| `grouped_quantize_fp4` / `_with_trans`, `grouped_dequantize_fp4` | — | ✅ | ✅ |

These ops need gfx950 or later and raise on gfx942. Frameworks: PyTorch. See
[Supported operators](../supported_ops.md).

## Usage

```python
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import ScalingGranularity, float4_e2m1fn_x2

q, scale = turbo.ops.quantize_fp4(x, float4_e2m1fn_x2, ScalingGranularity.MX_BLOCKWISE, block_size=32)
```

`QuantizedTensor` holds an MXFP4 tensor with its scales (and `QuantizedTensorPair` with its column-wise copy),
quantized with a `Float4QuantConfig`.

## Configuration

### `Float4QuantConfig`

| Field | Default | Meaning |
|---|---|---|
| `scale_rounding_mode` | `0` | Bias of the E8M0 scale exponent: 0 = half ULP, 1 = one ULP, 2 = three-eighths ULP ([arXiv:2607.24377](https://arxiv.org/abs/2607.24377)). |
| `use_preshuffle` | `False` | Write operands and scales in AITER's shuffled layout. |

The format (`E2M1_X2`), granularity (`MX_BLOCKWISE`), scale type (`E8M0`) and block size (32) are
the only supported values; other values raise.

## Further reading

- Tests: `tests/pytorch/ops/test_quantization.py`, `tests/pytorch/ops/test_quantization_mxfp8_mxfp4.py`
