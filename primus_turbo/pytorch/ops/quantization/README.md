# Quantization of GEMM operands

FP8, MXFP8 and MXFP4 codes and scales of a tensor, in one or in both directions, dense or per expert. To call
the quantizers, see [`docs/supported_ops.md`](../../../../docs/supported_ops.md).

This package is the operator: the front end, [`fp8_fp4.py`](fp8_fp4.py) and [`fp6.py`](fp6.py), and
[`dispatch/api.py`](dispatch/api.py), which says which kernel quantizes a tensor. There are no Cells here: the kernels
are [components](../../../common/README.md), because each GEMM operand format is written by one of them and read by
several Cells.

| Kernels | Component |
|---|---|
| FlyDSL: MXFP8 and MXFP4 in both directions from one read; `gfx1250/` writes the layout of that MX GEMM | `common/flydsl/quantization` |
| HIP: every format, one direction or both, and the dequantizers | `common/hip/quantization` |
| Triton: FP8 with one scale per block | `common/triton/quantization` |

FP8 with a scale per tensor or per row, MXFP6 and the MX dequantizers have one kernel each. Nothing is chosen for
them, so they are not in `dispatch/api.py`: `fp8_fp4.py` and `fp6.py` bind the native operators.
