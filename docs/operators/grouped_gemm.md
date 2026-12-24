# Grouped GEMM

One GEMM per group in one launch: `out[rows of g] = a[rows of g] @ op(b[g])`, where the rows of `a`
are sorted by group and `group_lens[g]` says how many belong to group `g`. It is the expert layer of
a mixture of experts: `a` holds the routed tokens, `b[g]` the weight of expert `g`. Forward and
backward, in BF16 / FP16, FP8, MXFP8 and MXFP4. This page says how to call it and how to choose what
runs. The kernels themselves are in
[`primus_turbo/kernels/grouped_gemm`](../../primus_turbo/kernels/grouped_gemm/README.md).

## Usage

| Operator (`turbo.ops.`) | Precision | gfx942 | gfx950 | gfx1250 | Default backend |
|---|---|:-:|:-:|:-:|---|
| `grouped_gemm` | BF16, FP16 | ✅ | ✅ | ✅ | TRITON |
| `grouped_gemm_fp8` | FP8, one scale per tensor | ✅ | ✅ | ✅ | FLYDSL |
| | FP8, a scale per row or per block | ✅ | ✅ | ✅ | TRITON |
| | MXFP8 | — | ✅ | ✅ | FLYDSL |
| `grouped_gemm_fp4` | MXFP4 | — | ✅ | ✅ | FLYDSL |

All three take `(a, b, group_lens, group_offs=None, trans_b=..., ...)`:

- `a` is `[M, K]` with `M = sum(group_lens)`.
- `b` is `[G, K, N]`, or `[G, N, K]` with `trans_b=True` (the layout of stacked `Linear` weights).
  `trans_b` defaults to `False` for `grouped_gemm` and `True` for the low-precision operators.
- `group_lens` is `[G]`, int64, on the GPU; a group may be empty. `group_offs` (`[G + 1]`, the
  exclusive prefix sum) is computed when not given.
- The result is `[M, N]`. All three support autograd: the gradient of `a` is a grouped GEMM over the
  same rows (grouped-M), the gradient of `b` one GEMM per group whose contraction length varies
  (variable-K).

### BF16 / FP16

```python
import torch
import primus_turbo.pytorch as turbo

G, N, K = 4, 256, 512
group_lens = torch.tensor([32, 16, 48, 32], dtype=torch.long, device="cuda")
a = torch.randn(int(group_lens.sum()), K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)

c = turbo.ops.grouped_gemm(a, b, group_lens, trans_b=True)   # [128, 256]
```

The weights may also be a list of up to 4 tensors (segments) whose groups follow one another, for
example a layer's own experts and the replicas it holds of others. They run in one launch per pass
without being copied together. Segments run on the TRITON backend only.

```python
experts = torch.randn(3, N, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)   # groups 0..2
replicas = torch.randn(1, N, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # group 3
c = turbo.ops.grouped_gemm(a, [experts, replicas], group_lens, trans_b=True)
```

`schedule="work_steal"` (TRITON, CK) lets idle workgroups take tiles of busy groups, for skewed
routing; it needs `num_cu=None`. `num_cu` caps the compute units a launch uses.

### FP8

The operator takes BF16 / FP16 tensors and quantizes them in the forward and the backward.

```python
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, Format, ScalingGranularity

config = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.TENSORWISE)  # or ROWWISE, BLOCKWISE
c = turbo.ops.grouped_gemm_fp8(a, b, group_lens, trans_b=True, config=config)
```

### MXFP8

```python
from primus_turbo.pytorch.core.low_precision import ScaleDtype

config = Float8QuantConfig(granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32, scale_dtype=ScaleDtype.E8M0)
c = turbo.ops.grouped_gemm_fp8(a, b, group_lens, trans_b=True, config=config)
```

On gfx1250 the FLYDSL kernels take E4M3 with BF16 inputs and output and weight dimensions that are
multiples of 32; any other call runs on TRITON.

### MXFP4

```python
from primus_turbo.pytorch.core.low_precision import Float4QuantConfig

c = turbo.ops.grouped_gemm_fp4(a, b, group_lens, trans_b=True, config=Float4QuantConfig())
```

The recipe, its config fields and limits: [MXFP4](../features/mxfp4.md).

### Quantized operands

The low-precision operators also take a `QuantizedTensor` (or a `QuantizedTensorPair` with its
column-wise copy) and then skip that quantization; this is how a framework caches quantized weights
across micro-batches. `turbo.ops.grouped_quantize_fp8`, `grouped_quantize_fp4` and their
`_with_trans` forms produce them.

### Fused gradient accumulation

```python
b.main_grad = torch.zeros_like(b)
c = turbo.ops.grouped_gemm(a, b, group_lens, trans_b=True, fuse_bgrad_accum_pattern="megatron")
c.sum().backward()
# b.main_grad += the gradient, in the epilogue of the variable-K kernel. b.grad receives a
# placeholder: do not read or add it.
```

With segments, every segment carries its own `main_grad`, all in one dtype.

### Layer and JAX

`turbo.modules.GroupedLinear` wraps `grouped_gemm`. In JAX, `primus_turbo.jax.lax.grouped_gemm` and
`grouped_gemm_fp8` take `(a, b, group_lens, group_offs=None, ...)` with the same meaning and support
`jax.grad`.

## Choosing the kernel

Selection works as for the [dense GEMM](gemm.md#choosing-the-kernel): a pin in code wins over
`PRIMUS_TURBO_GROUPED_GEMM_BACKEND`, which wins over auto-tune, which wins over the default.

```python
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType

GlobalBackendManager.set_grouped_gemm_backend(BackendType.FLYDSL)               # every precision
GlobalBackendManager.set_grouped_gemm_backend(auto_tune=True, precision=PrecisionType.FP8)
```

```bash
export PRIMUS_TURBO_GROUPED_GEMM_BACKEND=FLYDSL
export PRIMUS_TURBO_GROUPED_GEMM_BACKEND=fp8:autotune,other:ck
```

| Operator | Backends |
|---|---|
| `grouped_gemm` | TRITON, FLYDSL (gfx950, gfx1250), CK (not gfx1250), HIPBLASLT; segments: TRITON |
| `grouped_gemm_fp8` | FLYDSL (tensorwise and MXFP8 on gfx950; MXFP8 on gfx1250), TRITON (every format; MXFP8 not on gfx942), CK (tensorwise, rowwise; not gfx1250), HIPBLASLT (tensorwise) |
| `grouped_gemm_fp4` | FLYDSL (gfx950), TRITON (not gfx942) |

`PRIMUS_TURBO_DISPATCH_REPORT=<file>` writes which backend ran for each shape;
`PRIMUS_TURBO_STRICT_DISPATCH=1` makes a fallback from the default an error. All variables:
[environment](../env.md).

## Which configuration a shape runs

The FLYDSL kernels of gfx1250 keep tuned configurations per shape. To see which one a call takes
and where the next begins, without a GPU:

```bash
python -m primus_turbo.kernels list --operator grouped_gemm --arch gfx1250
python -m primus_turbo.kernels explain grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl g=32 n=6144 k=6144 m=16384
python -m primus_turbo.kernels explain grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl g=32 n=6144 k=6144 m=4096:65536
```

`m` is the total number of rows; the row a shape takes is chosen by the rows per group, `m // g`.
`python -m primus_turbo.kernels run <kernel id> g=... --bench` checks and times that shape.
