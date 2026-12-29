# Grouped GEMM

One GEMM per group in one launch: `out[rows of g] = a[rows of g] @ op(b[g])`, where the rows of `a`
are sorted by group and `group_lens[g]` says how many belong to group `g`. It is the expert layer of
a mixture of experts: `a` holds the routed tokens, `b[g]` the weight of expert `g`. Forward and
backward, in BF16 / FP16, FP8 and MXFP8. This page says how to call it and how to choose what
runs. The kernels themselves are in
[`primus_turbo/kernels/grouped_gemm`](../../primus_turbo/kernels/grouped_gemm/README.md).

## Usage

| Operator (`turbo.ops.`) | Precision | gfx942 | gfx950 | gfx1250 | Default backend |
|---|---|:-:|:-:|:-:|---|
| `grouped_gemm` | BF16, FP16 | ✅ | ✅ | ✅ | FLYDSL (gfx950, gfx1250), CK (gfx942) |
| `grouped_gemm_fp8` | FP8, one scale per tensor | ✅ | ✅ | ✅ | CK, HIPBLASLT (gfx1250) |
| | FP8, a scale per row | ✅ | ✅ | — | CK |
| | MXFP8 | — | ✅ | ✅ | FLYDSL |

FLYDSL runs Kernel Cells; CK and HIPBLASLT are libraries. HIPBLASLT runs one GEMM per group and reads
the lengths on the host, so where it is the default, or the fallback, expect a launch per group.

Both take `(a, b, group_lens, group_offs=None, trans_b=..., ...)`:

- `a` is `[M, K]` with `M = sum(group_lens)`.
- `b` is `[G, K, N]`, or `[G, N, K]` with `trans_b=True` (the layout of stacked `Linear` weights).
  `trans_b` defaults to `False` for `grouped_gemm` and `True` for the low-precision operators.
- `group_lens` is `[G]`, int64, on the GPU; a group may be empty. `group_offs` (`[G + 1]`, the
  exclusive prefix sum) is computed when not given.
- The result is `[M, N]`. Both support autograd: the gradient of `a` is a grouped GEMM over the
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

`schedule="static"` is the only schedule: `"work_steal"` (CK's work-stealing kernels) is not a Kernel Cell and raises
`ValueError`. `num_cu` is a hint to the kernel: how many compute units a launch
uses is the kernel's own business, and one that has no such limit ignores it.

### FP8

The operator takes BF16 / FP16 tensors and quantizes them in the forward and the backward.

```python
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, Format, ScalingGranularity

config = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.TENSORWISE)  # or ROWWISE
c = turbo.ops.grouped_gemm_fp8(a, b, group_lens, trans_b=True, config=config)
```

One scale per block of 128 (`BLOCKWISE`) has no grouped kernel and raises.

### MXFP8

```python
from primus_turbo.pytorch.core.low_precision import ScaleDtype

config = Float8QuantConfig(granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32, scale_dtype=ScaleDtype.E8M0)
c = turbo.ops.grouped_gemm_fp8(a, b, group_lens, trans_b=True, config=config)
```

On gfx1250 the FLYDSL kernels take E4M3 with BF16 inputs and output and weight dimensions that are
multiples of 32; any other call raises.

### Quantized operands

`grouped_gemm_fp8` also takes a `QuantizedTensor` (or a `QuantizedTensorPair` with its column-wise
copy) and then skips that quantization; this is how a framework caches quantized weights across
micro-batches. `turbo.ops.grouped_quantize_fp8` and its `_with_trans` form produce them.

### Fused gradient accumulation

```python
b.main_grad = torch.zeros_like(b)
c = turbo.ops.grouped_gemm(a, b, group_lens, trans_b=True, fuse_bgrad_accum_pattern="megatron")
c.sum().backward()
# b.main_grad += the gradient, in the epilogue of the variable-K kernel. b.grad receives a
# placeholder: do not read or add it.
```

`grouped_gemm_fp8` has it for `TENSORWISE` and MXFP8; with `ROWWISE` it raises.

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

For bf16 / fp16 and MXFP8, one kernel can be pinned by its ID, as for `gemm`:
`PRIMUS_TURBO_GROUPED_GEMM_BACKEND=BF16:grouped_gemm/gfx950/bf16_tn_variable_k_flydsl` or
`FP8:grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl`, or `set_grouped_gemm_backend(kernel=..., precision=...)`. A
kernel runs one family: a variable-K kernel the gradient of `b`, a grouped-M kernel (`..._nt_grouped_m_...`,
`..._nn_grouped_m_...`) the forward or the gradient of `a`, as its layout says; the calls of the other family are
chosen as if nothing was pinned. A call it does not take raises with the reason, and so does every call when it is a
kernel of another operator or another FP8 scaling. Auto-tune times every kernel that takes the
call. For bf16 / fp16 it keeps the winner [on disk](gemm.md#auto-tune-of-gemm), in `grouped_gemm.json` and
`grouped_gemm_variable_k.json`; the group lengths are not part of the key, the total number of rows is. For FP8 the
winner is kept for the process.

| Operator | Backends |
|---|---|
| `grouped_gemm` | FLYDSL (gfx950, gfx1250), CK (not gfx1250), HIPBLASLT |
| `grouped_gemm_fp8` | FLYDSL (MXFP8), CK (tensorwise, rowwise; not gfx1250), HIPBLASLT (tensorwise) |

A gradient of `b` that is added into `main_grad` runs on HIPBLASLT, except on gfx1250 and for MXFP8,
where the FLYDSL kernel adds it.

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
