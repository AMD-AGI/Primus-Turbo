# Dense GEMM

`out = op(a) @ op(b)` for one pair of matrices, forward and backward, in BF16 / FP16 / FP32, FP8,
MXFP8, MXFP6 and MXFP4. This page is the documentation of the GEMM: how to call it, how to choose
what runs, and, [for kernel developers](#kernels), which kernels there are.

- [Usage](#usage): [BF16](#bf16--fp16--fp32), [FP8](#fp8), [MXFP8](#mxfp8), [MXFP6](#mxfp6),
  [MXFP4](#mxfp4), [gradient accumulation](#fused-gradient-accumulation),
  [torch.compile](#torchcompile-and-checkpointing)
- [Choosing the kernel](#choosing-the-kernel)
- [Limits and known problems](#limits-and-known-problems)
- [Kernels](#kernels): Cells, harnesses, how to build, test and benchmark them

## Usage

| Operator (`turbo.ops.`) | Precision | gfx942 | gfx950 | gfx1250 | Default backend |
|---|---|:-:|:-:|:-:|---|
| `gemm` | BF16, FP16, FP32 | ✅ | ✅ | ✅ | HIPBLASLT |
| `gemm_fp8` | FP8, one scale per tensor | ✅ | ✅ | ✅ | HIPBLASLT |
| | FP8, a scale per row or per block | ✅ | ✅ | ✅ | TRITON |
| | MXFP8 | — | ✅ | ✅ | FLYDSL |
| `gemm_fp6` | MXFP6 | — | ✅ | — | FLYDSL |
| `gemm_fp4` | MXFP4 | — | ✅ | — | HIPBLASLT (AITER with `use_preshuffle`) |

All four take the same arguments: `(a, b, trans_a=False, trans_b=False, out_dtype=None, ...)`.

- `a` is `[M, K]`, or `[K, M]` with `trans_a=True`.
- `b` is `[K, N]`, or `[N, K]` with `trans_b=True`: the layout of a `torch.nn.Linear` weight.
- The result is `[M, N]`. Inputs are 2D tensors on one GPU. All four support autograd.
- The low-precision operators take plain BF16 / FP16 tensors and quantize them, in the forward and
  in the backward. They return BF16 / FP16.

As layers: `turbo.modules.Linear` runs `gemm`, `turbo.modules.Float8Linear` runs `gemm_fp8`.

### BF16 / FP16 / FP32

```python
import torch
import primus_turbo.pytorch as turbo

M, N, K = 512, 256, 1024
x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)  # like Linear.weight

y = turbo.ops.gemm(x, w, trans_b=True)  # [512, 256], bf16
y.square().mean().backward()            # x.grad, w.grad
```

`a` and `b` have the same dtype and are contiguous (`.contiguous()` after a transpose or a slice).
The default backend asserts this, for the gradient that comes back too: `y.sum().backward()` directly
on the output fails, because its gradient is an expanded scalar. `out_dtype` defaults to the inputs'.

### FP8

```python
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, Format, ScaleDtype, ScalingGranularity

config = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.TENSORWISE)  # the default
y = turbo.ops.gemm_fp8(x, w, trans_b=True, config=config)

config = Float8QuantConfig(granularity=ScalingGranularity.BLOCKWISE, block_size=128)
y = turbo.ops.gemm_fp8(x, w, trans_b=True, config=config)
```

| `Float8QuantConfig` | Values |
|---|---|
| `format` | `E4M3` (default), `E5M2`, `HYBRID` (E5M2 gradients, E4M3 for the rest) |
| `granularity` | `TENSORWISE` (default), `ROWWISE`, `BLOCKWISE`, `MX_BLOCKWISE` (this is MXFP8) |
| `block_size` | required for `BLOCKWISE` and `MX_BLOCKWISE` |
| `scale_dtype` | `FP32` (default); `E8M0` for `MX_BLOCKWISE` |
| `default_backend` | the backend to try first instead of the built-in default. A pin or auto-tune still wins |

### MXFP8

A scale (E8M0) for every 32 elements along `K`, which keeps more range than one scale per tensor.

```python
config = Float8QuantConfig(
    granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32, scale_dtype=ScaleDtype.E8M0
)
y = turbo.ops.gemm_fp8(x, w, trans_b=True, config=config)
```

Needs `trans_a=False, trans_b=True`, and `M`, `N`, `K` multiples of 16.

### MXFP6

```python
y = turbo.ops.gemm_fp6(x, w, trans_b=True)  # bf16 out; M, N and K multiples of 256
```

Needs the `aiter` package ([AITER](https://github.com/ROCm/aiter)); without it the call raises and says how to install it.
`Float6QuantConfig` can run the backward GEMMs in MXFP4 (`dgrad_format`, `wgrad_format`); its
docstring has the details.

### MXFP4

```python
from primus_turbo.pytorch.core.low_precision import Float4QuantConfig

y = turbo.ops.gemm_fp4(x, w, trans_b=True, config=Float4QuantConfig())
```

Needs `trans_a=False, trans_b=True`. `b` is the weight: it is quantized in 32 x 32 blocks. The
recipe, its options and the MLP and MoE operators around this GEMM are in [MXFP4 training](../../../docs/features/mxfp4.md).

### Fused gradient accumulation

With `fuse_bgrad_accum_pattern="megatron"` the backward adds the weight gradient straight into
`b.main_grad` instead of returning it. All four operators have it; `gemm_fp8` only for `TENSORWISE`
and `MX_BLOCKWISE`.

```python
w.main_grad = torch.zeros_like(w)
w.grad_added_to_main_grad = False
y = turbo.ops.gemm(x, w, trans_b=True, fuse_bgrad_accum_pattern="megatron")
y.square().mean().backward()
# w.main_grad += the gradient. w.grad receives a placeholder: do not read or add it.
```

### torch.compile and checkpointing

- `gemm` is traced into the graph. So are `gemm_fp8` (`TENSORWISE`, and `MX_BLOCKWISE` on gfx950)
  and `gemm_fp4` (without stochastic rounding), for plain BF16 / FP16 tensors without fused
  accumulation. Any other low-precision call runs as a graph break.
- For selective activation checkpointing, `turbo.ops.GEMM_FP8_KEPT_OPS` and `GEMM_FP4_KEPT_OPS` name
  the custom ops whose outputs a policy should keep instead of recomputing.

## Choosing the kernel

Without any setting the default backend runs, and another one only when it does not take the call.
To choose, use an environment variable or code; code wins.

| To | Environment | Code (`GlobalBackendManager`) |
|---|---|---|
| let every shape find its fastest kernel | `PRIMUS_TURBO_AUTO_TUNE=1` (every operator), or `PRIMUS_TURBO_GEMM_BACKEND=autotune` | `set_auto_tune(True)`, or `set_gemm_backend(auto_tune=True)` |
| pin a backend | `PRIMUS_TURBO_GEMM_BACKEND=BF16:TRITON,FP8:CK` | `set_gemm_backend(BackendType.TRITON, PrecisionType.BF16_FP16_FP32)` |
| pin one kernel (`gemm` only) | `PRIMUS_TURBO_GEMM_BACKEND=BF16:gemm/gfx950/general_hipblaslt` | `set_gemm_backend(kernel="gemm/gfx950/general_hipblaslt", precision=...)` |
| add the [Kernel Cells](#cells) to auto-tune and to the backends (`gemm` only) | `PRIMUS_TURBO_KERNEL_CELLS=1`, or a list of kernel IDs | `gemm_cell.set_kernel_cells(True)` |

```python
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType, dispatch_report

GlobalBackendManager.set_gemm_backend(BackendType.TRITON, PrecisionType.BF16_FP16_FP32)
turbo.ops.gemm(x, w, trans_b=True)
print(dispatch_report())     # what ran, why, and how often; "kernel" is the kernel ID
GlobalBackendManager.reset()  # back to the defaults, and forget what auto-tune found
```

- **A pin is strict.** A call the pinned backend or kernel does not take raises; nothing else runs
  in its place.
- **A pin also covers the backward**, which has other layouts: with `trans_b=True` the forward is NT,
  the gradient of `a` NN and that of `b` TN. A kernel for NT only, such as
  `gemm/gfx950/bf16_nt_hipkittens`, can therefore be pinned for a forward but not for a training
  step. Neither can any single kernel with fused accumulation.
- **Name the precision.** `PRIMUS_TURBO_GEMM_BACKEND=CK` applies to every precision, and `gemm` has
  no CK backend.
- **Auto-tune** times the candidates at the first call of each shape and keeps the winner for the
  process. It suits stable shapes, and is skipped during CUDA graph capture.
- `PRIMUS_TURBO_DISPATCH_REPORT=<file>` writes the choice for every shape at exit;
  `PRIMUS_TURBO_STRICT_DISPATCH=1` makes a fallback from the default backend an error. All variables:
  [environment](../../../docs/env.md).

| Operator | Backends |
|---|---|
| `gemm` | HIPBLASLT, TRITON (no FP32), FLYDSL (gfx1250, NT), HIPKITTENS (Cells only) |
| `gemm_fp8` | HIPBLASLT (`TENSORWISE`; MXFP8 on gfx950), CK (not MXFP8, not gfx1250), TRITON (not MXFP8), TURBO (MXFP8, gfx950), FLYDSL (`TENSORWISE` on gfx950; MXFP8) |
| `gemm_fp6` | FLYDSL, AITER, FLYDSL_HYBRID (only when named) |
| `gemm_fp4` | HIPBLASLT, AITER, FLYDSL |

**With Cells on**, a backend runs its Cells before its existing kernel, and auto-tune times each Cell
by itself. `1` takes the Cells with a passing correctness record for their current source that load
here; a list takes the Cells as named. FLYDSL then also serves NT BF16 / FP16 on gfx950. Fused
accumulation stays on the existing kernels, and so do the low-precision operators, whose Cells are
not dispatched yet.

**One Cell always runs.** On gfx950 `TRITON` runs `gemm/gfx950/bf16_nt_persistent_triton` for every NT
product, accumulation included, whatever the switch says
([why](../../../docs/design/kernel_cells.md#the-first-production-migration)).

## Limits and known problems


- **CK FP8 GEMM, gfx950** (`ck_gemm_fp8`, TENSORWISE and ROWWISE): with an odd `n` the last output
  element is never written, and on many other shapes whose `n` is no multiple of 8 (for TN also
  whose `m` is no multiple of 4) the result is wrong and differs between two calls. Inside those
  limits every swept shape is right (4800 tensorwise, 5174 rowwise). The CK Cells claim only that
  range; the production backend accepts the rest.
- **Triton FP8 GEMM, gfx950**: `k = 1` aborts the GPU queue (`HSA_STATUS_ERROR_EXCEPTION`). The
  Triton FP8 Cell claims `k >= 2`.
- **hipBLASLt GEMM binding**: asserts on a non-contiguous `a` although its backend's `can_handle`
  accepts it. The hipBLASLt Cells declare `contiguous` in `supports`.
- **Triton bf16 GEMM backend**: does not handle fp32; pinning `TRITON` fails fp32 calls. Its
  `can_handle` accepts one bf16 and one fp16 operand, which the kernel cannot compile.

## Kernels

For developers. The rules every Cell follows are in [`kernels/README.md`](../README.md).

### Cells

All under `gfx950/`, validated on MI355X only.

| Cell | Backend | Harness | Precision | Layouts | Shapes | Copied from |
|---|---|---|---|---|---|---|
| [`bf16_nt_persistent_triton`](gfx950/bf16_nt_persistent_triton/manifest.yaml) | triton | `gemm` | bf16, fp16 | NT | all `m, n, k` >= 1 | migrated from `primus_turbo/triton/gemm/gemm_kernel.py`; **production** for `TRITON` on gfx950 |
| [`bf16_nt_one_group_flydsl`](gfx950/bf16_nt_one_group_flydsl/manifest.yaml) | flydsl | `gemm` | bf16, fp16 | NT | `k` >= 128, multiple of 64; contiguous | the FlyDSL grouped NT kernel and GEMM tile, run with one group |
| [`general_hipblaslt`](gfx950/general_hipblaslt/manifest.yaml) | hipblaslt | `gemm` | bf16, fp16, fp32 | NT, NN, TN | [1, 16384]; contiguous | `csrc/kernels/gemm/hipblaslt_gemm.cu` |
| [`bf16_nt_hipkittens`](gfx950/bf16_nt_hipkittens/manifest.yaml) | hipkittens | `gemm` | bf16 | NT | `m` multiple of 256, `n` even, `k` multiple of 8 | `csrc/kernels/zero/gemm/` (HipKittens) |
| [`fp8_nt_tensorwise_persistent_triton`](gfx950/fp8_nt_tensorwise_persistent_triton/manifest.yaml) | triton | `gemm_fp8_tensorwise` | fp8_e4m3 | NT | `k` >= 2 | `primus_turbo/triton/gemm/gemm_fp8_kernel.py` |
| [`fp8_tensorwise_hipblaslt`](gfx950/fp8_tensorwise_hipblaslt/manifest.yaml) | hipblaslt | `gemm_fp8_tensorwise` | fp8_e4m3 | NT, NN, TN | [1, 16384]; contiguous | `csrc/kernels/gemm/hipblaslt_gemm.cu` |
| [`fp8_tensorwise_ck`](gfx950/fp8_tensorwise_ck/manifest.yaml) | ck | `gemm_fp8_tensorwise` | fp8_e4m3 | NT, NN, TN | `n` multiple of 8; NT / NN `k` multiple of 32; TN `m` multiple of 4 | `csrc/kernels/gemm/ck/` |
| [`fp8_rowwise_ck`](gfx950/fp8_rowwise_ck/manifest.yaml) | ck | `gemm_fp8_rowwise` | fp8_e4m3 | NT, NN, TN | as `fp8_tensorwise_ck` | `csrc/kernels/gemm/ck/` |
| [`mxfp8_nt_hipblaslt`](gfx950/mxfp8_nt_hipblaslt/manifest.yaml) | hipblaslt | `gemm_mxfp8` | mxfp8_e4m3 | NT | `m, n` multiples of 16, `k` of 128 | `csrc/kernels/gemm/hipblaslt_gemm.cu` |
| [`mxfp8_nt_4wave_hip`](gfx950/mxfp8_nt_4wave_hip/manifest.yaml) | hip | `gemm_mxfp8` | mxfp8_e4m3 | NT | as above, `k` >= 384 | `csrc/kernels/gemm/turbo/` |

The manifests are authoritative; the table is a summary. Measurements are in each Cell's
`results.jsonl`. The native Cells (`abi: c`) build their own library; the CK Cells need the
`3rdparty/composable_kernel` submodule and the HipKittens Cell `3rdparty/hipkittens`, so they are
built from a source checkout. The HIP Cells use the components `hip/base`, `hip/dtype` and
`hip/device`, the FlyDSL Cell `flydsl/buffer_ops` and `flydsl/prims`
([common](../../common/README.md)).

### Harnesses

Every GEMM Cell implements one of these contracts (manifest key `harness`; `gemm` when absent).
All four use the shape fields `m`, `n`, `k`, compare against an fp64 reference computed from the
same (quantized) operands, hand the kernel a NaN-filled output between two guard regions, and
time with the protocol `gemm-latency-v1`.

| Harness | Kernel signature | Layouts | Precisions | Output |
|---|---|---|---|---|
| [`gemm`](../../ops/gemm.py) | `fn(a, b, out)` | NT, NN, TN | `bf16`, `fp16`, `fp32` | the operands' precision |
| [`gemm_fp8_tensorwise`](../../ops/gemm_fp8_tensorwise.py) | `fn(a, a_scale_inv, b, b_scale_inv, out)`, one fp32 scale per tensor | NT, NN, TN | `fp8_e4m3` | bf16 |
| [`gemm_fp8_rowwise`](../../ops/gemm_fp8_rowwise.py) | the same, scales fp32 `[m]` and `[n]` | NT, NN, TN | `fp8_e4m3` | bf16 |
| [`gemm_mxfp8`](../../ops/gemm_mxfp8.py) | `fn(a, a_scale, b, b_scale, out)`, E8M0 scales per row and block of 32 along `k` | NT | `mxfp8_e4m3` | bf16 |

The `request` a Cell's `supports` receives has `layout`, `precision`, `m`, `n`, `k` and
`contiguous` (both operands). Each harness also defines the C signature of a native entry
(`NATIVE_SIGNATURE`): the device pointers, then `m, n, k`, the stream and an error buffer; the
returned status is 0, 1 (bad argument), 2 (outside the contract) or 3 (failure at run time).

### Build, test, benchmark

```bash
python -m primus_turbo.kernels list --operator gemm
python -m primus_turbo.kernels build gemm/gfx950/fp8_tensorwise_ck           # native Cells; built on first use otherwise
pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/<cell>        # one gfx950 GPU
python -m primus_turbo.kernels.gemm.gfx950.<cell>.benchmark.bench [--record]  # one gfx950 GPU nothing else uses
python -m primus_turbo.kernels evidence                                      # which Cells have evidence for their source
pytest tests/pytorch/ops/test_gemm_cell_backend.py                           # the dispatch through Cells
```

`python benchmark/ops/training/bench_gemm_turbo.py --dtype bf16|fp8|fp4` times the public operators.

### Still to migrate

| Source | What |
|---|---|
| `primus_turbo/triton/gemm/gemm_kernel.py` | NN, TN and TT on gfx950 and every layout on gfx942; the device kernel stays there for them |
| `csrc/kernels/gemm/ck/` | FP8 BLOCKWISE (needs a `gemm_fp8_blockwise` harness) |
| `csrc/kernels/gemm/hipblaslt_gemm.cu` | MXFP4 (needs a `gemm_mxfp4` harness) |
| `primus_turbo/triton/gemm/gemm_fp8_kernel.py` | FP8 ROWWISE and BLOCKWISE |
| `primus_turbo/flydsl/gemm/` | FP8 tensorwise, MXFP8, MXFP4, MXFP6, a6w4 (gfx950) |
| `primus_turbo/flydsl/gemm/gfx1250/`, `csrc/kernels/zero/gemm/gfx1250/` | gfx1250 kernels; cannot be validated on the hardware available |
| every migrated low-precision Cell | E5M2 and mixed operands, fp16 output: production instantiates them, the Cells take E4M3 and bf16 only |

Then the low-precision dispatcher offers its Cells the same way as the bf16 one.
