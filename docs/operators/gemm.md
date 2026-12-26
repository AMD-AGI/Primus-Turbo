# Dense GEMM

`out = op(a) @ op(b)` for one pair of matrices, forward and backward, in BF16 / FP16 / FP32, FP8,
MXFP8, MXFP6 and MXFP4. This page says how to call it and how to choose what runs. How a call finds its
kernel in the code is in [`pytorch/ops/gemm`](../../primus_turbo/pytorch/ops/gemm/README.md); how to write a
kernel in [`kernels/gemm`](../../primus_turbo/kernels/gemm/README.md).

- [Usage](#usage): [BF16](#bf16--fp16--fp32), [FP8](#fp8), [MXFP8](#mxfp8), [MXFP6](#mxfp6),
  [MXFP4](#mxfp4), [gradient accumulation](#fused-gradient-accumulation),
  [torch.compile](#torchcompile-and-checkpointing)
- [Choosing the kernel](#choosing-the-kernel)
- [Limits and known problems](#limits-and-known-problems)
- [Kernels you can pin](#kernels-you-can-pin)

## Usage

| Operator (`turbo.ops.`) | Precision | gfx942 | gfx950 | gfx1250 | Default backend |
|---|---|:-:|:-:|:-:|---|
| `gemm` | BF16, FP16, FP32 | ✅ | ✅ | ✅ | HIPBLASLT |
| `gemm_fp8` | FP8, one scale per tensor | ✅ | ✅ | ✅ | HIPBLASLT |
| | FP8, a scale per row or per block | ✅ | ✅ | ✅ | TRITON |
| | MXFP8 | — | ✅ | ✅ | HIPBLASLT (gfx950), FLYDSL (gfx1250) |
| `gemm_fp6` | MXFP6 | — | ✅ | — | AITER |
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

Needs `trans_a=False, trans_b=True`, and `M`, `N`, `K` multiples of 16 (`K` of 128 on gfx950).

On gfx950 the TURBO backend (`gemm/gfx950/mxfp8_nt_4wave_hip`) is faster than the default on most
recorded shapes. It is not the default because its results are not guaranteed to repeat bit for bit
between runs; pin it with `PRIMUS_TURBO_GEMM_BACKEND=FP8:TURBO`, or set
`Float8QuantConfig(default_backend=BackendType.TURBO)`, where that does not matter. An output of 4 GiB
or more always runs on it, as hipBLASLt does not take one.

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
recipe and its options are in [MXFP4 training](../features/mxfp4.md).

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
| let every shape find its fastest kernel, and keep it on disk (`gemm`) | `PRIMUS_TURBO_AUTO_TUNE=1` (every operator), or `PRIMUS_TURBO_GEMM_BACKEND=autotune` | `set_auto_tune(True)`, or `set_gemm_backend(auto_tune=True)` |
| pin a backend | `PRIMUS_TURBO_GEMM_BACKEND=BF16:TRITON,FP8:CK` | `set_gemm_backend(BackendType.TRITON, PrecisionType.BF16_FP16_FP32)` |
| pin one kernel (`gemm`, `gemm_fp8`) | `PRIMUS_TURBO_GEMM_BACKEND=BF16:gemm/gfx950/general_hipblaslt` | `set_gemm_backend(kernel="gemm/gfx950/general_hipblaslt", precision=...)` |
| let the backends run [these kernels](#kernels-you-can-pin) (`gemm`, `gemm_fp8`; auto-tune times them anyway) | `PRIMUS_TURBO_KERNEL_CELLS=1`, or a list of kernel IDs | `primus_turbo.kernels._dispatch_cells.set_kernel_cells(True)` |

```python
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType, dispatch_report

GlobalBackendManager.set_gemm_backend(BackendType.TRITON, PrecisionType.BF16_FP16_FP32)
turbo.ops.gemm(x, w, trans_b=True)
print(dispatch_report())     # what ran, why, and how often; "kernel" is the kernel ID
GlobalBackendManager.reset()  # back to the defaults, and forget what auto-tune found
```

- **A pin is strict.** A call the pinned backend or kernel does not take raises; nothing else runs
  in its place. With auto-tune on, a pinned backend of `gemm` takes every call that one of its
  [kernels](#kernels-you-can-pin) or its own kernel takes, and the error gives the reason for each.
- **A pin also covers the backward**, which has other layouts: with `trans_b=True` the forward is NT,
  the gradient of `a` NN and that of `b` TN. A kernel for NT only, such as
  `gemm/gfx950/bf16_nt_hipkittens`, can therefore be pinned for a forward but not for a training
  step. Neither can any single kernel with fused accumulation.
- **Name the precision.** `PRIMUS_TURBO_GEMM_BACKEND=CK` applies to every precision, and `gemm` has
  no CK backend.
- **Auto-tune** times the candidates at the first call of each shape and keeps the winner for the
  process. It suits stable shapes. For `gemm` it also keeps the winner on disk, see
  [below](#auto-tune-of-gemm).
- **CUDA graphs: run the call once before you capture it.** A captured call runs the winner that the
  calls before the capture found, and does nothing else: no timing, and no reading or writing of the
  tuning file. A call that was not tuned runs as without auto-tune. That needs the earlier call too:
  the first use of a kernel in a process compiles or loads it, which a capture cannot do (hipBLASLt
  ends the process). `torch.cuda.make_graphed_callables` has warm-up iterations that do this.
- **The GPU.** A kernel is tuned and run on the GPU of its operands, and the current GPU is unchanged
  afterwards. For the quantized and the grouped operators set the current GPU to that of the operands
  (`torch.cuda.set_device`): their quantizers and helper kernels run on the current one.
- `PRIMUS_TURBO_DISPATCH_REPORT=<file>` writes the choice for every shape at exit;
  `PRIMUS_TURBO_STRICT_DISPATCH=1` makes a fallback from the default backend an error. All variables:
  [environment](../env.md).

| Operator | Backends |
|---|---|
| `gemm` | HIPBLASLT, TRITON (no FP32), FLYDSL (NT; on gfx950 with auto-tune or `PRIMUS_TURBO_KERNEL_CELLS`), HIPKITTENS (gfx950, NT; likewise, or pinned by its kernel ID) |
| `gemm_fp8` | HIPBLASLT (`TENSORWISE`; MXFP8 on gfx950), CK (not MXFP8, not gfx1250), TRITON (not MXFP8), TURBO (MXFP8, gfx950), FLYDSL (MXFP8, gfx1250) |
| `gemm_fp6` | AITER |
| `gemm_fp4` | HIPBLASLT, AITER |

With `PRIMUS_TURBO_KERNEL_CELLS=1` a backend prefers its kernels from
[the list below](#kernels-you-can-pin), and FLYDSL also serves NT BF16 / FP16 on gfx950. It changes
`gemm` and `gemm_fp8`, and not their fused gradient accumulation.

### Auto-tune of `gemm`

`gemm_fp8` is tuned the same way, except that its winners are kept for the process and not on disk. Its first
call on a machine compiles the native FP8 kernels of the list below, and the two CK ones take several minutes
each. Compile them ahead with `python -m primus_turbo.kernels build`; what was compiled is kept. A training job
only turns auto-tune on:

```python
GlobalBackendManager.set_auto_tune(True)        # or PRIMUS_TURBO_AUTO_TUNE=1
```

The first call of each signature times every implementation that takes it, each by itself:
hipBLASLt (`legacy/hipblaslt`), the Triton kernel, and every kernel of
[the list below](#kernels-you-can-pin) that can be loaded here, shape-specialized ones included. The
`results.jsonl` of a kernel is its author's data and is not read. No other setting is needed;
`PRIMUS_TURBO_KERNEL_CELLS=0` or `set_kernel_cells(False)` leaves those kernels out. The fastest
runs. Its kernel ID is kept in the process and written to a file, where a later process with the
same Primus-Turbo commit, GPU model and libraries finds it without timing anything:

```text
~/.cache/primus_turbo/autotune/<commit>/<gfx>-<CUs>cu-<hash>/hip<version>-<hash>/gemm.json
```

| Step of a call | Where the winner comes from | `dispatch_report()` row |
|---|---|---|
| a pinned kernel (`kernel=` or `BF16:<kernel id>`) | the pin: nothing is read, timed or written | `source: user` |
| a pinned backend, auto-tune off | the backend's own choice | `source: user` |
| a pinned backend, auto-tune on | the implementations of that backend alone, timed under a key of their own; an error when none takes the call | `source: user`, `tune` |
| auto-tune, signature seen in this process | memory | `tune: {"memory": n}` |
| auto-tune, signature in the file | the file; nothing is timed | `tune: {"disk": n}` |
| auto-tune, signature new | timed now, then written to the file | `tune: {"fresh": n}` |
| auto-tune, during a CUDA graph capture | memory only; else the next line (with a backend pinned: its own choice) | `tune: {"memory": n}` |
| none of the above | the default backend, hipBLASLt | `source: default` |

```python
from primus_turbo.pytorch.core.backend import dispatch_report

turbo.ops.gemm(x, w, trans_b=True)
for row in dispatch_report():
    print(row["source"], row.get("kernel"), row.get("tune"))   # autotune gemm/gfx950/... {'fresh': 1}
```

- **The signature** is `M`, `N`, `K`, the dtypes of the operands and of the output, the
  transpositions, the architecture, the strides and alignment of the operands, whether the call
  accumulates into `out` (and the dtype, strides and alignment of `out`), and the backend pinned, if
  any. It holds no address.
- **A record is used** only by the commit that wrote it, on the same GPU model, torch, HIP,
  hipBLASLt, Triton and FlyDSL; and only while the dispatch code, the set of candidates and the code
  of each candidate are those it was tuned with (a source checkout edited without a commit tunes again).
  A record that does not hold is tuned again and replaced; the other records are kept. Another
  commit writes to a directory of its own, so switching back finds the old records.
- **Several processes** (the ranks of a job) that meet the same new signature tune it once: one
  times it, the others wait for its record. Different signatures are tuned at the same time. The
  file is replaced in one rename and its locks end with their process, so a killed job leaves a
  readable file and nothing that blocks the next one.
- **Accumulating calls** (`out += a @ b`, the fused weight gradient) are timed on a scratch buffer;
  `out` is written once, by the winner.
- **The directory**: `PRIMUS_TURBO_AUTOTUNE_CACHE=<dir>` puts the files elsewhere,
  `PRIMUS_TURBO_AUTOTUNE_CACHE=off` keeps them in memory only. The files can be deleted at any time.
- **Timing again**: `PRIMUS_TURBO_AUTOTUNE_FORCE=1` does not use a record tuned before the process
  started. Of the ranks of a job, the first to meet a signature times it and replaces the record, and
  the others read that one: each signature is timed once per run.

## Limits and known problems

- **Contiguous operands.** HIPBLASLT asserts on a non-contiguous operand, and other backends are not
  tried in its place. See the note on `y.sum().backward()` [above](#bf16--fp16--fp32).
- **TRITON, BF16 / FP16:** no FP32. One BF16 and one FP16 operand do not work together.
- **CK, FP8 with a scale per tensor or row, gfx950: wrong results on some shapes.** Pin it only when
  `N` is a multiple of 8 and, with `trans_a=True`, `M` a multiple of 4. The backward has other
  shapes (`K` takes the place of `N` or `M`), so for training this holds for `M`, `N` and `K`.

## Kernels you can pin

`gemm` and `gemm_fp8` can run a single kernel by its ID. The IDs that this checkout has for an architecture, with their backend, precision,
layout and shapes:

```bash
python -m primus_turbo.kernels list --operator gemm --arch gfx950
```

NT is `trans_b=True`, NN no transpose, TN `trans_a=True`. `gemm` takes the kernels for bf16, fp16 and
fp32 (`BF16:<kernel id>`), `gemm_fp8` those for FP8 and MXFP8 (`FP8:<kernel id>`); on gfx1250 there is one for
MXFP8, which is the default. The shapes are the outer range: a kernel may
also need contiguous operands or a multiple of some size, which the `contract` in the `--json` output
states. A pinned kernel that does not take a call raises.

Native kernels compile at their first use, which needs `hipcc`, unless Primus-Turbo was installed with
`PRIMUS_TURBO_BUILD_KERNEL_CELLS=1`. Those built on a submodule also need a source checkout for that.
