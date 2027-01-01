# 💡 Primus-Turbo Example

This page shows usage of **Primus-Turbo**.

## Table of Contents

- [1. Operators](#1-operators)
  - [1.1 Gemm](#11-gemm)
  - [1.2 Attention](#12-attention)
  - [1.3 Grouped Gemm](#13-grouped-gemm)
  - [1.4 MegaMoE](#14-megamoe)
- [2. Modules](#2-modules)
  - [2.1 Linear](#21-linear)
- [3. Low-Precision](#3-low-precision)
  - [3.1 Quantization Config](#31-quantization-config)
  - [3.2 FP8 GEMM](#32-fp8-gemm)
  - [3.3 FP8 GroupedGEMM](#33-fp8-groupedgemm)
  - [3.4 MXFP8 GEMM](#34-mxfp8-gemm)
  - [3.5 MXFP4 GEMM](#35-mxfp4-gemm)
- [4. DeepEP](#4-deepep)
- [5. Backend and AutoTune](#5-backend-and-autotune)
  - [5.1 Backend Selection](#51-backend-selection)
  - [5.2 AutoTune](#52-autotune)
  - [5.3 Environment Variables](#53-environment-variables)


## 1. Operators

### 1.1 Gemm
```python
import torch
import primus_turbo.pytorch as turbo

device = "cuda:0"
dtype = torch.bfloat16
M = 128
N = 256
K = 512

# a [M, K]
a = torch.randn((M, K), dtype=dtype, device=device)
# b [K, N]
b = torch.randn((K, N), dtype=dtype, device=device)
# c [M, N]
c = turbo.ops.gemm(a, b, trans_a=False, trans_b=False, out_dtype=dtype)

print(c)
print(c.shape)
```

### 1.2 Attention

+ Simple Attention
```python
import torch
import primus_turbo.pytorch as turbo

device = "cuda:0"
dtype = torch.bfloat16

B = 4
S = 4096
H = 32
D = 128

q = torch.randn((B, S, H, D), dtype=dtype, device=device)
k = torch.randn((B, S, H, D), dtype=dtype, device=device)
v = torch.randn((B, S, H, D), dtype=dtype, device=device)
softmax_scale = q.shape[-1] ** (-0.5)

o = turbo.ops.flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=True)

print(o)
print(o.shape)
```

+ Attention with CP
```python
import os
import torch
import primus_turbo.pytorch as turbo

from torch.distributed.device_mesh import init_device_mesh

dtype = torch.bfloat16

world_size = int(os.environ["WORLD_SIZE"])
local_rank = int(os.environ.get("LOCAL_RANK", 0))

torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)

ulysses_degree = 4
ring_degree = 2
device_mesh = init_device_mesh(
    "cuda",
    (ring_degree, ulysses_degree),
    mesh_dim_names=("ring", "ulysses"))

B = 4
S = 4096
H = 256
D = 128

q = torch.randn((B, S, H, D), dtype=dtype, device=device)
k = torch.randn((B, S, H, D), dtype=dtype, device=device)
v = torch.randn((B, S, H, D), dtype=dtype, device=device)
softmax_scale = q.shape[-1] ** (-0.5)

o = turbo.ops.flash_attn_usp_func(q,
        k,
        v,
        softmax_scale=softmax_scale,
        ulysses_group=device_mesh["ulysses"].get_group(),
        ring_group=device_mesh["ring"].get_group())

torch.distributed.destroy_process_group()
# run with torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=12355 this_code.py
```

+ Flex Attention

Same interface as `torch.nn.attention.flex_attention`, with `score_mod` / `mask_mod`
written as `@triton.jit` functions. `create_block_mask` evaluates the `mask_mod` per tile
to build the block lists; `causal_mask` and `sliding_window_mask` can also use a
dedicated causal/window kernel path. The first call for a given mask and input shape
times the available paths (that kernel path, block sizes 64 and 128) separately for the
forward and the backward and keeps the fastest; set
`PRIMUS_TURBO_FLEX_ATTENTION_AUTOTUNE=0` to skip this and use static defaults. Dense block
masks are memoized, so rebuilding one every step costs nothing after the first. See
[flex_attention.md](flex_attention.md) for every difference from PyTorch.
```python
import torch
import triton
import triton.language as tl
import primus_turbo.pytorch as turbo

B, Hq, Hkv, S, D = 2, 16, 2, 4096, 128
q = torch.randn(B, Hq, S, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
k = torch.randn(B, Hkv, S, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)
v = torch.randn(B, Hkv, S, D, dtype=torch.bfloat16, device="cuda", requires_grad=True)

@triton.jit
def prefix_lm_mask(b, h, q_idx, kv_idx):
    return (kv_idx < 512) | (q_idx >= kv_idx)

@triton.jit
def alibi(score, b, h, q_idx, kv_idx):
    return score - 0.01 * (h + 1) * (q_idx - kv_idx).to(tl.float32)

block_mask = turbo.ops.create_block_mask(prefix_lm_mask, None, None, S, S)
out, aux = turbo.ops.flex_attention(
    q, k, v,
    score_mod=alibi,
    score_mod_bwd=turbo.ops.identity_score_mod_bwd,  # score_mod is not auto-differentiated
    block_mask=block_mask,
    enable_gqa=True,
    return_aux=turbo.ops.AuxRequest(lse=True),
)
out.sum().backward()
```

Packed sequences use `flex_attention_varlen` with `cu_seqlens`. A tensor read by
`score_mod` is passed in `aux_tensors`; to train it, pass it as `score_grad_target`
with a `score_grad_hook`. `flex_attention_varlen_rel_bias` packages this for a
relative-position bias table (Inkling):
```python
T, RE = 8192, 1024
cu_seqlens = torch.tensor([0, 3072, 5120, 8192], dtype=torch.int32, device="cuda")
q = torch.randn(T, 16, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
k = torch.randn(T, 2, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
v = torch.randn(T, 2, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
rel_logits = torch.randn(T, 16, RE, device="cuda", requires_grad=True)  # [T, Hq, RE]

out = turbo.ops.flex_attention_varlen_rel_bias(q, k, v, rel_logits, cu_seqlens, max_seqlen=3072, scale=1 / 128)
out.sum().backward()  # gradients for q, k, v and rel_logits
```


### 1.3 Grouped Gemm
```python
import torch
import primus_turbo.pytorch as turbo

device = "cuda:0"
dtype = torch.bfloat16

G = 4
M = 128  # 128=32+16+48+32
N = 256
K = 512

group_lens = torch.tensor([32, 16, 48, 32], dtype=torch.long, device=device)
a = torch.randn(M, K, device=device, dtype=dtype)
b = torch.randn(G, K, N, device=device, dtype=dtype)
c = turbo.ops.grouped_gemm(a, b, group_lens, trans_b=False)

print(c)
print(c.shape) # [128, 256]
```

The weights can also come as a list of up to 4 tensors (segments) whose groups follow one another, e.g. an MoE
layer's own experts and the replicas it holds of other experts. They run in one launch per pass without being
copied together; with `fuse_bgrad_accum_pattern="megatron"` each segment needs its own `main_grad`, all in one
dtype. Segments run on the TRITON backend only.

```python
experts = torch.randn(3, K, N, device=device, dtype=dtype, requires_grad=True)  # groups 0..2
replicas = torch.randn(1, K, N, device=device, dtype=dtype, requires_grad=True)  # group 3
c = turbo.ops.grouped_gemm(a, [experts, replicas], group_lens, trans_b=False)
c.sum().backward()

print(c.shape) # [128, 256]
print(experts.grad.shape, replicas.grad.shape) # [3, 512, 256] [1, 512, 256]
```

### 1.4 MegaMoE

`fused_mega_moe` is an EP intra-node MoE op that fuses communication with the grouped GEMM
(`dispatch_grouped_gemm` + `grouped_gemm_combine`). It is a single autograd op; the symmetric
buffer the ranks exchange tokens through is allocated at the first call and cached for that shape
(EP size, experts, tokens per rank, top-k, hidden, intermediate). See [MegaMoE](./features/mega_moe.md)
for the staged and MXFP8 ops, the options and the limitations.

> **Hardware requirements:** BF16 on `gfx950` (MI355X) and `gfx1250` (MI455X), intra-node expert
> parallelism (one rank per GPU).

```python
import torch
import torch.distributed as dist

from primus_turbo.pytorch.ops.moe import fused_mega_moe

# --- distributed setup (one rank per GPU, intra-node EP) ---
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
group = dist.new_group(list(range(world)))

# --- MoE shape ---
H = 7168          # hidden size
I = 2048          # intermediate size
E = 256           # total experts (must be divisible by world)
K = 8             # top-k
T = 4096          # tokens per rank, the same on every rank
epr = E // world  # experts per rank

# --- per-rank weights: this rank owns experts [rank*epr, (rank+1)*epr) ---
# w1: [epr, 2*I, H] (gate rows, then up rows), w2: [epr, H, I]  (NT layout)
w1 = torch.randn(epr, 2 * I, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
w2 = torch.randn(epr, H, I,   device="cuda", dtype=torch.bfloat16, requires_grad=True)

# --- inputs: routing is computed outside the op ---
x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
logits = torch.randn(T, E, device="cuda")
topk_w, topk_idx = logits.softmax(dim=-1).topk(K, dim=-1)   # K distinct global expert ids per token
topk_w.requires_grad_()

# --- fused forward + backward ---
y = fused_mega_moe(group, x, topk_idx, topk_w, w1, w2)   # [T, H]
y.sum().backward()                                        # grads for x, w1, w2, topk_w
# run with torchrun --nproc_per_node=8 --nnodes=1 this_code.py
```

Input contract:

| Argument | Shape / dtype | Notes |
| --- | --- | --- |
| `x` | `[T, H]` bf16, CUDA | `T` the same on every rank |
| `topk_idx` | `[T, K]` int (cast to int64) | distinct global expert ids in `[0, num_experts)` |
| `topk_weights` | `[T, K]` float (cast to fp32) | routing weights, applied in the top-k reduce |
| `w1` | `[E/world, 2*I, H]` bf16 | this rank's expert slice, NT layout |
| `w2` | `[E/world, H, I]` bf16 | this rank's expert slice, NT layout |
| `group` | `ProcessGroup` | intra-node EP group |

`H` and `I` are multiples of 64 and at least 128. On `gfx950` they also leave a remainder of 0, 64
or 128 modulo 256 (GPT-OSS's 2880 runs).


## 2. Modules

### 2.1 Linear
```python
import torch
import primus_turbo.pytorch as turbo

device = "cuda:0"
dtype = torch.bfloat16

in_features = 512
out_features = 256
bias = True

input = torch.randn(128, in_features, device=device, dtype=dtype)
model = turbo.modules.Linear(
    in_features, out_features, bias=bias, device=device, dtype=dtype
)

# If you want to use torch.compile.
model = torch.compile(model, fullgraph=True, mode="max-autotune")

output = model(input)

print(model)
print(output)
print(output.shape)
```

## 3. Low-Precision

This section introduces the **FP8 and FP4 quantization configs** and usage of **FP8 GEMM**, **FP8 GroupedGEMM**, **MXFP8 GEMM**, and **MXFP4 GEMM** in Primus-Turbo.

> **Hardware requirements:**
> - **FP8** (TENSORWISE / ROWWISE / BLOCKWISE): `gfx942` or higher.
> - **MXFP8** (`MX_BLOCKWISE` granularity for `Float8QuantConfig`): `gfx950` or higher.
> - **MXFP4** (`Float4QuantConfig`): `gfx950` or higher.

### 3.1 Quantization Config

FP8 (including **MXFP8**) quantization is configured through `Float8QuantConfig`:

- **format**
  - `Format.E4M3` (default)
  - `Format.E5M2`
  - `Format.HYBRID` (backward calculation of dgrad is e5m2 other is e4m3.)
- **granularity**
  - `ScalingGranularity.TENSORWISE` (default)
  - `ScalingGranularity.ROWWISE`
  - `ScalingGranularity.BLOCKWISE`
  - `ScalingGranularity.MX_BLOCKWISE` &nbsp;— selects **MXFP8** (requires `block_size=32`, `scale_dtype=ScaleDtype.E8M0`)
- **scale dtype**
  - `ScaleDtype.FP32` (default)
  - `ScaleDtype.E8M0` (required for MXFP8)
- **block_size**
  - Specifies the size of each block when using `BLOCKWISE` or `MX_BLOCKWISE` granularity.
  - This parameter must be explicitly specified in BLOCKWISE and MX_BLOCKWISE mode; otherwise, an error will be raised.
  - For `MX_BLOCKWISE`, only `block_size=32` is supported.
- **default_backend** (optional, default `None`)
  - The backend `gemm_fp8` tries first for its forward and backward GEMMs (with an MXFP4 backward, the forward GEMM only: see `fp4_backward`), e.g. `BackendType.FLYDSL` from `primus_turbo.pytorch.core.backend`. `None` keeps each GEMM's own default.
  - A backend set with `set_gemm_backend()` / `PRIMUS_TURBO_GEMM_BACKEND`, or chosen by auto-tune, still takes precedence, and a shape the backend cannot run falls back to another backend.
  - Dense GEMMs only: `grouped_gemm_fp8` and `grouped_mlp_fp8` reject a config that sets it.
- **dgrad_format**, **wgrad_format** (optional, default `None`)
  - `None` keeps the backward in the forward's format. `Format.E2M1_X2` runs the backward GEMMs of `gemm_fp8` in MXFP4 with the forward unchanged; both fields must be equal, it needs gfx950, and `format=HYBRID` is refused. The MXFP4 recipe follows the forward granularity, and each recipe has its own operand rules; other granularities have none yet. Only the dense `gemm_fp8` reads the two fields: `grouped_gemm_fp8` and `grouped_mlp_fp8` reject a config that sets them.
    - `MX_BLOCKWISE` (an MXFP8 forward) uses `gemm_fp4`'s backward. Inputs are bfloat16 / float16; any M of at least 1 (padded inside the op), and N a multiple of 32 when a gradient is needed.
    - `TENSORWISE` with `strategy=DELAYED` and `format=E4M3` (an FP8 forward) runs the `h16_all` recipe, see [delayed scaling](#32-fp8-gemm) below. Inputs are bfloat16 only, `a [M, K]` and `b [N, K]` (`trans_b=True`); N and K positive multiples of 256, with or without a gradient; any M of at least 1 (padded inside the op); the output is bfloat16.
- **fp4_backward** (optional, default `None`)
  - The `Float4QuantConfig` of the MXFP4 backward (gradient SR, scale rounding, preshuffle, `default_backend`, which is the backend of the backward GEMMs); `None` means `Float4QuantConfig()`. Only with an `E2M1_X2` backward format, and it configures the `MX_BLOCKWISE` recipe only: the `TENSORWISE` `h16_all` recipe has no knobs, so there it must be `None` or `Float4QuantConfig()` and any other value raises `ValueError`. See [MXFP4 training](./features/mxfp4.md#mxfp8-forward-with-an-mxfp4-backward).
- **strategy**
  - `ScalingStrategy.DYNAMIC` (default): each cast measures its input's amax first.
  - `ScalingStrategy.DELAYED`: casts with scales kept from earlier steps, updated once per optimizer step by a `DelayedScaling` recipe (see [3.2](#32-fp8-gemm)). `TENSORWISE` with FP32 scales, dense GEMMs only. With an `E2M1_X2` backward the state comes from `make_forward_state` (below).

FP4 (i.e. **MXFP4**) quantization is configured through `Float4QuantConfig`:

- **format**
  - `Format.E2M1_X2` (default, two FP4 values packed per byte)
- **granularity**
  - `ScalingGranularity.MX_BLOCKWISE` (default, the only supported granularity for FP4)
- **scale dtype**
  - `ScaleDtype.E8M0` (default)
- **block_size**
  - Specifies the size of each block when using `MX_BLOCKWISE` granularity. Only `block_size=32` is supported.
- **default_backend** (optional, default `None`)
  - The backend `gemm_fp4` tries first for its forward and backward GEMMs: `BackendType.AITER`, `HIPBLASLT` or `FLYDSL`. `None` keeps the built-in default (AITER with `use_preshuffle=True`, otherwise HIPBLASLT); `HIPBLASLT` and `FLYDSL` cannot be combined with `use_preshuffle=True` (AITER's layout). Only `gemm_fp4` reads it: `grouped_gemm_fp4`, `mlp_fp4` and `grouped_mlp_fp4` raise `ValueError` when it is set.
  - A backend set with `set_gemm_backend()` / `PRIMUS_TURBO_GEMM_BACKEND`, or chosen by auto-tune, still takes precedence, and a shape the backend cannot run falls back to another backend.

### 3.2 FP8 GEMM

Computation flow:

`FP16/BF16 → Quantize → FP8 → GEMM(FP8 × FP8) → FP16/BF16`

Example:

```python
import torch
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
)

device = "cuda:0"
dtype = torch.bfloat16

M, N, K = 128, 256, 512
# a [M, K]
a = torch.randn((M, K), dtype=dtype, device=device)
# b [N, K]
b = torch.randn((N, K), dtype=dtype, device=device)

# Set quant config through Float8QuantConfig class.
fp8_cfg = Float8QuantConfig(
    format=Format.E4M3,
    granularity=ScalingGranularity.TENSORWISE,  # or ROWWISE
)

c = turbo.ops.gemm_fp8(a, b, trans_a=False, trans_b=True, out_dtype=dtype, config=fp8_cfg)
print(c)
print(c.shape) # [128, 256]
```

Under `torch.compile`, a `TENSORWISE` `gemm_fp8` on plain tensors is traced into the graph, forward and backward, and so is an `MX_BLOCKWISE` one on gfx950 with a BF16 / FP16 output. The other granularities, pre-quantized `QuantizedTensor` inputs, `fuse_bgrad_accum_pattern` and a `wgrad_sink` (below) run outside it, as a graph break.

`gemm`, `gemm_fp8`, `gemm_fp4`, `grouped_gemm`, `grouped_gemm_fp8`, `grouped_gemm_fp4`, `grouped_mlp_fp8` and `grouped_mlp_fp4` take a keyword-only `wgrad_sink`, an object with `push(task)`, to defer the weight gradient: backward computes dX as usual and, instead of dW, pushes a `WgradTask` (`primus_turbo.pytorch.core.deferred_wgrad`) and returns no gradient for the weight. The task's `compute()` runs the same weight-gradient GEMM later, with the same operands, and the caller hands the result to the weight. This serves pipeline schedules that split the input and weight gradients (zero-bubble, DualPipeV). The weight must be a leaf `Parameter`, and the call is not combined with `fuse_bgrad_accum_pattern`. On gfx1250 the `MX_BLOCKWISE` calls of `gemm_fp8`, `grouped_gemm_fp8` and `grouped_mlp_fp8`, and `gemm_fp4`, `grouped_gemm_fp4` and `grouped_mlp_fp4`, raise `ValueError` for a sink: a deferred weight gradient is not validated on their operand layout.

For selective activation checkpointing of a compiled model, `turbo.ops.GEMM_FP8_KEPT_OPS` and `turbo.ops.GEMM_FP4_KEPT_OPS` name the custom ops whose outputs a keep policy saves instead of recomputing (the GEMM outputs of `gemm_fp8` and `gemm_fp4`).

With delayed scaling, a tensorwise cast reads its input once instead of twice: it uses a scale kept from earlier steps and records the input's amax in the same pass. A `DelayedScaling` recipe makes one `DelayedScalingState` per GEMM and turns the recorded amaxes into scales once per optimizer step:

```python
from primus_turbo.pytorch.core import DelayedScaling
from primus_turbo.pytorch.core.low_precision import ScalingStrategy
from primus_turbo.pytorch.modules import Float8Linear

recipe = DelayedScaling()
config = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
linear = Float8Linear(K, N, config=config, delayed_scaling=recipe, device=device)
# A framework with its own linear class keeps a state per layer instead:
#   state = recipe.make_state(config, device)
#   out = turbo.ops.gemm_fp8(x, w, trans_b=True, config=config, scaling_state=state)

for step in range(num_steps):
    loss = model(batch).sum()
    loss.backward()
    optimizer.step()
    recipe.step()  # once per optimizer step, after the last backward
```

- What it saves is each cast's amax pass, so the gain grows with the rows per GEMM. In end-to-end training the default interval can come out no faster than dynamic scaling; the larger gain needs `refresh_interval > 1` (below). It also raises peak memory when several linears read the same input: dynamic casts of that input are identical and `torch.compile` merges them into one FP8 copy, while delayed casts use each linear's own scale, so every linear keeps its own copy for the backward.
- Each operand (input, weight, output gradient) casts dynamically, and only records its amax, until a `recipe.step()` has turned a recorded amax into its scale. A GEMM that has not run yet, or ran on no rows, keeps casting dynamically.
- The amax is a running max since the last step, so gradient accumulation and activation-checkpoint recomputation fold into it. Scales change only in `recipe.step()`.
- `recipe.step()` uses the dynamic cast's formula, `fp8_max / max(amax, 1e-12)`. An amax that is zero or not finite keeps the previous scale.
- `DelayedScaling(refresh_interval=n)` records amaxes only in optimizer steps 0, n, 2n, ... The steps in between cast with the stored scales and skip the amax update; under `torch.compile` they are a second graph. The default `n=1` records every step. A cast uses the scale of the last step that recorded, so values above that step's amax saturate at the FP8 maximum: the cast clamps them rather than overflowing.
- Under `torch.compile`, each change in an operand's readiness is a recompile: normally one, after the first step. A GEMM that first runs later than the others adds one; a model compiled per block can reach Dynamo's recompile limit (`torch._dynamo.config.recompile_limit`), after which that block runs eagerly.
- Each rank keeps its own scales unless `DelayedScaling(amax_reduction_group=group)` is given. Then every rank of the group must hold the same states. The first `recipe.step()` raises if their number differs; a difference that appears later, such as states registered or dropped on some ranks only, makes the reduction hang or give wrong scales.
- A deep copy of a model (for EMA, a reference model or evaluation) belongs to no recipe: its layers cast dynamically and record nothing. `recipe.register(copy)` makes a copy that trains delayed, and `recipe.drop(model)` takes a model's states out of the recipe.
- A `TENSORWISE` forward with an MXFP4 backward (`Float8QuantConfig(strategy=DELAYED, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)`, E4M3, gfx950) casts no output gradient in FP8, so its state holds the input and the weight scale only: make it with `make_forward_state(recipe, config, device)` (`primus_turbo.pytorch.core`), not with `recipe.make_state`, whose output-gradient slot would never turn ready and keep a host read-back in every `recipe.step()`. The recipe's `step()`, formula and keep-previous rule are the same. The backward is the `h16_all` recipe (16-point Hadamard on all four backward operands, 1x32 blocks, E8M0). `Float8Linear` does not take this combination.
- `Float8Linear` casts dynamically in eval mode. The state is not saved in `state_dict`: a resumed run casts dynamically until its first `recipe.step()`, recompiles once, and is not bit-identical to an uninterrupted run. After loading weights into a live model, call `recipe.reset()`: otherwise the new weights cast with the old weights' scales until the next step that records.

The same `gemm_fp8` entry point also supports `BLOCKWISE` granularity. Just swap the
`Float8QuantConfig` and keep the rest of the call site unchanged:

```python
# BLOCKWISE FP8: per-block FP32 scale, block_size must be set explicitly.
fp8_cfg = Float8QuantConfig(
    format=Format.E4M3,
    granularity=ScalingGranularity.BLOCKWISE,
    block_size=128,
)
c = turbo.ops.gemm_fp8(a, b, trans_a=False, trans_b=True, out_dtype=dtype, config=fp8_cfg)
```

For `MX_BLOCKWISE` (MXFP8), see [3.4 MXFP8 GEMM](#34-mxfp8-gemm).

### 3.3 FP8 GroupedGEMM

Grouped GEMM supports multiple sub-matrices with different row sizes in a single call. The workflow is below:

`FP16/BF16 -> Quantize -> FP8 -> GroupedGEMM(FP8 × FP8) -> FP16/BF16`

Example:

```python
import torch
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
)

device = "cuda:0"
dtype = torch.bfloat16

# 4 groups, total rows M = 128
G, M, N, K = 4, 128, 256, 512
group_lens = torch.tensor([32, 16, 48, 32], device=device)

a = torch.randn(M, K, device=device, dtype=dtype)
b = torch.randn(G, N, K, device=device, dtype=dtype)  # shape [G, N, K] if trans_b=True

fp8_cfg = Float8QuantConfig(
    format=Format.E4M3,
    granularity=ScalingGranularity.TENSORWISE,  # or ROWWISE
)

c = turbo.ops.grouped_gemm_fp8(a, b, group_lens, trans_b=True, config=fp8_cfg)
print(c)
print(c.shape)  # [128, 256]
```

### 3.4 MXFP8 GEMM

MXFP8 uses the **MX block-wise** scaling recipe defined by the OCP Microscaling spec: each
contiguous block of 32 elements (`block_size=32`) shares a single E8M0 scale, and the data
elements are stored in FP8 (E4M3 / E5M2). Compared with TENSORWISE / ROWWISE FP8, MXFP8
preserves more dynamic range per block while keeping the same 8-bit footprint, which usually
gives better accuracy on long-tail activations.

> **Note:** MXFP8 GEMM requires **gfx950 or higher**, and `M`, `N`, `K` must be multiples of 16.
> The internal kernel runs in **NT** layout, so call it with `trans_a=False, trans_b=True`.

Computation flow:

`FP16/BF16 → Quantize (block=32, E8M0 scale) → MXFP8 → GEMM(MXFP8 × MXFP8) → FP16/BF16`

Example:

```python
import torch
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
)

device = "cuda:0"
dtype = torch.bfloat16

# M, N, K must be multiples of 16 for MX_BLOCKWISE.
M, N, K = 128, 256, 512
# a [M, K]
a = torch.randn((M, K), dtype=dtype, device=device)
# b [N, K]  (NT layout: trans_b=True)
b = torch.randn((N, K), dtype=dtype, device=device)

# Set quant config through Float8QuantConfig with MX_BLOCKWISE granularity.
# block_size must be 32 and scale_dtype must be E8M0 for MXFP8.
mxfp8_cfg = Float8QuantConfig(
    format=Format.E4M3,                          # or Format.E5M2 / Format.HYBRID
    granularity=ScalingGranularity.MX_BLOCKWISE,
    block_size=32,
    scale_dtype=ScaleDtype.E8M0,
)

# MXFP8 kernel runs in NT layout, so trans_b=True is required.
c = turbo.ops.gemm_fp8(a, b, trans_a=False, trans_b=True, out_dtype=dtype, config=mxfp8_cfg)
print(c)
print(c.shape)  # [128, 256]
```

### 3.5 MXFP4 GEMM

MXFP4 GEMM stores data in FP4 (`E2M1_X2`, two FP4 values packed per byte) with an E8M0 scale
per 32-element block, and additionally applies recipe tricks such as **2D block quantization**
and **random Hadamard transform (RHT)** to recover accuracy at 4-bit precision.
Reference: https://arxiv.org/pdf/2509.25149

> **Note:** MXFP4 GEMM requires **gfx950 or higher**.

See [MXFP4 training](./features/mxfp4.md) for the grouped GEMM, the fused MLP ops, weight de-oscillation and the backends.

Computation flow:

`FP16/BF16 → Quantize (block=32, E8M0 scale, RHT/2D-block) → MXFP4 → GEMM(MXFP4 × MXFP4) → FP16/BF16`

Example:

```python
import torch
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
)

device = "cuda:0"
dtype = torch.bfloat16

M, N, K = 128, 256, 512
# a [M, K]
a = torch.randn((M, K), dtype=dtype, device=device)
# b [N, K]  (NT layout: trans_b=True)
b = torch.randn((N, K), dtype=dtype, device=device)

# Set quant config through Float4QuantConfig class.
# Currently only MX_BLOCKWISE granularity with E2M1_X2 + E8M0 scale is supported.
mxfp4_cfg = Float4QuantConfig(
    format=Format.E2M1_X2,
    granularity=ScalingGranularity.MX_BLOCKWISE,
    block_size=32,
    scale_dtype=ScaleDtype.E8M0,
)

c = turbo.ops.gemm_fp4(a, b, trans_a=False, trans_b=True, out_dtype=dtype, config=mxfp4_cfg)
print(c)
print(c.shape)  # [128, 256]
```

## 4. DeepEP

We added some new params for DeepEP buffer and dispatch. The normal kernels can be used in model training as the below example code shows.

The intranode kernels implement the data transfer of upstream DeepEP V1 (rings) or V2 (fixed per-token slots); MI300 / MI355 run V1 and MI455X (gfx1250) runs V2. See [DeepEP](./features/deep_ep.md) for how they differ and for the known issues of V2. V2 keeps the whole batch in its buffer, so size the buffer from the tokens per rank as `get_buffer` below does (`turbo.ops.moe_dispatch` does this by itself).

```python
import torch
import torch.distributed as dist
from typing import List, Tuple, Optional, Union

from primus_turbo.pytorch.deep_ep import Buffer, EventOverlap

# Communication buffer (will allocate at runtime)
_buffer: Optional[Buffer] = None

# Set the number of SMs to use
# NOTES: this is a static variable
Buffer.set_num_sms(24)


# You may call this function at the framework initialization
# `num_max_tokens_per_rank`: the most tokens a rank dispatches at once, the same value on every rank
def get_buffer(group: dist.ProcessGroup,
               hidden_bytes: int, num_max_tokens_per_rank: int, num_topk: int) -> Buffer:
    global _buffer

    # NOTES: you may also replace `get_*_config` with your auto-tuned results via all the tests
    num_nvl_bytes, num_rdma_bytes = 0, 0
    for config in (Buffer.get_dispatch_config(group.size()), Buffer.get_combine_config(group.size())):
        num_nvl_bytes = max(config.get_nvl_buffer_size_hint(hidden_bytes, group.size()), num_nvl_bytes)
        num_rdma_bytes = max(config.get_rdma_buffer_size_hint(hidden_bytes, group.size()), num_rdma_bytes)
    # V2 (MI455X) holds the whole batch; the hint is 0 where V1 runs
    num_nvl_bytes = max(Buffer.get_token_buffer_size_hint(num_max_tokens_per_rank, hidden_bytes,
                                                          group.size(), num_topk), num_nvl_bytes)

    # Allocate a buffer if not existed or not enough buffer size.
    # Set ``PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM=1`` to force dispatch/combine kernels
    # onto the caller's current CUDA stream (default ``0``).
    if _buffer is None or _buffer.group != group or _buffer.num_nvl_bytes < num_nvl_bytes or _buffer.num_rdma_bytes < num_rdma_bytes:
        _buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes)
    return _buffer


def get_hidden_bytes(x: torch.Tensor) -> int:
    t = x[0] if isinstance(x, tuple) else x
    return t.size(1) * max(t.element_size(), 2)


def dispatch_forward(x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                     topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                     num_experts: int, previous_event: Optional[EventOverlap] = None,
                     num_recv_tokens_per_expert_as_cuda: bool=False,) -> \
        Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, List, Tuple, EventOverlap]:
    # NOTES: an optional `previous_event` means a CUDA event captured that you want to make it as a dependency
    # of the dispatch kernel, it may be useful with communication-computation overlap. For more information, please
    # refer to the docs of `Buffer.dispatch`
    global _buffer

    # Calculate layout before actual dispatch
    num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, previous_event = \
        _buffer.get_dispatch_layout(topk_idx, num_experts,
                                    previous_event=previous_event, async_finish=True,
                                    allocate_on_comm_stream=previous_event is not None)
    # Do MoE dispatch
    # NOTES: the CPU will wait for GPU's signal to arrive, so this is not compatible with CUDA graph
    # Unless you specify `num_worst_tokens`, but this flag is for intranode only
    # For more advanced usages, please refer to the docs of the `dispatch` function
    recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event = \
        _buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                         num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                         is_token_in_rank=is_token_in_rank, num_tokens_per_expert=num_tokens_per_expert,
                         previous_event=previous_event, async_finish=True,
                         allocate_on_comm_stream=True,
                         num_recv_tokens_per_expert_as_cuda=num_recv_tokens_per_expert_as_cuda,)
    # For event management, please refer to the docs of the `EventOverlap` class
    return recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event


def dispatch_backward(grad_recv_x: torch.Tensor, grad_recv_topk_weights: torch.Tensor, handle: Tuple) -> \
        Tuple[torch.Tensor, torch.Tensor, EventOverlap]:
    global _buffer

    # The backward process of MoE dispatch is actually a combine
    # For more advanced usages, please refer to the docs of the `combine` function
    combined_grad_x, combined_grad_recv_topk_weights, event = \
        _buffer.combine(grad_recv_x, handle, topk_weights=grad_recv_topk_weights, async_finish=True)

    # For event management, please refer to the docs of the `EventOverlap` class
    return combined_grad_x, combined_grad_recv_topk_weights, event


def combine_forward(x: torch.Tensor, handle: Tuple, previous_event: Optional[EventOverlap] = None) -> \
        Tuple[torch.Tensor, EventOverlap]:
    global _buffer

    # Do MoE combine
    # For more advanced usages, please refer to the docs of the `combine` function
    combined_x, _, event = _buffer.combine(x, handle, async_finish=True, previous_event=previous_event,
                                           allocate_on_comm_stream=previous_event is not None)

    # For event management, please refer to the docs of the `EventOverlap` class
    return combined_x, event


def combine_backward(grad_combined_x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                     handle: Tuple, previous_event: Optional[EventOverlap] = None) -> \
        Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], EventOverlap]:
    global _buffer

    # The backward process of MoE combine is actually a dispatch
    # For more advanced usages, please refer to the docs of the `dispatch` function
    grad_x, _, _, _, _, event = _buffer.dispatch(grad_combined_x, handle=handle, async_finish=True,
                                                 previous_event=previous_event,
                                                 allocate_on_comm_stream=previous_event is not None)

    # For event management, please refer to the docs of the `EventOverlap` class
    return grad_x, event
```

## 5. Backend and AutoTune

Some Primus-Turbo operators provide multiple backends. You can force a backend (for reproducibility/debugging) or enable AutoTune to pick the fastest backend for your shapes on the current GPU.

Priority (high to low):

1. Code settings (`GlobalBackendManager.set_*_backend(...)`)
2. Environment variables (`PRIMUS_TURBO_*_BACKEND`)
3. AutoTune (`PRIMUS_TURBO_AUTO_TUNE=1`, or `PRIMUS_TURBO_*_BACKEND=autotune` for a single operator)
4. Operator defaults
5. Fallback: try all registered backends

### 5.1 Backend Selection

You can set backends in code via `GlobalBackendManager`.

```python
import torch
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
)

device = "cuda:0"
dtype = torch.bfloat16

# Set GEMM backend to CK
GlobalBackendManager.set_gemm_backend(BackendType.CK)

M, N, K = 128, 256, 512
a = torch.randn((M, K), dtype=dtype, device=device)
b = torch.randn((N, K), dtype=dtype, device=device)  # [N, K] when trans_b=True

fp8_cfg = Float8QuantConfig(
    format=Format.E4M3,
    granularity=ScalingGranularity.TENSORWISE,
)

out = turbo.ops.gemm_fp8(a, b, trans_a=False, trans_b=True, out_dtype=dtype, config=fp8_cfg)
print(out.shape)

# Unset GEMM backend
GlobalBackendManager.set_gemm_backend(None)
```

### 5.2 AutoTune

AutoTune profiles compatible backends on the first call (per input "key", usually shape/dtype/layout) and caches the fastest choice. This is useful for stable shapes, but may add overhead if shapes change frequently.

NOTE: AutoTune is skipped during CUDA graph capture.

```python
import torch
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import GlobalBackendManager

GlobalBackendManager.set_auto_tune(True)  # or set PRIMUS_TURBO_AUTO_TUNE=1

# First call may be slower due to profiling; later calls hit the cache.
# Use fixed shapes for best results.
device = "cuda:0"
dtype = torch.bfloat16
G, M, N, K = 4, 128, 256, 512
group_lens = torch.tensor([32, 16, 48, 32], dtype=torch.long, device=device)
a = torch.randn(M, K, device=device, dtype=dtype)
b = torch.randn(G, K, N, device=device, dtype=dtype)
out = turbo.ops.grouped_gemm(a, b, group_lens, trans_b=False)
print(out.shape)

# Clear backend settings + all AutoTune caches.
GlobalBackendManager.reset()
```

`set_auto_tune(True)` turns AutoTune on for every operator. To auto-tune a single
operator (or a single precision of it) while leaving everything else alone, pass
`auto_tune=True` instead of naming a backend:

```python
from primus_turbo.pytorch.core.backend import GlobalBackendManager, PrecisionType

# AutoTune FP8 GEMM only; other precisions keep their defaults.
GlobalBackendManager.set_gemm_backend(auto_tune=True, precision=PrecisionType.FP8)
```

NOTE: a backend and `auto_tune=True` are mutually exclusive. MoE dispatch/combine
does not support AutoTune at all.

### 5.3 Environment Variables

You can also control backend selection and AutoTune via environment variables:

```bash
export PRIMUS_TURBO_AUTO_TUNE=1
export PRIMUS_TURBO_GEMM_BACKEND=HIPBLASLT
export PRIMUS_TURBO_GROUPED_GEMM_BACKEND=CK
export PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND=DEEP_EP
```

`PRIMUS_TURBO_*_BACKEND` also accepts `autotune` as a backend name, which enables
AutoTune for that operator alone instead of the whole library. It composes with
the per-precision syntax:

```bash
# AutoTune GEMM at every precision.
export PRIMUS_TURBO_GEMM_BACKEND=autotune

# AutoTune FP8 Grouped GEMM only; every other precision uses CK.
export PRIMUS_TURBO_GROUPED_GEMM_BACKEND=fp8:autotune,other:ck
```
