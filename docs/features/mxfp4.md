# MXFP4 training

## Summary

MXFP4 runs the GEMMs of dense and MoE layers in 4-bit floating point, forward and backward: values
in FP4 (E2M1, two per byte) with one E8M0 scale per block of 32 elements. To keep training accurate
at 4 bits, every GEMM op quantizes its operands with a fixed recipe, after
[arXiv:2509.25149](https://arxiv.org/pdf/2509.25149):

- weights use 32 × 32 blocks (2D block quantization), so a weight and its transpose share scales;
- the column-wise copy of the activations, which the weight gradient reads, goes through a random
  Hadamard transform (RHT);
- gradients can be quantized with stochastic rounding.

Besides the GEMMs, Primus-Turbo provides the quantization kernels that feed them and fused ops for
the parts of a training step that run around the GEMMs: the dense and expert MLPs with their
activation, residual add + RMSNorm, the MoE gather, and weight de-oscillation.

## Support matrix

| | gfx942 (MI300X / MI325X) | gfx950 (MI350X / MI355X) | gfx1250 (MI455X) |
|---|:-:|:-:|:-:|
| `gemm_fp4` | — | ✅ | — |
| `mlp_fp4` (dense GLU MLP, activation fused into the GEMMs) | — | ✅ | — |
| `grouped_gemm_fp4` | — | ✅ | ✅ |
| `grouped_mlp_fp4` (expert GLU MLP, activation fused into the GEMMs) | — | ✅ | — |
| `quantize_fp4` / `quantize_fp4_with_trans`, `dequantize_fp4` | — | ✅ | ✅ |
| `grouped_quantize_fp4` / `_with_trans`, `grouped_dequantize_fp4` (fuse the MoE gather) | — | ✅ | ✅ |
| `rmsnorm_residual_fp4` (residual add + RMSNorm + MXFP4 quantization) | — | ✅ | — |
| `weight_deosc_update` / `weight_deosc_close` | ✅ | ✅ | — |
| `weight_deosc_qdq` (fused MXFP4 QDQ + oscillation tracking) | — | ✅ | — |

The GEMM, MLP and quantization ops need gfx950 or later and raise on gfx942. `weight_deosc_update`
and `weight_deosc_close` also run on gfx942.

Frameworks: PyTorch. See [Supported Operators § GEMM](../supported_ops.md#21-gemm),
[§ Grouped GEMM](../supported_ops.md#22-grouped-gemm-moe-experts) and
[§ Quantization](../supported_ops.md#26-quantization-and-low-precision-training-support).

## Usage

Install Primus-Turbo as in the [Quick Start](../../README.md#-quick-start).

Dense GEMM. Pass bf16 / fp16 operands; the op quantizes them in the forward and backward:

```python
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.low_precision import Float4QuantConfig

config = Float4QuantConfig()  # E2M1 values, E8M0 scales, MX blocks of 32
c = turbo.ops.gemm_fp4(a, b, trans_b=True, config=config)  # a [M, K], b [N, K]
```

MoE experts. `a` is the tokens sorted by expert, `group_lens` the number of tokens per expert:

```python
c = turbo.ops.grouped_gemm_fp4(a, b, group_lens, trans_b=True, config=config)  # b [E, N, K]
```

Whole MLPs, with the GLU activation fused into the GEMM epilogues:

```python
# dense: w1 [2I, K], w2 [K, I]
y = turbo.ops.mlp_fp4(x, w1, w2, config=config)
# experts: w1 [E, 2I, K], w2 [E, K, I]; probs are the router weights of the sorted tokens
y = turbo.ops.grouped_mlp_fp4(
    x, w1, w2, group_lens, probs, trans_w1=True, trans_w2=True, config=config
)
```

`w1` holds the gate rows, then the up rows. The default activation is SiLU (SwiGLU);
`clamp_limit` clamps the GLU inputs before the activation.

Already-quantized operands: every GEMM op also takes a `QuantizedTensor` (or a
`QuantizedTensorPair` with its column-wise copy), and then skips that quantization. This is how a
framework caches the quantized weights across micro-batches.

Full example: [Examples § MXFP4 GEMM](../examples.md#35-mxfp4-gemm).

### Weight de-oscillation

At 4 bits, a weight that sits near a rounding boundary can flip between two FP4 values every step
while its FP32 master copy barely moves. The `weight_deosc_*` ops find and stop these weights. They
run on the optimizer's FP32 shard, between steps:

- `weight_deosc_update` adds up, over a period, how far each weight moved in BF16 and how far its
  MXFP4 quantize-dequantize (QDQ) moved;
- `weight_deosc_close` ends the period: where the QDQ moved at least `ratio_threshold` times more
  than the weight itself, it snaps the master weight to its QDQ value, then clears the
  accumulators;
- `weight_deosc_qdq` (gfx950) does the QDQ, the tracking and, with `close=True`, the closure in one
  kernel, without materializing the QDQ copy. Pass the same `scale_rounding_mode` as the forward
  GEMMs so both quantize on the same scale grid.

## Configuration

### `Float4QuantConfig`

| Field | Default | Meaning |
|---|---|---|
| `use_gradient_sr` | `False` | Quantize gradients with stochastic rounding. |
| `scale_rounding_mode` | `0` | Bias of the E8M0 scale exponent: 0 = half ULP, 1 = one ULP, 2 = three-eighths ULP ([arXiv:2607.24377](https://arxiv.org/abs/2607.24377)). |
| `use_preshuffle` | `False` | Keep operands and scales in AITER's shuffled layout. Not accepted by `mlp_fp4` / `grouped_mlp_fp4`. |
| `default_backend` | `None` | The backend `gemm_fp4` tries first for its forward and backward GEMMs: `BackendType.AITER`, `HIPBLASLT` or `FLYDSL`. `None` keeps today's default (AITER with `use_preshuffle=True`, otherwise HIPBLASLT). A default, not a pin: `set_gemm_backend()` / `PRIMUS_TURBO_GEMM_BACKEND` and auto-tune still take precedence, and a shape the backend cannot run falls back. `HIPBLASLT` or `FLYDSL` with `use_preshuffle=True` raises (the preshuffled scales are AITER's layout). Read by `gemm_fp4` only: `grouped_gemm_fp4`, `mlp_fp4` and `grouped_mlp_fp4` raise `ValueError` when it is set. |

The format (`E2M1_X2`), granularity (`MX_BLOCKWISE`), scale type (`E8M0`) and block size (32) are
the only supported values; other values raise.

### MXFP8 forward with an MXFP4 backward

`gemm_fp8` can keep its MXFP8 forward and run the two backward GEMMs (dgrad and wgrad) in MXFP4:

```python
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig, Float8QuantConfig, Format, ScaleDtype, ScalingGranularity,
)

config = Float8QuantConfig(
    granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32, scale_dtype=ScaleDtype.E8M0,
    dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2,
    fp4_backward=Float4QuantConfig(use_gradient_sr=True),  # optional; None = Float4QuantConfig()
)
c = turbo.ops.gemm_fp8(a, b, trans_b=True, config=config)  # a [M, K], b [N, K]
```

| Field | Default | Meaning |
|---|---|---|
| `dgrad_format`, `wgrad_format` | `None` | `None`: the backward runs in the forward's format. `Format.E2M1_X2`: MXFP4, with the recipe of the forward's granularity; only `MX_BLOCKWISE` and `TENSORWISE` with `DELAYED` scaling (below) have one for now. Both must be equal, and `format=HYBRID` is refused (its E5M2 gradients would be ignored). |
| `fp4_backward` | `None` | The `Float4QuantConfig` of the MXFP4 backward: gradient stochastic rounding, scale rounding, preshuffle and `default_backend`. Only with an `E2M1_X2` backward format. |

The MXFP4 recipe follows the forward granularity, and only `MX_BLOCKWISE` and `TENSORWISE` (next section) have one for now. With
`MX_BLOCKWISE` the backward is `gemm_fp4`'s own: the same recipes (RHT on the activation's columns, 2-D weight blocks, the
gradient's stochastic rounding) and the same kernels, so the gradients are `gemm_fp4`'s bytes. The forward
quantizes each operand once into an MXFP8 row copy for the GEMM and an MXFP4 column copy, and only the
MXFP4 copies are kept for backward. The op raises where MXFP4 is not supported instead of falling back to an
MXFP8 backward (on gfx942 through the MXFP8 support assert).

Constraints of this mode:

- Operands are plain `bfloat16` / `float16` tensors, as for `gemm_fp4` (the all-MXFP8 path also takes `float32`),
  and not `QuantizedTensor`. They must be contiguous: like `gemm_fp4` (and unlike the all-MXFP8 path, which copies), the op
  raises on a non-contiguous operand instead of copying it.
- `Float8QuantConfig.default_backend` covers the forward GEMM only; the backward GEMMs read
  `fp4_backward.default_backend`.
- `K` is a multiple of 32 (checked by the quantizer) and `N` a multiple of 32 (the gradient quantizer works in
  blocks of 32 along it). `N` is checked in forward when a gradient is needed, so `N = 272` raises `ValueError`
  there and not in backward; under `torch.no_grad()` or when no input requires a gradient, the check is not
  applied. The remaining limits are the MXFP4 backends' own, as in `gemm_fp4`: a shape `gemm_fp4` cannot run
  fails in the backward with "No compatible backend".
- Any token count `M` of at least 1 runs (`M = 0` raises `ValueError`). The MXFP4 backends need `M` in multiples
  of 16 (hipBLASLt, AITER) or 64 (FlyDSL), and the weight gradient sums over it, so the op pads the tokens with
  zero rows to a multiple of 128 before it quantizes them, and drops them again: the output is copied without
  them, and dX is a view of the padded gradient's first `M` rows. The zero rows contribute exactly zero, and 128
  is the length the column quantizer pads the weight gradient's sum to anyway, so the gradients are `gemm_fp4`'s
  bytes at the same `M` wherever both run the same library. With `default_backend=FLYDSL` and `M` off a multiple
  of 64 they do not: `gemm_fp4` cannot run FlyDSL there (it falls back, or raises under strict dispatch), while
  the padded op can.
- With gradient stochastic rounding, the rounding draws depend on which quantizer kernel runs, not on the padding.
  With `use_preshuffle` both sides quantize the output gradient with the same kernel, so the gradients are
  `gemm_fp4`'s bytes under the same seed at any `M`. Without it, `gemm_fp4` quantizes a bf16 output gradient with
  the FlyDSL kernel only when `M` and `N` are multiples of 64, and the op's padded `M` always is one. So the bytes
  match when `M` is a multiple of 64; otherwise the gradients can be another stochastic rounding of the same
  values.
- A call whose `M` is already a multiple of 128 is not copied. An unaligned one copies `x`, the output gradient
  and the output, which costs memory traffic in proportion to their size, and runs the GEMMs on up to 127 extra
  rows, which matters only for small `M`. Keep token counts multiples of 128 where the model allows it.
- Size limits: the backward GEMMs write dX (`M * K`, with `M` rounded up to 128) and dW (`N * K`). An FP4 GEMM
  output of 2**32 bytes or more (2**31 elements of `bfloat16` or `float16`, 2**30 of `float32`) is refused by the
  hipBLASLt backend (it finds no algorithm) and the AITER backend (it writes wrong rows), in `gemm_fp4` too, so
  dispatch runs it on FlyDSL. Where FlyDSL cannot take it,
  the call is refused in forward (same conditions as above) with `ValueError`, before any kernel runs:
  - with `fp4_backward.use_preshuffle=True` (only AITER takes preshuffled operands), when dX or dW reaches
    2**31 elements: for example `M = 131072` with `K = 16384`. Use `use_preshuffle=False`, or split the
    micro-batch (fewer tokens per call);
  - with `fuse_bgrad_accum_pattern` into a `main_grad` whose dtype is not the output's, fp32 for example
    (FlyDSL accumulates only into the output's 16-bit dtype, so only hipBLASLt takes it), when dW reaches
    2**32 bytes of `main_grad`: 2**30 elements of `float32`.

  Operand sizes are not limited: the output gradient (`M * N`) past 2**31 elements runs on every backend.
- The one-read quantizer (`quantize_fp8_with_fp4_trans`, which quantizes `x` and the weight in forward) runs its
  fused FlyDSL kernel for `bfloat16` inputs on gfx950 whose two dimensions are multiples of 64, without
  `use_preshuffle` (shuffled recipes). Every other input runs two quantizer calls, the MXFP8 row copy and the
  MXFP4 column copy, so it reads its input twice; the op logs this once per shape at INFO level.
- Only the dense `gemm_fp8` reads these fields. `grouped_gemm_fp8` and `grouped_mlp_fp8` raise `ValueError` for a
  config that sets them, so a config shared with grouped layers cannot give MXFP4 gradients on dense layers and
  MXFP8 on experts.
- `torch.compile`: on plain tensors the forward and the backward are traced into the caller's graph, as for
  `gemm_fp8`'s MXFP8 path, and `mode="reduce-overhead"` captures them in CUDA graphs. Gradient stochastic
  rounding keeps the untraced path (a graph break), as in `gemm_fp4`: its seed is host state drawn per call.
  The backward GEMMs choose their library through `gemm_fp4`'s dispatcher when they run, so
  `PRIMUS_TURBO_STRICT_DISPATCH=1` holds compiled as well.
- `gemm_fp4` and this path skip a gradient that autograd does not need (a frozen weight or input). With
  `fuse_bgrad_accum_pattern="megatron"`, a weight with `requires_grad=False` that carries `main_grad` is still
  flagged `grad_added_to_main_grad` in forward, but its `main_grad` is no longer accumulated into (it was
  before, in `gemm_fp4`).

### FP8 forward with an MXFP4 backward (delayed scaling)

`gemm_fp8` can also keep a tensorwise E4M3 forward whose scales are kept from earlier steps
([delayed scaling](../examples.md#32-fp8-gemm)) and run the two backward GEMMs in MXFP4. The recipe is `h16_all`:
the output gradient, the weight and the activation are each rotated with the 16-point Hadamard along their
contraction axis and quantized per 32 values with E8M0 scales (round to nearest), and the two GEMMs are FlyDSL
kernels:

```python
from primus_turbo.pytorch.core import DelayedScaling, make_forward_state

config = Float8QuantConfig(
    granularity=ScalingGranularity.TENSORWISE, strategy=ScalingStrategy.DELAYED,
    dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2,
)
recipe = DelayedScaling()
state = make_forward_state(recipe, config, device)  # input and weight scale; no output-gradient slot
c = turbo.ops.gemm_fp8(a, b, trans_b=True, config=config, scaling_state=state)  # a [M, K], b [N, K]
recipe.step()  # once per optimizer step
```

- Only this combination is accepted: `TENSORWISE`, `DELAYED`, `format=E4M3`, and `fp4_backward` of `None` or
  `Float4QuantConfig()` (the recipe has no knobs). `TENSORWISE` with `DYNAMIC` scaling and an `E2M1_X2` backward is
  refused.
- The state comes from `make_forward_state`: no output gradient is cast in FP8, so the output-gradient slot of
  `recipe.make_state`'s state would never turn ready and keep a host read-back in every `recipe.step()`. The recipe's
  `step()`, its scale formula and its keep-previous rule are unchanged.
- Plain contiguous `bfloat16` operands `a [M, K]` and `b [N, K]` (`trans_b=True`), a `bfloat16` output, gfx950, `N` and
  `K` multiples of 256, any `M` of at least 1 (padded inside). No `fuse_bgrad_accum_pattern`, no `QuantizedTensor`
  operand. Under `torch.compile` the call is traced into the caller's graph (no graph break, `fullgraph=True` holds):
  the state's scales and amaxes are graph inputs and the casts raise the amaxes in place; an operand turning ready is
  one recompile, as for any delayed-scaling call.
- Each operand is cast and packed by one op, `quantize_fp8_mxfp4_h16_dual_impl(x, scale, amax, pack_col)`: with the
  stored scale (a ready operand) one FlyDSL kernel reads it once and writes the FP8 row pack and the MXFP4 column
  pack, and the abs-max is folded into `amax`; an operand that is not ready casts with its own scale and
  records its amax beside the cast.
- Only the dense `gemm_fp8` reads the fields; `grouped_gemm_fp8` and `grouped_mlp_fp8` raise `ValueError`, as above.

#### Evaluating around a recipe: `preserve_delayed_scaling`

A model that evaluates between training steps with the delayed scales (casting with the scales of the last step, and with
each batch's amax as the next batch's scale if `recipe.step()` is called after every batch) must not leave that evaluation in
the recipe: its casts raise the training amaxes, and its `step()` calls overwrite the scales. `preserve_delayed_scaling(recipe)`
(`primus_turbo.pytorch.core`) is a context manager that puts everything back on exit, also if the block raises:

```python
from primus_turbo.pytorch.core import preserve_delayed_scaling

recipe.step()                              # the training step's update
with preserve_delayed_scaling(recipe):     # snapshot
    for batch in eval_batches:
        model(batch)                       # casts with the scales of the step above, records amaxes
        recipe.step()                      # optional: the next batch casts with this batch's amax
# every scale, amax and ready flag, the waiting list, the readiness poll, the step count and the refresh schedule are
# bit for bit what they were; the next training step() finds what it would have found without the evaluation
```

- It saves the recipe's two flat buffers (every state's `scale` and `amax` are views of them, so a compiled graph or a
  backward that holds a view still sees the restored values), each state's ready flags, and for a `make_forward_state`
  state its mask of unused slots. The copies are device copies on the current stream and read nothing back, so neither the
  snapshot nor the restore waits for the host. Order matters on the stream: the fused cast raises the amax in its own launch, and
  a restore enqueued after it on the same stream lands after its last atomic. The snapshot goes on the current stream at entry
  and the restore on the current stream at exit, so enter and leave the block on the stream that runs the training `step()` and
  the casts. Two things go wrong from another stream: the snapshot can run before the training step's update and its
  `amax.zero_()` and then holds stale values, and the next forward can read the scales before the restore lands. If the block has
  to run on another stream, order it: `side.wait_stream(train)` before entering and `train.wait_stream(side)` after leaving. Work
  launched on a stream other than the current one inside the block has to be ordered before the block ends by whoever launched it.
- With `amax_reduction_group`, a `recipe.step()` inside the block is a collective, as it is in training: every rank of the group
  must call it the same number of times (one per batch), which a different number of evaluation batches per rank breaks. The
  snapshot and the restore themselves communicate nothing.
- It does not leave a readiness poll pending that the evaluation started: `step()` starts a host copy of the "usable" flags and
  the next `step()` reads it to ready the operands that got their first scale, so a poll from an evaluation's `step()` left in
  place would ready an operand whose scale the restore put back to 1. The poll that was pending at entry (the training step's)
  is put back, so the next training `step()` reads it as if the evaluation had not run.
- The recipe must be packed (one `recipe.step()` has run since its states were made) and its states must not change in the
  block (made, registered, dropped, reset or moved): `RuntimeError` otherwise, and nothing is written back. States that belong
  to no recipe, such as a deep copy of a model, are not part of it.
- Under `torch.compile`, an evaluation that readies an operand recompiles the casts for the new flags once; the restore
  brings the old flags back, so the training step's graph is the one it was.
- `DelayedScalingSnapshot(recipe)` and its `restore()` are the two halves, for a caller that restores more than once from the
  same point.

### FP8 forward weight pre-quantized for an FSDP2 all-gather

With the tensorwise FP8 forward and the MXFP4 backward above, `gemm_fp8` packs its weight `[N, K]` twice per step: the FP8
rows the forward GEMM reads and the MXFP4 column pack the data gradient reads. After an FSDP2 all-gather of the bf16 weight
every rank packs the whole weight. `primus_turbo.pytorch.ops.fp8_prequant` lets each rank pack only its shard and gather the
packs instead (about 1.53 bytes per element against 2 for bf16), so the step does `1 / world` of the packing and no bf16 copy
of the gathered weight exists. The gathered packs are the full weight's packs bit for bit, and `gemm_fp8` takes the gathered
weight, an `FP8H16PrequantizedWeight`, where it takes the bf16 weight.

- The weight's FP8 scale is the *current* global amax of the weight, not a delayed one: `fp8_weight_amax(shards, group)` gives
  it for all weights at once (one fused norm and one all-reduce), once per optimizer step, after the step and before the next
  forward, on every rank at the same point. It is a collective, so it never runs inside a pre-all-gather hook.
- `FP8H16ShardPacker(n, k, world, dtype, device)(shard, amax[i:i + 1])` returns what a rank contributes: the FP8 rows (flat),
  the two column payloads `[K, ns/2]` and `[K, ns/32]` (uint8, gathered along dim 1 with `AllGatherInput(dim=1)`) and the 0-d
  `scale_inv`. `fp8_h16_shard_unsupported(n, k, world)` says whether a shape can be gathered this way (N and K multiples of 256,
  shards of whole 32-row MX blocks).
- A torch without `AllGatherInput` cannot gather along dim 1: pass `col_layout="rank_major"` to the packer (the three payloads
  come back as flat bf16 views of the same bytes) and to `FP8H16PrequantizedWeight.gather`, which keeps the stacked column slabs
  in FSDP2's buffers and regroups them into the K-major planes (`fp8_h16_col_regroup`, two copies of pure data movement) where
  the data gradient reads them. The weight, the GEMMs and the bytes they read are the same as with the records; the cost is that
  regroup, once per backward of the weight (so once per micro-batch with gradient accumulation), into a transient buffer.
- FSDP2 calls `fsdp_post_all_gather(out=...)` on every gather after the first of a weight: the buffers are the same, re-filled,
  and the step's scale is a new value, which `weight.refill(scale_inv)` writes in place. A hook that leaves it out uses the first
  step's scale on every later step.
- The weight carries its own scale, so the delayed state of the GEMM is made for the input only,
  `make_forward_state(recipe, config, device, operands=("input",))`: the weight slot of a state that nothing records into would
  keep the state on the recipe's waiting list. `gemm_fp8` refuses the other combinations (an input-only state with a bf16
  weight, a full state with a pre-quantized one).
- A weight whose payloads change during training (a bf16 shard for some steps, then these packs) needs
  `primus_turbo.pytorch.dist.reset_fsdp2_gather_layout` at the step the format changes.
- Needs gfx950, N and K multiples of 256, and either a torch whose FSDP2 has the `AllGatherInput` records
  (`torch.distributed.fsdp.experimental`) or `col_layout="rank_major"`. The weight gradient is a dense bf16 `[N, K]` (no `main_grad`); dense `gemm_fp8` only; torch.compile traceable.

```python
import torch
from torch.distributed.fsdp.experimental import AllGatherInput
from primus_turbo.pytorch.ops.fp8_prequant import FP8H16PrequantizedWeight, FP8H16ShardPacker, fp8_weight_amax


class FP8ShardWeight(torch.Tensor):  # the framework's wrapper of one fp32 master shard (the usual dispatch plumbing is left out)
    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        n, k = outer_size
        packer = FP8H16ShardPacker(n, k, mesh.size(), self._tensor.dtype, self._tensor.device)  # keep it between steps
        # module.amax is amax[i:i + 1] of the last fp8_weight_amax: a call without it raises
        fp8, col_q, col_s, scale_inv = packer(self._tensor, module.amax)
        return [fp8, AllGatherInput(col_q, dim=1), AllGatherInput(col_s, dim=1)], (n, k, mesh.size(), scale_inv)

    def fsdp_post_all_gather(self, outputs, metadata, param_dtype, *, out=None):
        n, k, world, scale_inv = metadata
        if out is not None:  # FSDP2 re-fills the buffers of the first gather: the planes are in place, the scale is new
            out.refill(scale_inv)
            return None
        weight = FP8H16PrequantizedWeight.gather(*outputs, scale_inv, n, k, world, param_dtype)
        return weight, tuple(weight.owned_buffers)


# after every optimizer step, before the next forward:
amax = fp8_weight_amax([m.weight.to_local()._tensor for m in fp8_linears], shard_group)
for i, m in enumerate(fp8_linears):
    m.amax = amax[i : i + 1]
# forward: turbo.ops.gemm_fp8(x, m.weight, trans_b=True, config=config, scaling_state=m.state)
```

### Gradient accumulation into `main_grad`

`fuse_bgrad_accum_pattern="megatron"` (`gemm_fp4`, `grouped_gemm_fp4`) and
`fuse_wgrad_accum_pattern="megatron"` (`mlp_fp4`, `grouped_mlp_fp4`) add the weight gradient
straight into the weight's `main_grad` in the GEMM epilogue, following Megatron DDP's contract,
instead of returning it for the framework to add. `PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1` lets
the expert wgrad overwrite `main_grad` on its first write of a step instead of reading it back.

### Backends

| Op | Backends |
|---|---|
| `gemm_fp4` | AITER (gfx950, NT only), HIPBLASLT, FLYDSL (gfx950) |
| `grouped_gemm_fp4` | FLYDSL (gfx950), TRITON |
| `mlp_fp4` | FLYDSL for the fused GLU GEMMs (required), HIPBLASLT for the others |
| `grouped_mlp_fp4` | FLYDSL (gfx950) |

Pick one with `PRIMUS_TURBO_GEMM_BACKEND` / `PRIMUS_TURBO_GROUPED_GEMM_BACKEND` (for example
`fp4:aiter`), or let `PRIMUS_TURBO_AUTO_TUNE=1` pick per shape. `PRIMUS_TURBO_DISPATCH_REPORT`
shows which backend ran for each shape. See [Environment variables](../env.md#backend-selection).

## Performance

No MXFP4-versus-BF16 comparison is published yet. Kernel results on MI355X, from the pull requests
that made them:

| Change | Result | Source |
|---|---|---|
| Dense GEMM: GPT-OSS shapes with a 2880 dimension run without a padded operand | 2.0–4.9% faster than AITER's best path on those shapes | [#487](https://github.com/AMD-AGI/Primus-Turbo/pull/487) |
| Dense GEMM and its fused quantization, timed together as one step | GPT-OSS shapes +22.2%, Llama shapes +8.5% | [#514](https://github.com/AMD-AGI/Primus-Turbo/pull/514) |
| Grouped GEMM: FC2 dgrad with the GLU backward fused | +8–15% on GPT-OSS, Qwen3 and DeepSeek-V3 expert shapes | [#523](https://github.com/AMD-AGI/Primus-Turbo/pull/523) |

Benchmark for `gemm_fp4`:

```bash
python benchmark/ops/training/bench_gemm_turbo.py --dtype fp4 --granularity mxfp4
```

The grouped and MLP ops have no benchmark in `benchmark/` yet, and the nightly benchmark machine
(MI325X) cannot run MXFP4.

## End-to-end impact

Primus-LM runs MXFP4 in these MI355X recipes:

- Megatron pretraining: Llama 3.1 8B, Qwen2.5 72B, Qwen3 30B-A3B;
- MLPerf: Llama 3.1 8B pretraining, GPT-OSS 20B pretraining (with weight de-oscillation),
  Llama 2 70B LoRA fine-tuning (the LoRA update is folded into the frozen MXFP4 base GEMM,
  [#609](https://github.com/AMD-AGI/Primus-Turbo/pull/609));
- diffusion: Flux 12B, Wan2.1.

One measured training-step result: on GPT-OSS 20B MXFP4 (8 × MI355X, DP8, MBS 4, GBS 32, sequence
8192), letting the expert wgrad overwrite `main_grad` on its first write of a step cut the step from
572.1 to 554.3 ms (−3.1%), with the same peak memory
([#534](https://github.com/AMD-AGI/Primus-Turbo/pull/534)). The step-time gain of MXFP4 over BF16
is not recorded yet.

## Known limitations

- The GEMM, MLP and quantization ops need gfx950 or later.
- One format: E2M1 values, E8M0 scales, MX blocks of 32.
- Weights are NT: `trans_b=True` for the GEMM ops, and `trans_w1=True, trans_w2=True` for the MLP
  ops. `grouped_mlp_fp4` defaults both to False, so pass them.
- `grouped_gemm_fp4` on gfx950: FLYDSL covers the NT layout with N a multiple of 64. Other shapes
  fall back to TRITON; `PRIMUS_TURBO_DISPATCH_REPORT` lists them, and
  `PRIMUS_TURBO_STRICT_DISPATCH=1` turns the fallback into an error
  ([Dispatch diagnostics](../env.md#dispatch-diagnostics)).
- On gfx1250, the grouped GEMM and the quantization ops run; the dense GEMM, the MLP ops and
  `rmsnorm_residual_fp4` do not.

## Further reading

- MoE gather fused into MXFP4 quantization: [MoE gather quantization](../moe_gather_quantization.md)
- Examples: [§ 3.5 MXFP4 GEMM](../examples.md#35-mxfp4-gemm)
- Tests: `tests/pytorch/ops/test_gemm_fp4.py`, `test_grouped_gemm_fp4.py`,
  `test_grouped_mlp_fp4.py`, `test_rmsnorm_mxfp4_fusion.py`, `test_deoscillation.py`
- Benchmark: `benchmark/ops/training/bench_gemm_turbo.py`
