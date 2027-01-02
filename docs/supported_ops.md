# Primus-Turbo: Scope and Supported Operators

- [1. Positioning: a training stack](#1-positioning-a-training-stack)
- [2. Supported operators (PyTorch)](#2-supported-operators-pytorch)
- [3. Supported modules (PyTorch)](#3-supported-modules-pytorch)
- [4. Supported operators (JAX)](#4-supported-operators-jax)
- [5. Appendix: backends per operator](#5-appendix-backends-per-operator)

## 1. Positioning: a training stack

Primus-Turbo is the **training** operator library of the Primus ecosystem on AMD GPUs. Every
operator it ships exists to make an LLM **training step** (forward + backward + communication +
low-precision bookkeeping) faster on MI300X / MI325X / MI350X / MI355X / MI455X.

What that means in practice:

- **Forward and backward.** Every compute operator ships as a `torch.autograd.Function` (or a JAX
  `custom_vjp`) with a backward pass. Forward-only kernels appear only as one dispatch backend of an
  operator that has a backward (for example the Gluon attention forward outside head dims 128 and
  192/128, picked when no gradient is needed).
- **Training-shaped workloads.** Large-M prefill-style shapes, variable-K grouped GEMMs for weight
  gradients, MoE expert parallelism with dispatch/combine backward, context-parallel attention.
- **Training precisions.** BF16 master path plus FP8 (tensorwise / rowwise / blockwise / MXFP8),
  MXFP6 and MXFP4 with the quantize-with-transpose variants backward needs.
- **Training communication.** DeepEP dispatch/combine, MegaMoE comm–compute fusion, Async-TP, and
  ring / all-to-all context parallelism.
- **Acceptance criterion.** A kernel change is accepted when it is correct in forward and backward
  and its gain carries over to an end-to-end training step (see `benchmark/pretrain`).

## 2. Supported operators (PyTorch)

Operators are available as `turbo.ops.<name>` (`import primus_turbo.pytorch as turbo`), except:

- `grouped_mlp_fp8`: `from primus_turbo.pytorch.ops.grouped_mlp_fp8 import grouped_mlp_fp8`
- `fused_mega_moe_fp8_stage1` / `_stage2`: `from primus_turbo.pytorch.ops.moe.fused_mega_moe_fp8 import ...`
- the communication APIs in [2.7](#27-communication-and-overlap), which are listed with their full paths.

Every operator below implements backward unless marked "fwd only".

Legend: ✅ supported · — not supported or not validated. Shape and layout limits are listed in the
notes; the kernel backend behind each cell is in
[Appendix: backends per operator](#5-appendix-backends-per-operator).

### 2.1 GEMM

| Op | Precision | MI300X / MI325X<br>gfx942 | MI350X / MI355X<br>gfx950 | MI455X<br>gfx1250 | Notes |
|---|---|:-:|:-:|:-:|---|
| `gemm` | BF16 / FP16 / FP32 | ✅ | ✅ | ✅ | gfx1250: a FlyDSL backend (`BackendType.FLYDSL`) for BF16 NT (the forward), N a multiple of 8, K of 64 and at least 128; by auto-tune or pinned, the default stays hipBLASLt |
| `linear_main_grad` | BF16 / FP16 / FP32 | ✅ | ✅ | — | `torch.nn.functional.linear` with autograd whose weight gradient `fuse_bgrad_accum_pattern="megatron"` writes into `main_grad` (`torch.mm(out=)` store, or an add), `wgrad_overwrite=True` / `False` choosing per call (compile-safe, no environment variable), for the linears left unquantized; the bias gradient is returned as usual |
| `gemm_fp8` | FP8 tensorwise | ✅ | ✅ | ✅ | E4M3 / E5M2 |
| | FP8 rowwise | ✅ | ✅ | ✅ | |
| | FP8 blockwise | ✅ | ✅ | ✅ | |
| | MXFP8 | — | ✅ | ✅ | gfx1250: E4M3, BF16 inputs and output, weight dims multiples of 16. gfx950: torch.compile traceable for plain BF16 / FP16 inputs and output |
| | MXFP8 forward, MXFP4 backward | — | ✅ | — | `Float8QuantConfig(dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)`; plain contiguous bf16 / fp16 operands, N a multiple of 32 when a gradient is needed, any M of at least 1 (padded inside the op); `fp4_backward=Float4QuantConfig(...)` configures this recipe; torch.compile traceable without stochastic rounding; dense only (the grouped ops reject it); the backward is `gemm_fp4`'s. See [MXFP4 training](./features/mxfp4.md#mxfp8-forward-with-an-mxfp4-backward) |
| | FP8 tensorwise forward, MXFP4 backward | — | ✅ | — | `Float8QuantConfig(strategy=DELAYED, dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)` with a `ForwardDelayedScalingState` (`make_forward_state`); E4M3 (`HYBRID` and E5M2 are refused); plain bf16 operands only (no pre-quantized ones), `a [M, K]` and `b [N, K]` (`trans_a=False`, `trans_b=True`), no `fuse_bgrad_accum_pattern`, a bf16 output; N and K positive multiples of 256 with or without a gradient, any M of at least 1 (padded inside the op); `fp4_backward` must be `None` or `Float4QuantConfig()` (the recipe has no knobs, any other value raises `ValueError`); the `h16_all` backward (16-point Hadamard on all four operands); torch.compile traceable (an operand turning ready is a recompile); dense only. See [MXFP4 training](./features/mxfp4.md#fp8-forward-with-an-mxfp4-backward-delayed-scaling) |
| `gemm_fp4` | MXFP4 | — | ✅ | — | torch.compile traceable for plain BF16 / FP16 inputs and output, without stochastic rounding or a fused gradient accumulation. See [MXFP4 training](./features/mxfp4.md) |
| `gemm_fp6` | MXFP6 (E2M3) | — | ✅ | — | M, N, K multiples of 256. `fuse_bgrad_accum_pattern="megatron"` sends the weight gradient to `main_grad`; `wgrad_overwrite=True` / `False` makes the store-or-add choice per call (compile-safe, no environment variable), `None` leaves it to `PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`. With `Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)` it runs the A6W4 recipe (E2M3 activation by E2M1 weight on the 16-point Hadamard, MXFP4 backward; gfx950; bf16, `trans_b=True`, N a multiple of 256, K of 1024, any M) |
| `mlp_fp4` | MXFP4 | — | ✅ | — | Dense GLU MLP with fused activation. See [MXFP4 training](./features/mxfp4.md) |
| `mlp_fp6` | MXFP6 (E2M3) | — | ✅ | — | Dense MLP `gelu_tanh(x @ w1.T + b1) @ w2.T + b2` on the `gemm_fp6` GEMMs, bias and GELU folded into the packer of fc2's operand; M, K, F and H multiples of 256. `fuse_bgrad_accum_pattern="megatron"` sends the `w1`, `w2` and `b1` gradients to `main_grad`; `triton_colsum=True` finishes the `b1` gradient with one Triton column sum of the packer's fp32 partials (the same sums in another order). With `Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)` it runs the A6W4 recipe (fc1's GEMM writes the activation's packs from its epilogue; M, F, H multiples of 256 and K, F of 1024; the weight gradients are returned, so `fuse_bgrad_accum_pattern` and `wgrad_overwrite` are refused; the saved pre-activation includes `b1` and `b1`'s gradient is not deterministic run to run) |
| `mlp_proj_fp6` | MXFP6 (E2M3) | — | ✅ | — | `o @ w_o.T + gelu_tanh(x @ w1.T + b1) @ w_2.T + b_out`: a single block's MLP and out-projection over `cat([o, act])` without the concatenation, on the `gemm_fp6` GEMMs; M, K, F, H and Ko multiples of 256. `fuse_bgrad_accum_pattern="megatron"` sends the `w1`, `b1`, `w_o` and `w_2` gradients to `main_grad`; `wgrad_overwrite=(w1, b1, w_o, w_2)` makes the store-or-add choice per parameter; `merged_act_pack=True` packs `o` and the activation in one FlyDSL launch (`quantize_mxfp6_pair_dual`; training forward only, needs the MXFP6 tilescale forward with an MXFP4 backward and M / 256 even and at least 4); it has no effect with `w_2=None` under the A6W6 recipe, a pending activation of `linear_act_fp6` included: that form does not read it, and already packs `[o | act]` in one launch whenever the plan has the pair layouts and the shape fits (two launches otherwise); under the A6W4 recipe it only chooses one launch or one per leg, with the same bytes; `triton_colsum=True` as for `mlp_fp6`. `w_2=None` is the unsplit form (`w_o` is the whole `[H, Ko + F]` weight, one GEMM over Ko + F): under the A6W6 recipe an opt-in joined form (`[o | act]` packed as one operand, one launch when the plan has the pair layouts and the shape fits, tilescale layouts and 256-multiples required (only FLYDSL_HYBRID reads the tilescale layouts and the default config plans AITER's, which a `ValueError` refuses: pass `Float6QuantConfig(default_backend=BackendType.FLYDSL_HYBRID)`, pin no other backend and leave autotune off (`set_auto_tune`, `PRIMUS_TURBO_AUTO_TUNE`, an MXFP6 autotune request): under autotune the plan takes the tilescale layouts only where the hybrid wins its race), the output one fp32 accumulation rounded once; the weight gradient is one `[H, Ko + F]` tensor; `fuse_bgrad_accum_pattern`, `wgrad_overwrite` (the `w_2` entry `False`) and pre-quantized `w1` / `w_o` (the whole weight's planes) work as for the split form). With `Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)` it runs the A6W4 recipe, which takes only the unsplit form (M, H multiples of 256 and K, F, Ko of 1024; the weight gradients are returned, so `fuse_bgrad_accum_pattern` and `wgrad_overwrite` are refused; the saved pre-activation includes `b1` and `b1`'s gradient is not deterministic run to run); `x` may be the `PendingActivation` that `linear_act_fp6` returns (`w1`, `b1` and `w_2` are then `None`): the projection applies the activation in its input pack. Under the A6W6 recipe the `PendingActivation` carries `b1` (the producer's GEMM adds no bias; the joined pack adds it with the GELU, reading the pre-activation in place at its row stride), the call's `b1` stays `None`, and `fuse_bgrad_accum_pattern` / `wgrad_overwrite` (for `w_o`) and a pre-quantized `w_o` work as in the unsplit form |
| `linear_act_fp6` | MXFP6 (E2M3) / MXFP4 backward | — | ✅ | — | `(head, act)` of `x @ weight.T + bias` where `head` is the first `N - act_features` output columns and `act` the last ones as a `PendingActivation` (the pre-activation, `gelu_tanh` not applied) for `mlp_proj_fp6` to consume: one activation pack and ONE GEMM over all of `N`, and in backward the activation's derivative applied inside the one gradient pack of both sources, followed by one dgrad over all of `N` and one wgrad. `weight` is ONE `[N, K]` weight in both recipes (a transformer single block's QKV rows and MLP input rows held as one `linear1` parameter): bf16, or a pre-quantized weight (`MXFP6PrequantizedWeight` under A6W6, `MXFP6A6W4PrequantizedWeight` under A6W4); the gradient comes back as one `[N, K]` tensor. Both recipes: the A6W4 recipe (`Float6QuantConfig(fprop_weight_format=Format.E2M1_X2, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)`: the bias is the activation's `[act_features]`, added in the GEMM epilogue with zeros for the head's columns; M, N and `act_features` multiples of 256 and K of 1024; `fuse_bgrad_accum_pattern` and `wgrad_overwrite` are refused; the bias gradient is not deterministic run to run) and any other MXFP6 config, the A6W6 recipe (the GEMM has no bias epilogue: the head takes no bias, `bias` is `None` or the activation's `[act_features]` tensor, which rides in the `PendingActivation` for the consumer's pack; M, N, `act_features` and K multiples of 256 and tilescale layouts (only FLYDSL_HYBRID reads the tilescale layouts and the default config plans AITER's, which a `ValueError` refuses: pass `Float6QuantConfig(default_backend=BackendType.FLYDSL_HYBRID)`, pin no other backend and leave autotune off (`set_auto_tune`, `PRIMUS_TURBO_AUTO_TUNE`, an MXFP6 autotune request): under autotune the plan takes the tilescale layouts only where the hybrid wins its race); one dgrad over all of `N` rounds once where two separate dgrads round and add; `fuse_bgrad_accum_pattern="megatron"` writes the weight gradient with one GEMM into the weight's `main_grad`, and `wgrad_overwrite` is one flag for the weight then one for the bias when there is one). The head's gradient may arrive with any strides (an attention's q/k/v gradient is a column view of a wider buffer) under both recipes: the backward pack reads it in place at its row stride, and `torch.compile` copies nothing first; a gradient the pack cannot read in place is copied inside the op. `act` supports `detach`, `materialize()` and `mlp_proj_fp6`, and raises on any other op |
| `adaln_gemm_fwd`, `adaln_gemm_dgrad`, `adaln_gemm_wgrad`, `adaln_gemm_wgrad_out` | BF16 | — | ✅ | — | fwd only (kernel-level ops; the caller wires the backward). A DiT's AdaLN modulation linear at a skinny micro-batch: M ≤ 64, K a multiple of 128, N a multiple of 256, within the measured bounds (`adaln_gemm_supported`); other shapes fall back to the caller's GEMM. `adaln_gemm_wgrad_out` overwrites `out` (e.g. a bf16 `main_grad`) |
| `zero_gemm` | BF16 | — | ✅ | ✅ | Zero GEMM, `a @ b.T` on the HipKittens tile (CDNA5 on gfx1250, CDNA4 on gfx950) the Zero collective GEMMs build on; 1.25x hipBLASLt (geomean) on tensor-parallel layer GEMMs on MI455X; M a multiple of 256, K of 8, N even. See [Zero: GEMM](./features/zero.md#zero-gemm) |
| `zero_gemm_wgrad` | BF16 | — | ✅ | — | Weight gradient `a.T @ b` split over K, summed in a fixed order (bitwise reproducible); M, N multiples of 256, K of 64 |

### 2.2 Grouped GEMM (MoE experts)

Each grouped GEMM has a forward kernel and a variable-K kernel for the weight gradient.

| Op | Precision | gfx942 | gfx950 | gfx1250 | Notes |
|---|---|:-:|:-:|:-:|---|
| `grouped_gemm` | BF16 / FP16 | ✅ | ✅ | ✅ | Weights may also be a list of up to 4 tensors (segments), run in one launch, each segment with its own `main_grad`; TRITON only. See [Grouped Gemm](./examples.md#13-grouped-gemm) |
| `grouped_gemm_fp8` | FP8 tensorwise | ✅ | ✅ | ✅ | |
| | FP8 rowwise | ✅ | ✅ | ✅ | |
| | FP8 blockwise | ✅ | ✅ | ✅ | |
| | MXFP8 | — | ✅ | ✅ | gfx1250: FlyDSL for E4M3, BF16 inputs and output and weight dims multiples of 32; any other call on Triton |
| `grouped_gemm_fp4` | MXFP4 | — | ✅ | ✅ | See [MXFP4 training](./features/mxfp4.md) |
| `grouped_mlp_fp8` | FP8 tensorwise / MXFP8 | — | ✅ | ✅ | Expert MLP with SwiGLU / GeGLU fused into the grouped GEMM; gfx1250: MXFP8 only (E4M3, BF16 inputs and output, weight dims multiples of 32, intermediate width of 128) |
| `grouped_mlp_fp4` | MXFP4 | — | ✅ | — | Same, MXFP4. See [MXFP4 training](./features/mxfp4.md) |

### 2.3 Attention

| Op | Precision | gfx942 | gfx950 | gfx1250 | Notes |
|---|---|:-:|:-:|:-:|---|
| `flash_attn_func` | BF16 / FP16 | ✅ | ✅ | ✅ | GQA / MQA, causal, sliding window, attention sink; MLA head dims (q / k 192, v 128) on gfx950 and gfx1250. gfx950, AITER backend: opt-in MHA v4 bf16 forward for non-causal hd128 self-attention (`AttentionConfig.v4_bf16_fwd`), taken only with a known-good aiter `fwd_hd128_bf16.co` (aiter >= v0.1.28), else v3 |
| `flash_attn_varlen_func` | BF16 / FP16 | ✅ | ✅ | — | Packed variable-length sequences |
| `flash_attn_fp8_func` | FP8 | ✅ | ✅ | — | |
| `flash_attn_usp_func`, `flash_attn_varlen_usp_func`, `flash_attn_fp8_usp_func` | BF16 / FP8 | ✅ | ✅ | — | Context parallelism: ring + all-to-all (USP) |
| `flash_attn_agkv_func` | BF16 | — | ✅ | — | Context parallelism with all heads on every rank: K / V all-gather and gradient reduce-scatter inside the attention kernels; causal GQA, head dim 64 / 128, sbhd, one node |
| `sparse_mla_func` | BF16 | ✅ | ✅ | ✅ | DeepSeek sparse MLA |
| `flex_attention`, `flex_attention_varlen`, `flex_attention_varlen_rel_bias` | BF16 / FP16 | ✅ | ✅ | — | The `torch.nn.attention.flex_attention` interface: `score_mod` / `mask_mod` inlined into the kernels, `BlockMask` / `create_block_mask`, GQA, packed sequences, a learned relative-position bias. See [Flex attention](./flex_attention.md) |

### 2.4 MoE

| Op | Precision | gfx942 | gfx950 | gfx1250 | Notes |
|---|---|:-:|:-:|:-:|---|
| `fused_group_topk_routing_with_aux_score` | – | ✅ | ✅ | ✅ | Group top-k router with aux-loss scores |
| `tokens_per_expert_to_mask` | – | ✅ | ✅ | ✅ | Index helper, fwd only |
| `moe_permute`, `moe_unpermute` | BF16 / FP8 tensorwise | ✅ | ✅ | ✅ | |
| `moe_dispatch`, `moe_combine` | – | ✅ | ✅ | ✅ | Expert-parallel token dispatch / combine (intra- and inter-node; gfx1250 within one host) |
| `zero_ep_dispatch`, `zero_ep_combine` (+ `_post` / `_wait` / `_final`) | BF16 | — | ✅ | ✅ | ZeroEP: expert-parallel dispatch / combine on the SDMA copy engines through user-mode queues, buffers in a shared `ZeroEPPool`; rows arrive expert-contiguous (no permute); one node, one process per GPU, needs `HSA_ENABLE_SDMA=0`. See [Zero: ZeroEP](./features/zero.md#zeroep) |
| **MegaMoE**<br>`fused_mega_moe` (+ `_stage1` / `_stage2`) | BF16 | — | ✅ | ✅ | Dispatch + FC1 and FC2 + combine fused, intra-node EP. See [MegaMoE](./features/mega_moe.md) |
| **MegaMoE**<br>`fused_mega_moe_fp8_stage1` / `_stage2` | MXFP8 | — | ✅ | ✅ | Staged API only; gfx1250: hidden % 512, intermediate % 128, SiLU-SwiGLU or `swigluoai`, no expert biases. See [MegaMoE](./features/mega_moe.md) |

### 2.5 Normalization, activation, position embedding, loss

| Op | Precision | gfx942 | gfx950 | gfx1250 | Notes |
|---|---|:-:|:-:|:-:|---|
| `rmsnorm` | BF16 / FP16 / FP32 | ✅ | ✅ | ✅ | Optional zero-centered gamma |
| `rmsnorm_residual` | BF16 / FP16 / FP32 | ✅ | ✅ | ✅ | Fused residual add |
| `rmsnorm_residual_fp4` | BF16 → MXFP4 | — | ✅ | — | Fused residual add + MXFP4 quantization |
| `adaln_modulate` | BF16 | — | ✅ | — | DiT adaLN: cat of two token segments + LayerNorm + `(1 + scale)` / `shift` modulation; C % 512, sequence lengths % 128. Eager PyTorch off gfx950 |
| `gated_residual_adaln` | BF16 | — | ✅ | — | DiT gated residual `x + g * a` + adaLN, both streams of an MMDiT block in one call; optional `bias_img` / `bias_txt` (BF16 `[C]`) add an out-projection's bias to `a` in the same pass and return its gradient; C % 1536, sequence lengths % 32. Eager PyTorch off gfx950 |
| `adaln_modulate_bsh`, `adaln_modulate_bsh_alias`, `ln_gated_residual_bsh` | BF16 activations / FP32 modulation | — | ✅ | — | Wan DiT LayerNorm family on `[B, S, H]`, H ≤ 8192: adaLN modulation (optionally aliasing the input for the residual path) and gated residual + affine LayerNorm (bias optional), each with a single-pass backward; forwards are plain torch ops for Inductor |
| `ln_modulate` | BF16 / FP16 / FP32 | ✅ | ✅ | — | LayerNorm + `(1 + scale)` / `shift` modulation of one `[S, B, H]` tensor (Megatron layout) with `[B, H]` modulation vectors; scale and shift read in place from a modulation GEMM chunk, single-pass backward, `ln_modulate_backward2` for a two-term gradient. Triton on every arch; rows wider than 8192 take the eager formula |
| `adaln_modulate_bsh_rows_alias`, `adaln_modulate_bsh_rows_split` | BF16 activations / FP32 modulation | — | ✅ | — | `adaln_modulate_bsh_alias` with a row-chunked backward (`primus_turbo::adaln_ln_bwd_bsh_rows`: a program owns a chunk of consecutive rows of one batch element, dx, dscale and dshift in one pass); the residual alias is returned with the output, optionally as two row ranges (`res_rows`), and `adaln_modulate_bsh_rows_split` returns the modulated stream twice for two consumers, so their gradients and the residual's are added in registers. `[B, S, H]`, H ≤ 8192, forward plain torch ops for Inductor |
| `gated_bias_residual` | BF16 | — | ✅ | — | `resid + gate * (y + bias)` for the end of a DiT block's MLP or projection on `[B, S, H]`, `y` the bias-free GEMM output; optional `split` returns the text and image parts as two tensors, with the residual as two parts. The backward is one Triton pass (gradients of `y`, `gate` and `bias`); the forward is plain torch ops for Inductor |
| `swiglu_with_probs`, `geglu_with_probs` | BF16 / FP16 | ✅ | ✅ | ✅ | GLU scaled by routing probability, optional row mask and clamp |
| `linear_gelu` | BF16 | — | ✅ | — | Linear + bias + tanh GELU, optionally written after a prefix; bias gradient fused into the GELU backward. Unfused GELU off gfx950 and for untiled shapes |
| `gelu_tanh_backward_bias` | BF16 | — | ✅ | — | tanh-GELU backward and the bias gradient of the preceding linear in one pass (`linear_gelu`'s backward kernel, for a separate linear) |
| `ffn_down_gated_residual` | BF16 | — | ✅ | — | `resid + gate * (a @ W^T + b)` for a DiT block's FFN down-projection and gated residual; the backward needs no FFN-down output |
| `fused_qkv_rope` | BF16 | ✅ | ✅ | — | RoPE on packed QKV |
| `fused_qkv_rmsnorm_rope` | BF16 | ✅ | ✅ | ✅ | QK RMSNorm + RoPE on packed QKV; optional weights (weightless norm), optional RoPE (NoPE layers) and an optional gate block (`attention_output_gate`) on the Triton backend |
| `qk_rmsnorm_rope_across_heads` | BF16 | — | ✅ | — | QK RMSNorm over all heads + interleaved RoPE on packed QKV (Wan DiT self-attention); q / k / v of N channels each (`qkv` `[T, 3N]`), N up to 16384 and a multiple of the RoPE head dim (even, from the freqs); v returned as a view; torch.compile traceable |
| `linear_qk_norm_rope` | BF16 | — | ✅ | — | The QKV projection (the stock GEMM, bias in its epilogue, as its own op: `LINEAR_QK_NORM_ROPE_KEPT_OPS` for activation-checkpoint keep lists) and `qk_rmsnorm_rope_across_heads` as one op that owns the projection and its bias; the bias gradient comes from the norm backward's fused column sums; plain tensors only; torch.compile traceable |
| `dit_qk_norm_rope` | BF16 / FP16 / FP32 | — | ✅ | — | DiT q / k RMSNorm + RoPE from the QKV GEMM output (`sbhd` / `bshd`, one or two streams, interleaved or half-split RoPE, the QKV bias added in the op and its gradient fused; `v_out="none"` returns v as a strided view of the QKV output instead of a copy, over both streams when they come in one buffer with `txt_seq_len`; `return_rstd=True` also returns the per-row inverse RMS of q and k) |
| `cross_entropy` | BF16 / FP32 | ✅ | ✅ | ✅ | Label smoothing, ignore index, in-place logits. See [Cross Entropy](./cross_entropy.md) |

### 2.6 Quantization and low-precision training support

These are fwd-only utilities; the `_with_trans` variants also emit the transposed copy backward needs.

| Op | Precision | gfx942 | gfx950 | gfx1250 | Notes |
|---|---|:-:|:-:|:-:|---|
| `quantize_fp8`, `dequantize_fp8` | FP8 tensorwise / rowwise / blockwise | ✅ | ✅ | ✅ | |
| | MXFP8 | — | ✅ | ✅ | |
| `quantize_fp8_with_trans` | FP8 blockwise | ✅ | ✅ | ✅ | |
| | MXFP8 | — | ✅ | ✅ | |
| `grouped_quantize_fp8` / `_with_trans`, `grouped_dequantize_fp8` | MXFP8 | — | ✅ | ✅ | Per-expert; on gfx1250 `_with_trans` fuses the MoE gather. See [MoE gather quantization](./moe_gather_quantization.md) |
| `quantize_fp4`, `quantize_fp4_with_trans`, `dequantize_fp4` | MXFP4 | — | ✅ | ✅ | |
| `quantize_mxfp6_row` / `_col` / `_dual`, `quantize_mxfp6_fused_dual` (kernel level, `primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl`) | MXFP6 (E2M3) | — | ✅ | — | Pack into `gemm_fp6_impl`'s operand layouts (AITER's blob, tilescale); `gemm_fp6` calls them itself. The dual and fused packers read a row-strided 2D view in place (unit column stride, row stride a multiple of 8 elements and below 2**24, 16-byte base) and copy any other view; the joined packers below refuse a view they cannot read, with a named error, instead of copying. Not in `turbo.ops` |
| `quantize_mxfp6_qk_norm_rope_bwd` (kernel level, same module) | MXFP6 (E2M3) | — | ✅ | — | Packer prologue: the q / k RMSNorm + RoPE backward (interleaved or half-split RoPE, head_dim 128 or 64) of d(mixed_qkv), then the dual pack; also returns the norm weights' fp32 partials and the QKV bias gradient. Takes the norm's per-row inverse RMS from `dit_qk_norm_rope(..., return_rstd=True)`; `x` must be the norm's input including the QKV bias (`qkv + bias`: the op adds the bias inside, so its rstd belongs to that sum). Not in `turbo.ops` |
| `quantize_mxfp6_gate_mul` (kernel level, same module) | MXFP6 (E2M3) | — | ✅ | — | Packer prologue: the dual pack of `x * gate[row]` for a `[B, N]` gate (sbhd or bshd rows, optional column sums), the product never reaches HBM. Not in `turbo.ops` |
| `quantize_mxfp6_pair_dual` (kernel level, same module) | MXFP6 (E2M3) / MXFP4 columns | — | ✅ | — | One FlyDSL launch that dual-packs two activations of one block's rows: `x [M, W0]` as it is and `gelu_tanh(y [M, W1] + bias)`. Row packs are MXFP6 `ts_a`, column packs MXFP4 `fp4_b`; M and both widths multiples of 256, M / 256 even and at least 4, bf16, outputs below 2**31 bytes. `joined=True` packs the one operand `[x, gelu_tanh(y + bias)]` (`[M, W0 + W1]`, the first leg's columns first) from the same launch and returns its four blobs: the row pack contracts `W0 + W1`, the K of one forward GEMM over both legs. `mlp_proj_fp6(..., merged_act_pack=True)` calls it. Not in `turbo.ops` |
| `quantize_mxfp6_joined_dual` (kernel level, same module) | MXFP6 (E2M3) / MXFP4 columns | — | ✅ | — | The dual pack of the joined operand of `x0` and `prologue1(x1, aux1, bias1)` (columns joined), written by two launches into one set of blobs, so no concatenated activation and no per-leg pack exist. The first leg takes the identity prologue, the second any `MXFP6Prologue` (`BIAS_GELU` forward, `BIAS_GELU_BACKWARD` backward) and may return its column-sum partials; tilescale layouts only; the row count and both widths multiples of 256. Not in `turbo.ops` |
| `mxfp6_wgrad_into_` (kernel level, `primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl`) | MXFP6 (E2M3) / MXFP4 backward | — | ✅ | — | A weight gradient from its two packs contracting M, stored (beta = 0, reported to `core.grad_ownership`) or added into one caller-owned `main_grad`; one mutated buffer per op, so views of one flat gradient buffer are not cloned under `torch.compile`. `gemm_fp6`, `mlp_fp6`, `mlp_proj_fp6` and `linear_act_fp6` (A6W6) call it for `fuse_bgrad_accum_pattern="megatron"` |
| `MXFP6PrequantizedWeight`, `MXFP6ShardPacker`, `MXFP6UnitShardPacker`, `mxfp6_prequant_payloads` (`primus_turbo.pytorch.ops.mxfp6_prequant`) | MXFP6 (E2M3) / MXFP4 backward | — | ✅ | — | Pack a weight shard before an FSDP2 all-gather and gather the packs instead of the bf16 weight: the gathered packs are the full weight's packs bit for bit, and `gemm_fp6`, `mlp_fp6` and `mlp_proj_fp6` read them where they take the weight. Needs FLYDSL_HYBRID (tilescale layout) and the MXFP4 backward; `mxfp6_prequant_unsupported` says whether a shape can be gathered this way |
| `MXFP6RangePacker`, `MXFP6PrequantizedWeight.from_planes` (`primus_turbo.pytorch.ops.mxfp6_prequant`; `quantize_mxfp6_dual_out_impl` and `mxfp6_dgrad_relayout_impl` are the ops behind them) | MXFP6 (E2M3) / MXFP4 backward | — | ✅ | — | Range-closed planes: a rank packs its own 256-multiple rows of an fp32 master shard straight into its slice of the plane buffers, and the gathered buffers are the weight's planes (one range without a copy, several through one re-layout launch for the dgrad operand). Same requirements as the shard packer above |
| `A6W4ShardPacker`, `MXFP6A6W4PrequantizedWeight.gather`, `A6W4CopyOut`, `install_a6w4_copy_out` (FSDP2 pre-quantized gather, `primus_turbo.pytorch.ops.mxfp6_prequant`) | MXFP6 (E2M3) activation / MXFP4 weight (A6W4) | — | ✅ | — | FSDP2 all-gathers each rank's packed shard (forward planes and K-major dgrad slabs) instead of the bf16 weight, and `MXFP6A6W4PrequantizedWeight.gather` reads the gathered packs in place for `gemm_fp6`, `mlp_fp6`, `mlp_proj_fp6` (also as the consumer of a pending activation) and `linear_act_fp6` (its one weight) with the A6W4 recipe (every weight of a fused op must be pre-quantized; the op packs no weight and returns the bytes it returns for the bf16 weights). `A6W4ShardPacker(..., one_pass_copy_out=True)` makes uint8 payloads (shards of whole 32-row MX blocks, so every Flux A6W4 weight splits over 32 ranks) that `A6W4CopyOut`, a one-pass Triton all-gather output function, copies out; `install_a6w4_copy_out(model, is_a6w4_shard)` installs it after `fully_shard` on the param groups that hold such weights. The first gather of each layout is compared with torch's default function, and a layout that differs goes back to it with a warning. Needs a torch whose FSDP2 takes an all-gather output function (`a6w4_copy_out_route()` says which route, or `"none"`); the default payloads are bf16 views (shards of 64 rows) and need nothing installed; `A6W4ShardPacker(..., flat_payloads=True)` makes flat bf16 payloads for a rank-major gather (a torch without `AllGatherInput`; `MXFP6A6W4PrequantizedWeight.gather(..., col_layout="rank_major")` regroups the slabs), which take shards of whole 32-row blocks and torch's default copy-out |
| `FP8H16ShardPacker`, `FP8H16PrequantizedWeight.gather`, `fp8_weight_amax` (FSDP2 pre-quantized gather, `primus_turbo.pytorch.ops.fp8_prequant`) | FP8 (E4M3, tensorwise) forward / MXFP4 backward | — | ✅ | — | FSDP2 all-gathers each rank's packed shard (the FP8 rows and the K-major MXFP4 column slabs on the 16-point Hadamard, uint8) instead of the bf16 weight, and `FP8H16PrequantizedWeight.gather` reads the gathered packs in place for `gemm_fp8` with `Float8QuantConfig(strategy=DELAYED, dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)`; the weight carries its own scale, so the GEMM's `ForwardDelayedScalingState` is made with `operands=("input",)`. The scale of the weight is the current global amax of the bf16 weight: `fp8_weight_amax(shards, group)` (one fused norm and one all-reduce for all weights, after the optimizer step and before the forward, never inside a pre-all-gather hook) gives `amax[i:i + 1]` to `FP8H16ShardPacker(n, k, world, dtype, device)(shard, amax)`, which returns the FP8 rows, the two column payloads and the 0-d `scale_inv`; FSDP2 calls `fsdp_post_all_gather(out=...)` on every gather after the first, so the step's scale is written with `weight.refill(scale_inv)`, in place. gfx950; a torch whose FSDP2 has the `AllGatherInput(dim=1)` records (`torch.distributed.fsdp.experimental`: the K-major column slabs are gathered along dim 1), or, on a torch without them, `col_layout="rank_major"` on the packer and on `FP8H16PrequantizedWeight.gather` (flat bf16 payloads; the weight regroups the stacked slabs with `fp8_h16_col_regroup` where the data gradient reads them, the same bytes); N and K multiples of 256 and shards of whole 32-row MX blocks (a weight with N a multiple of 1024 splits over 32 ranks; `fp8_h16_shard_unsupported` says whether a shape can be gathered this way). A weight that changes payloads in training needs `primus_turbo.pytorch.dist.reset_fsdp2_gather_layout` at the switch, and the weight gradient is a dense bf16 `[N, K]` (no `main_grad`). Dense `gemm_fp8` only. torch.compile traceable. See [MXFP4 training](./features/mxfp4.md#fp8-forward-weight-pre-quantized-for-an-fsdp2-all-gather) |
| `linear_wgrad_into_` (kernel level, `primus_turbo.pytorch.kernels.gemm.linear_wgrad_impl`) | BF16 / FP16 / FP32 | ✅ | ✅ | — | `grad^T @ x` (the GEMM call autograd makes for `nn.Linear`) stored (beta = 0, reported to `core.grad_ownership`) or added into one caller-owned `main_grad`; one mutated buffer per op. `linear_main_grad` calls it |
| `grouped_quantize_fp4` / `_with_trans`, `grouped_dequantize_fp4` | MXFP4 | — | ✅ | ✅ | Fuses MoE gather. See [MoE gather quantization](./moe_gather_quantization.md) |
| `weight_deosc_update`, `weight_deosc_close` | MXFP4 | ✅ | ✅ | — | Suppresses low-precision weight oscillation during training. See [MXFP4 training](./features/mxfp4.md#weight-de-oscillation) |
| `weight_deosc_qdq` | MXFP4 | — | ✅ | — | Fused MXFP4 QDQ + tracking |

### 2.7 Communication and overlap

| API | gfx942 | gfx950 | gfx1250 | Notes |
|---|:-:|:-:|:-:|---|
| `turbo.ops.fused_all_gather_matmul`, `turbo.ops.fused_all_gather_scaled_matmul`, `turbo.ops.fused_matmul_reduce_scatter` | ✅ | ✅ | — | Async tensor parallelism; fwd only, the training integration supplies the backward |
| Fused collective GEMM kernels (`primus_turbo.flydsl.fused_collective_gemm`: GemmA2A, A2AGemm, AgGemm, GemmRS) | — | ✅ | — | BF16 GEMM + all-to-all / all-gather / reduce-scatter in one launch, one node; kernel-level entry points. See [Fused collective GEMM](./features/fused_collective_gemm.md) |
| `primus_turbo.pytorch.ops.attention.ulysses_mega_attn.ulysses_mega_attn` | — | ✅ | — | Ulysses context parallelism: q / k / v all-to-all + causal attention + output all-to-all in one kernel, forward and backward; BF16, batch 1, one node; GQA (head dim 128) and MLA (q / k 192, v 128) |
| `primus_turbo.pytorch.dist.FP8AllToAll` | ✅ | ✅ | — | All-to-all on FP8 payloads, with backward |
| `turbo.ops.zero_all_gather`, `zero_reduce_scatter`, `zero_all_reduce`, `zero_all_to_all` (+ `zero_symmetric_empty`) | — | — | ✅ | Zero collectives: the data moves on the SDMA copy engines only, so overlapped with a GEMM they leave it the CUs (all-reduce 256 MiB: GEMM +7% vs +37% with RCCL); reduce in fp32 on CUs, bitwise reproducible; CUDA-graph capturable; one node, needs `HSA_ENABLE_SDMA=0`. See [Zero: collectives](./features/zero.md#zero-collectives) |
| `turbo.ops.zero_ag_gemm`, `zero_gemm_rs`, `zero_a2a_gemm`, `zero_gemm_a2a` (+ `zero_ag_gemm_group`, `zero_gemm_rs_group`) | — | ✅ | ✅ | Zero collective GEMMs: the collective on the SDMA engines (posted by the GPU) overlapped with the Zero GEMM in one op, synchronized per row chunk; vs RCCL then hipBLASLt on MI455X: AG+GEMM 1.37x, GEMM+RS 1.33x, A2A+GEMM 1.68x, GEMM+A2A 1.79x (geomean); BF16, one node, needs `HSA_ENABLE_SDMA=0`; on gfx950 the layer's weight gradient can run inside the op (`wgrad=`). See [Zero: collective GEMMs](./features/zero.md#zero-collective-gemms) |
| `primus_turbo.pytorch.dist.reset_fsdp2_gather_layout`, `FSDP2GatherLayoutError` | — | ✅ | — | Clears FSDP2's per-parameter all-gather state of weights whose `fsdp_pre_all_gather` payload layout changes during training (the all-gather outputs, the unsharded parameter, and the extension state, rebuilt by torch's own `FSDPParam._init_extensions`; on torch 2.16 also the group's decision which gradients skip autograd's upcast), so the next all-gather builds it from the new payloads. Call it at a step boundary, after the synchronised backward and the optimizer step, on every rank: the parameters must be idle and sharded (`reshard=True` shards them), an integer `reshard_after_forward` is not supported, and it refuses (before changing anything) unreduced unsharded gradients of a no-sync microbatch and a torch whose FSDP2 internals it does not know, including one with `FSDPModule.set_all_gather_layout`. The unsharded parameter object is rebuilt: attributes attached to it (e.g. `main_grad`) are dropped, and a `torch.compile` region recompiles once if its class or dtype changes. Python only, no kernel, so nothing in it depends on the GPU architecture |
| `primus_turbo.pytorch.deep_ep.Buffer` | ✅ | ✅ | ✅ | Intra-node EP buffers, and inter-node on gfx942 / gfx950 (needs rocSHMEM); gfx1250 covers one host. See [DeepEP](./features/deep_ep.md) |

### 2.8 Optimizer

| Op | Precision | gfx942 | gfx950 | gfx1250 | Notes |
|---|---|:-:|:-:|:-:|---|
| `flat_adamw_` | FP32 master and moments, BF16 gradient / copy | — | ✅ | — | Fused AdamW step over a flat shard: updates the master and both moments in place and writes the BF16 rounding of the updated master to a second buffer (an all-gather input) in the same pass, 28 bytes per element. Bitwise equal to `torch._fused_adamw_` on the FP32 gradient followed by `.to(torch.bfloat16)`; `step`, `grad_scale` (the gradient is divided by it) and `found_inf` (1 skips the call: nothing is written, the BF16 copy included) are device scalars. Eager, no autograd |

## 3. Supported modules (PyTorch)

`primus_turbo.pytorch.modules`:

| Module | Wraps |
|---|---|
| `Linear` | `gemm` |
| `Float8Linear` | `gemm_fp8` (tensorwise / rowwise / blockwise / MXFP8) |
| `GroupedLinear` | `grouped_gemm` |
| `TurboAttention` | `flash_attn_func` and the USP variants |
| `RMSNorm` | `rmsnorm` |
| `DeepEPTokenDispatcher` (in `modules.moe`) | `moe_dispatch` / `moe_combine` with permute |
| `ZeroEPTokenDispatcher` (in `modules.moe`) | `zero_ep_dispatch` / `zero_ep_combine` (gfx1250, gfx950; expert-parallel only, BF16) |

## 4. Supported operators (JAX)

JAX support is under active development. `primus_turbo.jax.lax`:

| Op | Fwd / Bwd |
|---|---|
| `grouped_gemm` | ✅ / ✅ |
| `compute_group_offs` | ✅ / – (index helper) |
| `grouped_gemm_fp8` | ✅ / ✅ |
| `rmsnorm` | ✅ / ✅ |
| `quantize_fp8`, `dequantize_fp8` | ✅ / – |
| `moe.moe_dispatch`, `moe.moe_combine` (DeepEP intra- and inter-node) | ✅ / ✅ |
| `moe.moe_dispatch_fp8` (FP8 E4M3 tokens with 1x128-block scales, bf16 gradient; hidden % 128) | ✅ / ✅ |
| `moe.permute`, `moe.unpermute` (routing weights applied in the permute) | ✅ / ✅ |
| `moe.permute_preprocess` | ✅ / – (index helper) |

## 5. Appendix: backends per operator

An operator may register several backends. Pick one in code, with `PRIMUS_TURBO_*_BACKEND`, or with
AutoTune — see [Backend and AutoTune](./examples.md#5-backend-and-autotune). Backends are listed in
registration order, with the arch / format limits from each backend's `can_handle`.

| Op | Backends |
|---|---|
| `gemm` | HIPBLASLT, TRITON |
| `gemm_fp8` | TURBO (MXFP8, gfx950), HIPBLASLT (tensorwise; MXFP8 on gfx950 only), CK (tensorwise / rowwise / blockwise; not gfx1250), TRITON (tensorwise / rowwise / blockwise), FLYDSL (tensorwise / MXFP8 on gfx950; MXFP8 on gfx1250) |
| `gemm_fp4` | AITER (gfx950, NT layout), HIPBLASLT (not gfx942), FLYDSL (gfx950) |
| `gemm_fp6` | FLYDSL (default, native kernel; gfx950), FLYDSL_HYBRID (opt-in: FlyDSL kernels with a generated asm hot loop, used and auto-tuned only where a pin, `Float6QuantConfig.default_backend` or an MXFP6 autotune request (`fp6:autotune`) names it; `PRIMUS_TURBO_AUTO_TUNE=1` alone does not; gfx950), AITER (gfx950); the A6W4 recipe runs FlyDSL kernels only |
| `mlp_fp6` | The `gemm_fp6` GEMMs (backend as for `gemm_fp6`); the bias + GELU packer is a C++ extension kernel (gfx950); the A6W4 recipe runs FlyDSL kernels only |
| `mlp_proj_fp6` | The `gemm_fp6` GEMMs (backend as for `gemm_fp6`); the bias + GELU packer is a C++ extension kernel (gfx950), and with `merged_act_pack` the FlyDSL `quantize_mxfp6_pair_dual` packs `o` and the activation (gfx950); the A6W4 recipe runs FlyDSL kernels only |
| `linear_act_fp6` | A6W4: FlyDSL kernels only (the packers, GEMM and the two-source dGELU gradient pack; gfx950). A6W6: the `gemm_fp6` GEMMs and the C++ extension packers (the joined dual packer for the two-source gradient pack; gfx950) |
| `mlp_fp4` | FLYDSL (fused GLU + MXFP4 quantization, forward and backward; required, gfx950), HIPBLASLT (remaining GEMMs, default) |
| `grouped_gemm` | CK (not gfx1250), HIPBLASLT, TRITON, FLYDSL (gfx950, gfx1250); weights in segments: TRITON |
| `grouped_gemm_fp8` | CK (tensorwise / rowwise; not gfx1250), HIPBLASLT (tensorwise), TRITON (all formats; MXFP8 not on gfx942), FLYDSL (tensorwise / MXFP8 on gfx950; MXFP8 on gfx1250) |
| `grouped_gemm_fp4` | FLYDSL (gfx950), TRITON (not gfx942) |
| `grouped_mlp_fp8` | FLYDSL (gfx950; MXFP8 on gfx1250), TRITON |
| `grouped_mlp_fp4` | FLYDSL (gfx950) |
| `flash_attn_func` | FLYDSL (gfx950: causal, head dim 64/128, sbhd, and DeepSeek-V3 MLA 192/128 (causal BF16, seqlen a multiple of 256, no window or deterministic mode); gfx1250: head dim 64/128 GQA (full, causal, or causal with a sliding window `window_size=(left, 0)`) and DeepSeek-V3 MLA 192/128, the MLA backward keeping its dS scratch within `PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB` MiB (default 5120) unless one head's needs more, or on HipKittens kernels with `PRIMUS_TURBO_MLA_BWD_IMPL=hk` where seqlen_q % 384 is 0 or 256), AITER (general fallback; default on gfx942), HIPKITTENS (gfx950, causal, sbhd), GLUON (gfx950; backward for head dim 128, and for QK 192 / V 128 with as many query heads as KV heads, self-attention with seqlen a multiple of 256, default scale, no deterministic mode; fwd only otherwise; for QK 192 / V 128 BF16 the forward runs FlyDSL's MLA kernel where it applies, else AITER's, with the Gluon backward), TRITON (gfx1250) |
| `flash_attn_varlen_func` | FLYDSL (gfx950), AITER |
| `flash_attn_fp8_func` | TRITON |
| `sparse_mla_func` | FLYDSL (gfx950, gfx1250), TRITON |
| `flex_attention*` | TRITON (default), FLYDSL (`kernel_options={"BACKEND": "FLYDSL"}` or `PRIMUS_TURBO_FLEX_ATTENTION_BACKEND`) |
| `moe_permute`, `moe_unpermute` | TRITON, TURBO |
| `moe_dispatch`, `moe_combine` | TURBO, DEEP_EP |
| `zero_ep_dispatch`, `zero_ep_combine` | TURBO (HIP, gfx1250, gfx950) |
| `zero_ag_gemm`, `zero_gemm_rs`, `zero_a2a_gemm`, `zero_gemm_a2a` | TURBO (HIP GEMM, gfx1250, gfx950); FLYDSL GEMM over the same protocol (`fused_collective_gemm.gfx1250.zero_collective_gemm`, gfx1250) |
| MegaMoE (`fused_mega_moe*`) | FLYDSL |
| `rmsnorm*`, `swiglu_with_probs`, `geglu_with_probs`, `cross_entropy`, router | TRITON (`rmsnorm_residual_fp4`: FLYDSL) |
| `fused_qkv_rope` | FLYDSL |
| `fused_qkv_rmsnorm_rope` | FLYDSL (gfx942 / gfx950: weighted norms with RoPE, no gate, head dim 64 / 128, its row tiling), TRITON (every other input) |
| `dit_qk_norm_rope` | TRITON (forward; backward off gfx950 and outside the FlyDSL envelope), FLYDSL (backward, gfx950: BF16, D 128, interleaved RoPE) |
| `qk_rmsnorm_rope_across_heads` | TRITON |
| `linear_qk_norm_rope` | TRITON |
| `linear_gelu` | FLYDSL GELU (gfx950, tiled shapes; unfused otherwise), TRITON GELU backward |
| `gelu_tanh_backward_bias` | TRITON |
| `ffn_down_gated_residual` | TRITON (elementwise and reduction kernels; the GEMMs are torch matmuls) |
| `adaln_modulate`, `gated_residual_adaln` | FLYDSL (gfx950), eager PyTorch otherwise |
| `adaln_modulate_bsh*`, `ln_gated_residual_bsh` | TRITON (backward) |
| `ln_modulate` | TRITON |
| `adaln_modulate_bsh_rows_*` | TRITON (backward) |
| `gated_bias_residual` | TRITON (backward) |
| Quantization | TURBO (HIP), TRITON (blockwise), FLYDSL (MXFP8 / MXFP4) |
