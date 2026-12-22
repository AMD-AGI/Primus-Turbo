# Changelog

Changes in each Primus-Turbo release, newest first; what has merged since the last release is under
"Unreleased". The headline features of every release are in
[docs/history.md](./docs/history.md); each release's GitHub page lists every merged pull request.

## Unreleased (main)

[changes since v0.8.0](https://github.com/AMD-AGI/Primus-Turbo/compare/v0.8.0...main)

### New features

- BF16 MegaMoE on MI455X: in-kernel expert balance. `fused_mega_moe(..., balance=BalanceConfig(...))`
  lends the busiest ranks' hot experts to weight slots on other ranks inside the Mega MoE launch: a
  device planner runs once per weight generation, the lent weights are pushed once per step, and the
  borrowers' fp32 weight gradients go back to the owners on the device (`gather=True` on the last
  micro-batch, or `gather_balance_grads()`). A plan is kept only if it lowers the busiest rank by at
  least 10% of the mean load (`min_gain_permille`). The staged BF16 ops take `w1` / `w2` as up to four
  weight segments, and the Mega variable-K wgrad writes fp32 (overwrite or accumulate).
- BF16 Mega MoE on MI455X: a post-norm stage2 for Muse Spark's latent MoE.
  `fused_mega_moe_stage2(..., post_norm_weight=, post_norm_eps=)` applies the routing weight after a
  per-expert RMSNorm of each routed row instead of inside the activation, where the norm would
  cancel it. The combine normalizes each row as it reads it, in one launch with the L2 GEMM; on a
  balanced pool the backward's dy dispatch, norm backward and NN dgrad are one launch.
  `wgrad_accum_fp32=True` adds dW1 / dW2 into an fp32 `main_grad` ([#819](https://github.com/AMD-AGI/Primus-Turbo/pull/819)).
- FlyDSL backward kernels on MI455X for Muse Spark: the centered RMSNorm and gated-residual regions
  (weight gradients added into `main_grad`) and the routed experts' SwiGLU ([#896](https://github.com/AMD-AGI/Primus-Turbo/pull/896)).
- FlyDSL attention on MI455X: head dim 96, full attention at any sequence length (causal keeps the
  64 / 32 multiples), and varlen full attention over packed segments of any lengths in one launch
  (`flash_attn_flydsl_gfx1250_varlen_forward_impl` / `_backward_impl` in
  `primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx1250_mha_impl`), for vision towers
  ([#919](https://github.com/AMD-AGI/Primus-Turbo/pull/919)).
- ZeroEP with DeepEP-style buffers: one staging pool per process and expert-parallel group
  (`ZeroEPPool`), shared by every MoE layer, instead of worst-case receive regions per layer; the wait
  copies the rows into a tensor of exactly the rows received, and the staging buffer is free again
  after it. At T8192, H7168, EP4 the communication buffers are 4.4 GiB in total however many layers
  (8.0 GiB more per layer before), and any number of dispatches may be in flight (pipeline
  micro-batches). An overflowed dispatch is dropped on every rank and found by
  `zero_ep_overflow_check()`; `zero_ep_grow_capacity()` grows the pools. ZeroEP also runs on MI355X
  (gfx950), and its SDMA queue / packet / sync code is in `csrc/kernels/zero/common`. Breaking:
  `ZeroEPDispatcher` is removed (`zero_ep_dispatch` / `zero_ep_combine` take a `ZeroEPPool`), and
  `ZeroEPTokenDispatcher` takes `capacity_factor` (default 1.5) with `overflow_check_interval` 0 by
  default. See [Zero](./docs/features/zero.md#zeroep).
- Zero collectives on gfx1250: `zero_all_gather`, `zero_reduce_scatter`, `zero_all_reduce` and
  `zero_all_to_all` (even splits) in `primus_turbo.pytorch.ops`, whose data only the SDMA copy engines
  move, so a collective overlapped with a GEMM leaves it the CUs: next to a bf16 GEMM, an all-reduce of
  256 MiB slows it by 7% instead of 37% with RCCL, an all-gather of 64 MiB by 10% instead of 21%. An
  `out` from `zero_symmetric_empty` takes the one-hop path (the peers' engines write straight into it);
  the reduce runs in fp32 on CUs and is bitwise reproducible; the calls can be captured into a CUDA
  graph. Their workspace and SDMA pusher (`primus_turbo.pytorch.kernels.zero`) also build on gfx950.
  See [Zero](./docs/features/zero.md#zero-collectives).
- Zero GEMM: `zero_gemm` (bf16 `a @ b.T`) in `primus_turbo.pytorch.ops`, on the HipKittens CDNA5
  GEMM tile on gfx1250 (CDNA4 on gfx950), 1.25x hipBLASLt (geomean) on the GEMMs of tensor-parallel
  AG / RS layers on MI455X, up to 2.8 PFLOPS; the tile the Zero collective GEMMs build on. On gfx950
  also `zero_gemm_wgrad`, the weight gradient split over K and summed in a fixed order (bitwise
  reproducible). `3rdparty/hipkittens` moves to aa66af16 (`udna1` renamed `cdna5`; the gfx950
  HipKittens attention kernels build unchanged). See [Zero](./docs/features/zero.md#zero-gemm).
- Zero collective GEMMs: `zero_ag_gemm`, `zero_gemm_rs`, `zero_a2a_gemm`, `zero_gemm_a2a` and the
  `zero_ag_gemm_group` / `zero_gemm_rs_group` variants in `primus_turbo.pytorch.ops` run a collective
  and its GEMM as one op: the copies on the SDMA engines, posted by the GPU, the GEMM on the Zero GEMM
  tile, the two meeting through flags and counters per row chunk. On 4x MI455X against RCCL then
  hipBLASLt: AG+GEMM 1.37x, GEMM+RS 1.33x, A2A+GEMM 1.68x, GEMM+A2A 1.79x (geomean over tensor-parallel
  and Ulysses layers). On gfx950 the RS, A2A and RS-group ops also run the layer's weight gradient
  inside the op (`wgrad=`). The gfx1250 FlyDSL backend of the same ops and the host-issued SDMA
  AG / RS GEMMs are in `primus_turbo.flydsl.fused_collective_gemm.gfx1250`. See
  [Zero](./docs/features/zero.md#zero-collective-gemms).
- `primus_turbo.capabilities`: `has(feature, arch)` and `features(arch)` tell a caller outside
  Primus-Turbo which architecture-specific features this installation has, without importing torch
  when `arch` is given; also `python -m primus_turbo.capabilities`. The answers come from the
  gfx1250 architecture manifest `primus_turbo/arch/gfx1250.py`, which lists the gfx1250 kernel
  packages and implementation modules and which `tools/check_arch_layout.py` (pre-commit) checks
  the tree against. A test opts in to gfx1250 by a `gfx1250` name tag or `pytest.mark.gfx1250`
  instead of the list in `tests/conftest.py` ([#743](https://github.com/AMD-AGI/Primus-Turbo/pull/743)).
- `gemm` on MI455X: a FlyDSL backend (`BackendType.FLYDSL`) for the BF16 NT GEMM, the forward of a
  linear layer (`primus_turbo.flydsl.gemm.gfx1250.gemm_bf16_kernel`). N a multiple of 8, K of 64
  and at least 128, any M. On the TP4 shapes of Llama 3 8B / 70B and Qwen2.5 32B it averages 2538
  TFLOPS against hipBLASLt's 2302 (geomean of 20 shapes; slower only at 8B / 70B qkv, seq 16384).
  Auto-tune weighs it against hipBLASLt and Triton; the default stays hipBLASLt, and the backward's
  NN / TN GEMMs are not taken.
- MXFP8 MegaMoE on MI455X computes `GLUActivation.swigluoai` (Megatron's `quick_geglu`, MiniMax-M3's
  expert activation) ([#787](https://github.com/AMD-AGI/Primus-Turbo/pull/787)).
- BF16 MegaMoE on MI455X computes `GLUActivation.situ(beta, linear_beta)`, Kimi K3's expert
  activation (each half's linear factor soft-clamped to `b * tanh(x / b)`), forward and backward;
  the gfx950 and MXFP8 kernels raise `NotImplementedError` for it ([#793](https://github.com/AMD-AGI/Primus-Turbo/pull/793)).
- `grouped_gemm_fp4(..., out_dtype=torch.float32)` returns the FP32 accumulators, for a framework that
  applies the activation and the router weights before rounding to 16 bits. An FP32 output runs on the
  Triton backend; 16-bit outputs are unchanged.
- `grouped_gemm_fp4` takes operands quantized elsewhere, for example MoE weights in 1x32 blocks as
  inference engines store them: a pre-quantized operand is checked for the layout the kernels read, no
  longer for how its scales were chosen. One that is not zero-padded to a multiple of 128 along the
  contraction is refused.

### Performance

- ZeroEP on MI455X: a dispatch's wait no longer syncs the stream to size its output (the dispatch
  kernel writes the rows a rank receives to host memory once it has every rank's counts), and up to
  2048 tokens per rank the wait copies a rank's rows to itself in the wait kernel, beside the
  copy-out of the rows that have landed. Dispatch followed by the expert grouped GEMM is 1.4% faster
  (geomean over 1024-8192 tokens under uniform, skewed-router and hot-expert routing, 4x MI455X,
  EP4), the pipelined dispatch alone about 20% at 1024 / 2048 tokens; the same outputs and memory.
- MXFP8 GEMM on MI455X: the A operand is read in 16x16 blocks, like B. On the Muse Spark shapes the
  24 dense linears take 10.6% less time and the routed experts' forward / dgrad / wgrad 7.7% less
  under uniform and 10.3% less under skewed routing, with bitwise the same results
  ([#776](https://github.com/AMD-AGI/Primus-Turbo/pull/776)).
- MXFP8 GEMM on MI455X: configs for Muse Spark, and the fp32-accumulate epilogue loads the old C in
  batches: the expert wgrads into an fp32 `main_grad` are 3.1-4.7x faster ([#683](https://github.com/AMD-AGI/Primus-Turbo/pull/683)).
- MXFP8 grouped GEMM on MI455X: measured configs for the routed experts of Kimi K3.1 Pro (293 to
  1170 rows per expert), served at any expert count ([#784](https://github.com/AMD-AGI/Primus-Turbo/pull/784)).
- BF16 grouped GEMM on MI455X: persistent multicast keys for Muse Spark, forward 11-12% faster at
  512 rows per expert and 8-12% at 1024, dgrad 10-13% at 512 (64 experts, balanced routing)
  ([#775](https://github.com/AMD-AGI/Primus-Turbo/pull/775)).
- BF16 grouped GEMM on MI455X under uneven routing: the six MiniMax-M3 / M3.1 operators together
  (32 experts) are 5.6% / 6.1% / 7.2% faster at 512 / 1024 / 2048 rows per expert under lognormal
  routing and 0.3% to 0.4% on balanced routing, with bit-identical outputs ([#786](https://github.com/AMD-AGI/Primus-Turbo/pull/786)).
- BF16 grouped GEMM on MI455X: the NT / NN launches round their M tile count up to a bucket, so
  micro-batches with nearby routed row totals share one compiled kernel: 228 -> 12 launcher
  variants in 12 iterations of the Kimi K3.1 Pro recipe on 4x MI455X, 35,906 -> 38,891
  tokens/s/GPU, with bitwise the same outputs ([#793](https://github.com/AMD-AGI/Primus-Turbo/pull/793)).
- BF16 MegaMoE on MI455X: the expert weight gradients run on the shared grouped variable-K GEMM,
  on a pool-order copy of the dispatched operand: 39,967 -> 41,100 tokens/s/GPU (+2.8%) in Kimi
  K3.1 training on 4x MI455X, for one more `[pool rows, hidden]` bf16 buffer per weight gradient
  ([#793](https://github.com/AMD-AGI/Primus-Turbo/pull/793)).
- BF16 grouped GEMM on MI455X under skewed routing, DeepSeek-V3 shapes (32 experts): the overwrite
  wgrad fc2 goes from 0.842 to 0.777 ms at 2048 rows per expert under lognormal(1.7) routing, the
  wgrad fused into a bf16 `main_grad` is faster in all 24 measured cells (fc2, same routing: 0.984
  -> 0.845 ms) and the dgrads are 1.6% to 3.6% faster, with bit-identical results ([#822](https://github.com/AMD-AGI/Primus-Turbo/pull/822)).
- MXFP8 grouped GEMM on MI455X: measured configs for the routed experts of MiniMax-M3 (the six
  expert GEMMs together, 32 local experts, uniform routing: 4,396 -> 5,029 TFLOPS at 512 rows per
  expert, 5,256 -> 6,133 at 1024) and more for Kimi K3.1 Pro (+1.9% at 585 rows, +5.6% at 1170),
  with bitwise the same outputs ([#824](https://github.com/AMD-AGI/Primus-Turbo/pull/824)).
- MXFP8 grouped GEMM on MI455X: faster configs and kernel paths for the six routed-expert GEMMs of
  MiniMax-M3 (32 local experts, uniform routing), now also at 2048 rows per expert: the six GEMMs of
  one MoE layer go from 3.70M to 3.81M tokens/s/GPU at 512 rows per expert, 4.53M to 4.67M at 1024
  and 4.41M to 5.19M at 2048; every other GEMM compiles to the code it did before
  ([#870](https://github.com/AMD-AGI/Primus-Turbo/pull/870)).
- MXFP8 MegaMoE on MI455X: the expert weights are requantized once per optimizer step straight into
  the operands the op keeps, with no temporary and no copy: 1.55 -> 0.48 ms per step and layer and
  17.9 -> 16.5 GB peak memory in the MegaMoE stage ops ([#840](https://github.com/AMD-AGI/Primus-Turbo/pull/840)).
- Grouped wgrad into an fp32 `main_grad` on MI455X, both opt-in:
  `PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1` stores a step's first write instead of adding it into a
  zeroed buffer, and `PRIMUS_TURBO_WGRAD_ACCUM_MERGE=N` runs a step's micro-batches as one expert
  wgrad call. Per MoE layer and step of two micro-batches (Muse Spark, 64 experts, fc1 + fc2):
  5.06 -> 2.09 ms in MXFP8 and 6.34 -> 3.55 ms in BF16 ([#874](https://github.com/AMD-AGI/Primus-Turbo/pull/874)).
- BF16 Mega MoE on MI455X: the fp32 expert weight gradients merge micro-batches
  (`PRIMUS_TURBO_WGRAD_ACCUM_MERGE`) and store a step's first write under the gradient-buffer
  ownership, as the grouped GEMM experts do ([#895](https://github.com/AMD-AGI/Primus-Turbo/pull/895)).
- BF16 Mega MoE on MI455X, Muse Spark 4-layer proxy on 4x MI455X (EP4), bit-identical outputs and
  losses: each dispatch task's rows start on the copy unit its send offset points at instead of unit
  0 (dispatch alone -22%, step -1.3%) ([#921](https://github.com/AMD-AGI/Primus-Turbo/pull/921)); the fused dispatch + GEMM and GEMM + combine run
  their tiles in an XCD-banded order and the padded-pool wgrad merge moves only the contracted rows
  (merge -38%, step -0.5%) ([#924](https://github.com/AMD-AGI/Primus-Turbo/pull/924)); the fused dispatch GEMM gathers A with TDM gather loads and
  skips the padding rows (fused L1 forward and L2 dgrad -6%, step -0.8%) ([#928](https://github.com/AMD-AGI/Primus-Turbo/pull/928)); the dispatch
  prologue launches ahead of stage1 ([#916](https://github.com/AMD-AGI/Primus-Turbo/pull/916)) and keeps its compiled launchers ([#948](https://github.com/AMD-AGI/Primus-Turbo/pull/948)).
- DeepEP FlyDSL intranode dispatch on MI455X, bit-identical outputs: the notify kernel sends the
  per-expert counts one (rank, expert) pair per thread ([#897](https://github.com/AMD-AGI/Primus-Turbo/pull/897)); a worst-case dispatch
  (`num_worst_tokens`) copies its per-expert counts to the host behind the notify, so the permute is
  sized without waiting for the dispatch ([#898](https://github.com/AMD-AGI/Primus-Turbo/pull/898)); the layout is counted in the notify kernel (3
  launches -> 2), a dispatch on the caller's stream records no events, and the launches use keys
  built from the runtime's state: about 57% less host time per dispatch in the Muse Spark EP4 proxy
  ([#918](https://github.com/AMD-AGI/Primus-Turbo/pull/918)); dispatch and combine skip the per-call buffer re-check ([#916](https://github.com/AMD-AGI/Primus-Turbo/pull/916)).
- MoE permute and grouped GEMM host time on MI455X: `permute_preprocessing` and register-resident
  permute / unpermute kernels, and `GroupedGemmFunc` calls the implementation directly in eager
  ([#916](https://github.com/AMD-AGI/Primus-Turbo/pull/916)); the permute's default row bound is a host int (no launch per call), an expert MLP's
  grouped GEMMs share the group offsets and FlyDSL tile tables, the wgrad-merge plan comes from one
  launch, and the Triton fused QKV norm + RoPE writes v contiguous ([#936](https://github.com/AMD-AGI/Primus-Turbo/pull/936)).
- MXFP8 grouped GEMM on MI455X: tuned for the routed experts of MiniMax-M3 and Kimi K3.1 Pro. One MoE
  layer's six expert GEMMs on one MI455X: MiniMax-M3 (32 local experts, 512-2048 rows per expert)
  1,089.3 -> 1,041.6 us to 3,243.9 -> 3,117.8 us, Kimi K3.1 Pro (224 local experts, 293-1170 rows)
  3,764.9 -> 3,736.1 us to 9,692.4 -> 8,710.4 us, bitwise the same outputs. The Kimi K3.1 Pro entries
  compile with LLVM's XNACK codegen off and assume a process without XNACK ([#945](https://github.com/AMD-AGI/Primus-Turbo/pull/945)).
- Grouped wgrad first write on MI455X also into a bf16 `main_grad`
  (`PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1` under a gradient-buffer ownership consumer), and for the
  MXFP8 MegaMoE expert wgrad: MiniMax-M3.1-Flash 1-GPU proxy, MXFP8, 134,998 -> 135,809
  tokens/s/GPU (+0.6%), same losses ([#948](https://github.com/AMD-AGI/Primus-Turbo/pull/948)).

### Bug fixes

- A build for gfx1250 together with gfx942 / gfx950 keeps the TURBO backend (the MFMA GEMM
  kernels) for gfx942 / gfx950, which such a build used to drop together with CK; CK stays disabled
  for the whole mixed build ([#790](https://github.com/AMD-AGI/Primus-Turbo/pull/790)).
- BF16 grouped GEMM on MI455X: the NT launcher raises on `nt_half=1` with `nt_c1=0`, which wrote
  wrong output under skewed routing; no shipped key uses that combination ([#786](https://github.com/AMD-AGI/Primus-Turbo/pull/786)).
- BF16 MegaMoE on MI455X: the dispatch + GEMM tiles wait for their gathered A loads to read their
  operands before the compiler switches the VGPR MSBs; without the wait a tile could read wrong
  rows in some runs ([#793](https://github.com/AMD-AGI/Primus-Turbo/pull/793)).
- BF16 MegaMoE on MI455X: the activation kernels address the rows of a pool past 4 GiB, where
  they read and wrote the wrong rows with no error ([#793](https://github.com/AMD-AGI/Primus-Turbo/pull/793)).
- Grouped GEMM, PyTorch hipBLASLt backend (BF16 / FP16 and tensorwise FP8): an empty group (an
  expert with no tokens) no longer shifts the weights of the groups after it. The forward and the
  input gradient of every later group used the previous group's weights; the weight gradient and
  the JAX hipBLASLt backend were not affected.
- FlyDSL 0.5 launches through cached `flyc.compile` objects (`launch_cache.run_autotuned` / `run_jit`): the
  QKV RoPE forward and backward, the pooled SwiGLU, the BF16 MegaMoE dispatch GEMM, dispatch prologue and
  combine, and the MXFP8 MegaMoE colwise quant / requant, SwiGLU backward and gate reduce. FlyDSL 0.5 traces a
  `@flyc.jit` launcher on every direct call (an autotuner's call included): on MI355X the RoPE took 9 / 18 ms
  of host time per forward / backward call, which made the MLPerf Llama 2 70B LoRA and Llama 3.1 8B recipes
  1.6-3.4x slower to train, and a BF16 / MXFP8 MegaMoE step (8 ranks, 4096 tokens) took 5.6 s / 250 ms of
  host time; now 9.8 / 9.3 ms. Outputs are bitwise unchanged ([#847](https://github.com/AMD-AGI/Primus-Turbo/pull/847)).
- BF16 MegaMoE on MI355X: with FlyDSL 0.5 the first call no longer fails with "'fly.inttoptr' op result #0
  type from a different MLIRContext than this operation": the dispatch GEMM builds its row-index pointer type
  in the trace's MLIR context, since its kernel builder is cached across traces and FlyDSL 0.5 traces every
  launch and every tuning config in a fresh context ([#847](https://github.com/AMD-AGI/Primus-Turbo/pull/847)).

### Compatibility

- The gfx1250 kernels sit in per-op `gfx1250/` directories: `primus_turbo.flydsl.attention.gfx1250.mha`
  and `.mla` (were `attention.gfx1250` and `attention.gfx1250_mla`),
  `primus_turbo.flydsl.gemm.gfx1250.gemm_mxfp8_kernel` and `.gemm_mxfp8_heuristic` (were
  `gemm.gemm_mxfp8_kernel_gfx1250` and `gemm.gemm_mxfp8_gfx1250_configs`),
  `primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel` (was
  `quantization.mxfp8_quant_gfx1250`), and the frontend module `attention_flydsl_gfx1250_mha_impl`
  (was `attention_flydsl_gfx1250_impl`). Ops, entry points, kernel names, environment variables and
  feature names are unchanged; the manifest `primus_turbo/arch/gfx1250.py` lists the current paths
  ([#825](https://github.com/AMD-AGI/Primus-Turbo/pull/825)).

## v0.8.0 — 2026/12/08

[Release](https://github.com/AMD-AGI/Primus-Turbo/releases/tag/v0.8.0) ·
[changes since v0.7.0](https://github.com/AMD-AGI/Primus-Turbo/compare/v0.7.0...v0.8.0)

### Highlights

- **Collectives fused into GEMMs and attention on MI355X (gfx950).**
  - `fused_collective_gemm`: GemmA2A, A2AGemm, AgGemm and GemmRS run their all-to-all, all-gather or
    reduce-scatter in the GEMM launch ([#669](https://github.com/AMD-AGI/Primus-Turbo/pull/669), [#671](https://github.com/AMD-AGI/Primus-Turbo/pull/671), [#673](https://github.com/AMD-AGI/Primus-Turbo/pull/673), [#674](https://github.com/AMD-AGI/Primus-Turbo/pull/674); guide [#676](https://github.com/AMD-AGI/Primus-Turbo/pull/676)).
  - The Ulysses ops run on that package: QKV / o_proj for GQA ([#677](https://github.com/AMD-AGI/Primus-Turbo/pull/677)) and MLA through the latents,
    `ulysses_mla_latent_up_proj` ([#678](https://github.com/AMD-AGI/Primus-Turbo/pull/678)).
  - `ulysses_mega_attn`: the Ulysses all-to-alls and causal attention in one kernel, forward and
    backward, GQA and MLA ([#708](https://github.com/AMD-AGI/Primus-Turbo/pull/708)).
  - `flash_attn_agkv_func`: all-gather-KV context parallelism with the exchange inside the attention
    kernels ([#696](https://github.com/AMD-AGI/Primus-Turbo/pull/696)).
- **MLA attention on MI355X (gfx950)**: `flash_attn_func` runs the DeepSeek-V3 / Kimi-K2 head dims
  (q / k 192, v 128) on FlyDSL kernels, forward and backward, with `softmax_scale` ([#707](https://github.com/AMD-AGI/Primus-Turbo/pull/707)).
- **Fused DiT block ops (gfx950)**: for FLUX, `adaln_modulate`, `gated_residual_adaln`, `linear_gelu`
  ([#649](https://github.com/AMD-AGI/Primus-Turbo/pull/649)) and `dit_qk_norm_rope` ([#652](https://github.com/AMD-AGI/Primus-Turbo/pull/652)); for Wan, `qk_rmsnorm_rope_across_heads`,
  `ffn_down_gated_residual`, the `[B, S, H]` LayerNorm family (`adaln_modulate_bsh`,
  `ln_gated_residual_bsh`) and `gelu_tanh_backward_bias` ([#745](https://github.com/AMD-AGI/Primus-Turbo/pull/745)).
- **JAX MoE training for MaxText**: hipBLASLt and FlyDSL grouped GEMM backends under `jit` /
  `shard_map` ([#638](https://github.com/AMD-AGI/Primus-Turbo/pull/638)), and DeepEP intra- and internode dispatch / combine with FP8 dispatch,
  MoE permute / unpermute and a remat-friendly dispatch handle ([#754](https://github.com/AMD-AGI/Primus-Turbo/pull/754)).
- **MXFP8 training on MI455X (gfx1250)**: `gemm_fp8`, `grouped_gemm_fp8`, `grouped_mlp_fp8` and the
  staged MXFP8 MegaMoE run on FlyDSL MXFP8 kernels, with the wgrad added straight into a bf16 or
  fp32 `main_grad` ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- **Muse Spark attention on MI455X (gfx1250)**: `flash_attn_func` runs head dim 64 and the causal
  sliding window on the FlyDSL kernels, forward and backward ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- **ZeroEP on MI455X (gfx1250)**: MoE expert-parallel dispatch and combine on the SDMA copy engines
  through user-mode queues, with autograd, split `post` / `wait` entry points and
  `ZeroEPTokenDispatcher`; a dispatch + combine round trip, forward + backward, is 1.92–3.41× faster
  than DeepEP at EP4 on 4× MI455X ([#769](https://github.com/AMD-AGI/Primus-Turbo/pull/769)).
- **Flex attention (gfx942, gfx950)**: `flex_attention`, `flex_attention_varlen` and
  `flex_attention_varlen_rel_bias` follow `torch.nn.attention.flex_attention`, with `score_mod` /
  `mask_mod` inlined into Triton or FlyDSL kernels, forward and backward ([#564](https://github.com/AMD-AGI/Primus-Turbo/pull/564);
  [guide](./docs/flex_attention.md)).

### New features

- Tensorwise `gemm_fp8` is traced by `torch.compile` ([#662](https://github.com/AMD-AGI/Primus-Turbo/pull/662)).
- `Float8QuantConfig(default_backend=...)`: an opt-in backend for the dense FP8 GEMMs of one config
  ([#663](https://github.com/AMD-AGI/Primus-Turbo/pull/663)).
- `quantize_fp8(..., scale=, amax_out=)`: the tensorwise FP8 cast with a given scale also reports its
  input's amax ([#698](https://github.com/AMD-AGI/Primus-Turbo/pull/698)).
- `fused_qkv_rmsnorm_rope` runs on gfx942 ([#642](https://github.com/AMD-AGI/Primus-Turbo/pull/642)).
- Docs: the [MXFP4 training guide](./docs/features/mxfp4.md) ([#666](https://github.com/AMD-AGI/Primus-Turbo/pull/666)) and the
  [fused collective GEMM guide](./docs/features/fused_collective_gemm.md) ([#676](https://github.com/AMD-AGI/Primus-Turbo/pull/676)).
- `fused_qkv_rmsnorm_rope` has a Triton backend that takes a gate block, weightless norms and layers
  without RoPE; `backend=None` keeps FlyDSL for every input it supports ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- The BF16 variable-K grouped GEMM on MI455X accumulates the wgrad into a bf16 `main_grad`, as it
  did into an fp32 one ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- The opt-in GLUON attention backend on gfx950 has a backward: head dim 128 ([#740](https://github.com/AMD-AGI/Primus-Turbo/pull/740)) and QK 192 /
  V 128 ([#746](https://github.com/AMD-AGI/Primus-Turbo/pull/746)), 1.40× and 1.42× faster than the AITER backward (geomean). It needs a Triton with
  per-kernel `llvm_cl_opts` (after v3.9.0); without it the backward is refused before launch.
- `set_sr_seed` / `sr_step_seed`: a seed per rank and training step for MXFP4 stochastic rounding,
  reproducible after a resume ([#750](https://github.com/AMD-AGI/Primus-Turbo/pull/750)).
- JAX DeepEP: `moe.moe_dispatch_fp8` sends FP8 tokens with 1x128-block scales and keeps a bf16
  gradient; `num_worst_tokens` sizes the receive buffers, whose rows past the received tokens are
  zeroed; the dispatch handle is checkpoint-named `deepep_dispatch`, so a remat policy that saves it
  does not run the dispatch again in the backward; `moe.permute_preprocess` / `permute` /
  `unpermute` apply the routing weights in the permute ([#754](https://github.com/AMD-AGI/Primus-Turbo/pull/754)).

### Performance

- BF16 grouped GEMM on MI455X: retuned Muse Spark keys with nearest-key matching, and keys for
  EP16 / EP32 ([#685](https://github.com/AMD-AGI/Primus-Turbo/pull/685)).
- BF16 grouped GEMM on MI455X: keys for DeepSeek-V3 at 1024 / 4096 rows per expert, MiniMax-M3.1 and
  Kimi K3.1 Pro (up to 224 experts per GPU), each key also serving the row counts near its own, and
  the tile tables built in one launch per call ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- A forward tiling for head dim 64 in the FlyDSL attention on MI455X ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- BF16 MegaMoE on MI455X at EP1: every workgroup reads its epoch from a slot of its own, 32.3 to
  13.3 ms per layer and micro-batch (forward + backward at the DeepSeek-V3 proxy's shapes, BF16 on
  both sides) ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- A2AGemm on MI355X: tile scheduling and launch defaults chosen from the shape and rank count, 5.6%
  faster at 4 ranks and 32K rows (geomean of 13 model shapes), 5.9% at 8 ranks, 4.0% at 2 ranks
  ([#770](https://github.com/AMD-AGI/Primus-Turbo/pull/770)).
- MXFP4 GEMM with prepacked scales: rows a quantizer padded past K / 32 are read a dword at a time
  ([#750](https://github.com/AMD-AGI/Primus-Turbo/pull/750)).
- AgGemm on MI355X: 128-row tiles and a fourth pusher per rank where the gather paces the launch,
  3–8% faster on Kimi-K2 at 2 / 4 / 8 ranks; DeepSeek-V3 keeps its launch ([#785](https://github.com/AMD-AGI/Primus-Turbo/pull/785)).
- GemmA2A on MI355X: the backward o_proj + dW launch runs its leftover weight-gradient tiles first,
  up to 12.6% faster per shape (geomean 2.6% at 4 ranks and 32K rows over 13 model shapes)
  ([#783](https://github.com/AMD-AGI/Primus-Turbo/pull/783)).
- Attention backward on gfx942 with bf16 atomics (`PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32=0`) for GQA with
  head dim 64 runs AITER's assembly kernel instead of CK: GPT-OSS-20B on 8× MI325X trains 4.0%
  faster, with the same loss curve ([#766](https://github.com/AMD-AGI/Primus-Turbo/pull/766)).
- Masked SwiGLU-with-probs (sync-free MoE): a persistent grid, 23–51% faster backward at
  Mixtral 8x7B's expert shapes on MI325X and MI355X; a new token count no longer compiles a new
  kernel in the masked or unmasked kernels (about 180 ms on the first call at each count before)
  ([#765](https://github.com/AMD-AGI/Primus-Turbo/pull/765)).
- DeepEP internode combine sends RDMA chunks of 32 at EP16 / EP32: 6.9 to 5.7 ms at 8192 × 4096
  tokens on MI325X EP16 ([#754](https://github.com/AMD-AGI/Primus-Turbo/pull/754)).

### Bug fixes

- Works with FlyDSL 0.5.0, which newer AITER requires ([#653](https://github.com/AMD-AGI/Primus-Turbo/pull/653)).
- The Ulysses ops rebuild their rearranged projection weights on every call: an optimizer
  can update a weight in place without changing the version the cache was keyed on ([#679](https://github.com/AMD-AGI/Primus-Turbo/pull/679)).
- The CK grouped GEMM tile no longer spills registers on gfx942, and the JAX FP8 grouped GEMM works
  under `jit` ([#638](https://github.com/AMD-AGI/Primus-Turbo/pull/638)).
- The PyTorch unit tests pass on gfx950, including MXFP4 `shuffle_weight` / `dequantize_mxfp4` on
  inputs with a padded row pitch ([#659](https://github.com/AMD-AGI/Primus-Turbo/pull/659)).
- Lookup tables read by gfx1250 FlyDSL launches are read-only, so they no longer change the launch
  cache key ([#650](https://github.com/AMD-AGI/Primus-Turbo/pull/650)).
- BF16 MegaMoE on MI455X: no stale data at the edges of a token row when the hidden size is not a
  multiple of 128 (GPT-OSS 2880), and a `ValueError` where the combine buffer would pass its 32-bit
  offsets, where such a call returned wrong results ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- MXFP8 `gemm_fp8` on MI455X no longer falls back to hipBLASLt, which has no validated MX GEMM on
  gfx1250; a call the FlyDSL kernels do not take raises `NotImplementedError` ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)).
- FP8 MoE training on MI355X with FlyDSL 0.5 and later: the fused GLU grouped GEMM and
  `fused_qkv_rmsnorm_rope` compile once, where every call traced its launcher again (GPT-OSS 20B FP8
  had dropped from about 52,000 to about 900 tokens/s/GPU) ([#751](https://github.com/AMD-AGI/Primus-Turbo/pull/751)).
- Sink attention works with AITER v0.1.30, whose Triton forward returns one more value ([#694](https://github.com/AMD-AGI/Primus-Turbo/pull/694)).
- `sparse_mla_func` on gfx950: correct results once a buffer reaches 4 GiB; a `kv` of 4 GiB or more
  falls back to Triton ([#756](https://github.com/AMD-AGI/Primus-Turbo/pull/756)).
- MXFP4: `preshuffle_mxfp4_scales` accepts the scales Turbo's quantizers pad when K is not a multiple
  of 128 (for example K = 202048), and stochastic rounding no longer draws the same bits on every
  rank ([#750](https://github.com/AMD-AGI/Primus-Turbo/pull/750)).
- The FlyDSL 8-wave GEMM K-loops (FP8, MXFP8 and BF16 dense, grouped FP8) retire their LDS reads
  before the barrier that lets the other wave group refill the buffer, instead of relying on the
  refill's latency ([#706](https://github.com/AMD-AGI/Primus-Turbo/pull/706), [#713](https://github.com/AMD-AGI/Primus-Turbo/pull/713), [#716](https://github.com/AMD-AGI/Primus-Turbo/pull/716), [#722](https://github.com/AMD-AGI/Primus-Turbo/pull/722), [#724](https://github.com/AMD-AGI/Primus-Turbo/pull/724)).
- GLUON attention forward on gfx950: no read past the tensor where the head dim does not fill the
  kernel's block (non-causal, head dim 192, 160 or 96), and correct rows on four-tile unmasked
  ranges ([#746](https://github.com/AMD-AGI/Primus-Turbo/pull/746)).
- Incremental builds: an edit to a header that only kernel sources include rebuilds their objects,
  and an unchanged tree no longer recompiles or relinks ([#748](https://github.com/AMD-AGI/Primus-Turbo/pull/748)).
- Fused MXFP4 MLP backward (`mlp_fp4`) on MI355X: the MXFP4 K-loop drains its LDS reads before it
  exits. While another memory-bound kernel ran on the GPU, a late read could overwrite the
  epilogue's row index and corrupt a 128 × 128 tile of the gradient (`grad norm: inf` or a NaN eval
  loss about once per 2,500 llama3.1-8B MLPerf steps) ([#693](https://github.com/AMD-AGI/Primus-Turbo/pull/693)).
- `grouped_gemm` with a single local expert that receives no token returns an empty output and zero
  gradients, where hipBLASLt found no algorithm for M = 0 and training aborted (Mixtral 8x7B at EP8)
  ([#764](https://github.com/AMD-AGI/Primus-Turbo/pull/764)).
- DeepEP internode: the NVL channel heads and tails are published with release and polled with
  acquire, so the combine no longer reads a slot of the previous dispatch (NaN in the first steps of
  EP16 training) ([#754](https://github.com/AMD-AGI/Primus-Turbo/pull/754)).
- JAX: the DeepEP receive buffers are fully defined for XLA (stale rows past the received tokens
  corrupted training), the MoE permute clears its overflow flag before preprocessing, and the FP8
  FlyDSL grouped GEMM zeroes only the output rows past `sum(group_lens)` ([#754](https://github.com/AMD-AGI/Primus-Turbo/pull/754)).
- JAX FlyDSL grouped GEMM from a non-editable install: the package installs the `flydsl_launch.cc`
  it compiles on first use, where the first call failed with `FileNotFoundError` ([#797](https://github.com/AMD-AGI/Primus-Turbo/pull/797)).

### Behavior changes

- MXFP4 stochastic rounding draws different bits on every rank and step, so the rounding of every
  MXFP4 run with stochastic rounding changes ([#750](https://github.com/AMD-AGI/Primus-Turbo/pull/750)).

### Compatibility

- FlyDSL: the package requires `flydsl>=0.3.4.1,!=0.4.*,<0.6` instead of `==0.3.4.1`, so installing
  it no longer downgrades the FlyDSL 0.5 that AITER v0.1.29.post1 and later need ([#653](https://github.com/AMD-AGI/Primus-Turbo/pull/653), [#751](https://github.com/AMD-AGI/Primus-Turbo/pull/751)).
  The FlyDSL attention kernels on MI455X are validated on 0.3.4.x only and fall back to another
  backend on other versions.
- AITER `v0.1.24.post1` is the version CI and the release are tested with; sink attention also
  works with AITER v0.1.30 ([#694](https://github.com/AMD-AGI/Primus-Turbo/pull/694)).
- The GLUON attention backward on gfx950 needs a Triton with per-kernel `llvm_cl_opts` (after
  v3.9.0) ([#740](https://github.com/AMD-AGI/Primus-Turbo/pull/740), [#746](https://github.com/AMD-AGI/Primus-Turbo/pull/746)).
- Recommended image `rocm/primus:v26.8`.

### Known issues

- ZeroEP runs within one node, one process per GPU, and needs `HSA_ENABLE_SDMA=0`; see
  [Supported Operators](./docs/supported_ops.md).
- JAX DeepEP internode faults with more than 32 CUs for the internode kernels ([#754](https://github.com/AMD-AGI/Primus-Turbo/pull/754)).
- DeepEP V2 on MI455X runs within one host, up to 8 ranks; see the [DeepEP card](./docs/features/deep_ep.md).
- MegaMoE runs within one host and cannot be captured in a CUDA graph; see
  [MegaMoE § Known limitations](./docs/features/mega_moe.md#known-limitations).

## v0.7.0 — 2026/11/18

[Release](https://github.com/AMD-AGI/Primus-Turbo/releases/tag/v0.7.0) ·
[changes since v0.6.0](https://github.com/AMD-AGI/Primus-Turbo/compare/v0.6.0...v0.7.0)

### Highlights

- **MoE training on MI455X (gfx1250).**
  - BF16 MegaMoE forward and backward, fused and staged ([#582](https://github.com/AMD-AGI/Primus-Turbo/pull/582)).
  - DeepEP intranode dispatch / combine: the V1 kernels ported to gfx1250 and a new V2 that writes
    every token straight into a fixed slot on its destination ([#583](https://github.com/AMD-AGI/Primus-Turbo/pull/583),
    [#648](https://github.com/AMD-AGI/Primus-Turbo/pull/648)).
  - MLA attention for DeepSeek-V3 ([#567](https://github.com/AMD-AGI/Primus-Turbo/pull/567), rewritten in
    [#647](https://github.com/AMD-AGI/Primus-Turbo/pull/647)) with its backward ([#632](https://github.com/AMD-AGI/Primus-Turbo/pull/632)),
    flash attention for head dim 128 and sparse-MLA for DeepSeek-V4 ([#580](https://github.com/AMD-AGI/Primus-Turbo/pull/580)).
  - Expert wgrads accumulated straight into Megatron's `main_grad`: MegaMoE's BF16 staged ops into a
    bf16 `main_grad` ([#632](https://github.com/AMD-AGI/Primus-Turbo/pull/632)), the BF16 grouped GEMM
    into an fp32 `main_grad` ([#647](https://github.com/AMD-AGI/Primus-Turbo/pull/647)).
- **GPT-OSS in MegaMoE**: hidden / intermediate 2880 and per-expert fc1 / fc2 biases, BF16 and MXFP8
  ([#571](https://github.com/AMD-AGI/Primus-Turbo/pull/571)).
- **Ulysses GEMM + all-to-all fusion on MI355X (gfx950)**: `ulysses_qkv_gemm_a2a` and
  `ulysses_a2a_o_gemm` ([#624](https://github.com/AMD-AGI/Primus-Turbo/pull/624)).
- **Backend choice report and strict dispatch**: `PRIMUS_TURBO_DISPATCH_REPORT=<path>` and
  `PRIMUS_TURBO_STRICT_DISPATCH=1` ([#646](https://github.com/AMD-AGI/Primus-Turbo/pull/646)).

### New features

- MXFP4 GEMM: the Llama2 LoRA adapter folded into the epilogue ([#609](https://github.com/AMD-AGI/Primus-Turbo/pull/609)).
- The Flux MLPerf kernels build on FlyDSL 0.3 ([#633](https://github.com/AMD-AGI/Primus-Turbo/pull/633)).
- One autotune engine for every FlyDSL GEMM ([#587](https://github.com/AMD-AGI/Primus-Turbo/pull/587)).
- DeepEP V2 guards against TDM operations lost while KFD evicts a queue, opt-in through
  `PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD` ([#647](https://github.com/AMD-AGI/Primus-Turbo/pull/647)).
- Docs: [`docs/env.md`](./docs/env.md) generated from `primus_turbo/common/envs.py`
  ([#645](https://github.com/AMD-AGI/Primus-Turbo/pull/645)), the
  [supported operators matrix](./docs/supported_ops.md) ([#586](https://github.com/AMD-AGI/Primus-Turbo/pull/586)),
  and feature cards for [DeepEP](./docs/features/deep_ep.md) ([#648](https://github.com/AMD-AGI/Primus-Turbo/pull/648))
  and [MegaMoE](./docs/features/mega_moe.md) ([#655](https://github.com/AMD-AGI/Primus-Turbo/pull/655)).

### Performance

- MegaMoE BF16 and MXFP8 per-layer memory sized to the rows dispatched to each rank
  ([#566](https://github.com/AMD-AGI/Primus-Turbo/pull/566), [#568](https://github.com/AMD-AGI/Primus-Turbo/pull/568)).
- MXFP8 grouped GEMM training step for DeepSeek-V4-Flash on MI355X, with the wgrad accumulated into
  an fp32 `main_grad` ([#536](https://github.com/AMD-AGI/Primus-Turbo/pull/536)).
- BF16 grouped GEMM on MI455X tuned for the DeepSeek-V3 steady state
  ([#597](https://github.com/AMD-AGI/Primus-Turbo/pull/597)), and for MiniMax-M3 and Muse Spark shapes
  ([#632](https://github.com/AMD-AGI/Primus-Turbo/pull/632), [#647](https://github.com/AMD-AGI/Primus-Turbo/pull/647)).

### Bug fixes

- Three silent wrong-answer races in the FlyDSL dense GEMMs on gfx950 ([#570](https://github.com/AMD-AGI/Primus-Turbo/pull/570)).
- Bit-reproducible MXFP8 / MXFP4 / FP8 FlyDSL GEMMs, with a determinism test suite ([#603](https://github.com/AMD-AGI/Primus-Turbo/pull/603)).
- Exact split-K window divide in the FlyDSL FP8 TN GEMM ([#589](https://github.com/AMD-AGI/Primus-Turbo/pull/589)).
- int32 row-offset overflow in the unmasked SwiGLU / GeGLU kernels ([#594](https://github.com/AMD-AGI/Primus-Turbo/pull/594)).
- The DEEP_EP backend of `moe_dispatch` / `moe_combine` records `previous_event` on the current
  stream, as uccl-ep needs
  ([#608](https://github.com/AMD-AGI/Primus-Turbo/pull/608)).
- DeepEP V2 on MI455X no longer hangs when a row's TDM retry never succeeds ([#647](https://github.com/AMD-AGI/Primus-Turbo/pull/647)).
- Ring attention works with newer torch ([#637](https://github.com/AMD-AGI/Primus-Turbo/pull/637)).
- The `moe_gather` test loads from the installed package when the source tree is absent ([#569](https://github.com/AMD-AGI/Primus-Turbo/pull/569)).

### Behavior changes

- Environment variables are read through `primus_turbo.common.envs` and cached at their first read
  ([#605](https://github.com/AMD-AGI/Primus-Turbo/pull/605)). Set them before the first Primus-Turbo
  call; changing `os.environ` afterwards has no effect.
- The DeepEP intranode versions are named `v1` / `v2`, and the older names raise a `ValueError`
  ([#648](https://github.com/AMD-AGI/Primus-Turbo/pull/648)). Only the test-only `intranode_backend`
  argument of `deep_ep.Buffer` takes them; the default choice per GPU is unchanged.
- Unused Triton GLU grouped GEMM kernels removed ([#606](https://github.com/AMD-AGI/Primus-Turbo/pull/606)); no public API changes.

### Compatibility

- FlyDSL 0.3.4.1 and AITER `v0.1.24.post1` ([#544](https://github.com/AMD-AGI/Primus-Turbo/pull/544)).
- Recommended image `rocm/primus:v26.8` ([#572](https://github.com/AMD-AGI/Primus-Turbo/pull/572)).

### Known issues

- DeepEP V2 on MI455X runs within one host, up to 8 ranks, and is tested at EP2 / EP4; see the
  [DeepEP card](./docs/features/deep_ep.md).
- MegaMoE runs within one host and cannot be captured in a CUDA graph, and MXFP8 MegaMoE is MI355X only; see
  [MegaMoE § Known limitations](./docs/features/mega_moe.md#known-limitations).

## Earlier releases

See the [GitHub Releases](https://github.com/AMD-AGI/Primus-Turbo/releases) and
[docs/history.md](./docs/history.md) for v0.6.1 and earlier.
