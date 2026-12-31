# Changelog

Changes in each Primus-Turbo release, newest first; what has merged since the last release is under
"Unreleased". The headline features of every release are in
[docs/history.md](./docs/history.md); each release's GitHub page lists every merged pull request.

## Unreleased (main)

[changes since v0.8.0](https://github.com/AMD-AGI/Primus-Turbo/compare/v0.8.0...main)

### Kernel Cell branch: what it removes and changes

The entries after this section are of `main`; the operators of the branch are in
[Supported operators](./docs/supported_ops.md).

- Removed: every operator family but the GEMMs and their quantizers. They are on `main`, to come back as Kernel
  Cells; code that uses one stays on `main` until then.
  - `primus_turbo.pytorch.ops`, 110 names: attention (`flash_attn_*`, `flex_attention*` with their masks and score
    mods, `sparse_mla_func`, the Ulysses ones), RoPE (`dit_qk_norm_rope`, `fused_qkv_rope`, `fused_qkv_rmsnorm_rope`,
    `linear_qk_norm_rope`, `qk_rmsnorm_rope_across_heads`), normalization and modulation (`rmsnorm*`, `adaln_*`,
    `ln_modulate`, `gated_residual_adaln`, `ffn_down_gated_residual`), activations (`swiglu_with_probs`,
    `geglu_with_probs`, `linear_gelu`), `cross_entropy`, `weight_deosc_*`, MoE (`moe_permute`, `moe_unpermute`,
    `moe_dispatch`, `moe_combine`, `fused_mega_moe*`, the fused router, `tokens_per_expert_to_mask`, ZeroEP
    `zero_ep_*`), the Zero collectives and collective GEMMs (`zero_*`), async-TP (`fused_all_gather_matmul`,
    `fused_all_gather_scaled_matmul`, `fused_matmul_reduce_scatter`), `adaln_gemm_*`, `mlp_fp4`, `mlp_fp6`,
    `grouped_mlp_fp4`, `gemm_fp4`, `gemm_fp6` and `grouped_gemm_fp4`.
  - `primus_turbo.pytorch.modules`: `TurboAttention`, `RMSNorm`, `TokenDispatcher`, `DeepEPTokenDispatcher` and
    `ZeroEPTokenDispatcher` with their configurations. `primus_turbo.pytorch.core`: `TurboStream`, `SymmetricMemory`,
    `get_symm_mem_workspace`, and the modules `tilescale` and `attention_config`.
  - Packages: `primus_turbo.pytorch.deep_ep`, `primus_turbo.pytorch.dist` and `primus_turbo.gluon`; in JAX
    `primus_turbo.jax.deep_ep`, `jax.modules`, `jax.lax.moe`, `jax.lax.rmsnorm`, `jax.lax.attention_flydsl` and the
    `moe` and `normalization` primitives.
  - `GlobalBackendManager.set_attn_backend`, `set_sparse_attn_backend` and `set_moe_dispatch_combine_backend` and
    their getters.
  - The environment variables of those operators, which are ignored if set: `PRIMUS_TURBO_ATTN_*`,
    `PRIMUS_FLYDSL_ATTN_*`, `PRIMUS_TURBO_FLEX_ATTENTION_*`, `PRIMUS_TURBO_MLA_*`, `PRIMUS_TURBO_SPARSE_ATTN_BACKEND`,
    `PRIMUS_TURBO_DEEPEP_*`, `PRIMUS_TURBO_JAX_DEEPEP_MODE`, `PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM`,
    `PRIMUS_TURBO_MOE_DISPATCH_COMBINE_BACKEND`, `PRIMUS_TURBO_ZERO_*`, `PRIMUS_TURBO_ODC_GDA_*`, `PT_MEGA_FP8_*`,
    `PRIMUS_TURBO_DGATE_ACC_ATOMIC`, `PRIMUS_TURBO_FUSED_GEMM_CONFIG`, `PRIMUS_FLYDSL_NN`, `PRIMUS_FLYDSL_NT`,
    `PRIMUS_FLYDSL_WG` and `PRIMUS_MXFP4_BIAS_FOLD`.
- Changed signatures of what stays:
  - `grouped_quantize_fp8_with_trans` and `grouped_quantize_fp4_with_trans` no longer take `dest2src`,
    `permuted_probs` and `total_m`.
  - Arguments the registered ops no longer take:
    - `gemm_impl`: `default_backend`;
    - `grouped_gemm_impl`: `trans_a`, `default_backend`, `maybe_pre_sync`;
    - `grouped_gemm_variable_k_impl` and `grouped_gemm_variable_k_accum_impl`: those, and `trans_b`;
    - `grouped_gemm_fp8_impl`: `default_backend`, `maybe_pre_sync`, `n_real`;
    - `grouped_gemm_fp8_variable_k_impl` and `grouped_gemm_fp8_variable_k_accum_impl`: those, and `m_real`.
  - The Composable Kernel ops of the extension take the tile configuration to run, by name, which the calling Cell
    chooses (its `src/tiles.py`) and no longer the launcher: `ck_gemm_fp8(..., granularity, tile)`,
    `ck_grouped_gemm(..., transA, transB, tile, num_cu=None)` and `ck_grouped_gemm_variable_k` alike,
    `ck_grouped_gemm_fp8(..., granularity, tile, num_cu)` and `ck_grouped_gemm_fp8_variable_k` alike. The JAX
    binding keeps the choice it had. `ck_grouped_gemm` and `ck_grouped_gemm_variable_k` no longer take `work_steal`,
    `ws_counter` and `ws_local_per_xcd`: CK's work-stealing kernel is gone, which nothing ran since
    `schedule="work_steal"` raises, with `primus_turbo.common.hip.ck_grouped_gemm.work_steal`.
  - `Float4QuantConfig.use_contention_aware_launch` is gone.
  - `AutoKernelDispatcher`, `KernelBackend`, `TuneCache` and `BackendEntry` are no longer in
    `primus_turbo.pytorch.core.backend`: they are internals of `primus_turbo.pytorch.core.dispatch`.
- `primus_turbo/flydsl/`, `primus_turbo/triton/` and `csrc/` are gone. Every kernel of Primus-Turbo's
  own is a Kernel Cell in `primus_turbo/kernels/`; what several are built from is in
  `primus_turbo/common/`.
- Removed with the kernels that were in those trees and were not ported:
  - `grouped_gemm_fp4`; the BLOCKWISE granularity of `grouped_gemm_fp8`, and ROWWISE on gfx1250;
    the weights of `grouped_gemm` as a list of segments;
  - the TRITON backends of grouped GEMM, and the FLYDSL backends of the gfx950 dense GEMM (FP8, MXFP8,
    MXFP6, MXFP4) and of the tensorwise grouped FP8 GEMM;
  - in JAX, the FlyDSL path of `grouped_gemm_fp8`, with `PRIMUS_FP8_BWD` and `PRIMUS_FP8_ROW_QUANT`.
- Default backends: `grouped_gemm` FLYDSL on gfx950 and gfx1250 and CK on gfx942 (was TRITON);
  `grouped_gemm_fp8` tensorwise and rowwise CK, hipBLASLt on gfx1250 (was FLYDSL and TRITON); dense
  MXFP8 on gfx950 hipBLASLt (was FLYDSL).
- `primus_turbo.arch` and `tools/check_arch_layout.py` are gone: no list of an architecture's kernels
  is kept beside the Cells' manifests. `primus_turbo.capabilities` answers from those for the features of the
  GEMMs (`gemm.flydsl.bf16`, `gemm.flydsl.mxfp8`, `grouped_gemm.flydsl.bf16.wgrad_accum`), and now also checks
  that the entries and components a feature needs are there. The features of the removed operators
  (`attention.*`, `deep_ep.*`, `mega_moe.*`, `fused_collective_gemm.zero`) answer False, as any name it does not
  know.
  `normalize_arch` and `device_arch` are in `primus_turbo.common.device`. `pyyaml` is a dependency of
  the package.
- `primus_turbo/pytorch/kernels/` is gone. Which kernel runs a call is decided in the operator's folder,
  `primus_turbo/pytorch/ops/<operator>/dispatch/`; the other files of `primus_turbo/pytorch/ops/<operator>/` keep the
  operators, their autograd and the registered ops, and `primus_turbo.pytorch.core.backend` the settings. What
  `primus_turbo.pytorch.ops`, `.modules` and `.core` keep is at the same path (what they lost is listed above); code
  that imported the internal modules changes as follows:

  | Was in `primus_turbo.pytorch.kernels` | Is in |
  |---|---|
  | `gemm.gemm_impl`: `gemm_impl` | `primus_turbo.pytorch.ops.gemm` |
  | `gemm.gemm_fp8_impl`: `gemm_fp8_impl`, `gemm_fp8_accum_impl` | `primus_turbo.pytorch.ops.gemm.fp8`; `default_backend` is a `BackendType` value or `None` for the operator's default |
  | `gemm.gemm_fp4_impl`, `gemm.gemm_fp6_impl` | gone with `gemm_fp4` and `gemm_fp6` (below) |
  | `grouped_gemm.grouped_gemm_impl`, `grouped_gemm_fp8_impl`: the registered ops | `primus_turbo.pytorch.ops.grouped_gemm`, `grouped_gemm_fp8` |
  | `grouped_gemm.grouped_gemm_utils`: `group_offs_from_lens` | `primus_turbo.pytorch.ops.grouped_gemm.dispatch.api` |
  | `quantization.quantization_impl`: `*_impl` | `primus_turbo.pytorch.ops.quantization` |
  | `quantization.quantization_fp6_impl`: the packers | `primus_turbo.pytorch.ops.quantization.fp6`; the fused ones (`quantize_mxfp6_fused_dual`, `quantize_mxfp6_qk_norm_rope_bwd`, `quantize_mxfp6_gate_mul`, `mxfp6_col_sum_rows`) are gone |
  | `quantization.quantization_fp6_impl`: sizes, layouts, `check_mxfp6_support` | `primus_turbo.common.mxfp6` |
  | the backends and dispatchers of any of them | `primus_turbo.pytorch.ops.<operator>.dispatch`; dense GEMM: `primus_turbo.pytorch.ops.gemm.dispatch` (`api`, `_bf16`, `_fp8`) |

  The schemas of the registered FP8, FP4 and grouped ops changed: clear the Inductor cache after updating.
- Fixed: with auto-tune on, an FP8 weight gradient added into `main_grad` could run on the backend tuned
  for the returned gradient of the same shape. When that was CK, `grouped_gemm_fp8` left `main_grad` unchanged
  without an error and `gemm_fp8` raised `TypeError`.
- Fixed: the hipBLASLt grouped GEMM read the group lengths before they were written when the backward ran
  right after the operator that computes them, which gave wrong gradients or a GPU memory fault.
- Auto-tune and CUDA graphs: a call captured into a graph runs the winner that the calls before the capture
  found; it ran the default backend, whatever the warm-up had chosen. This holds for every GEMM with
  auto-tune. Nothing is timed, read from the tuning file or written to it during a capture; a call that was not
  run before the capture is not tuned.
- New, on whenever auto-tune is: auto-tune keeps the winners it finds on disk, so that another process with the same
  Primus-Turbo commit, GPU and libraries runs them without timing again. So far the bf16 / fp16 / fp32 `gemm` and
  both bf16 / fp16 grouped GEMMs (`gemm.json`, `grouped_gemm.json`, `grouped_gemm_variable_k.json`), under
  `~/.cache/primus_turbo/autotune` (`PRIMUS_TURBO_AUTOTUNE_CACHE`; `0` or `off`: nothing is read or written, and
  every process tunes for itself). `PRIMUS_TURBO_AUTOTUNE_FORCE=1` times every signature again once per run.
- Auto-tune with a backend pinned: `gemm` asks that backend's Kernel Cells whether they take the call, without
  `PRIMUS_TURBO_KERNEL_CELLS`. HIPKITTENS and, on gfx950, FLYDSL raised `cannot handle the given inputs` although
  their Cell takes it. The error for a call that none takes now says why, Cell by Cell.
- Fixed: a GEMM whose operands are not on the current GPU is tuned, timed and run on theirs. Kernels launched on
  the current one, which was a GPU memory fault, or a slow run on remote memory after a copy between the two GPUs.
  The quantized and the grouped operators still need the current GPU to be that of the operands.
- The record of a Kernel Cell is tied to the code that runs, no longer to every byte: a change of comments,
  docstrings, a manifest's description, or a compile unit of a component that the Cell does not build keeps
  its records valid. Such a change took the Cell out of auto-tune until it was measured again.
- Kernel Cells of the bf16 / fp16 weight gradient of `grouped_gemm` compete as those of `gemm` do. Auto-tune times
  each that takes the call and keeps the winner on disk (`grouped_gemm_variable_k.json`), one is pinned by its
  kernel ID (`set_grouped_gemm_backend(kernel=...)`, `PRIMUS_TURBO_GROUPED_GEMM_BACKEND=BF16:<kernel id>`), and an
  error says why a Cell does not take a call. The code is one for both operators,
  `primus_turbo.dispatch._cells`: `set_kernel_cells` is there.
- `primus_turbo.pytorch.ops.gemm` is a package that holds both dense GEMM operators, `bf16.py` and `fp8.py`; the
  functions `gemm` and `gemm_fp8` and every import of them from that path and from `primus_turbo.pytorch.ops` are as
  they were. `primus_turbo.pytorch.ops.gemm_fp8` is gone: its module is `primus_turbo.pytorch.ops.gemm.fp8`. Their
  dispatch is in `primus_turbo/dispatch/gemm/`, and they name no kernel technology: they ask
  `dispatch/gemm/api.py` (`prefers_nt`) and `dispatch/quantization/api.py` (`dual_quantize_runs`, was
  `flydsl_dual_runs`).
- Kernel Cells of FP8 and MXFP8 compete in `gemm_fp8` as those of bf16 do in `gemm`: auto-tune times each that takes
  the call, one is pinned with `PRIMUS_TURBO_GEMM_BACKEND=FP8:<kernel id>`, and `dispatch_report()` names the kernel
  of every dense GEMM. Without a setting `gemm_fp8` runs what it ran.
- Fixed: the CK backend of `gemm_fp8` takes only shapes it computes right: N a multiple of 8 and, with a transposed
  A, M a multiple of 4. For others it returned wrong values, about 20 to 27 dB instead of 28.5, which changed from run
  to run, and auto-tune could choose it. Another backend runs them now; with CK pinned they raise.
- Tests: `HIP_VISIBLE_DEVICES=2,3 pytest tests/pytorch -n 2` uses those GPUs only. The workers took GPUs 0 to 7
  whatever was visible, so two test runs landed on the same ones.
- A Cell's correctness records count per claim: one whose NN calls are not on record still competes for NT. A
  harness can define forms of a call (`TAKES`), which a Cell lists in `takes` and is checked and recorded in one by one.
- The bf16 variable-K Cells have one entry, `run(a, b, group_offs, group_lens, out, *, write, trans_c, cap_cu)`; the
  functions `grouped_gemm_tn*` (gfx950) and `grouped_gemm_variable_k*` (gfx1250) of their `src/entry.py` are gone.
- The dense GEMM Cells have one entry each, `run`, which their tests, their benchmark, auto-tune and the backends of
  `gemm` and `gemm_fp8` call, for example `run(a, b, out, *, layout, write="overwrite")`. The functions `gemm_nt`,
  `gemm_nn`, `gemm_tn`, `gemm_into`, `gemm_fp8_nt`, `gemm_fp8_nn`, `gemm_fp8_tn` and `gemm_fp8_into` of the Triton
  Cells, and `gemm_nt` and `gemm_nt_into` of the gfx1250 FlyDSL ones, are gone. What the `*_into` functions took
  beyond their harness is now in the harnesses, so it is checked and recorded as the rest: the layout TT, adding into
  `out`, an output of another dtype, E5M2 operands and one of each format, and the `[n, m]` output of the blockwise
  FP8 GEMM. A harness that states its `OPERANDS` holds its Cells to that signature in `python -m primus_turbo.kernels
  check`.
- The harness `gemm_mxfp8_blocked` is gone: the MXFP8 Cell of gfx1250 is a Cell of `gemm_mxfp8` that reads its operands
  in `block16` (`operand_format` in its manifest). How MXFP8 operands are stored, the shape of their scales, alignment,
  packing and unpacking, is defined once, in `primus_turbo/common/operand_format/mx.py`.
- The Triton GEMM Cells share the AMD compiler knob helpers, which each had a copy of (twelve copies), as the
  component `common/triton/gemm_host`. Each keeps its own copy of the origami tile selection and Stream-K grid, which
  are part of its algorithm.
- The evidence of a Cell counts per architecture, and includes the shapes its harness requires (`REQUIRED`, and
  `REQUIRED_FORMS` for the other forms) for every layout, precision and form it claims; a required shape that a Cell
  does not take is recorded as such. `python -m primus_turbo.kernels evidence` answers per architecture (`-v`: per
  claim).
- Auto-tune: a native Cell whose build fails is not built again in that process, and one warning says why.
- The TURBO backend of MXFP8 `gemm_fp8` on gfx950 runs the Cell `gemm/gfx950/mxfp8_nt_4wave_hip`, which is its kernel;
  the copy compiled into the extension and its registered op `turbo_gemm_fp8` are gone. No code of a Cell is compiled
  into the package: `python -m primus_turbo.kernels check` refuses `sources` in a Cell's manifest. Fixed: TURBO wrote
  wrong values without an error when m × k or n × k was 2^32 bytes or more, or k 2^23 or more; it refuses those calls,
  which fall back to hipBLASLt. It now also takes a transposed output, and no longer takes scales that are not
  contiguous, which it read as if they were.
- The dense GEMM's dispatch names no architecture and no Cell: what runs when nobody asks for anything else is in
  `primus_turbo/kernels/gemm/defaults/<arch>.py`, data only, one file per architecture. Making a Cell the default is a
  line there. The TRITON and FLYDSL backends of `gemm` and `gemm_fp8` are their Cells: what they take is what the
  Cells' manifests say. They now also take what those Cells always computed and the backends refused: adding into
  `out` and an fp32 or other 16-bit `out` (bf16 TRITON), and an fp32 `out` of the per-tensor FP8 GEMM; on gfx1250 the MXFP8
  GEMM also writes fp32 and a transposed `out` (not verified there). A call they cannot run, such as TT with block
  scales, is refused when the backend is chosen, not when it runs. `GEMMTritonBackend`, `GEMMFlyDSLBackend`,
  `GEMMFP8TritonBackend` and `GEMMFP8FlyDSLBackend` are gone; `_BACKENDS[BackendType.TRITON]` of each dispatcher is the
  backend. Without auto-tune a call is checked against the contracts once per kind (the dispatcher's `make_key`): later
  calls of that kind run what the first was given, a refusal of the Cell has the call checked again, and
  `GlobalBackendManager.reset()` and `set_kernel_cells()` forget what was kept. The time per call is that of before.
- The bf16 / fp16 grouped GEMM's dispatch names no architecture and no Cell either: its defaults are data in
  `primus_turbo/kernels/grouped_gemm/defaults/<arch>.py`, and the FLYDSL backend of the forward and the gradient of
  `a` is its Cells, like that of the gradient of the weights. Its auto-tune times every grouped-M Cell that takes a
  call and keeps the winners on disk (`grouped_gemm.json`), a grouped-M Cell can be pinned by its ID, and the report
  names the CK and hipBLASLt kernels `legacy/ck` and `legacy/hipblaslt`. On gfx1250, operands that are not
  contiguous are copied for the Cells instead of going to hipBLASLt. `FLYDSL_CELLS` and `cell_module` are gone.
- The MXFP8 grouped GEMM has one harness per family, `grouped_gemm_mxfp8` and `grouped_gemm_mxfp8_variable_k`: how
  the operands are stored (row-major, `block16`, `b_k_blocked`) is a form of the call, as are adding to `out`, its
  dtype and a limit on the CUs; `grouped_gemm_mxfp8_blocked` and `grouped_gemm_mxfp8_blocked_variable_k` are gone.
  Each of the four MXFP8 grouped Cells has one entry, `run`, and its manifest lists the forms it takes. On gfx950,
  `num_cu` > 0 of `grouped_gemm_fp8` in MXFP8 now runs at most `num_cu` persistent workgroups (was one per CU,
  whatever the value). An fp32 `out` of MXFP8 variable-K is held to an absolute bound of 1/256 of its group's rms
  (was 1/1024): with many rows to an out, a few elements err by up to 1/500 of it.
- The MXFP8 grouped GEMM's dispatch names no architecture and no Cell either: the call is worded for its harness in
  `primus_turbo/kernels/grouped_gemm/dispatch_fp8.py`, and which Cell FLYDSL runs by default on gfx950 and gfx1250
  is in `defaults/<arch>.py`. Its auto-tune times every MXFP8 Cell that takes a call, and an MXFP8 grouped Cell can
  be pinned by its ID (`PRIMUS_TURBO_GROUPED_GEMM_BACKEND=FP8:<kernel ID>`). `GroupedGEMMFP8FlyDSLBackend` and
  `GroupedGEMMFP8VariableKFlyDSLBackend` are gone. `num_cu` of an MXFP8 `grouped_gemm_fp8` at or above the GPU's CU
  count is no limit, as for bf16 (on gfx950 it ran the persistent grid), and `grouped_gemm_fp8_variable_k_into` with
  `may_store` stores into an fp32 `out` on gfx950 too (no operator asks it to yet).
- `grouped_gemm_fp8` with MX_BLOCKWISE quantizes into the operand format of the Cells that the MXFP8 grouped GEMMs
  run (`dispatch_fp8.mxfp8_operand_format`, from their manifests), as `gemm_fp8` does, instead of asking whether the
  GPU is gfx1250. `create_quantized_weight` stores an MXFP8 weight in `block16` where the GEMM that reads it does, and
  an expert weight K-blocked where the grouped-M Cell reads `b_k_blocked` (`dispatch_fp8.mxfp8_reads_k_blocked`),
  instead of asking whether the GPU is gfx1250 or gfx950. A pinned FP8 grouped backend without an MXFP8 Cell is
  refused by the dispatcher, as any pin that does not take a call, instead of by the front end. The grouped
  `adds_mx_into` reads what the variable-K Cell takes, so on gfx1250 a per-op auto-tune request no longer makes the
  grouped wgrad refuse a `main_grad`: the grouped tuner times on a scratch buffer. `primus_turbo/common/mxfp8.py` is
  gone.
- The grouped GEMMs go to a kernel the way the dense GEMM does, `CellDispatcher.dispatch`: without auto-tune a call is
  worded and checked against the contracts once per kind, which the grouped dispatch did on every call, and
  `GlobalBackendManager.reset()` and `set_kernel_cells()` forget what was kept. Where CK and hipBLASLt compute a grouped
  contract is data, `libraries` in `grouped_gemm/defaults/<arch>.py`, as for the dense GEMM: the grouped dispatch names
  no architecture. What a pinned or default Cell takes, the operand format it reads and whether it adds into an `out`
  are answered by one function each for all GEMMs (`CellDispatcher.takes`, `operand_formats`, `adds_into` in
  `primus_turbo/kernels/_dispatch_cells.py`); the copies of them in the dense and the grouped dispatch are gone.
- The hipBLASLt and CK backends of the dense and the grouped GEMMs say which forms of each harness's calls they run, as
  a Cell's manifest does (`KernelBackend.TAKES`: hipBLASLt adds into `out` and writes an fp32 one, CK does neither,
  both read `row_major` operands). The dispatch refuses a call in another form before their `can_handle` is asked:
  hipBLASLt no longer takes MXFP8 operands in `block16`, which it would have read as row-major (no default sent it
  any). `CellDispatcher.takes` answers for a library where the default or pinned backend runs one, instead of None.
  So `mx_wgrad_accum_supported`, which frameworks ask before they let the MXFP8 weight gradient be added into
  `main_grad`, asks the GEMM on every GPU instead of answering on gfx1250 only: on gfx950 it is True for a contiguous
  bf16, fp16 or fp32 `main_grad`, where the dense MXFP8 GEMM runs hipBLASLt and the grouped one its FlyDSL Cell, both
  adding in their epilogue; on a GPU without MXFP8, gfx942, it is False. `mx1250_main_grad_ok` of
  `pytorch/ops/utils.py` is `mx_main_grad_ok`.
- A call that writes into a tensor of the caller's (`out`: `gemm_add`, `gemm_fp8_add`, `grouped_gemm_variable_k_into`
  and their FP8 counterparts) runs at most once on it. Without auto-tune, a later call of a kind is checked against the
  choice kept for the kind before anything runs, and chosen in full where that does not take it; once `out` is handed
  to a kernel, a failure is raised. Before, a Cell that refused such a call after it had started (`CellRefused`) had the
  call chosen again and run on another kernel, which would have added twice into `out` had the Cell written first. A
  call whose result the dispatch allocates is still checked again and run after a refusal. Under auto-tune, a Cell that
  refuses a call its contract accepts is reported once as a contract error (`CellDispatcher._candidate_failed`).
- The dense GEMMs read a call through its request metadata alone: bf16 / fp16 / fp32 (#932) and FP8 (tensorwise,
  rowwise, blockwise, MXFP8); so do the bf16 / fp16 grouped GEMMs (grouped-M and variable-K, with the reasons a call
  has no words, and CK's and hipBLASLt's admission). The metadata of a call is worked out once
  (`CellDispatcher.request_meta`: of each tensor its shape, dtype name, strides, the alignment of its data as a power
  of two up to 256 bytes, and its GPU; the other arguments as they are), the words of the call and the admission of
  hipBLASLt and CK are functions of it alone, kept per metadata, and it is the key of a kind of call and of
  auto-tune's memory. So the key holds what the admission reads: the FP8 key held the rank of the scales only, and now
  holds their shape, dtype and contiguity. The grouped GEMMs' operands, which their kernels make contiguous before
  they read them, give shape, dtype name, GPU and contiguity only; their key now holds the architecture and the GPU,
  so two GPUs of different architectures no longer share a kept choice. What runs is unchanged; the tuning file's
  record keys are too. The FP8 grouped GEMMs (per tensor, per row, MXFP8) do so too, worded in
  `kernels/grouped_gemm/contracts/_fp8.py`; their key held the rank of the scales and no architecture, and now holds
  the metadata of the operands, the scales and `out`, and the architecture.
- The words of each contract, `FIELDS`, `OPERANDS`, `LAYOUTS`, `PRECISIONS` and `TAKES`, are a module of literals of
  their own, `kernels/<operator>/contracts/<contract>.py` (5 of the dense GEMM, 8 of the grouped GEMM), moved verbatim
  from the harnesses, which import them; the harness keeps what bench reads (reference, bounds, `REQUIRED`,
  `REQUIRED_FORMS`, the timing protocol). `python -m primus_turbo.kernels check` holds the manifests and the entries of
  the Cells to the contract's words (`contract_constants`), and the dispatch reads them there too
  (`kernels.request`, `kernels.accepts`, the forms of a harness): no production code reads a harness. A contract file
  holds a docstring and these literals only; a harness that states one of them is an error; a harness may import the
  words of a contract of its operator. Records and what runs are unchanged.
- The dense GEMM's contracts as the dispatch reads them are a directory of their own, `kernels/gemm/contracts/`: the
  request metadata, the words of a call and the tables they use, from `dispatch_request.py`, `dispatch_bf16.py`
  (`_dense.py`) and `dispatch_fp8.py` (`_fp8.py`). `Call`, `tensor_meta`, `shape_meta` and `meta_contiguous` are in
  `kernels/_request.py`, which imports no framework, so that the contracts depend on nothing of the dispatch
  (`_dispatch_cells` imports them from there). `python -m primus_turbo.kernels check` takes `contracts/` and
  `libraries/` directories beside `_harness/` and `defaults/`, packages them, and holds them to the rule of the
  dispatch (no front end). A move: what runs is unchanged.
- The libraries of the dense GEMM are a directory of their own, `kernels/gemm/libraries/`: one module per library with
  its backends, moved from the dispatch files (`hipblaslt.py`: bf16 / fp16 / fp32, FP8 and MXFP4; `ck.py`: FP8;
  `aiter.py`: MXFP4 and MXFP6, with what was `dispatch_aiter.py`), and in `__init__.py` where each computes which
  contract right (`COMPUTES`, `computes()`: the `libraries` field, `LIBRARIES` and `library()` of the dense
  `defaults/` move there; where a library computes a contract right is no choice) and the limits two libraries share
  (the FP4 output bound, the FP8 dtypes of hipBLASLt and CK). `KernelBackend` is in `kernels/_library.py` (`_dispatch`
  imports it from there), and MXFP4's `contract_of` in `contracts/_fp4.py`. `python -m primus_turbo.kernels check`
  holds `contracts/`, `libraries/`, `_request.py` and `_library.py` to importing nothing of the choice of a kernel
  (`_dispatch*`, `dispatch*.py`, `defaults/`). A move: what runs is unchanged.
- The choice of a kernel is a package of its own, `primus_turbo/dispatch/` (Ops), beside `primus_turbo/kernels/`
  (Kernels), starting with the dense GEMM: `kernels/_dispatch.py`, `_dispatch_cells.py` and `_tune_store.py` are
  `dispatch/_select.py`, `_cells.py` and `_tune_store.py`; `kernels/gemm/dispatch.py` is `dispatch/gemm/api.py`,
  `dispatch_request.py`, `dispatch_bf16.py`, `dispatch_fp8.py`, `dispatch_fp4.py` and `dispatch_fp6.py` are
  `dispatch/gemm/_cells.py`, `_bf16.py`, `_fp8.py`, `_fp4.py` and `_fp6.py`, and `kernels/gemm/defaults/` is
  `dispatch/gemm/policies/`. The front ends import them from there (`primus_turbo.dispatch._cells.set_kernel_cells`
  included). The grouped GEMM's dispatch stays in `kernels/grouped_gemm/` until it moves the same way. `python -m
  primus_turbo.kernels check` holds `dispatch/` to importing no front end, and the contracts and libraries of
  `kernels/` to importing nothing of it. A move: what runs is unchanged; the auto-tune winners on disk are timed again
  once, since the file fingerprint of the choice changed.
- The grouped GEMM's bf16 / fp16 contracts as the dispatch reads them are
  `kernels/grouped_gemm/contracts/_grouped.py`: the request metadata of a grouped-M and of a variable-K call
  (`grouped_m_meta`, `variable_k_meta`), their words and what of a call the harness has no words for, and `cap_cu`,
  moved from `dispatch_cells.py`, which imports them with the rest of the dispatch; they import `kernels/_request.py`,
  not the dispatch. A move: what runs is unchanged.
- The grouped GEMM's libraries are `kernels/grouped_gemm/libraries/`, as the dense GEMM's: `ck.py` (the bf16 / fp16
  grouped-M and variable-K backends with the work-stealing counter, and the two FP8 ones), `hipblaslt.py` (the same
  four, with `HIPBLASLT_WAITS`), and in `__init__.py` `COMPUTES` / `computes()` (the `libraries` field, `LIBRARIES`
  and `library()` of the grouped `defaults/`, the same data), `runs()` and `library_runs()` (from `dispatch.py`) and
  the dtypes the backends take. `dispatch.py` and `dispatch_fp8.py` import them. A move: what runs is unchanged.
- The grouped GEMM's dispatch moves to `primus_turbo/dispatch/grouped_gemm/` as the dense GEMM's did:
  `kernels/grouped_gemm/dispatch.py`, `dispatch_fp8.py` and `dispatch_cells.py` are `api.py`, `_fp8.py` and
  `_cells.py`, and `defaults/` is `policies/`. The front ends import them from there. `kernels/gemm/` and
  `kernels/grouped_gemm/` now hold their Cells, harnesses, contracts and libraries only. A move: what runs is
  unchanged; the auto-tune winners on disk of the grouped GEMM are timed again once.
- The quantizers' dispatch moves too: `kernels/quantization/dispatch.py` and its README are
  `dispatch/quantization/api.py` and `README.md`. So `kernels/` holds no choice of a kernel, and `python -m
  primus_turbo.kernels check` says so: an operator directory holds its README, Cells, harnesses, contracts and
  libraries (no `dispatch*.py`, no `defaults/`), and nothing under `kernels/` (its tools, contracts, libraries)
  imports `primus_turbo.dispatch`; `dispatch/`, contracts and libraries import no front end. A move: what runs is
  unchanged.
- A library is a Kernel Cell like any other kernel, starting with hipBLASLt's bf16 / fp16 / fp32 GEMM:
  `gemm/generic/bf16_hipblaslt` (gfx942, gfx950, gfx1250; NT, NN, TN; contiguous operands; `write` overwrite or add,
  `out` same or fp32) calls the hipBLASLt launcher the package builds at install, and builds nothing of its own. A
  manifest names the libraries a Cell calls (`requires: [hipblaslt]`, or `ck`); where one is missing
  (`kernels.missing`), the Cell cannot be loaded and is no candidate, and a pin of it says why. The HIPBLASLT backend
  of `turbo.ops.gemm` runs this Cell by default (`policies`), and the library backend `GEMMHipBLASLtBackend` is gone:
  the kernel ID of the default bf16 GEMM is `gemm/generic/bf16_hipblaslt`, no more `legacy/hipblaslt`. Behaviour: a TT
  call, or one with an operand that is not contiguous, is no longer handed to hipBLASLt (its launcher refused them at
  run time); another Cell takes it.
- The dense GEMM's FP8 libraries are Cells too: hipBLASLt's `gemm/generic/fp8_tensorwise_hipblaslt` (gfx942, gfx950,
  gfx1250) and `gemm/gfx950/mxfp8_hipblaslt` (row-major operands), CK's `gemm/generic/fp8_tensorwise_ck`,
  `fp8_rowwise_ck` and `fp8_blockwise_ck` (gfx942, gfx950; `requires: [ck]`; their `supports` hold the limits measured
  on gfx942 and gfx950). The HIPBLASLT
  and CK backends of `turbo.ops.gemm_fp8` run Cells only, by default these (`policies`: `library_cells(ck=...)`);
  `GEMMFP8HipBLASLtBackend`, `GEMMFP8CKBackend`, `kernels/gemm/libraries/ck.py` and the FP8 lines of
  `libraries.COMPUTES` are gone. Behaviour: their kernel IDs are the Cells' (no more `legacy/hipblaslt`, `legacy/ck`
  for dense FP8); CK no longer takes a non-contiguous call, nor operands of two FP8 formats, except tensorwise on
  gfx950 (it computed them wrong: blockwise always, tensorwise and rowwise at k = 64 on gfx942); hipBLASLt or Triton
  takes those. A blockwise `trans_c` exchanges the operands in TN only; in NT and NN, where that paired the 128x128 scale
  blocks of b with the rows of the output, the product is transposed into `out`.
- CK's launchers `ck_gemm_fp8`, `ck_grouped_gemm`, `ck_grouped_gemm_variable_k`, `ck_grouped_gemm_fp8` and
  `ck_grouped_gemm_fp8_variable_k` take `out=None`: given, it is contiguous and of the shape and dtype they write,
  and they write into it and return it. The CK Cells and `bf16_grouped_m_hipblaslt` hand them the harness's `out`
  instead of copying a new tensor into it; a blockwise `trans_c` in NT and NN still does.
- The dense MXFP8 GEMM runs TURBO (`gemm/gfx950/mxfp8_nt_4wave_hip`) by default on gfx950, as on `main`, no more
  hipBLASLt: it is faster on most recorded shapes and repeats bit for bit (every gfx950 record of the Cell;
  `test_det_gemm_fp8_mx` no longer skips TURBO). It replaces `out`: a call that adds into `out` falls back to
  hipBLASLt, and `mx_wgrad_accum_supported` answers False for the dense GEMM unless hipBLASLt is pinned.
- The grouped GEMM's bf16 / fp16 libraries are Cells too: `grouped_gemm/generic/bf16_grouped_m_ck` and
  `bf16_variable_k_ck` (gfx942, gfx950; `cap_cu`; `requires: [ck]`), `bf16_grouped_m_hipblaslt` and
  `bf16_variable_k_hipblaslt` (gfx942, gfx950, gfx1250; the variable-K one adds into `out`, writes fp32 and takes
  `trans_c`; `requires: [hipblaslt]`). hipBLASLt's say what they do: they synchronize (the launcher reads the group
  lengths on the host), which the grouped harnesses allow a library's Cell to say, and they take no `cap_cu` (it runs
  on every CU). The CK and HIPBLASLT backends of the grouped GEMM run Cells only, by default these
  (`dispatch/grouped_gemm/policies`: `library_cells`, and a `gfx942.py`); CK is the library default where its Cell
  loads and the call does not accumulate. Behaviour: the CK work-stealing schedule is dropped, `schedule="work_steal"`
  raises `ValueError` (every Cell refuses it, with the reason); `num_cu` is a hint, as the public API says: a call
  with a CU limit is worded with `cap_cu` first and without it after, so a Cell that honours the limit runs it where
  the backend has one, and another one runs it ignoring the limit (hipBLASLt, or on gfx1250 the default FlyDSL Cell,
  which ran on hipBLASLt before); hipBLASLt's variable-K Cell gathers the rows of the groups first where `group_offs`
  leaves padding between them (the library backend computed such calls wrong); on an architecture other than gfx942,
  gfx950 and gfx1250 no library runs the bf16 grouped GEMM; the kernel IDs are the Cells'. The FP8 grouped libraries
  stay backends until their harnesses exist.
- The grouped GEMM of FP8 scaled per tensor or per row has harnesses, split by the granularity of the scales as the
  dense GEMM's are: `grouped_gemm_fp8_tensorwise`, `grouped_gemm_fp8_rowwise` (grouped-M, NT and NN; `out` bf16 or
  fp16, `cap_cu`) and their `_variable_k` counterparts (TN; `write`, `out` up to fp32, `trans_c`, `cap_cu`), with
  what they share in `_harness/_fp8.py`. Its libraries are Cells of them: `grouped_gemm/generic/fp8_tensorwise_grouped_m_ck`,
  `fp8_rowwise_grouped_m_ck`, `fp8_tensorwise_variable_k_ck`, `fp8_rowwise_variable_k_ck` (gfx942, gfx950;
  `cap_cu`; `requires: [ck]`), `fp8_tensorwise_grouped_m_hipblaslt` and `fp8_tensorwise_variable_k_hipblaslt`
  (gfx942, gfx950, gfx1250; they synchronize and take no `cap_cu`; the variable-K one adds into `out`, writes fp32,
  takes `trans_c` and gathers the rows of the groups where `group_offs` leaves padding). The CK and HIPBLASLT backends
  of `grouped_gemm_fp8` run Cells only; `dispatch/grouped_gemm/_fp8.py` words a call for the harness of its scales
  (`HARNESS`; `GROUPED_M_FP8` and `VARIABLE_K_FP8` replace `GROUPED_M_MX` and `VARIABLE_K_MX`), and
  `kernels/grouped_gemm/libraries/` is gone. Behaviour: the kernel IDs are the Cells'; on an architecture other than
  gfx942, gfx950 and gfx1250 no library runs the FP8 grouped GEMM; on gfx950 CK computed the FP8 grouped GEMM wrong
  (other values from run to run) unless n and k (grouped-M) or the columns of out (variable-K) are multiples of 128,
  so its Cells refuse those shapes there (`supports`, and the entry): hipBLASLt runs them per tensor, and a call per
  row raises instead of returning a wrong result. The request a `supports` function receives names the architecture
  where it is known (`kernels.request(..., arch=)`), for a generic Cell whose limits differ by architecture. An fp16
  or fp32 output of these harnesses is held to an absolute bound of 1/256 of its group's rms, as the MXFP8 weight
  gradient is (hipBLASLt on gfx1250 errs by up to 1/500 of it over a long group).
- CK's bf16 grouped Cells refuse the shapes CK computes wrong, without an error (measured on gfx950, held on gfx942
  until measured there): `bf16_grouped_m_ck` takes n a multiple of 8 and k of 64 (NT) or 2 (NN), `bf16_variable_k_ck`
  m a multiple of 2 and n of 8 (their `supports`). Behaviour: another backend runs those calls; a call pinned to CK
  raises `ValueError`.
- The MXFP4 and MXFP6 GEMMs are gone, to come back as Kernel Cells: `gemm_fp4`, `gemm_fp6` (with `GEMM_FP4_KEPT_OPS`),
  their dispatch, the hipBLASLt and AITER backends that were not Cells (`primus_turbo/kernels/gemm/libraries/`), and
  `gemm_fp8`'s MXFP4 backward (`Float8QuantConfig.dgrad_format`, `wgrad_format`, `fp4_backward`, `mxfp4_backward()`).
  With them go `Float6QuantConfig`, `Float4QuantConfig.default_backend` and `use_gradient_sr`, `PrecisionType.FP4` and
  `FP6`, the native op `hipblaslt_gemm_fp4`, and `bench_gemm_turbo.py --dtype fp4`. Behaviour:
  `PRIMUS_TURBO_GEMM_BACKEND` or `PRIMUS_TURBO_GROUPED_GEMM_BACKEND` naming `fp4` or `fp6` raises. The MXFP4
  quantizers, `quantize_fp8_with_fp4_trans`, the MXFP6 packers and `QuantizedTensor` in MXFP4 stay.
  `python -m primus_turbo.kernels check` no longer allows `kernels/<operator>/libraries/`: a library's kernels are Cells.
- The contracts are the operator's: `kernels/` holds the Cells and the tools that read them, nothing else. Each contract
  is one module, `primus_turbo/dispatch/<operator>/contracts/<contract>.py`: the words that were
  `kernels/<operator>/contracts/<contract>.py`, as literals, and the harness that was `kernels/<operator>/_harness/`
  (what the harnesses share is `_dense.py`, `_groups.py`, `_baselines.py`, and `_quantized.py`, which was `_fp8.py`).
  How the dispatch words a call in them, `kernels/<operator>/contracts/_<family>.py`, is part of the dispatch
  modules of its family (`dispatch/gemm/_cells.py`, `_bf16.py`, `_fp8.py`; `dispatch/grouped_gemm/_cells.py`,
  `_fp8.py`). A move: what runs is unchanged, and no record is made again. `python -m primus_turbo.kernels check`
  reads the words from the new place; a contract assigns them literals and binds them no other way, imports only the
  modules beside it, components and what `primus_turbo.kernels` offers, and an operator directory under `kernels/`
  holds its README and Cells only. `_cell.harness_constants` is `contract_constants`, `harness_module`
  `contract_module`. Code that imported `primus_turbo.kernels.<operator>._harness` or `.contracts` imports
  `primus_turbo.dispatch.<operator>.contracts`.
- One Cell is the blockwise FP8 GEMM of TRITON on gfx942, gfx950 and gfx1250: `gemm/generic/fp8_blockwise_autotune_triton`,
  the first generic Cell, which lists its architectures in `archs` and owes evidence on each. It replaces
  `gemm/gfx942/`, `gemm/gfx950/` and `gemm/gfx1250/fp8_blockwise_autotune_triton`, which differed only in their FP8
  formats and their search space; each architecture searches the configs it searched before. A pin names the new kernel
  ID; a record of the tuning file whose candidates name an old one is tuned again.
- Fixed: the CK backend of `gemm_fp8` took two kinds of call it gets wrong. TT, and NN with a transposed output, which
  it runs as TT: it raised at run time, and now another backend runs them. With block scales, TN for an n that is no
  multiple of 128: it returned wrong values (8 to 18 dB) on gfx942 and gfx950, and auto-tune could choose it for a weight
  gradient.
- `grouped_gemm`, bf16 weight gradient: the FLYDSL backend of gfx950 no longer takes a call whose transposed
  output has 4 GiB or more, which its 32-bit offsets do not reach. The first write of a step into `main_grad`
  (`grad_ownership.begin_step`) stores instead of adding only where the kernel cannot change between two writes: with
  a pinned kernel, or a pinned backend while auto-tune is off.
- Native Cells are compiled when the package is installed, each by the `build` commands of its manifest, in
  parallel, and ship in it (`<cell>/_built/`); a Cell that does not compile fails the install. Nothing compiles
  a Cell at run time: the machine that runs one needs no `hipcc`, and a Cell without a build of its current
  source is not loaded. After an edit in a checkout, `python -m primus_turbo.kernels build [KERNEL_ID]`
  rebuilds it. `PRIMUS_TURBO_BUILD_KERNEL_CELLS`, `PRIMUS_TURBO_KERNEL_CACHE`, `build --force` and
  `build --into-package` are gone.
- Calls that no remaining kernel takes raise in the forward: MXFP8 `gemm_fp8` on gfx950 with M or N
  not a multiple of 16 (the FLYDSL backend took them), `grouped_gemm_fp8` ROWWISE with
  `fuse_bgrad_accum_pattern`, and an MXFP8 grouped weight on gfx1250 outside its MX layout.
- MXFP8 `gemm_fp8` on gfx950 with an output of 4 GiB or more runs on the TURBO backend
  instead of the default, hipBLASLt, which has no kernel for it. TURBO does not accumulate and needs K
  of 384 or more; other such calls raise.
- A harness only judges and times Cells; the operators no longer ask it anything. Whether a Cell takes a call is
  `primus_turbo.kernels.accepts(cell, request)`, with the request from `primus_turbo.kernels.request(cell, shape, ...)`;
  the harness functions `request` and `supported` are gone. A native Cell binds its C functions to the entry itself,
  in its own `src/bind.py` (`bind(function, name)`); `bind_native` and `NATIVE_SIGNATURE` of the harnesses are gone.
  Every Cell's records are of its previous code and are made again.
- The dispatch no longer reads the Cells' records: auto-tune times every Cell that takes a call and can be loaded here,
  a new one by its directory alone. `results.jsonl` and `python -m primus_turbo.kernels evidence` are the author's
  data, for review. `PRIMUS_TURBO_AUTOTUNE_FORCE=1` times every signature again once per run instead of using the
  winner on disk.
- Fixed: the hipBLASLt backend of `gemm_fp8` took calls its binding refuses: TT, NN with a transposed output, and
  operands that are not contiguous. They raised at run time, and now another backend runs them.
- `gemm_fp8` with MX_BLOCKWISE quantizes into the operand format of the Cell that the MXFP8 GEMM runs
  (`dispatch.mxfp8_operand_format`, from its manifest) instead of asking whether the GPU is gfx1250, and
  `mx_wgrad_accum_supported` reads what that Cell takes. On gfx1250 its GEMMs run through the custom ops and the
  dispatcher, as on every other GPU: the direct call of the FlyDSL Cell is gone, and the first fused wgrad of a step
  that replaces an fp32 `main_grad` (`PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`) is a form of the dispatched call. A
  per-op auto-tune request no longer makes that wgrad refuse a `main_grad`: the dense tuner times on a scratch
  buffer.
- What a dispatcher runs and how it reads a call, `KernelBackend` and the request metadata, are in
  `primus_turbo/dispatch/` (`_backend.py`, `_request.py`; were `primus_turbo/kernels/_library.py` and `_request.py`):
  `primus_turbo/kernels/` holds the Cells and their tools only. Gone with the library backends, which are all Cells
  now: `KernelBackend.TAKES` and `tuning_kwargs`, the `tuning_kwargs` argument of `dispatch` and `choose`, the
  `existing` and `default` arguments of `Cells.backend`, and `legacy/<backend>` in `dispatch_report()`. Without
  a setting a backend runs its default Cell, as it did.
- Fixed: the dummy weight gradient that `gemm_fp8` returns when the gradient went into `main_grad` had the dtype of the
  GEMM's output instead of the weight's, so autograd cast it into a copy of the weight's size.
- `PRIMUS_TURBO_KERNEL_CELLS` and `set_kernel_cells` are gone: what ran with the variable unset is what runs. Without
  auto-tune a backend runs the Cell that `policies/<arch>.py` names for the call, auto-tune times every Cell that takes
  it and can be loaded here, and any other Cell runs when it is pinned by its kernel ID. `1` (a backend preferred the
  narrowest Cell of its technology), `0` (auto-tune timed the default Cells alone) and a list of kernel IDs have no
  replacement. Tests that change the Cells under a running process call `primus_turbo.dispatch._cells.forget_cells()`.
- A kernel pinned for the grouped GEMM that is of another operator or another FP8 scaling raises at every call, with
  the reason; it was ignored, and the default ran. A grouped-M kernel still leaves the variable-K calls to their
  default, and the reverse.
- The first fused weight gradient of a step into an fp32 `main_grad` (`PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`)
  stores instead of adding only under a pinned choice, for the FP8 GEMMs as for the bf16 grouped GEMM: a pinned
  kernel, or a pinned backend while auto-tune is off (`dispatch._select.stores_allowed`). The dispatcher's own choice
  can change from one step to the next, and a kernel that adds would then add into a `main_grad` its consumer left
  uncleared for a store. On gfx1250 the dense MXFP8 and the grouped FP8 weight gradients stored under the default
  backend as well; `PRIMUS_TURBO_GEMM_BACKEND=FP8:FLYDSL` and `PRIMUS_TURBO_GROUPED_GEMM_BACKEND=FP8:FLYDSL` keep
  that. The write a step allowed to store is its first even where its kernel added, and the later writes add
  (`grad_ownership.first_write_stores`): a later one stored over what the first had added.
- `BackendType.DEEP_EP`, `GLUON` and `FLYDSL_HYBRID` are gone with their operators. Every other member of
  `BackendType` and `PrecisionType` keeps its value of `main`, and no value is reused: the custom ops'
  `default_backend` and a saved configuration hold the value.
- `primus_turbo/pytorch/ops` is one folder per operator, and an operator's dispatch and contracts are in its folder.
  `primus_turbo/dispatch/` is gone: what the operators share of the choice of a kernel is
  `primus_turbo/pytorch/core/dispatch/`. A move: what runs is unchanged. The entries above name the paths of their
  time; they read as follows.

  | Was | Is |
  |---|---|
  | `primus_turbo/dispatch/_select.py`, `_cells.py`, `_request.py`, `_backend.py`, `_tune_store.py` | `primus_turbo/pytorch/core/dispatch/`, same names |
  | `primus_turbo/dispatch/<operator>/contracts/` | `primus_turbo/pytorch/ops/<operator>/contracts/` |
  | `primus_turbo/dispatch/<operator>/`: `api.py`, `_<family>.py`, `_cells.py`, `policies/` | `primus_turbo/pytorch/ops/<operator>/dispatch/`, same names |
  | `primus_turbo/dispatch/quantization/README.md` | `primus_turbo/pytorch/ops/quantization/README.md` |
  | `pytorch/ops/grouped_gemm.py`, `grouped_gemm_fp8.py`, `wgrad_merge.py` | `pytorch/ops/grouped_gemm/`: `bf16.py`, `fp8.py`, `wgrad_merge.py` |
  | `pytorch/ops/quantization.py`, `quantization_fp6.py` | `pytorch/ops/quantization/`: `fp8_fp4.py`, `fp6.py` |

  `primus_turbo.pytorch.ops.grouped_gemm` and `primus_turbo.pytorch.ops.quantization` are packages; every name that
  was imported from them, and from `primus_turbo.pytorch.ops`, is imported as it was. The modules
  `primus_turbo.pytorch.ops.grouped_gemm_fp8`, `quantization_fp6` and `wgrad_merge` are
  `primus_turbo.pytorch.ops.grouped_gemm.fp8`, `quantization.fp6` and `grouped_gemm.wgrad_merge`; a name of
  `quantization.py` that is not in its `__all__` is imported from `primus_turbo.pytorch.ops.quantization.fp8_fp4`.
  A Cell's test and benchmark import their contract from `primus_turbo.pytorch.ops.<operator>.contracts`. A contract,
  and an operator's dispatch, are modules of the PyTorch front end now: importing one imports `primus_turbo.pytorch`
  first, so torch, the native extension and every operator. A contract was imported without a framework, and the
  dispatch without a front end; a front end other than PyTorch that wants the dispatch imports PyTorch. `python -m
  primus_turbo.kernels check` still reads a contract's words without importing it, and holds the three to their
  imports: a contract imports nothing of the front ends but its own package; `pytorch/core/dispatch` no operator and
  no other module of a front end; an operator's `dispatch/`, of the front ends, only `pytorch/core/dispatch` and the
  `dispatch/` and `contracts/` of operators. Nothing under `kernels/` imports either dispatch.
- A component that implements one operator is in that operator's directory,
  `primus_turbo/kernels/<operator>/_common/<path>/`; `primus_turbo/common/` keeps what is of no one operator.
  The launchers of Composable Kernel's GEMMs moved, their files unchanged. The entries above name the paths of their
  time.

  | Was | Is | Its Cells declare |
  |---|---|---|
  | `primus_turbo/common/hip/ck_gemm/` | `primus_turbo/kernels/gemm/_common/ck/` | `common_deps: [gemm/_common/ck]`, was `[hip/ck_gemm]` |
  | `primus_turbo/common/hip/ck_grouped_gemm/` | `primus_turbo/kernels/grouped_gemm/_common/ck/` | `common_deps: [grouped_gemm/_common/ck]`, was `[hip/ck_grouped_gemm]` |

  `common_deps` names such a component by its path under `kernels/`, and a build command reaches it as
  `$OPERATOR_COMMON/<path>`. `python -m primus_turbo.kernels check` rejects its use by another operator or by
  anything under `common/`, and holds an operator's `_common/` to components. The package is built as it was: the
  same compile units go into `libprimus_turbo_kernels` (those of the two launchers after the ones of `common/`), and
  a binding includes a component's header by its file name. The source hash of the nine CK Cells
  (`gemm/generic/fp8_*_ck`, `grouped_gemm/generic/*_ck`) changed with the path of their component: a signature whose
  winner auto-tune keeps on disk and that one of them competes for is timed again once. Their records are as they
  were.

### New features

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
  default. See Zero.
- Zero collectives on gfx1250: `zero_all_gather`, `zero_reduce_scatter`, `zero_all_reduce` and
  `zero_all_to_all` (even splits) in `primus_turbo.pytorch.ops`, whose data only the SDMA copy engines
  move, so a collective overlapped with a GEMM leaves it the CUs: next to a bf16 GEMM, an all-reduce of
  256 MiB slows it by 7% instead of 37% with RCCL, an all-gather of 64 MiB by 10% instead of 21%. An
  `out` from `zero_symmetric_empty` takes the one-hop path (the peers' engines write straight into it);
  the reduce runs in fp32 on CUs and is bitwise reproducible; the calls can be captured into a CUDA
  graph. Their workspace and SDMA pusher (`primus_turbo.pytorch.kernels.zero`) also build on gfx950.
  See Zero.
- Zero GEMM: `zero_gemm` (bf16 `a @ b.T`) in `primus_turbo.pytorch.ops`, on the HipKittens CDNA5
  GEMM tile on gfx1250 (CDNA4 on gfx950), 1.25x hipBLASLt (geomean) on the GEMMs of tensor-parallel
  AG / RS layers on MI455X, up to 2.8 PFLOPS; the tile the Zero collective GEMMs build on. On gfx950
  also `zero_gemm_wgrad`, the weight gradient split over K and summed in a fixed order (bitwise
  reproducible). `3rdparty/hipkittens` moves to aa66af16 (`udna1` renamed `cdna5`; the gfx950
  HipKittens attention kernels build unchanged). See Zero.
- Zero collective GEMMs: `zero_ag_gemm`, `zero_gemm_rs`, `zero_a2a_gemm`, `zero_gemm_a2a` and the
  `zero_ag_gemm_group` / `zero_gemm_rs_group` variants in `primus_turbo.pytorch.ops` run a collective
  and its GEMM as one op: the copies on the SDMA engines, posted by the GPU, the GEMM on the Zero GEMM
  tile, the two meeting through flags and counters per row chunk. On 4x MI455X against RCCL then
  hipBLASLt: AG+GEMM 1.37x, GEMM+RS 1.33x, A2A+GEMM 1.68x, GEMM+A2A 1.79x (geomean over tensor-parallel
  and Ulysses layers). On gfx950 the RS, A2A and RS-group ops also run the layer's weight gradient
  inside the op (`wgrad=`). The gfx1250 FlyDSL backend of the same ops and the host-issued SDMA
  AG / RS GEMMs are in `primus_turbo.flydsl.fused_collective_gemm.gfx1250`. See
  Zero.
- `primus_turbo.capabilities`: `has(feature, arch)` and `features(arch)` tell a caller outside
  Primus-Turbo which architecture-specific features this installation has, without importing torch
  when `arch` is given; also `python -m primus_turbo.capabilities`. The answers come from
  the manifests of the Kernel Cells. A test opts in to gfx1250 by a `gfx1250` name tag or `pytest.mark.gfx1250`
  instead of the list in `tests/conftest.py` ([#743](https://github.com/AMD-AGI/Primus-Turbo/pull/743)).
- `gemm` on MI455X: a FlyDSL backend (`BackendType.FLYDSL`) for the BF16 NT GEMM, the forward of a
  linear layer (the Kernel Cell `gemm/gfx1250/bf16_nt_tdm_flydsl`). N a multiple of 8, K of 64
  and at least 128, any M. On the TP4 shapes of Llama 3 8B / 70B and Qwen2.5 32B it averages 2538
  TFLOPS against hipBLASLt's 2302 (geomean of 20 shapes; slower only at 8B / 70B qkv, seq 16384).
  Auto-tune weighs it against hipBLASLt and Triton; the default stays hipBLASLt, and the backward's
  NN / TN GEMMs are not taken.
- MXFP8 MegaMoE on MI455X computes `GLUActivation.swigluoai` (Megatron's `quick_geglu`, MiniMax-M3's
  expert activation) ([#787](https://github.com/AMD-AGI/Primus-Turbo/pull/787)).
- BF16 MegaMoE on MI455X computes `GLUActivation.situ(beta, linear_beta)`, Kimi K3's expert
  activation (each half's linear factor soft-clamped to `b * tanh(x / b)`), forward and backward;
  the gfx950 and MXFP8 kernels raise `NotImplementedError` for it ([#793](https://github.com/AMD-AGI/Primus-Turbo/pull/793)).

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

### Bug fixes

- A build for gfx1250 together with gfx942 / gfx950 keeps the TURBO backend (the MFMA GEMM
  kernels) for gfx942 / gfx950, which such a build used to drop together with CK; CK stays disabled
  for the whole mixed build ([#790](https://github.com/AMD-AGI/Primus-Turbo/pull/790)).
- BF16 grouped GEMM on MI455X, `FLYDSL` backend: the forward of a single expert of 7168 x 2048 with 2897
  tokens or more wrote 16 rows of every 128 wrong.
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
  `primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel` (was
  `quantization.mxfp8_quant_gfx1250`), and the frontend module `attention_flydsl_gfx1250_mha_impl`
  (was `attention_flydsl_gfx1250_impl`). Ops, entry points, kernel names, environment variables and
  feature names are unchanged
  ([#825](https://github.com/AMD-AGI/Primus-Turbo/pull/825)).
- The gfx1250 GEMM and grouped GEMM kernels are Kernel Cells, `primus_turbo/kernels/gemm/gfx1250/` and
  `primus_turbo/kernels/grouped_gemm/gfx1250/`: `primus_turbo.flydsl.gemm.gemm_mxfp8_kernel_gfx1250` and
  `.gemm_mxfp8_gfx1250_configs`, and the launchers and tile tables of
  `primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250`, are gone with their tuning
  arguments. The operators are unchanged; the dispatch report names the Cells.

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
  guide).

### New features

- Tensorwise `gemm_fp8` is traced by `torch.compile` ([#662](https://github.com/AMD-AGI/Primus-Turbo/pull/662)).
- `Float8QuantConfig(default_backend=...)`: an opt-in backend for the dense FP8 GEMMs of one config
  ([#663](https://github.com/AMD-AGI/Primus-Turbo/pull/663)).
- `quantize_fp8(..., scale=, amax_out=)`: the tensorwise FP8 cast with a given scale also reports its
  input's amax ([#698](https://github.com/AMD-AGI/Primus-Turbo/pull/698)).
- `fused_qkv_rmsnorm_rope` runs on gfx942 ([#642](https://github.com/AMD-AGI/Primus-Turbo/pull/642)).
- Docs: the [MXFP4 training guide](./docs/features/mxfp4.md) ([#666](https://github.com/AMD-AGI/Primus-Turbo/pull/666)) and the
  fused collective GEMM guide ([#676](https://github.com/AMD-AGI/Primus-Turbo/pull/676)).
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
- DeepEP V2 on MI455X runs within one host, up to 8 ranks; see the DeepEP card.
- MegaMoE runs within one host and cannot be captured in a CUDA graph; see
  MegaMoE § Known limitations.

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
  and feature cards for DeepEP ([#648](https://github.com/AMD-AGI/Primus-Turbo/pull/648))
  and MegaMoE ([#655](https://github.com/AMD-AGI/Primus-Turbo/pull/655)).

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
  DeepEP card.
- MegaMoE runs within one host and cannot be captured in a CUDA graph, and MXFP8 MegaMoE is MI355X only; see
  MegaMoE § Known limitations.

## Earlier releases

See the [GitHub Releases](https://github.com/AMD-AGI/Primus-Turbo/releases) and
[docs/history.md](./docs/history.md) for v0.6.1 and earlier.
