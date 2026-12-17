# Scheme 4: determinism contract and production use

Scheme 4 is a sign scheme for the gfx1250 FP8 / MXFP8 GEMMs. It is implemented in `primus_turbo/pytorch/ops/scheme2.py` and in the dsv4up, dsv4s and Triton grouped MXFP8 kernels, and selected with `NUMBUG_SCHEME=s4`.

Scheme 4 is Scheme 1 plus one random sign σ per output tile:
- **Scheme 1:** alternation of the A sign per 128-K block, with the C-negate bit set on every WMMA.
- **The tile sign σ:** applied in the GEMM main loop as a phase shift of the Scheme 1 alternation. The dense dsv4up / split kernels and the grouped kernels run one main loop whose A sign mask of 128-K block k is parity(k) ^ σ, a wave-uniform runtime value. The small-tile dsv4s kernel holds two copies of its main loop, selected by one uniform branch.
- **The epilogue:** undoes both signs exactly. It multiplies by σ and by the sign of the last 128-K block.

Scheme 4 always runs fused. There is no unfused reference path, and the quantizers write unsigned operands.

## Determinism contract

A Scheme 4 GEMM output is a deterministic function of:

| Input | Where it comes from |
|---|---|
| A, B | the quantized operands |
| `NUMBUG_SEED` | environment, read at import |
| step | the last `scheme2.set_iteration(step)`; it also sets the device seed that σ reads |
| call index | the GEMM's position in the step's execution order (forward, dgrad, wgrad, micro-batches) |
| DP rank | `scheme2.set_dp_rank(r)` or `NUMBUG_DP_RANK`; activation-side keys only (`NUMBUG_S3_DPKEY=1`, the default) |
| tile configuration | see below |
| key derivation | `scheme2.KEY_VERSION` |

The same inputs, configuration and call order reproduce the output bit for bit, including CUDA-graph replays that see the same device seed. No key uses `id()`, `hash()`, time or the launch order of CTAs. σ hashes the canonical tile coordinates, not `program_id`.

**Tile configuration is part of the contract.** σ is drawn once per *program* tile:
- **dsv4up:** the tile is hashed at the coordinates of its top-left 256x256 tile.
  - At cluster 1 that gives one σ per 256x256 tile. This is the canonical map, and production uses it.
  - At cluster 2, the four CTAs of a 512x512 cluster tile share one σ.
  - So the Scheme 4 bits depend on the cluster edge. The edge depends on `PRIMUS_TURBO_DSV4UP_CLUSTER`, `PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS`, the GEMM shape and `PRIMUS_TURBO_GEMM_EVICT_SAFE`, which forces cluster 1.
  - Plain and Scheme 1 bits do not depend on the cluster edge.
  - A Scheme 4 launch at cluster > 1 prints one log line per edge.
- **dsv4s** (the GEMMs that `PRIMUS_TURBO_DSV4UP_SMALLTILE` routes to the small-tile kernel): one σ per dsv4s tile (256x128 or 128x256), indexed in dsv4s tile units. Changing the small-tile map changes the bits.
- **Grouped (Triton):** one σ per (group, tile m, tile n) of the kernel's block tile.
- **`NUMBUG_S4_GRAN=call|step`:** one σ per GEMM launch (`call`) or one σ per step for every Scheme 4 GEMM (`step`), independent of the cluster edge. Dense dsv4up / dsv4up_split / dsv4s only; the grouped kernels refuse anything but `tile` (the default). `call` and `step` keep E[bias] at the Scheme 4 value, but the per-step variance is about T times that of `tile` (T tiles per GEMM).

**Bit-identical code-generation options** (not part of the contract, recorded in `provenance()["hooks"]`):
- **`NUMBUG_S4_XPOST=1`** (grouped kernels): the operands stay unsigned at the global load, so they are async-copied to LDS as in the plain kernel, and the `nb_xpost` TTGIR hook XORs one dot-operand fragment after its LDS read with the same K-block sign. The WMMA sees the same operand bits, so the output is bit-identical to the load-site XOR (`NUMBUG_S4_XPOST=0`) and `KEY_VERSION` does not change. Default: `1` under `NUMBUG_SCHEME=s4` (the load-site XOR costs about 10% end to end on a MoE model), `0` otherwise. `NUMBUG_S4_XPOST=b` and `NUMBUG_S4_XPOST_VK=b` pick the other fragment, also bit-identical.
- **`NUMBUG_I8XOR_I32`** (default `1`): the in-kernel i8 sign XORs are emitted as i32 XORs.
- **`PRIMUS_TURBO_GEMM_TDM_VNOP` / `PRIMUS_TURBO_GEMM_TDM_DUP`** (defaults `1` / `0`): the CWSR TDM workarounds; they change no arithmetic. `TDM_DUP=1` (opt-in) costs about 1.6x GEMM time.

`scheme2.provenance()` returns all of the above as a JSON-serializable dict. Log it once per run and store it with every checkpoint. A resumed run reproduces the original bits only if its provenance matches, except for `iteration`, `call`, `dseed` and `dp_rank`, which change by design.

### What the contract does not give

- **Batch invariance is lost.** The sign that a row or column of C sees depends on the tile it falls in and on the call index. Different batch composition, padding, sequence packing, micro-batch split or GEMM order therefore gives different rounding for the same row. Plain-path invariances do not carry over to Scheme 4.
- **Recompute and eval shift the call index.** Every extra FP8 GEMM in a step shifts the call index, and so the signs, of every later GEMM in that step. Such extra GEMMs include activation recomputation in the backward pass, a probe, or an eval forward. A recomputed forward GEMM gets new signs, so the recomputed activations can differ in the last bits from the ones the original forward produced. They are equally valid draws but not bit-equal.
  - Give eval its own `set_iteration` value, e.g. `-1_000_000 - it`.
  - Run no training FP8 GEMM between an eval and the next `set_iteration`.
- **Signed zero.** The schemes flip signs with a sign-bit XOR, so an exact zero can come out as -0.0. That happens whenever the tile's output sign is negative. `==` and `torch.equal` treat -0.0 and +0.0 as equal. Bitwise comparisons, hashes of the raw bytes, `1/x` and `copysign` do not.

## What to call

```python
from primus_turbo.pytorch.ops import scheme2

scheme2.set_dp_rank(dp_rank)      # once the process groups exist (or export NUMBUG_DP_RANK)
log(scheme2.provenance())         # once; also store it with every checkpoint

for it in range(start_step, end_step):
    scheme2.set_iteration(it)     # first thing in the step, outside any CUDA-graph capture
    # optional: scheme2.check_iteration(it) right before the first FP8 GEMM of the step
    ...                           # forward / backward / optimizer
```

- **`set_iteration(step)`** must run before the first Scheme 4 GEMM of the process and once per step. It resets the call counter and the key caches. It also rewrites the int32 device seed in place, and the kernels read that seed through a pointer.
- **CUDA graphs.** Call `set_iteration` before the capture and again before every replay. The graph reads the same seed tensor, so a replay after `set_iteration(step)` draws that step's signs. Creating or writing the seed inside a capture raises, because a captured fill would reset the seed on every replay.
- **One thread.** The scheme state is process-global: the call counter, the keys, the compile-mode flags and the device seed. One Python thread must issue all FP8 GEMMs of a process, in a deterministic order. Several CUDA streams are fine. GEMMs issued from several Python threads are not supported.

## Guards

| Condition | Result |
|---|---|
| `NUMBUG_SCHEME` not one of `s1`, `s2`, `s3`, `s4` (e.g. `S4`) | `ValueError` at import |
| any `NUMBUG_NEG_*` negative-control flag without `NUMBUG_TEST_MODE=1` | `RuntimeError` at import |
| Scheme 4 GEMM before the first `set_iteration()` | `RuntimeError` |
| more than `NUMBUG_S4_MAX_LAUNCHES` (default 100000) Scheme 4 launches since the last `set_iteration()` | `RuntimeError`; with `NUMBUG_S4_ALLOW_STALE_SEED=1`, one warning |
| device seed created or written inside a CUDA-graph capture | `RuntimeError` |
| K % 128 != 0 on a sign-scheme GEMM | `ValueError` |
| FNUZ FP8 operands; dense operands other than `float8_e4m3fn` | `ValueError` |
| beta = 1 variable-K wgrad (MoE wgrad accumulation fused into `main_grad`) | `ValueError`: turn that fusion off |
| unfused path requested under Scheme 4 | `RuntimeError` |
| FP8 GEMM entry outside the instrumented wrappers (hipBLASLt / generic FP8, FlyDSL, block-FP8) | `RuntimeError` |
| FP4 / FP6 GEMMs and MLPs, A6W4, `grouped_mlp_fp8` (fused GLU), FP8 attention | `RuntimeError`; `NUMBUG_ALLOW_UNINSTRUMENTED=entry[,entry]` runs the named entries unsigned on purpose |
| a WMMA without the C-negate bit in a sign-scheme compile (LLVM IR or ISA), or no WMMA at all | `RuntimeError` at compile |
| `NUMBUG_S4_GRAN`, `NUMBUG_S4_XPOST` or `NUMBUG_S4_XPOST_VK` with an unknown value | `ValueError` at import |
| `NUMBUG_S4_GRAN=call` or `step` on a grouped Scheme 4 GEMM | `RuntimeError` |
| an `NB_XPOST=1` launch without the `nb_xpost` hook registered, or a compile of that kernel the hook does not rewrite | `RuntimeError` (launch / compile) |
| `NUMBUG_S4_XPOST=1` and the pipeliner output is not the shape the K-block formula assumes (loop bound, peeled-dot guards, K tile 128), or a sign-masked WMMA operand of an unexpected shape in the LLVM IR | `RuntimeError` at compile |
| unsupported kernel flag combinations (beta = 1 with output signs, masked K tail, K block != 128, sign flags without the C-neg compile, `NB_XPOST` without `NB_TS`) | compile-time `static_assert` |
| multi-process Scheme 2/3/4 run without a DP rank | one warning: every DP replica draws the same activation signs |
| Scheme 4 at dsv4up cluster > 1 | one log line per edge: the bits differ from cluster 1 |
| `EVICT_SAFE=1` lockstep finds an odd number of phase-shift barrier sites, or none in a plain / Scheme 1 kernel | Scheme 4 compile (odd count): `RuntimeError`; otherwise a warning |

Kernel tests that pass `NB_TS` directly, without `NUMBUG_SCHEME=s4`, bypass the host-side Scheme 4 checks. The freshness counter is host-only: a captured graph counts once, at capture. A graph replayed for many steps without `set_iteration()` is not detected.

## Exclusions

These stay in BF16 / FP32 and do not run as Scheme 4 FP8 GEMMs:
- `lm_head`;
- Gram / Newton–Schulz iterations (orthogonalizing optimizers);
- attention (QK^T, P·V) and the softmax row sums.

In these products, many small terms of one sign sit under one large term: the Gram diagonal, lm_head wgrad, P·V with channel means, aligned QK^T, and the row sum of a sharp softmax. There the rounding bias that the random signs remove in a linear layer has a persistent sign, and the scheme does not remove it.

## Eviction safety (`PRIMUS_TURBO_GEMM_EVICT_SAFE=1`)

`EVICT_SAFE=1` means cluster 1 plus lockstep:
- **Cluster 1** is also the canonical Scheme 4 tile map.
- **Lockstep** is an LLVM-IR rewrite that removes the warp-pipeline phase-shift barriers, so all 8 warps pass the same barriers; the bits do not change. Plain, Scheme 1 and Scheme 4 dsv4up / split kernels (one main loop) have two such sites at cluster 1, and lockstep removes them. The two-loop Scheme 4 perf controls (`NB_TS` 2 / 4, not used by `scheme2`) have none: their loop copies run without the phase shift, so all warps already pass the same unconditional barrier sequence and there is nothing to remove.

`EVICT_SAFE=1` is a mitigation that narrows the exposure to queue eviction (CWSR save / restore while TDM loads are in flight). Neither cluster 1 nor lockstep is immunity: silent tile corruption is still possible with both. The fixes are:
- on the kernel side, a `v_nop` after every TDM (replay mode) and duplicated TDMs with doubled waits (drop mode);
- a driver fix;
- avoiding evictions, e.g. with NUMA balancing off.

The issue affects plain, Scheme 1 and Scheme 4 alike. Scheme 4 adds no TDMs, but its kernels currently run longer.

## FNUZ formats

The sign flips are XORs with 0x80:
- In the OCP formats (`float8_e4m3fn`, `float8_e5m2`), 0x80 is -0.
- In the FNUZ formats (`float8_e4m3fnuz`, `float8_e5m2fnuz`), 0x80 is NaN, so flipping the sign of a zero would produce NaN.

The sign-scheme branches therefore refuse FNUZ operands.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `NUMBUG_SCHEME` | unset (plain) | `s1`, `s2`, `s3` or `s4` |
| `NUMBUG_SEED` | `0` | run seed of every key |
| `NUMBUG_DP_RANK` | `0` | DP rank folded into the activation-side keys (or `set_dp_rank`) |
| `NUMBUG_S3_DPKEY` | `1` | fold the DP rank into the activation-side keys |
| `NUMBUG_S3_WKEY` | `step` | weight-side keys per (step, forward position, pass), rank-independent |
| `NUMBUG_S4_MAX_LAUNCHES` | `100000` | Scheme 4 launches allowed between two `set_iteration()` calls |
| `NUMBUG_S4_ALLOW_STALE_SEED` | `0` | `1`: a stale seed warns once instead of raising |
| `NUMBUG_S4_GRAN` | `tile` | Scheme 4 σ granularity: `tile`, `call` or `step` (dense kernels only; part of the contract) |
| `NUMBUG_S4_XPOST` | `1` under `s4`, else `0` | `1` / `a`: grouped Scheme 4 sign XOR after the LDS read on the A fragment; `b`: on B; `0`: XOR at the load (all bit-identical) |
| `NUMBUG_S4_XPOST_VK` | `a` | variable-K wgrad fragment under `NUMBUG_S4_XPOST`: `a` (LHS) or `b` (RHS) (bit-identical) |
| `NUMBUG_ALLOW_UNINSTRUMENTED` | empty | comma list of entries allowed to run unsigned under a scheme (`gemm_fp4`, `grouped_gemm_fp4`, `mlp_fp4`, `grouped_mlp_fp4`, `gemm_mxfp4_gfx1250`, `mlp_mxfp4_gfx1250`, `a6w4`, `grouped_mlp_fp8`, `flash_attn_fp8`, `flash_attn_fp8_usp`) |
| `NUMBUG_TEST_MODE` | `0` | `1` allows the `NUMBUG_NEG_*` negative controls (unit tests only) |
| `PRIMUS_TURBO_GEMM_EVICT_SAFE` | `0` | `1`: cluster 1 (canonical Scheme 4 tile map) plus lockstep |
| `PRIMUS_TURBO_DSV4UP_CLUSTER` | `2` | preferred dsv4up cluster edge (part of the Scheme 4 contract) |
| `PRIMUS_TURBO_DSV4UP_SMALLTILE` | see `envs.py` | GEMMs routed to dsv4s (part of the Scheme 4 contract) |
