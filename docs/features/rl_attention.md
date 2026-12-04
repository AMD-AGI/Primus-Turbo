# RL attention (batch-invariant)

On-policy RL needs the trainer to recompute exactly the log-probabilities the rollout engine
sampled with. Ordinary attention kernels do not give that. The rollout runs paged decode and prefill
with batch-dependent tiling and split-KV, the trainer runs a different, dense kernel, and the two
round differently. RL attention runs one kernel family on both sides, Triton or (on gfx950) FlyDSL.
A token's forward output is **bitwise identical** whether it is computed in a rollout prefill, in a
rollout decode step, or in the training forward, and whatever else shares its batch.

Supported: bf16 / fp16, GQA / MQA, head dims up to 256, causal (bottom-right aligned), sliding
window, per-head attention sinks (with their gradient), packed variable-length sequences, a
vLLM-layout paged KV cache, and visibility masks. The backward is deterministic (no atomics).
Tested on MI355X (gfx950). The Triton kernels are derived from aiter's `unified_attention` and
one-kernel backward (MIT); the FlyDSL forward is forked from Turbo's gfx950 dual-wave flash-attention
forward (see [Backends](#backends)).

## Usage

Through the normal attention interface:

```python
from primus_turbo.pytorch.ops.attention import flash_attn_varlen_func
from primus_turbo.pytorch.ops.attention.rl_attention import create_block_mask

# training: forward + backward
out = flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                             causal=True, sink=sink, batch_invariant=True)

# rollout: paged KV cache [num_blocks, block_size, Hkv, D], forward only
out = flash_attn_varlen_func(q, k_cache, v_cache, cu_seqlens_q, None, max_seqlen_q, max_seqlen_k,
                             causal=True, sink=sink, block_table=block_table, seqused_k=seq_lens)
```

`flash_attn_func` and `flash_attn_varlen_func` run RL attention when any of `batch_invariant=True`,
`block_mask`, `kernel_options` or `block_table` is given, or when
`PRIMUS_TURBO_ATTN_BATCH_INVARIANT=1` is set. The environment switch reaches a trainer that calls
`flash_attn_*` from inside a framework. Without these, backend selection is unchanged.

- `causal=True` with `window_size=(left, 0)` is causal attention with a sliding window.
  `causal=False` is full attention over each sequence's keys.
- `sink` is a per-head logit.
- LSE comes back as `[B, Hq, Sq]` (dense) or `[Hq, total_q]` (varlen).
- Unsupported arguments raise: dropout, bias, ALiBi, `return_attn_probs`, right windows, and LSE on
  the paged path. `deterministic` has no effect, since the backward is always deterministic.

The same kernel has dedicated entry points: `rl_paged_attention_func` (rollout),
`rl_flash_attn_varlen_func` (THD) and `rl_flash_attn_func` (BSHD).

`rl_paged_attention_func(..., out=buf)` writes into a caller's buffer, as vLLM passes it:
`[rows, Hq, Dv]` or `[rows, Hq * Dv]` with `rows >= num_tokens`. Only the first `num_tokens` rows
are written (they must be contiguous); padded rows are left untouched, and the bits are those of
the call without `out`.

## Visibility masks

`create_block_mask(lo, hi)` gives each query token one contiguous, inclusive range of keys
`[lo, hi]` of its own sequence. Unlike `torch.nn.attention.flex_attention.create_block_mask`, it
takes the bounds directly, not a `mask_mod`. Bounds are **global key indices**: sequence `s` owns
keys `cu_seqlens_k[s] .. cu_seqlens_k[s+1]-1`. For a paged cache, `cu_seqlens_k` is the exclusive
cumulative sum of `seq_lens`, which each call derives on the device. With `i` the
global index of a query token:

| Mask | lo | hi |
|---|---|---|
| Causal | start of i's sequence | i |
| Bidirectional span (e.g. an image) | span start | span end |
| Sliding window of W keys | max(seq start, i - W + 1) | i |
| No keys (output 0) | hi + 1 | any |

To give bounds as positions in each token's own sequence (0 = its first key), pass the layout:
`create_block_mask(lo, hi, cu_seqlens_q=cu_q, seq_lens=seq_lens)` for a paged cache, or
`cu_seqlens_k=cu_k` for contiguous K/V. The mask converts them on the device (no host sync).

Masks hold no cached state: the window narrowing and the key starts of a paged cache are computed
on every call, so a HIP graph captures them and a replay follows the engine's in-place updates of
`seq_lens` and the bounds, and the calls work under `torch.inference_mode()` (whose tensors have no
version counter).

`create_block_mask(..., window_left=W)` narrows every row to `[max(lo, hi - W), hi]`. Keys
outside a row's interval are exact no-ops. Tiles are always walked in increasing key position, so a
mask never changes the order of additions. The backward skips work outside the intervals.
`mask.validate(cu_seqlens_q, cu_seqlens_k)` checks that no interval reaches outside its sequence.

## Kernel options

`kernel_options` (a dict, as in FlexAttention) sets kernel parameters per call.
`PRIMUS_TURBO_RL_ATTN_KERNEL_OPTIONS="KEY=VALUE,..."` sets process-wide defaults, and a call
overrides them key by key. 0 or `auto` means the default.

| Key | Changes bits | Meaning |
|---|---|---|
| `TILE_SIZE` | yes | KV tile per inner step (default 64, 32 for D > 128) |
| `SEGMENT_SIZE` | yes | KV segment length, the split-KV unit (default 1024) |
| `BACKEND` | yes | `TRITON` (default) or `FLYDSL` (gfx950), see [Backends](#backends) |
| `SCORE_SCALE` | yes | FLYDSL: `fp32` (default) scales each score in fp32 after the QK MFMA (max error vs fp32 0.015 on logits in the hundreds); `bf16` pre-scales Q in bf16 as Turbo's stock FlyDSL forward does: up to ~1 off on such logits, and on MI355X only 3-5% faster at D=128 (training forward and prefill; decode unchanged) and 0-5% slower at D=64, since the segment state dominates. TRITON takes `fp32` only |
| `MODE` | no | `auto`, `fused` (one pass) or `split` (split-KV + reduce) |
| `SPLIT_PROGRAMS` | no | `FLYDSL`: split-KV programs per (sequence, query block, KV head). 0: about 8 programs per CU from the batch, and at least `max_seqlen_k / SEGMENT_SIZE / 8`. Each program walks a run of `ceil(segments / programs)` of its sequence's own segments, computed on the GPU, so a HIP graph captured at a graph-safe `max_seqlen_k` still splits a short context finely |
| `PACK` | no | `FLYDSL`: `auto`, `on` or `off`, rows as (token, head) of one query group |
| `WAVE_ROWS` | no (*) | `FLYDSL`: rows per wave, 16 (default, 16x16x32 MFMAs) or 32 (32x32x16, opt-in) |
| `BLOCK_M`, `num_warps`, `num_stages`, `waves_per_eu` | no | Schedule only |

(*) `WAVE_ROWS` 16 and 32 gave identical bits on MI355X in every test (bf16 16x16x32 and 32x32x16 MFMA
chains, including adversarial inputs, and the full test suite run with each); 32 is an opt-in whose bit
equality rests on that measurement. 16 rows cut the FLYDSL decode geomean 6% (64 x 4k 241 -> 226 us,
32 x 32k 819 -> 784 us) and cost 2-6% on the training forward (Llama-3-8B 8 x 4096: 1.43 -> 1.48 ms;
forward + backward +0.4%).

**Keys that change bits must be identical in the rollout and the training process**; setting the
same environment variable in both is the simplest way. The others may differ per call and per
process. `num_warps` is clamped to `BLOCK_M / 16` when `BLOCK_M > 16`, because warps that also
split the columns of the score tile change the bits. The backward uses its own fixed configuration.
Two more options set training accuracy, not the forward output's bits:

| Key | Bits change | Meaning |
|---|---|---|
| `LSE` | no | FLYDSL training forward: `fast` (default) takes the LSE from the row sum of the bf16-rounded probabilities (up to ~1.5e-3 off); `exact` also keeps an fp32 row sum for it (~6e-6), +2-4% forward time, same output bits. Needed for dsink within 1e-4 on FLYDSL (with `DSINK=exact`). TRITON's LSE is always exact |
| `DSINK` | no | backward with sinks on the FlyDSL backward (below): `fast` (default) takes dsink from the bf16 output (~1e-3 relative error vs fp32), `exact` recomputes each row's dO . O in fp32 (~1e-6, one extra pass costing about a forward); the Triton backward is always exact |

### Backward routing

The backward only has to be deterministic, not match another call's bits, so it does not follow
`BACKEND`. On gfx950, causal or windowed training calls without a mask run Turbo's deterministic
FlyDSL varlen backward (the one `flash_attn_varlen_func` uses), in its limits: bf16, D 64 / 128,
power-of-two GQA group, `Hq * D` a multiple of 128, windows of at least 64 keys, `softmax_scale`
1/sqrt(D). dsink then comes from a separate fixed-order pass (`DSINK`). Calls with a mask, and
everything else, run the Triton RL backward. MI355X, bf16, fwd + bwd in ms:

| Case | Turbo default | TRITON before / after | FLYDSL before / after |
|---|---|---|---|
| llama3-8b TP4, 1 x 32768 | 8.6 | 19.5 / 10.4 | 18.6 / 9.3 |
| llama3-8b TP4, 16 x 2048 | 0.95 | 1.74 / 0.97 | 1.74 / 0.96 |
| gpt-oss-120b TP2 (window 128, sinks), 1 x 32768, `DSINK` fast / exact | 0.60 | 1.63 / 0.67 / 0.76 | 1.60 / 0.65 / 0.74 |

Calls with a mask keep the Triton RL backward: Turbo's FlyDSL dK/dV kernel is causal-only (its
ragged path derives each row's band from the diagonal), so visibility intervals would need a new
kernel. FLYDSL forward, fwd + bwd in ms, without a mask / the same causal attention as a mask /
an image-span mask: llama3-8b TP4 1 x 32768 9.6 / 22.3 / 22.4, 16 x 2048 0.96 / 2.11 / 2.37;
gpt-oss-120b TP2 1 x 32768 0.65 / 1.41.

### Decode under HIP graphs

A serving engine captures decode once and replays it at every context length, so it passes a
graph-safe `max_seqlen_k` (the model's maximum length). The output bits never depend on it, and
the time hardly does: FLYDSL split decode launches a fixed number of programs per (sequence, KV
head) and computes each program's run of segments from the sequence's own length on the GPU, and
the merge reads only the sequence's own segments; TRITON split programs past a sequence's keys exit
at once, and the segment count is a runtime argument, so new lengths do not recompile. Measured on
MI355X (Llama-3 8B heads, graph captured at `max_seqlen_k` = 128k vs at the real context, from
`bench_rl_attention.py --phase decode-graph`): FLYDSL within 1 %, TRITON within 16 % (empty
programs) at 4k context.

### Tuning the schedule

The defaults are measured on MI355X for common model shapes. For other shapes, tune the schedule
keys offline for the settings you run:

```bash
python benchmark/ops/training/tune_rl_attention.py --phase decode prefill train \
    --model llama3-8b --backend TRITON FLYDSL [--case BATCH,CTX[,Q_LEN] ...] [--tp-size N] -o tuned.json
```

For each setting and backend it searches `MODE`, `BLOCK_M`, `num_warps`, `num_stages`,
`waves_per_eu`, `SPLIT_PROGRAMS` and `PACK` (coordinate descent; `--exhaustive` times the full grid),
keeps only candidates whose output is **bitwise equal to the default schedule's**, and prints the
fastest as a `kernel_options` string. It needs a 3% gain (`--min-gain`) to leave a default.
`TILE_SIZE` and `SEGMENT_SIZE` change bits, so they are not searched; pass the values your training
process uses with `--tile-size` / `--segment-size`. Training settings tune the forward only.
The search is also available in Python as
`primus_turbo.pytorch.ops.attention.rl_attention_tune.tune(run, search_space(backend, max_seqlen_q))`,
where `run(options)` makes the call.

## Backends

The two backends implement the same contract but give different bits, so **rollout and training must
use the same `BACKEND`**. A backend whose forward cannot take a call raises; there is no silent
fallback and no per-shape auto-tuning across backends. (The backward does not follow `BACKEND`; see
[Backward routing](#backward-routing).)

| | TRITON | FLYDSL |
|---|---|---|
| Hardware | any ROCm GPU Triton supports | gfx950 (MI350 / MI355) |
| dtypes, head size | bf16 / fp16, D <= 256 | bf16, D = 64 or 128, `softmax_scale` = 1/sqrt(D) |
| Paged cache | any page size | pages that are multiples of 64 |
| Strided Q / K / V | any strides | read in place when each token's heads are packed (head stride D, unit last stride; e.g. slices of a fused QKV projection) and K, V share a token stride; other layouts are copied |
| Masks, window, sinks, varlen, GQA | yes | yes |
| Split-KV (`MODE=auto`: decode with a small grid; prefill chunks below one fused program per CU, no window, at most 8 query heads) | yes (`SEGMENT_SIZE`) | yes (`SEGMENT_SIZE`, see [the segment cost](#known-issue-cost-of-segments-on-flydsl)) |
| Backward | deterministic; on gfx950 Turbo's FlyDSL varlen backward for unmasked causal / windowed calls, else the Triton RL backward ([routing](#backward-routing)) | the same |
| Options used | all but `SPLIT_PROGRAMS` / `PACK` / `WAVE_ROWS`; `SCORE_SCALE` must be `fp32`; `LSE` has no effect (always exact) | `SEGMENT_SIZE` (a multiple of 64), `BLOCK_M` (64 / 128), `MODE`, `waves_per_eu`, `SPLIT_PROGRAMS`, `PACK`, `WAVE_ROWS`, `SCORE_SCALE`, `LSE`; `TILE_SIZE` must be 0 or 64; `num_warps` / `num_stages` are ignored |
| `DSINK` | applies when the FlyDSL backward runs (both backends) | the same |

**FLYDSL** (`primus_turbo/flydsl/attention/rl_attention_fwd.py`, helpers in
`primus_turbo/flydsl/utils/rl_attn_helper.py`) is a fork of the dual-wave, software-pipelined gfx950
forward. The stock kernel is batch invariant across batch composition, but not across prefill,
chunked prefill and decode: its lazy rescale moves the reference of every row in a wave when any row
outruns its own, so a row's bits depend on which rows share its wave (measured on MI355X once the
rescale fires, and with a sliding window even on random inputs). The fork changes:

- **Per-row rescale.** The rebase stays a wave-uniform branch, but rows that did not outrun their own
  reference take an exact identity (shift 0, rescale 1). The D <= 64 score bound, computed over the
  whole packed K, is off.
- **fp32 score scaling.** Q stays unscaled in bf16 and each score is
  `fma(q.k, log2(e) * softmax_scale, -reference)` in fp32. The stock kernel rounds the pre-scaled Q
  to bf16, which moves logits in the hundreds by whole units: max error vs fp32 was 0.15-1.2 on such
  inputs, against 0.015 now (the Triton kernel's level). It costs one fma per score: 3-5% at D=128
  in the current build (`SCORE_SCALE=bf16` selects the stock scoring instead; see
  [the remaining gaps](#what-the-contract-costs-and-what-is-left) for why the per-tile rescale,
  not the scoring, is the main difference to the stock forward).
- **Visibility intervals.** A workgroup walks its rows' tile range with the windowed pipeline; tiles
  every row of a wave sees entirely skip the mask. Causal and window attention are converted to
  intervals for everything but plain causal self-attention, and the two paths give the same bits.
- **Paged cache.** Each 64-key tile lies in one page: one block-table lookup per tile, with a buffer
  descriptor sized to the keys below the sequence length, so unused cache slots are never read.
- **Packed decode rows.** With at most 16 query tokens per sequence, a workgroup's rows are
  (token, head) pairs of one query group, so each K/V tile is read once per KV head.
- **Fixed segments and split-KV.** When a sequence has more keys than `SEGMENT_SIZE`, each row's
  state restarts at every fixed absolute segment and is merged, in order and with exact IEEE
  arithmetic, into an outer state carried beside it. Decode, or a prefill chunk (one query head per
  workgroup), with too few workgroups for the GPU then runs split programs over runs of segments
  and merges the partial states in a second launch with the same
  arithmetic and the same normalize / store code, so the bits equal the training forward's. Rows
  whose keys fit in one segment are unchanged (merging into an empty state is exact).
- **Packed decode loads.** Paged K / V of packed decode builds are loaded non-temporally (`sc0 nt`,
  as Triton's `.cg`; decode reads each key once) and programs launch sequence-major, so the
  workgroups in flight read different sequences instead of the KV heads of the same rows. Measured
  with loads-only / compute-only probe builds, decode is bound by the K / V loads, and these two cut
  it 10-28% (64 x 4k 226 -> 172 us).
- Visibility metadata (key starts, intervals, per-32-row bounds) is computed per call in one Triton
  launch (`rl_metadata_kernel`); there is no cache keyed on activation tensors.

Earlier speed measurement, before the backward routing, the prefill split and the segment-restart
change (current numbers: [Performance compared with non-invariant kernels](#performance-compared-with-non-invariant-kernels)).
MI355X, bf16, TP 1, warm caches, `benchmark/ops/training/bench_rl_attention.py`; "turbo" is the
default, not batch-invariant `flash_attn_varlen_func` backend; SEGMENT_SIZE 1024, so every case below
except the 4k decodes of short contexts runs the segmented FLYDSL build:

| Case | aiter / turbo | TRITON | FLYDSL |
|---|---|---|---|
| Training fwd, Llama-3-8B 8 x 4096 | 1.03 ms | 1.67 ms | 1.48 ms |
| Training fwd + bwd, same | 6.06 ms | 10.19 ms | 9.98 ms |
| Training fwd, Qwen3-32B 2 x 16384 | 6.97 ms | 12.28 ms | 10.64 ms |
| Prefill 2048 on 16k, Llama-3-8B | 550 us | 793 us | 815 us |
| Decode 1 x 4k, Llama-3-8B | 67 us | 73 us | 59 us |
| Decode 64 x 4k, Llama-3-8B | 175 us | 175 us | 172 us |
| Decode 1 x 32k, Llama-3-8B | 67 us | 74 us | 59 us |
| Decode 8 x 32k, Llama-3-8B | 179 us | 195 us | 195 us |
| Decode 1 x 512k, Llama-3-8B | 335 us | 468 us | 543 us |
| Decode 8 x 128k, Llama-3-8B | 678 us | 722 us | 776 us |
| Decode 32 x 512k, Llama-3-8B | 10377 us | 10568 us | 10741 us |
| Decode 8 x 4k, GPT-OSS-120B (window 128, sinks) | | 43 us | 45 us |

### Known issue: cost of segments on FLYDSL

Split-KV decode has to give the same bits as the training forward, so the training and prefill
kernel must compute the same per-segment partial states and merge them in the same order, rather
than run one online softmax across the whole sequence (the two round differently). It therefore
carries a second, outer softmax state per row, about 64 more registers per lane at D=128 (32 at
D=64), in a kernel tuned to just fit its register budget. Measured on MI355X, for launches with a
sequence longer than `SEGMENT_SIZE` (shorter ones run the unsegmented build, with the same bits):

| | Without segments | With segments |
|---|---|---|
| Training fwd, D=128, 8 x 4096 | 1.08 ms | 1.43 ms (+32%; at 2 waves / SIMD and 128-row blocks it was +68%) |
| Training fwd, D=64, 8 x 4096 | 1.24 ms | 1.38 ms (+11%) |
| Prefill 2048 on 16k, D=128 | 562 us | 862 us (+53%) |
| Packed decode 64 x 4k, D=128 | 229 us | 240 us (+5%) |

The segment length does not matter (16 or 32 tiles cost the same); the cost is the extra live state.
Register use from the compiler's ISA metadata (`FLYDSL_DUMP_IR=1 FLYDSL_DEBUG_DUMP_ASM=1`, then
`.vgpr_count` / `.agpr_count` / `.vgpr_spill_count` in `15_final_isa.s`; on gfx950 VGPRs and AGPRs
share a 512-entry pool per SIMD lane, so waves per SIMD = 512 / (VGPR + AGPR), capped by
`waves_per_eu`):

| Build | VGPR | AGPR | Spilled VGPRs (scratch) | LDS | Waves / SIMD |
|---|---|---|---|---|---|
| D=128 stock FlyDSL forward (32-row waves) | 230 | 0 | 0 | 68 KB | 2 |
| D=128 RL, 32-row waves | 250 | 0 | 0 | 68 KB | 2 |
| D=128 RL + segments, 32-row waves, 2 waves, 128-row blocks | 256 (cap) | 0 | 46 (188 B) | 68 KB | 2 |
| D=128 RL + segments, 32-row waves, 1 wave, 64-row blocks | 300 | 44 | 0 | 68 KB | 1 |
| D=128 RL + segments, 16-row waves (default) | 174 | 0 | 0 | 68 KB | 2 |
| D=64 stock / RL / RL + segments (32-row waves) | 150 / 170 / 200 | 0 | 0 | 34 KB | 2 |
| D=64 RL + segments, 16-row waves (default) | 124 | 0 | 0 | 34 KB | 2 |

With 32-row waves the D=128 segment cost was a register spill at 2 waves per SIMD (+68%) or half the
occupancy (+32%). The default 16-row waves (16x16x32 MFMAs) fit 2 waves per SIMD without spills, so
what the segments still cost is the merge work, and since the restart branch no longer selects
every register on every tile, little of that. The training forward is now within 2% of Turbo's
stock forward at D=64 and 1.34x at D=128 (llama3-8b TP4 1 x 32768: 2.40 vs 1.79 ms), set by the
per-tile exact rescale ([below](#what-the-contract-costs-and-what-is-left)). Further ideas, not tried:

- **Outer state in LDS.** It is only touched at segment boundaries (every 16 tiles), so it could live
  in shared memory instead of registers: about 64 KB per 256-thread workgroup on top of the 68 KB the
  D=128 kernel uses, so a 160 KB CU would hold one workgroup; the gain over the current one wave per
  SIMD is uncertain. Fewer rows per workgroup shrink it proportionally.
- **Outer state in AGPRs.** Pin it to the accumulation registers, which the pipeline uses less, so it
  does not compete with the score and P registers.
- **Larger `SEGMENT_SIZE`.** Fewer launches pay at all (e.g. 4096: training on sequences up to 4k is
  unaffected), at the price of less decode parallelism for long contexts.
- **Segment-parallel prefill** (done for short chunks: `MODE=auto` splits a prefill chunk with fewer
  workgroups than CUs, see [below](#performance-compared-with-non-invariant-kernels)).
- **Block-table prefetch** for the paged path (+14% on D=128 prefill, independent of segments).

## Performance compared with non-invariant kernels

Where RL attention stands against aiter's `unified_attention` (rollout) and Turbo's default
`flash_attn_varlen_func` (training), neither of which is batch invariant. MI355X, bf16, Triton 3.9;
rollout timed with cold caches (`bench_rl_attention.py --suite`: K / V several times the on-die
caches, one HIP graph replaying calls on disjoint pages); Llama-3 8B at TP 4 (8 query / 2 KV heads,
D 128) unless noted.

| Case | Reference | TRITON | FLYDSL |
|---|---|---|---|
| Decode B 1, 4096 keys, page 64 / 128 | aiter ~7 us | ~50 / ~25 us | ~42 / ~42 us |
| Decode B 24, 10000 keys | aiter 48 us | 57 us | 56 us |
| Prefill chunk 2048 ending at 32768 keys | aiter 302 us | 515 us | 690 us |
| Prefill chunk 8192 ending at 32768 keys | aiter 1020 us | 1498 us | 1629 us |
| Training forward 1 x 32768 | Turbo 1.79 ms | 3.5 ms | 2.40 ms (`SCORE_SCALE=bf16`: 2.30) |
| Training forward + backward 1 x 32768 | Turbo 8.6 ms | 10.4 ms | 9.3 ms |
| Training forward + backward, gpt-oss-120b TP 2 (window 128, sinks), `DSINK` fast / exact | Turbo 0.60 ms | 0.67 / 0.76 ms | 0.65 / 0.74 ms |

Large-batch decode and short-document training are at parity or faster (training 40 x 819: 0.142 vs
0.175 ms forward).

### What the contract costs, and what is left

Rollout and training must give the same bits per token, so the reduction order over the keys may
depend on nothing but the token's own keys. That rules out the main tricks of the reference kernels:

- **Fixed key segments.** aiter sizes its split-KV segments from the batch's lengths on the device;
  here segments are a fixed `SEGMENT_SIZE` (1024 keys), and every launch with longer sequences,
  training included, merges per segment. A small decode batch therefore gets few programs, each
  walking up to 16 tiles in order (B 1 at 4096 keys: 8 programs on 256 CUs). FLYDSL also pays for
  the merge state in registers ([above](#known-issue-cost-of-segments-on-flydsl)).
- **No lazy rescale.** The accumulator is rescaled on every tile in a fixed way; the reference
  kernels skip it when a wave's maximum did not move, which is wave-dependent.
- **Fixed tile and MFMA shape.** `TILE_SIZE` and, in TRITON, the MFMA shape fix the summation order
  (`matrix_instr_nonkdim=32` changes the bits in TRITON because it moves the row reductions' lane
  order), so they cannot be tuned per call.

The remaining gaps, and what each would take:

- **Small-batch decode.** TRITON with 64-key pages is 2x its 128-key time; the same work under a
  different loop structure ran B 1 at 32 us instead of 50, so it is the compiled schedule, not the
  arithmetic (open). FLYDSL's ~42 us is its two launches (split programs and merge, ~21 us each).
  Below that, per-tile latency over 16 serial tiles: prefetching a segment's page ids, or a smaller
  default `SEGMENT_SIZE` (bit-changing default; more merges in training).
- **Prefill, per tile.** Split-KV now covers short chunks (below one fused program per CU, no window,
  at most 8 query heads; chunk 2048 at 32768: TRITON 815 -> 515 us, FLYDSL 967 -> 690). At full
  occupancy the TRITON loop is bound by softmax VALU work (per 64-key tile and wave: 32 MFMAs against
  ~17 exponentials and ~38 packed fp32 operations), with tiles that every row sees already unmasked.
  Closing it needs per-wave control Triton does not expose (a Gluon forward).
- **Training forward.** At D=64 FLYDSL equals Turbo's stock forward (gpt-oss TP 2: 184 vs 188 us);
  at D=128 it is 1.34x (2.40 vs 1.79 ms). Both fit 2 waves per SIMD without spills (174 / 230
  VGPRs); the difference is VALU work per tile: per two 64-key tiles, 104 fp32 multiplies and 61
  adds against 34 and 18 (stock rescales lazily, inside a rarely taken branch; RL rescales every row
  exactly, per tile, for batch invariance), plus 18 selects. fp32 score scaling adds 3-5% at D=128,
  which `SCORE_SCALE=bf16` gives back; at D=64 bf16 scoring is 1-4% slower (the QK MFMAs then wait
  on the reference that seeds them, and the per-score fma no longer fills their latency).
- **Training backward.** Unmasked causal / windowed calls run Turbo's own deterministic FlyDSL
  backward ([routing](#backward-routing)), so the backward matches the reference; calls with a mask
  (per-token visibility) run the Triton RL backward, about 2.4x slower. dsink with `DSINK=exact`
  costs one more pass (~0.15 ms on gpt-oss TP 2, 32k tokens).
- **Masked rollout calls** pay a fixed ~7 us at small batch for the visibility metadata launch.
- **Split reduce.** The fp32 per-segment partials (query heads x segments x D per token) cost 46-76
  us of a 530-665 us split prefill, and are why split loses with 16+ query heads or a window.

## How the invariance is achieved (TRITON)

A row's result depends only on the order of its floating-point reductions. The kernels fix that
order per model and make everything else a pure scheduling choice:

- **Fixed reduction order.** Keys are reduced in tiles of `TILE_SIZE`, in increasing absolute
  position, inside fixed absolute segments of `SEGMENT_SIZE`. Segments are merged in order. Nothing
  depends on the batch: upstream sizes segments from the batch.
- **One code path for every mode.** The fused kernel walks the segments itself. The split kernel
  computes one segment per program and a reduce kernel merges them in the same order. Both run the
  same `@triton.jit` tile, merge, sink and epilogue helpers.
- **Masking that cannot reorder.** The running max stays `-inf` until a row sees a key (upstream
  resets it to 0, which made a fully masked leading tile round differently depending on block
  grouping). Masks apply per element on the absolute tile grid. Sinks fold once after all keys.
- **Paged = contiguous.** Contiguous K/V is read through the same kernels with page size 1, and key
  loads are always masked by sequence length.

## Testing methodology

Tests live in `tests/pytorch/ops/test_rl_attention.py` (Triton backend) and
`tests/pytorch/ops/test_rl_attention_flydsl.py` (FlyDSL backend, gfx950; every comparison stays within
the backend), with an fp32 reference in `tests/pytorch/ref/rl_attention_ref.py`:

```bash
pytest tests/pytorch/ops/test_rl_attention.py tests/pytorch/ops/test_rl_attention_flydsl.py
```

### Two kinds of checks

- **Accuracy** compares against the fp32 PyTorch reference with `torch.testing.assert_close`:
  atol / rtol 2e-2 for outputs, 5e-2 for gradients. This shows the kernel computes attention
  correctly.
- **Bitwise invariance** compares two kernel results with `torch.equal(a.view(torch.int16),
  b.view(torch.int16))`. Every bit must match, with no tolerance; this is the RL guarantee itself. A
  tolerance would hide exactly the 1-ulp differences that break on-policy RL.

### Inputs chosen to expose differences

- **Shapes that stress tile edges.** Most tests use sequence lengths `[1, 77, 300, 129]`. 1 behaves
  like decode; the others end partway through a KV tile, so the masked last tile is always
  exercised. Head shapes `(Hq, Hkv, D)` cover GQA ratios 1-8, a group size that is not a power of
  two (6:2), and D = 64 / 128 / 256.
- **Short segments.** A fixture sets `SEGMENT_SIZE=128` through
  `PRIMUS_TURBO_RL_ATTN_KERNEL_OPTIONS`, as a deployment would, so split-KV and multi-segment fused
  passes happen at test sizes.
- **Adversarial paged caches.** K/V are scattered into a cache with shuffled physical blocks (page
  sizes 1, 16, 64). Unused slots hold large garbage (about 100x), so a missing key mask shows up
  immediately.
- **Masks that mix every case.** Generated masks combine bidirectional image spans inside causal
  sequences, random non-causal ranges, and empty rows, which must output exactly zero.
- **Seeded data.** Inputs come from seeded CPU generators, so failures reproduce.

### Bitwise invariance (the RL guarantees)

Each test changes one thing a token's result must not depend on, and requires identical bits:

| Guarantee | Test | What varies |
|---|---|---|
| Layout | `test_paged_split_fused_contiguous_bitwise`, `test_visibility_paged_split_fused_bitwise` | Paged cache (each page size) vs contiguous K/V; split-KV vs fused |
| Launch | `test_launch_invariance` | 16 (`BLOCK_M`, `num_warps`) launches given through `kernel_options`, with and without masks |
| Schedule (FLYDSL) | `test_schedule_knobs_do_not_change_bits` | `BLOCK_M`, `waves_per_eu`, `MODE`, `SPLIT_PROGRAMS`, `PACK` on training, decode and a 37-token chunk |
| Batch | `test_batch_invariance`, `test_visibility_batch_invariance` | A 200-token sequence alone vs packed among others (`[1, 5]`, `[333, 64, 17]`, six of 129), with masks and sinks |
| Mask form | `test_causal_intervals_equal_builtin` | Causal / sliding window as `[lo, hi]` intervals vs the built-in masks |
| Split prefill (FLYDSL) | `test_schedule_knobs_do_not_change_bits`, `test_masked_prefill_split_matches_training` | Prefill chunks split across programs (`MODE=split`, `SPLIT_PROGRAMS`, block sizes, both wave layouts), masked multi-sequence chunks |
| Score scaling (FLYDSL) | `test_bf16_score_scale` | `SCORE_SCALE=bf16`: its own rollout (chunked and split prefill, decode alone / packed / split) vs its training forward; differs from `fp32` |
| Rollout vs training | `test_causal_rollout_matches_training`, `test_visibility_rollout_matches_training`, `test_flash_attn_varlen_func_paged_rollout_matches_training` | See below |
| Options route | `test_env_options_and_per_call_override` | The same options through the environment vs per call (and a different `TILE_SIZE` must change the bits) |
| Interface | `test_flash_attn_*_routes_to_rl_kernel`, `test_env_switch_routes_flash_attn` | `flash_attn_*` vs the `rl_*` entry points |
| Triton release | `test_rl_attention_triton_versions.py` | The layout, launch, batch, graph-replay and rollout-vs-training tests above, under Triton 3.7, 3.8 and 3.9 (the running release excepted), each installed into a cache directory and run in a child process; skipped without network |

Bit equality across launches is a property of the generated code, so the TRITON kernels leave no
choice to the compiler: they compile with `enable_fp_fusion=False` and write every fused
multiply-add as `tl.fma`. With fusion on, Triton 3.7 / 3.8 fused a different product of the segment
merge `L * ca + l * cb` for some launch shapes (e.g. `BLOCK_M=32, num_warps=1`), and split, paged
and other launches lost bit equality with the training forward. The cost was within noise (MI355X,
Llama-3 8B heads: decode and training forward within run-to-run variation).

The **rollout-vs-training** tests simulate an RL step end to end at the kernel level:

1. **Training side:** one varlen forward over the whole sequence (prompt + response).
2. **Rollout side:** the prompt is prefilled into a paged cache, either all at once or in 37-token
   chunks (chunked prefill). The response is then decoded one token per step. Every step is batched
   with another sequence that is also decoding, so tile and program assignment differ from training.
   Each step runs in both `fused` and `split` mode.
3. **Check:** every rollout token's output equals the training output at the same position, bit for
   bit.

They run with causal masks (each window and page size), with a bidirectional image span in the
prompt plus sinks, and with both sides going through `flash_attn_varlen_func`.

### Backward

The backward never has to match inference. It must be correct and deterministic:

- dq / dk / dv / dsink match the fp32 reference's autograd, for causal, windowed, masked and sink
  cases, through both backwards (masked packs and the same packs without a mask); dsink within 1e-4
  relative L2 error with `DSINK=exact` (FLYDSL also `LSE=exact`), 1e-2 with `fast`.
- `LSE=exact` (FLYDSL) gives the same output bits as `fast` and an LSE within 2e-5 of an fp64
  reference (`test_exact_lse`).
- Two runs give bitwise-identical gradients.
- Short intervals scattered over long sequences check that the pruned walks skip only work that
  does not matter.

### Error handling

Unknown or malformed kernel options, unsupported arguments, a paged `block_table` without
`seqused_k`, and masks reaching outside their sequence all raise `ValueError`.

### Not covered

These tests check invariance at the kernel level. End-to-end on-policy matching also needs every
other op in the model (GEMMs, norms, and tensor-parallel all-reduces) to be batch invariant and
identical between the engine and the trainer, and the engine must call this kernel with the same
bit-changing options.
