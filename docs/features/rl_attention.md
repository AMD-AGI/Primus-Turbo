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
| `SCORE_SCALE` | yes | FLYDSL: `fp32` (default) scales scores in fp32 after the QK MFMA; `bf16` pre-scales Q in bf16 as the stock FlyDSL forward does: 3-5% faster at D=128, less accurate on logits in the hundreds. TRITON: `fp32` only |
| `MODE` | no | `auto`, `fused` (one pass) or `split` (split-KV + reduce) |
| `SPLIT_PROGRAMS` | no | `FLYDSL`: split-KV programs per (sequence, query block, head); 0 = about 8 per CU. Each walks a run of its sequence's own segments, computed on the GPU |
| `PACK` | no | `FLYDSL`: `auto`, `on` or `off`, rows as (token, head) of one query group |
| `WAVE_ROWS` | no (*) | `FLYDSL`: rows per wave, 16 (default, 16x16x32 MFMAs) or 32 (32x32x16, opt-in) |
| `BLOCK_M`, `num_warps`, `num_stages`, `waves_per_eu` | no | Schedule only |

(*) `WAVE_ROWS` 16 and 32 gave identical bits in every test on MI355X (MFMA chains with the same k
order); 32 is an opt-in whose bit equality rests on that measurement.

**Keys that change bits must be identical in the rollout and the training process**; setting the
same environment variable in both is the simplest way. The others may differ per call and per
process. `num_warps` is clamped to `BLOCK_M / 16` when `BLOCK_M > 16`, because warps that also
split the columns of the score tile change the bits. The backward uses its own fixed configuration.
Two more options set training accuracy, not the forward output's bits:

| Key | Bits change | Meaning |
|---|---|---|
| `LSE` | no | FLYDSL training forward: `fast` (default) LSE from the bf16-rounded row sum (~1.5e-3 off); `exact` adds an fp32 row sum (~6e-6, +2-4%). TRITON is always exact |
| `DSINK` | no | FlyDSL backward with sinks: `fast` (default) dsink from the bf16 output (~1e-3); `exact` recomputes dO . O in fp32 (~1e-6, about one more forward). For dsink within 1e-4 on FLYDSL use both `exact` |

### Backward routing

The backward only has to be deterministic, not match another call's bits, so it does not follow
`BACKEND`. On gfx950, causal or windowed training calls without a mask run Turbo's deterministic
FlyDSL varlen backward (the one `flash_attn_varlen_func` uses), in its limits: bf16, D 64 / 128,
power-of-two GQA group, `Hq * D` a multiple of 128, windows of at least 64 keys, `softmax_scale`
1/sqrt(D). dsink then comes from a separate fixed-order pass (`DSINK`). Calls with a mask, and
everything else, run the Triton RL backward: Turbo's FlyDSL backward is causal-only, so intervals
would need a new kernel. llama3-8b TP4 1 x 32768, fwd + bwd: 9.3 ms (FLYDSL) vs Turbo's 8.6 without
a mask, 22.3 ms with one.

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

### torch.compile

`rl_paged_attention_func` (with or without `out=` and a mask built in the graph),
`rl_flash_attn_varlen_func` / `rl_flash_attn_func` (forward and backward) and `create_block_mask`
trace under `torch.compile(fullgraph=True)` without graph breaks and give the eager bits, and the
compiled decode captures in a HIP graph. The kernels are custom ops; a sequence-position mask is one
Triton launch.

### Tuning the schedule

The defaults are measured on MI355X for common model shapes. For other shapes, tune the schedule
keys offline for the settings you run:

```bash
python benchmark/ops/training/tune_rl_attention.py --phase decode prefill train \
    --model llama3-8b --backend TRITON FLYDSL [--case BATCH,CTX[,Q_LEN] ...] [--tp-size N] -o tuned.json
```

`--model` takes a model name (optionally `-tpN` for one GPU's heads under tensor parallelism N) or
your own head shape as `hqH-hkvK-dD[-wW][-sinks]`, e.g. `--model hq48-hkv8-d128 hq64-hkv4-d64-w128-sinks`
(query heads, KV heads, head size, sliding window, attention sinks); the benchmark takes the same.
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
| Split-KV (`MODE=auto`: decode with a small grid; prefill chunks below one fused program per CU, no window, at most 8 query heads) | yes (`SEGMENT_SIZE`) | yes (`SEGMENT_SIZE`, see [Segments on FLYDSL](#segments-on-flydsl)) |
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
  inputs, against 0.015 now (the Triton kernel's level), for one fma per score (3-5% at D=128;
  `SCORE_SCALE=bf16` selects the stock scoring).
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
  workgroups in flight read different sequences instead of the KV heads of the same rows (decode is
  bound by these loads; 10-28% faster).
- Visibility metadata (key starts, intervals, per-32-row bounds) is computed per call in one Triton
  launch (`rl_metadata_kernel`); there is no cache keyed on activation tensors.

### Segments on FLYDSL

To match split-KV decode, the training and prefill forward reduce fixed segments and merge them in
order, carrying a second (outer) softmax state per row. With the default 16-row waves this fits 2
waves per SIMD without spills (D=128: 174 VGPRs; D=64: 124; read from the ISA metadata with
`FLYDSL_DUMP_IR=1 FLYDSL_DEBUG_DUMP_ASM=1`, `.vgpr_count` in `15_final_isa.s`); with 32-row waves it
spilled or halved occupancy (+32-68% at D=128). Rows whose keys fit in one segment run the
unsegmented path with the same bits. Ideas not tried: the outer state in LDS or AGPRs, a larger
`SEGMENT_SIZE` (fewer launches pay, less decode parallelism), block-table prefetch for paged prefill.

## Performance compared with non-invariant kernels

Where RL attention stands against aiter's `unified_attention` (rollout) and Turbo's default
`flash_attn_varlen_func` (training), neither of which is batch invariant. MI355X, bf16, Triton 3.9;
rollout timed with cold caches (`bench_rl_attention.py --suite`: K / V several times the on-die
caches, one HIP graph replaying calls on disjoint pages); Llama-3 8B at TP 4 (8 query / 2 KV heads,
D 128) unless noted.

| Case | Reference | TRITON | FLYDSL |
|---|---|---|---|
| Decode B 1, 4096 keys, page 64 / 128 | aiter ~7 us | ~26 / ~25 us | ~41 / ~41 us |
| Decode B 24, 10000 keys | aiter 48 us | 57 us | 56 us |
| Prefill chunk 2048 ending at 32768 keys | aiter 302 us | 515 us | 690 us |
| Prefill chunk 8192 ending at 32768 keys | aiter 1020 us | 1498 us | 1629 us |
| Training forward 1 x 32768 | Turbo 1.79 ms | 3.5 ms | 2.40 ms (`SCORE_SCALE=bf16`: 2.30) |
| Training forward + backward 1 x 32768 | Turbo 8.6 ms | 10.4 ms | 9.3 ms |
| Training forward + backward, gpt-oss-120b TP 2 (window 128, sinks), `DSINK` fast / exact | Turbo 0.60 ms | 0.67 / 0.76 ms | 0.65 / 0.74 ms |

Large-batch decode and short-document training are at parity or faster.

### Trade-off: SEGMENT_SIZE=512

A rollout dominated by small decode batches can run `SEGMENT_SIZE=512` instead of the default 1024:
each split program then walks 8 tiles instead of 16. The segment size changes the bits, so set the
same value in rollout and training (e.g. `PRIMUS_TURBO_RL_ATTN_KERNEL_OPTIONS=SEGMENT_SIZE=512` in
both processes). It pays in small-batch decode and costs in prefill. TRITON, MI355X, bf16, cold
caches, 64-key pages, microseconds (training in milliseconds), 1024 -> 512:

| Case | Llama-3 8B TP 4 (8 / 2 heads, D 128) | gpt-oss-120b full attention TP 8 (8 / 1 heads, D 64, sinks) |
|---|---|---|
| Decode B 1, 4096 keys | 25.7 -> 17.3 (-33%) | 19.2 -> 14.2 (-26%) |
| Decode B 16, 4096 keys | 28.6 -> 22.8 (-20%) | 20.5 -> 15.4 (-25%) |
| Decode B 64, 4096 keys | 56.2 -> 59.3 (+6%) | 27.2 -> 21.9 (-19%) |
| Decode B 256, 4096 keys | 255 -> 271 (+6%) | 64.2 -> 61.6 (-4%) |
| Decode B 16, 32768 keys | 115 -> 112 (-3%) | 38.3 -> 48.4 (+26%) |
| Decode B 256, 32768 keys | 1995 -> 2118 (+6%) | 390 -> 417 (+7%) |
| Prefill chunk 512 ending at 4096 keys, B 4 | 71.7 -> 91.0 (+27%) | 47.9 -> 59.9 (+25%) |
| Prefill chunk 2048 ending at 16384 keys | 242 -> 347 (+43%) | 169 -> 219 (+30%) |
| Training forward + backward, 2 x 16384 | 6.31 -> 6.58 ms (+4%) | 4.59 -> 4.69 ms (+2%) |

FLYDSL follows the same pattern (decode B 1 at 4096 keys 40.9 -> 26.9 us; prefill chunk 2048 at
16384 keys +34-40%; training forward + backward +1%). 256-key segments are faster still for B 1
(14.4 us) but slower almost everywhere else.

### What the contract costs, and what is left

Rollout and training must give the same bits per token, so the reduction order over the keys may
depend on nothing but the token's own keys. That rules out the main tricks of the reference kernels:

- **Fixed key segments.** aiter sizes its split-KV segments from the batch's lengths on the device;
  here segments are a fixed `SEGMENT_SIZE` (1024 keys), and every launch with longer sequences,
  training included, merges per segment. A small decode batch therefore gets few programs, each
  walking up to 16 tiles in order (B 1 at 4096 keys: 8 programs on 256 CUs).
- **No lazy rescale.** The accumulator is rescaled on every tile in a fixed way; the reference
  kernels skip it when a wave's maximum did not move, which is wave-dependent.
- **Fixed tile and MFMA shape.** `TILE_SIZE` and, in TRITON, the MFMA shape fix the summation order
  (`matrix_instr_nonkdim=32` changes the bits in TRITON because it moves the row reductions' lane
  order), so they cannot be tuned per call.

The remaining gaps, and what each would take:

- **Small-batch decode.** Each split program walks its segment's 16 tiles in order, and the
  per-tile chain sets the time, not memory (warm caches change it little; TRITON B 1 at 4096 keys:
  split kernel ~23 us, merge ~2 us; FLYDSL ~41 us over two launches). A shorter segment halves the
  walk; see [Trade-off: SEGMENT_SIZE=512](#trade-off-segment_size512).
- **Prefill, per tile.** Short chunks are split across programs (below one fused program per CU, no
  window, at most 8 query heads). At full occupancy the TRITON loop is bound by softmax VALU work;
  closing it needs per-wave control Triton does not expose (a Gluon forward).
- **Training forward.** FLYDSL equals Turbo's stock forward at D=64 and is 1.34x at D=128: per tile
  it rescales every row exactly (about 3x the stock kernel's multiplies and adds), where the stock
  kernel rescales lazily in a rarely taken branch.
- **Training backward.** Calls with a mask run the Triton RL backward, about 2.4x slower than the
  FlyDSL backward the unmasked calls use.
- **Masked rollout calls** pay a fixed ~7 us at small batch for the visibility metadata launch.
- **Split reduce.** The fp32 per-segment partials cost about 10% of a split prefill, and are why
  split loses with 16+ query heads or a window.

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
