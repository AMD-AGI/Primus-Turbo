# Choosing a DeepEP V2 layout and transport on MI455X

This is a single-node BF16 **forward benchmark** on top of #873. The application defaults, training dispatcher and wheel build do not select these variants. The standalone extension uses the existing V2 symmetric heap, queues and expert layout. It supports EP2 and EP4, equal lengths up to 8192 per rank, hidden size 7168, 256 experts and top-8. Use one current stream, one outstanding dispatch per instance, no capture, no autograd. All ranks must use the same settings, legal distinct indices and collective order. The default proxy measures row weighting. The optional expert benchmark includes two grouped GEMMs and SwiGLU. Neither measures a training step.

For **2048 tokens per rank with EP4**, both presets use fused SDMA dispatch and fused TDM combine. See [short sequences and real expert computation](#short-sequences-and-real-expert-computation). For **8192 tokens per rank with EP4**, the measured preset uses fused TDM for both directions. The standalone schedule uses 64 payload blocks. Pass `concurrent=True` for the 128-block schedule when overlapping the tested GEMMs. The three-seed comparison is in [Choosing the preset](#choosing-the-preset).

## Reproduce

Build Primus-Turbo from this checkout for gfx1250 with PyTorch and FlyDSL, including the V2 SDMA queue support. Run from the repository root with ROCm hipcc on PATH. The standalone build only writes local extension modules under the benchmark directory. Rebuild after changing headers or switching branches. All ranks must use the same binaries.

~~~bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PRIMUS_TURBO_EP_FORCE_CURRENT_STREAM=1
export HSA_ENABLE_SDMA=0 NCCL_CUMEM_ENABLE=0 MORI_ENABLE_SDMA=0
bench=benchmark/ops/training/deep_ep/v2_tuning
python "$bench/build.py" --jobs 6
torchrun --standalone --nproc-per-node=2 "$bench/bench.py" \
  --tokens 1024 --sets 3 --cases auto,AA,AB,AC,AD,BA,BB,BC,BD,CA,CB,CC,CD,DA,DB,DC,DD,Dj --check-only
torchrun --standalone --nproc-per-node=4 "$bench/bench.py" \
  --cases AA,AA256,DD,DC,Dj,auto,auto_joint --output v2.json
~~~

HSA_ENABLE_SDMA controls runtime copies. The V2 kernels post packets to explicit queues. In the original sweep the fused SDMA dispatch advanced those queues, while its TDM return did not. Command bytes do not measure fabric bytes. The TDM dispatch still uses SDMA for control and routing metadata. The transport names below refer to the remote BF16 rows.

The optional comparison uses [ROCm/MORI at 6c4f3036](https://github.com/ROCm/mori/tree/6c4f3036045f7b5a5f593f8a24c082b18eeacf72). Build it with its Cython CCO extension for gfx1250 in the same environment. Add `M` to the case list for the automatic HIP schedule, or `M64,M128,M192,M256` to pin both block counts. Pinning can change plan selection as well as parallelism. The selected schedule and available BF16 push table are recorded separately. On gfx1250 the HIP backend may select a push plan when given ordinary BF16 input. The default schedule alone does not identify the return kernel.

## Controls

The first letter selects dispatch and the second selects combine. A numeric suffix sets the block budget for the native directions only, default 64. Fusion means receiving into expert order or reducing directly from that order. It can still involve multiple launches.

| Code | Layout | BF16 transfer |
|---|---|---|
| A | Separate permutation | TDM |
| B | Separate permutation | SDMA |
| C | Fused expert layout | TDM |
| D | Fused expert layout | SDMA |

`V2Config` accepts `dispatch_fused`, `dispatch_transport`, `combine_fused`, `combine_transport`, `num_cu`, `return_tuning` and an optional `schedule`. To try an explicit setting from the benchmark directory under torchrun, initialize the local device and NCCL world group first. Import torch and use torch.bfloat16 activations, torch.float32 probabilities and torch.int64 indices. The input tensors are contiguous and on that device.

~~~python
from dispatcher import Dispatcher, V2Config

cfg = V2Config(True, "tdm", True, "tdm", 64, "tile4", schedule="w64p1f")
op = Dispatcher(group, tokens=8192, config=cfg)
with torch.no_grad():
    rows, counts, weights = op.token_dispatch(x, dense_probs, indices=top8)
    out = op.token_combine(rows * weights[:, None].bfloat16())
op.close()
~~~

Omit `config` for the measured profile. `auto` selects solo and `auto_joint` selects the concurrent preset. The two EP4 presets cover 2048 and 8192 tokens. Other supported shapes fall back to AA. Call `close()` collectively before rebuilding. Mixed layouts translate the route in combine. A compact dispatch carries the rank prefixes and source row indices into the expert reducer. The reverse direction counts distinct destination ranks per token and builds a bounded compact map before native unpermutation. One return region is reused only after consumption of the previous generation.

## Method

Each case starts with the same BF16 activations, int64 top-8 global indices and dense FP32 probabilities. Inputs rotate without route reuse. Generate normal logits per rank, apply sigmoid, keep four of eight groups by the sum of each group's two best scores, and scale the selected weights to sum to 2.5. Check the entire expert and source-token multiset, every BF16 row and FP32 weight. Combine a different scaling per expert and require relative L2 error against FP32 below 1%.

- Dispatch ends with contiguous expert rows, CPU counts and per-row probabilities. Combine starts with weighted expert rows. The default **pair** includes dispatch, a BF16 row-wise weight multiplication and combine. Separate measurements need not sum to the pair.
- **Joint** starts four independent BF16 GEMMs on another stream, each with M equal to the number of tokens per rank and N = K = 4096, and ends after both streams finish. This measures contention and overlap under one synthetic load.
- MORI returns a token once per destination rank. The adapter charges the int32 cast, weight gather, receive count, expert remapping, Turbo permutation, reverse permutation and any required staging to their respective windows. It uses the current dispatch handle for every combine. Raw intervals use precomputed top-k inputs or already packed BF16 rows and leave expert conversion outside. Do not compare a raw MORI interval to an expert-layout interval as a transport speedup.
- Before each sample, write a 512 MiB buffer and synchronize ranks. Use stream events, three warmups per round and the maximum rank time per iteration. Report the mean of round medians over both orders. The recorded runs used NUMA interleaving across the two local memory nodes. Timing gates on the final runs checked host KFD eviction counters for every worker before and after each window.

## Short sequences and real expert computation

The automatic preset is keyed by EP size, tokens **per rank**, hidden size, expert count and top-k. At 2048 tokens the previous fallback was AA. Both new entries select `blend2b` (fused SDMA dispatch, fused TDM return). It uses parallel route validation, a regular progress interval plus tail fences and a two-step SDMA doorbell interval. The 8192 entries still select `w64p1f` and `w128p1f`. Other supported shapes still fall back to AA. The numbers in the w-prefixed names refer to payload blocks **at 8192 tokens**. For example, w128p1f has a 64-token tile, so 2048 tokens launch 32 payload blocks.

With the original row-weighting proxy at 2048 tokens, a 28-case screen was followed by two new seeds (19193 and 49217), eight rotating samples, both orders and three rounds of 30 iterations. The mean pair and joint times for blend2b were 484.73 and 663.54 us. The corresponding blend and blend4b means were within 0.5 us. A third seed (139311) measured these paths after the profile update.

| 2048 tokens, row weighting (us) | Dispatch | Combine | Pair | Joint |
|---|---:|---:|---:|---:|
| Previous fallback (AA) | 662.39 | 182.29 | 898.99 | 1039.77 |
| Current auto / auto_joint | 269.28 | 122.59 | 483.59 | 663.04 |
| MORI HIP 256 | 397.80 | 172.68 | 651.81 | 863.27 |

### Optional SwiGLU MLP

The default `--experts weight` keeps the previous elementwise proxy. Two opt-in modes run native BF16 grouped GEMMs with an intermediate width of 2048. Both validate against independent per-expert PyTorch matmuls and a collective sum in source-token order. They report pair and joint time only, plus the standalone GEMM control. All communication paths use the same expert function. In joint mode the independent stream runs four GEMMs with M equal to the token count and N = K = 4096.

- `separate` computes SwiGLU and the down projection, then scales each row in FP32 before casting to BF16.
- `fused` calls `swiglu_with_probs` after the first projection and feeds the weighted intermediate to the second projection. The scalar weight commutes with the **bias-free** down projection. Moving the multiply changes BF16 rounding. Never apply the weight again in combine.

On gfx1250 a prior run with Triton 3.8.0 and its default expert scheduling faulted in the BF16 grouped GEMM. For the MLP modes set `TRITON_HIP_USE_EXPERT_SCHEDULING=0` before launching Python. This benchmark also uses a new local Triton cache for each process. These are benchmark precautions for [the gfx1250 scheduling issue](https://github.com/AMD-AGI/Primus-Turbo/issues/577). They do not change the installed library or establish the exact faulting instruction.

~~~bash
# Run in a new process after the setup above. AA reproduces the old fallback.
TRITON_HIP_USE_EXPERT_SCHEDULING=0 torchrun --standalone --nproc-per-node=4 "$bench/bench.py" \
  --tokens 2048 --cases AA,auto,auto_joint,Dj,w128p1f,M192,M256 \
  --experts fused --seed 221751 --weight-seed 91018 --sets 5 --rounds 3 --iters 15 \
  --output experts-2048.json
~~~

For paired comparisons use the same seeds and change only `--experts`. Repeat with (315781, 185048) and (407717, 276984). Input seeds advance by 991 per rotating set in MLP mode and 1000 in the original weighting proxy. The local rank is added to both the input and weight seeds.

| BF16 expert forward, mean pair (us) | 2048 | 8192 |
|---|---:|---:|
| AA, fused activation and weighting | 2583.13 | |
| Measured preset, fused activation and weighting | 2159.08 | 5915.92 |
| MORI 256, same fused expert | 2336.30 | 6060.74 |

These are means over three input/weight seed pairs, both orders, five rotating inputs and three rounds of 15 samples per order. Use the native rows at 2048 and the activation rows at 8192 in expert_results.csv. The native rows at 8192 are a separate single-seed cross-check. The 8192 comparison used the same pre-existing preset throughout. At 8192 the separate path took 6995.54 us with the preset and 7123.16 us with MORI 256. Fusing the expert weighting saved 15.43% and 14.91% respectively. The advantage attributable to the **complete dispatcher paths under the same fused expert** is 2.39% at 8192 and 7.59% at 2048. These measurements exclude router generation, backward and optimizer work. See [individual measurements](expert_results.csv).

## Earlier experiments

[Per-order measurements](results.csv) report microseconds, including the range across round medians. The baseline and development sweeps used experimental builds on 861eb6fe. The final section identifies measurements from the actual benchmark in this change. Compare within a phase. The initial grid omits the affected reverse passes for DC, DD and DB after an eviction.

| Phase | What changed |
|---|---|
| baseline | Four symmetric cases. A, B, C and D each apply in both directions. C still stages and reloads partial sums. |
| grid | All 16 pairs plus return controls. C now sends directly from LDS and publishes completion after the grid. |
| tune | 46 settings including native block budgets and return tiling. |
| stages, release | Instrumented reduction, notification and final sum. The total is the median of per-call sums within a round. |
| screen | 57 settings with five input sets, two rounds of ten samples per order. |
| confirm | 11 finalists, fresh seed 28193, eight sets, three rounds of 30 per order. |

The suffixes i/j/k select TDM with one or four tokens per reduction block, or loads restricted to routed ranks. l/m/n are their SDMA equivalents. The standard fused return uses two tokens. r stages through device memory with the posting blocks in the same grid, d writes directly into LDS, g stages but signals after the grid, and p reserves matching LDS on the SDMA path. q/w/v defer posting for r/d/SDMA. h/y/u skip only the empty release for r/d/q. The instrumented controls are historical measurements. The optional full build includes r, h, d, y, g and p as uninstrumented controls.

### Separating fusion and transfer

The first symmetric comparison measured AA at 1909.49 us, BB at 2303.02, the original fused TDM pair at 3408.14 and DD at 1973.89. The best dispatch and combine used different engines.

In the release control the TDM payload had already been sent, but the posting blocks still issued a cache release on each empty 64-token packet window. Retaining the block barrier and both real notifications while omitting only that release cut the measured return from 1983.16 to 454.28 us (77.09%). The selected implementation avoids progress posting for that return entirely. It reduces local expert rows directly into LDS, issues TDM stores at system scope, waits for completion, and publishes the two phase signals from a separate kernel. This does not justify removing fences on nonempty SDMA submissions.

The complete 16-way screen below holds the other direction fixed in each row or column. Values are pair times in us, with the standard two-token fused return.

| Dispatch / combine | A | B | C | D |
|---|---:|---:|---:|---:|
| A | 1834.2 | 1824.6 | 1760.6 | 2229.6 |
| B | 2236.6 | 2225.1 | 2163.8 | 2630.8 |
| C | 1928.8 | 1941.7 | 1781.2 | 2257.0 |
| D | 1631.0 | 1623.7 | 1484.6 | 1957.1 |

At fixed D dispatch, switching the fused return from SDMA to TDM saved 472.5 us. Keeping TDM and fusing the return saved 146.4 us versus DA, including the change in route conversion. These effects share work and cannot be added. The same screen put Dj at 1481.58 us versus AA256 at 1734.62 us (14.59% less).

| Confirmation (us) | Dispatch | Combine | Pair | Joint |
|---|---:|---:|---:|---:|
| AA | 973.59 | 494.48 | 1829.71 | 2165.48 |
| CC | 1010.51 | 382.68 | 1784.13 | 2308.83 |
| DD | 718.91 | 856.91 | 1958.73 | 2411.84 |
| DC | 715.44 | 381.78 | 1481.09 | 1940.89 |
| Dj | 715.67 | 379.10 | 1478.62 | 1938.00 |

Dj used 19.19% less pair time and 10.50% less joint time than AA. The four-token return was only 0.17% ahead of DC in pair time. Retest for other shapes and contention.

## Comparison with MORI and further tuning

The first matched run (`pr4`, seed 48103) used the original four-token preset and the same adapter as the geometry sweep. The two measured orders used eight sets, three rounds and 30 iterations each.

| Case | Expert dispatch | Expert combine | Pair | Joint | Raw dispatch | Raw combine |
|---|---:|---:|---:|---:|---:|---:|
| Dj | 707.13 | 369.22 | 1471.80 | 1934.29 | | |
| MORI automatic | 678.00 | 633.79 | 1694.13 | 2019.85 | 248.09 | 470.80 |
| MORI 64 | 678.28 | 881.32 | 1940.50 | 2287.18 | 248.18 | 719.81 |
| MORI 128 | 662.25 | 588.17 | 1631.81 | 2041.71 | 231.48 | 424.68 |
| MORI 192 | 659.04 | 491.11 | 1531.49 | 1965.75 | 227.88 | 327.58 |
| MORI 256 | 656.09 | 468.13 | 1507.86 | 2079.56 | 226.16 | 305.50 |

MORI 256 spent 51.04 us less on dispatch, while Dj spent 98.91 us less on combine. This motivated a dispatch sweep. On the tested devices the automatic MORI schedule used 64 blocks with 16 waves for dispatch and 64 with eight waves for combine. No BF16 push table was selected. The HIP backend exposed gather and scales. Its local expert count and standard MoE converters were unavailable on this architecture. The adapter uses counts from the Turbo permutation and slices to live rows. It allocates up to eight expert rows per received token. M followed by one number selects that many blocks for both directions with 16 and four waves respectively. For independent control use M followed by dispatch blocks, dispatch waves, combine blocks and combine waves, e.g. `M256x16x192x8`.

### What transferred

[MORI's intranode tuning](https://github.com/ROCm/mori/blob/6c4f3036045f7b5a5f593f8a24c082b18eeacf72/python/mori/ops/dispatch_combine_v2/hip_tuning_configs.py) chooses the grid and waves for the input shape. Its [gfx1250 dispatch](https://github.com/ROCm/mori/blob/6c4f3036045f7b5a5f593f8a24c082b18eeacf72/python/mori/ops/dispatch_combine_v2/README.md) also aggregates counts locally before publishing them. We tested those ideas with the V2 fixed-slot layout.

- Parallel route validation assigns one block to each 256-token interval. Only the last block aggregates the error flags and votes across peers. An invalid vote advances no route or release generation. At equal transport and tiling (`geom4`), this changed dispatch from 709.26 to 689.09 us.
- Use one LDS row per payload wave. Reuse the row across destinations. Keep the first metadata doorbell and each progress fence. Skip intermediate doorbells when TDM carried the data and no packet was added. In `coarse4`, the two-wave reference took 1024.33 us to dispatch. Skipping empty submissions alone reduced this to 875.10 us.
- Reducing the payload grid from 256 to 64 blocks while using eight waves per block and fewer regular progress updates brought dispatch to 635.07 us in that sweep. The count excludes the control blocks. Increasing the grid to 1024 blocks made it slower in `shape4b`. More work in flight competes with the receiver and with independent compute.

### Reading the remaining rows

See the `EXPERIMENTS` table in [build.py](build.py) for exact flags. A schedule name selects a fused four-token TDM return. Dispatch defaults to SDMA unless the schedule sets PEER_TDM. All time columns in the CSV are in microseconds. Each pass is a separate order. Screened builds used the same fixed geometry, with a separate harness for the development phases.

| Phase | Cases |
|---|---|
| variants4 | p sets the progress parameter, x the receiver share in eighths, c the copy unroll. merge folds local copy into wait. vote enables parallel validation. both combines vote, p16 and x8. Early MORI rows use an extra scatter count and are excluded from comparisons. |
| shape4b | top8 specializes the expert loop. u sets copy unroll. r changes reduction chunks or grouping. fit combines these controls. t varies TDM block width and tile size. |
| refine4 | v variants combine the parallel vote with SDMA progress or reduction geometry. v1/v2/v3 denote regular progress settings within V2. |
| coarse4 | g gives payload blocks at 8192 tokens, w gives waves and p selects fewer regular fences. Tail fences remain enabled. |
| geom4 | Independently vary MORI dispatch and combine geometry. |
| batch4 | b varies the SDMA doorbell interval between required progress fences. blend combines sparse progress and a specialized return. |
| wave4 | w gives payload blocks, p the regular progress parameter. v adds parallel validation, r also specializes the return, f waits for all peer stores together before reusing the LDS row. |
| fast4 | Retest the leading SDMA and TDM geometries and MORI schedules on new inputs. |
| final4, repeat4, order4 | Three equal-size confirmation runs with seeds 82031, 91001 and 101009. The last run reverses the initial order. |
| default4 | Independent check of the final automatic schedule selection. Excluded from selection. |

## Choosing the preset

The following 8192-token tables use only explicitly selected cases present in **all three** confirmation runs. Each seed gets equal weight. Each order includes three rounds of 30 iterations with eight rotating inputs. The 990 correctness checks across all cases in these runs had a maximum relative L2 error below 0.218%. All 116 timed windows had stable KFD eviction counters. Counter values sometimes changed between cases during setup or warmup.

| Case (us) | Dispatch | Combine | Pair | Joint |
|---|---:|---:|---:|---:|
| Separate TDM, 256 blocks | 931.19 | 409.43 | 1718.56 | 2052.43 |
| Earlier preset, SDMA then TDM (Dj) | 709.82 | 370.15 | 1473.95 | 1936.30 |
| Tuned SDMA then TDM (blend4b) | 672.71 | 366.57 | 1431.89 | 1903.46 |
| TDM, 64 blocks (w64p1f) | 611.66 | 366.00 | **1372.30** | 1894.53 |
| TDM, 128 blocks, serial stores (w128p1r) | 611.89 | 367.21 | 1373.96 | 1869.82 |
| TDM, 128 blocks (w128p1f) | 627.72 | 366.73 | 1390.07 | **1861.73** |
| MORI automatic | 682.46 | 635.33 | 1701.96 | 2019.00 |
| MORI 192 | 663.45 | 493.10 | 1539.33 | **1970.25** |
| MORI 256 | 660.82 | 470.70 | **1519.96** | 2081.30 |
| MORI 256x16x224x4 | 661.91 | 478.06 | 1523.53 | 2037.44 |

On this shape, selecting 64 payload blocks for a standalone call reduced time **9.72%** relative to MORI 256 and **6.90%** relative to Dj. Selecting 128 blocks alongside GEMM reduced joint time **5.51%** relative to MORI 192 and **3.85%** relative to Dj. These comparisons include the expert layout contract. MORI 256 itself took 228.94 us in raw dispatch and 306.27 us in raw combine. No pure transport speedup follows from the pair numbers.

Both presets use TDM in both directions, parallel validation and one regular progress interval with additional tail fences. Eight waves per dispatch block load independent rows. Each wave issues all required peer stores from its LDS row, waits for all stores before reusing it, and preserves a descriptor wait per instruction. The reduction specializes for top-8 with four tokens per block. A separate notification kernel follows the TDM return. Relative to Dj, dispatch saved 98.16 us and combine saved 4.15 us in the standalone measurements. This comparison includes scheduling and transport changes together.

Standalone times for w64p1f ranged from 1367.20 to 1381.45 us across seeds. The **1.66 us** mean lead over w128p1r is small and reversed in the last run. Joint times for w128p1f were 1863.58, 1863.61 and 1858.00 us. In these selection runs `auto_joint` still used the initial w128p1r schedule. `default4` verifies the revised profile separately on seed 118017. The automatic calls selected w64p1f and w128p1f respectively, measuring 1363.61 us standalone and 1861.82 us joint.

~~~bash
# From the same checkout and environment as above, include all optional controls.
python "$bench/build.py" --all --jobs 6
for seed in 82031 91001 101009; do
  torchrun --standalone --nproc-per-node=4 "$bench/bench.py" \
    --cases AA256,Dj,blend4b,g128w8,w64p1r,w64p1f,w64p2f,w128p1r,w128p1f,w128p2f,M,M192,M256,M256x16x224x4 \
    --seed "$seed" --output "comparison-$seed.json"
done
~~~

This compact command uses the common cases only. Both orders run in every invocation. The full measurements also included automatic selection and extra controls in the first run. Use the CSV pass order to reconstruct the full list. To apply the same eviction screen under container PID isolation, sample each worker's host KFD counters at both ends of a case, reject any interval with an increase and repeat it. The standalone CLI does not require host privileges.
