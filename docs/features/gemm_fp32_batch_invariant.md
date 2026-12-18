# Batch-invariant FP32 GEMM

`gemm(a, b, ..., batch_invariant=True, precision=...)` runs a float32 GEMM whose result rows do not
depend on the batch, with a selectable precision. It is for reinforcement-learning (RL) training
where the sampler and the trainer must agree bit for bit (zero-logp), for the float32 GEMMs of such
models: the MoE router of every layer, and large float32 GEMMs such as LM-head gradients.

```python
from primus_turbo.pytorch.ops import gemm

# scores [M, E] = hidden [M, K] @ router_weight.T  (router_weight stored [E, K])
scores = gemm(hidden, router_weight, trans_b=True, batch_invariant=True, precision="bf16x6")
```

## Guarantees

- **Batch invariant.** A row of `a` gets the same bits whether it is computed alone (a decode step)
  or among thousands of rows (a prefill or training batch). One program computes each
  output tile with a K loop of fixed width and no split-K; the K tile width, the matrix instruction
  (16x16) and the kernel path are fixed by the precision and by N (the weight's shape), never by M.
- **Deterministic.** The same inputs give the same bits on every call.
- **Gradients.** With autograd, `dA` and `dB` run the same kernel and precision.
- **Layouts.** `trans_a` / `trans_b` are strides only: the same bits as contiguous operands.
- Inputs `a` and `b` must be float32; the output is float32.

## Precisions

| `precision` | Products | Accuracy |
|---|---|---|
| `"ieee"` (default) | exact FP32 products (FP32 MFMA) | float32 |
| `"bf16x6"` | each operand split into three BF16 parts (hi, mid, lo); six BF16 MFMA products | float32 (as accurate as `ieee` or better) |
| `"bf16x3"` | two BF16 parts, three products | below float32 |
| `"bf16"` | operands rounded to BF16, one product, FP32 accumulation | BF16 inputs |

Each precision is batch invariant, but they give different bits from one another: the sampler and
the trainer must use the same one. "Float32 accuracy" means the per-element error
`|c - exact| / (|A| @ |B|)` against a float64 reference has a median of at most 3e-8 and a maximum
of at most 1e-6. With `ieee` or `bf16x6`, router scores pick the same top-k experts as exact scores.

`bf16x6` splits an operand once into BF16 planes and issues six BF16 products per K tile, the five
small ones accumulated apart from `hi * hi` so the large partial sum does not swamp them. For dense
shapes (N > 512) both operands are split once; for routers (N <= 512, large K) only the weight is,
and the activations are split in registers inside the loop, where splitting them beforehand would
cost about as much as the GEMM.

On gfx950 with `flydsl>=0.5` installed, dense `bf16x6` runs a FlyDSL kernel instead
(`primus_turbo/flydsl/gemm/gemm_fp32_bf16x6_kernel.py`): the three planes of each operand lie side by
side along K, and the six products run as one BF16 reduction of length 6K, smallest products
first, into one FP32 accumulator (256 x 256 tiles, half-tile interleaved schedule). It is as accurate as the Triton path but gives
different bits, so the sampler and the trainer must also agree on whether `flydsl>=0.5` is
installed. Elsewhere the Triton path runs.

## Performance

MI355X, Triton 3.9, `benchmark/ops/training/bench_gemm_fp32_batch_invariant.py`, microseconds
(hipBLASLt columns: `torch.mm`, not batch invariant, for scale; dense `bf16x6` with `flydsl` 0.5.5,
operand split included):

| Case (M x K x N) | `ieee` | `bf16x6` | `bf16x3` | `bf16` | hipBLASLt FP32 | hipBLASLt BF16 |
|---|---|---|---|---|---|---|
| Dense 8192 x 4096 x 8192 | 5551 | 2347 | 2877 | 1180 | 3719 | 372 |
| Dense 4096 x 4096 x 4096 | 1399 | 619 | 718 | 333 | 918 | 96 |
| DeepSeek-V3 router, 16 tokens (x 7168 x 256) | 90.8 | 61.0 | 48.5 | 34.5 | 13.5 | 18.9 |
| DeepSeek-V3 router, 4096 tokens | 302.7 | 184.2 | 166.7 | 130.3 | 112.4 | 38.6 |
| DeepSeek-V3 router, 16384 tokens | 937.1 | 487.4 | 485.1 | 344.6 | 408.9 | 105.1 |
| Qwen3-235B-A22B router, 16384 tokens (x 4096 x 128) | 276.0 | 155.7 | 149.1 | 109.7 | 126.6 | 42.8 |
| gpt-oss-120b router, 16384 tokens (x 2880 x 128) | 202.1 | 123.3 | 117.4 | 90.1 | 91.5 | 29.1 |

Over the benchmark's 30 router and dense cases, `bf16x6` takes 0.66x hipBLASLt FP32's time on the
dense cases, 0.91x of `ieee / 1.5` on routers from 4096 tokens, and 0.68x `ieee`'s time on smaller
routers (geomeans), and is float32 accurate in every case. At decode sizes the fixed K loop of one
program sets the time (no split-K), so hipBLASLt is faster there.

## Tests and benchmark

```bash
pytest tests/pytorch/ops/test_gemm_fp32_batch_invariant.py
python benchmark/ops/training/bench_gemm_fp32_batch_invariant.py [--modes ieee bf16x6 blas-fp32] [-o out.csv] [--baseline base.csv]
```

The tests check float32 accuracy (and that `bf16x3` / `bf16` measure below it), rows against batches
crossing every tile bucket of M, determinism, the transposes, the gradients against float64, and
routing against exact scores. The benchmark checks each timed result's accuracy and reports each
float32-accurate precision against per-case targets (dense: hipBLASLt FP32; routers from 4096
tokens: `ieee / 1.5`; smaller routers: `ieee`), from the current run or a `--baseline` CSV.
