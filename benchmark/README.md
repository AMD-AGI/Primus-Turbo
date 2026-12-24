# Benchmarks

Two kinds of benchmark exist, for two questions.

| Question | Where | Runs through |
|---|---|---|
| Is this kernel faster than what it replaces, on the shapes it is for? | each Cell's `benchmark/bench.py` | the kernel's entry, beside its baselines, in one interleaved run |
| How fast are the GEMMs of a model, on this GPU, with this backend? | `benchmark/ops/training/` | the public operators (`turbo.ops.*`), against torch and other libraries |

## One kernel

```bash
python -m primus_turbo.kernels bench <kernel id> [--record] [--layout NT] [--precision bf16]
python -m primus_turbo.kernels run   <kernel id> m=... n=... k=... --bench     # one shape
```

The shapes and baselines are data in the Cell; the loop, the correctness checks and the record
format are `primus_turbo/kernels/_bench.py`. `--record` appends to the Cell's `results.jsonl`, each
line with the source hash, shape, environment and command. Run it with nothing else on the GPU.

## Model shapes through the public operators

`ops/training/config.py` holds the GEMM shapes of the models (dense projections and MLPs, and the
expert layers of MoE models), with batch sizes from `batch_size_config.json`.

```bash
python benchmark/ops/training/bench_gemm_turbo.py --dtype bf16 -o gemm.csv
python benchmark/ops/training/bench_gemm_turbo.py --dtype fp8 --granularity mxfp8
python benchmark/ops/training/bench_grouped_gemm_turbo.py --dtype bf16 -o grouped.csv
PRIMUS_TURBO_GROUPED_GEMM_BACKEND=CK python benchmark/ops/training/bench_grouped_gemm_turbo.py --dtype bf16   # the same on CK
```

Each row of the CSV names the model, the shape, the backend that ran and the throughput. The
backend is chosen as in production; pin it with `PRIMUS_TURBO_*_BACKEND` to compare backends.
`bench_gemm_torch.py`, `bench_gemm_te.py`, `bench_grouped_gemm_torch.py`, `bench_grouped_gemm_te.py`
and `bench_grouped_gemm_gmm.py` time the same shapes on torch, TransformerEngine and the
`grouped_gemm` package.

The whole suite, scheduled over the GPUs of a node:

```bash
python benchmark/ops/training/run_suite.py -d output/                    # every task of benchmark_suite.yaml
python benchmark/ops/training/run_suite.py -d output/ -g grouped_gemm_bf16   # one group
python benchmark/ops/training/summarize_results.py --data-dir output/
```

GEMM results on the GPU against a CPU or another GPU: [`accuracy/`](accuracy/README.md).
