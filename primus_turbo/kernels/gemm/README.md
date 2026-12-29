# Dense GEMM kernels

A dense GEMM Cell computes

```text
C = op(A) @ op(B)        (M × K) @ (K × N) → (M × N)
```

where `op` is the identity or a transpose, as the layout says: NT, for example, is `C = A @ B.T`, with `A` stored as
M × K and `B` as N × K. The result is written to `out`; a Cell that supports accumulation can also compute `out += C`.

## Test and benchmark a Cell

The GEMM harness checks a chosen Cell for correctness and compares its performance with the baselines. The baselines
call the compiled package, so build the checkout in place first (`pip install --no-build-isolation -e .`, see
[Install](../../../docs/install.md#2-development)):

```bash
python -m primus_turbo.kernels list --operator gemm --arch gfx950
cell=gemm/gfx950/bf16_persistent_triton
python -m primus_turbo.kernels test "$cell"
python -m primus_turbo.kernels bench "$cell" --record
```

`--record` appends the results to the Cell's `results.jsonl`.
