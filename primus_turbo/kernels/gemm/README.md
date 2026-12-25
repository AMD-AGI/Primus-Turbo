# Dense GEMM kernels

The kernels that compute `out[m, n] = op(a) @ op(b)` for one pair of matrices, in every operand format. This page is
for writing one. How a PyTorch call reaches a kernel is in [`pytorch/ops/gemm`](../../pytorch/ops/gemm/README.md), the
rules for the kernels of every operator in [`kernels/README.md`](../README.md).

```text
gemm/<gfx ID>/<cell>/     # a Kernel Cell: manifest.yaml, src/, tests/, benchmark/, results.jsonl
gemm/generic/<cell>/      # one whose source fits several architectures; the manifest names them
gemm/_harness/            # the contracts the Cells implement and are judged by
```

`python -m primus_turbo.kernels list --operator gemm [--arch gfx950]` prints the Cells. **Copy from the one closest to
yours** in technology, precision and layout.

## Contracts

A Cell implements one harness, a module of [`_harness/`](_harness/__init__.py). Its docstring is the contract:
signature, operands, reference, tolerances, timing.

| Harness | Operands | Layouts |
|---|---|---|
| `gemm` | bf16, fp16, fp32 | NT, NN, TN |
| `gemm_fp8_tensorwise`, `gemm_fp8_rowwise`, `gemm_fp8_blockwise` | FP8 E4M3 with fp32 scales | NT, NN, TN |
| `gemm_mxfp8` | MXFP8, row-major | NT |
| `gemm_mxfp8_blocked` | MXFP8 as the gfx1250 quantizers store it | NT |

MXFP6, MXFP4 and adding into an existing output have no harness, so no Cells yet. A new contract is a PR of its own.

## Adding a Cell

```bash
python -m primus_turbo.kernels new gemm/<arch>/<cell> --harness <harness> --backend <technology> --owner <team>
python -m primus_turbo.kernels check                             # manifest, layout, dependencies; no GPU
python -m primus_turbo.kernels test  gemm/<arch>/<cell>          # against the harness reference
python -m primus_turbo.kernels bench gemm/<arch>/<cell> --record # against its baselines; writes results.jsonl
python -m primus_turbo.kernels evidence gemm/<arch>/<cell>       # whether the record counts for the present code
```

- `new` writes the files; fill in every `TODO`. Nothing outside the Cell's directory changes: no list, no dispatcher.
- `shapes` in the manifest is what you tested. What ranges cannot say, such as an alignment or a packing limit, goes in
  `supports`. The entry raises `ValueError` for the rest and never calls another kernel.
- Test the ends of the claimed ranges and the sizes around each tile. Benchmark the shapes the kernel is for, against
  the kernel that runs them now.
- Commit `results.jsonl` with the Cell. After a change of code, record again.

## When auto-tune runs it

A Cell is timed for a call, by itself, when

1. its manifest has the GPU's architecture, `pytorch`, the call's harness, layout and precision, and is active;
2. `shapes` covers the call and `supports` agrees;
3. it has a passing correctness record of that layout and precision for its present code;
4. its native code, if any, is built or can be built here.

The fastest candidate runs. If yours does not, pin it (`PRIMUS_TURBO_GEMM_BACKEND=BF16:<kernel ID>`, or `FP8:`): it runs
without a record, or the error says why it cannot take the call. Making it the default is a change of
[`pytorch/ops/gemm/dispatch.py`](../../pytorch/ops/gemm/dispatch.py), in a PR of its own.
