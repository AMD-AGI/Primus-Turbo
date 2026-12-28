# Dense GEMM kernels

The kernels that compute `out[m, n] = op(a) @ op(b)` for one pair of matrices, in every operand format. This page is
for writing one. How a PyTorch call reaches a kernel is in [`pytorch/ops/gemm`](../../pytorch/ops/gemm/README.md), the
rules for the kernels of every operator in [`kernels/README.md`](../README.md).

```text
gemm/<gfx ID>/<cell>/     # a Kernel Cell: manifest.yaml, src/, tests/, benchmark/, results.jsonl
gemm/generic/<cell>/      # one whose source fits several architectures; the manifest names them
gemm/_harness/            # the contracts the Cells implement and are judged by
gemm/contracts/           # how the dispatch reads a call: its request metadata and its words, one module per family
gemm/libraries/           # the libraries it launches (hipBLASLt, CK, AITER) and where each computes which contract
```

Which kernel runs a call of `turbo.ops` is the dispatch's, in `primus_turbo/dispatch/gemm/`: `api.py`, one module per
precision, and `policies/<arch>.py`, what runs a call on that architecture when nobody asks for anything else.

`python -m primus_turbo.kernels list --operator gemm [--arch gfx950]` prints the Cells. **Copy from the one closest to
yours** in technology, precision and layout.

## Contracts

A Cell implements one harness, a module of [`_harness/`](_harness/__init__.py). Its docstring is the contract:
the entry, operands, forms, reference, tolerances, the shapes every Cell is checked on, timing.

| Harness | Operands | Layouts | Forms (`TAKES`, the default first) |
|---|---|---|---|
| `gemm` | bf16, fp16, fp32 | NT, NN, TN, TT | `write`: overwrite, add; `out`: same, fp32, other16 |
| `gemm_fp8_tensorwise` | FP8 E4M3, E5M2 or one of each, a float32 scale per tensor | NT, NN, TN, TT | `write`; `out`: bf16, fp16, fp32 |
| `gemm_fp8_rowwise` | the same, a scale per row of a and of b | NT, NN, TN, TT | `out`: bf16, fp16 |
| `gemm_fp8_blockwise` | the same, a scale per block of 128 | NT, NN, TN | `out`: bf16, fp16; `trans_c` |
| `gemm_mxfp8` | MXFP8, E4M3, E5M2 or one of each | NT | `operand_format`: row_major, block16; `write`; `out`: bf16, fp16, fp32 |

**One entry.** A Python Cell has one function, `run`, which its tests, its benchmark, auto-tune and the backends of
`turbo.ops` all call: the harness's `OPERANDS` by position, then by keyword `layout` if the Cell has several, and each
field of `TAKES` it takes more than the default of (`run(a, b, out, *, layout, write="overwrite")`). The dtype of
`out` says the `out` field. The manifest lists the forms the Cell takes in `takes`, and the operand format it reads in
`operand_format`; `check` holds the signature of `run` to them. A native Cell has a C symbol per layout, which its own
`src/bind.py` binds to the entry in the default form.

**Operand formats** are defined once, in [`common/operand_format`](../../common/operand_format/mx.py): `block16`, the
order gfx1250's MXFP8 GEMMs read and its quantizers write, with the shape of its scales, its alignment, the storage after
an operand, packing and unpacking.

**Evidence** of a Cell is per architecture: every layout, precision and form it claims, checked on the shapes of the
harness's `REQUIRED` (in its first form) and `REQUIRED_FORMS` (in the others); `bench` checks them before it times.

MXFP6 and MXFP4 have no harness, so no Cells yet. A new contract is a PR of its own.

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
3. its native code, if any, is built or can be built here.

Its `results.jsonl` is not read: that is your data, for review. The fastest candidate runs. If yours does not, pin it
(`PRIMUS_TURBO_GEMM_BACKEND=BF16:<kernel ID>`, or `FP8:`): it runs, or the error says why it cannot take the call. Making it the default is a change of
[`defaults/<arch>.py`](defaults/__init__.py), in a PR of its own.
