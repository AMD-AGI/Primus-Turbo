# Dense GEMM kernels: write, test and benchmark one

The kernels that compute `out[m, n] = op(a) @ op(b)` for one pair of matrices, in every operand format. This page
takes a kernel from an empty directory to the point where auto-tune runs it. Elsewhere:

- how a PyTorch call is turned into one of these kernels: [`pytorch/ops/gemm`](../../pytorch/ops/gemm/README.md);
- how to call the GEMM and choose a kernel as a user: [`docs/operators/gemm.md`](../../../docs/operators/gemm.md);
- the rules and commands that hold for the kernels of every operator: [`kernels/README.md`](../README.md).

```text
gemm/<gfx ID>/<cell>/     # a Kernel Cell: one kernel with its manifest, tests, benchmark and records
gemm/generic/<cell>/      # one whose source fits several architectures; the manifest names them
gemm/_harness/            # the contracts the Cells implement and are judged by
```

`python -m primus_turbo.kernels list --operator gemm [--arch gfx950]` prints the Cells there are. It reads their
manifests: there is no other list, so a new Cell edits **nothing outside its own directory**.

## The example: bf16 `a @ b.T` for M = 128 only

With M fixed, one tile covers all rows and the kernel has no loop over them. `gfx950` below is the architecture of the
GPU you have; for gfx1250 the steps are the same, on a gfx1250 machine. The example is not a Cell of this repository.

### 1. Pick the contract

A Cell implements one harness: a module of [`_harness/`](_harness/__init__.py) whose docstring is the contract. It
fixes the signature, the reference result, the tolerances and the timing.

| Harness | Operands | Output | Layouts |
|---|---|---|---|
| `gemm` | bf16, fp16 or fp32 | the same precision | NT, NN, TN |
| `gemm_fp8_tensorwise`, `gemm_fp8_rowwise`, `gemm_fp8_blockwise` | FP8 E4M3, fp32 scales per tensor, per row, per block of 128 | bf16 | NT, NN, TN |
| `gemm_mxfp8` | MXFP8, row-major, a scale per 32 elements | bf16, fp16 | NT |
| `gemm_mxfp8_blocked` | MXFP8 in the order the gfx1250 quantizers write | bf16 | NT |

NT is the forward of a linear layer, `a[m, k] @ b[n, k].T`; its two gradients are NN and TN. MXFP6 and MXFP4 have no
harness yet, so no Cells: their first one starts with a harness, in a PR of its own. The same holds for a form these
contracts have no word for, such as adding into an existing output.

The example implements `gemm`: `fn(a, b, out) -> None`.

### 2. Write it

```bash
python -m primus_turbo.kernels new gemm/gfx950/bf16_nt_m128_triton --harness gemm --backend triton --owner llm-team
```

writes the files below with a `TODO` wherever you decide something.

**`manifest.yaml`** says what the Cell is, and for which calls it is a candidate. Here one line changes, beside the
texts of `contract` and `description`:

```yaml
shapes:
  - {m: [128, 128], n: [1, 16384], k: [1, 16384]}   # inclusive; what you test, no more
```

**`src/entry.py`** has the kernel and the function the manifest names. The function refuses what it cannot compute, and
never passes it on to another kernel:

```python
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(a, b, out, n, k, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows, cols = tl.arange(0, BM), tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for start in range(0, k, BK):
        ks = start + tl.arange(0, BK)
        x = tl.load(a + rows[:, None] * k + ks[None, :], mask=ks[None, :] < k, other=0.0)
        y = tl.load(b + cols[None, :] * k + ks[:, None], mask=(ks[:, None] < k) & (cols[None, :] < n), other=0.0)
        acc = tl.dot(x, y, acc)
    tl.store(out + rows[:, None] * n + cols[None, :], acc.to(tl.bfloat16), mask=cols[None, :] < n)


def gemm_nt(a, b, out):
    n, k = b.shape
    if a.shape != (128, k) or out.shape != (128, n):
        raise ValueError(f"a[128, k], b[n, k] and out[128, n], not {[tuple(t.shape) for t in (a, b, out)]}")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() or t.device != a.device for t in (a, b, out)):
        raise ValueError("a, b and out are contiguous bf16 tensors on one GPU")
    _kernel[(triton.cdiv(n, 128),)](a, b, out, n, k, 128, 128, 64)
```

**`src/supports.py`** answers for what ranges cannot say: an alignment, a packing, a limit on `m * n`. A restriction
that only your kernel has goes here, not into the dispatch.

```python
def supports(request) -> bool:   # {"layout": "NT", "precision": "bf16", "m": 128, "n": ..., "k": ..., "contiguous": ...}
    return request["contiguous"]
```

A native (HIP) Cell has the same files, with `abi: c++` and its sources in the manifest:
[`bf16_nt_hipkittens`](gfx950/bf16_nt_hipkittens/) is one to copy from. Code that several kernels need is in
[`common/`](../../common/README.md).

### 3. Test it

In `tests/test_correctness.py` set the shapes: the ends of the ranges you claim, and one below, at and above each tile.

```python
SHAPES = [(128, 1, 1), (128, 127, 63), (128, 128, 64), (128, 129, 65), (128, 4096, 4096), (128, 16384, 16384)]
```

```bash
python -m primus_turbo.kernels check                                       # manifest, layout, dependencies; no GPU
python -m primus_turbo.kernels test gemm/gfx950/bf16_nt_m128_triton
python -m primus_turbo.kernels run  gemm/gfx950/bf16_nt_m128_triton m=128 n=4096 k=4096 --bench   # one shape
```

The harness compares with an fp64 reference, element by element, and fails an element that was not written or a write
outside `out`.

### 4. Benchmark it, and keep the record

`benchmark/bench.py` holds data only: the shapes you built the kernel for, and what it has to beat.

```python
import torch

import primus_turbo.pytorch  # noqa: F401  registers hipblaslt_gemm
from primus_turbo.kernels import _bench

SHAPES = [(128, 1024, 1024), (128, 4096, 4096)]


def hipblaslt(a, b, out):
    torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(a, b, out.dtype, False, True, False, 0.0, out)


BASELINES = {"hipblaslt": hipblaslt}
```

```bash
python -m primus_turbo.kernels bench gemm/gfx950/bf16_nt_m128_triton --record
python -m primus_turbo.kernels evidence gemm/gfx950/bf16_nt_m128_triton
```

`bench` checks every shape, then times the Cell and the baselines in turns. `--record` appends both results to the
Cell's `results.jsonl`, tied to a hash of the code that ran; commit that file with the Cell, and never edit it. After a
change of code the record no longer counts: run it again. The example loses to hipBLASLt at K = 4096 on an MI355X and
is level with it at K = 1024. That is a normal result, and why nothing below assumes that a new kernel is faster.

### 5. Auto-tune finds it

There is nothing to register. Auto-tune times a Cell for a call when all of this holds:

1. the manifest has the GPU in `arch`, `pytorch` in `frameworks`, and is not retired (`status`);
2. the call is one its harness describes (FP8 and MXFP8: with a bf16 output), in a layout and precision the manifest lists;
3. `shapes` covers the call, and `supports` agrees;
4. `results.jsonl` has a passing correctness record of that layout and precision for the present source, which is what
   `evidence` prints; a native Cell must also be built, or `hipcc` be there to build it.

```python
from primus_turbo.pytorch.core.backend import GlobalBackendManager, dispatch_report

GlobalBackendManager.set_auto_tune(True)       # or PRIMUS_TURBO_AUTO_TUNE=1
turbo.ops.gemm(a, b, trans_b=True)             # a[128, k]: the Cell is timed with the others; a[256, k]: it is not
print(dispatch_report())                       # "kernel": the winner's ID
```

The first call of a shape times all candidates, and the fastest is remembered; the new Cell makes the winners stored
before it stale, so no cache has to be cleared. For bf16, fp16 and fp32 the times are in the tuning file, `gemm.json`
([where](../../../docs/operators/gemm.md#auto-tune-of-gemm)); FP8 winners are kept for the process only.

To run the Cell whatever its speed, pin it: `PRIMUS_TURBO_GEMM_BACKEND=BF16:gemm/gfx950/bf16_nt_m128_triton`. A pinned
Cell needs no record, and a call it does not take is an error that says why. Being the default is another matter: that
is a line in [`pytorch/ops/gemm/dispatch.py`](../../pytorch/ops/gemm/dispatch.py), changed in a PR of its own.

`tests/pytorch/ops/test_gemm_new_cell.py` does all of the above in a copy of the package and checks that no other file
changed.

### If it does not run

| You see | Because |
|---|---|
| a warning `... is not a candidate: no passing correctness record ...` | the code changed after the last `bench --record`, or that layout was not recorded: rule 4 |
| no warning, and its ID is not in `gemm.json` | the call is outside the manifest or `supports`: rules 1 to 3. Pin it, and the error names the one |
| its ID is among the times, not the winner | another kernel is faster for this shape |
| `RuntimeError` from a call that was accepted | `supports` said yes and the entry raised: make `supports` say no |

## Calling a kernel directly

```python
from primus_turbo import kernels

gemm_nt = kernels.entry("gemm/gfx950/bf16_persistent_triton", "nt")   # "nt": which entry, where a Cell has several
gemm_nt(a, b, out)                                                    # out = a @ b.T
```

This runs that Cell, without dispatch or fallback. The caller allocates `out` and synchronizes; the kernel is enqueued
on torch's current stream, and a native one may compile at its first call. A call outside the contract raises
`ValueError` and writes nothing. Not checked: that the GPU is of the Cell's architecture, and that its evidence is
current.
