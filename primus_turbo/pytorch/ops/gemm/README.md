# Dense GEMM in PyTorch: from a call to its kernel

How `turbo.ops.gemm(x, w)`, forward and backward, ends in one kernel, and how to find out which and why. To test and
benchmark a kernel, see [`kernels/gemm`](../../../kernels/gemm/README.md); to write one,
[`kernels/README.md`](../../../kernels/README.md); to use the operators,
[`docs/operators/gemm.md`](../../../../docs/operators/gemm.md).

This package is the operator: the front end, [`bf16.py`](bf16.py) and [`fp8.py`](fp8.py), what a call is
([`contracts/`](contracts/__init__.py)) and which kernel runs it ([`dispatch/`](dispatch/)). The dispatch imports none
of the front-end files, which call it; what every operator shares of the choice is in
[`pytorch/core/dispatch/`](../../core/dispatch/__init__.py), and the kernels are the Cells in
[`kernels/gemm/`](../../../kernels/gemm/README.md):

| File | Holds |
|---|---|
| [`bf16.py`](bf16.py) | the bf16 / fp16 / fp32 operator: custom ops, their fakes, the gradients |
| [`fp8.py`](fp8.py) | the FP8 operator, per tensor, row, block or MX: its quantization, custom ops, their fakes, the gradients |
| [`dispatch/api.py`](dispatch/api.py) | **start here**: one function per kind of call, and `_run`, which hands it to the dispatcher of its precision |
| [`dispatch/policies/`](dispatch/policies/__init__.py) | what runs when nobody asks for anything else, one file per architecture: the only place of the dispatch that names an architecture or a Cell |
| [`dispatch/_cells.py`](dispatch/_cells.py) | what the precisions share of the Cells |
| `dispatch/_bf16.py`, `_fp8.py` | per precision: a call in the words of its contract, from its request metadata; the backends, the dispatcher |
| [`contracts/`](contracts/__init__.py) | the contracts: what a Cell of one signature implements, its words, and the harness that judges it |

Both come in through `dispatch/api.py`, and so does one group of the grouped GEMM.

## One call, followed to the end

```python
x = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda", requires_grad=True)
w = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda", requires_grad=True)
y = turbo.ops.gemm(x, w, trans_b=True)
```

This is the Python stack when the kernel is entered, without the frames of torch:

```text
pytorch/ops/gemm/bf16.py            gemm, GemmFunction.forward     the product to compute, what to save for the backward
pytorch/ops/gemm/bf16.py            gemm_impl                      the torch op primus_turbo::gemm_impl
pytorch/ops/gemm/dispatch/api.py    gemm                           the arguments by name: the request
pytorch/ops/gemm/dispatch/api.py    _run                           the default and the user's pin of the precision
pytorch/core/dispatch/_cells.py     CellDispatcher.dispatch        choose(...) gives a Choice, run(...) executes it
pytorch/core/dispatch/_select.py    AutoKernelDispatcher.run       records the Choice, then executes its implementation
kernels/gemm/generic/bf16_hipblaslt/src/entry.py  run              the hipBLASLt launcher, through the Cell's entry
```

With a Kernel Cell chosen, the last line is `pytorch/core/dispatch/_cells.py`, which calls the entry that the Cell's
manifest names, `kernels/gemm/<arch>/<cell>/src/entry.py`: the function its tests check and its benchmark times.

**Everything about the choice is in the `Choice`** that `choose` returns and `dispatch` holds in a local variable. Put a
breakpoint there, or read the same fields afterwards:

```python
from primus_turbo.pytorch.core.backend import dispatch_report

y.backward(torch.randn_like(y))
print(dispatch_report())
# [{'dispatcher': 'GEMMKernelDispatcher', 'backend': 'HIPBLASLT', 'source': 'default', 'calls': 3, 'kernel': 'gemm/generic/bf16_hipblaslt'}]
```

Three calls: the forward (NT), the gradient of `x` (NN) and that of `w` (TN) are chosen one by one. `kernel` is the ID of
the Cell that ran. `source` is why:

| The step is run with | `source` | `kernel` | `tune` |
|---|---|---|---|
| nothing set | `default` | `gemm/generic/bf16_hipblaslt` | |
| `set_gemm_backend(kernel="gemm/gfx950/bf16_persistent_triton", precision=...)` | `user` | that Cell | |
| `set_auto_tune(True)`, a shape for the first time | `autotune` | the fastest, just timed | `{'fresh': 3}` |
| the same step again | `autotune` | the same | `{'memory': 3}` |
| the same step in a new process | `autotune` | the same | `{'disk': 3}` |

Only bf16, fp16 and fp32 winners are kept on disk; for FP8 a new process measures again.

A fourth `source`, `fallback`, says that the default did not take the call and another backend ran, with a warning.
`PRIMUS_TURBO_DISPATCH_REPORT=<file>` writes the choices shape by shape when the process ends, and logs each new one.
`tests/pytorch/ops/test_gemm_trace.py` holds these rows against the kernels that are really entered.

## How the choice is made

`AutoKernelDispatcher.choose` in [`pytorch/core/dispatch/_select.py`](../../core/dispatch/_select.py) applies the
rules in this order, for every precision; the docstring of `dispatch/api.py` has them in full: the kernel the user
pinned, the backend the user pinned, auto-tune, the default, any backend that takes the call. A pin is strict: what it
cannot run is an error that gives the reason, for example

```text
The pinned Kernel Cell gemm/gfx950/bf16_nt_hipkittens cannot handle this call: it has the layouts ['NT'], the call is NN.
```

What the dense GEMM's dispatch adds to those rules is small:

- **The defaults** are in `dispatch/policies/<arch>.py`, data only: per contract the backend that runs it, the Cell each
  backend runs (hipBLASLt and CK their libraries' Cells, TRITON its four Triton Cells, FLYDSL on gfx1250 its two, TURBO
  on gfx950 its MXFP8 Cell) and whether it runs it above the shapes its manifest claims (`any_shape`), and the contracts
  with one kernel. bf16, fp16 and fp32 run hipBLASLt. FP8 follows the scales: hipBLASLt for one per tensor, Triton per
  row and per block; MXFP8 runs TURBO's HIP Cell on gfx950. gfx1250 has one MXFP8 kernel, a FlyDSL Cell. A new
  architecture without a file has the common backends and no default Cell.
- **How a call reads in the words of its contract** is `dispatch/_bf16.py` and `_fp8.py` (their `CELLS`): architecture,
  layout, precision, shape, and the form (adding into `out`, the dtype of `out`, a transposed `out`, the operand
  format). Which Cell takes it is their manifests' answer alone, for a default Cell as for any other, so a new one
  changes no file of the dispatch. The words are worked out once per call (`core.dispatch._cells.Worded`). An
  accumulation that may replace `out` instead (`gemm_fp8_add(may_store=True)`, the first fused wgrad of a step) is
  worded that way first, for the Cells that take it, where the choice is pinned
  (`core.dispatch._select.stores_allowed`): the dispatcher's own could change between two steps.
- **What a front end asks before it quantizes** is answered from the same manifests: `mxfp8_operand_format`, the
  operand format of the kernel that the MXFP8 GEMM runs (the one it quantizes into), and `adds_mx_into`, whether that
  kernel adds into a given `out`.
- **What one backend cannot do** is its `can_handle`, and its `why_not` for the message. What one Cell cannot do is in that Cell.

How candidates are found, timed and remembered is the same for all operators and written once, in
[`pytorch/core/dispatch/_cells.py`](../../core/dispatch/_cells.py) and
[`_tune_store.py`](../../core/dispatch/_tune_store.py); what a user sees of it is in
[`docs/operators/gemm.md`](../../../../docs/operators/gemm.md#auto-tune-of-gemm).

**Without auto-tune a call is checked once per kind**, in the dense and the grouped GEMMs alike.
`CellDispatcher.dispatch` keeps the `Choice` of the first call of a kind, and what its Cell was given, in the
dispatcher's `_chosen`, keyed by the default, the user's pin,
`PRIMUS_TURBO_STRICT_DISPATCH` and the dispatcher's `make_key`, which holds everything that decides
which implementation can run a call. In the dense GEMMs that key is the call's request metadata
(`CellDispatcher.request_meta`: of each tensor its shape, dtype, strides, the alignment of its data and its GPU, and the
other arguments), worked out once per call: the words of the call are a function of that metadata alone and are kept
per metadata, so the key holds what they read by construction. Later calls of that
kind run it without asking a `can_handle` or a manifest again, except a call that writes into a tensor of the caller's
(`out`: an addition, the first store into `main_grad`): it is checked against the kept choice first, chosen in full
where that does not take it, and then handed to one kernel once. A failure after that is raised, never run again on
another kernel, whatever the exception says about what was written. A Cell that refuses a call whose result the
dispatch allocates (`CellRefused`) has the entry dropped and the call checked in full and run again: the refused run
wrote nothing of the caller's. Under auto-tune, a Cell that refuses a call its contract accepts is reported as a
contract error, apart from the slow candidates. `GlobalBackendManager.reset()` empties `_chosen`, and so does a
process that has kept 4096 kinds; auto-tune keeps its winners itself and does not use it.

**Adding into an output** (`gemm_add`, and its FP8 counterpart) is a request of its own: `out` and
`inplace_add_to_out` are part of it and of the tuning key. Candidates are timed on a scratch buffer, and the one that is
chosen adds to the real `out` once.

## `gemm`, the package and the function

`primus_turbo.pytorch.ops.gemm` names both. An import statement finds the package, attribute access the function:

```python
turbo.ops.gemm(x, w, trans_b=True)                          # the function
from primus_turbo.pytorch.ops.gemm import gemm, fp8         # the function, and a module of the package
import primus_turbo.pytorch.ops.gemm.fp8 as fp8             # ImportError: goes through the attribute
```
