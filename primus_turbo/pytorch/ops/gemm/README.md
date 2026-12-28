# Dense GEMM in PyTorch: from a call to its kernel

How `turbo.ops.gemm(x, w)`, forward and backward, ends in one kernel, and how to find out which and why. To write a
kernel, see [`kernels/gemm`](../../../kernels/gemm/README.md); to use the operators,
[`docs/operators/gemm.md`](../../../../docs/operators/gemm.md).

This package is the operator, [`autograd.py`](autograd.py). Which kernel runs a call is the operator's dispatch, in
[`dispatch/gemm/`](../../../dispatch/gemm/), which imports no front end; what a call is and what each library takes is
the Kernels side's, in [`kernels/gemm/`](../../../kernels/gemm/):

| File | Holds |
|---|---|
| [`autograd.py`](autograd.py) | the bf16 / fp16 / fp32 operator: custom ops, their fakes, the gradients |
| [`dispatch/gemm/api.py`](../../../dispatch/gemm/api.py) | **start here**: one function per kind of call, and `_run`, which hands it to the dispatcher of its precision |
| [`dispatch/gemm/policies/`](../../../dispatch/gemm/policies/__init__.py) | what runs when nobody asks for anything else, one file per architecture: the only place of the dispatch that names an architecture or a Cell |
| [`dispatch/gemm/_cells.py`](../../../dispatch/gemm/_cells.py) | what the precisions share of the Cells, and the tuning key |
| `dispatch/gemm/_bf16.py`, `_fp8.py`, `_fp6.py`, `_fp4.py` | per precision: the Cells' words for a call, the backends, the dispatcher |
| [`kernels/gemm/contracts/`](../../../kernels/gemm/contracts/) | what a call is: its request metadata and its words in the harnesses' vocabulary |
| [`kernels/gemm/libraries/`](../../../kernels/gemm/libraries/__init__.py) | hipBLASLt, CK and AITER: what each takes, where each computes which contract, the launch |

The FP8, FP6 and FP4 operators, with their quantization, are `../gemm_fp8.py`, `../gemm_fp6.py` and `../gemm_fp4.py`. They
come in through the same `api.py`, and so does one group of the grouped GEMM.

## One call, followed to the end

```python
x = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda", requires_grad=True)
w = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda", requires_grad=True)
y = turbo.ops.gemm(x, w, trans_b=True)
```

This is the Python stack when the kernel is entered, without the frames of torch:

```text
pytorch/ops/gemm/autograd.py   gemm, GemmFunction.forward     the product to compute, what to save for the backward
pytorch/ops/gemm/autograd.py   gemm_impl                      the torch op primus_turbo::gemm_impl
dispatch/gemm/api.py           gemm                           the arguments by name: the request
dispatch/gemm/api.py           _run                           the default and the user's pin of the precision
dispatch/_cells.py             CellDispatcher.dispatch        choose(...) gives a Choice, run(...) executes it
dispatch/_select.py            AutoKernelDispatcher.run       records the Choice, then executes its implementation
kernels/gemm/generic/bf16_hipblaslt/src/entry.py  run           the hipBLASLt launcher, through the Cell's entry
```

With a Kernel Cell chosen, the last line is `dispatch/_cells.py`, which calls the entry that the Cell's manifest
names, `kernels/gemm/<arch>/<cell>/src/entry.py`: the function its tests check and its benchmark times.

**Everything about the choice is in the `Choice`** that `choose` returns and `dispatch` holds in a local variable. Put a
breakpoint there, or read the same fields afterwards:

```python
from primus_turbo.pytorch.core.backend import dispatch_report

y.backward(torch.randn_like(y))
print(dispatch_report())
# [{'dispatcher': 'GEMMKernelDispatcher', 'backend': 'HIPBLASLT', 'source': 'default', 'calls': 3, 'kernel': 'gemm/generic/bf16_hipblaslt'}]
```

Three calls: the forward (NT), the gradient of `x` (NN) and that of `w` (TN) are chosen one by one. `kernel` is the ID of
a Cell, or `legacy/<backend>` for a kernel that is not one. `source` is why:

| The step is run with | `source` | `kernel` | `tune` |
|---|---|---|---|
| nothing set | `default` | `gemm/generic/bf16_hipblaslt` | |
| `set_gemm_backend(kernel="gemm/gfx950/bf16_persistent_triton", precision=...)` | `user` | that Cell | |
| `set_auto_tune(True)`, a shape for the first time | `autotune` | the fastest, just timed | `{'fresh': 3}` |
| the same step again | `autotune` | the same | `{'memory': 3}` |
| the same step in a new process | `autotune` | the same | `{'disk': 3}` |

Only bf16, fp16 and fp32 winners are kept on disk; for FP8, MXFP6 and MXFP4 a new process measures again.

A fourth `source`, `fallback`, says that the default did not take the call and another backend ran, with a warning.
`PRIMUS_TURBO_DISPATCH_REPORT=<file>` writes the choices shape by shape when the process ends, and logs each new one.
`tests/pytorch/ops/test_gemm_trace.py` holds these rows against the kernels that are really entered.

## How the choice is made

`AutoKernelDispatcher.choose` in [`dispatch/_select.py`](../../../dispatch/_select.py) applies the rules in this order,
for every precision; the docstring of `dispatch/gemm/api.py` has them in full: the kernel the user pinned, the backend the user
pinned, auto-tune, the default, any backend that takes the call. A pin is strict: what it cannot run is an error that
gives the reason, for example

```text
The pinned Kernel Cell gemm/gfx950/bf16_nt_hipkittens cannot handle this call: it has the layouts ['NT'], the call is NN.
```

What the dense GEMM's dispatch adds to those rules is small:

- **The defaults** are in `dispatch/gemm/policies/<arch>.py`, data only: per contract the backend that runs it, the Cell that a backend
  without a kernel of its own runs (TRITON its four Triton Cells, FLYDSL on gfx1250 its two, TURBO on gfx950 its MXFP8
  Cell), which runs the calls its manifest and `supports` take as on every other path, and the contracts with one kernel.
  Which libraries compute a contract right there is no choice, and is `COMPUTES` in `kernels/gemm/libraries`. bf16, fp16 and fp32 run hipBLASLt. FP8 follows the scales:
  hipBLASLt for one per tensor and for MXFP8, Triton per row and per block. MXFP6 runs AITER; MXFP4 hipBLASLt, or AITER
  for operands already in its layout. gfx1250 has one MXFP8 kernel, a FlyDSL Cell. A new architecture without a file
  has the common backends and no default Cell.
- **How a call reads in the words of a harness** is `kernels/gemm/contracts/` (`CELLS` in `_bf16.py` and `_fp8.py` ask it): architecture,
  layout, precision, shape, and the form (adding into `out`, the dtype of `out`, a transposed `out`, the operand format).
  Which Cell takes it is their manifests' answer alone, for a default Cell as for any other, so a new one changes no
  file of the dispatch. The words are
  worked out once per call (`dispatch._cells.Worded`). An accumulation that may replace `out` instead
  (`gemm_fp8_add(may_store=True)`, the first fused wgrad of a step) is worded that way first, for the Cells that take
  it. MXFP6 and MXFP4 have no harness and therefore no Cells.
- **What a front end asks before it quantizes** is answered from the same manifests: `mxfp8_operand_format`, the
  operand format of the kernel that the MXFP8 GEMM runs (the one it quantizes into), and `adds_mx_into`, whether that
  kernel adds into a given `out`. A library answers from its backend's `TAKES`, the forms it runs in a manifest's
  words.
- **What a call must satisfy, whoever runs it**, is checked before the choice (`_fp6.check`). **What one backend cannot
  do** is its `can_handle`, and its `why_not` for the message. What one Cell cannot do is in that Cell.

How candidates are found, timed and remembered is the same for all operators and written once, in
[`dispatch/_cells.py`](../../../dispatch/_cells.py) and [`_tune_store.py`](../../../dispatch/_tune_store.py); what
a user sees of it is in [`docs/operators/gemm.md`](../../../../docs/operators/gemm.md#auto-tune-of-gemm).

**Without auto-tune a call is checked once per kind**, in the dense and the grouped GEMMs alike.
`CellDispatcher.dispatch` keeps the `Choice` of the first call of a kind, and what its Cell was given, in the
dispatcher's `_chosen`, keyed by the default, the user's pin,
`PRIMUS_TURBO_STRICT_DISPATCH`, the Cell switch and the dispatcher's `make_key`, which holds everything that decides
which implementation can run a call. In the dense GEMMs that key is the call's request metadata
(`CellDispatcher.request_meta`: of each tensor its shape, dtype, strides, the alignment of its data and its GPU, and the
other arguments), worked out once per call: the words of the call and the admission of its libraries are functions of
that metadata alone and are kept per metadata, so the key holds what they read by construction. Later calls of that
kind run it without asking a `can_handle` or a manifest again, except a call that writes into a tensor of the caller's
(`out`: an addition, the first store into `main_grad`): it is checked against the kept choice first, chosen in full
where that does not take it, and then handed to one kernel once. A failure after that is raised, never run again on
another kernel, whatever the exception says about what was written. A Cell that refuses a call whose result the
dispatch allocates (`CellRefused`) has the entry dropped and the call checked in full and run again: the refused run
wrote nothing of the caller's. Under auto-tune, a Cell that refuses a call its contract accepts is reported as a
contract error, apart from the slow candidates. `GlobalBackendManager.reset()` and
`set_kernel_cells()` empty `_chosen`, and so does a process that has kept 4096 kinds; auto-tune keeps its winners
itself and does not use it.

**Adding into an output** (`gemm_add`, and its FP8 and FP4 counterparts) is a request of its own: `out` and
`inplace_add_to_out` are part of it and of the tuning key. Candidates are timed on a scratch buffer, and the one that is
chosen adds to the real `out` once.

## `gemm`, the package and the function

`primus_turbo.pytorch.ops.gemm` names both. An import statement finds the package, attribute access the function:

```python
turbo.ops.gemm(x, w, trans_b=True)                          # the function
from primus_turbo.pytorch.ops.gemm import gemm, autograd    # the function, and a module of the package
import primus_turbo.pytorch.ops.gemm.autograd as autograd   # ImportError: goes through the attribute
```
