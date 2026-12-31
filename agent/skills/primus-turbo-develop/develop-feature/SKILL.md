---
name: develop-feature description: Change a public Primus-Turbo operator - its Python API and autograd
(pytorch/ops/<operator>/), its choice of a kernel (pytorch/ops/<operator>/dispatch/: api.py, policies), a framework
binding (pytorch/bindings, jax/bindings), or a module - and wire a Kernel Cell into production. Kernels themselves are
Kernel Cells and follow kernel-develop. Use when the task is the operator around a kernel, not the kernel.
---

# Changing an Operator in Primus-Turbo

Read the hub [`../SKILL.md`](../SKILL.md) first for the layers and the code map. A kernel is a
Kernel Cell and is written with [kernel-develop](../../kernel-develop/SKILL.md); this file is for
what surrounds it.

## Which layer?

```
1. The math or speed of a kernel            → its Cell (kernel-develop), nothing here.
2. Which kernel runs a call, or when         → pytorch/ops/<operator>/dispatch/: api.py, policies/<arch>.py
3. Arguments, autograd, quantization flow    → pytorch/ops/<operator>/: bf16.py, fp8.py ... (not dispatch/, contracts/)
4. A native binding or a library launcher    → pytorch/bindings, jax/bindings, common/hip  (rebuild)
5. A layer for model code                    → pytorch/modules
```

## `pytorch/ops/`: Python API and autograd

A `torch.autograd.Function` wrapped by a thin function exported from `pytorch/ops/__init__.py`.
Copy the closest operator: `ops/gemm/bf16.py` (two operands), `ops/gemm/fp8.py` (quantized variants,
several backends), `ops/grouped_gemm/bf16.py` (groups, variable-K backward, fused accumulation).

Conventions those files follow: validate dimensions early; infer `out_dtype` when `None`; carry
intermediates with `ctx.save_for_backward`; return one gradient per forward argument (`None` for a
non-tensor); skip a gradient autograd does not need. Keep the public arguments and their meaning.

The file says what the training step does: which products a gradient needs, what is saved, whether the weight
gradient is returned or added to `main_grad`, and whether it may replace what is there (`may_store`). It names no
architecture, backend default or Cell; where the answer depends on the kernels it asks the operator (for example
`dispatch.prefers_merged_writes`). The operand layout of MXFP8 on gfx1250 (`ops/utils.py`) is the one exception;
add no other. An operator reports what it did, and the front end records it.

Each product is a `torch.library.custom_op` with a `register_fake` twin that calls the operator's dispatch, so
torch.compile traces it as one node and the kernel is chosen when the node runs.

## The dispatch: which kernel runs a call

The dense GEMM shows the pattern ([`pytorch/ops/gemm/README.md`](../../../../primus_turbo/pytorch/ops/gemm/README.md)
follows a call through it). `primus_turbo/pytorch/ops/gemm/dispatch/api.py` has the entries that the operators call,
which hand the request to `CellDispatcher.dispatch` (`pytorch/core/dispatch/_cells.py`), the one way to a kernel of
every operator with Cells; `pytorch/ops/gemm/dispatch/policies/<arch>.py` the defaults, as data. A module per precision
(`dispatch/_bf16.py`, `_fp8.py`, ...) words a call in its contract from the request metadata and has a `Cells` and the
dispatcher with its `_backends` and `make_key`; a library's kernels are Cells like any other. The contracts are
`pytorch/ops/gemm/contracts/`, one module per signature, which imports nothing of the dispatch. The grouped GEMM's
dispatch is `pytorch/ops/grouped_gemm/dispatch/` the same way. What every operator shares of the choice is
`pytorch/core/dispatch/`, which imports no operator. An operator's dispatch imports none of the front-end files beside
it: of `primus_turbo.pytorch`, only `core/dispatch` and the `dispatch/` and `contracts/` of operators
(`python -m primus_turbo.kernels check`). A Cell of a contract that a `Cells` words needs no change here.

- `can_handle` returns `False`, never raises, for what the backend does not take. For a backend
  that runs a Cell it asks the Cell (`supports`, through the harness), so the two cannot disagree.
- `execute` calls the entry of the Cell (`kernels.entry(...)` or its `src.entry` function): the
  function its tests check and its benchmark times. No kernel logic, tiles or tuning tables here.
- `make_key` holds everything that changes the best kernel (shapes, dtypes, layout, strides,
  accumulation), never tensor identity.

**Taking a Cell into production** is a PR of its own: a line of `policies/<arch>.py` makes it what a
backend runs by default, the code it replaces is deleted in the same PR, the operator's tests pass on the GPU, and old and new
are timed in one run. The PR shows the Cell's current evidence (`python -m primus_turbo.kernels
evidence`).

## Bindings and launchers (rebuild)

1. Declare the host function and its `_meta` twin in `primus_turbo/pytorch/bindings/extensions.h`.
2. Register it in `primus_turbo/pytorch/bindings/bindings_pytorch.cpp`: the schema, the CUDA implementation, the
   Meta shape function.
3. Call it as `torch.ops.primus_turbo_cpp_extension.<name>`.

The templates of the CK and hipBLASLt launchers are components (`primus_turbo/common/hip`), whose
compile units (`sources` in `component.yaml`) the package's library is built from. A native kernel lives in
its Cell, which builds a library of its own (`build:`) and is called through its entry, never from a binding:
the install builds both, and `setup.py` has no source list. Rebuild with
`GPU_ARCHS=<arch> pip install --no-build-isolation -e . -v`.

## After the change

```
- [ ] python -m primus_turbo.kernels check
- [ ] the operator's tests, forward and both gradients → ../verify-accuracy/SKILL.md
- [ ] model shapes through the operator, old against new → ../verify-performance/SKILL.md
- [ ] rebuilt if a C++ schema changed
- [ ] docs/operators/<operator>.md and docs/supported_ops.md say what is true now
```
