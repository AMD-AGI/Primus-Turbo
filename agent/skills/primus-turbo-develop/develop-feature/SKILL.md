---
name: develop-feature
description: Change a public Primus-Turbo operator - its Python API and autograd (ops), its backend dispatch (pytorch/kernels), a framework binding (pytorch/bindings, jax/bindings), or a module - and wire a Kernel Cell into production. Kernels themselves are Kernel Cells and follow kernel-develop. Use when the task is the operator around a kernel, not the kernel.
---

# Changing an Operator in Primus-Turbo

Read the hub [`../SKILL.md`](../SKILL.md) first for the layers and the code map. A kernel is a
Kernel Cell and is written with [kernel-develop](../../kernel-develop/SKILL.md); this file is for
what surrounds it.

## Which layer?

```
1. The math or speed of a kernel            → its Cell (kernel-develop), nothing here.
2. Which kernel a backend runs, or when      → pytorch/kernels/<operator>/*_impl.py
3. Arguments, autograd, quantization flow    → pytorch/ops/<operator>.py
4. A native binding or a library launcher    → pytorch/bindings, jax/bindings, common/hip  (rebuild)
5. A layer for model code                    → pytorch/modules
```

## `ops/`: Python API and autograd

A `torch.autograd.Function` wrapped by a thin function exported from `pytorch/ops/__init__.py`.
Copy the closest operator: `ops/gemm.py` (two operands), `ops/gemm_fp8.py` (quantized variants,
several backends), `ops/grouped_gemm.py` (groups, variable-K backward, fused accumulation).

Conventions those files follow: validate dimensions early; infer `out_dtype` when `None`; carry
intermediates with `ctx.save_for_backward`; return one gradient per forward argument (`None` for a
non-tensor); skip a gradient autograd does not need. Keep the public arguments and their meaning.

## `kernels/`: backends and dispatch

`pytorch/kernels/gemm/gemm_impl.py` shows the pattern: one `KernelBackend` per backend with
`can_handle` and `execute`, an `AutoKernelDispatcher` with its `_backends` and `make_key`, and the
`*_impl` entry as a `torch.library.custom_op` with a `register_fake` twin.

- `can_handle` returns `False`, never raises, for what the backend does not take. For a backend
  that runs a Cell it asks the Cell (`supports`, through the harness), so the two cannot disagree.
- `execute` calls the entry of the Cell (`kernels.entry(...)` or its `src.entry` function): the
  function its tests check and its benchmark times. No kernel logic, tiles or tuning tables here.
- `make_key` holds everything that changes the best kernel (shapes, dtypes, layout, strides,
  accumulation), never tensor identity.

**Taking a Cell into production** is a PR of its own: the backend points at the Cell's entry, the
code it replaces is deleted in the same PR, the operator's tests pass on the GPU, and old and new
are timed in one run. A Cell enters only with current evidence (`python -m primus_turbo.kernels
evidence`).

## Bindings and launchers (rebuild)

1. Declare the host function and its `_meta` twin in `primus_turbo/pytorch/bindings/extensions.h`.
2. Register it in `primus_turbo/pytorch/bindings/bindings_pytorch.cpp`: the schema, the CUDA implementation, the
   Meta shape function.
3. Call it as `torch.ops.primus_turbo_cpp_extension.<name>`.

The templates of the CK and hipBLASLt launchers are components (`primus_turbo/common/hip`); a native
kernel's source lives in its Cell, which lists its compile units under `sources` in its manifest: the
build compiles what the manifests list, and `setup.py` has no source list. Rebuild with
`GPU_ARCHS=<arch> pip install --no-build-isolation -e . -v`.

## After the change

```
- [ ] python -m primus_turbo.kernels check
- [ ] the operator's tests, forward and both gradients → ../verify-accuracy/SKILL.md
- [ ] model shapes through the operator, old against new → ../verify-performance/SKILL.md
- [ ] rebuilt if a C++ schema changed
- [ ] docs/operators/<operator>.md and docs/supported_ops.md say what is true now
```
