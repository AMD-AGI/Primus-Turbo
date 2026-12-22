# primus_turbo/common

Code shared across Primus-Turbo. Two kinds of things live here:

- **Existing utilities** at the top level (`envs.py`, `logger.py`, `aiter_utils.py`, `flux.py`).
  They are unchanged and are not kernel components.
- **Kernel components**: reusable building blocks for [Kernel Cells](../kernels/README.md), each in
  a directory of its own with a `component.yaml`. Directories are created by the first component
  that needs them, not ahead of time.

| Component | Provides | Legacy name that still resolves to it |
|---|---|---|
| `flydsl/buffer_ops` | buffer resources, raw buffer load and store, pointer helpers | `primus_turbo.flydsl.utils.buffer_ops` |
| `flydsl/prims` | clock, casts, fences, atomics, element-pointer load and store, integer helpers, wave-level DPP reductions, wait counters, LDS barrier | `primus_turbo.flydsl.utils.prims` |

```text
primus_turbo/common/
  <technology>/<component>/        # e.g. flydsl/buffer_ops, hip/mfma, triton/layout
    component.yaml                 # owner, description; optional common_deps, provenance
    __init__.py                    # a docstring only; so that the component is packaged
    <module>.py ...                # imported as primus_turbo.common.<technology>.<component>.<module>
    <header>.h ...                 # native components: included as primus_turbo/common/<technology>/<component>/<header>.h
    LICENSE                        # migrated third-party code only
```

```yaml
owner: turbo-core                  # the team that maintains it
description: one or two sentences on what it provides and what it needs
common_deps: [flydsl/layout]       # optional: the other components this one imports
provenance: {kind: migrated, upstream: ..., revision: ..., paths: [...], license: ...}   # optional
```

## What belongs in a component

**Share primitives and knowledge, not kernel implementations.** `common/` is strictly for stable,
low-level hardware primitives and the basic tools around them:

- hardware instruction wrappers;
- MFMA and WMMA primitives;
- TDM primitives;
- buffer load and store primitives;
- LDS access primitives;
- atomic and barrier primitives;
- basic layout and address computation utilities;
- DSL building blocks that are necessary and stable.

A component may be Python, native headers, or both. Device-side primitives that both PyTorch and
JAX kernels can use are good candidates; components themselves hold no framework binding, autograd
rule or public operator.

What never belongs here, however many kernels use it:

- tile GEMM implementations, tile attention implementations;
- GEMM main loops;
- software pipelines;
- prefetching and double-buffering execution strategies;
- algorithm-specific epilogues;
- kernel scheduling strategies;
- workload-specific fusion logic;
- shape-specific optimization strategies, including tile selection;
- complete kernel implementations;
- runtime dispatch and autotuning logic, or a choice of implementation by environment variable or
  global state;
- a generic kernel framework, or an abstraction added for needs nobody has yet.

**The number of kernels that use a piece of code does not decide where it goes.** The question is
what it is: a stable wrapper around a low-level capability, or an algorithm that shapes a kernel's
performance, data flow, scheduling or execution strategy. The second kind stays inside each Cell,
duplicated if several Cells have one. A practical test: if a Cell that wanted a different
performance strategy would have to edit the code, it is not a primitive. Where one file mixes
both (an instruction wrapper next to a loader that fixes the LDS layout), the primitive part can
become a component and the rest is copied into the Cells.

Reasonable duplication between Cells is intended. Nothing is moved here to reduce the number of
lines, and code that still changes often is not a component yet.

## Dependency rules

```text
Kernel Cell  ──▶  common components  ──▶  external libraries
     │                    ▲
     └── never another Cell;  common/ never imports kernels/
```

- A Cell uses a component by listing it in its manifest's `common_deps`. Python code imports it by
  its full path (`from primus_turbo.common.flydsl.buffer_ops import buffer_ops`); native code
  includes its headers, and a `build` command refers to it as `$COMMON/<component>`
  (`-I$COMMON/hip/mfma`). A Cell's tests and benchmarks declare the components they use the same
  way.
- A component imports and includes only its own files, the components in its own `common_deps` and
  external libraries. Dependencies between components form no cycle.
- Nothing under `common/`, component or existing utility, Python or native, depends on
  `primus_turbo.kernels` or on any Cell.
- Components do not nest, and a component does no work at import (no GPU initialization, no
  compilation, no allocation of device or communication resources).
- `python -m primus_turbo.kernels check` verifies the metadata, the Python imports, the obvious
  native includes and the absence of cycles. It does not analyze native builds beyond that.

## Changing this directory

Ordinary kernel work does not edit `common/`, and a component is never changed to save a Cell
from keeping its own code. A component is the one place where a change reaches several Cells at
once, so it is added or changed in a PR of its own that:

- names its owner and every Cell that lists it in `common_deps`
  (`python -m primus_turbo.kernels list --json` shows them);
- states the compatibility impact;
- treats the earlier performance records of those Cells as no longer valid for the new version;
- validates the affected Cells again, for correctness, compatibility and performance, and reports
  the results per Cell.

A component update that has not been validated in this way does not enter a production path. An
incompatible change is better made as a new component, leaving the Cells on the old one untouched.
A record's source hash covers the components a Cell uses, directly or through another component,
so a component change makes the earlier records of those Cells visibly stale.

## Moving an existing helper here

The shared helpers under `primus_turbo/flydsl/utils/`, `primus_turbo/triton/utils/` and `csrc/`
move here one at a time, only the primitives among them, each move coordinated with their
maintainers (tracking issue #879):

- the file moves unchanged, apart from its own imports of other moved helpers, so the move is
  reviewable as a rename;
- the old module becomes a compatibility alias of the component module, the same module object, so
  every existing import keeps working, private names included, and no kernel file is edited;
- Cells import the component path and list it in `common_deps`; existing kernels switch to the
  component path when they migrate, and the alias is deleted with the last of them;
- a helper that an open PR is changing is moved with that PR's author's agreement: the PR then
  applies its change to the component file instead.
