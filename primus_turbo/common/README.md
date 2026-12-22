# primus_turbo/common

Code shared across Primus-Turbo. Two kinds of things live here:

- **Existing utilities** at the top level (`envs.py`, `logger.py`, `aiter_utils.py`, `flux.py`).
  They are unchanged and are not kernel components.
- **Kernel components**: reusable building blocks for [Kernel Cells](../kernels/README.md), each in
  a directory of its own with a `component.yaml`. None exists yet. Directories are created by the
  first component that needs them, not ahead of time.

```text
primus_turbo/common/
  <technology>/<component>/        # e.g. flydsl/buffer_ops, hip/mfma, triton/layout
    component.yaml                 # owner, description; optional common_deps, provenance
    <module>.py ...                # imported as primus_turbo.common.<technology>.<component>.<module>
    LICENSE                        # migrated third-party code only
```

```yaml
owner: turbo-core                  # the team that maintains it
description: one or two sentences on what it provides and what it needs
common_deps: [flydsl/layout]       # optional: the other components this one imports
provenance: {kind: migrated, upstream: ..., revision: ..., paths: [...], license: ...}   # optional
```

## What belongs in a component

Stable primitives that several kernels really use:

- architecture primitives: instruction wrappers (MFMA, WMMA, TDM), wave and LDS helpers;
- memory access: buffer loads and stores, address computation;
- synchronization: barriers, atomics;
- layout: stable packing and tile-layout helpers;
- shared DSL building blocks of one technology.

What does not:

- a complete kernel, or a kernel's main loop, pipeline, epilogue or scheduling;
- anything specific to one workload or one shape;
- shape dispatch, autotuning, kernel selection, or a choice of implementation by environment
  variable or global state;
- code that still changes often;
- a generic kernel framework, or an abstraction added for needs nobody has yet.

Kernels innovate inside their Cell. A helper becomes a component once it is mature and a second
Cell actually needs it; until then, duplication between Cells is acceptable.

## Dependency rules

```text
Kernel Cell  ──▶  common components  ──▶  external libraries
     │                    ▲
     └── never another Cell;  common/ never imports kernels/
```

- A Cell uses a component by listing it in its manifest's `common_deps` and importing it by its
  full path (`from primus_turbo.common.flydsl.buffer_ops import buffer_ops`).
- A component imports only its own files, the components in its own `common_deps` and external
  libraries. Nothing under `common/` imports `primus_turbo.kernels` or any Cell.
- Components do not nest, and a component does no work at import (no GPU initialization, no
  compilation).
- `python -m primus_turbo.kernels check` verifies the metadata and these imports.

## Changing this directory

Ordinary kernel work does not edit `common/`. A component is added or changed in a PR of its own
that names its owner, the Cells that depend on it, the compatibility impact, and their correctness
and performance results after the change. An incompatible change is better made as a new component,
leaving the Cells on the old one untouched.

The shared helpers that exist today under `primus_turbo/flydsl/utils/`, `primus_turbo/triton/utils/`
and `csrc/` stay where they are. They are not moved here until the kernels that use them migrate
(tracking issue #879), each move coordinated with their maintainers.
