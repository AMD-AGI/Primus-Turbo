# primus_turbo/common

Code shared across Primus-Turbo. Two kinds of things live here:

- **Package utilities** at the top level (`envs.py`, `logger.py`, `aiter_utils.py`): not kernel
  components.
- **Kernel components**: reusable building blocks for [Kernel Cells](../kernels/README.md), each in
  a directory of its own with a `component.yaml`. Directories are created by the first component
  that needs them, not ahead of time.

What is here is of no one operator. A component that implements one operator is in that operator's
directory, `kernels/<operator>/_common/<path>/`
([Components of one operator](#components-of-one-operator)).

| Component | Provides |
|---|---|
| `flydsl/autotune` | The engine that races the configurations of a kernel at its first launch, checks the candidates, and keeps the pick; switched by PRIMUS_TURBO_AUTO_TUNE |
| `flydsl/buffer_ops` | AMD buffer resource descriptors and raw buffer load/store for FlyDSL kernels (ROCDL raw_ptr_buffer_load/store on the FlyDSL 0.3 buffer API), plus the pointer helpers they need (extract_base_index, get_element_ptr, create_llvm_ptr) |
| `flydsl/launch_cache` | Launches FlyDSL programs through the object compiled for them: a cache per process, and one on disk that is keyed on the sources of the kernel, so that a new process does not compile again |
| `flydsl/prims` | Device-side primitives for FlyDSL kernels: clock and spin timeout, casts, memory fence and L2 invalidate, atomics, global and LDS load/store through element pointers, integer division helpers, wave-level DPP reductions and lane reads, wait counters and the LDS barrier |
| `flydsl/quantization` | The FlyDSL quantizers whose outputs are the operands of the MXFP8 and MXFP4 GEMMs, dense and per expert; gfx1250/ holds the ones of MI455X |
| `hip/base` | Basics every HIP kernel source needs: the GPU architecture of the build and of the current device (arch.h), the check and error macros (macros.h) and the host / device function qualifiers (platform.h) |
| `hip/device` | Device-side instruction wrappers for hand-written MFMA kernels: buffer resource descriptors and global / LDS loads with wait counters (memory.cuh), the MFMA instructions (mfma.cuh), and pinned VGPR / AGPR access (register.cuh) |
| `hip/dtype` | The scalar types of HIP kernels: FP8 E4M3 / E5M2 / E8M0, FP4, and the fp16 / bf16 aliases, with their conversions |
| `hip/group_offsets` | The offset of each group from the group lengths, computed on the device (group_offsets.h) |
| `hip/hipblaslt_matmul` | One hipBLASLt matmul with optional operand scales: descriptors, algorithm heuristic and launch (hipblaslt_matmul.h) |
| `hip/quantization` | The HIP quantizers and dequantizers of FP8, MXFP8, MXFP4 and MXFP6, the stochastic rounding seed, and the layout shuffles of scales and weights (quantization.h) |
| `hip/transpose` | The transpose of a 2-D tensor on the device (transpose.h) |
| `operand_format` | How the operands of the MXFP8 GEMMs are stored (mx.py): `row_major` and gfx1250's `block16`, the shape of their scales, alignment and the storage after an operand, packing, unpacking and the check of a call; a Cell names the one it reads (`operand_format` in its manifest) |
| `triton/gemm_host` | Host-side helpers of the persistent Triton GEMMs: the AMD compiler knobs set for a launch (knobs.py) and the architecture of the current GPU (arch.py); which tiles and knobs a kernel uses, and its tile selection, stay in its Cell |
| `triton/grouped_rows` | Row operations around a grouped GEMM: clearing the rows of the output that belong to no group, and moving the weight gradients of a megatron-style merge |
| `triton/quantization` | The Triton quantizers with one scale per block of 128, for the operands of the blockwise FP8 GEMMs |

A component is found by its `component.yaml`; `python -m primus_turbo.kernels check` verifies each.
The `hip` components are the only source of their headers, and a component that lists `sources`
in its `component.yaml` has those compile units built into the kernels library of the package: a
change to one rebuilds, and may change, every HIP kernel.

## Components of one operator

| Component | Provides |
|---|---|
| `kernels/gemm/_common/ck` | The FP8 GEMM of the Composable Kernel (ck_tile): tile configurations, the instance of a tile by name and launch, for gfx942 and gfx950 (ck_gemm.h, ck_gemm_fp8_run); which tile a shape runs is the Cell's |
| `kernels/grouped_gemm/_common/ck` | The grouped GEMM of the Composable Kernel (ck_tile), bf16 / fp16 and FP8, with groups along M and with a variable K: tile configurations, the instance of a tile by name and launch (ck_grouped_gemm.h); which tile a shape runs is the Cell's |

**Where a component goes is decided by what it is, not by who uses it today.** Code that implements
one operator (the launcher of a library's GEMM, a block the operator's Cells are built from) is
that operator's: `kernels/<operator>/_common/<path>/`, beside its Cells. Code that is of no
operator (an instruction wrapper, a scalar type, a launch cache) is here, also while one operator
is all that uses it. `hip/hipblaslt_matmul` is here because the dense and the grouped GEMM both
launch it.

Of one operator and still here: the quantizers (`hip/quantization`, `flydsl/quantization`,
`triton/quantization`) and the grouped GEMM's helpers (`triton/grouped_rows`, `hip/group_offsets`).
No Cell lists them: the front end calls them. They go to their operator with the Cells that will.

A component of an operator is a component like the ones here: the same `component.yaml`, the same
rules on what it may hold and on how it changes. What differs:

- `common_deps` names it by its path under `kernels/`, `<operator>/_common/<path>`, beside the
  paths of the ones here (`common_deps: [hip/base, gemm/_common/ck]`). A `build` command refers to
  it as `$OPERATOR_COMMON/<path>`; Python code imports it by its full path
  (`primus_turbo.kernels.gemm._common.ck.<module>`).
- Nothing of another operator uses it, and nothing under `common/`: a component here never depends
  on an operator. Two operators that need the same code have it here, or a copy each.
- `<path>` is as here, `<technology>/<component>` or one name, and `_common/` holds nothing but
  components and a `README.md`. Its directory is no Python package: every file of it is shipped
  as package data.

```text
primus_turbo/common/
  <technology>/<component>/        # e.g. flydsl/buffer_ops, hip/mfma, triton/layout; operand_format/ is of none
    component.yaml                 # owner, description; optional common_deps, provenance
    __init__.py                    # a docstring only; so that the component is packaged
    <module>.py ...                # imported as primus_turbo.common.<technology>.<component>.<module>
    <header>.h ...                 # native components: built with -I$COMMON/<technology>/<component>, included by file name
    LICENSE                        # migrated third-party code only
```

```yaml
owner: turbo-core                  # the team that maintains it
description: one or two sentences on what it provides and what it needs
common_deps: [flydsl/layout]       # optional: the other components this one imports
provenance: {kind: migrated, upstream: ..., revision: ..., paths: [...], license: ...}   # optional
```

## What belongs in a component

**Share primitives and knowledge, not kernel implementations.** Three kinds of code are components:

1. **Stable low-level primitives**: hardware instruction wrappers, MFMA / WMMA and TDM primitives,
   buffer and LDS access, atomics and barriers, layout and address computation, DSL building blocks
   (`flydsl/prims`, `flydsl/buffer_ops`, `hip/device`, `hip/dtype`).
2. **Building blocks that several production kernels are compiled from today**
   (`triton/grouped_rows`, the quantizers). They are here because a copy per Cell would be thousands
   of lines that must stay identical for the kernels to stay correct. A Cell that wants a different strategy copies the block into its `src/` and diverges; the
   component is not bent to serve it.
3. **Host-side engines and adapters of external libraries**: the launch cache and autotune engine
   of FlyDSL, the hipBLASLt launcher, and in their operators the CK launch templates.

A component may be Python, native headers, or both, and holds no framework binding, autograd rule
or public operator.

What never becomes a component, however many kernels use it: a complete kernel; a kernel's main
loop, pipeline, epilogue or scheduling written for one kernel; shape-specific tuning tables and the
choice of a configuration; the choice of an implementation by environment variable or global state;
a generic kernel framework, or an abstraction added for needs nobody has yet.

**New code starts in a Cell.** It becomes a component only when a second production kernel is built
from it unchanged; similar code in two Cells is not a reason. Code that still changes often is not a
component yet.

## Dependency rules

```text
Kernel Cell  ──▶  its operator's components  ──▶  common components  ──▶  external libraries
     │                                                   ▲
     ├───────────────────────────────────────────────────┘
     └── never another Cell or another operator's component;  common/ never imports kernels/
```

- A Cell uses a component by listing it in its manifest's `common_deps`. Python code imports it by
  its full path (`from primus_turbo.common.flydsl.buffer_ops import buffer_ops`); native code
  includes its headers, and a `build` command refers to it as `$COMMON/<component>`
  (`-I$COMMON/hip/mfma`), or `$OPERATOR_COMMON/<path>` for one of the operator. A Cell's tests
  and benchmarks declare the components they use the same way.
- A component imports and includes only its own files, the components in its own `common_deps` and
  external libraries. Dependencies between components form no cycle.
- Nothing under `common/`, component or existing utility, Python or native, depends on
  `primus_turbo.kernels`, on any Cell or on a component of an operator.
- A component of an operator is used by the Cells and the components of that operator only.
- Components do not nest, and a component does no work at import (no GPU initialization, no
  compilation, no allocation of device or communication resources).
- `python -m primus_turbo.kernels check` verifies the metadata, the Python imports, the obvious
  native includes and the absence of cycles. It does not analyze native builds beyond that.

## Changing a component

Ordinary kernel work does not edit `common/` or an operator's `_common/`, and a component is never
changed to save a Cell from keeping its own code. A component is the one place where a change
reaches several Cells at once, so it is added or changed in a PR of its own that:

- names its owner and every Cell that lists it in `common_deps`
  (`python -m primus_turbo.kernels list --json` shows them);
- states the compatibility impact;
- treats the earlier performance records of those Cells as no longer valid for the new version;
- validates the affected Cells again, for correctness, compatibility and performance, and reports
  the results per Cell.

A component update that has not been validated in this way does not enter a production path. An
incompatible change is better made as a new component, leaving the Cells on the old one untouched.
