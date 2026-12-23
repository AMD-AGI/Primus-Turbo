# Kernel Cells

A **Kernel Cell** is a kernel implementation unit: the smallest piece of kernel code that is
developed, validated, benchmarked and replaced on its own. It carries its implementation, its
metadata, its correctness tests and its benchmark in one directory. Cells are organized by
operation and target architecture, not by backend, framework or team:

```text
primus_turbo/kernels/<operator>/README.md              # the family: its Cells, harnesses, routing
primus_turbo/kernels/<operator>/<arch>/<cell>/        # <arch>: a gfx ID, or "generic"
  manifest.yaml     # what the Cell is: identity, contract, entry, owner, tests, benchmarks
  src/              # all of its implementation
  tests/            # its correctness tests
  benchmark/        # its benchmark
  results.jsonl     # optional: recorded measurements, append-only
  LICENSE           # migrated third-party code only
```

A Cell is often one GPU kernel, such as a GEMM for one shape. It may equally be a set of kernels
that only make sense together because they share an execution protocol: a DeepEP or ZeroEP
implementation (a runtime context, dispatch and combine kernels that use it, its release), or a
fused MoE pipeline. What makes it one Cell is that it is replaced as a whole, not how many kernels
it launches. There are no Cell types: a multi-kernel Cell has several named entries and states its
protocol in `contract`, nothing else differs.

Several Cells may implement the same operation for the same shapes, in the same or in different
technologies (HIP, FlyDSL, Triton, a library adapter, ...). A Cell for a single shape is as
legitimate as a general one: write a new specialized Cell rather than another shape branch in an
existing kernel.

## Kernel families

`kernels/` routes by kernel family first, then by architecture. A family is an operation that
callers know (`gemm`, `grouped_gemm`, `attention`, a MoE dispatch); precision, quantization
scheme, layout, backend and framework are properties of a Cell, never directories. Each family has
a `README.md` next to its architecture directories: which Cells it has, the harnesses they
implement, how its public operator reaches them, what is known about them and what is still to
migrate.

| Family | Directory | Public operator | Harnesses |
|---|---|---|---|
| Dense GEMM | [`gemm/`](gemm/README.md) | `primus_turbo.pytorch.ops.gemm` and its low-precision variants | `gemm`, `gemm_fp8_tensorwise`, `gemm_fp8_rowwise`, `gemm_mxfp8` |

A family directory is created by its first Cell, together with its `README.md`. General operations
are shared by every team; an operation that really is specific to one workload (a fused diffusion
block, a MoE dispatch-plus-GEMM) is a family of its own, named after the operation, not after the
team or the model.

The existing trees (`primus_turbo/flydsl/`, `triton/`, `pytorch/kernels/`, `jax/`, `csrc/`) remain
where every kernel lives that has not been migrated; see the
[migration guide](../../docs/design/kernel_cells.md) (tracking issue #879).

## Principles

**Share primitives and knowledge, not kernel implementations.** A kernel library used to be
organized to reduce duplicated code, because writing and maintaining code was the expensive part.
With coding agents that cost is small. What is expensive is a change whose effect cannot be
predicted, work that cannot proceed in parallel, and a measurement that no longer describes the
code. So where they conflict, **kernel independence takes precedence over code reuse**:

1. **Cell independence first.** A Cell holds its complete algorithm: its tile loops, main loop,
   software pipeline, epilogue, scheduling and shape strategy are files of the Cell. It can be
   developed, optimized, validated and replaced without reading or touching another kernel.
2. **Duplication is acceptable.** A Cell may start as a copy of another Cell's or an existing
   kernel's algorithm (with its origin, copyright and license kept, see `provenance`) and then
   change it freely. Similar implementations in different Cells are not kept in sync, and nothing
   is extracted into a shared component only to remove duplication.
3. **Explicit change propagation.** A change to one Cell never changes the behavior of another. A
   bug fix or an optimization reaches other Cells by someone deciding, per Cell, that it applies.
4. **Independent validation.** Every Cell has its own correctness and performance evidence, for
   its current source. Evidence is never borrowed from a similar Cell.
5. **Knowledge sharing over implementation sharing.** What is reused across Cells is what was
   learned: why a technique works, when it applies, what was measured, what failed.

Only stable low-level primitives are shared as code ([`common/`](../common/README.md)).

## manifest.yaml

```yaml
operator: gemm                      # the operation; names the directory
arch: gfx950                        # the gfx ID the implementation targets, or generic; names the directory
archs: [gfx942, gfx950]             # generic Cells only (and required there): the gfx IDs it was validated on
backend: hip                        # implementation technology: hip, flydsl, triton, hipblaslt, ck, torch, ...
precision: bf16                     # the data format of the contract: bf16, fp8, mxfp8, ...; or a list of them
frameworks: [pytorch]               # who can call the entry: pytorch, jax, or independent
abi: python                         # how the entry is called: python, c, xla_ffi; or one per named entry
layout: NT                          # optional: the operand layout, where the operation has several
shapes:                             # the shapes the Cell is a candidate for (a prefilter, see below)
  - {m: 4096, n: 4096, k: 4096}     #   an exact shape
  - {m: [1, 16384], n: 4096, k: 4096}   #   or ranges [min, max], both inclusive
contract: >-                        # inputs, outputs, calling convention and execution conditions
  fn(a, b, out): torch tensors on one device; a [m, k], b [n, k], out [m, n] preallocated, all
  bf16, contiguous; out = a @ b.T, enqueued on torch's current stream; k is a multiple of 64;
  raises ValueError for anything else
entry: src/entry.py:gemm_nt         # one entry, or a mapping of named entries (below)
owner: llm-team                     # the team that maintains the Cell
tests: [tests/test_correctness.py]  # its correctness tests, files of the Cell
benchmarks: [benchmark/bench.py]    # its benchmarks, files of the Cell
build: hipcc -shared -fPIC -O3 --offload-arch=gfx950 -I$COMMON/hip/mfma src/k.cu -o $OUT/libcell.so   # optional
common_deps: [hip/mfma]             # optional: the common components the Cell uses
legacy_deps: [primus_turbo.flydsl.utils.asm_block]    # optional: code of the existing trees src/ imports
description: one or two sentences   # optional: approach, required libraries, known limits
status: active                      # optional: active (default) | archived
parent: gemm/gfx950/other_cell      # optional: the kernel ID this Cell was derived from
provenance: {kind: new}             # optional: new | migrated | external-library-adapter (+ upstream, revision, paths, license)
```

| Key | Rule |
|---|---|
| `operator`, `arch` | Must equal the directory names. `operator` and the Cell name are lowercase Python identifiers (`[a-z][a-z0-9_]*`), `arch` is a gfx ID or `generic`. Product names (`mi355x`) are not architectures. |
| `archs` | Required for `arch: generic`, not allowed otherwise: the distinct gfx IDs the Cell was validated on. See [Architecture](#rules). |
| `harness` | Optional: the name of the harness (`primus_turbo/ops/<harness>.py`) whose contract the Cell implements, when it is not the operator's own. An operator is a kernel family (`gemm`, `grouped_gemm`, `attention`); its variants with another signature (FP8 with per-tensor scales, MXFP8, ...) are Cells of the same operator that name their harness: `operator: gemm`, `harness: gemm_fp8_tensorwise`. |
| `supports` | Optional: `src/<file>.py:<function>`, the Cell's answer to whether it can execute a request its `shapes` cover. See [Shape matching](#shape-matching). |
| `backend`, `precision` | Lowercase names with no central list: a new technology or format is a new name in a new Cell. `backend` is an attribute to filter by, never a directory level and never a dispatch unit. `precision` is one name, or a list when one implementation handles several formats (`[bf16, fp16]`); each is a claim its tests cover. |
| `frameworks` | A nonempty list from `pytorch`, `jax`, `independent`. See [Frameworks](#frameworks-and-entry-abi). |
| `abi` | `python`, `c` or `xla_ffi`: one name for the Cell, or a mapping with exactly the names of `entry` when its entries differ (`{create: python, dispatch: c}`). See [Frameworks](#frameworks-and-entry-abi). |
| `layout` | Only where the operation has more than one operand layout. One name, or a list of names for a Cell that implements several: its `entry` is then a mapping with one entry named after each layout in lowercase (`layout: [NT, NN, TN]`, `entry: {nt: ..., nn: ..., tn: ...}`). |
| `shapes` | A nonempty list. Every item gives the same fields, each an exact positive integer or `[min, max]`. One exact item is an exact-shape Cell, several items a small set, ranges a shape family, wide ranges on every field a general fallback. The fields are the operation's: `m, n, k` for a GEMM, `ranks, tokens, hidden, experts` for a MoE dispatch. All Cells of one operator use the same fields, so that their claims can be compared; the first Cell of an operator chooses them. |
| `contract` | The entry's arguments with their types, dtypes and dimensions in terms of the shape fields; what is written where; every execution condition the shapes cannot express (strides and contiguity, alignment, divisibility, quantization format and scale granularity); stream and synchronization behavior; for a Cell with a runtime context, how it is created, used and released; and what happens outside the supported domain. Cells of one operator that state the same contract are interchangeable and comparable. |
| `entry` | `src/<file>.py:<function>` for an entry with `abi: python`, `<built library>:<symbol>` for one with a native ABI (which needs `build`). Either one reference, or a mapping of entry names to references for a Cell of several kernels: `{create: ..., dispatch: ..., combine: ..., destroy: ...}`. Relative, inside the Cell, no `..`. |
| `owner` | A stable lowercase team name, never a person and never a placeholder. |
| `tests`, `benchmarks` | Nonempty lists of files inside the Cell. |
| `build` | A command or list of commands run in the Cell directory, writing to `$OUT`. It may use the Cell's own files, `$COMMON/<component>` for components listed in `common_deps`, and external dependencies the toolchain provides (ROCm, hipBLASLt, ...). No `..`. Run by [`python -m primus_turbo.kernels build`](#building-and-loading), which also sets `$HIPCC`, `$ROCM_HOME`, `$ARCH_FLAGS` (`--offload-arch=` for each architecture of the Cell), `$CELL` and `$THIRD_PARTY` (the `3rdparty/` directory of a source checkout, for a Cell that needs a submodule's headers; an installed package has none, so such a Cell is built from a checkout). |
| `common_deps` | Component paths relative to [`primus_turbo/common/`](../common/README.md). Every component the Cell imports, includes or builds against must be listed. |
| `legacy_deps` | Modules of `primus_turbo` outside `kernels/` and outside the components that the implementation imports (`primus_turbo.flydsl.utils.asm_block`). Every one must be listed; a listed package covers its submodules. See [Dependencies](#rules). |

`operator` is the kernel family (see [Kernel families](#kernel-families)). A Cell's
[harness](../ops/README.md) is `primus_turbo/ops/<harness>.py`, by default `ops/<operator>.py`; a
variant of the family with another signature (another scale layout, another operand format)
names its own with `harness`. Where the harness exists it defines the shape fields, the layouts
and the precisions, and `check` holds the manifests to them: `layout` is then required and one of
the harness's, and a `precision` the harness does not define is an error until the harness is
extended. The Cell's `contract` then states the harness signature it implements plus what is
specific to the Cell, and its `tests` and `benchmarks` call the harness. Without a harness these
three keys carry the whole definition, and they remain provisional: they narrow as harnesses
arrive.

Unknown keys are errors. `python -m primus_turbo.kernels check` verifies all of the above.

## Frameworks and entry ABI

Primus-Turbo serves PyTorch and JAX. Each framework keeps its own public API, runtime, autograd
(or JVP/VJP rules) and binding layer: `primus_turbo/pytorch/` with `csrc/pytorch/`, and
`primus_turbo/jax/` with the XLA FFI handlers in `csrc/jax/`. A Cell sits below that boundary. It
never defines a public operator, a `torch.autograd.Function`, a custom-op registration or a JAX
primitive; the frontends call Cells.

`frameworks` says who can call the entry, `abi` how:

| `frameworks` | `abi` | The entry is | Typical use |
|---|---|---|---|
| `[independent]` | `c` | an `extern "C"` symbol taking raw device pointers, sizes and a stream | device code shared by both frameworks; each frontend binds it |
| `[independent]` | `python` | a Python callable taking pointers or buffers of no framework | a DSL launcher both frontends call |
| `[pytorch]` | `python` | a Python callable taking torch tensors, on torch's current stream | Triton and FlyDSL kernels launched from torch |
| `[jax]` | `python` | a Python callable taking JAX arrays | a kernel called from JAX's Python side |
| `[jax]` | `xla_ffi` | an XLA FFI handler symbol | a kernel bound directly as an XLA custom call |
| `[pytorch, jax]` | `python` | one Python callable validated with both | a launcher that accepts either array type |

- A **framework-independent** Cell (`independent`) takes no framework object, so it has no
  framework execution semantics of its own; its contract states the pointer, size and stream
  arguments. Sharing device-side code this way is encouraged, because one implementation then
  serves both frontends, but it is not required.
- A **framework-specific** Cell is fine when the kernel depends on a framework's runtime (torch's
  stream and allocator, XLA's FFI buffers and execution model). Its contract states those
  semantics. The same device code for the other framework is another Cell, or the framework's own
  binding of an independent Cell.
- A framework listed in `frameworks` is a claim like a shape: the Cell's tests cover it.
- `abi` may differ between the entries of one Cell: a runtime context created from Python and
  kernels entered through C symbols is `abi: {create: python, dispatch: c, destroy: python}`.
  `frameworks` still describes the Cell as a whole; `xla_ffi` on any entry means `[jax]`.
- Frameworks are never a directory level. `kernels/pytorch/...` or `kernels/<operator>/jax/...`
  does not exist; the checker rejects any directory below an operator that is neither a gfx ID
  nor `generic`.

## Shape matching

`shapes`, and `Cell.covers(shape)` which evaluates it, is a **prefilter for candidates**. A covered
shape is one the Cell may be considered for; it is not a statement that the kernel can execute the
request. Execution also depends on things a list of integer ranges does not say: strides and
contiguity, alignment, layout, divisibility of a dimension by a tile or block size, the quantization
format and scale granularity, the framework and device. Those conditions are stated in `contract`,
and the kernel itself refuses what it cannot run.

A Cell that cannot run everything inside its `shapes` answers the full question with a function
of its own, named by the optional manifest key `supports`:

```yaml
supports: src/supports.py:supports
```

```python
def supports(request) -> bool:
    return request["contiguous"] and request["k"] % 64 == 0   # fields of the harness's request
```

- `request` describes one call without the data. Its form is defined by the Cell's harness
  (`harness.request(...)`); the family README lists its fields.
- The dispatcher asks before it calls: a Cell is a candidate when it declares the layout and
  precision, its `shapes` cover the call, and `supports` agrees (`harness.supported`). A Cell
  without the key is a candidate for everything its `shapes` cover.
- The function is deterministic and pure: the same request gives the same answer, on any machine.
  It does not touch a GPU, time anything, read environment variables or tuning state, or import a
  framework. Keep it in a file of its own so that asking does not import the kernel.
- It is ordinary code, not a constraint language. No constraint DSL is planned.
- It never widens the claim: a request outside `shapes` is not supported whatever it returns, and
  the kernel still refuses unsupported input by itself. The Cell's tests check that the two agree
  (`harness.check_supports`).

## Rules

**Identity.** The kernel ID is `<operator>/<arch>/<cell>`, the path under `kernels/`. It is unique
because it is a path, and a manifest that names another operator or arch than its directory is
invalid. A kernel ID is never renamed or reused, and `operator`, `arch`, `backend`, `frameworks`,
`abi`, `layout` and `contract` do not change for it: a different contract, algorithm or technology
is a new Cell (with `parent:` when derived). A claim may widen when the tests are extended to it:
`precision`, the `archs` of a generic Cell, `shapes`, or a further named entry. It never narrows for
callers without a new Cell. Nothing in a manifest says that a kernel
is better than another; that is what measurements are for.

**Naming.** A Cell name says what distinguishes the Cell, in this order, each part used only when
it helps and none of them required. A scale layout that the precision does not already say
(`tensorwise`, `rowwise`) is part of the specialization: `fp8_tensorwise_ck`.

```text
<precision>_<layout>_<specialization>_<backend>[_<variant>]
```

| Name | Meaning |
|---|---|
| `bf16_nt_4096x4096x4096_hip` | one fixed shape |
| `bf16_nt_small_m_flydsl` | specialized for small M |
| `bf16_nt_persistent_triton` | persistent GEMM |
| `mxfp8_nt_splitk_flydsl` | split-K |
| `bf16_nt_tdm_flydsl` | built on TDM |
| `bf16_variable_k_flydsl` | grouped GEMM with variable K |
| `intranode_v2_flydsl` | DeepEP V2 |
| `bf16_nt_general_hip` | general implementation |

`precision` and `layout` are left out when the Cell covers several or the operator has none
(a library adapter for three layouts and three precisions); with several precisions and one
main one, the name carries the main one. A Cell for one framework may end in `_jax` or `_torch`.
The name is a description for people: the manifest is what tools read, and the operator and the
architecture are not repeated in the name because they are directories.

**Architecture.** `arch` identifies what the implementation was written and validated for. It is
metadata for development, review and (later) selection. It is not a parameter of any public
operator and must not become one: callers of `primus_turbo.pytorch.ops` or `primus_turbo.jax` never
pass an architecture.

- Code written for one architecture (its instructions, its tile sizes, its tuning) lives under
  that gfx ID: `kernels/<operator>/gfx950/<cell>/`.
- Code whose source does not depend on the architecture (a Triton kernel, a FlyDSL kernel that
  takes the architecture as a parameter) lives under the reserved directory `generic`:
  `kernels/<operator>/generic/<cell>/`, with `archs` listing the gfx IDs it was validated on. `generic`
  is not a fallback and not a claim to run everywhere: the Cell claims exactly `archs`, and its
  evidence is given for each of them separately.
- `discover(arch="gfx950")` and `list --arch gfx950` return the gfx950 Cells and the generic Cells
  whose `archs` contain gfx950.
- An implementation that needs a different source per architecture is one Cell per architecture,
  not a generic Cell with architecture branches.

**Honest coverage.** `shapes` and `frameworks` are claims: claim only what the tests validate.
Inputs outside the contract are refused (a Python entry raises, a native entry returns a nonzero
status), never computed wrong and never sent silently to another implementation.

**Dependencies.** What a file of a Cell may depend on is set by what the file is for:

| Files | May depend on |
|---|---|
| **Implementation**: `src/`, and everything else that is neither a test nor a benchmark | its own Cell (`primus_turbo.kernels.<operator>.<arch>.<cell>...`, or relative imports inside the Cell); components listed in `common_deps`; external libraries (torch, jax, triton, flydsl, ROCm, ...); during the transition, existing shared helpers of the legacy trees, each listed in `legacy_deps`. **Never another Cell**, never `primus_turbo.kernels` (the tools). |
| **Tests**: `tests/`, and files listed in `tests` | all of the above, plus other implementations (other Cells, the production operator, a vendor library) to compare with. A comparison is additional: every Cell keeps a correctness reference that shares no code with any kernel (a plain fp32/fp64 computation). |
| **Benchmarks**: `benchmark/`, and files listed in `benchmarks` | all of the above, plus other Cells as baselines. |
| `primus_turbo/common/` | never any Cell. |

Native code follows the same rule: a Cell's implementation sources include their own headers,
headers of declared components and external headers reached through an include path, and never a
header of another Cell. `check` reads `#include` lines and the `$COMMON/...` references of `build`
to catch the obvious violations; it does not resolve include paths, macros or link lines, so
reviewers still read the build. Every file of a Cell is a real file: no symlinks.

What two Cells both need is copied, and stays copied if it is algorithm: a tile implementation, a
main loop, a pipeline, an epilogue, a scheduling or selection strategy belongs to each Cell
however many Cells have one like it. Only a stable low-level primitive is a candidate for a
[common component](../common/README.md), in a PR of its own. The test is not how many kernels use
a piece of code but what it is: if a Cell that wanted a different performance strategy would have
to change it, it is not a primitive.

`legacy_deps` makes the remaining coupling to the existing trees visible instead of implicit: an
implementation file that imports `primus_turbo.<anything>` outside its Cell and the components
fails `check` unless the module is listed. The list is what the Cell still shares with code that
has no owner contract. It is for the transition and for primitives only: code that would qualify
as a common component but has not been moved yet (instruction wrappers, buffer and LDS access,
barriers, address computation). Algorithm that lives in the existing trees (a kernel module, a
tile, a pipeline, a tile-selection or tuning heuristic) is copied into the Cell, not listed here.
Tests and benchmarks may import the production operator to compare with and need not list it.

**No implicit work or state.** Importing `primus_turbo`, `primus_turbo.kernels` or a Cell's modules
must not initialize a GPU, compile, build, autotune, allocate device or communication resources,
or read tuning state. A Cell compiles on first call or in an explicit setup function. A Cell that
needs state between calls (symmetric memory, peer mappings, communication queues, a compiled
program cache) makes it an explicit **runtime context**: an entry creates it, the kernels take it
as an argument, and an entry releases it. The contract states who owns the context, on which
devices and ranks it lives, when it may be reused, and what must be complete before it is
released. No hidden module-level state. Nothing imports Cells implicitly: there is no `__init__.py`
that lists them.

**Ownership.** `owner` is the team responsible for the Cell: its correctness and performance on
what it claims, regressions reported against it, review of changes to it, its archiving or
hand-over. Another team that wants a different approach adds its own Cell next to it rather than
editing this one. An owner change is an explicit hand-over stated in the PR that makes it.
Ownership never affects which kernel is considered faster.

## Changes that concern several Cells

Cells that started from the same code, or implement the same technique, do not change together.
When a bug or an optimization is found in one of them:

```text
discover a bug or an optimization
  -> identify the Cells it may concern        (parent, provenance, the same technique)
  -> decide for each Cell whether it applies  (the code may have diverged; the bug may not exist there)
  -> change the Cells where it does, each on its own
  -> validate each changed Cell               (its own tests)
  -> benchmark each changed Cell              (its own run, new records)
  -> focused PRs
```

- Nothing synchronizes similar code automatically, and a fix is never assumed to apply to every
  related Cell. There is no propagation tool or service, and none is planned.
- `parent` and `provenance` are how related Cells are found, so code that was copied always says
  where it came from: the kernel ID or the upstream paths and revision.
- **Propagate the test rather than the code.** When a bug is found, add the case that exposes it
  to the operator's shared tests or harness where there is one. Every Cell of the operator then
  meets that case in its next validation, whether or not anyone thought of it as related.
- Correctness and performance results of one Cell are never evidence for another, and results of a
  Cell before a change are not evidence for it after the change.
- A Cell with a confirmed correctness problem is not a valid candidate for automatic selection
  until it is fixed and validated again. It is set to `status: archived` in the PR that reports the
  problem, which takes it out of every selection, and back to `active` in the PR that fixes it.

A change to a common component is the one case where several Cells change at once, so it is
handled as such: the PR names every Cell that lists the component in `common_deps`, their earlier
performance records are not evidence for the new version, the affected Cells are validated and
measured again, and a component update that has not been validated in this way does not reach a
production path.

## Knowledge

Record what is reusable as knowledge, where the next agent will look:

- in the Cell: the manifest's `description` (approach, required libraries, known limits) and
  comments at the code they explain;
- across Cells: the existing kernel optimization knowledge base and skills
  ([`agent/skills/kernel-optimize`](../../agent/skills/kernel-optimize/SKILL.md)): architecture
  characteristics, tile design and selection, MMA scheduling, memory access patterns, LDS layout
  and swizzling, pipeline and synchronization strategies, bottlenecks, attempts that failed,
  known bugs and their fixes.

A finding worth reusing states the principle, the conditions under which it applies, what was
measured, and where an implementation can be read. Another agent then applies it to its own Cell
and measures it there. No separate knowledge system is added for this.

## Building and loading

```bash
python -m primus_turbo.kernels build [<kernel id> ...] [--force]   # default: every Cell with a build step
```

```python
from primus_turbo import kernels
fn = kernels.entry("<operator>/<arch>/<cell>", "<entry name>")   # a callable with the harness's signature
```

- **One Cell, one build.** `build` runs the Cell's `build` commands (`bash -euo pipefail`, in the
  Cell directory) into a directory of its own. A Cell that does not compile fails alone: nothing
  else is rebuilt or broken, and the package's own extension (`setup.py`, `csrc/`) is not involved.
- **Cached by source.** The result is kept under `~/.cache/primus_turbo/kernels/<kernel id>/<key>/`
  (`PRIMUS_TURBO_KERNEL_CACHE` moves it). The key covers everything the result depends on: the
  Cell's source hash (manifest, `src/`, the components it uses), the compiler version, the ROCm and
  hipBLASLt versions, the content of the `$THIRD_PARTY` directories the build names, the C
  signature of the harness, and `HIPCC_COMPILE_FLAGS_APPEND` / `HIPCC_LINK_FLAGS_APPEND`. A change
  of any of them is another build, never a stale one. A command writes to `$OUT`, which
  becomes the cached build only when every command succeeded; a failed build leaves nothing and
  raises `BuildError` with the end of its log.
- **`kernels.entry(cell, name=None)`** returns an entry as a callable. A Python entry is imported.
  A native entry with `abi: c` is built if needed, loaded with ctypes and bound by the Cell's
  harness, whose `bind_native` defines the C signature (see [the harnesses](../ops/README.md));
  a contract without a harness has no native Cells yet.
  The framework that owns the GPU runtime is imported first: the Cell's library uses the ROCm
  libraries already loaded in the process and carries no path to another copy.
- **Installed packages.** The files of every Cell are part of the wheel (`setup.py`:
  `KERNEL_CELL_PACKAGE_DATA`), so `list`, `check`, Python entries and native builds on first use
  work from an installed package. `PRIMUS_TURBO_BUILD_KERNEL_CELLS=1` at install time also
  compiles the native Cells of the build's architectures into `<cell>/_built/` and ships them;
  a shipped build of the Cell's current source is used before the cache and needs neither a
  compiler nor a source checkout where it runs; use the ROCm version it was built with. It is off by default, and a Cell that does not build is reported and left out,
  never failing the install. A Cell whose build needs `$THIRD_PARTY` can only be shipped this way.
  Delete `build/lib*` before building a wheel from a tree that was built before: setuptools never
  removes files from it, so a Cell that was renamed or deleted since would be shipped as well.
- **Own symbols.** A Cell's library exports its entries only (`-fvisibility=hidden`) and links
  with `-Wl,-Bsymbolic`. Device kernels are exported weak symbols whatever the visibility flag,
  and a Cell copied from production code defines the same names as the package's own library:
  without `-Bsymbolic` the Cell would launch whichever copy the process loaded first, and a
  change to the Cell's kernel would silently not run.
- **Not selection.** `entry` loads the Cell it is given. It does not choose a Cell, check a
  request against the contract, or fall back to another implementation.

## Using Cells from a public operator

Callers of `primus_turbo.pytorch.ops` (and later `primus_turbo.jax`) change nothing: a family's
existing dispatcher takes its Cells as candidates next to its existing kernels. The unit that
competes is the implementation, not the technology. The dispatcher resolves a call to one
implementation, records it, and runs it; there are three ways to select:

| Mode | What may run | A call it does not take |
|---|---|---|
| **Auto** (nothing pinned) | any implementation. With auto-tune, the fastest of all that take the call, each timed by itself; otherwise the default backend | another backend's implementation |
| **Backend pin** (`BF16:TRITON`) | the Cells of that backend, then its existing kernel | raises |
| **Kernel pin** (`BF16:<kernel id>`) | that Cell only | raises |

- **Off by default.** Auto and a backend pin include Cells only with `PRIMUS_TURBO_KERNEL_CELLS`;
  while it is off a dispatcher runs its existing kernels and nothing else. A kernel pin needs no
  switch. The exception is a [migrated kernel](../../docs/design/kernel_cells.md#migrating-an-existing-kernel):
  its Cell *is* the backend's existing kernel for the calls that moved.
- **`PRIMUS_TURBO_KERNEL_CELLS=1` takes only Cells with [evidence](#evidence)** for their current
  source that can be loaded here (built, or buildable). The others are left out with one warning.
  A Cell named in a list of kernel IDs, or pinned, is taken as named: that is how a Cell under
  development is tried.
- **Which Cells can run a call** is decided before any is called: the device's architecture, the
  manifest's `backend`, harness, layout, precision and `shapes`, then the Cell's `supports`. A Cell
  that refuses a call all of these accept contradicts its own contract. That raises
  `RuntimeError`; no other kernel runs in its place, so a timing or a report is always of the
  implementation it names.
- **Auto-tune** caches its winner per architecture, shape, dtypes, transpositions, strides,
  alignment and accumulation. Without auto-tune a backend takes its Cells in a fixed order (the
  listed order, otherwise the narrowest `shapes` first), which measures nothing.
- **Reports** (`dispatch_report()`) give the kernel ID that ran, `legacy/<backend>` for a kernel
  that is not a Cell.
- Nothing picks a Cell from recorded timings.

Which families and which of their variants are wired this way, with their variables and what
does not go through Cells, is in each family's README.

## Discovery and checking

A directory `kernels/<operator>/<arch>/<cell>/` with a `manifest.yaml` is a Cell. That is the whole
registration: there is no list of kernels, no dispatch table, no shared benchmark or test list, and
no `__init__.py` to edit. Adding a Cell changes only files inside its own directory, so Cells added
concurrently by different agents or teams do not conflict.

```bash
python -m primus_turbo.kernels list [--operator <operator>] [--arch <gfx id>] [--json]
python -m primus_turbo.kernels check        # exit 1 on any violation
```

```python
from primus_turbo import kernels
cells, errors = kernels.discover(operator="<operator>", arch="<gfx id>")   # reads manifests only
cell = kernels.by_id("<operator>/<arch>/<cell>")
cell.archs, cell.precisions, cell.harness, cell.frameworks, cell.abis, cell.entries
cell.covers(shape)                                                         # the shape prefilter
```

`check` walks the whole `kernels/` tree rather than only the manifests it finds, so code cannot
avoid it by not having one. It reports:

- a directory at the Cell level without a `manifest.yaml`, a file at the operator level other than
  its `README.md` or at the architecture level (including an `__init__.py`), a level below an operator that is neither a gfx ID nor
  `generic`, and a manifest inside a Cell;
- an invalid manifest or `component.yaml`, each with the Cell or component it belongs to;
- implementation code that imports or includes another Cell, a relative import or include that
  leaves the Cell, a component that is used but not declared, a declared component that does not
  exist, and cycles between components;
- implementation code that imports other `primus_turbo` code not listed in `legacy_deps`, and a
  listed module that does not exist;
- a Cell whose shape fields, layout or precisions are not the ones its harness defines, or that
  names a harness that does not exist; without a harness, Cells of one operator whose `shapes` use
  different fields (the Cells that differ from the fields most Cells of the operator use);
- anything under `primus_turbo/common/` that depends on a Cell;
- a `results.jsonl` line that is not a JSON object, lacks a required key (`kind`, `time`,
  `kernel`, `source`, `commit`, `command`, `shape`, `environment`, `result`) or is a record of
  another kernel.

A damaged file (binary garbage, truncated YAML or JSON, unparsable Python) is reported as an error
of that file; it does not stop the check of the others.

These functions read metadata and source text. They import no Cell, need no GPU, no built
extension, no torch and no JAX (PyYAML only), and they select, build and load nothing. The check
runs as the `check-kernel-cells` pre-commit hook, and therefore in CI's lint job. Its own tests run
anywhere:

```bash
pytest --noconftest tests/pytorch/core/test_kernel_cell.py        # no build, no GPU
```

An import assembled from strings at run time is not seen, so reviewers still read the code.

## Tests, benchmarks and evidence

A Cell's tests and benchmark are its own files and import the Cell by its full package path:

```bash
pytest --import-mode=importlib primus_turbo/kernels/<operator>/<arch>/<cell>
python -m primus_turbo.kernels.<operator>.<arch>.<cell>.benchmark.bench
```

- `--import-mode=importlib` lets test files of different Cells share a base name. `tests/conftest.py`
  does not apply here: a Cell's tests select their devices themselves and skip, with the reason, on
  an architecture the Cell does not claim or without a framework they need.
- Tests compare with an independent reference on every claimed exact shape, and for a range on its
  boundaries and on the shapes consumers use. Where the operator has a harness, the comparison is
  the harness's `check`, not a tolerance of the Cell's own. They cover each framework in `frameworks` (an
  `independent` Cell is exercised through at least one binding or a raw-pointer harness), what the
  contract says about inputs outside the domain, and for a Cell with a runtime context its
  creation, reuse and release. A range also gets a shape that is not a multiple of the tile. The
  output is pre-filled (NaN) so that an unwritten element fails, and memory around it is checked
  to be untouched.
- A benchmark times the Cell and the applicable baselines (other Cells of the same contract, the
  current production path, the vendor library) in one run, on the same devices and inputs, after a
  correctness check, and prints per-shape results. Where the operator has a harness, that run is
  the harness's `bench`. A single-GPU kernel is timed on one GPU; a
  multi-GPU Cell on the rank count and topology it claims, stating both. Numbers from different
  runs, GPUs, rank counts, frameworks or software stacks are not compared.
- `results.jsonl` is where measurements worth citing are kept: one JSON object per line, appended
  by the benchmark through `primus_turbo.ops.records.append` (never typed or edited by hand), with
  the kind (`validate` or `bench`), UTC time, kernel ID, a hash of the Cell's source, commit,
  command, shape, environment (GPU model and count, gfx arch, ROCm, framework and backend library
  versions), a hash of the harness that judged it, for a native Cell the build key, and the result
  with the baselines of the same run. A record describes the source its hash names; after the
  implementation changes, measure again. The PR quotes the command and its output.

### Evidence

A Cell has correctness evidence when, for every layout and precision it claims, its
`results.jsonl` holds `validate` records of its **current source** and **current harness**, and the
latest one of every shape passed. Records of other code are kept as history and count for nothing.

```bash
python -m primus_turbo.kernels evidence [<kernel id> ...]   # pass | fail | stale | missing; exit 1 unless all pass
```

Any edit to the manifest, `src/`, a component the Cell uses, or `primus_turbo/ops/<harness>.py`
makes the evidence stale. Until it is recorded again the Cell is not a candidate of
`PRIMUS_TURBO_KERNEL_CELLS=1`. So the last step of a change is `benchmark.bench --record`, on the
final source. Evidence says the Cell was correct on the recorded shapes; it does not say it is fast.

HIP sources in a Cell use the repository's source extensions (`.cu`, `.cpp`, `.h`); `*.hip` is
git-ignored as hipify output.
