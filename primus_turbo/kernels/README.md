# Kernel Cells

A **Kernel Cell** is one independent kernel in one directory. It carries its implementation, its
metadata, its correctness tests and its benchmark, and it is developed, reviewed, measured and
retired on its own. Kernels are organized by operation and target architecture, not by backend and
not by team:

```text
primus_turbo/kernels/<operator>/<arch>/<cell>/
  manifest.yaml     # what the Cell is: identity, contract, entry, owner, tests, benchmarks
  src/              # all of its implementation
  tests/            # its correctness tests (pytest)
  benchmark/        # its benchmark
  results.jsonl     # optional: recorded measurements, append-only
  LICENSE           # migrated third-party code only
```

Several Cells may implement the same operation for the same shapes, in the same or in different
technologies (HIP, FlyDSL, Triton, a library adapter, ...). A Cell for a single shape is as
legitimate as a general one: write a new specialized Cell rather than another shape branch in an
existing kernel.

This is the foundation only (tracking issue #879). No public operator dispatches to a Cell yet,
nothing here builds or loads one, and the existing trees (`primus_turbo/flydsl/`, `triton/`,
`pytorch/kernels/`, `csrc/kernels/`) are unchanged and remain where existing kernels live. See the
[migration guide](../../docs/design/kernel_cells.md).

## manifest.yaml

```yaml
operator: gemm                      # the operation; names the directory
arch: gfx950                        # the gfx ID the implementation targets; names the directory
backend: hip                        # implementation technology: hip, flydsl, triton, hipblaslt, ck, torch, ...
precision: bf16                     # the data format of the contract: bf16, fp8, mxfp8, ...
layout: NT                          # optional: the operand layout, where the operation has several
shapes:                             # what the Cell applies to
  - {m: 4096, n: 4096, k: 4096}     #   an exact shape
  - {m: [1, 16384], n: 4096, k: 4096}   #   or ranges [min, max], both inclusive
contract: >-                        # inputs, outputs and calling convention of the entry
  fn(a, b, out): a [m, k], b [n, k], out [m, n] preallocated, all bf16, contiguous;
  out = a @ b.T, enqueued on torch's current stream; raises ValueError outside `shapes`
entry: src/entry.py:gemm_nt         # a Python function under src/, or <built library>:<symbol>
owner: llm-team                     # the team that maintains the Cell
tests: [tests/test_correctness.py]  # its correctness tests, files of the Cell
benchmarks: [benchmark/bench.py]    # its benchmarks, files of the Cell
build: hipcc -shared -fPIC -O3 --offload-arch=gfx950 src/k.cu -o $OUT/libcell.so   # optional
common_deps: [flydsl/buffer_ops]    # optional: the common components src/ imports
description: one or two sentences   # optional: approach, required libraries, known limits
status: active                      # optional: active (default) | archived
parent: gemm/gfx950/other_cell      # optional: the kernel ID this Cell was derived from
provenance: {kind: new}             # optional: new | migrated | external-library-adapter (+ upstream, revision, paths, license)
```

| Key | Rule |
|---|---|
| `operator`, `arch` | Must equal the directory names. `operator` and the Cell name are lowercase Python identifiers (`[a-z][a-z0-9_]*`), `arch` is a gfx ID. Product names (`mi355x`) are not architectures. |
| `backend`, `precision` | Lowercase names with no central list: a new technology or format is a new name in a new Cell. `backend` is an attribute to filter by, never a directory level and never a dispatch unit. |
| `layout` | Only where the operation has more than one operand layout. |
| `shapes` | A nonempty list. Every item gives the same fields, each an exact positive integer or `[min, max]`. One exact item is an exact-shape Cell, several items a small set, ranges a shape family, wide ranges on every field a general fallback. Constraints a range cannot express (for example "k is a multiple of 64") go in `contract`, and the kernel refuses what it does not support. |
| `contract` | States the entry's arguments with their dtypes and dimensions in terms of the shape fields, what is written where, stream and synchronization behavior, and what happens outside the supported domain. Cells of one operator that state the same contract are interchangeable and comparable. |
| `entry` | `src/<file>.py:<function>`, or `<library>:<symbol>` for a native kernel, which then needs `build`. Relative, inside the Cell, no `..`. |
| `owner` | A stable lowercase team name, never a person and never a placeholder. |
| `tests`, `benchmarks` | Nonempty lists of files inside the Cell. |
| `build` | A command or list of commands run in the Cell directory, writing to `$OUT`, using only files of the Cell. It is declared here so that a native Cell is self-describing; no shared tool runs it yet, the Cell's own tests and benchmark do. |
| `common_deps` | Component paths relative to [`primus_turbo/common/`](../common/README.md). Every component the code imports must be listed. |

Unknown keys are errors. `python -m primus_turbo.kernels check` verifies all of the above.

## Rules

**Identity.** The kernel ID is `<operator>/<arch>/<cell>`, the path under `kernels/`. It is unique
because it is a path, and a manifest that names another operator or arch than its directory is
invalid. A kernel ID is never renamed or reused, and `operator`, `arch`, `backend`, `precision`,
`layout` and `contract` do not change for it: a different contract, algorithm or technology is a
new Cell (with `parent:` when derived). Nothing in a manifest says that a kernel is better than
another; that is what measurements are for.

**Architecture.** `arch` identifies what the implementation was written and validated for. It is
metadata for development, review and (later) selection. It is not a parameter of any public
operator and must not become one: callers of `primus_turbo.pytorch.ops` never pass an architecture.
An implementation validated on two architectures is two Cells, each claiming what was validated on
its target.

**Honest coverage.** `shapes` is a claim: claim only what the tests validate. Inputs outside the
claim are refused (a Python entry raises, a native entry returns a nonzero status), never computed
wrong and never sent silently to another implementation.

**Isolation.** A Cell imports only:

- its own files, by its full package path (`from primus_turbo.kernels.<operator>.<arch>.<cell>.src import ...`)
  or relatively inside `src/`;
- the common components listed in its `common_deps`;
- external libraries (torch, triton, flydsl, ...);
- during the transition, existing shared helpers of the legacy trees (for example
  `primus_turbo.flydsl.utils`). It never imports an existing kernel module in order to reuse its
  main loop, and reviewers treat a dependency on legacy internals as a finding to justify.

It never imports another Cell and never imports `primus_turbo.kernels` (the tools). A helper two
Cells need is copied until it has proved stable, then proposed as a common component in a PR of its
own. Every file of a Cell is a real file: no symlinks.

**No work at import.** Importing `primus_turbo`, `primus_turbo.kernels` or a Cell's modules must
not initialize a GPU, compile, build, autotune or read tuning state. A Cell compiles on first call
or in an explicit setup function. Nothing imports Cells implicitly: there is no `__init__.py` that
lists them.

**Ownership.** `owner` is the team responsible for the Cell: its correctness and performance on
what it claims, regressions reported against it, review of changes to it, its archiving or
hand-over. Another team that wants a different approach adds its own Cell next to it rather than
editing this one. An owner change is an explicit hand-over stated in the PR that makes it.
Ownership never affects which kernel is considered faster.

## Discovery

A directory `kernels/<operator>/<arch>/<cell>/` with a `manifest.yaml` is a Cell. That is the whole
registration: there is no list of kernels, no dispatch table, no shared benchmark or test list, and
no `__init__.py` to edit. Adding a Cell changes only files inside its own directory, so Cells added
concurrently by different agents or teams do not conflict.

```bash
python -m primus_turbo.kernels list [--operator gemm] [--arch gfx950] [--json]
python -m primus_turbo.kernels check        # every Cell and component; exit 1 on a violation
```

```python
from primus_turbo import kernels
cells, errors = kernels.discover(operator="gemm", arch="gfx950")   # reads manifests only
cell = kernels.by_id("gemm/gfx950/exact_4096")
cell.covers({"m": 4096, "n": 4096, "k": 4096})
```

These read metadata. They import no Cell, need no GPU and no kernel backend (PyYAML only), and they
select, build and load nothing. `check` also reads the Cells' Python sources as text to enforce the
import rules above; an import assembled from strings at run time is not seen, so reviewers still
read the code.

Operator namespaces are created by the first Cell that needs one. General operations (`gemm`,
`grouped_gemm`, `attention`) are shared by every team; an operation that really is specific to one
workload (a fused diffusion block, a MoE dispatch-plus-GEMM) gets an operator namespace of its own,
named after the operation, not after the team or the model.

## Tests, benchmarks and evidence

A Cell's tests and benchmark are its own files and import the Cell by its full package path:

```bash
pytest --import-mode=importlib primus_turbo/kernels/<operator>/<arch>/<cell>
python -m primus_turbo.kernels.<operator>.<arch>.<cell>.benchmark.bench
```

- `--import-mode=importlib` lets test files of different Cells share a base name. `tests/conftest.py`
  does not apply here: a Cell's tests select their device themselves and skip, with the reason, on
  an architecture other than the Cell's.
- Tests compare with an independent reference on every claimed exact shape, and for a range on its
  boundaries and on the shapes consumers use. They also cover what the contract says about inputs
  outside the domain.
- A benchmark times the Cell and the applicable baselines (other Cells of the same contract, the
  current production path, the vendor library) in one process on one GPU, on the same inputs,
  after a correctness check, and prints per-shape results. Numbers from different runs, GPUs or
  software stacks are not compared.
- `results.jsonl` is where measurements worth citing are kept: one JSON object per line, appended
  by the benchmark (never typed or edited by hand), with at least the kind (`validate` or
  `bench`), UTC time, commit, command, shape, environment (GPU, gfx arch, ROCm, torch and backend
  library versions) and the result with the baselines of the same run. The shared build, validate
  and benchmark tooling that will write these records uniformly is a later phase; until then a
  Cell's benchmark writes them, and the PR quotes the command and its output.

HIP sources in a Cell use the repository's source extensions (`.cu`, `.cpp`, `.h`); `*.hip` is
git-ignored as hipify output.
