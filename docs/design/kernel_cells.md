# Kernel-centric architecture: foundation and migration guide

Primus-Turbo is moving, incrementally, from kernels grouped by backend (`flydsl/`, `triton/`,
`csrc/kernels/`) to independent **Kernel Cells** grouped by operation and architecture. The plan
and its phases are in tracking issue #879. This page says what exists after the first step, what a
contributor does differently, and what has deliberately not changed.

- Contract: [`primus_turbo/kernels/README.md`](../../primus_turbo/kernels/README.md)
- Shared components: [`primus_turbo/common/README.md`](../../primus_turbo/common/README.md)
- Skills: [`kernel-develop`](../../agent/skills/kernel-develop/SKILL.md),
  [`kernel-review`](../../agent/skills/kernel-review/SKILL.md)

## Why

One entry point that serves many shapes, formats and architectures couples them: changing one path
means understanding and retesting the others, and several teams or agents working on the same
operator edit the same files. A Cell is a kernel implementation unit that can be written, measured,
reviewed and replaced without touching any other: usually one kernel, and for implementations such
as DeepEP, ZeroEP or MegaMoE the set of kernels that share one execution protocol. A kernel for a
single shape is welcome; competing implementations of one operation coexist and are compared on
measurements.

## Design principles

**Share primitives and knowledge, not kernel implementations. Kernel independence takes
precedence over code reuse.** Code is cheap to write and change with coding agents; what the
architecture protects is independent development, optimization and validation, a predictable
impact of every change, parallel work, and performance evidence that can be reproduced.

1. **Cell independence first.** Each Cell owns its complete algorithm.
2. **Duplication is acceptable.** Cells may copy an algorithm and diverge; nothing is extracted
   only to remove duplicated code, and no generic kernel framework is built for reuse.
3. **Explicit change propagation.** A fix or optimization reaches another Cell only by a decision
   made for that Cell.
4. **Independent validation.** Each Cell carries its own correctness and performance evidence.
5. **Knowledge sharing over implementation sharing.** Findings are recorded for other agents to
   apply in their own Cells.

The rules that follow from these are in the [Cell contract](../../primus_turbo/kernels/README.md#principles)
and the [component boundary](../../primus_turbo/common/README.md#what-belongs-in-a-component).

```text
kernels/
  gemm/gfx950/bf16_persistent/src/           kernel.py   tile_gemm.py
  grouped_gemm/gfx950/bf16_variable_m/src/   kernel.py   tile_gemm.py
  mega_moe/gfx950/bf16_fused/src/            kernel.py   tile_gemm.py
```

Three Cells, three `tile_gemm.py`, each maintained by its Cell, even if they are identical on the
day they are written.

## What exists now

| Piece | Where | State |
|---|---|---|
| Cell layout and manifest contract | `primus_turbo/kernels/README.md` | defined |
| Metadata validation, discovery, layout and dependency-boundary check | `primus_turbo/kernels/_cell.py`, `python -m primus_turbo.kernels check \| list` | implemented, CPU only; runs in pre-commit and CI lint |
| Framework compatibility and entry ABI (`frameworks`, `abi`) | manifest | defined and validated |
| Architecture-independent Cells (`generic` with `archs`), several precisions, per-entry ABI | manifest | defined and validated |
| Declared coupling to the existing trees (`legacy_deps`) | manifest; enforced on `src/` imports | defined and checked |
| Request check `supports(request)` | design note in the Cell README | documented only; not a manifest key yet |
| Component boundary and convention | `primus_turbo/common/README.md` | defined; components `flydsl/buffer_ops`, `flydsl/prims` |
| Skills | `agent/skills/kernel-develop`, `agent/skills/kernel-review` | added |
| Operator harness: shape fields, layouts, precisions, reference, tolerances, timing protocol | `primus_turbo/ops/gemm.py` (GEMM, PyTorch, bf16 and fp16) | implemented; called by a Cell's tests and benchmark |
| Records (`results.jsonl`) | `primus_turbo/ops/records.py`; required keys checked | implemented |
| Kernel Cells | `primus_turbo/kernels/<operator>/<arch \| generic>/<cell>/` | Cells that nothing dispatches to by default: `gemm/gfx950/bf16_nt_persistent_triton` (a copy of the production Triton GEMM), `gemm/gfx950/bf16_nt_one_group_flydsl` (a copy of the production FlyDSL grouped NT kernel and its GEMM tile, run with one group), `gemm/gfx950/general_hipblaslt` (native: hipBLASLt behind a library the Cell builds), `gemm/gfx950/bf16_nt_zero_hipkittens` (native: a copy of the Zero* GEMM tile on HipKittens) and `gemm_fp8_tensorwise/gfx950/fp8_nt_persistent_triton` |
| Build and load tool | `python -m primus_turbo.kernels build`, `primus_turbo.kernels.entry` | a native Cell compiles into a library of its own, cached by source hash; an entry is returned as a callable |
| Dispatch | `primus_turbo/pytorch/kernels/gemm/gemm_cell.py` | for the bf16 / fp16 / fp32 GEMM each Cell is a candidate of its own: pinned by kernel ID, timed by itself in auto-tune, or run by the backend of its technology before that backend's existing kernel. Off by default (`PRIMUS_TURBO_KERNEL_CELLS`), except a pinned kernel ID |

Not changed: every public API of PyTorch and JAX, the default execution path, the build
(`setup.py`, `csrc/`), packaging, the CI workflows, the DeepEP, ZeroEP and JAX runtimes, and every
existing kernel, test and benchmark file. Changed additively, off by default: the backends of the
bf16 GEMM dispatcher are wrapped so that they can offer Cells (while Cells are off a wrapped
backend is the class it wraps), `BackendType.HIPKITTENS` is registered there as a backend made of
Cells, `primus_turbo/pytorch/core/backend.py` lets a backend choice name a kernel ID (a
dispatcher without Cells refuses one) and lets the dumped dispatch report carry further sections,
and `primus_turbo/common/envs.py` declares `PRIMUS_TURBO_KERNEL_CACHE` and
`PRIMUS_TURBO_KERNEL_CELLS`.
`tools/check_arch_layout.py` skips `primus_turbo/kernels/`, because a Cell declares its
architecture in its own manifest; it checks everything else exactly as before. Two pre-commit hooks
are added (`check-kernel-cells`, `test-kernel-cells`); CI's lint job runs them with the others.

## Where does my change go?

| You are | Do this |
|---|---|
| Fixing or tuning an existing kernel | Work in its current location, as before. Do not move it. |
| Adding a kernel for a new shape, format or architecture | Prefer a new Cell over a new branch in an existing kernel, once the pilot (issue #879, phase 3) has landed. A Cell serves the public operator through the backend of its technology once `PRIMUS_TURBO_KERNEL_CELLS` is on, so far for the bf16 / fp16 / fp32 GEMM; for every other operator a kernel that must serve the public operators now still goes in the existing trees. |
| Sharing a helper between kernels | Keep it in the Cell. Only a stable low-level primitive becomes a component, in a PR of its own; how many kernels use a piece of code does not decide it. |
| Changing a public operator, a dispatcher or the build | Out of scope for Cells; the existing process applies. |

## The pilot Cell

`primus_turbo/kernels/gemm/gfx950/bf16_nt_persistent_triton/` is the first real Cell and the worked
example: the persistent Triton GEMM that production uses for `BackendType.TRITON`, with its gfx950
launch configuration, reduced to the NT layout, for bf16 and fp16. It is a complete copy: the
device kernel (unchanged), the launch configuration, the origami tile selection and the compiler
knob helper are all files of the Cell, and it imports nothing from the rest of `primus_turbo`. The
production files are untouched and remain what `turbo.ops.gemm` runs.

```bash
pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/bf16_nt_persistent_triton       # one gfx950 GPU
python -m primus_turbo.kernels.gemm.gfx950.bf16_nt_persistent_triton.benchmark.bench [--record]
```

Its `results.jsonl` holds the recorded runs: the Cell matches the production Triton launcher it
copies, and the production hipBLASLt backend is faster on every measured shape. The Cell is
therefore not a candidate to replace the default path; it is here to exercise the contract, the
harness and the records with real code.

### A second Cell of the same operator

`primus_turbo/kernels/gemm/gfx950/bf16_nt_one_group_flydsl/` implements the same GEMM contract with FlyDSL:
the grouped NT forward kernel launched with one group, which makes the bf16 GEMM tile that the
grouped, MegaMoE and fused collective GEMMs are built on measurable as a dense GEMM. Its
benchmark times it against the Triton Cell and hipBLASLt in one run.

It is a complete copy, as the [design principles](#design-principles) ask: the NT kernel, the
GEMM tile with its software pipeline, and the loaders, MFMA and store helpers are files of the
Cell (about 3800 lines, Apache-2.0 like their originals, with the license in the Cell). Outside
itself it uses only two common components of low-level primitives, `flydsl/buffer_ops` and
`flydsl/prims`, and has no `legacy_deps`. The grouped GEMM, MegaMoE and fused
collective kernels keep their tile in the existing tree; a change there no longer reaches this
Cell, and the reverse.

`primus_turbo/kernels/gemm_fp8_tensorwise/gfx950/fp8_nt_persistent_triton/` is the first Cell of a second
operator, with its own harness (`primus_turbo/ops/gemm_fp8_tensorwise.py`): the persistent Triton
FP8 GEMM with one scale per tensor, E4M3 operands and a bfloat16 output, NT layout. It claims `k`
from 2: with `k = 1` the device kernel, like the production kernel it is a copy of, faults and the
GPU queue aborts, so the Cell refuses that shape instead of launching it.

## Adding a Cell

1. Pick the operation, target architecture, precision, layout and shapes, and write the contract
   down. Search first: `python -m primus_turbo.kernels list --operator <op>`, and the existing
   trees.
2. Create `primus_turbo/kernels/<operator>/<arch>/<cell>/` with `manifest.yaml`, `src/`, `tests/`
   and `benchmark/`. `<arch>` is the gfx ID the code is written for, or `generic` (with `archs`)
   when the source does not depend on the architecture. Name your team as `owner`.
3. Implement, test against an independent reference, benchmark against the applicable baselines
   in one run. If the operator has a harness (`primus_turbo/ops/<operator>.py`), both go through
   it.
4. `python -m primus_turbo.kernels check`, then open a PR that touches only that directory.

The [kernel-develop skill](../../agent/skills/kernel-develop/SKILL.md) guides the work and the
[kernel-review skill](../../agent/skills/kernel-review/SKILL.md) the review. Both are short guides
to the order of work and the judgment calls; the rules themselves are in
[`primus_turbo/kernels/README.md`](../../primus_turbo/kernels/README.md) and
[`primus_turbo/common/README.md`](../../primus_turbo/common/README.md), in one place only.

## How existing concepts map

| Today | In a Cell |
|---|---|
| `primus_turbo/flydsl/<op>/[<arch>/]<op>_<format>_kernel.py`, `primus_turbo/triton/<op>/`, `csrc/kernels/<op>/` | `kernels/<operator>/<arch>/<cell>/src/` |
| Architecture in a file name, or listed in `primus_turbo/arch/<arch>.py` | `arch:` in `manifest.yaml` and the directory |
| One source for several architectures (Triton, FlyDSL parameterized by arch) | `kernels/<operator>/generic/<cell>/` with `archs: [gfx942, gfx950]` |
| One kernel handling bf16 and fp16 | `precision: [bf16, fp16]` |
| Backend as the top-level directory and a `BackendType` member | `backend:` in `manifest.yaml`, an attribute |
| Shape tables and branches inside one kernel | `shapes:` of several Cells |
| `tests/pytorch/ops/test_<op>.py`, `tests/jax/` | the Cell's `tests/` (operator-level tests stay where they are) |
| A PyTorch kernel and a JAX kernel sharing device code through `csrc/kernels/` | one `independent` Cell bound by both frontends, or a Cell per framework; never a framework directory |
| DeepEP / ZeroEP / MegaMoE: a runtime plus the kernels that use it | one Cell with named entries and an explicit runtime context |
| `primus_turbo/pytorch/ops`, `primus_turbo/jax`, autograd, `csrc/pytorch`, `csrc/jax` (XLA FFI) | unchanged, outside Cells: the frontends call Cells |
| `benchmark/ops/training/bench_<op>_turbo.py` | the Cell's `benchmark/` (operator-level benchmarks stay) |
| Primitives in `primus_turbo/flydsl/utils/`, `primus_turbo/triton/utils/` (instruction wrappers, buffer and LDS access, barriers) | components under `primus_turbo/common/<technology>/` (`flydsl/buffer_ops` and `flydsl/prims` exist, as copies; the originals stay in place for the existing kernels); a primitive that is not a component yet is listed in the Cell's `legacy_deps` |
| Algorithm in those trees: tiles, main loops, pipelines, tile selection and tuning heuristics | copied into each Cell that uses it, with `provenance`; never a component |
| `primus_turbo/pytorch/kernels/**/_impl.py` dispatch | unchanged by default; the backends of the bf16 GEMM dispatcher offer their Cells when `PRIMUS_TURBO_KERNEL_CELLS` is on, the others not yet |

`primus_turbo/kernels/` holds kernel implementations. It is unrelated to
`primus_turbo/pytorch/kernels/`, the frontend's dispatch layer, which keeps its name and role.

## Migrating an existing kernel (later phases)

Nothing is migrated yet, and no kernel should be moved outside a planned phase of issue #879. A
**migration PR** is a different kind of PR from an ordinary kernel PR: an ordinary one adds a Cell
and touches nothing else, while a planned migration necessarily edits or removes the legacy
implementation and the frontend code that called it. It is allowed to, under these constraints:

- check open PRs that touch it and agree the move with its maintainers first;
- one kernel family per PR, with a single source of truth afterwards (a thin wrapper at the old
  location if something still imports it);
- record where it came from in `provenance` (`kind: migrated`, the old paths and revision) and keep
  license headers;
- establish numerical and performance parity with the original before optimizing, and optimize in
  a separate Cell;
- the frontend, autograd and dispatch stay outside the Cell, for PyTorch and for JAX; a kernel
  both frameworks use is validated with both before the old path is removed;
- a runtime (DeepEP, ZeroEP, a JAX runtime) is not restructured as a side effect of moving a
  kernel;
- kernels that share an algorithm today (several kernel families built on one tile) each take
  their own copy of it into their Cell. The shared file is not turned into a common component,
  and it is removed from the old tree only when its last user has migrated.

## Teams and concurrent agents

- Kernels are organized by operation and contract, never by team. Diffusion, LLM, MoE and
  attention teams put their kernels under the operation they implement, each Cell naming its
  `owner`. Two teams implementing the same operation add two Cells and never edit each other's.
- There is no team registry or permission system: ownership is the `owner` field plus review.
- Each agent works on its own branch (a git worktree when sharing a checkout) and in its own Cell
  directory. Since nothing central is edited, such branches merge without conflicts. Sharing GPUs
  on a machine is the environment's concern, not this repository's.

## Relation to TurboHive

The layout, the manifest keys (`operator`, `arch`, `precision`, `backend`, `owner`, `layout`,
`shapes`, `entry`, `build`, `common_deps`, `description`, `status`, `parent`, `provenance`), the
shape syntax, path-derived kernel IDs, `component.yaml` and the dependency direction are TurboHive's
simplified conventions. The differences follow from living inside the `primus_turbo` package before
any toolchain exists:

| | TurboHive | Here |
|---|---|---|
| Correctness and timing | a shared operator harness judges every Cell | not ported yet; each Cell declares its own `tests` and `benchmarks` |
| I/O contract | implied by the harness | `contract:` in the manifest |
| Frameworks | torch only | `frameworks:` and `abi:`; PyTorch and JAX, or framework-independent |
| Architecture | always one gfx ID | a gfx ID, or the reserved directory `generic` with `archs:` for source that does not depend on it |
| Precision | one | one, or a list |
| Code outside Cells | does not exist | exists (the current trees); what `src/` imports from it is declared in `legacy_deps:` |
| Shape fields | defined by the operator harness | Cells of one operator must use the same fields (checked) |
| Unit | one kernel, one entry | an implementation unit: one entry or several named entries |
| Tests and benchmarks | the harness; Cells never import each other | `src/` never imports another Cell; a Cell's tests and benchmarks may, to compare |
| Names | may contain `-` and `.`, loaded under a synthetic module name | Python identifiers, imported as `primus_turbo.kernels.<operator>.<arch>.<cell>` |
| Components | `kernel_common/<path>/` | `primus_turbo/common/<path>/` |
| Build, load, bench, records, source hashes, `find_best` | implemented | later phases |

## Known limitations

- No shared validation or benchmark runner: a Cell is exercised by its own tests and benchmark.
- A native Cell is built on first use into a cache in the user's home directory, unless the
  package was installed with `PRIMUS_TURBO_BUILD_KERNEL_CELLS=1`, which ships the builds. That
  switch is off by default. A Cell that needs a submodule's headers (`gemm/gfx950/bf16_nt_zero_hipkittens`)
  cannot build from an installed package and is only usable there when shipped.
- CI does not run Cell-local tests (they need a GPU of the Cell's architecture). The contract's own
  tests, `tests/pytorch/core/test_kernel_cell.py`, run in the lint job through pre-commit and with
  the existing GPU suite.
- The dependency check is static and shallow by design: imports built from strings at run time,
  include paths, macros and link lines are not resolved.
- `supports(request)` is a documented design, not a manifest key; the key and the request type
  arrive with dispatch. `covers()` is a shape prefilter only.
- That a kernel ID's contract never changes, and that a Cell's tests keep an independent
  reference, are review rules, not tool checks.
- Only GEMM has a harness. Cells of another operator are only known to be comparable as far as
  their shape fields: `contract` is free text, and each such Cell is judged by its own tests and
  benchmark.
- The Triton pilot is a copy. Until it is migrated in a planned phase, a change to the production
  Triton GEMM does not reach it, and the reverse.
- A record's source hash covers the Cell's own files and the components it uses, not its
  `legacy_deps`: a change there is not visible in the hash, and the record's commit is what
  identifies that code.
- In the existing tree, `primus_turbo.triton.utils.origami` and `triton_knobs_helper` can only be
  imported after `primus_turbo.pytorch` (an import cycle). The pilot does not depend on them: tile
  selection and compiler knobs are algorithm, so it carries its own copies.
- `legacy_deps` is checked for implementation imports of Python modules. Native includes of the
  existing trees are not covered.
- PyYAML is needed to read manifests. It is a development requirement (`requirements.txt`), not an
  install requirement of the package; importing `primus_turbo.kernels` does not need it.

## Direction for the next phases

These are intentions recorded so that Cells written now do not paint them out. Each item says how far it is.

- **Operator harnesses (phase 2, started).** GEMM has one for PyTorch entries in bf16, fp16 and fp32, with the C signature of a native entry, and FP8 tensorwise has one.
  Still to come: harnesses for the other operators as their first Cells arrive, JAX and
  framework-independent entries, fp8 and the MX formats. The manifest keys `contract`, `tests` and
  `benchmarks` narrow as harnesses take over what they define.
- **Evidence (phase 2, started).** Records have required keys and a source hash. Still to come:
  the checks that need the base revision (a kernel ID's contract does not change, records are only
  appended) and a check that a Cell's latest records match its current source.
- **Packaging (done).** The operator and architecture levels stay without `__init__.py`; the
  files of the Cells are package data (`KERNEL_CELL_PACKAGE_DATA` in `setup.py`), rather than
  package files that would become central lists. Native builds are shipped on request.
- **CI for Cell-local tests (phase 3, with the pilot migration).** A GPU job that runs the tests
  of the Cells a PR touches, on the architectures they claim.
- **Dispatch (phase 4, started).** For the bf16 / fp16 / fp32 GEMM a Cell can be pinned by its
  kernel ID, is an auto-tune candidate of its own, and is run by the backend of its technology,
  filtered by `shapes` and its `supports` function. Still to come: the same for the other GEMM
  precisions and operators, accumulation into `out`, a persisted tune result or a selection
  from recorded results (auto-tune pays for every candidate at the first call of a shape),
  strides in the tune key, and turning Cells on by default.
