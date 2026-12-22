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
operator edit the same files. A Cell is a kernel that can be written, measured, reviewed and
removed without touching any other. A kernel for a single shape is welcome; competing
implementations of one operation coexist and are compared on measurements.

## What exists now

| Piece | Where | State |
|---|---|---|
| Cell layout and manifest contract | `primus_turbo/kernels/README.md` | defined |
| Metadata validation, discovery, dependency-boundary check | `primus_turbo/kernels/_cell.py`, `python -m primus_turbo.kernels check \| list` | implemented, CPU only |
| Component boundary and convention | `primus_turbo/common/README.md` | defined; no component yet |
| Skills | `agent/skills/kernel-develop`, `agent/skills/kernel-review` | added |
| Kernel Cells | `primus_turbo/kernels/<operator>/<arch>/<cell>/` | none yet |

Not changed: every public API, the dispatchers and `BackendType`, the default execution path, the
build (`setup.py`, `csrc/`), packaging, CI, and every existing kernel, test and benchmark file.
`tools/check_arch_layout.py` skips `primus_turbo/kernels/`, because a Cell declares its
architecture in its own manifest; it checks everything else exactly as before.

## Where does my change go?

| You are | Do this |
|---|---|
| Fixing or tuning an existing kernel | Work in its current location, as before. Do not move it. |
| Adding a kernel for a new shape, format or architecture | Prefer a new Cell over a new branch in an existing kernel, once the pilot (issue #879, phase 3) has landed. Until dispatch integration (phase 4) a Cell is reached only through its own tests and benchmark, so a kernel that must serve the public operators now still goes in the existing trees. |
| Sharing a helper between kernels | Keep it in the Cell until a second Cell needs it; then propose a component in its own PR. Do not move existing helpers. |
| Changing a public operator, a dispatcher or the build | Out of scope for Cells; the existing process applies. |

## Adding a Cell

1. Pick the operation, target architecture, precision, layout and shapes, and write the contract
   down. Search first: `python -m primus_turbo.kernels list --operator <op>`, and the existing
   trees.
2. Create `primus_turbo/kernels/<operator>/<arch>/<cell>/` with `manifest.yaml`, `src/`, `tests/`
   and `benchmark/`. Name your team as `owner`.
3. Implement, test against an independent reference, benchmark against the applicable baselines
   in one run.
4. `python -m primus_turbo.kernels check`, then open a PR that touches only that directory.

The [kernel-develop skill](../../agent/skills/kernel-develop/SKILL.md) is the full procedure; PRs
are reviewed with the [kernel-review skill](../../agent/skills/kernel-review/SKILL.md).

## How existing concepts map

| Today | In a Cell |
|---|---|
| `primus_turbo/flydsl/<op>/[<arch>/]<op>_<format>_kernel.py`, `primus_turbo/triton/<op>/`, `csrc/kernels/<op>/` | `kernels/<operator>/<arch>/<cell>/src/` |
| Architecture in a file name, or listed in `primus_turbo/arch/<arch>.py` | `arch:` in `manifest.yaml` and the directory |
| Backend as the top-level directory and a `BackendType` member | `backend:` in `manifest.yaml`, an attribute |
| Shape tables and branches inside one kernel | `shapes:` of several Cells |
| `tests/pytorch/ops/test_<op>.py` | the Cell's `tests/` (operator-level tests stay where they are) |
| `benchmark/ops/training/bench_<op>_turbo.py` | the Cell's `benchmark/` (operator-level benchmarks stay) |
| `primus_turbo/flydsl/utils/`, `primus_turbo/triton/utils/` | later, components under `primus_turbo/common/<technology>/` |
| `primus_turbo/pytorch/kernels/**/_impl.py` dispatch | unchanged; opt-in Cell selection is phase 4 |

`primus_turbo/kernels/` holds kernel implementations. It is unrelated to
`primus_turbo/pytorch/kernels/`, the frontend's dispatch layer, which keeps its name and role.

## Migrating an existing kernel (later phases)

Nothing is migrated yet, and no kernel should be moved outside a planned phase. When a kernel does
move:

- check open PRs that touch it and agree the move with its maintainers first;
- one kernel family per PR, with a single source of truth afterwards (a thin wrapper at the old
  location if something still imports it);
- record where it came from in `provenance` (`kind: migrated`, the old paths and revision) and keep
  license headers;
- establish numerical and performance parity with the original before optimizing, and optimize in
  a separate Cell;
- the frontend, autograd and dispatch stay outside the Cell.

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
| Names | may contain `-` and `.`, loaded under a synthetic module name | Python identifiers, imported as `primus_turbo.kernels.<operator>.<arch>.<cell>` |
| Components | `kernel_common/<path>/` | `primus_turbo/common/<path>/` |
| Build, load, bench, records, source hashes, `find_best` | implemented | later phases |

## Known limitations

- No shared build, load, validation or benchmark tooling: a Cell is exercised by its own tests and
  benchmark. A HIP Cell's `build` is declared but run by nothing shared.
- Cells are not wired into packaging: `manifest.yaml` and directories without `__init__.py` are not
  installed by a non-editable `pip install`. They work from a source checkout or an editable
  install.
- CI does not run Cell-local tests; `tests/pytorch/core/test_kernel_cell.py` (the contract itself)
  runs with the existing suite.
- The import check is static: imports built from strings at run time are not seen.
- PyYAML is needed to read manifests. It is a development requirement (`requirements.txt`), not an
  install requirement of the package; importing `primus_turbo.kernels` does not need it.
