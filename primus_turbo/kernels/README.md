# Kernel Cells: routing and rules

A **Kernel Cell** is the unit in which a kernel is developed, validated, benchmarked and replaced:
one directory with its implementation, metadata, tests and benchmark. It is usually one GPU kernel,
or the few that share one execution protocol and are only ever replaced together. Several Cells may
implement the same operation, for one shape or for many; measurements decide between them.

## Routing

`kernels/` routes by operator, then by architecture. Precision, layout, backend, framework and team
are properties of a Cell, never directories.

| Operator | Directory |
|---|---|
| Dense GEMM, every operand format | [`gemm/`](gemm/README.md) |
| Grouped GEMM: one GEMM per expert, grouped-M and variable-K | [`grouped_gemm/`](grouped_gemm/README.md) |

`python -m primus_turbo.kernels list` prints the Cells. A kernel that is not here is in the existing
trees (`primus_turbo/flydsl/`, `triton/`, `csrc/`) and is changed there.

## Layout and names

```text
kernels/<operator>/README.md            # scope, how to find its Cells, their contract
kernels/<operator>/_harness/<name>.py   # the contracts its Cells implement: layouts, reference, bounds, timing
kernels/<operator>/<arch>/<cell>/       # <arch>: a gfx ID, or "generic" for source that fits several
  manifest.yaml     # what the Cell is and claims
  src/              # all of its implementation
  tests/  benchmark/
  results.jsonl     # recorded runs: appended by the benchmark, never edited
```

- The path `<operator>/<arch>/<cell>` is the **kernel ID**. It is never renamed or reused.
- A Cell is named `<precision>_<layout>_<specialization>_<backend>[_<variant>]`, in lowercase, each
  part only where it helps: `bf16_nt_persistent_triton`, `fp8_tensorwise_ck`, `general_hipblaslt`.
- A manifest is the whole registration, and the only place where a kernel's properties are written. A
  new Cell edits nothing outside its directory: no list, no `__init__.py`, no README. Only a new
  operator adds its `README.md`, which routes to its Cells and harness, and a row above.

## Rules

1. **Independence.** `src/` uses its own files, components declared in `common_deps`, and external
   libraries; never another Cell. Tests and benchmarks may use other Cells to compare with.
   What `src/` still imports from the existing trees is declared in `legacy_deps`: primitives only.
2. **Duplicated algorithm code is fine.** Tiles, main loops, pipelines and tuning stay in each Cell
   that has them. Copy, record the origin (`parent` or `provenance`, license kept), and diverge.
   Nothing is extracted, and no two Cells are kept in sync, because they look alike.
3. **[`common/`](../common/README.md) is for stable low-level primitives.** It never depends on a
   Cell. Changing a component reaches several Cells, so it is a PR of its own that validates each.
4. **A fixed contract.** A different contract, algorithm or technology is a new Cell. Claims
   (shapes, precisions) may widen when the tests do; they do not narrow.
5. **Honest claims.** Claim what the tests cover. `shapes` only preselects candidates; `supports`
   answers for what ranges cannot say, and the kernel refuses everything else. It never computes a
   wrong result and never passes the call to another kernel.
6. **Its own evidence.** Each Cell is checked against a reference that shares no code with a kernel,
   and timed with its baselines in one run. Records count for the source they were made from, never
   for another Cell; after a change, record again.
7. **One harness per contract, for all teams.** The Cells of one signature call the same harness,
   so nobody defines alone what correct means or how time is measured. It holds the signature and
   its native binding, layouts, precisions, the compatibility check, reference, bounds and timing.
   It may read manifests, but imports no Cell, holds no kernel algorithm and does not choose which
   Cell runs. It changes in a PR of its own that records every Cell it judges again. Changed timing
   gets a new protocol name, and times of different protocols are not compared. A bug found in one
   Cell becomes a case of the harness: the code of the Cells is not shared, the case is.
8. **No hidden work or state.** Importing compiles, allocates and initializes nothing. State between
   calls is an explicit context that the caller creates and releases.
9. **Isolated PRs.** One Cell per PR: no other Cell, dispatcher, build or public API on the side.
   Migrating a production kernel is a planned PR of its own kind. The manifest's `owner` team
   maintains the Cell; another team adds its own Cell instead of editing it.

## Checking

```bash
python -m primus_turbo.kernels check       # manifests, layout, dependencies; also in pre-commit and CI
python -m primus_turbo.kernels evidence    # which Cells have passing records for their current source
```

Manifest fields are defined by the schema and validator in [`_cell.py`](_cell.py), which names what
is wrong; the existing manifests are the examples. `python -m primus_turbo.kernels --help` lists
the other commands.

## Where to go next

| To | Read |
|---|---|
| write, change or migrate a kernel | [kernel-develop](../../agent/skills/kernel-develop/SKILL.md) |
| review a kernel PR | [kernel-review](../../agent/skills/kernel-review/SKILL.md) |
| know what correct means and how time is measured | the operator's `_harness/`, for the GEMM [`gemm/_harness/`](gemm/_harness/__init__.py) |
| know what a record holds and when it counts | [`_records.py`](_records.py) |
| know why it is built this way, and how a migration works | [architecture](../../docs/design/kernel_cells.md) |
