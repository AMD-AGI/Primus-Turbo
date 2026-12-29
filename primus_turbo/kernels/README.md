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
| Quantization of the operands of both; its kernels are components, not Cells | [`dispatch/quantization/`](../dispatch/quantization/README.md) |

Use `python -m primus_turbo.kernels list --operator <operator>` to find a Cell with the same
contract. Use its manifest, entry, tests and benchmark as examples. Record your own results.

## Layout and names

```text
kernels/<operator>/README.md            # scope, how to find its Cells, their contracts
kernels/_request.py                     # a call as the kernels read it: request metadata, Call
kernels/_library.py                     # KernelBackend: the interface of a kernel outside Cells
kernels/<operator>/<arch>/<cell>/       # <arch>: a gfx ID, or "generic" for source that fits several
  manifest.yaml     # what the Cell is and claims
  src/              # all of its implementation
  tests/            # the Cell's own tests: its reference, its tolerances, what it claims
  benchmark/bench.py   # data: shapes and baselines; _bench.py is the one driver
  results.jsonl     # recorded runs: appended by --record, never edited
```

What a Cell implements is the operator's, not here: the contract that the field `harness` of its manifest names,
`primus_turbo/dispatch/<operator>/contracts/<contract>.py` (for the GEMM,
[`dispatch/gemm/contracts/`](../dispatch/gemm/contracts/__init__.py)). It states the words of the contract as literals
(shape fields, operands, layouts, precisions, forms), which `check` holds the Cells to and the dispatch words a call
in, and holds the harness that judges a Cell: the reference, the bounds, the shapes its evidence includes and the
timing.

- The path `<operator>/<arch>/<cell>` is the **kernel ID**. It is never renamed or reused.
- A Cell is named `<precision>_<layout>_<specialization>_<backend>[_<variant>]`, in lowercase, each
  part only where it helps: `bf16_persistent_triton`, `bf16_nt_hipkittens`, `mxfp8_nt_4wave_hip`.
- A manifest is the whole registration, and the only place where a kernel's properties are written. A
  new Cell edits nothing outside its directory: no list, no `__init__.py`, no README. Only a new
  operator adds its `README.md`, which routes to its Cells, a row above, and its contracts.

## Rules

1. **Independence.** `src/` uses its own files, components declared in `common_deps`, and external
   libraries; never another Cell. Tests and benchmarks may use other Cells to compare with.
2. **Duplicated algorithm code is fine.** Tiles, main loops, pipelines and tuning stay in each Cell
   that has them. Copy, record the origin (`parent` or `provenance`, license kept), and diverge.
   Nothing is extracted, and no two Cells are kept in sync, because they look alike.
3. **[`common/`](../common/README.md) is for stable low-level primitives.** It never depends on a
   Cell. Changing a component reaches several Cells, so it is a PR of its own that validates each.
4. **A fixed contract.** A different contract, algorithm or technology is a new Cell. Claims
   (shapes, precisions) may widen when the tests do; they do not narrow.
5. **Honest claims.** Claim what the tests cover. `shapes` only preselects candidates; `supports`
   answers for what ranges cannot say (its request names the architecture where it is known, for a generic Cell
   whose limits differ by architecture), and the kernel refuses everything else. It never computes a
   wrong result and never passes the call to another kernel.
6. **Its own evidence.** A Cell's tests are its own: it chooses the reference, which shares no code with a
   kernel, and the tolerances, and it need not call the harness's `check`. They are trusted, and read in review.
   Each Cell is timed with its baselines in one run, after a check against the harness reference, by the one
   driver ([`_bench.py`](_bench.py)): a
   `bench.py` holds shapes and baselines, not a loop. Records count for the code they were made
   from, never for another Cell; after a change of code, record again. Comments, docstrings and the
   manifest's description, owner and status are not code. They are for review: the dispatch does
   not read them, and auto-tune times the Cells on the machine that runs the call.
7. **One harness per contract, for all teams.** The Cells of one signature are benchmarked by the same harness,
   so nobody defines alone what a benchmark checks or how time is measured. It holds the signature,
   layouts, precisions, reference, bounds and timing; a native Cell binds its C functions to that
   signature in its own `src/bind.py`. Whether a Cell takes a call is `kernels.accepts`. Where
   one product can be asked for in several forms (add to `out`, an fp32 or a transposed `out`), it
   lists them in `TAKES`: a Cell runs them through one entry, names the ones it has in `takes`, and is
   checked and recorded in each. A harness that states its `OPERANDS` names that entry: `run`, the
   operands by position, then by keyword `layout` where the Cell has several and each field it takes
   more than the default of; `check` holds the Cell to it, and its tests, its benchmark, auto-tune and
   the operator all call it. How operands are stored, where an operator has several orders, is defined
   once in [`common/operand_format`](../common/operand_format/mx.py); a Cell names the one it reads
   (`operand_format`). The harness also says on which shapes every Cell is checked (`REQUIRED`, and
   `REQUIRED_FORMS` for the other forms), and the evidence of a Cell counts per architecture.
   It is the operator's contract module (`dispatch/<operator>/contracts/`), with the words of the contract as
   literals. It may read manifests, but imports no Cell and nothing else of the dispatch, holds no kernel algorithm
   and does not choose which Cell runs: that is the operator's dispatch. It changes in a PR of its own that records every Cell it judges again. Changed timing
   gets a new protocol name, and times of different protocols are not compared. A bug found in one
   Cell becomes a case of the harness: the code of the Cells is not shared, the case is.
8. **The dispatch chooses, the operator uses.** An operator's dispatch turns a call into one kernel: the pin
   of the user, auto-tune, the default backend, the fallback. It says what a kernel takes and what it
   did (whether it stored into `out` or added to it). What is differentiated, saved, accumulated or returned
   is not its business, and the code whose business that is names no Cell. A new Cell is a candidate; it
   becomes the default of its operator only in a change of the dispatch that says so. The dispatch is
   `primus_turbo/dispatch/` (`_select.py`, `_cells.py`; the dense GEMM's `gemm/api.py`, with its defaults as data
   in `gemm/policies/`; the grouped GEMM's `grouped_gemm/api.py` and `grouped_gemm/policies/`). One
   operator may hand a call to another's dispatch (one group of a grouped GEMM is a dense GEMM). What is under
   `kernels/` imports no front end, except a benchmark for its baselines, and its tools import nothing of the
   dispatch: they read a contract by its name. `check` holds them, and the dispatch, to it.
9. **No hidden work or state.** Importing compiles, allocates and initializes nothing. State between
   calls is an explicit context that the caller creates and releases.
10. **Isolated PRs.** One Cell per PR: no other Cell, dispatcher, build or public API on the side.
   Migrating a production kernel is a planned PR of its own kind. The manifest's `owner` team
   maintains the Cell; another team adds its own Cell instead of editing it.

## Commands

```bash
python -m primus_turbo.kernels check                 # manifests, layout, dependencies; also in pre-commit and CI
python -m primus_turbo.kernels list [--operator O] [--arch A] [--json]
python -m primus_turbo.kernels explain KERNEL_ID FIELD=VALUE ...      # which configuration a shape runs
python -m primus_turbo.kernels run KERNEL_ID FIELD=VALUE ... [--bench]   # one shape: check, and time
python -m primus_turbo.kernels test [KERNEL_ID ...] [-- PYTEST ARGS]  # the Cells' tests
python -m primus_turbo.kernels bench KERNEL_ID [--record]             # the Cell's benchmark
python -m primus_turbo.kernels evidence [KERNEL_ID ...]               # passing records, and their commits
python -m primus_turbo.kernels build [KERNEL_ID ...]                  # native code, after an edit (install builds it)
```

`bench` and `run --bench` time on the current GPU; choose it with `HIP_VISIBLE_DEVICES`. Turbo does not
allocate GPUs or keep other work off them: which GPU a run gets, and that nothing else runs on it while it
measures, is up to whoever runs it.

`check`, `list`, `explain` and `evidence` need no GPU and no build. Manifest fields are
defined by the schema and validator in [`_cell.py`](_cell.py), which names what is wrong.

## Where to go next

| To | Read |
|---|---|
| write, change or migrate a kernel | [kernel-develop](../../agent/skills/kernel-develop/SKILL.md) |
| review a kernel PR | [kernel-review](../../agent/skills/kernel-review/SKILL.md) |
| know what a benchmark checks and how it measures time | the operator's contracts, for the GEMM [`dispatch/gemm/contracts/`](../dispatch/gemm/contracts/__init__.py) |
| know what a record holds | [`_records.py`](_records.py) |
| know how the layers fit and why | [architecture](../../docs/architecture.md) |
