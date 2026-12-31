---
name: kernel-develop
description: Develop a Kernel Cell in Primus-Turbo (primus_turbo/kernels/<operator>/<arch>/<cell>/) - a new Cell, an optimization or fix of an existing one, the migration of a kernel production runs into a Cell, or a change to a common component - with contract, correctness, benchmark against baselines, recorded evidence, focused PR. Covers single kernels and multi-kernel implementations with a runtime context (DeepEP, ZeroEP, MegaMoE style), PyTorch, JAX and framework-independent kernels, single- and multi-GPU. Use when adding a kernel implementation for a new shape, precision, layout, architecture, framework or technology (HIP, FlyDSL, Triton), instead of adding a branch to an existing kernel, or when changing or migrating one.
---

# Developing a Kernel Cell

This skill is a guide: the order of work and the judgment calls. It does not restate the rules.
The specification is in these files; read the first before starting and look things up there:

- [`primus_turbo/kernels/README.md`](../../../primus_turbo/kernels/README.md): what a Cell is,
  where it goes, its name, and the rules;
- [`primus_turbo/kernels/_cell.py`](../../../primus_turbo/kernels/_cell.py): the manifest's schema
  and validator, the source of truth for every field;
- [`primus_turbo/common/README.md`](../../../primus_turbo/common/README.md): what may be shared;
- `primus_turbo/pytorch/ops/<operator>/contracts/`: the contracts that judge every Cell of an operator the
  same way (for the GEMM, [here](../../../primus_turbo/pytorch/ops/gemm/contracts/__init__.py));
- [`docs/architecture.md`](../../../docs/architecture.md): where each kind of code lives and
  the commands of every step.

`python -m primus_turbo.kernels check` enforces what a tool can enforce. Run it often, and spend
your attention on what it cannot see. Build and environment:
[primus-turbo-develop](../primus-turbo-develop/SKILL.md).

## First: which kind of change is this?

Decide before writing code, and do one kind per PR. Where each kind of code lives is in
[the architecture page](../../../docs/architecture.md#1-layout).

| Kind | Scope | You are done when |
|---|---|---|
| **New Cell** | one new directory and nothing else: no README above it lists Cells | its tests pass, it is timed against the baselines in one run, `evidence` says pass |
| **Existing Cell** | that Cell's directory, contract unchanged | the same on the final source, plus old against new version in one run, no claimed shape lost. If production runs the Cell, also the public operator's tests |
| **Legacy migration** | the legacy file, the lines that call it, the Cell | same results and no slower than the old code, which is then deleted. One kernel per PR |
| **Common component** | `primus_turbo/common/<component>/`, or `primus_turbo/kernels/<operator>/_common/<path>/` for one that implements that operator | every dependent Cell is validated and recorded again |
| **New operator** | `kernels/<operator>/README.md`, its contracts in `pytorch/ops/<operator>/contracts/`, its row in `kernels/README.md`, the contracts' tests | each contract accepts a correct kernel and rejects each kind of wrong one; its Cells follow, one PR each |
| **Contract** | `pytorch/ops/<operator>/contracts/<contract>.py` and its tests | every Cell it judges is recorded again |

The path below is written for a new Cell; [what differs](#the-other-kinds) for the others follows it.
Taking an operator's Cells into production dispatch is a separate change too. If the task turns out
to need a contract, a dispatcher, a runtime, the build or a public operator,
stop and raise that as a separate change: the operator around a kernel follows
[develop-feature](../primus-turbo-develop/develop-feature/SKILL.md).

## Three things to hold on to

1. **Independence before reuse.** Share primitives and knowledge, not kernel implementations.
   Copying an algorithm into your Cell is fine; depending on someone else's is not. Similar code
   in two Cells is not a reason to refactor either, to extract a component, or to edit
   `common/` or an operator's `_common/`. Tiles, main loops, pipelines and tuning strategies stay local.
2. **Claim only what you validated.** Shapes, architectures, precisions, frameworks and device
   counts in the manifest are claims. Narrow the claim rather than loosen a test.
3. **Never fabricate.** Report only tests and benchmarks you ran. A CPU check is not GPU evidence,
   one GPU is not multi-GPU evidence, PyTorch is not JAX evidence. If the hardware or framework is
   missing, say so and leave the evidence missing.

## The path

Each step is a question to answer before moving on.

1. **What exactly is the operation?** Write the contract before any code: inputs and outputs,
   layout, execution conditions the shape ranges cannot express, which framework calls it and
   with what execution semantics, and, if there is state, who creates and releases it. If Cells
   of this operator exist, reuse their contract wording unless yours really differs.
2. **What is the target?** Architecture, precision, layout, shapes, frameworks, devices, and the
   objective: which shapes must improve, against which baselines, which regressions are
   acceptable. Take shapes from the workload that motivates the kernel.
3. **What exists already?** `python -m primus_turbo.kernels list --operator <op>`, the existing
   trees, open PRs, and the [kernel-optimize knowledge base](../kernel-optimize/knowledge/).
   These are your baselines and possibly your starting point.
4. **Is this a new Cell?** A different shape family, precision, layout, architecture, framework,
   algorithm or technology: yes. A faster variant of someone else's Cell: yes, with `parent`. A
   bug in an existing Cell, or tuning your own within its contract: no, change that Cell. Kernels that only work together: one Cell;
   kernels that are independently replaceable: separate Cells. Do not add a shape branch to an
   existing kernel to avoid creating files, and do not generalize beyond what was asked.
5. **Implement.** Use an existing Cell with the closest contract and technology as a reference
   for the manifest, entry, tests and benchmark. Keep the code isolated, do no work at import,
   keep state in an explicit context, and have the Cell refuse what is outside its domain
   ([rules](../../../primus_turbo/kernels/README.md#rules)).
   - `contract` states what the shape ranges cannot: dtypes, strides, alignment, divisibility,
     stream and synchronization, who creates and releases state, what is refused.
   - `supports(request)` is a pure function in a file of its own: no GPU, environment, timing or
     framework import. It must agree with what the kernel refuses.
   - Where the harness has `TAKES`, `takes` in the manifest names the forms of a call that the entry runs beside
     the default. Claim a form only when the kernel has it: a missing one costs a candidate, a wrong one fails
     its check. An argument the harness does not define is not callable from production.
   - Where the harness states `OPERANDS`, the entry is one function, `run`: the operands by position, then
     `layout` and the fields of the forms you claim by keyword (`check` says what is missing). No second entry
     for what the harness has no form for: ask for the form in the harness instead (a PR of its own).
   - Operands stored in another order than row-major (`operand_format` in the manifest) use the definition in
     `common/operand_format`; do not copy its shapes or packing into the Cell.
   - Declare a kernel that needs no framework object `frameworks: [independent]`, so that PyTorch
     and JAX can both bind it. Autograd, operators and XLA registration stay in the frontends.
   - A native entry (`abi: c`) is bound by the Cell's own `src/bind.py`: `bind(function, name)` returns the
     entry for the C function of entry `name`. Start from a native Cell of the same harness.
   - A native `build` writes to `$OUT` and links with `-fvisibility=hidden -Wl,-Bsymbolic`. Without
     `-Bsymbolic` a kernel copied from production may silently run the production copy, because
     both libraries export the same device symbols. The other build variables are in the
     `environment` docstring of [`_build.py`](../../../primus_turbo/kernels/_build.py).
   - The install runs your `build` (and fails when it does not compile); nothing builds a Cell on the
     way. After each edit of native code, `python -m primus_turbo.kernels build <kernel id>` before you
     test: a Cell without a build of its current source does not load.
6. **Is it correct?** The tests are the Cell's own: in the Cell, on the Cell's architecture, against
   an independent reference and tolerances you choose and can justify. They need not go through the
   operator's harness; the reviewer reads them. Calling the harness's `check` is fine where it fits
   (`kernels/gemm/gfx950/bf16_persistent_triton/` does); do not edit the harness in a Cell PR. Cover what you claim: range
   boundaries, shapes that are not tile multiples, every execution condition, every framework,
   and for stateful Cells the lifecycle. Correctness comes before any timing.
   `python -m primus_turbo.kernels test <kernel id>` runs them; `run <kernel id> m=... --bench`
   checks and times one shape while you iterate.
7. **Is it faster, and where?** `benchmark/bench.py` is data: the shapes and the baselines. The
   driver (`python -m primus_turbo.kernels bench <kernel id>`) checks the Cell and each baseline
   against the reference and times them in one interleaved run, on the current GPU. Turbo does not
   keep other work off it: run it on a GPU your environment gives you alone (`HIP_VISIBLE_DEVICES`);
   a record timed beside other work is no performance evidence. A Cell
   with tuned shapes names an `explain` function, so `explain <kernel id> ...` shows which
   configuration a shape takes. Report every
   shape, regressions included; do not add or drop shapes after seeing results.
8. **Can someone else reproduce it?** Run `bench <kernel id> --record` on the final source; never
   write a record by hand. Then `python -m primus_turbo.kernels evidence <kernel id>` must say
   `pass`. A record names the commit it was made at; to see the code it measured, check that commit
   out. The records are for review: the dispatch does not read them. Put what
   another agent could reuse (what worked, under which conditions, and what did not) in the PR
   description. The [knowledge base](../kernel-optimize/knowledge/) is shared: it is updated in a
   PR of its own.
9. **Does it run where it will be used?** For a Cell of the `gemm` or the `grouped_gemm_variable_k` harness, pin
   it (`PRIMUS_TURBO_GEMM_BACKEND="BF16:<kernel id>"`, `PRIMUS_TURBO_GROUPED_GEMM_BACKEND` likewise) and call the
   public operator; `dispatch_report()` must name it. A pin never falls back, so a `RuntimeError` here means that `supports` accepts what
   the kernel refuses: fix the Cell. A native Cell also builds alone: delete its `_built/` and run
   `python -m primus_turbo.kernels build <kernel id>`.
10. **Submit.** One Cell, nothing else in the diff, READMEs included: `list` finds it by its
   manifest. `check`, `pre-commit`, the Cell's tests on GPU.
   Self-review with [kernel-review](../kernel-review/SKILL.md). In the PR: the kernel ID and its
   claims, the commands and their real output, what was not run and why, known limits, and
   the tracking issue. Do not merge your own PR.

## The other kinds

**An existing Cell.** Keep the previous version (a worktree at the base commit) and time both in one
interleaved run; two `results.jsonl` lines from different days are not a comparison. A changed
contract, algorithm or technology is a new Cell. Claims may widen with their tests, never narrow
for callers. Leave Cells with similar code alone.

**A legacy migration** (a kernel from outside this tree, or from an older branch). Move the source
unchanged into the Cell's `src/`, point the backend at the Cell's entry, delete the old file and
record the results on the GPU. What goes wrong:
callers other than the dispatcher; behaviour the harness has no word for (accumulation, output
dtype, views); a "same failures as before" that compared counts, not test names; a small-shape cost
that large shapes hide; and measuring stale code, so print the revision the GPU machine really
runs. Moving one variant leaves the others where they are: say what stays and why. No tuning in the
same PR.

**A common component.** Name every Cell that depends on it (`list --json`, and components that
include it), then validate, benchmark and record each. If only one Cell wants the change, it belongs
in that Cell. A new component goes where what it is puts it: in `kernels/<operator>/_common/<path>/`
when it implements that operator (its Cells declare `<operator>/_common/<path>`; nothing of another operator
and nothing under `common/` may use it), in `common/<technology>/<component>/` when it is of no operator.

## Judgment calls that go wrong most often

- **Copy or depend?** If the code decides performance, data flow or scheduling, copy it and
  record where it came from (`parent` or `provenance`, headers and license kept). Only a stable
  low-level primitive is a dependency. Test: would a Cell that wanted a different performance
  strategy have to edit it? Then it is not a primitive.
- **One Cell or several?** Split by what can be replaced independently, not by file count.
- **How wide a claim?** A finite sample does not prove a range. Say which shapes ran, and keep the
  range only as wide as the code was designed and tested for.
- **Which reference?** One that shares no code with any kernel. Comparing with another Cell or
  the production operator is welcome in addition, never instead.
- **Is the benchmark valid?** Not if another process used a GPU, if candidate and baseline ran
  separately, or if compilation or context creation is inside the timed region without saying so.
  Rerun; do not rerun until the numbers look right.
- **A bug that may exist elsewhere.** Fix it in your Cell, say in the PR which Cells may share it
  (`parent` and `provenance` show the relatives), set one that is confirmed wrong to
  `status: archived` until it is fixed,
  and propose the case that exposes it for the operator's contract, as a PR of its own, so every
  Cell meets it. Changing
  the other Cells is separate work, validated per Cell.
- **The contract does not fit.** A layout, precision or shape field it does not define is added
  to the contract in a PR of its own, first; it changes what every record of the operator means. A
  contract defines the call, what is correct and how time is measured. It never holds kernel
  algorithm, imports a Cell, calls another Cell in place of the one under test, or picks a kernel.
- **Name.** `<precision>_<layout>_<specialization>_<backend>[_<variant>]`, each part only when it
  helps: `bf16_persistent_triton`, `bf16_nt_small_m_flydsl`, `bf16_nt_4096x4096x4096_hip`
  ([naming](../../../primus_turbo/kernels/README.md#layout-and-names)).
- **Several agents at once.** Each takes its own branch, worktree and Cell name. A Cell touches no
  shared file, so concurrent PRs do not conflict. GPUs may be shared, and Turbo does not coordinate
  them: getting a GPU to yourself for tests and benchmarks is up to the environment you run in (a
  scheduler, CI, a lock of the machine).
