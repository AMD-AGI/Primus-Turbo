---
name: kernel-develop
description: Develop a new independent Kernel Cell in Primus-Turbo (primus_turbo/kernels/<operator>/<arch>/<cell>/) - contract, search, implementation, correctness, benchmark against baselines, recorded evidence, focused PR. Covers single kernels and multi-kernel implementations with a runtime context (DeepEP, ZeroEP, MegaMoE style), PyTorch, JAX and framework-independent kernels, single- and multi-GPU. Use when adding a kernel implementation for a new shape, precision, layout, architecture, framework or technology (HIP, FlyDSL, Triton), instead of adding a branch to an existing kernel.
---

# Developing a Kernel Cell

A Kernel Cell is a kernel implementation unit in one directory, with its metadata, tests and
benchmark: one kernel, or the kernels that share one execution protocol. Read the contract first:
[`primus_turbo/kernels/README.md`](../../../primus_turbo/kernels/README.md). The rules a PR is
reviewed against are in [kernel-review](../kernel-review/SKILL.md); they bind authors too. Build,
environment and the existing layered code are described in
[primus-turbo-develop](../primus-turbo-develop/SKILL.md).

**Scope.** This skill adds a new Cell (an *ordinary kernel PR*). It does not move or rewrite an
existing kernel, change a public operator of PyTorch or JAX, a dispatcher, a runtime, the build or
`primus_turbo/common/`. If the task needs one of those, stop and raise it as a separate change.
Moving an existing kernel into a Cell is a *planned migration PR* with different constraints
([step 9](#9-submit-a-focused-pr)); do it only when a phase of tracking issue #879 calls for it.
Cells are not dispatched by the public operators yet: a kernel that must serve
`primus_turbo.pytorch.ops` or `primus_turbo.jax` today follows
[develop-feature](../primus-turbo-develop/develop-feature/SKILL.md) instead.

**Independence before reuse.** Share primitives and knowledge, not kernel implementations
([principles](../../../primus_turbo/kernels/README.md#principles)):

- Independence is more important than code deduplication. Creating a new local implementation is
  acceptable, and so is copying an existing algorithm into your Cell, with its origin, copyright
  and license kept.
- Keep tile loops, main loops, pipelines and optimization strategies local to the Cell.
- Do not modify a shared component merely to reduce duplication, and do not introduce a generic
  abstraction for reuse that might come later.
- Finding similar code in two Cells is not a reason to refactor them or to extract a component.
  Leave it.
- Optimize and validate each Cell independently, and record what you learned for other agents.

**Honesty.** Never report a test or benchmark you did not run, and never present a CPU check as GPU
evidence, a single-GPU run as multi-GPU evidence, or a PyTorch run as JAX evidence. If the hardware
or framework is not available, say so and leave the evidence missing.

## 1. Understand the operation contract

Write down, before any code:

- the operation and its math, each input and output with dtype, dimensions in terms of named shape
  fields, memory layout, strides or contiguity, alignment, and who allocates the output;
- accumulation, scaling or quantization semantics, if any (FP8/MX formats: encoding, scale
  granularity);
- every execution condition beyond the shape ranges: divisibility by a tile or block size,
  required alignment, supported layouts;
- **who calls it and how**: which framework(s), and the entry ABI (below);
- **execution semantics of that framework**: for PyTorch, the current stream, the caching
  allocator, behavior under `torch.compile` and graph capture if claimed; for JAX, the XLA
  execution model, FFI buffer ownership and lifetime, behavior under `jit` and re-tracing. For a
  framework-independent entry: the pointer, size and stream arguments, and that it assumes nothing
  else;
- synchronization: the kernel returns without a hidden synchronization or host readback unless the
  contract says otherwise;
- **state and resources**, if the implementation has any: what the runtime context holds
  (symmetric memory, peer mappings, communication queues, compiled programs), who creates and
  releases it, on which devices and ranks, when it may be reused, and what must have completed
  before release;
- for several kernels working together: the protocol, i.e. the order of calls, what each reads and
  writes in the context, and what one rank may assume about the others;
- what happens for inputs outside the supported domain (a Python entry raises, a native entry
  returns a nonzero status).

If Cells of this operator already exist, reuse their `contract` wording exactly unless yours
really differs: Cells with the same contract are interchangeable and comparable. The existing
operators (`primus_turbo/pytorch/ops/`, `primus_turbo/jax/`) and their tests (`tests/pytorch/`,
`tests/jax/`) define the semantics of operations Primus-Turbo already has.

## 2. Fix the target

Decide and record:

- `arch`: the gfx ID the code is written for and that you will validate on (`gfx942`, `gfx950`,
  `gfx1250`). If the source does not depend on the architecture (Triton, a FlyDSL kernel that
  takes the architecture as a parameter), use `arch: generic` and list in `archs` the gfx IDs you
  will actually validate on; claim no architecture you cannot run on. Code that needs a different
  source per architecture is one Cell per architecture;
- `precision` (a list when one implementation handles several formats, each of them tested), and
  `layout` if the operation has several;
- the operator's harness, if it has one (`primus_turbo/ops/<operator>.py`,
  [README](../../../primus_turbo/ops/README.md)): it fixes the shape fields, the layouts, the
  precisions and the kernel signature, and your tests and benchmark will call it. If you need a
  layout or precision it does not define, extending the harness is a separate PR that comes first;
- `shapes`: an exact shape, a few shapes, a range, or a general fallback. Use the shape fields
  the operator's harness defines, or without one those the operator's existing Cells use (`python -m primus_turbo.kernels list --operator <op>`); the
  first Cell of an operator chooses them (`m, n, k`; `ranks, tokens, hidden, experts`). `shapes`
  is a prefilter for candidates; the conditions it cannot express go in `contract`;
- `frameworks` and `abi`:

  | You are writing | `frameworks` | `abi` |
  |---|---|---|
  | device code both frontends can bind (raw pointers, sizes, stream) | `[independent]` | `c` (or `python` for a DSL launcher on raw pointers) |
  | a kernel launched from torch (Triton, FlyDSL with torch tensors) | `[pytorch]` | `python` |
  | a kernel called from JAX's Python side | `[jax]` | `python` |
  | an XLA FFI handler | `[jax]` | `xla_ffi` |
  | one Python launcher validated with both | `[pytorch, jax]` | `python` |

  Prefer a framework-independent Cell when the device code does not need a framework's runtime:
  one implementation then serves both. It is not mandatory; a framework-specific Cell is fine when
  the kernel depends on torch's or XLA's execution model. Never create a framework directory, and
  never put a public operator, autograd rule, custom-op registration or JAX primitive in a Cell:
  those stay in `primus_turbo/pytorch/`, `primus_turbo/jax/` and `csrc/`. When the entries of a
  multi-kernel Cell are called differently, give `abi` per entry:
  `abi: {create: python, dispatch: c, destroy: python}`;
- the devices: one GPU, or the number of GPUs and ranks and the topology (intra-node, inter-node)
  the implementation is for.

Take shapes from the workload that motivates the kernel (`benchmark/ops/training/config.py`
derives them from real models). Claim only what you will validate. Fix the objective too: which
shapes must improve, against which baselines, and which regressions are acceptable.

## 3. Search for existing implementations

```bash
python -m primus_turbo.kernels list --operator <op> [--arch <arch>]     # existing Cells
```

Also look at the legacy trees (`primus_turbo/flydsl/<op>/`, `primus_turbo/triton/<op>/`,
`primus_turbo/jax/`, `csrc/kernels/<op>/`, the code map in
[primus-turbo-develop](../primus-turbo-develop/SKILL.md)) and at open PRs for the same operation.
These are your baselines, and possibly your starting point: you may copy an algorithm from a
Cell or from the existing trees into your Cell and change it from there. Record where it came
from in `provenance` (the kernel ID in `parent`, or the upstream paths and revision), keep the
file headers, and add the `LICENSE` when the copied code is under another license than the
repository's. You never depend on the original afterwards, and you are not asked to keep your copy
in step with it. Read the knowledge base for the operation and the architecture
([kernel-optimize](../kernel-optimize/SKILL.md)) before designing: it holds what other agents
already measured.

## 4. Decide: a new Cell?

| Situation | Do |
|---|---|
| A Cell already covers the request and contract and only lacks measurements | Measure it; do not write a new one. |
| A bug in an existing Cell | Fix it with its owner; not a new Cell. |
| A different shape or shape family, precision, layout, architecture, framework, algorithm or technology | **A new Cell.** |
| A faster variant of someone else's Cell | A new Cell with `parent:`; do not edit theirs in place. |
| Kernels that only work together (a context plus the kernels using it) | **One Cell** with named entries. Do not split a protocol across Cells that would then import each other. |
| Kernels that are merely used together but are independently replaceable | Separate Cells. |

**Do not add a shape branch, table entry or `if shape == ...` path to an existing kernel just to
avoid creating files.** One more specialized Cell costs a directory; one more branch in a shared
kernel couples every path behind that entry, makes each one harder to change and test, and puts
every contributor in the same file. An exact-shape Cell is fine and is not asked to generalize.
Equally, do not generalize your Cell beyond what you were asked for.

Choose a short descriptive name (a lowercase identifier) that says what distinguishes the
implementation (`mfma_exact_4096`, `flydsl_splitk`, `intranode_sdma`), and the technology that
fits the objective. A new technology needs nothing but its name in your manifest.

## 5. Implement

```bash
mkdir -p primus_turbo/kernels/<op>/<arch>/<cell>/{src,tests,benchmark}
```

Write `manifest.yaml` (every key is explained in the
[contract](../../../primus_turbo/kernels/README.md#manifestyaml)). A single kernel:

```yaml
operator: gemm
arch: gfx950
backend: flydsl
precision: bf16
frameworks: [pytorch]
abi: python
layout: NT
shapes:
  - {m: [1, 16384], n: 4096, k: 4096}
contract: >-
  fn(a, b, out): torch tensors on one device; a [m, k], b [n, k], out [m, n] preallocated, all
  bf16, contiguous; out = a @ b.T on torch's current stream; k is a multiple of 64; raises
  ValueError for anything else
entry: src/entry.py:gemm_nt
owner: <your team>
tests: [tests/test_correctness.py]
benchmarks: [benchmark/bench.py]
description: approach, required libraries and versions, known limits
```

Kernels that share an execution protocol, in one Cell:

```yaml
operator: moe_dispatch_combine
arch: gfx950
backend: flydsl
precision: bf16
frameworks: [pytorch]
abi: python
shapes:
  - {ranks: [2, 8], tokens: [1, 65536], hidden: 7168, experts: [8, 256]}
contract: >-
  ctx = create(group, max_tokens, hidden): allocates the symmetric buffers and peer mappings of
  every rank, collective; dispatch(ctx, x, topk_idx) and combine(ctx, y) run on torch's current
  stream and may be called any number of times, by all ranks in the same order; destroy(ctx)
  after all ranks' kernels have completed. One context per process group; not thread-safe.
entry:
  create: src/runtime.py:create
  dispatch: src/dispatch.py:dispatch
  combine: src/combine.py:combine
  destroy: src/runtime.py:destroy
owner: <your team>
tests: [tests/test_correctness.py, tests/test_lifecycle.py]
benchmarks: [benchmark/bench_intranode.py]
```

Rules while writing the code:

- **Implementation code is isolated.** `src/` (and any file that is not a test or a benchmark)
  imports and includes only the Cell's own files, components listed in `common_deps`, and external
  libraries. **Never another Cell**, and do not edit one. A low-level primitive of the existing
  trees (an instruction wrapper, buffer or LDS access, a barrier, address computation) may be
  used during the transition, and each such module must be listed in `legacy_deps`, or `check`
  fails. Everything that is algorithm is yours: a tile, a main loop, a pipeline, an epilogue, a
  tile-selection or tuning heuristic is copied into the Cell, whether it comes from another Cell
  or from a legacy kernel module, and is never imported from there. Do not propose a common
  component because two Cells have the same code; only a stable primitive qualifies
  ([`common/README.md`](../../../primus_turbo/common/README.md)). Tests may import other
  implementations to compare with, and benchmarks other Cells as baselines.
- **No implicit work or state.** Nothing at import: no GPU initialization, compilation,
  autotuning, resource allocation or environment-dependent implementation choice at module level.
  Compile on first call or in an explicit setup function. State that must outlive a call lives in
  an explicit runtime context created and released through entries, never in module globals.
- **Resource lifetime.** Everything the context acquires (device memory, symmetric or shared
  memory, peer mappings, queues, handles) is released by its release entry, also after a failure
  in the middle of creation; nothing is freed while a kernel that uses it may still be running.
  Creating a second context, and creating one after releasing one, both work.
- **Framework semantics.** Follow what the contract states for the framework: torch's current
  stream and allocator; for JAX, no assumption about buffer lifetime beyond the FFI call and
  correct behavior under `jit`. A framework-independent entry touches no framework object.
- The Cell checks its own domain and refuses the rest. There is no `supports` manifest key yet
  (it arrives with dispatch); if you write such a check, keep it a pure function inside `src/`
  (no GPU, no environment, no framework import) that agrees with what the kernel refuses.
- Memory safety: bounds and tails for shapes that are not tile multiples, 64-bit index arithmetic
  where sizes can exceed 2^31, no reads or writes outside the operands, no aliasing assumptions the
  contract does not state. Multi-GPU: no write into a peer's memory outside the region the protocol
  assigns, correct barriers and atomics, completion before reuse.
- No cache keyed on tensor identity (`id(tensor)`) or on benchmark inputs.
- HIP sources use `.cu` / `.cpp` / `.h` (`*.hip` is git-ignored). A native Cell declares its
  `build` command: its own files, `$COMMON/<component>` for declared components, and external
  dependencies of the toolchain.
- Migrated code keeps its license headers and records `provenance` (`kind: migrated`, upstream,
  revision, paths).

Technology knowledge (FlyDSL, gfx942/gfx950 hardware, GEMM and attention techniques) is in the
[kernel-optimize knowledge base](../kernel-optimize/knowledge/); profiling is
[tool-rocprof](../primus-turbo-develop/run_profile/tool-rocprof/SKILL.md).

## 6. Validate correctness

Write the tests in the Cell (`tests/`), then run them on GPUs of the Cell's architecture:

```bash
python -m primus_turbo.kernels check                                              # metadata and boundaries, no GPU
pytest --import-mode=importlib primus_turbo/kernels/<op>/<arch>/<cell> -v         # GPU
```

- **An independent reference is mandatory**: a plain fp32 or fp64 computation that shares no code
  with any kernel. Comparing with another Cell or the production operator is welcome in addition,
  never instead. Where the operator has a harness, call its `check` (it holds the reference, the
  tolerances, the unwritten-output and out-of-bounds detection); do not define tolerances of your
  own, and do not loosen the harness to pass. Without a harness, tolerances and SNR thresholds per
  precision: [verify-accuracy](../primus-turbo-develop/verify-accuracy/SKILL.md). The harness
  covers the common contract only: test what is specific to your Cell (operands that are views,
  every refusal the contract promises) yourself. `kernels/gemm/gfx950/triton_persistent/` is a
  worked example.
- Cover every exact shape claimed; for a range, both boundaries of each field, a shape that is not
  a tile multiple, and the shapes of the motivating workload. A finite sample does not prove a
  range: say which shapes were run.
- Cover every execution condition of the contract (non-contiguous or misaligned input, an
  indivisible dimension, another quantization format): supported cases are correct, the others are
  refused.
- Pre-fill the output (NaN) so unwritten elements fail, and check that memory around the output
  is untouched.
- **Each framework in `frameworks` is tested in that framework.** An `independent` Cell is
  exercised through at least one binding or a raw-pointer harness; say which. JAX: also under
  `jit`. PyTorch: on a non-default stream if the contract claims it.
- **Multi-GPU and multi-kernel Cells**: run with the rank counts claimed (at least the smallest
  and the largest available), check every rank's result, skewed, empty and minimal distributions,
  and the lifecycle: create, many calls, release; create again after release; release after a
  failed call.
- Skip, with the reason, when the device is not the Cell's architecture, there are too few GPUs,
  or a framework is not installed. A skipped test is not a passed one: report it as not run.

Correctness comes before any performance number. A failure means fix the kernel or narrow the
claim, never loosen the criteria.

## 7. Benchmark against applicable baselines

The Cell's `benchmark/` script times the Cell **and its baselines in the same run, on the same
devices and inputs**:

- baselines: other Cells of the same contract, the current production path for that request
  (the public operator with its default backend), and the vendor library where applicable. A
  baseline that cannot run a shape is listed as not compared, not dropped;
- check correctness first and time only what passed;
- warm up (JIT and compilation excluded, context creation excluded unless it is what you
  measure), then time over enough iterations, interleaving candidate and baselines over several
  rounds; report the median and spread per shape (methodology:
  [verify-performance](../primus-turbo-develop/verify-performance/SKILL.md));
- **single-GPU kernels**: one GPU that nothing else uses during the run;
- **multi-GPU implementations**: state the number of GPUs and ranks, the topology and the
  placement; all participating GPUs are otherwise idle; time the collective operation end to end
  (the slowest rank, or a synchronized wall time across ranks), not one rank's local view; report
  how results scale over the rank counts claimed. Context creation and release are reported
  separately from steady-state calls;
- **per framework**: time the Cell in the framework the claim is about, including that
  framework's call overhead. A number measured from PyTorch says nothing about JAX;
- if another process used a GPU during the run, the run is invalid: say so and rerun; do not
  rerun until the numbers look right;
- report every shape, including regressions. Do not average them away, and do not add or drop
  shapes after seeing results. A standalone win can disappear inside a training step; if you claim
  an end-to-end effect, measure it there and report it separately.

```bash
python -m primus_turbo.kernels.<op>.<arch>.<cell>.benchmark.bench
```

## 8. Record reproducible evidence

For each result you will cite, keep what lets someone else reproduce it:

- the exact command, the commit it ran on (committed code, clean tree), the framework and its
  version, GPU model and count, gfx arch, rank count and topology for multi-GPU runs, ROCm and
  backend library versions, and whether the GPUs were otherwise idle;
- per shape: correctness result, median and spread, and each baseline's number from the same run.

Where the operator has a harness, time with its `bench`: the Cell and all baselines in one call,
after `check` passed for each of them. Have the benchmark append the results to the Cell's
`results.jsonl` with `primus_turbo.ops.records.append` (see the
[contract](../../../primus_turbo/kernels/README.md#tests-benchmarks-and-evidence)), commit it, and
quote the command and its output in the PR. Never write or edit these lines by hand, and never
delete earlier ones: a wrong record is superseded by a new run. Evidence is per framework and per
device configuration: label each record, and do not let one stand for another. Evidence is also
per Cell and per source: results of a similar Cell, or of this Cell before your change, are not
evidence for it now.

**Record reusable findings.** What another agent could apply to its own Cell goes into the
knowledge base of [kernel-optimize](../kernel-optimize/SKILL.md) (or the Cell's `description` and
code comments when it only concerns this Cell): the principle, the conditions under which it
applies, what you measured, where the implementation can be read, and also what you tried that
did not work. Do not apply your finding to other Cells yourself as part of this PR.

**A bug that may exist elsewhere.** If you fix a bug in code that other Cells copied or that you
copied from somewhere, say so in the PR and name the Cells that may be concerned (`parent`,
`provenance`). Add the case that exposes it to the operator's shared tests or harness when there
is one, so that every Cell meets it. Fixing the other Cells is separate work: each one is
analyzed, changed, validated and benchmarked on its own, in its own PR.

## 9. Submit a focused PR

**Ordinary kernel PR** (what this skill produces):

- Branch from current `main`; one Cell per PR. The diff contains only
  `primus_turbo/kernels/<op>/<arch>/<cell>/`. Any other file (a component, a tool, a test helper,
  a frontend binding, a doc) is a separate PR.
- Before pushing: `python -m primus_turbo.kernels check`, `pre-commit run --all-files`, the Cell's
  tests on GPU, and the existing tests of anything you might have affected.
- Self-review with [kernel-review](../kernel-review/SKILL.md) and put its output in the PR.
- PR description: kernel ID, frameworks and ABI, contract, claimed shapes, approach, owner;
  correctness and benchmark commands with their real output and environment, per framework and
  device configuration; what was not run and why; known limits. Reference the tracking issue with
  `Part of #879`. Branch and commit naming: [`CONTRIBUTING.md`](../../../CONTRIBUTING.md).
- Do not merge your own PR.

**Planned migration PR** (moving an existing kernel into a Cell; only as a phase of #879):

- It may edit or remove the legacy implementation and the frontend code that called it, which an
  ordinary PR may not. That is its declared purpose, stated in the PR, agreed beforehand with the
  kernel's maintainers and checked against open PRs that touch the same files.
- One kernel family per PR; one source of truth afterwards (a thin wrapper at the old location if
  something still imports it); `provenance: {kind: migrated, ...}` with the old paths and
  revision; license headers kept.
- Behavior is preserved: public APIs, autograd, default backend and results are unchanged, shown
  by the existing operator tests and benchmarks before and after, in every framework that used the
  kernel. Optimization goes in a later, separate Cell.
- It does not restructure a runtime (DeepEP, ZeroEP, a JAX runtime), the build or dispatch as a
  side effect.

## Several agents at once

Each agent takes its own branch (a git worktree when sharing a checkout), its own Cell name and,
for GPU runs, GPUs nobody else is using. Because a Cell touches no shared file, concurrent PRs do
not conflict. Compare two new Cells only in one benchmark run that contains both.
