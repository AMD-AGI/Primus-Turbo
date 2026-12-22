---
name: kernel-develop
description: Develop a new independent Kernel Cell in Primus-Turbo (primus_turbo/kernels/<operator>/<arch>/<cell>/) - contract, search, implementation, correctness, benchmark against baselines, recorded evidence, focused PR. Use when adding a kernel for a new shape, precision, layout, architecture or implementation technology (HIP, FlyDSL, Triton), instead of adding a branch to an existing kernel.
---

# Developing a Kernel Cell

A Kernel Cell is one kernel in one directory, with its metadata, tests and benchmark. Read the
contract first: [`primus_turbo/kernels/README.md`](../../../primus_turbo/kernels/README.md). The
rules a PR is reviewed against are in [kernel-review](../kernel-review/SKILL.md); they bind authors
too. Build, environment and the existing layered code are described in
[primus-turbo-develop](../primus-turbo-develop/SKILL.md).

**Scope.** This skill adds a new Cell. It does not move or rewrite an existing kernel, change a
public operator, a dispatcher, the build or `primus_turbo/common/`. If the task needs one of
those, stop and raise it as a separate change. Cells are not dispatched by the public operators yet
(tracking issue #879): a kernel that must serve `primus_turbo.pytorch.ops` today follows
[develop-feature](../primus-turbo-develop/develop-feature/SKILL.md) instead.

**Honesty.** Never report a test or benchmark you did not run, and never present a CPU check as GPU
evidence. If no GPU of the target architecture is available, say so and leave the evidence missing.

## 1. Understand the operation contract

Write down, before any code:

- the operation and its math (`out = a @ b.T`), each input and output with dtype, dimensions in
  terms of named shape fields, memory layout and contiguity, who allocates the output;
- accumulation, scaling or quantization semantics, if any (FP8/MX formats: encoding, scale
  granularity);
- stream and synchronization behavior: the kernel runs on the caller's current stream and returns
  without a hidden synchronization unless the contract says otherwise;
- what happens for inputs outside the supported domain (a Python entry raises, a native entry
  returns a nonzero status).

If Cells of this operator already exist, reuse their `contract` wording exactly unless yours
really differs: Cells with the same contract are interchangeable and comparable. The existing
operator (`primus_turbo/pytorch/ops/`) and its tests (`tests/pytorch/ops/`) define the semantics of
operations Primus-Turbo already has.

## 2. Fix the target

Decide and record: `arch` (the gfx ID you will validate on: `gfx942`, `gfx950`, `gfx1250`),
`precision`, `layout` (if the operation has several), and `shapes` (an exact shape, a few shapes, a
range, or a general fallback). Take shapes from the workload that motivates the kernel
(`benchmark/ops/training/config.py` derives them from real models). Claim only what you will
validate. Fix the objective too: which shapes must improve, against which baselines, and which
regressions are acceptable.

## 3. Search for existing implementations

```bash
python -m primus_turbo.kernels list --operator <op> [--arch <arch>]     # existing Cells
```

Also look at the legacy trees (`primus_turbo/flydsl/<op>/`, `primus_turbo/triton/<op>/`,
`csrc/kernels/<op>/`, the code map in [primus-turbo-develop](../primus-turbo-develop/SKILL.md)) and
at open PRs for the same operation. These are your baselines, and possibly your starting point.

## 4. Decide: a new Cell?

| Situation | Do |
|---|---|
| A Cell already covers the shape and contract and only lacks measurements | Measure it; do not write a new one. |
| A bug in an existing Cell | Fix it with its owner; not a new Cell. |
| A different shape or shape family, precision, layout, architecture, algorithm or technology | **A new Cell.** |
| A faster variant of someone else's Cell | A new Cell with `parent:`; do not edit theirs in place. |

**Do not add a shape branch, table entry or `if shape == ...` path to an existing kernel just to
avoid creating files.** One more specialized Cell costs a directory; one more branch in a shared
kernel couples every path behind that entry, makes each one harder to change and test, and puts
every contributor in the same file. An exact-shape Cell is fine and is not asked to generalize.
Equally, do not generalize your Cell beyond the shapes you were asked for.

Choose a short descriptive name (a lowercase identifier) that says what distinguishes the kernel
(`mfma_exact_4096`, `flydsl_splitk`), and the technology that fits the objective. A new technology
needs nothing but its name in your manifest.

## 5. Implement

```bash
mkdir -p primus_turbo/kernels/<op>/<arch>/<cell>/{src,tests,benchmark}
```

Write `manifest.yaml` (every key is explained in the [contract](../../../primus_turbo/kernels/README.md#manifestyaml)):

```yaml
operator: gemm
arch: gfx950
backend: flydsl
precision: bf16
layout: NT
shapes:
  - {m: [1, 16384], n: 4096, k: 4096}
contract: >-
  fn(a, b, out): a [m, k], b [n, k], out [m, n] preallocated, all bf16, contiguous;
  out = a @ b.T on torch's current stream; raises ValueError outside `shapes`
entry: src/entry.py:gemm_nt
owner: <your team>
tests: [tests/test_correctness.py]
benchmarks: [benchmark/bench.py]
description: approach, required libraries and versions, known limits
```

Rules while writing the code:

- Everything lives in the Cell. Import your own files by the full package path
  (`primus_turbo.kernels.<op>.<arch>.<cell>.src...`) or relatively inside `src/`, the components
  listed in `common_deps`, and external libraries. **Never import another Cell**, and do not edit
  one. If you need a helper another Cell has, copy it; propose a common component later, in its own
  PR, once it is stable and really shared ([`common/README.md`](../../../primus_turbo/common/README.md)).
- No work at import: no GPU initialization, compilation, autotuning or environment-dependent
  implementation choice at module level. Compile on first call or in an explicit setup function.
- The kernel checks its own domain and refuses the rest.
- Memory safety: bounds and tails for shapes that are not tile multiples, 64-bit index arithmetic
  where sizes can exceed 2^31, no reads or writes outside the operands, no aliasing assumptions the
  contract does not state.
- Stream correctness: enqueue on the current stream, no hidden `synchronize`, no global state, and
  no cache keyed on tensor identity (`id(tensor)`) or on benchmark inputs.
- HIP sources use `.cu` / `.cpp` / `.h` (`*.hip` is git-ignored). A native Cell declares its
  `build` command, using only files of the Cell.
- Migrated code keeps its license headers and records `provenance` (`kind: migrated`, upstream,
  revision, paths).

Technology knowledge (FlyDSL, gfx942/gfx950 hardware, GEMM and attention techniques) is in the
[kernel-optimize knowledge base](../kernel-optimize/knowledge/); profiling is
[tool-rocprof](../primus-turbo-develop/run_profile/tool-rocprof/SKILL.md).

## 6. Validate correctness

Write the tests in the Cell (`tests/`), then run them on a GPU of the Cell's architecture:

```bash
python -m primus_turbo.kernels check                                              # metadata and imports, no GPU
pytest --import-mode=importlib primus_turbo/kernels/<op>/<arch>/<cell> -v         # GPU
```

- Compare with an independent reference (fp32 or fp64 torch), not with the kernel itself or a
  kernel that shares its code. Tolerances and SNR thresholds per precision:
  [verify-accuracy](../primus-turbo-develop/verify-accuracy/SKILL.md).
- Cover every exact shape claimed; for a range, both boundaries of each field, a shape that is not
  a tile multiple, and the shapes of the motivating workload. A finite sample does not prove a
  range: say which shapes were run.
- Pre-fill the output (NaN) so unwritten elements fail, and check that memory around the output
  is untouched.
- Test that inputs outside the domain are refused.
- Skip, with the reason, when the device is not the Cell's architecture. A skipped test is not a
  passed one: report it as not run.

Correctness comes before any performance number. A failure means fix the kernel or narrow `shapes`,
never loosen the criteria.

## 7. Benchmark against applicable baselines

The Cell's `benchmark/` script times the Cell **and its baselines in the same process, on the same
GPU and inputs**:

- baselines: other Cells of the same contract, the current production path for that shape
  (the public operator with its default backend), and the vendor library (`torch` / hipBLASLt)
  where applicable. A baseline that cannot run a shape is listed as not compared, not dropped;
- check correctness first and time only what passed;
- warm up (JIT compilation excluded), then time with GPU events or synchronized wall time over
  enough iterations, interleaving candidate and baselines over several rounds; report the median
  and spread per shape (methodology: [verify-performance](../primus-turbo-develop/verify-performance/SKILL.md));
- nothing else may use the GPU during the run. If something did, the run is invalid: say so and
  rerun, do not rerun until the numbers look right;
- report every shape, including regressions. Do not average them away, and do not add or drop
  shapes after seeing results.

```bash
python -m primus_turbo.kernels.<op>.<arch>.<cell>.benchmark.bench
```

## 8. Record reproducible evidence

For each result you will cite, keep what lets someone else reproduce it:

- the exact command, the commit it ran on (committed code, clean tree), the GPU model and gfx
  arch, ROCm, torch and backend library versions, and whether the GPU was otherwise idle;
- per shape: correctness result, median and spread, and each baseline's number from the same run.

Have the benchmark append one JSON object per result to the Cell's `results.jsonl` (see the
[contract](../../../primus_turbo/kernels/README.md#tests-benchmarks-and-evidence)), commit it, and
quote the command and its output in the PR. Never write or edit these lines by hand, and never
delete earlier ones: a wrong record is superseded by a new run. Put failed attempts and known
limits in the manifest's `description` or the PR; they are evidence too.

## 9. Submit a focused PR

- Branch from current `main`; one Cell per PR. The diff contains only
  `primus_turbo/kernels/<op>/<arch>/<cell>/`. Any other file (a component, a tool, a test helper,
  a doc) is a separate PR.
- Before pushing: `python -m primus_turbo.kernels check`, `pre-commit run --all-files`, the Cell's
  tests on GPU, and the existing tests of anything you might have affected.
- Self-review with [kernel-review](../kernel-review/SKILL.md) and put its output in the PR.
- PR description: kernel ID, contract, claimed shapes, approach, owner; correctness and benchmark
  commands with their real output and environment; what was not run and why; known limits.
  Reference the tracking issue with `Part of #879`. Branch and commit naming:
  [`CONTRIBUTING.md`](../../../CONTRIBUTING.md).
- Do not merge your own PR.

## Several agents at once

Each agent takes its own branch (a git worktree when sharing a checkout), its own Cell name and,
for GPU runs, a GPU nobody else is using. Because a Cell touches no shared file, concurrent PRs do
not conflict. Compare two new Cells only in one benchmark run that contains both.
