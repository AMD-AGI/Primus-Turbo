---
name: kernel-develop
description: Develop a new independent Kernel Cell in Primus-Turbo (primus_turbo/kernels/<operator>/<arch>/<cell>/) - contract, search, implementation, correctness, benchmark against baselines, recorded evidence, focused PR. Covers single kernels and multi-kernel implementations with a runtime context (DeepEP, ZeroEP, MegaMoE style), PyTorch, JAX and framework-independent kernels, single- and multi-GPU. Use when adding a kernel implementation for a new shape, precision, layout, architecture, framework or technology (HIP, FlyDSL, Triton), instead of adding a branch to an existing kernel.
---

# Developing a Kernel Cell

This skill is a guide: the order of work and the judgment calls. It does not restate the rules.
The specification is in three documents; read the first before starting and look things up there:

- [`primus_turbo/kernels/README.md`](../../../primus_turbo/kernels/README.md): what a Cell is,
  every manifest key, frameworks and ABI, dependency rules, tests, benchmarks and evidence;
- [`primus_turbo/common/README.md`](../../../primus_turbo/common/README.md): what may be shared;
- [`primus_turbo/ops/README.md`](../../../primus_turbo/ops/README.md): the operator harnesses
  that judge every Cell of an operator the same way, and the records they write;
- [`docs/design/kernel_cells.md`](../../../docs/design/kernel_cells.md): where a change goes, how
  existing kernels migrate.

`python -m primus_turbo.kernels check` enforces what a tool can enforce. Run it often, and spend
your attention on what it cannot see. Build and environment:
[primus-turbo-develop](../primus-turbo-develop/SKILL.md).

## What you are producing

One new Cell, in one directory, in one PR. Not a change to an existing kernel, a public operator,
a dispatcher, a runtime, the build or `primus_turbo/common/`; if the task needs one of those, stop
and raise it as a separate change. Cells are not dispatched by the public operators yet: a kernel
that must serve `primus_turbo.pytorch.ops` or `primus_turbo.jax` today follows
[develop-feature](../primus-turbo-develop/develop-feature/SKILL.md) instead. Moving an existing
kernel into a Cell is a planned migration, done only as a phase of tracking issue #879
([guide](../../../docs/design/kernel_cells.md#migrating-an-existing-kernel-later-phases)).

## Three things to hold on to

1. **Independence before reuse.** Share primitives and knowledge, not kernel implementations.
   Copying an algorithm into your Cell is fine; depending on someone else's is not. Similar code
   in two Cells is not a reason to refactor either, to extract a component, or to edit
   `common/`. Tiles, main loops, pipelines and tuning strategies stay local.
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
   bug in an existing Cell: no, fix it with its owner. Kernels that only work together: one Cell;
   kernels that are independently replaceable: separate Cells. Do not add a shape branch to an
   existing kernel to avoid creating files, and do not generalize beyond what was asked.
5. **Implement.** Fill in the manifest from the
   [reference](../../../primus_turbo/kernels/README.md#manifestyaml). Keep the code isolated, do
   no work at import, keep state in an explicit context, and have the Cell refuse what is outside
   its domain ([rules](../../../primus_turbo/kernels/README.md#rules)).
6. **Is it correct?** Tests in the Cell, on the Cell's architecture, against an independent
   reference; through the operator's harness when it has one (its `check` holds the reference
   and the tolerances: do not define your own, and do not edit it in a Cell PR). The harness
   covers the common contract only; what is specific to your Cell you test yourself
   (`kernels/gemm/gfx950/bf16_nt_persistent_triton/` is a worked example). Cover what you claim: range
   boundaries, shapes that are not tile multiples, every execution condition, every framework,
   and for stateful Cells the lifecycle. Correctness comes before any timing.
7. **Is it faster, and where?** Time the Cell and its baselines in the same run on idle GPUs,
   with the harness's `bench` when there is one
   ([verify-performance](../primus-turbo-develop/verify-performance/SKILL.md)). Report every
   shape, regressions included; do not add or drop shapes after seeing results.
8. **Can someone else reproduce it?** Have the benchmark append its records to `results.jsonl`;
   never write them by hand
   ([evidence](../../../primus_turbo/kernels/README.md#tests-benchmarks-and-evidence)). Put what
   another agent could reuse (what worked, under which conditions, and what did not) in the
   [knowledge base](../../../primus_turbo/kernels/README.md#knowledge).
9. **Submit.** One Cell, nothing else in the diff. `check`, `pre-commit`, the Cell's tests on GPU.
   Self-review with [kernel-review](../kernel-review/SKILL.md). In the PR: the kernel ID and its
   claims, the commands and their real output, what was not run and why, known limits, and
   `Part of #879`. Do not merge your own PR.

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
- **A bug that may exist elsewhere.** Fix it in your Cell, say in the PR which Cells may share it,
  and add the case that exposes it to the operator's shared tests so every Cell meets it. Changing
  the other Cells is separate work, validated per Cell
  ([changes that concern several Cells](../../../primus_turbo/kernels/README.md#changes-that-concern-several-cells)).
- **The harness does not fit.** A layout, precision or shape field it does not define is added
  to the harness in a PR of its own, first; it changes what every record of the operator means.
- **Name.** `<precision>_<layout>_<specialization>_<backend>[_<variant>]`, each part only when it
  helps: `bf16_nt_persistent_triton`, `bf16_nt_small_m_flydsl`, `bf16_nt_4096x4096x4096_hip`
  ([naming](../../../primus_turbo/kernels/README.md#rules)).
- **Several agents at once.** Each takes its own branch, Cell name and GPUs. A Cell touches no
  shared file, so concurrent PRs do not conflict.
