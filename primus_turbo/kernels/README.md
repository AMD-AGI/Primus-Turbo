# Kernel Cells

A **Kernel Cell** is the unit in which a kernel is developed, validated, benchmarked and replaced: one directory with
its implementation, metadata, tests and benchmark. It is usually one GPU kernel, or the few that are only ever replaced
together. Several Cells may implement the same contract; measurements decide between them.

`kernels/` holds the Cells and the tools that check, test, benchmark and build them. What a Cell implements (its
contract) and which Cell runs a call (the dispatch) are the operator's, in `primus_turbo/dispatch/<operator>/`.

## Layout and names

```text
kernels/<operator>/<arch>/<cell>/   # <arch>: a gfx ID, or "generic" for source that fits several
  manifest.yaml                     # what the Cell is and claims: its whole registration
  src/                              # its implementation
  tests/                            # its own tests
  benchmark/                        # the shapes and baselines it is timed on
  results.jsonl                     # recorded runs, appended by --record

kernels/<group>/<operator>/<arch>/<cell>/   # the same, for the operators of a group
kernels/<group>/_common/                    # components for the Cells of that group only
```

- `<operator>/<arch>/<cell>` is the **kernel ID**. It is never renamed or reused.
- The groups are [`fused_collective_gemm/`](fused_collective_gemm/README.md) (a collective fused with a GEMM) and
  [`moe/`](moe/README.md) (the token exchange of a mixture of experts). An ID leaves the group out:
  `all_gather_gemm/gfx1250/bf16_nt_sdma_flydsl`. An operator's name is unique in all of `kernels/`.
- A Cell is named `<precision>_<layout>_<specialization>_<backend>[_<variant>]`, in lowercase, each part only where it
  helps: `bf16_persistent_triton`, `mxfp8_nt_4wave_hip`.
- A new Cell edits nothing outside its directory.

## Rules

1. **Independence.** `src/` uses its own files, the components it declares in `common_deps` and external libraries;
   never another Cell.
2. **Copy, don't share.** Algorithm code (tiles, loops, pipelines, tuning) stays in each Cell; a copy records its
   origin in `parent` or `provenance`. Stable low-level primitives go to [`common/`](../common/README.md), in a PR of
   their own. The Cells of a group also share kernel code that is the same in several of them, in the group's `_common/`,
   e.g. [`fused_collective_gemm/_common/`](fused_collective_gemm/_common/README.md).
3. **A fixed contract.** A Cell implements one contract. A different contract, algorithm or technology is a new Cell.
   Claims may widen with the tests; they do not narrow.
4. **Honest claims.** Claim what the tests cover. A Cell refuses every other call; it never computes a wrong result
   and never hands the call to another kernel.
5. **Its own evidence.** A Cell's tests are its own. Every Cell of a contract is benchmarked by the contract's
   harness, against its baselines; a record counts only for the code it was made from.
6. **A candidate, not a choice.** Which Cell runs a call is the operator's dispatch. Making a Cell the default is a
   change there, in a PR of its own.
7. **No hidden work or state.** Importing compiles, allocates and initializes nothing. State between calls is an
   explicit context that the caller creates and releases.
8. **Isolated PRs.** One Cell per PR. The manifest's `owner` maintains the Cell; another team adds its own Cell
   instead of editing it.

## Commands

```bash
python -m primus_turbo.kernels check                 # manifests, layout, dependencies; also in pre-commit and CI
python -m primus_turbo.kernels list [--operator O] [--arch A]
python -m primus_turbo.kernels test [KERNEL_ID ...]  # the Cells' own tests
python -m primus_turbo.kernels run KERNEL_ID FIELD=VALUE ... [--bench]   # one shape
python -m primus_turbo.kernels bench KERNEL_ID [--record]
python -m primus_turbo.kernels explain KERNEL_ID FIELD=VALUE ...         # the configuration a shape runs
python -m primus_turbo.kernels evidence [KERNEL_ID ...]
python -m primus_turbo.kernels build [KERNEL_ID ...] # native code, after an edit
```

`check`, `list`, `explain` and `evidence` need no GPU and no build. `test`, `run` and `bench` run on the current GPU
(`HIP_VISIBLE_DEVICES`), which nothing else should use while they time.

## Where to go next

| To | Read |
|---|---|
| write, change or migrate a kernel | [kernel-develop](../../agent/skills/kernel-develop/SKILL.md) |
| see what an operator computes | the README in its directory, e.g. [`gemm/`](gemm/README.md), [`grouped_gemm/`](grouped_gemm/README.md) |
| find or add a collective fused with a GEMM | [`fused_collective_gemm/`](fused_collective_gemm/README.md) |
| find or add a dispatch or combine of a mixture of experts | [`moe/`](moe/README.md) |
| review a kernel PR | [kernel-review](../../agent/skills/kernel-review/SKILL.md) |
| know what a Cell implements and how it is judged | the operator's contracts, e.g. [`dispatch/gemm/contracts/`](../dispatch/gemm/contracts/__init__.py) |
| know how the layers fit and why | [architecture](../../docs/architecture.md) |
