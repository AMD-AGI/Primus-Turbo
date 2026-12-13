# Zero sub-project refactor: report

Branch `refactor/zero-subproject`, worktree of Primus-Turbo; not merged into `feat/zero` or main.
Measured on 4 x MI455X (gfx1250), ROCm SDK wheels (HIP 7.18), PyTorch 2.14, `HSA_ENABLE_SDMA=0`.
gfx950 (MI355X) was not available: compile and code-object checks only.

## 1. Baseline and final commit

- Baseline: `origin/feat/zero` at `f8001021644d9dafb310231bfe76ba5bb4bd89a1`. `feat/zero` had no new
  commits when this report was written (checked against the remote), so the branch needs no rebase.
- Final: the head of `refactor/zero-subproject` (the commit adding this report; list in section 14).

## 2. Directory tree

Before: [audit.md](audit.md) section 1 (SDMA runtime in `zero/csrc/sdma`, GEMM and fused-op code mixed
in `zero/csrc/gemm` and `zero/csrc/collective`, HipKittens in `zero/csrc/hipkittens`, Python in
`primus_turbo/zero`, the build in Primus-Turbo's `setup.py`).

After:

```
zero/
  README.md  LICENSE  build_config.py  setup.py  pyproject.toml  build.sh
  csrc/runtime/{macros.h, arch/{arch.cuh, gfx1250/, gfx950/}, sdma/{sdma_queue.cuh, gfx1250/, gfx950/}, sync/sys_sync.cuh}
  csrc/ep/{zero_ep.h, zero_ep.cu, common, dispatch, combine, wait .cuh, gfx1250/, gfx950/}
  csrc/collective/{zero_collective.h, zero_collective.cu, gfx1250/zero_reduce.cu}
  csrc/gemm/{zero_gemm.h, operand, schedule, epilogue, launch .cuh, gfx1250/, gfx950/}
  csrc/collective_gemm/{zero_collective_gemm.h, operand, schedule, epilogue, launch .cuh, gfx1250/, gfx950/}
  csrc/pytorch/{bindings.cpp, common.hpp, zero_{ep,collective,gemm,collective_gemm}.{hpp,cpp}}
  python/primus_zero/{runtime, ep, collective, gemm, collective_gemm}/
  third_party/hipkittens/{cdna4, cdna5, LICENSE, README.md}
  tests/{conftest.py, runtime, ep, collective, gemm, collective_gemm}/
  benchmark/{ep, collective, gemm, collective_gemm}/
  docs/{architecture.md, build.md, refactor/, <historical design docs>}
```

## 3. Module dependencies

See [../architecture.md](../architecture.md). C++ includes and Python imports, checked file by file:

```
collective_gemm -> collective, gemm, runtime
ep              -> runtime
collective      -> runtime
gemm            -> runtime, third_party/hipkittens
pytorch         -> ep, collective, gemm, collective_gemm, runtime/macros.h
```

No cycles; nothing in `zero/` includes or imports Primus-Turbo. Primus-Turbo depends on Zero in
three places: `primus_turbo.zero` (re-exports and `ZeroEPTokenDispatcher`), the FlyDSL backend of the
Zero* collective GEMMs (`primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py`,
imports `primus_zero.collective`), and the root `setup.py` (loads `zero/build_config.py`).

## 4. File move map

C++ and Python: [audit.md](audit.md) sections 4 and 5, as executed, except that
`primus_turbo.zero._C` was removed rather than kept as an alias (section 13).

Tests and benchmarks:

| Baseline | Now |
| --- | --- |
| `zero/tests/sdma_smoke.cu` | `zero/tests/runtime/` |
| `zero/tests/test_zero_ep_dispatch.py` | `zero/tests/ep/` |
| `zero/tests/test_zero_collective_{poster,push}.py`, `test_zero_collectives_gfx1250.py` | `zero/tests/collective/` |
| `zero/tests/test_zero_gemm_gfx1250.py`, `test_zero_wgrad.py` | `zero/tests/gemm/` |
| `zero/tests/test_zero_{collective_gemm,a2a_gemm}_gfx1250.py`, `test_zero_{ag,rs}_group.py`, `test_zero_wgrad_ops.py` | `zero/tests/collective_gemm/` |
| `zero/tests/test_zero_ep_token_dispatcher.py` | `tests/pytorch/modules/` (Primus-Turbo integration test) |
| (new) | `zero/tests/runtime/test_zero_runtime.py`, `test_zero_ep_collective_interleave.py` |
| `zero/benchmark/bench_zero_ep_dispatch.py` | `zero/benchmark/ep/` |
| `zero/benchmark/bench_zero_gemm_tile.py` | `zero/benchmark/gemm/` |
| `zero/benchmark/bench_zero_{mla_shapes,vs_cu}.py` | `zero/benchmark/collective_gemm/` |
| `benchmark/ops/training/bench_zero_collectives_gfx1250.py` | `zero/benchmark/collective/` |
| `benchmark/ops/training/bench_a2a_gemm_gfx1250.py` | `zero/benchmark/collective_gemm/` |

`benchmark/ops/training/bench_{ag_gemm,gemm_rs}_gfx1250.py` stay in Primus-Turbo (they compare the
Zero ops with Primus-Turbo's other backends). The historical design documents under `zero/docs/`
keep the paths they were written with.

## 5. Build and install

[../build.md](../build.md). In short: `GPU_ARCHS=gfx1250 zero/build.sh` (in place) or
`cd zero && pip install -e . --no-build-isolation`; Primus-Turbo's `setup.py` builds the same
extension from the same `build_config.py`.

## 6. Clean and incremental builds

[../build.md](../build.md) has the table (standalone, gfx1250, no ccache, `MAX_JOBS=64`): clean 19.8 s
(gfx950 19.6 s), nothing changed 1.4 s, one EP / GEMM / collective-GEMM / runtime header change 3.9 to
5.1 s recompiling exactly the objects that include it. Inside Primus-Turbo's build: full in-place
build with ccache 1 min 23 s; after an edit of `zero/csrc/ep/zero_ep.cu` 6.8 s (only `zero_ep.o`
recompiled, only `primus_zero._C` relinked; `libprimus_turbo_kernels` and `primus_turbo.pytorch._C`
untouched); nothing changed 3.0 s, nothing recompiled.

## 7. Detached-directory validation

`zero/` copied alone (tracked and new files, no build outputs; 256 files, 3.1 MB) to
`/tmp/zero-standalone` in the container; a fresh venv on top of the container's site-packages,
where neither `primus_turbo` nor `primus_zero` is importable (checked); `PYTHONPATH` unset.

| Check | Result |
| --- | --- |
| `GPU_ARCHS=gfx1250 ./build.sh` | ok, 20 s |
| `python -m pip install -e . --no-build-isolation` | ok, 21 s |
| `python -c "import primus_zero; import primus_zero._C"` (cwd `/`) | ok (after the fix below) |
| load paths | `primus_zero` and `_C` from `/tmp/zero-standalone/python/primus_zero/` |
| `primus_turbo` modules in `sys.modules` after importing every `primus_zero` module | none |
| headers the build used (ninja's dependency log, 5143 paths) | 108 from the copy, the rest from PyTorch, the ROCm SDK and `/usr`; none from a Primus-Turbo tree |
| paths into a Primus-Turbo tree inside the `.so` | none |
| `ldd` | `libamdhip64`, `libdrm`, `libdrm_amdgpu`, `librocm_sysdeps_numa` (runpath into the ROCm SDK), libstdc++/libc; `libc10`, `libtorch*`, `libc10_hip`, `libtorch_hip` resolve from the loaded `torch` |
| `python -m pytest tests/` | 77 passed, 13 skipped (8 GPUs: 6; gfx950: 7) |
| `pip uninstall primus-zero` | ok |

Found and fixed: the first run failed `import primus_zero._C` with `libc10.so: cannot open shared
object file`. Within Primus-Turbo something had always imported torch first; `primus_zero` now
imports torch before its extension can load, and `tests/runtime/test_zero_runtime.py::test_extension_imports_first`
covers it. The 8 tests fewer than in the repository are the FlyDSL / mixed backend cases of
`test_zero_collective_gemm_gfx1250.py`, collected only where Primus-Turbo imports (98 collected in
the repository, 90 here).

## 8. API compatibility

- `primus_turbo.zero`, `primus_turbo.zero.{ep, collective_gemm, collectives}`: every name of the
  baseline, re-exported from `primus_zero` (`collective_gemm` keeps its private names too);
  `ZeroEPTokenDispatcher` unchanged in `primus_turbo.zero.token_dispatcher`.
- `primus_zero.{runtime, ep, collective, gemm, collective_gemm}`: the new homes.
- Removed: `primus_turbo.zero._C` (now `primus_zero._C`), `PRIMUS_TURBO_ZERO_ONLY` (no longer
  needed: `zero/build.sh` builds Zero alone), `primus_turbo.common.envs.PRIMUS_TURBO_ZERO_BANK_MB`
  (the variable keeps its name and meaning; `primus_zero.runtime.envs` reads it).
- Moved: the test and benchmark paths of section 4.

## 9. Correctness

gfx1250, 4 x MI455X, final tree (`HSA_ENABLE_SDMA=0`):

| Suite | Result | Baseline |
| --- | --- | --- |
| `pytest zero/tests` (repository) | 83 passed, 15 skipped (8 GPUs: 8, gfx950: 7) | 78 passed, 14 skipped |
| `pytest tests/` in the detached copy | 77 passed, 13 skipped | n/a |
| `pytest tests/pytorch/modules/test_zero_ep_token_dispatcher.py` | 3 passed, 1 skipped (8 GPUs) | same |
| `torchrun --nproc_per_node 4 zero/tests/collective_gemm/test_zero_a2a_gemm_gfx1250.py` | OK | not rerun |
| `torchrun --nproc_per_node 4 zero/tests/collective_gemm/test_zero_ag_group.py` | OK | not rerun |
| `torchrun --nproc_per_node 4 zero/tests/collective_gemm/test_zero_rs_group.py` | fails: "zero GEMM: gfx1250 launches every tile" | the same failure |
| `torchrun --nproc_per_node 4 zero/tests/collective_gemm/test_zero_wgrad_ops.py` | fails: the same assertion | the same failure |

The pytest difference: the token-dispatcher test moved out (3), new runtime tests (6 passed + 1
skipped) and the EP + collective interleave test (2 passed + 1 skipped). Covered: ZeroEP dispatch,
replay, combine, slot pool and overflow (`ep/`), the token dispatcher, standalone AG / RS / A2A,
plain GEMM, AG-GEMM, GEMM-RS, A2A-GEMM, GEMM-A2A, the group variants, HIP and FlyDSL backends, EP
and collectives interleaved in one process. The two failing scripts call the gfx950 weight-gradient
path on gfx1250 and fail identically at the baseline.

Device code: every device function compared with the baseline, instructions (addresses and
encodings dropped) and kernel metadata (registers, spills, LDS, scratch, kernarg size). gfx1250: 53
functions, 49 identical, 4 differing only in pc-relative literals; the final tree's build is
identical to phase 3's. gfx950: 31 functions, 24 identical, 7 literal-only (phase 3 build). The
Primus-Turbo build and the standalone build of the gfx1250 extension are identical.

gfx950 runtime correctness: not run (no MI355X); section 12.

## 10. Performance

Baseline tree (f8001021) and the refactor tree, interleaved bench by bench in one session, two rounds
(round 1 baseline first, round 2 refactor first), 4 x MI455X; latency in us, each entry averaged over
its two rounds. "Spread": geomean over entries of the ratio of a tree's two rounds.

| Bench | Metric | n | refactor / baseline (geomean) | entries > +5% | spread base / refactor |
| --- | --- | --- | --- | --- | --- |
| AG-GEMM (`bench_ag_gemm_gfx1250.py --op zero_hip`) | fused | 10 | 1.0001 | 0 | 1.003 / 1.002 |
| GEMM-RS (`bench_gemm_rs_gfx1250.py --op zero_hip`) | fused | 10 | 0.9994 | 0 | 1.003 / 1.004 |
| A2A-GEMM | zero / fgemm / fcomm | 14 | 0.9996 / 0.9975 / 0.9960 | 0 | ~1.008 |
| GEMM-A2A | zero / fgemm / fcomm | 12 | 1.0011 / 1.0009 / 1.0041 | 0 | ~1.008 |
| GEMM tile | hip / hip_op | 20 | 0.9995 / 1.0008 | 0 | 1.004 / 1.004 |
| standalone collectives, sweep + shapes | push / pull / sym / inplace / zero | 46 / 44 / 46 / 19 / 20 | 0.9992 / 1.0010 / 1.0016 / 0.9968 / 0.9988 | 0 | 1.007-1.022 |
| collectives beside a GEMM, reduce | 10 metrics | 1-3 | 0.964-1.003 | 0 | |
| ZeroEP dispatch / combine / pipelined (`bench_zero_ep_dispatch.py`) | us | 15 | 1.0010 | 0 | 1.007 / 1.010 |

No reproducible regression. Round 1 alone had a few small-message collective entries (1-8 MiB,
~30 us) above +5%; none repeated in round 2. The 0.964 is two "push beside a GEMM" entries where the
refactor tree's own two rounds differ by 7.5%. Not measured: peak memory (the benches do not report
it; allocation code moved unchanged), the weight-gradient GEMM (gfx950 only).

## 11. Remaining dependencies and technical debt

External: PyTorch (ROCm), ROCm (hipcc, HIP runtime, static `libhsakmt.a`, `libdrm`, `libdrm_amdgpu`,
`libnuma`), ninja, setuptools; vendored HipKittens. Optional, through Primus-Turbo: FlyDSL backend,
DeepEP / hipBLASLt comparisons, `ZeroEPTokenDispatcher`.

Debt: [../architecture.md](../architecture.md#technical-debt): no engine arbitration between EP and
Collective; device posting open-coded at nine doorbell sites with two ring conventions; `Push` and
`Xfer` overlap; `TileWorkOf` carries collective fields; `runtime/arch` mixes wave helpers and SDMA
ordering; `primus_turbo::*` namespaces, `PRIMUS_TURBO_*` defines and the bank variable keep their
Primus-Turbo names; SymmetricMemory is IPC-only; one architecture per build; the gfx1250 failures of
the two weight-gradient scripts; four torchrun-only test scripts without a pytest entry
(`test_zero_a2a_gemm_gfx1250.py`, `test_zero_ag_group.py`, `test_zero_rs_group.py`,
`test_zero_wgrad_ops.py`).

## 12. Tests not run

| What | Why | Command |
| --- | --- | --- |
| Everything on gfx950 (MI355X) | no gfx950 GPU here; build and code objects checked | `GPU_ARCHS=gfx950 zero/build.sh && HSA_ENABLE_SDMA=0 python -m pytest -rs zero/tests && HSA_ENABLE_SDMA=0 python -m pytest -rs tests/pytorch/modules/test_zero_ep_token_dispatcher.py` and the four torchrun scripts with `--nproc_per_node 8` |
| 8-GPU cases (8 in `zero/tests`, 1 token dispatcher) | 4 GPUs | the same pytest commands on an 8-GPU node |
| Weight-gradient TFLOPS, MI355X perf | gfx950 only | `torchrun --nproc_per_node 4 zero/benchmark/collective_gemm/bench_zero_vs_cu.py`, `python zero/benchmark/gemm/bench_zero_gemm_tile.py --json` on MI355X, for the baseline and this branch |
| Peak memory | not reported by the benches | n/a |
| Primus-Turbo's test suite outside Zero | the refactor changes no Primus-Turbo op; Primus-Turbo was built and the Zero integration tests (token dispatcher, FlyDSL backend) ran | `pytest tests/` from the repository root |
| Multi-node | no fabric (SymmetricMemory is IPC-only, single OS instance) | n/a |

## 13. Deviations from the target and why

- `primus_turbo.zero._C` removed instead of aliased: inside the baseline only `primus_turbo/zero` and
  the build referred to it; one name keeps one module object per `.so`.
- `PRIMUS_TURBO_ZERO_BANK_MB` is read at every use by `primus_zero.runtime.envs` instead of through
  Primus-Turbo's cached `envs`; same name, same values, and the tests no longer reset Primus-Turbo's
  cache.
- Primus-Turbo-only compile defines Zero never reads (`BUILD_CK_BACKEND`, `BUILD_HIPKITTENS_BACKEND`,
  `CK_TILE_USE_OCP_FP8` on gfx950) and the rpath to the non-existent `<rocm>/hip/lib` are not in
  Zero's build; code objects are unchanged.
- No hipify for Zero: the sources compile as written (the bindings include `<ATen/hip/HIPContext.h>`,
  the one substitution hipify used to make).
- `PRIMUS_TURBO_ZERO_ONLY` removed: `zero/build.sh` builds Zero alone now.
- Names: namespaces, defines and the bank variable keep `primus_turbo` / `PRIMUS_TURBO` (renaming
  them is not structure; section 11).
- Formatting: files moved from places pre-commit did not check before (`benchmark/ops/training`
  scripts, `zero/benchmark`) were reformatted by the repository's hooks, with two lint fixes in
  `bench_zero_collectives_gfx1250.py` (an unused variable, an f-string without fields); no other
  formatting change.
- `primus_zero` imports torch at import (section 7).
- The benchmarks that compared with Primus-Turbo backends (DeepEP, hipBLASLt, FlyDSL) skip those rows
  when Primus-Turbo is not importable; `bench_zero_gemm_tile.py` carries its shape tables instead of
  importing them from Primus-Turbo.

## 14. Commits

Remote branch: [refactor/zero-subproject](https://github.com/AMD-AGI/Primus-Turbo/tree/refactor/zero-subproject)

| Commit | |
| --- | --- |
| `b6e29d5f` | phase 0: audit, dependency graph, move map, baseline |
| `46aa8218` | phase 1: C++ layout by module (runtime, collective, gemm, collective_gemm) |
| `6707cd36` | phase 2: `primus_zero` Python package, `primus_turbo.zero` re-exports |
| `d7e63f4a` | phase 3: independent build of `primus_zero._C` |
| `b85406af` | phase 4: tests and benchmarks by module, docs, regression validation |
| head | phase 5: this report, CHANGELOG |

Sync risk: `feat/zero` was frozen during the refactor. A later commit there that touches `zero/csrc`,
`primus_turbo/zero` or the moved tests and benchmarks has to be replayed onto the new paths (the move
maps above); the per-kernel code-object comparison (`isa_compare.py` in the refactor's working
notes) is the check that such a replay changed no device code.
