# Kernel-centric architecture: foundation and migration guide

Primus-Turbo is moving, incrementally, from kernels grouped by backend (`flydsl/`, `triton/`,
`csrc/kernels/`) to independent **Kernel Cells** grouped by operation and architecture. The plan
and its phases are in tracking issue #879. This page says what exists, where a change goes, how a
kernel in production moves to a Cell, and what has deliberately not changed.

- Routing and rules: [`primus_turbo/kernels/README.md`](../../primus_turbo/kernels/README.md)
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

The rules that follow from these are in the [Cell rules](../../primus_turbo/kernels/README.md#rules)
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
| Cell layout and rules; manifest schema | `primus_turbo/kernels/README.md`; `primus_turbo/kernels/_cell.py` | defined |
| Metadata validation, discovery, layout and dependency-boundary check | `primus_turbo/kernels/_cell.py`, `python -m primus_turbo.kernels check \| list` | implemented, CPU only; runs in pre-commit and CI lint |
| Framework compatibility and entry ABI (`frameworks`, `abi`) | manifest | defined and validated |
| Architecture-independent Cells (`generic` with `archs`), several precisions, per-entry ABI | manifest | defined and validated |
| Declared coupling to the existing trees (`legacy_deps`) | manifest; enforced on `src/` imports | defined and checked |
| Request check `supports(request)` | manifest key | implemented; asked by the dispatcher before a Cell is a candidate |
| Component boundary and convention | `primus_turbo/common/README.md` | defined; components `flydsl/buffer_ops`, `flydsl/prims`, `hip/base`, `hip/dtype`, `hip/device` |
| Skills | `agent/skills/kernel-develop`, `agent/skills/kernel-review` | added |
| Operator harness: shape fields, layouts, precisions, reference, tolerances, timing protocol | `primus_turbo/kernels/<operator>/_harness/` (the GEMM contracts, PyTorch) | implemented; called by a Cell's tests and benchmark |
| Records (`results.jsonl`) and evidence | `primus_turbo/kernels/_records.py`, `python -m primus_turbo.kernels evidence` | implemented; a Cell without evidence for its current source is not an automatic candidate |
| Kernel Cells | `primus_turbo/kernels/<operator>/<arch \| generic>/<cell>/` | GEMM Cells on gfx950 and gfx1250 (`python -m primus_turbo.kernels list`). In production: [the migrated ones](#the-first-production-migration). The others run only when asked for |
| Build and load tool | `python -m primus_turbo.kernels build`, `primus_turbo.kernels.entry` | a native Cell compiles into a library of its own, cached by everything it depends on; an entry is returned as a callable |
| Dispatch | `primus_turbo/pytorch/kernels/gemm/gemm_cell.py` | for the bf16 / fp16 / fp32 GEMM: [three modes](../operators/gemm.md#choosing-the-kernel), auto, backend pin and kernel pin. Cells are candidates only with `PRIMUS_TURBO_KERNEL_CELLS`, except a pinned one and a migrated one |

Not changed: every public API of PyTorch and JAX, which backend runs by default, the default build
(`setup.py` compiles Cells only with `PRIMUS_TURBO_BUILD_KERNEL_CELLS=1`), the CI workflows, the
DeepEP, ZeroEP and JAX runtimes, and every kernel that has not been migrated. Changed for everyone:

- the `TRITON` backend of the bf16 / fp16 GEMM runs a Cell for NT products on gfx950
  ([below](#the-first-production-migration));
- on gfx1250 the `FLYDSL` backend of the bf16 GEMM and every dense MXFP8 GEMM run Cells
  ([below](#the-gfx1250-dense-gemms)), with the same machine code as before;
- so do the `FLYDSL` backend of the bf16 grouped GEMM and every MXFP8 grouped GEMM on gfx1250
  ([below](#the-gfx1250-grouped-gemms-flydsl));
- `primus_turbo/pytorch/core/backend.py` resolves a call to one implementation before it runs it,
  and the dispatch report carries a kernel ID next to the backend. A backend choice may name a
  kernel ID; a dispatcher without Cells refuses one;
- auto-tune requested for the GEMM alone no longer times an accumulating GEMM on the caller's `out`.

`tools/check_arch_layout.py` skips `primus_turbo/kernels/`, because a Cell declares its
architecture in its own manifest; it checks everything else exactly as before. Two pre-commit hooks
are added (`check-kernel-cells`, `test-kernel-cells`); CI's lint job runs them with the others.

## Where does my change go?

Every kernel change is one of these kinds. Each has its own scope and its own acceptance; a PR is
one kind. The two skills use the same names.

| Kind | You are | May change | Must not change | Accepted when |
|---|---|---|---|---|
| **New Cell** | adding a kernel for a shape, format, architecture or technology | the new Cell's directory | any other kernel, README, dispatcher, harness, component, the build | the harness passes on what it claims; it is timed against the family's baselines in one run; `evidence` passes |
| **Existing Cell** | optimizing or fixing a Cell you own | that Cell's directory | its contract; any other Cell, even one with the same code | the same, recorded again on the final source, **and** timed against its own previous version in one run: every shape reported, no claimed shape lost. For a Cell in production, also the public operator's tests |
| **Legacy migration** | moving a kernel that production runs into a Cell | that legacy file, the frontend lines that call it, the Cell, their tests | public API, autograd, default backend, runtimes; variants that are not moving | [the migration acceptance](#migrating-an-existing-kernel): same results and no slower than the code it replaces, which is then deleted |
| **Common component** | changing `primus_turbo/common/` | the component | a Cell's algorithm; the kernels of the existing trees | every Cell that depends on it, directly or not, is validated and recorded again, one result per Cell |
| **New operator** | adding an operator that has no Cells yet | `kernels/<operator>/README.md` and `_harness/`, its row in `kernels/README.md`, the harness's tests | other operators, any dispatcher, the build | the harness passes a correct kernel and fails each kind of wrong one. Cells follow, one PR each |
| **Harness** | changing what an operator's Cells are judged by | `kernels/<operator>/_harness/` and its tests | any Cell's `src/`; a tolerance only to make a Cell pass | every Cell it judges is recorded again |

What fits none of them:

- fixing or tuning a kernel that is not a Cell: work in its current location, as before, and do not
  move it on the side;
- a dispatcher (also to take an operator's Cells into production), the tools or the build: a PR of its own;
- a kernel that a public operator must run today, where the dispatcher does not take Cells yet
  (everything but the bf16 / fp16 / fp32 GEMM): the existing trees.

## The pilot Cell

`primus_turbo/kernels/gemm/gfx950/bf16_persistent_triton/` is the first real Cell, the worked
example, and the first one in production: the persistent Triton GEMM of `BackendType.TRITON`, bf16
and fp16, for every layout. The device kernel, the launch configuration, the origami tile selection
and the compiler knob helper are all files of the Cell, and it imports nothing from the rest of
`primus_turbo`.

```bash
pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/bf16_persistent_triton       # one gfx950 GPU
python -m primus_turbo.kernels.gemm.gfx950.bf16_persistent_triton.benchmark.bench [--record]
```

Its `results.jsonl` holds the recorded runs. hipBLASLt is faster on most recorded shapes, so the
default backend stays `HIPBLASLT`: the migration replaced what `TRITON` runs, not what callers get
by default.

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

`primus_turbo/kernels/gemm/gfx950/fp8_tensorwise_persistent_triton/` is the first Cell with a harness
other than `gemm`: E4M3 operands with one scale per tensor (`gemm/_harness/gemm_fp8_tensorwise.py`).

## Adding a Cell

1. Pick the operation, target architecture, precision, layout and shapes, and write the contract
   down. Search first: `python -m primus_turbo.kernels list --operator <op>`, and the existing
   trees.
2. Create `primus_turbo/kernels/<operator>/<arch>/<cell>/` with `manifest.yaml`, `src/`, `tests/`
   and `benchmark/`. `<arch>` is the gfx ID the code is written for, or `generic` (with `archs`)
   when the source does not depend on the architecture. Name your team as `owner`.
3. Implement, test against an independent reference, benchmark against the applicable baselines
   in one run. If the operator has a harness (`kernels/<operator>/_harness/`), both go through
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
| Primitives in `primus_turbo/flydsl/utils/`, `primus_turbo/common/triton/tuning/` (instruction wrappers, buffer and LDS access, barriers) | components under `primus_turbo/common/<technology>/` (`flydsl/buffer_ops` and `flydsl/prims` exist, as copies; the originals stay in place for the existing kernels); a primitive that is not a component yet is listed in the Cell's `legacy_deps` |
| Algorithm in those trees: tiles, main loops, pipelines, tile selection and tuning heuristics | copied into each Cell that uses it, with `provenance`; never a component |
| `primus_turbo/pytorch/kernels/**/_impl.py` dispatch | stays; the backends of the bf16 GEMM dispatcher offer their Cells when `PRIMUS_TURBO_KERNEL_CELLS` is on, the others not yet |

`primus_turbo/kernels/` holds kernel implementations. It is unrelated to
`primus_turbo/pytorch/kernels/`, the frontend's dispatch layer, which keeps its name and role.

## Migrating an existing kernel

A kernel moves only as a planned phase of issue #879. A **migration PR** is a different kind of PR
from an ordinary kernel PR: it edits or removes the legacy implementation and the frontend code that
called it. It is allowed to, under these constraints:

- check open PRs that touch it and agree the move with its maintainers first;
- one kernel family per PR, with a single source of truth afterwards for what moved (a thin wrapper
  at the old location if something still imports it);
- record where it came from in `provenance` (`kind: migrated`, the old paths and revision) and keep
  license headers;
- establish numerical and performance parity with the original before optimizing, and optimize in
  a separate PR;
- the frontend, autograd and dispatch stay outside the Cell, for PyTorch and for JAX; a kernel
  both frameworks use is validated with both before the old path is removed;
- a runtime (DeepEP, ZeroEP, a JAX runtime) is not restructured as a side effect of moving a
  kernel;
- kernels that share an algorithm today (several kernel families built on one tile) each take
  their own copy of it into their Cell. The shared file is not turned into a common component,
  and it is removed from the old tree only when its last user has migrated.

In order:

1. **Find every caller** of the legacy entry, not only the dispatcher: other kernels, tests,
   benchmarks, JAX. Write down what they rely on that the harness contract does not say
   (accumulation, a wider output dtype, views, how operands are classified). The pilot's legacy code
   chose its configuration by strides, not by the transpose flags, so `gemm(x, w.T)` had to move
   with the flagged NT calls.
2. **Decide what moves**: whole variants, by a condition the wrapper can test before the call. What
   production needs beyond the harness becomes a second named entry of the Cell, not a second copy.
3. **Keep a copy of the old file outside the tree** for the comparison, switch the wrapper, delete
   the branches nothing reaches any more.
4. **Accept** on the architecture that moved, with Cells off, because that is what users run:
   - results against the old code in one process: bit-identical where the device kernel is the same;
   - time against the old code in one interleaved run: large shapes and a small one, where the cost
     of the call shows. State the small-shape cost even when it is accepted;
   - forward, backward, autograd, non-contiguous operands, accumulation, graph capture;
   - backend pin, kernel pin, auto-tune, and the dispatcher's own time per call;
   - the operator's whole test file with the backend pinned, against the same run on `main`: the
     same tests fail, by name, or none;
   - an installed wheel, outside the checkout.
5. **Write down** what was deleted, what stays and why.

### The Triton GEMMs

`primus_turbo/triton/gemm/` is gone. What it did is four Cells for each of gfx942, gfx950 and gfx1250:
`bf16_persistent_triton`, `fp8_tensorwise_persistent_triton`, `fp8_rowwise_persistent_triton` and
`fp8_blockwise_autotune_triton`.

| | |
|---|---|
| Moved | every call of `BackendType.TRITON` in `gemm` and `gemm_fp8`: NT, NN, TN and TT, bf16 / fp16 / E4M3 / E5M2 and their mix, every output dtype, accumulation. The entries `nt`, `nn` and `tn` have the harness's form; `into` has the rest, and is what the backends call |
| Unchanged for callers | `turbo.ops.gemm`, `turbo.ops.gemm_fp8`, autograd, the default backends |
| Changed for callers | the dispatch report names the Cells. FP8 results at edge tiles, below |
| Deleted | `gemm_kernel.py` and `gemm_fp8_kernel.py` with their Python entry points `gemm_triton_kernel` and `gemm_fp8_*_triton_kernel` |
| Stays | `triton/utils/`, which other Triton kernels use |

Each architecture has a copy, because evidence belongs to one architecture. gfx1250 takes the launch
configuration of gfx942, as it always did. The wrappers import the Cells by module path, so these paths
need neither PyYAML nor the Cell tools nor `PRIMUS_TURBO_KERNEL_CELLS`.

**A fault found and fixed.** The FP8 kernels declared the indices of a tile contiguous also where they wrap
around at the edge of the matrix. With one scale per tensor or per row, `M` or `N` not a multiple of 256
could give wrong values in the first rows and columns, or a read past the operands (a GPU memory
fault), and `K = 1` aborted the queue. Of 66 such cases the old kernels got 19 wrong with the gfx942
configuration, 24 on gfx1250, and faulted on gfx950; the Cells pass all 66 on each. Shapes of whole tiles
give the same bits as before.

**Checked** against the code they replaced: over at least 6000 random calls per architecture the launch
arguments are the same, except for bf16 calls on gfx950 that are stored as NT and flagged otherwise, which take
the NT configuration since the pilot. Time per call on MI355X and MI455X: bf16 0.99x to 1.02x on
large shapes, FP8 0.85x to 1.07x. Small shapes take 2 to 4 us more (at 256x256x256, 1.06x for bf16 and up to 1.19x for FP8),
most of it the check of the contract. TN at 1000x3000x512 with FP8 on gfx1250 takes 1.6x: its edge tiles were wrong before.

**FP8 on gfx1250 loses accuracy with `K`.** The relative rms error grows with the square root of `K`
(2.4e-4 at 8192, 2.7e-3 at 1048576; about 1.5e-5 up to 1048576 on gfx950). It is a property of the migrated kernels, not
of the move. The Cells claim `K` up to 262144 there, where every test meets the bound; the backend
still accepts more.

**gfx942 is not validated.** No gfx942 GPU was available. Its Cells have no records, so nothing selects them by
itself but the `TRITON` backend they were moved from. Their configuration was compared with the old one, and
run on a gfx950 GPU; that says nothing about the code compiled for gfx942.

### The gfx1250 dense GEMMs

`gemm/gfx1250/bf16_nt_tdm_flydsl`, from `primus_turbo/flydsl/gemm/gfx1250/gemm_bf16_kernel.py`, and
`gemm/gfx1250/mxfp8_nt_tdm_flydsl`, from `gemm_mxfp8_kernel.py` and `gemm_mxfp8_heuristic.py` beside it.

| | |
|---|---|
| Moved | the bf16 NT GEMM of the `FLYDSL` backend; the dense mode of the MXFP8 GEMM: forward, both gradients and accumulation, bf16 and fp32 output (entry `nt_into`), and its configuration tables |
| Unchanged for callers | `turbo.ops.gemm`, `turbo.ops.gemm_fp8`, autograd, the default backends |
| Changed for callers | the dispatch report names the Cells. An MXFP8 output whose row stride times 256 rows passes 2 GiB raises; it wrapped around in a 32-bit offset before. A process may run them on several GPUs: a compiled FlyDSL launcher works on the GPU of its first launch only, so each GPU now compiles its own |
| Deleted | `gemm_bf16_kernel.py`; the dense entry, tables and branches of the MXFP8 files |
| Stayed | the grouped-M and variable-K modes of the MXFP8 mainloop, until [the grouped GEMMs](#the-gfx1250-grouped-gemms-flydsl) moved |

The MXFP8 mainloop served three modes. The Cell has the dense one only: about 830 lines of the 2700, by
removing what a constant condition switches off. That is safe to do because the result can be compared: over
the gfx1250 MXFP8 GEMM test file, dense and grouped, the 76 kernels compiled before and after have the same
final assembly.

Its operands are in 16x16 blocks with packed scales, as the gfx1250 quantizers write them, so it has a
harness of its own, `gemm_mxfp8_blocked`. No other MXFP8 GEMM runs on gfx1250: its benchmark is timed next to
hipBLASLt's bf16 GEMM of the same shape.

Measured on MI455X against the code they replaced, same process: outputs are bit-identical; the time per
call is 0.98x to 1.02x the old one from 256x256x256 to 8192x8192x8192. `turbo.ops.gemm` with the backend
pinned takes about 1 to 2 us more per call (22.3 to 23.7 us at 256x256x256).

### The gfx950 grouped GEMMs, FlyDSL

Five Cells under `grouped_gemm/gfx950/`. Grouped-M and variable-K are separate, as either can be replaced alone.

| Cell | From `primus_turbo/flydsl/grouped_gemm/` | Production |
|---|---|---|
| `mxfp8_nt_grouped_m_flydsl` | the grouped-M half of `grouped_gemm_mxfp8_kernel.py` | forward and dgrad of `grouped_gemm_fp8` MX, `FLYDSL`, the default; the GEMM stage of the fused MXFP8 GLU |
| `mxfp8_nt_variable_k_flydsl` | its variable-K half | wgrad of the same, and into an fp32 `main_grad` |
| `bf16_nt_grouped_m_flydsl` | the NT launch of `grouped_gemm_bf16_kernel.py` and its tile in `gemm_bf16_kernel.py` | forward of `grouped_gemm`, `FLYDSL` (the default is `TRITON`) |
| `bf16_nn_grouped_m_flydsl` | the NN launch and its tile | dgrad, `FLYDSL` |
| `bf16_tn_variable_k_flydsl` | the variable-K launch and tile | wgrad, `FLYDSL` |

| | |
|---|---|
| Unchanged for callers | the public operators, autograd, the default backends, backend pinning, the auto-tune candidates |
| Changed for callers | the dispatch report names the Cells. Operands past what a 32-bit offset reaches raise. A process may run them on several GPUs: each compiles its own launcher. The `FLYDSL` backend of the bf16 grouped GEMM declines, on gfx950, an odd n for NN and an odd m or n for variable-K, and k below 128 or not a multiple of 64: the first gave wrong output, the others failed in the kernel. An unpinned call then takes another backend, a pinned one raises |
| Deleted | the MXFP8 kernels: `grouped_gemm_mxfp8_kernel.py` keeps the two functions the backend and the GLU kernel call, as forwarding of about 100 lines |
| Stays | `grouped_gemm_bf16_kernel.py`, all of it: the JAX grouped GEMM, the MegaMoE backward, `flydsl/mega/bf16/`, the kernels fused with communication (`flydsl/fused_collective_gemm/`), `grouped_gemm_bf16_dispatch.py` and two benchmarks run it. It goes when they have their own copies |

The helpers these kernels used serve many kernels by mode flags. A Cell has only what its own launch reaches, and
the result was compared: 67 launches over shapes, formats and modes compile to the same final assembly as before,
and give the same bits. `gemm_helper` can be switched to another variant by the environment; the Cells carry
the stock one and do not follow the switch.

Measured on MI355X against the code they replaced, same process, interleaved: outputs are bit-identical, and the
shapes of DeepSeek-V3 with 8 or 32 experts take 0.99x to 1.01x the old time, accumulation of 256 rows per expert
0.92x to 0.96x. A call costs 4 to 6 us more on the host, most of it the Cell checking its contract. It shows
where the launch is all there is: MXFP8 with 4 groups and 256 x 256 weights takes 20 to 22 us instead of 16
(1.25x to 1.35x).

### Grouped GEMM on gfx950: still to migrate

| Source | What | Used by |
|---|---|---|
| `flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py` | FP8 tensorwise NT, NN and variable-K, five launchers in 5000 lines | `grouped_gemm_fp8` tensorwise, `FLYDSL`, the default; the fused FP8 GLU and MXFP4 kernels import its helpers; JAX |
| `flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py` | MXFP4 NT and variable-K (needs a harness) | `grouped_gemm_fp4`, `FLYDSL`, the default; the fused MXFP4 GLU |
| `triton/grouped_gemm/grouped_gemm_kernel.py` | bf16 / fp16 grouped-M and variable-K, work stealing, segments, accumulation | `grouped_gemm`, `TRITON`, the default; also on gfx942 and gfx1250 |
| `triton/grouped_gemm/grouped_gemm_fp8_kernel.py` | FP8 tensorwise, rowwise, blockwise, MXFP8 | `grouped_gemm_fp8`, `TRITON`: the default of rowwise and blockwise |
| `triton/grouped_gemm/grouped_gemm_fp4_kernel.py` | MXFP4 | `grouped_gemm_fp4`, `TRITON` |
| `csrc/kernels/grouped_gemm/ck_grouped_gemm.cu`, `ck/` | bf16 and FP8, static and work stealing | `CK`, an auto-tune candidate |
| `csrc/kernels/grouped_gemm/hipblaslt_grouped_gemm.cu` | one hipBLASLt GEMM per group | `HIPBLASLT`, when pinned. (`grouped_gemm` runs a single group as a dense GEMM) |
| `flydsl/grouped_gemm/*_glu_kernel.py`, `flydsl/mega/`, `flydsl/fused_collective_gemm/` | GEMMs fused with an activation, quantization or communication | operators of their own, not of `grouped_gemm` |

FP8 tensorwise is the next one: it is the default in training. Its variable-K kernel has two unrelated launchers and a
split of long groups over workgroups, so it is a migration of its own.

### The gfx1250 grouped GEMMs, FlyDSL

Five Cells under `grouped_gemm/gfx1250/`. They share operator and architecture, not code: a bf16 operand is plain
rows, an MXFP8 one 16x16 blocks with packed scales, so the two families have a harness each.

| Cell | From `primus_turbo/flydsl/` | Production |
|---|---|---|
| `mxfp8_nt_grouped_m_tdm_flydsl` | the grouped-M mode of `gemm/gfx1250/gemm_mxfp8_kernel.py` and its tables in `gemm_mxfp8_heuristic.py` | forward and dgrad of `grouped_gemm_fp8` MX, the only MXFP8 path on gfx1250; the backward of the MXFP8 MegaMoE |
| `mxfp8_variable_k_tdm_flydsl` | its variable-K mode and tables | wgrad of the same, into bf16 or added to an fp32 `main_grad` |
| `bf16_nt_grouped_m_tdm_flydsl` | the NT launch of `grouped_gemm/gfx1250/_kernel_nt.py` and its tables | forward of `grouped_gemm`, `FLYDSL` (the default is `TRITON`) |
| `bf16_nn_grouped_m_tdm_flydsl` | the NN launch of the same file | dgrad, `FLYDSL` |
| `bf16_variable_k_tdm_flydsl` | `grouped_gemm/gfx1250/_kernel_vk.py` | wgrad, `FLYDSL`: overwrite, add, and rounding once into a bf16 `main_grad`; the backward of the bf16 MegaMoE |

| | |
|---|---|
| Unchanged for callers | the public operators, autograd, the default backends, backend pinning, the auto-tune candidates, the choice of configuration for every shape |
| Changed for callers | the dispatch report names the Cells. A process may run them on several GPUs: each compiles its own launcher. One expert of 7168 x 2048 (NT) with 2897 rows or more had 16 rows of every 128 wrong; it takes the epilogue that is right. The tuning arguments of the bf16 launchers are gone |
| Deleted | `flydsl/gemm/gfx1250/` and `flydsl/grouped_gemm/gfx1250/`, with the seven test files of their knobs and tables. The Cells' tests hold what those checked of results |
| Stays | `grouped_gemm_bf16_kernel_gfx1250.py`: device helpers of the kernels fused with communication (`flydsl/mega/gfx1250/bf16/`, `flydsl/fused_collective_gemm/gfx1250/`), and the function older Primus releases probe for the accumulating wgrad. `grouped_gemm_bf16_dispatch.py` forwards to the Cells on gfx1250 |

A Cell has the branches its own configurations reach. That was checked, not argued: over every configuration the
shipped tables and rules give, 72 for MXFP8 and 191 for bf16, the old and the new kernel ran in one process and gave
the same bits and the same final assembly, but for the corrected configuration above. In one
or another of the 191 a few scalar instructions come in another order; which one varies from run to run, and
compiling the same kernel several times shows it too.

Measured on MI455X against the code they replaced, same process, interleaved, over the benchmark shapes of the
Cells: from 256 rows per expert on, a call takes 0.99x to 1.01x the old time, and an accumulating one the same. Where
the launch is all there is, the bf16 Cells take 0.53x to 0.57x (one expert of 256 x 256 x 256: 33 to 18 us), as they
build their configuration once per shape; the MXFP8 Cells are within 0.15 us of the old 8 to 9 us. Forward and
backward of `turbo.ops.grouped_gemm` with 4 experts of 64 rows, 256 x 256 weights, take 250 to 350 us instead of 318
to 447; those of `grouped_gemm_fp8` 361 to 499 us instead of 356 to 501.

### Grouped GEMM on gfx1250: still to migrate

| Source | What | Used by |
|---|---|---|
| `triton/grouped_gemm/grouped_gemm_kernel.py` | bf16 / fp16 grouped-M and variable-K, segments, work stealing | `grouped_gemm`, `TRITON`, the default on gfx1250 as well |
| `csrc/kernels/grouped_gemm/hipblaslt_grouped_gemm.cu` | one hipBLASLt GEMM per group | `HIPBLASLT`, when pinned |
| `flydsl/mega/gfx1250/`, `flydsl/fused_collective_gemm/gfx1250/` | GEMMs fused with dispatch, activation or communication, bf16 and MXFP8 | operators of their own, not of `grouped_gemm` |

### GEMM: still to migrate

| Source | What |
|---|---|
| `csrc/kernels/gemm/ck/` | FP8 BLOCKWISE |
| `csrc/kernels/gemm/hipblaslt_gemm.cu` | MXFP4 (needs a `gemm_mxfp4` harness) |
| `primus_turbo/flydsl/gemm/` | FP8 tensorwise, MXFP8, MXFP4, MXFP6, a6w4 (gfx950) |
| `csrc/kernels/zero/gemm/gfx1250/` | the Zero GEMM (bf16) on gfx1250 |
| `csrc/kernels/gemm/hipblaslt_gemm.cu` on gfx1250 | bf16 / fp16 / fp32 and tensorwise FP8: the hipBLASLt Cells claim gfx950 only |
| every migrated low-precision Cell | E5M2 and mixed operands, fp16 output: production instantiates them, the Cells take E4M3 and bf16 only |

Then the low-precision dispatcher offers its Cells the same way as the bf16 one.

## Documentation layers

| Layer | Document | Says | Changes with |
|---|---|---|---|
| Public operator | `docs/operators/<operator>.md` | how to call it, how to choose what runs | the public API or its backends |
| All kernels | `primus_turbo/kernels/README.md` | routing, names, rules | a new operator, a rule |
| One operator's kernels | `primus_turbo/kernels/<operator>/README.md` | scope, how to find Cells, contract, how to validate | its harnesses |
| One Cell | its `manifest.yaml` | everything about that kernel | that Cell |

Links go from the public operator down to the kernels, and a kernel README has one link back for
readers who came to the wrong place. Adding a Cell edits the last row only.

## Harnesses are next to their operator

`kernels/<operator>/_harness/` holds the contracts of that operator's Cells. The leading underscore can
never be an architecture, and the checker allows only Python modules in it. Harnesses are found by
operator and name, so two operators never share a file or a name; what all of them need, the records,
is a tool (`kernels/_records.py`). `ops` therefore means one thing in this package: the public
`primus_turbo.pytorch.ops`.

`kernels/<operator>/` has no `__init__.py`, so `find_packages` does not see a harness: it is shipped by
the `kernels/*/_harness/*.py` line of `KERNEL_CELL_PACKAGE_DATA`, and a test holds that list to the files
on disk. **What a harness holds:** the call and its native binding; shape fields, layouts and precisions; the
compatibility check; an independent reference, bounds and verdict; the timing protocol. **What it does
not:** kernel algorithm (tiles, main loops, pipelines, schedules), a particular Cell, a choice between
Cells. It may read manifests and call a Cell's `supports` through `primus_turbo.kernels`.

**Its hash** covers the module a Cell names and every module beside it that it imports, however the
import is spelled. `check` allows a harness only these imports: modules beside it, the standard library,
torch, and the names `primus_turbo.kernels` offers. Imports by other means are errors, so a dependency
is either in the hash or reported. `_harness/__init__.py` is not in the hash and holds a docstring only.
Whether a harness contains algorithm or selection is for the reviewer.

Moving or editing a harness changes its hash, which makes the evidence of every Cell it judges
stale: they are recorded again in the same PR.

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
| Correctness and timing | a shared operator harness judges every Cell | the same for the GEMM (`kernels/gemm/_harness/`), called by the Cell's own `tests` and `benchmarks` |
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
| Build, load, bench, records, source hashes, `find_best` | implemented | implemented, except `find_best` |

## Known limitations

- No shared validation or benchmark runner: a Cell is exercised by its own tests and benchmark.
- A native Cell is built on first use into a cache in the user's home directory, unless the
  package was installed with `PRIMUS_TURBO_BUILD_KERNEL_CELLS=1`, which ships the builds. That
  switch is off by default. A Cell that needs a submodule's headers (`gemm/gfx950/bf16_nt_hipkittens`)
  cannot build from an installed package and is only usable there when shipped.
- CI does not run Cell-local tests (they need a GPU of the Cell's architecture). The contract's own
  tests, `tests/pytorch/core/test_kernel_cell.py`, run in the lint job through pre-commit and with
  the existing GPU suite.
- The dependency check is static and shallow by design: imports built from strings at run time,
  include paths, macros and link lines are not resolved.
- That a kernel ID's contract never changes, and that a Cell's tests keep an independent
  reference, are review rules, not tool checks.
- Only GEMM and grouped GEMM have harnesses. Cells of another operator are only known to be comparable as far as
  their shape fields: `contract` is free text, and each such Cell is judged by its own tests and
  benchmark.
- Where production still runs the code a Cell was copied from, a change to one does not reach the other.
- Evidence covers the recorded shapes on the machine that recorded them. The driver and the versions
  of triton and flydsl are in each record's `environment` but do not make it stale.
- A record's source hash covers the Cell's own files and the components it uses, not its
  `legacy_deps`: a change there is not visible in the hash, and the record's commit is what
  identifies that code.
- In the existing tree, `primus_turbo.common.triton.tuning.origami` and `triton_knobs_helper` can only be
  imported after `primus_turbo.pytorch` (an import cycle). The pilot does not depend on them: tile
  selection and compiler knobs are algorithm, so it carries its own copies.
- `legacy_deps` is checked for implementation imports of Python modules. Native includes of the
  existing trees are not covered.
- `build/lib*` must be deleted before a wheel is built from a tree that was built before: setuptools
  never removes files from it, so a Cell renamed or deleted since would be shipped as well.
- PyYAML is needed to read manifests. It is a development requirement (`requirements.txt`), not an
  install requirement of the package; importing `primus_turbo.kernels` does not need it.

## Direction for the next phases

These are intentions recorded so that Cells written now do not paint them out. Each item says how far it is.

- **Operator harnesses (phase 2, started).** The GEMM and the grouped GEMM have them for PyTorch entries, the
  GEMM's with the C signature of a native entry. Still to come: other operators as their first Cells arrive, JAX and
  framework-independent entries. The manifest keys `contract`, `tests` and `benchmarks` narrow as
  harnesses take over what they define.
- **Evidence (phase 2, done for selection).** Still to come: the checks that need the base revision
  (a kernel ID's contract does not change, records are only appended).
- **Packaging (done).** The operator and architecture levels stay without `__init__.py`; the
  files of the Cells are package data (`KERNEL_CELL_PACKAGE_DATA` in `setup.py`), rather than
  package files that would become central lists. Native builds are shipped on request.
- **CI for Cell-local tests.** A GPU job that runs the tests of the Cells a PR touches, on the
  architectures they claim. Until then they are run by hand, also for the Cell in production.
- **Dispatch (phase 4, started).** Still to come: the other GEMM precisions and operators,
  accumulation into `out` as a harness contract, a persisted tune result or a selection from
  recorded results (auto-tune pays for every candidate at the first call of a shape), and turning
  Cells on by default.
