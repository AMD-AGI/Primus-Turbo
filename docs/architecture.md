# Architecture

The unit of kernel work is the **Kernel Cell**. Two operator families are built from it on this
branch, dense GEMM and grouped GEMM. This page answers three questions in order: where code lives, how it is
built, and how it is used. The rest explains the Cell, its tests and its benchmarks.

## 1. Layout

```text
primus_turbo/
  pytorch/                          the PyTorch front end
    ops/<operator>/                 one folder per operator (Ops): gemm, grouped_gemm, quantization
      bf16.py, fp8.py               the public operators (turbo.ops.gemm ...) and their autograd
      contracts/<contract>.py       what a Cell of one signature implements: its words (literals) and the harness
                                    that judges it (reference, bounds, required shapes, timing)
      dispatch/api.py               which kernel runs a call: the entries the files above call; dispatch/_<family>.py
                                    its dispatchers, which word a call in its contract from its metadata
      dispatch/policies/<arch>.py   what runs a call when nobody asks: data, one file per architecture
    ops/quantization/dispatch/      which kernel quantizes a tensor (components, no Cells, so no contracts)
    modules/                        the layers
    core/                           the backend settings, quantization configs, gradient ownership
    core/dispatch/                  what the operators share of the choice of a kernel; imports no operator
      _select.py, _cells.py         how a kernel is chosen, tuned and reported, for every operator
      _request.py                   a call as the dispatch reads it: request metadata, Call
      _backend.py                   KernelBackend: what the dispatch chooses, times, records and runs
      _tune_store.py                auto-tune's winners on disk
    bindings/                       C++: registers the torch operators, converts their tensors
  jax/                              the JAX front end; it calls its kernels itself, not through the dispatch
    lax/  primitive/  core/         public functions and JAX primitives
    bindings/                       C++: the FFI handlers
  kernels/                          Kernel Cells and the tools that read them; imports nothing of the dispatch, and
                                    reads a contract by its name
    <operator>/<arch>/<cell>/       one kernel: manifest.yaml, src/, tests/, benchmark/, results.jsonl
    <operator>/_common/<path>/      source that implements this operator and several of its kernels are built from
  common/<technology>/<component>/  source of no one operator that several kernels are built from (hip, flydsl, triton)
  capabilities.py                   what an installation has, for other repositories to ask
tests/                              the public operators and the tooling
benchmark/                          the GEMMs of whole models through the public operators
tools/  setup.py  MANIFEST.in       build and packaging
3rdparty/                           Composable Kernel (submodule)
docs/  agent/skills/                documentation; skills for coding agents
```

Every source file has one owner, and it is changed in its owner's directory:

| Code | Owner |
|---|---|
| a kernel, its launcher, its template instances, its private headers | the Cell: `kernels/<operator>/<arch>/<cell>/src/` |
| source that several production kernels are built from | a [component](../primus_turbo/common/README.md): `kernels/<operator>/_common/<path>/` when it implements that operator, `common/<technology>/<component>/` when it is of no operator |
| registering an operator with a framework and converting its tensors | the front end: `pytorch/bindings/`, `jax/bindings/` |
| the choice of a kernel for a call: default backend, limits, auto-tune, fallback | the operator's dispatch: `pytorch/ops/<operator>/dispatch/`, with its defaults as data in `dispatch/policies/<arch>.py` (the dense and the grouped GEMM); what every operator shares of it is `pytorch/core/dispatch/` |
| what a Cell of one signature implements, and how it is judged | the operator: `pytorch/ops/<operator>/contracts/<contract>.py` |
| the public API, autograd, what a gradient is written to | the front end: the other files of `pytorch/ops/<operator>/`, `pytorch/modules`, `jax/lax` |

There is no separate native source tree. C++ and HIP files sit beside the Python of their owner,
and the build finds them there.

## 2. Build

```text
pip install --no-build-isolation .        (-e . for development; python setup.py build_ext --inplace)
   │
   ├─ libprimus_turbo_kernels.so      every compile unit that a component's component.yaml lists
   │                                  under `sources`
   ├─ primus_turbo/pytorch/_C*.so     primus_turbo/pytorch/bindings/**, linked against the library
   ├─ primus_turbo/jax/_C*.so         primus_turbo/jax/bindings/**   (PRIMUS_TURBO_FRAMEWORK=JAX)
   └─ <cell>/_built/<key>/            each native Cell of the target architectures, by the `build:`
                                      commands of its manifest
```

- **No source list in `setup.py`.** A component joins the build by naming its compile units in its
  `component.yaml` (`sources: [x.cu]`); everything else native in its directory is a header.
  `python -m primus_turbo.kernels check` refuses a unit that is declared twice, two headers of one
  name, and `sources` in a Cell's manifest: a Cell is compiled by its own `build:` alone, so no code
  of a Cell is compiled into the package. A new native kernel therefore changes no build file.
- **Includes.** A component's headers are included by file name (every component directory is an
  include directory). No binding includes a header of a Cell.
- **Architectures.** `GPU_ARCHS="gfx942;gfx950"` chooses the targets (default: the GPUs of the
  machine). A native Cell under `<arch>/` is built, and a unit named `*_<arch>.cu` compiled, only
  when that architecture is a target.
- **Options.** `PRIMUS_TURBO_BUILD_CK=0` leaves out the components that name `option: ck`.
- **A native Cell builds itself, at install.** It says how it is compiled, with its own flags
  (`build:` in its manifest: commands, or `bash src/build.sh`), and the install runs that for each
  native Cell of the target architectures, in parallel. A Cell that does not compile fails the
  install. Nothing compiles a Cell later: a Cell without a build of its current source is not loaded.
  After an edit in a checkout, `python -m primus_turbo.kernels build KERNEL_ID` rebuilds it alone.
- **Python kernels** (Triton, FlyDSL) are not built: they compile on their first call.
- **Packages.** The sdist carries every native source under `primus_turbo/`; a wheel carries the
  three libraries, the builds of the native Cells, the Python, and the manifests, tests and
  benchmarks of the Cells.

All variables: [Environment variables](./env.md). Every install method: [Install](./install.md).

## 3. Use

**Call an operator.** This is the public interface, and the only one a model needs:

```python
import torch
import primus_turbo.pytorch as turbo

y = turbo.ops.gemm(a, w, trans_b=True)               # a [M, K] @ w [N, K].T
y = turbo.ops.grouped_gemm(a, w, group_lens, trans_b=True)
```

Operands, precisions and gradients of each operator: [Dense GEMM](./operators/gemm.md),
[Grouped GEMM](./operators/grouped_gemm.md).

**Choose the kernel.** By default each operator runs its default backend. A process, or a block of
code, can pin a backend or let each shape find its fastest kernel:

```bash
PRIMUS_TURBO_GEMM_BACKEND=BF16:TRITON,FP8:CK    # pin per precision
PRIMUS_TURBO_AUTO_TUNE=1                         # time the candidates of each shape once
PRIMUS_TURBO_DISPATCH_REPORT=report.json         # which kernel ran each shape
```

**Call one kernel.** A Cell is callable by its ID, without the dispatch, for measurements and for
code that has already chosen:

```python
from primus_turbo import kernels

gemm_nt = kernels.entry("gemm/gfx950/bf16_persistent_triton", "NT")   # its run, the layout bound
gemm_nt(a, w, out)                                    # the contract is in the Cell's manifest
gemm_nt(a, w, out_fp32, write="add")                  # a form the manifest lists in takes
```

**Work on a kernel.** `python -m primus_turbo.kernels` is the tool: `list`, `check`,
`explain`, `run`, `test`, `bench`, `evidence`. The table is under
[Working on a kernel](#working-on-a-kernel).

## One call, end to end

`turbo.ops.grouped_gemm(a, w, group_lens, trans_b=True)` with bf16 operands on gfx950, with no setting:

| Step | Where |
|---|---|
| public operator, autograd | `primus_turbo/pytorch/ops/grouped_gemm/bf16.py` |
| the operator's entry, and its default backend | `grouped_gemm` and `_default` in `primus_turbo/pytorch/ops/grouped_gemm/dispatch/api.py` |
| the call in the words of its contract (`pytorch/ops/grouped_gemm/contracts/grouped_gemm.py`) | `GROUPED_M` in `primus_turbo/pytorch/ops/grouped_gemm/dispatch/_cells.py` |
| the Cell the FlyDSL backend runs by default | `primus_turbo/pytorch/ops/grouped_gemm/dispatch/policies/gfx950.py`, data only |
| the Cell it runs | `grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl`, entry `src/entry.py:run` |
| the kernel and the shapes it takes | the Cell's `src/kernel.py` and `src/supports.py` |
| its tests | the Cell's `tests/test_correctness.py`: `python -m primus_turbo.kernels test grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl` |
| its benchmark | the Cell's `benchmark/bench.py`: `python -m primus_turbo.kernels bench grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl` |

The backward goes the same way: the gradient of `a` to `bf16_nn_grouped_m_flydsl`, the gradient of
`w` to `bf16_tn_variable_k_flydsl`. A shape the Cell does not take falls back to a library backend,
and `PRIMUS_TURBO_DISPATCH_REPORT` says so. The dense GEMM is followed the same way, with auto-tune and pinned
Cells, in [`pytorch/ops/gemm/README.md`](../primus_turbo/pytorch/ops/gemm/README.md).

**How Cells are chosen is written once**, in
[`pytorch/core/dispatch/_cells.py`](../primus_turbo/pytorch/core/dispatch/_cells.py): which Cells compete, a pin by
kernel ID, the reason for a refusal, the winners on disk. An operator adds a `Cells` that says how one of its calls
reads in the words of its contract, and names no Cell there. The dense GEMM (bf16, fp16, fp32, FP8, MXFP8) and the
grouped GEMM (bf16, fp16, MXFP8) are on it: a new Cell of theirs joins auto-tune by its directory alone. Their calls go
one way, `CellDispatcher.dispatch`, which without auto-tune checks a call against the contracts once per kind, and hands
a tensor of the caller's (`out`) to one kernel once: a failure after that is raised, not run again elsewhere. The other
operators still name their Cells in `dispatch*.py`.

The two sides of that call are files of one folder, `pytorch/ops/grouped_gemm/`. They divide the work, and neither
knows the other's part:

- **The front end** (`bf16.py`, `fp8.py`) knows the training step: which gradients are computed and what they need
  saved, whether the gradient of `w` is returned or added to `w.main_grad`, and whether that addition may replace what
  is there because it is the first of the step. It passes operands, the tensor to write and `may_store`. It names no
  architecture and no Cell.
- **The dispatch** (`dispatch/`) knows the kernels: the default on this device, what each takes, the pin of the user,
  auto-tune, the fallback, and that a single group is a dense GEMM. It stores only under a pinned choice, which
  cannot change between two steps, and answers what it did, for example that it stored into the tensor instead of
  adding, and the front end records that. It imports none of the front-end files: of `primus_turbo.pytorch` only
  `core/dispatch` and the `dispatch/` and `contracts/` of operators
  (`python -m primus_turbo.kernels check` refuses anything else).

So a new variable-K Cell changes `kernels/grouped_gemm/` only, and a new rule for merging or owning `main_grad` changes
the front-end files only. MXFP8 operands are quantized before the call, pre-quantized weights in the public API
included, so the front end asks the operator first which format its kernels read (`mxfp8_operand_format` of
`pytorch/ops/gemm/dispatch/api.py` and `pytorch/ops/grouped_gemm/dispatch/_fp8.py`, from the manifest of the Cell that
runs the call) and quantizes into it; the recipes of `block16` are `mx1250_recipes` in `pytorch/ops/utils.py`.
`mx_wgrad_accum_supported`, which frameworks ask before they let the weight gradient be added into `main_grad`, is
answered the same way (`adds_mx_into`), on every GPU. The quantizers follow the same split:
`pytorch/ops/quantization/dispatch/api.py` chooses among the kernels in `common/*/quantization`, which are components
and not Cells.

The JAX grouped GEMM (`jax/lax/grouped_gemm_flydsl.py`) is not migrated to this split: it launches the gfx950
grouped GEMM Cells itself, through their `src/kernel.py` and `src/entry.py`, instead of asking the operator.

The entry a backend calls is the entry its Cell's tests check and its benchmark times: there is no
second implementation behind the public operator. A backend never passes a call it accepted to
another kernel; what a kernel cannot take, it refuses.

## A Kernel Cell

```text
kernels/<operator>/<arch>/<cell>/
  manifest.yaml     # the registration: operator, arch, backend, precision, layout, shapes, contract, entry, owner
  src/              # all of the implementation; entry.py checks the operands and launches
  tests/            # the Cell's own tests: its reference, its tolerances, what it claims
  benchmark/bench.py   # data only: shapes and baselines; kernels/_bench.py runs it
  results.jsonl     # appended by --record, never edited; each line names commit, shape, command
```

The manifest is the only registration. `python -m primus_turbo.kernels list` reads the manifests,
`check` holds every Cell to the [rules](../primus_turbo/kernels/README.md), and nothing else in the
repository names a Cell except the backend that runs it in production. There is no list per
architecture either: `kernels list --arch gfx1250` is the answer to "where is the gfx1250 code", and
`primus_turbo.capabilities`, which other repositories ask whether a feature is there, looks for active
Cells of the contracts that the feature needs.

A **contract** is one call signature, shared by all Cells of that signature, whoever wrote them: its words (shape
fields, operands, layouts, precisions, forms) and its harness (reference, tolerances, timing protocol), in one module of
the operator's, `pytorch/ops/<operator>/contracts/<contract>.py`, which the field `harness` of a manifest names. Grouped
GEMM keeps grouped-M (forward, gradient of `a`) and variable-K (gradient of `b`) as separate contracts.

What a caller may ask of one product beside the shape is a **form** of the call: add to `out` or replace it, an
fp32 `out`, a transposed one, a limit on the CUs, the order in which MXFP8 operands are stored (`operand_format`).
The contract lists the forms with the default first (`TAKES`), a Cell has one entry for all of them and says in its
manifest which it runs (`takes`), and each has its own correctness records. So no caller knows a Cell's argument
names, and a form a Cell does not name is not chosen.

**Configuration belongs to the Cell.** A Cell with tuned shapes keeps the table and the rule that
resolves a shape to a row in `src/config.py` and names its `explain` function in the manifest. One
implementation serves many workloads; `explain` answers which row a shape takes and where the next
row begins, without a GPU.

## Working on a kernel

| Step | Command | GPU |
|---|---|:-:|
| find a similar Cell | `python -m primus_turbo.kernels list --operator OPERATOR [--arch ARCH]` | no |
| static contract | `python -m primus_turbo.kernels check` (also pre-commit and CI) | no |
| which configuration | `python -m primus_turbo.kernels explain KERNEL_ID FIELD=VALUE ...` | no |
| one shape | `python -m primus_turbo.kernels run KERNEL_ID FIELD=VALUE ... [--bench]` | yes |
| the Cell's tests | `python -m primus_turbo.kernels test KERNEL_ID [-- pytest args]` | yes |
| the Cell's benchmark | `python -m primus_turbo.kernels bench KERNEL_ID [--record]` | yes, alone |
| what is on record | `python -m primus_turbo.kernels evidence [KERNEL_ID]` | no |
| rebuild a native Cell after an edit | `python -m primus_turbo.kernels build [KERNEL_ID]` | no |

Skills for coding agents walk through each kind of change:
[kernel-develop](../agent/skills/kernel-develop/SKILL.md),
[kernel-review](../agent/skills/kernel-review/SKILL.md),
[kernel-optimize](../agent/skills/kernel-optimize/SKILL.md).

## Tests

| Layer | Where | Run |
|---|---|---|
| tooling and contracts, no GPU | `tests/pytorch/core/test_kernel_cell.py` and `test_capabilities.py` | `pytest --noconftest tests/pytorch/core/test_kernel_cell.py tests/pytorch/core/test_capabilities.py` |
| one Cell | the Cell's own `tests/` | `python -m primus_turbo.kernels test KERNEL_ID` |
| public operators: forward, gradients, accumulation, dispatch | `tests/pytorch/ops`, `tests/pytorch/modules`, `tests/jax` | `pytest tests/pytorch -n 8`; `HIP_VISIBLE_DEVICES=2,3 pytest tests/pytorch -n 2` on some GPUs only |

A Cell's test skips itself on a GPU of another architecture. In `tests/`, a test runs on gfx1250
only when it opts in: it is under a `gfx1250/` directory or carries `pytest.mark.gfx1250`.

## Benchmarks

| Question | Tool | Compared with |
|---|---|---|
| is this kernel faster than what it replaces, per shape | the Cell's `benchmark/bench.py`, by `kernels bench` | the Cell's baselines, in one interleaved run |
| one shape, now | `kernels run KERNEL_ID ... --bench` | the same baselines |
| the GEMMs of whole models through the public operators | [`benchmark/`](../benchmark/README.md) | torch, and the other backends |

Times of different protocols are not compared; a harness names its protocol in every record.

## Library backends

Every kernel of Primus-Turbo's own is a Cell. hipBLASLt and Composable Kernel are libraries: their
calls are the components `common/hip/hipblaslt_matmul` (one matmul, which the dense and the grouped GEMM both
launch), `kernels/gemm/_common/ck` and `kernels/grouped_gemm/_common/ck` (CK's GEMM of each operator, in that
operator), which the front end binds as the HIPBLASLT and CK backends.

A library becomes a Cell like any other kernel: hipBLASLt's bf16 / fp16 / fp32 GEMM is the Cell
`gemm/generic/bf16_hipblaslt`, which calls the launcher the package builds at install and declares the library it
needs (`requires: [hipblaslt]`) and the component of the launcher (`common_deps: [hip/hipblaslt_matmul]`, so a
change of the launcher is one of the Cell); where the library is missing, the Cell cannot be loaded. So are hipBLASLt's FP8
GEMMs (`gemm/generic/fp8_tensorwise_hipblaslt`, `gemm/gfx950/mxfp8_hipblaslt`) and CK's
(`gemm/generic/fp8_{tensorwise,rowwise,blockwise}_ck`, `requires: [ck]`), and the grouped GEMM's of both libraries,
bf16 / fp16 and FP8 scaled per tensor or per row (`grouped_gemm/generic/*_ck`, `*_hipblaslt`). Where a library
computes a contract right is its Cell's manifest: the architectures it lists and its `supports` function.

## Why it is built this way

- **One directory per kernel.** A change is reviewed, measured and reverted without reading another
  kernel. The cost is duplicated algorithm code, which is accepted; only what several production
  kernels are compiled from is a [component](../primus_turbo/common/README.md).
- **The manifest is the registration.** Finding the kernels of an operator, an architecture or a
  team is one command, and adding a kernel cannot conflict with another PR.
- **One contract per signature.** Nobody defines alone what correct means or how time is measured,
  and a bug found in one Cell becomes a case every Cell of that signature runs.
- **Benchmarks are data.** Shapes and baselines are the author's decision; the loop, the checks and
  the record format are not, so results of different Cells read the same.
- **Records are the Cell's own data.** A record names the commit it was made at; to see the code it
  measured, check that commit out. The dispatch does not read them: auto-tune times the Cells that take a
  call on the machine that runs it.
- **The GPU is the caller's.** The benchmark and auto-tune time on the GPU they are given. Allocating GPUs,
  keeping two measurements off one GPU and judging whether it was idle belong to whoever runs them (a
  scheduler, CI, a lock of the machine), not to Turbo.
