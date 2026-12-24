# Architecture

Primus-Turbo is organised around two operator families, dense GEMM and grouped GEMM, and around one
unit of kernel work, the **Kernel Cell**. This page says where each kind of code lives, how a call
reaches a kernel, and how a kernel is developed, tested and benchmarked.

## The path of a call

```text
turbo.ops.gemm / grouped_gemm (+ _fp8, _fp6, _fp4)      primus_turbo/pytorch/ops/        public API, autograd
        │                                                primus_turbo/jax/lax/            (grouped GEMM)
        ▼
backend dispatch                                         primus_turbo/pytorch/kernels/<operator>/*_impl.py
  a pin in code > PRIMUS_TURBO_*_BACKEND > auto-tune     primus_turbo/pytorch/core/backend.py
  > the operator's default
        ▼
a kernel                                                 primus_turbo/kernels/<operator>/<arch>/<cell>/src/
        ▼
device primitives, library launchers                     primus_turbo/common/<technology>/<component>/
```

The entry a backend calls is the entry its Cell's tests check and its benchmark times: there is no
second implementation behind the public operator. A backend never passes a call it accepted to
another kernel; what a kernel cannot take, it refuses.

## Where things live

| Directory | Holds | Changes when |
|---|---|---|
| `primus_turbo/pytorch/ops`, `modules` | public operators and layers, autograd | the public API changes |
| `primus_turbo/pytorch/kernels` | backends and their `can_handle`, dispatch per operator | a kernel enters or leaves production |
| `primus_turbo/pytorch/core` | backend registry and auto-tune, quantization configs | rarely |
| `primus_turbo/jax` | JAX bindings of grouped GEMM and quantization | the JAX API changes |
| `primus_turbo/kernels/<operator>/_harness` | what correct means and how time is measured, per call signature | a new signature appears |
| `primus_turbo/kernels/<operator>/<arch>/<cell>` | one kernel: source, manifest, tests, benchmark, records | that kernel changes |
| `primus_turbo/common/<technology>/<component>` | what several Cells are built from | a PR of its own, see [components](../primus_turbo/common/README.md) |
| `csrc` | the native extension: framework bindings, launchers of CK and hipBLASLt, quantization, reduce, shuffle, transpose | a binding or primitive changes |
| `primus_turbo/arch` | what each architecture has, for `primus_turbo.capabilities` | a feature other repositories ask for |
| `tools`, `setup.py` | build, packaging, checks | rarely |

## A Kernel Cell

```text
kernels/<operator>/<arch>/<cell>/
  manifest.yaml     # the registration: operator, arch, backend, precision, layout, shapes, contract, entry, owner
  src/              # all of the implementation; entry.py checks the operands and launches
  tests/            # checks against the harness reference, plus what only this kernel can get wrong
  benchmark/bench.py   # data only: shapes and baselines; kernels/_bench.py runs it
  results.jsonl     # appended by --record, never edited; each line names source hash, shape, command
```

The manifest is the only registration. `python -m primus_turbo.kernels list` reads the manifests,
`check` holds every Cell to the [rules](../primus_turbo/kernels/README.md), and nothing else in the
repository names a Cell except the backend that runs it in production.

A **harness** is one call signature with its reference, tolerances and timing protocol, shared by
all Cells of that signature, whoever wrote them. Grouped GEMM keeps grouped-M (forward, gradient
of `a`) and variable-K (gradient of `b`) as separate contracts, and separate ones again where the
operands are stored differently (blocked MXFP8 on gfx1250). Accumulating into `out` is a second
entry of a variable-K Cell, judged by `check_accumulate`.

**Configuration belongs to the Cell.** A Cell with tuned shapes keeps the table and the rule that
resolves a shape to a row in `src/config.py` and names its `explain` function in the manifest. One
implementation serves many workloads; `explain` answers which row a shape takes and where the next
row begins, without a GPU.

## Working on a kernel

| Step | Command | GPU |
|---|---|:-:|
| start a Cell | `python -m primus_turbo.kernels new OPERATOR/ARCH/CELL --harness H --backend B --owner TEAM` | no |
| static contract | `python -m primus_turbo.kernels check` (also pre-commit and CI) | no |
| which configuration | `python -m primus_turbo.kernels explain KERNEL_ID FIELD=VALUE ...` | no |
| one shape | `python -m primus_turbo.kernels run KERNEL_ID FIELD=VALUE ... [--bench]` | yes |
| the Cell's tests | `python -m primus_turbo.kernels test KERNEL_ID [-- pytest args]` | yes |
| the Cell's benchmark | `python -m primus_turbo.kernels bench KERNEL_ID [--record]` | yes, alone |
| what is on record | `python -m primus_turbo.kernels evidence [KERNEL_ID]` | no |
| native code | `python -m primus_turbo.kernels build [KERNEL_ID]` | no |

Skills for coding agents walk through each kind of change:
[kernel-develop](../agent/skills/kernel-develop/SKILL.md),
[kernel-review](../agent/skills/kernel-review/SKILL.md),
[kernel-optimize](../agent/skills/kernel-optimize/SKILL.md).

## Tests

| Layer | Where | Run |
|---|---|---|
| tooling and contracts, no GPU | `tests/pytorch/core/test_kernel_cell.py` and `test_arch.py` | `pytest --noconftest tests/pytorch/core/test_kernel_cell.py` |
| one Cell against its harness | the Cell's `tests/` | `python -m primus_turbo.kernels test KERNEL_ID` |
| public operators: forward, gradients, accumulation, dispatch | `tests/pytorch/ops`, `tests/pytorch/modules`, `tests/jax` | `pytest tests/pytorch -n 8` |

A Cell's test skips itself on a GPU of another architecture. In `tests/`, a test runs on gfx1250
only when it opts in: it is under a `gfx1250/` directory or carries `pytest.mark.gfx1250`.

## Benchmarks

| Question | Tool | Compared with |
|---|---|---|
| is this kernel faster than what it replaces, per shape | the Cell's `benchmark/bench.py`, by `kernels bench` | the Cell's baselines, in one interleaved run |
| one shape, now | `kernels run KERNEL_ID ... --bench` | the same baselines |
| the GEMMs of whole models through the public operators | [`benchmark/`](../benchmark/README.md) | torch, and the other backends |

Times of different protocols are not compared; a harness names its protocol in every record.

## Kernels that are not Cells yet

Every kernel in production is meant to be a Cell. These still live where they were written; they
are changed in place, and a new kernel is never added beside them:

| Where | What |
|---|---|
| `primus_turbo/flydsl/gemm` | gfx950 FlyDSL dense GEMM: FP8 tensorwise, MXFP8, MXFP4, MXFP6 |
| `primus_turbo/flydsl/grouped_gemm` | gfx950 FlyDSL grouped GEMM: FP8 tensorwise, MXFP4 |
| `primus_turbo/triton/grouped_gemm` | Triton grouped GEMM, every precision, all architectures |
| `csrc/kernels/gemm`, `csrc/kernels/grouped_gemm` | the launchers of CK and hipBLASLt; gfx942 and gfx1250 have no Cell around them |

Cells that still import from these trees declare it in `legacy_deps`. Moving one of them is a PR of
its own: `new`, the source under `src/`, the backend pointed at the Cell's entry, the old file
deleted, and records made on the GPU before it merges.

## Why it is built this way

- **One directory per kernel.** A change is reviewed, measured and reverted without reading another
  kernel. The cost is duplicated algorithm code, which is accepted; only what several production
  kernels are compiled from is a [component](../primus_turbo/common/README.md).
- **The manifest is the registration.** Finding the kernels of an operator, an architecture or a
  team is one command, and adding a kernel cannot conflict with another PR.
- **One harness per signature.** Nobody defines alone what correct means or how time is measured,
  and a bug found in one Cell becomes a case every Cell of that signature runs.
- **Benchmarks are data.** Shapes and baselines are the author's decision; the loop, the checks and
  the record format are not, so results of different Cells read the same.
- **Evidence is tied to source.** A record counts only for the hash of the source, components and
  harness it was made with; after a change `evidence` shows what has to be measured again.
