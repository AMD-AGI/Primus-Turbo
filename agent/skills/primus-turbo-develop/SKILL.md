---
name: primus-turbo-develop
description: Develop, debug and validate the Primus-Turbo operators (dense GEMM, grouped GEMM and their quantizers) on AMD GPUs. Covers the build, the layers a call passes through (ops, backend dispatch, Kernel Cells, components, framework bindings), the backend system, and how to verify accuracy and performance through the public operators. Use it for build problems, for a change to a public operator or to dispatch, and as the map before kernel work.
---

# Primus-Turbo Development Guide

Primus-Turbo provides dense GEMM and grouped GEMM for training on AMD GPUs (gfx942, gfx950, gfx1250).
This skill is the map: the build, the layers, and where each kind of task starts.

## Pick Your Task

| Goal | Start here |
|------|-----------|
| Write, change or migrate a kernel (a Kernel Cell) | [`../kernel-develop/SKILL.md`](../kernel-develop/SKILL.md) |
| Review a kernel PR | [`../kernel-review/SKILL.md`](../kernel-review/SKILL.md) |
| Change a public operator, its autograd, or which kernel a backend runs | [develop-feature/SKILL.md](develop-feature/SKILL.md) |
| Verify numerical correctness through the public operators | [verify-accuracy/SKILL.md](verify-accuracy/SKILL.md) |
| Measure latency / throughput of model shapes | [verify-performance/SKILL.md](verify-performance/SKILL.md) |
| Drive an autonomous kernel-optimization campaign | [optimize-handoff/SKILL.md](optimize-handoff/SKILL.md) → `kernel-optimize/SKILL.md` |
| Profile a hot kernel with runtime evidence | [run_profile/tool-rocprof/SKILL.md](run_profile/tool-rocprof/SKILL.md) |

## Build & Iterate

### Install

```bash
# Always install pinned deps first (Triton / PyTorch versions are critical).
pip install -r requirements.txt

# Editable install (recommended for development).
GPU_ARCHS=gfx942 pip install --no-build-isolation -e . -v
```

- `GPU_ARCHS`: `gfx942` (MI300X/MI325X), `gfx950` (MI350X/MI355X), `native` (auto-detect), or `"gfx942;gfx950"`.
- `--no-build-isolation` is required so the build sees already-installed `torch` / `triton`.
- `pip install .` copies into site-packages (source edits have no effect); `pip install -e .` is editable.
- The build also auto-installs pinned `amd-aiter` and `origami` (see `setup.py`).

### What needs a rebuild

| You changed | Rebuild needed? |
|-------------|-----------------|
| Python / Triton (`primus_turbo/**.py`) | No (editable install picks it up immediately) |
| C++ / HIP (any `.cu`, `.cpp`, `.h`, `.cuh` under `primus_turbo/`), a `sources` list in a `component.yaml`, or an op schema in `bindings_pytorch.cpp` | Yes: re-run the editable install command (a native Cell alone: `python -m primus_turbo.kernels build <kernel-id>`) |

Arch-specialized sources are filtered by path: a native Cell under an `<arch>/` directory is built (`setup.py: build_kernel_cells`), and a unit named `*_gfx942.{cu,hip}` / `*_gfx950.{cu,hip}` compiled (`setup.py: filter_files_by_arch`), only when that arch is in `GPU_ARCHS`. `python -m primus_turbo.kernels check` (pre-commit) reports a name that spells an architecture any other way. No list of an architecture's kernels exists: `python -m primus_turbo.kernels list --arch gfx1250` reads the manifests.

### Build artifacts (3 layers, kernel lib decoupled from frontends)

| Artifact | Source | Notes |
|----------|--------|-------|
| `libprimus_turbo_kernels.so` | the `sources` of every component (`component.yaml`) | The CK and hipBLASLt launchers and the other HIP components, frontend-agnostic; no source list in `setup.py` |
| `primus_turbo.pytorch._C` | `primus_turbo/pytorch/bindings/` | PyTorch bindings, links the `.so` above |
| `primus_turbo.jax._C` | `primus_turbo/jax/bindings/` | JAX bindings (`PRIMUS_TURBO_FRAMEWORK=JAX`) |

### Key environment variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `GPU_ARCHS` | Target arch(s) | auto-detect |
| `ROCM_HOME` | ROCm path | `/opt/rocm` |
| `MAX_JOBS` | Parallel compile jobs | `64` |
| `PRIMUS_TURBO_FRAMEWORK` | `PYTORCH` / `JAX` (`;`-separated) | `PYTORCH` |
| `PRIMUS_TURBO_LOG_LEVEL` | Logger level | `WARNING` |

Verify a working editable install with `pip show primus_turbo` (look for the `Editable project location` field) or `python -c "import primus_turbo; print(primus_turbo.__file__)"` (it should point into this source tree, not site-packages); reinstall in editable mode if not.

## Architecture

The full picture, with the reason for each choice, is [`docs/architecture.md`](../../../docs/architecture.md).

```text
primus_turbo/pytorch/ops/<op>/            one folder per operator: the public operators and their autograd, and
primus_turbo/pytorch/ops/<op>/dispatch    which kernel runs a call: api.py, a dispatcher per family, policies/<arch>.py
primus_turbo/pytorch/ops/<op>/contracts   what a Cell of one signature implements: its words, reference, tolerances, timing
primus_turbo/pytorch/core/dispatch        what the operators share of the choice: selection, auto-tune, the report
primus_turbo/pytorch/modules              layers
primus_turbo/pytorch/core                 backend settings, quantization configs, gradient ownership
primus_turbo/jax                          JAX bindings of grouped GEMM and quantization
primus_turbo/kernels/<op>/<arch>/<cell>   Kernel Cells: one kernel each, with tests, benchmark, records
primus_turbo/kernels/<op>/_common/<path>  what implements that operator and several of its Cells are built from
primus_turbo/common/<tech>/<component>    what several Cells are built from and is of no one operator
primus_turbo/pytorch/bindings, jax/bindings   C++: operator registration and tensor conversion
```

A call goes `ops` → dispatcher → backend → the entry of a Cell. The entry a backend runs is the one
the Cell's tests check; do not add a second implementation behind an operator.

### Code map

| Operator | `pytorch/ops` | Dispatch | Kernels | Tests | Benchmark |
|---|---|---|---|---|---|
| Dense GEMM | `gemm/bf16.py`, `gemm/fp8.py` | [`gemm/dispatch/`](../../../primus_turbo/pytorch/ops/gemm/README.md) | `kernels/gemm/` | `ops/test_gemm*.py` | `bench_gemm_turbo.py` |
| Grouped GEMM | `grouped_gemm/bf16.py`, `grouped_gemm/fp8.py` | `grouped_gemm/dispatch/` | `kernels/grouped_gemm/` | `ops/test_grouped_gemm*.py`, `tests/jax` | `bench_grouped_gemm_turbo.py` |
| Quantization | `quantization/fp8_fp4.py`, `quantization/fp6.py` | `quantization/dispatch/api.py` | `common/*/quantization` (`common/hip/quantization` is the native one) | `ops/test_quantization*.py` | — |

`python -m primus_turbo.kernels list` prints the Cells of this checkout.

## Backend system

Each operator registers several backends and picks one per call: a pin in code, then
`PRIMUS_TURBO_*_BACKEND`, then auto-tune, then the operator's default. A pin is strict.

| Backend | Kernels |
|---|---|
| `HIPBLASLT`, `CK` | library kernels, through launchers: `common/hip/hipblaslt_matmul`, `kernels/<op>/_common/ck` |
| `TRITON` | Triton kernels |
| `FLYDSL` | FlyDSL kernels |
| `TURBO` | HIP kernels of this repository |
| `HIPKITTENS` | a HipKittens kernel (gfx950, pinned) |

```python
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, dispatch_report
GlobalBackendManager.set_gemm_backend(BackendType.TRITON)   # pin
GlobalBackendManager.set_auto_tune(True)                    # or PRIMUS_TURBO_AUTO_TUNE=1
print(dispatch_report())                                    # what ran, and why
GlobalBackendManager.reset()
```

Which backend serves which operator, precision and GPU:
[Dense GEMM](../../../docs/operators/gemm.md#choosing-the-kernel),
[Grouped GEMM](../../../docs/operators/grouped_gemm.md#choosing-the-kernel). Every variable:
[`docs/env.md`](../../../docs/env.md).

## Test & Bench Quick Reference

```bash
python -m primus_turbo.kernels check                                     # Cell contracts, no GPU
python -m primus_turbo.kernels test <kernel id>                          # one Cell against its harness
pytest tests/pytorch/ -n 8                                               # public operators (one GPU per worker)
pytest tests/pytorch/ops/test_gemm_fp8.py -v -k "blockwise and TRITON"   # one operator and backend
pytest tests/pytorch/ -n 8 --deterministic-only                          # bitwise determinism

python -m primus_turbo.kernels bench <kernel id>                         # one Cell beside its baselines
python benchmark/ops/training/bench_gemm_turbo.py --dtype fp8 --granularity blockwise
python benchmark/ops/training/run_suite.py -d output/ -g gemm_fp8        # the suite
```

## Additional References

- `README.md`; `docs/install.md`: install, build, tests, packaging
- `docs/operators/gemm.md`, `docs/operators/grouped_gemm.md`: how to call the operators and choose a kernel
- `docs/supported_ops.md`: what runs on which GPU
- `benchmark/README.md`: the two kinds of benchmark
- `CONTRIBUTING.md`: naming, branches, commits
