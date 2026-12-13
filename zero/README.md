# Zero

Zero moves the communication of distributed training onto the SDMA copy engines of AMD GPUs, so that
compute units stay on compute. The GPU posts the copies itself: kernels write SDMA packets into
user-mode queues (created through the KFD thunk, `libhsakmt`) and ring the doorbells, and copies and
compute synchronize through flags in memory, with no host round trip and no compute-unit copy kernels.

Zero is a subproject of Primus-Turbo: its own source root (`zero/`), Python package (`primus_zero`),
extension (`primus_zero._C`) and build, usable without Primus-Turbo.

## Modules and support

| Module | What it provides | gfx1250 (MI455X) | gfx950 (MI355X) |
| --- | --- | --- | --- |
| `runtime` | SDMA queues and packets, system-scope sync, IPC symmetric memory (`SymmetricMemory`), extension loading | yes | yes |
| `ep` | ZeroEP: MoE expert-parallel dispatch, replay and combine through a shared pool of staging buffers (`ZeroEPPool`), overflow detection and growth | yes | yes |
| `collective` | the SDMA pusher and workspace the fused ops share; standalone all-gather, reduce-scatter, all-to-all (`zero_all_gather`, `zero_reduce_scatter`, `zero_all_to_all`) | yes | pusher only (the standalone collectives are gfx1250-only) |
| `gemm` | the Zero GEMM tile (HipKittens-based, HIP): `zero_gemm`; split-K weight gradient `zero_gemm_wgrad` | `zero_gemm` | `zero_gemm`, `zero_gemm_wgrad` |
| `collective_gemm` | fused collective GEMMs: `zero_ag_gemm`, `zero_gemm_rs`, `zero_a2a_gemm`, `zero_gemm_a2a`, the group variants (`zero_ag_gemm_group`, `zero_gemm_rs_group`) | yes | yes, plus the weight gradient in the op (`wgrad=`) |

Dependencies between modules (C++ includes and Python imports alike): `collective_gemm` -> `collective`,
`gemm`, `runtime`; `ep` -> `runtime`; `collective` -> `runtime`; `gemm` -> `runtime` and
`third_party/hipkittens`. See [docs/architecture.md](docs/architecture.md).

Not implemented: ZeroMoE (an MoE layer over ZeroEP and the Zero GEMM) is planned, not part of this tree;
see the architecture document for how it would plug in.

## Requirements

- A ROCm build of PyTorch (the build uses its headers, libraries and `BuildExtension`), ROCm with
  `hipcc` and the static `libhsakmt.a` (the ROCm SDK wheels ship it), `ninja`, `setuptools==69.5.1`.
- A gfx1250 or gfx950 GPU to run; ROCr's own SDMA use off: `HSA_ENABLE_SDMA=0`.

## Build and install

```bash
cd zero
pip install -e . --no-build-isolation          # editable install of primus_zero with primus_zero._C
# or build in place only (python/primus_zero/_C*.so), from any directory:
GPU_ARCHS=gfx1250 zero/build.sh
```

`GPU_ARCHS` selects the one architecture the extension is built for: gfx1250 if listed, else gfx950
(unset or `native`: this machine's GPU). [docs/build.md](docs/build.md) covers the build configuration,
incremental builds and the Primus-Turbo integration.

## Use

```python
import primus_zero.ep as ep                       # ZeroEPPool, zero_ep_dispatch, zero_ep_combine, ...
import primus_zero.collective_gemm as cg          # zero_ag_gemm, zero_gemm_rs, zero_a2a_gemm, zero_gemm_a2a
import primus_zero.collective as coll             # zero_all_gather, zero_reduce_scatter, zero_all_to_all
from primus_zero.gemm import zero_gemm
```

Environment: `PRIMUS_TURBO_ZERO_BANK_MB` (MiB of bank one segment of a standalone collective may use;
default 1 GiB), `HSA_ENABLE_SDMA` (ZeroEP warns unless it is `0`).

## Tests and benchmarks

Tests are under `tests/<module>/`, benchmarks under `benchmark/<module>/`; commands in the file headers
are given from the Primus-Turbo root (`zero/tests/...`), drop the `zero/` prefix from inside `zero/`.

```bash
HSA_ENABLE_SDMA=0 python -m pytest tests/             # each multi-GPU case launches torchrun itself
HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 tests/collective_gemm/test_zero_ag_group.py
```

`tests/collective_gemm/test_zero_{a2a_gemm_gfx1250,ag_group,rs_group,wgrad_ops}.py` have no pytest entry:
run them under torchrun (`rs_group` with weight gradients and `wgrad_ops` need gfx950).
`tests/runtime/test_zero_runtime.py` fails, rather than skips, when the extension does not load on a GPU
it is built for. `tests/runtime/sdma_smoke.cu` is a torch-free SDMA check built by hand (see its header).

The FlyDSL backend cases of `tests/collective_gemm/test_zero_collective_gemm_gfx1250.py` and the FlyDSL
and DeepEP columns of the benchmarks are Primus-Turbo integration cases; they run only when
Primus-Turbo is installed.

## Relation to Primus-Turbo

- Primus-Turbo's `setup.py` builds `primus_zero._C` from this directory's build configuration
  (`build_config.py`) and installs `primus_zero` with it; see [docs/build.md](docs/build.md).
- `primus_turbo.zero` re-exports `primus_zero` under its old names (`primus_turbo.zero.ep`,
  `.collective_gemm`, `.collectives`) and adds `ZeroEPTokenDispatcher`, the adapter of Turbo's MoE
  `TokenDispatcher` to ZeroEP.
- FlyDSL: Primus-Turbo's FlyDSL collective GEMMs
  (`primus_turbo.flydsl.fused_collective_gemm.gfx1250.zero_collective_gemm`, gfx1250) are a second GEMM
  backend over Zero's pusher and workspace; Zero itself has no FlyDSL dependency.

## Documents

- [docs/architecture.md](docs/architecture.md): modules, boundaries, technical debt.
- [docs/build.md](docs/build.md): build, install, Primus-Turbo integration, validation.
- [docs/refactor/](docs/refactor/): the subproject refactor (audit, report).
- `docs/ep-buffer`, `docs/ep-mori-vs-zeroep`, `docs/collectives`, `docs/collective-hip`: design notes,
  prompts and performance reports written before the refactor. They name files by their paths at the
  time (`zero/csrc/sdma/`, `primus_turbo/zero/*.py`, `zero/tests/test_*.py`, ...); the move map in
  [docs/refactor/report.md](docs/refactor/report.md) gives the current paths.
