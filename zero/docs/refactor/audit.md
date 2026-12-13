# Zero sub-project refactor: Phase 0 audit

Baseline: `origin/feat/zero` at `f8001021644d9dafb310231bfe76ba5bb4bd89a1` (branch
`refactor/zero-subproject` starts here). `feat/zero` itself is not modified.

## 1. Source tree at the baseline

| Area | Files |
| --- | --- |
| SDMA runtime | `zero/csrc/sdma/{arch.cuh, sdma_queue.cuh, sys_sync.cuh, gfx1250/{arch,packets}.cuh, gfx950/{arch,packets}.cuh}` |
| EP | `zero/csrc/ep/` (one translation unit `zero_ep.cu`, per-arch `tuning/queues/post/expand.cuh`) |
| Collective + GEMM API | `zero/csrc/collective/zero_collective.{h,cu}`, `zero_reduce_gfx1250.cu`, `zero_gemm_{gfx1250,gfx950}.cu`, `zero_gemm_launch.cuh` |
| GEMM device code | `zero/csrc/gemm/{operand,schedule,epilogue}.cuh`, `{hk,tile_config,mainloop,kernel}_{gfx1250,gfx950}.cuh`, `wgrad_gfx950.cuh` |
| HipKittens copy | `zero/csrc/hipkittens/{cdna4,cdna5}` |
| Bindings | `zero/csrc/pytorch/{bindings.cpp, zero_ep.{hpp,cpp}, zero_collective.{hpp,cpp}}` |
| Python | `primus_turbo/zero/{__init__,ep,collective_gemm,collectives,token_dispatcher}.py` |
| Build | root `setup.py` (`build_zero_extension`, `zero_link_args`, `PRIMUS_TURBO_ZERO_ONLY`), `zero/build.sh` (calls the root `setup.py`) |
| Tests / benches | `zero/tests/*.py`, `zero/benchmark/*.py`, `benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,zero_collectives}_gfx1250.py`, `zero/docs/ep-buffer/*.py` |

## 2. Dependency graph at the baseline (C++ includes)

```
ep/*                 -> sdma/{arch, sdma_queue}            (+ its own copy of the sys-scope helpers)
collective/*.cu      -> collective/zero_collective.h, sdma/{sdma_queue, sys_sync}
zero_gemm_launch.cuh -> collective/zero_collective.h, gemm/schedule.cuh
gemm/operand.cuh     -> collective/zero_collective.h (!), sdma/sys_sync
gemm/schedule.cuh    -> gemm/operand.cuh, sdma/sys_sync
gemm/epilogue.cuh    -> gemm/operand.cuh, sdma/arch (!), sdma/sys_sync
gemm/hk_*.cuh        -> hipkittens/<cdna>/includes.cuh
sdma/sdma_queue.cuh, collective/zero_gemm_launch.cuh, collective/zero_reduce_gfx1250.cu,
gemm/kernel_gfx1250.cuh, pytorch/*.cpp -> primus_turbo/macros.h  (Turbo's csrc/include)
```

Problems against the target rules:

- GEMM includes `collective/zero_collective.h` (it hosts `GemmTile`, `kMaxPeers`, the GEMM entry
  points and every collective-GEMM argument struct) and `sdma/arch.cuh` (it hosts the generic
  wave/lane helpers next to SDMA-ordering helpers): GEMM -> Collective, GEMM -> SDMA directory.
- `gemm/` holds the collective schedules (`AgSchedule`, `RsSchedule`, `A2aSchedule`,
  `GemmA2aSchedule`), the collective epilogues (`StageSignalEpilogue`, `AddPartialsEpilogue`,
  `RsEpilogue`, `GemmA2aEpilogue`) and the A2A operands (`A2aWalk`, `A2aOperand`, `A2aBOperand`,
  `flag_slot`): CollectiveGEMM code in GEMM.
- One file per arch (`zero_gemm_<arch>.cu`) holds plain GEMM, wgrad and every fused op.
- Every C++ file using checks includes Turbo's `primus_turbo/macros.h` (which pulls hipBLASLt).

## 3. Dependency graph at the baseline (Python)

| Zero file | Turbo dependency |
| --- | --- |
| `ep.py`, `collective_gemm.py`, `collectives.py` | `primus_turbo.pytorch.core.symm_mem.SymmetricMemory` (631 lines; imports triton, Turbo envs, Turbo HIP ctypes wrapper) |
| `ep.py` | `primus_turbo.pytorch.core.pyhip_runtime_wrapper.get_hip_runtime_lib` (`hipMallocUncached`, `hipFree`) |
| `collectives.py`, `zero/tests/conftest.py` | `primus_turbo.common.envs` (`PRIMUS_TURBO_ZERO_BANK_MB`) |
| `token_dispatcher.py` | `primus_turbo.pytorch.modules.moe.token_dispatcher.TokenDispatcher` (Turbo-side adapter) |
| `zero/tests/*` | `primus_turbo.pytorch.core.utils.is_gfx950/is_gfx1250`, `primus_turbo.zero._C` |
| `zero/benchmark/bench_zero_ep_dispatch.py`, `zero/docs/ep-buffer/bench_moe_ep.py` | Turbo DeepEP dispatcher (comparison baseline) |
| `zero/benchmark/bench_zero_gemm_tile.py`, `zero/tests/test_zero_collective_gemm_gfx1250.py` | Turbo FlyDSL backend (optional comparison) |

Turbo-side users of `primus_turbo.zero`: `primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py`,
`benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,zero_collectives}_gfx1250.py`,
`primus_turbo/common/envs.py`, `tools/gen_env_docs.py`, `setup.py`.

SymmetricMemory surface used by Zero: `SymmetricMemory(group, nbytes, signal_pad_size=,
uncached_signal_pad=, uncached_buffer=)`, `.buffer_ptrs`, `.signal_pad_ptrs`,
`.get_buffer(rank, shape, dtype, storage_offset=)`, `.destroy()`, `SymmetricMemory._c_void_p_to_int`.

## 4. File move map (C++)

| Baseline | Target |
| --- | --- |
| `sdma/arch.cuh`, `sdma/<arch>/arch.cuh` | `runtime/arch/arch.cuh`, `runtime/arch/<arch>/arch.cuh` |
| `sdma/sdma_queue.cuh`, `sdma/<arch>/packets.cuh` | `runtime/sdma/sdma_queue.cuh`, `runtime/sdma/<arch>/packets.cuh` |
| `sdma/sys_sync.cuh` | `runtime/sync/sys_sync.cuh` |
| (Turbo) `primus_turbo/macros.h` | `runtime/macros.h` (the four helpers Zero uses) |
| `collective/zero_collective.{h,cu}` | same path; the header keeps Poster/Push/Xfer/join/reduce only |
| `collective/zero_reduce_gfx1250.cu` | `collective/gfx1250/zero_reduce.cu` |
| GEMM part of `zero_collective.h` | `gemm/zero_gemm.h` (GemmTile, gemm_tiles, gemm, WgradArgs, gemm_wgrad) |
| collective-GEMM part of `zero_collective.h` | `collective_gemm/zero_collective_gemm.h` |
| `gemm/{hk,tile_config,mainloop,kernel}_<arch>.cuh`, `gemm/wgrad_gfx950.cuh` | `gemm/<arch>/{hk,tile_config,mainloop,kernel}.cuh`, `gemm/gfx950/wgrad.cuh` |
| `gemm/operand.cuh` (A2A operands, `flag_slot`) | `collective_gemm/operand.cuh` |
| `gemm/schedule.cuh` (Ag/Rs/A2a/GemmA2a schedules) | `collective_gemm/schedule.cuh` |
| `gemm/epilogue.cuh` (collective epilogues, `load_chunk_sys`) | `collective_gemm/epilogue.cuh` |
| `collective/zero_gemm_launch.cuh` | `gemm/launch.cuh` (Registry, launch, shape checks) + `collective_gemm/launch.cuh` (fused ops) |
| `collective/zero_gemm_<arch>.cu` | `gemm/<arch>/zero_gemm.cu` + `collective_gemm/<arch>/zero_collective_gemm.cu` |
| `hipkittens/` | `zero/third_party/hipkittens/` |
| `pytorch/zero_collective.{hpp,cpp}` | `pytorch/{zero_collective,zero_gemm,zero_collective_gemm}.cpp` + headers |

Per-arch sources are selected by an `<arch>/` path component instead of a `_<arch>` file suffix.

## 5. File move map (Python)

| Baseline | Target |
| --- | --- |
| `primus_turbo.zero._C` | `primus_zero._C` (one extension; `primus_turbo.zero._C` is an alias of it) |
| `SymmetricMemory`, HIP ctypes, envs | `primus_zero.runtime` (minimal: IPC handle exchange, uncached alloc, signal pad) |
| `primus_turbo/zero/ep.py` | `primus_zero/ep/` |
| `primus_turbo/zero/collective_gemm.py` (workspace, ZeroPusher) + `collectives.py` | `primus_zero/collective/` |
| `collective_gemm.py` (gemm_tiles, zero_gemm, zero_gemm_wgrad) | `primus_zero/gemm/` |
| `collective_gemm.py` (fused ops) | `primus_zero/collective_gemm/` |
| `primus_turbo/zero/{ep,collective_gemm,collectives}.py` | re-exports of the above |
| `primus_turbo/zero/token_dispatcher.py` | stays (depends on Turbo's `TokenDispatcher`) |

## 6. Baseline measurements

- Code objects: `zero_C_gfx1250.so` (53 device functions in 4 code objects) and
  `zero_C_gfx950.so` (31 device functions), built with
  `GPU_ARCHS=<arch> PRIMUS_TURBO_ZERO_ONLY=1 MAX_JOBS=64 python3 setup.py build_ext`. Each refactor
  step is compared per device function (instructions with addresses dropped, plus the amdhsa
  kernel metadata: registers, spills, LDS, scratch, kernarg size).
- Tests (gfx1250, 4 x MI455X, `HSA_ENABLE_SDMA=0 pytest -q -rs zero/tests`, same device code as the
  baseline): 78 passed, 14 skipped (7 need 8 GPUs, 7 need gfx950).
- Performance: measured in Phase 4, baseline and refactor tree interleaved in one session.
