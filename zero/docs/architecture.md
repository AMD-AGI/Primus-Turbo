# Zero architecture

What is in `zero/`, what each module owns, how they depend on each other, and what is still owed.
Implemented functionality and plans are kept apart; "planned" marks the latter.

## Layout

```
zero/
  build_config.py, setup.py, pyproject.toml, build.sh     the build (docs/build.md)
  csrc/
    runtime/   arch/ (arch.cuh + gfx1250/, gfx950/), sdma/ (sdma_queue.cuh + <arch>/packets.cuh),
               sync/sys_sync.cuh, macros.h
    ep/        zero_ep.{h,cu}, common/dispatch/combine/wait.cuh, <arch>/{tuning,queues,post,expand}.cuh
    collective/            zero_collective.{h,cu} (Poster, Push, Xfer, join, reduce), gfx1250/zero_reduce.cu
    gemm/                  zero_gemm.h, operand/schedule/epilogue/launch.cuh,
                           <arch>/{hk,tile_config,mainloop,kernel}.cuh, <arch>/zero_gemm.cu, gfx950/wgrad.cuh
    collective_gemm/       zero_collective_gemm.h, operand/schedule/epilogue/launch.cuh,
                           <arch>/zero_collective_gemm.cu
    pytorch/               bindings.cpp, zero_{ep,collective,gemm,collective_gemm}.{hpp,cpp}
  python/primus_zero/      runtime/, ep/, collective/, gemm/, collective_gemm/
  third_party/hipkittens/  the HipKittens headers the GEMM uses (cdna4: gfx950, cdna5: gfx1250)
  tests/<module>/, benchmark/<module>/, docs/
```

One extension, `primus_zero._C`, with one pybind submodule per module (`ep`, `collective`, `gemm`,
`collective_gemm`); `primus_zero.runtime.extension` loads it.

## Modules

**Runtime** (`csrc/runtime`, `primus_zero.runtime`). Everything the communication modules share and
nothing protocol-specific:
- `arch/`: the per-architecture layer (wave width, store waits, the ordering around a doorbell and
  after an engine-written word, engine-row loads and stores); `arch.cuh` selects
  `gfx1250/` or `gfx950/` from the `PRIMUS_TURBO_GFX1250` / `PRIMUS_TURBO_GFX950` define.
- `sdma/`: user-mode SDMA queues created through the KFD thunk (`libhsakmt`) and the packet
  encodings (COPY_LINEAR, FENCE, POLL_REGMEM, ATOMIC) per architecture.
- `sync/sys_sync.cuh`: system-scope loads, stores and waits on flags.
- `macros.h`: the checks Zero uses (`PRIMUS_TURBO_CHECK` and friends), local to Zero.
- Python: `SymmetricMemory` (zeroed heaps per rank mapped by every rank over legacy HIP IPC, one OS
  instance), the HIP runtime calls it needs (`hip.py`), device architecture queries, the environment
  variables (`envs.py`), extension loading (`module`, `require`, `available`, `arch`).

**EP** (`csrc/ep`, `primus_zero.ep`). ZeroEP: MoE dispatch, replay and combine. `ZeroEPPool` owns the
staging and routing buffers (a generation per buffer, a slot per in-flight epoch), the SDMA queues and
the overflow flag; the kernels post the row copies and the arrival words themselves. The protocol
(routing, slots, generations, arrival counting) is in the generic files; queue layout, packet posting
and expansion per architecture in `<arch>/`. Depends on Runtime only.

**Collective** (`csrc/collective`, `primus_zero.collective`). The posting machinery the fused ops
share and the standalone collectives:
- `Poster` + `Push`: a kernel posts the per-peer pieces of an op (COPY_LINEAR, then the flag FENCE)
  into the queues of a `ZeroPusher` (`pusher.py`), gated on counters the GEMM tiles bump.
- `Xfer`: the item list of the standalone all-gather / reduce-scatter / all-to-all (gfx1250), with
  an optional POLL_REGMEM per item; `zero_reduce` adds the pieces as they land.
- `ZeroWorkspace` (`workspace.py`): the symmetric banks, flag regions and epochs per group.
Depends on Runtime only.

**GEMM** (`csrc/gemm`, `primus_zero.gemm`). The Zero GEMM tile on HipKittens: `Operand`, the plain
`Schedule`, the plain `Epilogue`, the mainloop and kernel per architecture, the tile registry and
launch (`launch.cuh`), the split-K weight gradient (gfx950). `zero_gemm`, `zero_gemm_wgrad`,
`gemm_tiles`. Depends on Runtime and `third_party/hipkittens`.

**CollectiveGEMM** (`csrc/collective_gemm`, `primus_zero.collective_gemm`). The fused ops: their
schedules (`AgSchedule`, `RsSchedule`, `A2aSchedule`, `GemmA2aSchedule`), epilogues
(`StageSignalEpilogue`, `AddPartialsEpilogue`, `RsEpilogue`, `GemmA2aEpilogue`), A2A operands and the
launches that run a GEMM tile beside a Poster. Depends on Collective, GEMM and Runtime.

## Dependencies

```
collective_gemm -> collective, gemm, runtime
ep              -> runtime
collective      -> runtime
gemm            -> runtime, third_party/hipkittens
pytorch (bindings) -> all four
```

Checked on the includes of `csrc` and the imports of `python/primus_zero`; no cycles, no module
reaches into Primus-Turbo (`tests/runtime/test_zero_runtime.py::test_imports_without_turbo` keeps the
Python side so).

## Architecture-specific code

A build targets one architecture (`build_config.target_arch`). Sources under a `gfx1250/` or `gfx950/`
directory build for that architecture only; headers under them are included through the generic
header of their module (`runtime/arch/arch.cuh`, `runtime/sdma/sdma_queue.cuh`, `ep/zero_ep.cu`,
`gemm/<arch>/kernel.cuh` from the arch's `zero_gemm.cu`). The same define reaches host and device
compilation, so host code sizes launches with the kernels' wave width.

## Boundaries

- **Runtime vs the protocols.** Runtime knows queues, packets, engines' memory ordering and IPC
  memory; it knows no flags layout, slot, epoch or piece order. Those belong to EP (slots,
  generations, arrival words) and Collective (pieces, flags at `src * kMaxChunks + c`, epochs of a
  workspace). EP and Collective share no protocol state; each opens its own queues.
- **GEMM vs the fused ops.** GEMM provides a tile that is parameterized by Operand, Schedule and
  Epilogue and runs them; it knows no peers, banks or flags. CollectiveGEMM supplies the schedules,
  epilogues and operands that wait for pieces and raise flags, and the launches that pair the tile
  with a Poster. The one leak is `TileWorkOf` (see below).

## ZeroMoE (planned)

Not implemented. A ZeroMoE layer would sit above EP and GEMM: dispatch through `ZeroEPPool`, the
expert GEMMs on the dispatched rows (a grouped variant of the Zero GEMM tile, or an external grouped
GEMM as Primus-Turbo's `ZeroEPTokenDispatcher` uses today), combine through the pool. It would add a
`moe` module depending on `ep`, `gemm` and `runtime`, and leave the existing modules unchanged.

## Technical debt

- **Engine arbitration.** EP and Collective each open their own SDMA queues on the same engines with no
  shared allocator. gfx1250: an EP pool puts queue i on engine i % 16, a pusher on
  (first_engine + i) % 16. gfx950: KFD gives each engine 8 user queues per process, shared by
  every pool and pusher of the process. `tests/runtime/test_zero_ep_collective_interleave.py` checks that
  they coexist; nothing balances them.
- **Device posting written several times.** The reserve / write packets / advance write pointer /
  ring doorbell sequence is open-coded at nine doorbell sites in four files (`ep/gfx1250/post.cuh`,
  `ep/gfx950/post.cuh`, `ep/combine.cuh`, `collective/zero_collective.cu`), with two queue strategies
  (gfx1250: any queue reaches any peer; gfx950: one queue per peer link on the even engine KFD
  recommends). `runtime/sdma` provides the packets, not the posting loop.
- **Push vs Xfer.** Two item descriptions for the same packet sequence (copy, then fence): `Push`
  (per-peer chunks with counters, the fused ops) and `Xfer` (generic items with an optional poll, the
  standalone collectives), with two post kernels.
- **`TileWorkOf` carries collective fields.** The GEMM tile's work item has `row`, `chunk`, `rank`,
  `own`, used only by the CollectiveGEMM schedules and epilogues.
- **`runtime/arch` mixes two concerns.** Generic wave and store helpers sit next to the SDMA ordering
  (`release_to_engines`, `acquire_from_engines`, engine-row loads and stores).
- **Names.** C++ namespaces are still `primus_turbo::zero_*`, `primus_turbo::sdma` (which also holds
  `sys_sync.cuh`, not SDMA-specific); the architecture defines are `PRIMUS_TURBO_GFX1250` /
  `PRIMUS_TURBO_GFX950`; the bank variable is `PRIMUS_TURBO_ZERO_BANK_MB`. Renaming them changes no
  behavior and was left out of the refactor.
- **SymmetricMemory is IPC-only.** Legacy HIP IPC on one OS instance; no fabric handles (multi-node
  vpods), and `PRIMUS_TURBO_SYMM_MEM_BACKEND` does not apply to it.
- **One architecture per build.** A gfx950 + gfx1250 build builds the extension for gfx1250 only.
- **Weight-gradient tests on gfx1250.** `test_zero_rs_group.py` (its wgrad cases) and
  `test_zero_wgrad_ops.py` call the gfx950-only weight-gradient path and fail its check on gfx1250
  ("gfx1250 launches every tile"), as at the baseline; they have no architecture guard.
