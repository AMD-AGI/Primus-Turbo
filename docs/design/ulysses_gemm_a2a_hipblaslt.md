# Ulysses GEMM + all-to-all on hipBLASLt (gfx950)

## Overview

The `HIPBLASLT` backend of `ulysses_qkv_gemm_a2a` / `ulysses_a2a_o_gemm` runs the four fused
projections of a Ulysses attention layer on hipBLASLt's experimental GEMM_A2A API (revision 3),
which fuses an all-to-all into a GEMM as an epilogue (GemmA2A) or a prologue (A2AGemm) and moves
the data with the copy engines (SDMA) instead of CUs. It is an alternative to the default FlyDSL
backend behind the same Python API. Usage, build steps, numbers and limitations:
[Ulysses GEMM + all-to-all](../features/ulysses_gemm_a2a.md).

### Key points

- **Same API, opt-in** — `backend=BackendType.HIPBLASLT` switches forward and backward of an op;
  without it, or without the optional extension, nothing changes.
- **Copy-engine data movement** — the exchange runs on SDMA queues, so the GEMMs keep every CU.
- **Faster on large projections** — per layer 3.0% (4 ranks) and 4.3% (8 ranks) faster than FlyDSL
  on Llama-3.1-70B shapes, 12.7% slower on Qwen3-30B-A3B shapes (8192 tokens per rank, MI355X,
  default `o_wgrad`).
- **No host sync** — all ordering between ranks is either given by the library's in-kernel
  completion or by a device-side barrier on the stream.
- **Isolated library** — the extension links a renamed hipBLASLt and loads it with
  `RTLD_DEEPBIND`, so the hipBLASLt PyTorch uses is untouched.

## Background

FlyDSL's GemmA2A / A2AGemm push tiles over XGMI from CUs taken from the GEMM. hipBLASLt's GEMM_A2A
hands the transfer to the copy engines and tunes the GEMM for it. The two trade off differently:
on Llama-3.1-70B shapes hipBLASLt's forward o_proj (A2AGemm) is 144 µs (4 ranks) to 247 µs (8
ranks) faster per call; on Qwen3-30B-A3B shapes the separate weight-gradient GEMM (134-146 µs per
call by torch.profiler) and the extra copies cost more than the fused kernels save. A backend switch
lets a model pick per run without a second layer path.

## Core Design

### 1. Library and extension

`primus_turbo.pytorch._hipblaslt_a2a` (`csrc/hipblaslt_a2a/`) is built only when
`PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX` names a hipBLASLt install with GEMM_A2A revision 3 whose shared
object is renamed `libhipblaslt-a2a.so` (the source refuses other revisions). The module links it by
absolute RUNPATH; Python imports it with `RTLD_DEEPBIND` so its `hipblasLt*` symbols resolve inside
the renamed library and not in the hipBLASLt already loaded by PyTorch.

The extension creates the SDMA queues hipBLASLt takes from its caller (as rocm-libraries' sample
`30_hipblaslt_a2a_sdma` does; two headers vendored under `third_party/`), keeps one hipBLASLt
handle per stream registered on the group's flag regions, prepares one GEMM per (call site, shape),
and launches the device-side barrier of section 4. It allocates no communication memory: the
Python side allocates and IPC-exchanges it with `SymmetricMemory` and passes addresses.

### 2. Call sites

| Call site | hipBLASLt | Output |
|---|---|---|
| forward QKV | GemmA2A (epilogue), TN | q / k / v copied out of the receive buffer |
| forward o_proj | A2AGemm (prologue), TN, residual as C with beta 1; keep the staging buffer when `w_o` needs a grad | y; the kept staging buffer is `o_gathered` |
| backward o_proj | GemmA2A (epilogue), NN | dO: a view of the receive buffer (`sbhd`) or a copy (`bshd`) |
| backward QKV | A2AGemm (prologue), NN; keep the staging buffer when dW is needed | dx; the kept staging buffer is the rank-major dqkv for dW |

The weight gradients are hipBLASLt GEMMs of PyTorch: `dW_o = dY^T @ o_gathered` on a side stream
concurrent with the backward o_proj GemmA2A (`o_wgrad="concurrent"`) or after it (`"serial"`), and
`dW_qkv = dqkv^T @ x` after the backward QKV A2AGemm.

Token order: each rank holds the r-th contiguous chunk of the sequence and flattens its tokens as
`m = t * b + i` (`sbhd`) or `m = i * s_local + t` (`bshd`). A receive or B buffer is
`[rank, m, features]`, so in `sbhd` it is the full-sequence `[seq, b, features]` tensor.

### 3. Ordering without host syncs

All launches of a group are issued in the same order on every rank, on one stream at a time.

- **Completion** — the kernels use `A2A_COMPLETION_IN_KERNEL_FULL`: a GemmA2A retires once this
  rank's receive buffer is full, an A2AGemm once every peer has read this rank's B. So no rank
  starts launch i + 1 before every rank has started launch i.
- **Flag channels** — the channel is the group's launch counter modulo 2. Reusing a channel needs
  every rank's previous launch on it retired, which the rule above gives for launch i + 2.
- **Receive buffers** — two slots per call site, alternating, for the same reason; this also keeps
  a returned dO view valid until the next-but-one backward o_proj of the group.
- **B buffers** — one per call site. A2AGemm reads the peers' B as soon as it starts, so a
  device-side barrier (section 4) runs on the stream before every A2AGemm; B may be overwritten once
  this rank's A2AGemm has retired, which stream order gives.
- **Staging** — a fresh tensor from the caching allocator for every A2AGemm.

### 4. Device-side epoch barrier

`csrc/hipblaslt_a2a/epoch_barrier.cu`: every rank owns `world` 64-bit slots in IPC-shared uncached
memory. Barrier number `epoch` (counted in the same order on every rank) fences the B writes
(`__threadfence_system`), stores `epoch` into its slot on every peer and waits until all of its own
slots reach `epoch`. Slots only grow, so a peer already one barrier ahead does not confuse a slower
one, and nothing is reset.

### 5. Buffers outside autograd's thread

`SymmetricMemory` setup runs blocking collectives on the group. The forward ops reserve the receive
slots and B buffers of the matching backward ops, so those collectives never run on the autograd
thread, where they could interleave with another thread's collectives in a different order on each
rank. Buffers are kept for the life of the process, keyed by (call site, size).

## Performance

Per-op and per-layer numbers, conditions and the reproduce command:
[Ulysses GEMM + all-to-all § Performance](../features/ulysses_gemm_a2a.md#performance).

### Test Configuration

MI355X, one node, 4 and 8 ranks, BF16, 8192 tokens per rank, batch 1, Qwen3-30B-A3B and
Llama-3.1-70B attention projection shapes; hipBLASLt from rocm-libraries `3bd4845e648`.
Correctness (`tests/pytorch/ops/test_ulysses_fused_a2a.py --backend hipblaslt`) at 2, 4 and 8
ranks against an fp32 reference and against FLYDSL; robustness (`--robust`: 1000 forward + backward
calls, 100 calls alternating with FLYDSL, each rank in turn writing its B late) at 4 and 8 ranks.

## Implementation Map

| Component | File |
|---|---|
| Public ops, backend switch | `primus_turbo/pytorch/ops/attention/ulysses_fused_a2a.py` |
| HIPBLASLT call sites, buffers, ordering | `primus_turbo/pytorch/ops/attention/_ulysses_hipblaslt.py` |
| Extension: SDMA queues, handles, fused GEMMs | `csrc/hipblaslt_a2a/hipblaslt_a2a.cpp` |
| Device-side epoch barrier | `csrc/hipblaslt_a2a/epoch_barrier.cu`, `epoch_barrier.h` |
| Vendored SDMA headers | `csrc/hipblaslt_a2a/third_party/SdmaQueue.hpp`, `FusedA2ATopology.hpp` |
| Optional build | `setup.py` (`build_hipblaslt_a2a_extension`) |
| Tests | `tests/pytorch/ops/test_ulysses_fused_a2a.py` |
| Benchmark | `benchmark/ops/training/bench_ulysses_gemm_a2a_backends.py` |

## Acknowledgements

- hipBLASLt's GEMM_A2A and its SDMA sample come from
  [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) (MIT); `SdmaQueue.hpp` and
  `FusedA2ATopology.hpp` are copied unmodified, see `LICENSE`.
