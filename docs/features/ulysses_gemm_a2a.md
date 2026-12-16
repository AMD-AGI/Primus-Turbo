# Ulysses GEMM + all-to-all

## Summary

`ulysses_qkv_gemm_a2a` and `ulysses_a2a_o_gemm`
(`primus_turbo.pytorch.ops.attention.ulysses_fused_a2a`) are the two projections of a Ulysses
context-parallel attention layer with the all-to-all fused into the GEMM, forward and backward:

- `ulysses_qkv_gemm_a2a` replaces `linear_qkv -> pack -> all-to-all -> unpack` and returns q / k / v
  with the local heads over the full sequence;
- `ulysses_a2a_o_gemm` replaces `pack -> all-to-all -> unpack -> linear_proj + residual`.

Attention between them is the plain `flash_attn_func`; the sequence order matches
`flash_attn_usp_func` (rank r holds the r-th contiguous chunk). Two backends implement the four
fused GEMMs (forward QKV, forward o_proj, backward o_proj, backward QKV), picked by the `backend`
argument:

| Backend | Kernels | Data movement | Weight gradient |
|---|---|---|---|
| `BackendType.FLYDSL` (default) | [Fused collective GEMM](./fused_collective_gemm.md) GemmA2A / A2AGemm | CUs push tiles over XGMI into the peers' banks | inside the backward kernel |
| `BackendType.HIPBLASLT` | hipBLASLt's experimental GEMM_A2A (revision 3): the all-to-all fused as a GEMM epilogue or prologue | copy engines (SDMA) | a separate hipBLASLt GEMM |

`HIPBLASLT` needs an optional extension built against a hipBLASLt that has the experimental
GEMM_A2A API, which ROCm releases do not ship yet (see [Configuration](#configuration)). Both
backends are for training (forward and backward).

## Support matrix

| | gfx942 (MI300X / MI325X) | gfx950 (MI350X / MI355X) | gfx1250 (MI455X) |
|---|:-:|:-:|:-:|
| `FLYDSL` | — | ✅ BF16, one node | — |
| `HIPBLASLT` | — | ✅ BF16, one node, 2 to 8 ranks (tested at 2, 4 and 8) | — |

PyTorch only. Both backends take `sbhd` and `bshd`, the `interleaved` (Megatron) and `concat` QKV
weight layouts, GQA, head dim 64 or 128, and an optional residual.

## Usage

```python
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.ops.attention.ulysses_fused_a2a import (
    ulysses_a2a_o_gemm,
    ulysses_qkv_gemm_a2a,
)

# x: [s/n, b, hidden]; w_qkv: [(hq + 2 * hkv) * d, hidden]; w_o: [hidden, hq * d]
q, k, v = ulysses_qkv_gemm_a2a(x, w_qkv, hq, hkv, d, group, backend=BackendType.HIPBLASLT)
o = flash_attn_func(q, k, v, causal=True)  # [s, b, hq/n, d], local heads over the full sequence
y = ulysses_a2a_o_gemm(o, w_o, x, group, backend=BackendType.HIPBLASLT)  # y = o @ w_o^T + x
```

Leave `backend` out (or pass `BackendType.FLYDSL`) for the default backend. Asking for `HIPBLASLT`
when the extension was not built raises `RuntimeError` at the call; there is no silent fallback.

## Configuration

### Arguments

- `backend`: `None` / `BackendType.FLYDSL` (default) or `BackendType.HIPBLASLT`; applies to the
  forward and the backward of the op.
- `o_wgrad` (`ulysses_a2a_o_gemm`, `HIPBLASLT` only): where `dW_o = dY^T @ o_gathered` runs in the
  backward. `"concurrent"` (default) runs it on a side stream while the dO GemmA2A moves data;
  `"serial"` runs it after. Concurrent is 76 µs per call faster on Qwen3-30B-A3B shapes and 21-41
  µs (up to 2%) slower on Llama-3.1-70B shapes ([Performance](#performance)).
- `fwd_tuning` / `bwd_tuning`: launch knobs of the FlyDSL kernels; ignored by `HIPBLASLT`.

### Building the HIPBLASLT backend

1. Build hipBLASLt from [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) at a commit
   with GEMM_A2A revision 3 (tested: `3bd4845e648`) into a private prefix, with the fused
   all-to-all on and only the A2A kernels:

   ```bash
   cmake -S rocm-libraries/projects/hipblaslt -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_INSTALL_PREFIX=$PREFIX -DGPU_TARGETS=gfx950 \
       -DHIPBLASLT_ENABLE_GEMM_A2A_FUSION=ON -DHIPBLASLT_ENABLE_ROCROLLER=OFF \
       -DTENSILELITE_ENABLE_HOST=ON -DTENSILELITE_BUILD_SHARED_LIBS=OFF \
       -DTENSILELITE_LOGIC_FILTER="*_Bljk_BBS_BH_*A2A*_UserArgs*" \
       -DHIPBLASLT_ENABLE_CLIENT=OFF -DHIPBLASLT_BUILD_TESTING=OFF
   cmake --build build && cmake --install build
   ```

2. Rename the library so it can sit next to the hipBLASLt PyTorch loads:

   ```bash
   cp -L $PREFIX/lib/libhipblaslt.so.1 $PREFIX/lib/libhipblaslt-a2a.so
   patchelf --set-soname libhipblaslt-a2a.so $PREFIX/lib/libhipblaslt-a2a.so
   ```

3. Build Primus-Turbo with the prefix set:

   ```bash
   PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX=$PREFIX pip3 install --no-build-isolation -e ".[pytorch]" -v
   ```

   This adds the module `primus_turbo.pytorch._hipblaslt_a2a`. It links `libhipblaslt-a2a.so` by
   absolute RUNPATH and is loaded with `RTLD_DEEPBIND`, so PyTorch keeps its own hipBLASLt.

### Environment variables

- `PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX` (build time, unset by default): the prefix from step 1. Unset,
  the build is unchanged and `HIPBLASLT` is unavailable. See [env.md](../env.md).

## Performance

Each fused op on both backends, µs per call, positive diff = `HIPBLASLT` slower. 8192 tokens per
rank, batch 1, BF16, `sbhd`, attention projection shapes of Qwen3-30B-A3B (hidden 2048, 32 q / 4 kv
heads, head dim 128) and Llama-3.1-70B (hidden 8192, 64 q / 8 kv heads, head dim 128). MI355X, one
node, `rocm/primus:v26.9` image (PyTorch 2.16.0a0+rocm10.2.0a20261020, HIP 7.17, FlyDSL 0.3.4.1),
hipBLASLt from rocm-libraries `3bd4845e648`, Primus-Turbo `35534bbc` + this change. Method: `benchmark/ops/training/bench_ulysses_gemm_a2a_backends.py`
(fresh inputs every iteration, ranks aligned by a barrier, launch queued behind a GPU sleep, 5
warm-up + median of 20, max over ranks); each configuration ran HIPBLASLT, FLYDSL, FLYDSL, HIPBLASLT
and the table shows the means (each backend's two runs within 1.2%). Backward cells time the
backward only. `HIPBLASLT` runs with the default `o_wgrad="concurrent"`.

| Shape, ranks | Op | FLYDSL | HIPBLASLT | Diff |
|---|---|---:|---:|---:|
| Qwen3-30B-A3B, 4 | fwd QKV | 440.8 | 474.6 | +33.8 (+7.7%) |
| | fwd o_proj | 380.5 | 405.4 | +24.9 (+6.5%) |
| | bwd o_proj | 406.4 | 421.0 | +14.6 (+3.6%) |
| | bwd QKV | 504.0 | 655.3 | +151.3 (+30.0%) |
| | **per layer** | **1731.7** | **1956.3** | **+224.6 (+13.0%)** |
| Llama-3.1-70B, 4 | fwd QKV | 1279.1 | 1313.8 | +34.7 (+2.7%) |
| | fwd o_proj | 1140.5 | 996.3 | −144.2 (−12.6%) |
| | bwd o_proj | 2038.8 | 2038.9 | +0.2 (+0.0%) |
| | bwd QKV | 2497.9 | 2397.9 | −100.0 (−4.0%) |
| | **per layer** | **6956.3** | **6746.9** | **−209.4 (−3.0%)** |
| Llama-3.1-70B, 8 | fwd QKV | 1252.5 | 1249.5 | −3.0 (−0.2%) |
| | fwd o_proj | 1250.4 | 1003.3 | −247.1 (−19.8%) |
| | bwd o_proj | 2011.9 | 1990.1 | −21.8 (−1.1%) |
| | bwd QKV | 2505.6 | 2478.6 | −27.1 (−1.1%) |
| | **per layer** | **7020.4** | **6721.5** | **−298.9 (−4.3%)** |

`o_wgrad` on `HIPBLASLT`, backward o_proj, µs per call (same runs):

| Shape, ranks | serial | concurrent (default) | Per layer with serial vs FLYDSL |
|---|---:|---:|---:|
| Qwen3-30B-A3B, 4 | 496.9 | 421.0 | +300.5 (+17.4%) |
| Llama-3.1-70B, 4 | 2017.9 | 2038.9 | −230.5 (−3.3%) |
| Llama-3.1-70B, 8 | 1949.7 | 1990.1 | −339.4 (−4.8%) |

Where the difference comes from (torch.profiler, rank 0): on the Llama-3.1-70B shapes `HIPBLASLT`
wins mostly in the forward o_proj, where hipBLASLt's A2AGemm (the copy engines gather o, every CU
runs the GEMM) is 13-20% faster; on Qwen3-30B-A3B it loses mostly in the backward QKV, whose weight
gradient is a separate GEMM (FLYDSL computes it inside the fused kernel), plus copies into the B
buffer and a barrier.

Reproduce (repeat with `--backend flydsl`; add `--model llama3.1-70b`, `--nproc_per_node 8`):

```bash
torchrun --nproc_per_node 4 benchmark/ops/training/bench_ulysses_gemm_a2a_backends.py \
    --model qwen3-30b-a3b --backend hipblaslt
```

## End-to-end impact

Measured training-step gain not recorded yet.

## Known limitations

- `HIPBLASLT` needs the self-built hipBLASLt above: GEMM_A2A is an experimental hipBLASLt API, not
  in a ROCm release yet, and its interface may change; the extension refuses to build against any
  revision other than 3.
- `HIPBLASLT` is BF16 only (other dtypes raise `ValueError`), needs 2 to 8 ranks in one node
  (`ValueError` otherwise), and cannot be captured in a CUDA graph (`RuntimeError`).
- A shape for which the library has no GEMM_A2A solution raises `RuntimeError` ("no A2AGemm /
  GemmA2A solution for m= n= k="). The kernels are tuned for the shapes above; small or unusual
  shapes may have none.
- Every rank must call the ops of a process group in the same order, on one stream at a time; the
  backend keeps per-group receive and B buffers (allocated on first use, kept for the life of the
  process).
- With `HIPBLASLT` and `sbhd`, the dO that `ulysses_a2a_o_gemm`'s backward returns is a view of a
  receive buffer that the next-but-one backward of this op on the group overwrites. Autograd consumes
  it right away; do not keep it.

In these cases use the default `FLYDSL` backend (leave `backend` out).

## Further reading

- Design of the `HIPBLASLT` backend: [Ulysses GEMM + all-to-all on hipBLASLt](../design/ulysses_gemm_a2a_hipblaslt.md)
- FlyDSL kernels: [Fused collective GEMM](./fused_collective_gemm.md)
- Tests: `tests/pytorch/ops/test_ulysses_fused_a2a.py` (`--backend hipblaslt`, `--robust`)
- Benchmarks: `benchmark/ops/training/bench_ulysses_gemm_a2a_backends.py`,
  `benchmark/ops/training/bench_ulysses_overlap.py`
