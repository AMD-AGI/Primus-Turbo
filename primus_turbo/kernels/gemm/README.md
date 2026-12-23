# Dense GEMM Cells

The dense GEMM family: `out[m, n] = op(a) @ op(b)` for one pair of matrices, in every operand
format. The rules every Cell follows are in [`kernels/README.md`](../README.md); this page is
what is specific to the GEMM: its harnesses, its Cells, how the public operator reaches them,
what is known about them, and what is still to migrate.

## Harnesses

Every GEMM Cell implements one of these contracts (manifest key `harness`; `gemm` when absent).
All four use the shape fields `m`, `n`, `k`, compare against an fp64 reference computed from the
same (quantized) operands, hand the kernel a NaN-filled output between two guard regions, and
time with the protocol `gemm-latency-v1`.

| Harness | Kernel signature | Layouts | Precisions | Output |
|---|---|---|---|---|
| [`gemm`](../../ops/gemm.py) | `fn(a, b, out)` | NT, NN, TN | `bf16`, `fp16`, `fp32` | the operands' precision |
| [`gemm_fp8_tensorwise`](../../ops/gemm_fp8_tensorwise.py) | `fn(a, a_scale_inv, b, b_scale_inv, out)`, one fp32 scale per tensor | NT, NN, TN | `fp8_e4m3` | bf16 |
| [`gemm_fp8_rowwise`](../../ops/gemm_fp8_rowwise.py) | the same, scales fp32 `[m]` and `[n]` | NT, NN, TN | `fp8_e4m3` | bf16 |
| [`gemm_mxfp8`](../../ops/gemm_mxfp8.py) | `fn(a, a_scale, b, b_scale, out)`, E8M0 scales per row and block of 32 along `k` | NT | `mxfp8_e4m3` | bf16 |

The `request` a Cell's `supports` receives has `layout`, `precision`, `m`, `n`, `k` and
`contiguous` (both operands). Each harness also defines the C signature of a native entry
(`NATIVE_SIGNATURE`): the device pointers, then `m, n, k`, the stream and an error buffer; the
returned status is 0, 1 (bad argument), 2 (outside the contract) or 3 (failure at run time).

## Cells

All under `gfx950/`, validated on MI355X only.

| Cell | Backend | Harness | Precision | Layouts | Shapes | Copied from |
|---|---|---|---|---|---|---|
| [`bf16_nt_persistent_triton`](gfx950/bf16_nt_persistent_triton/manifest.yaml) | triton | `gemm` | bf16, fp16 | NT | all `m, n, k` >= 1 | migrated from `primus_turbo/triton/gemm/gemm_kernel.py`; **production** for `TRITON` on gfx950 |
| [`bf16_nt_one_group_flydsl`](gfx950/bf16_nt_one_group_flydsl/manifest.yaml) | flydsl | `gemm` | bf16, fp16 | NT | `k` >= 128, multiple of 64; contiguous | the FlyDSL grouped NT kernel and GEMM tile, run with one group |
| [`general_hipblaslt`](gfx950/general_hipblaslt/manifest.yaml) | hipblaslt | `gemm` | bf16, fp16, fp32 | NT, NN, TN | [1, 16384]; contiguous | `csrc/kernels/gemm/hipblaslt_gemm.cu` |
| [`bf16_nt_hipkittens`](gfx950/bf16_nt_hipkittens/manifest.yaml) | hipkittens | `gemm` | bf16 | NT | `m` multiple of 256, `n` even, `k` multiple of 8 | `csrc/kernels/zero/gemm/` (HipKittens) |
| [`fp8_nt_tensorwise_persistent_triton`](gfx950/fp8_nt_tensorwise_persistent_triton/manifest.yaml) | triton | `gemm_fp8_tensorwise` | fp8_e4m3 | NT | `k` >= 2 | `primus_turbo/triton/gemm/gemm_fp8_kernel.py` |
| [`fp8_tensorwise_hipblaslt`](gfx950/fp8_tensorwise_hipblaslt/manifest.yaml) | hipblaslt | `gemm_fp8_tensorwise` | fp8_e4m3 | NT, NN, TN | [1, 16384]; contiguous | `csrc/kernels/gemm/hipblaslt_gemm.cu` |
| [`fp8_tensorwise_ck`](gfx950/fp8_tensorwise_ck/manifest.yaml) | ck | `gemm_fp8_tensorwise` | fp8_e4m3 | NT, NN, TN | `n` multiple of 8; NT / NN `k` multiple of 32; TN `m` multiple of 4 | `csrc/kernels/gemm/ck/` |
| [`fp8_rowwise_ck`](gfx950/fp8_rowwise_ck/manifest.yaml) | ck | `gemm_fp8_rowwise` | fp8_e4m3 | NT, NN, TN | as `fp8_tensorwise_ck` | `csrc/kernels/gemm/ck/` |
| [`mxfp8_nt_hipblaslt`](gfx950/mxfp8_nt_hipblaslt/manifest.yaml) | hipblaslt | `gemm_mxfp8` | mxfp8_e4m3 | NT | `m, n` multiples of 16, `k` of 128 | `csrc/kernels/gemm/hipblaslt_gemm.cu` |
| [`mxfp8_nt_4wave_hip`](gfx950/mxfp8_nt_4wave_hip/manifest.yaml) | hip | `gemm_mxfp8` | mxfp8_e4m3 | NT | as above, `k` >= 384 | `csrc/kernels/gemm/turbo/` |

The manifests are authoritative; the table is a summary. Measurements are in each Cell's
`results.jsonl`. The native Cells (`abi: c`) build their own library; the CK Cells need the
`3rdparty/composable_kernel` submodule and the HipKittens Cell `3rdparty/hipkittens`, so they are
built from a source checkout. The HIP Cells use the components `hip/base`, `hip/dtype` and
`hip/device`, the FlyDSL Cell `flydsl/buffer_ops` and `flydsl/prims`
([common](../../common/README.md)).

## The public operator

The bf16 / fp16 / fp32 GEMM (`primus_turbo.pytorch.ops.gemm`) takes Cells of the `gemm` harness as
candidates, through `primus_turbo/pytorch/kernels/gemm/gemm_cell.py`:

| Selection | What runs |
|---|---|
| Kernel pin: `PRIMUS_TURBO_GEMM_BACKEND="BF16:gemm/gfx950/bf16_nt_hipkittens"`, or `GlobalBackendManager.set_gemm_backend(kernel=..., precision=...)` | that Cell alone; any other call raises, accumulation into `out` included. Needs no switch. |
| Backend pin: `BF16:FLYDSL` | the backend's Cells in a fixed order, then its existing kernel; a call neither takes raises |
| Auto with `PRIMUS_TURBO_AUTO_TUNE=1` | the fastest of every Cell and existing kernel that takes the call, each timed by itself |
| Auto without auto-tune | the default backend as if pinned; another one only when it does not take the call |

The last three include Cells only with `PRIMUS_TURBO_KERNEL_CELLS=1` (Cells with evidence that load
here) or a list of kernel IDs (as named). A Cell that refuses a
call its manifest and `supports` accept raises `RuntimeError`; no other kernel runs in its place. A Cell belongs to the backend its manifest's `backend` names (`triton` to
`TRITON`, `hipblaslt` to `HIPBLASLT`, `flydsl` to `FLYDSL`); `HIPKITTENS` is a backend made of Cells
only. With Cells on, FLYDSL serves NT bf16 / fp16 on gfx950, where it has no existing dense kernel.

**Production already runs one Cell.** On gfx950 the `TRITON` backend runs
`gemm/gfx950/bf16_nt_persistent_triton` for every NT product, whatever the switch says, accumulation
into `out` included ([the migration](../../../docs/design/kernel_cells.md#the-first-production-migration)).
`dispatch_report()` shows its kernel ID.

Not through Cells yet:

- accumulation into `out` (the fused weight-gradient pattern): the harness contract is
  `fn(a, b, out)` with `out = a @ b`, so no Cell is a candidate for it and the backends' existing
  kernels run it. A kernel pin raises;
- the FP8 and MXFP8 GEMMs: their Cells exist and are validated, but the low-precision dispatcher
  (`primus_turbo/pytorch/kernels/gemm/gemm_fp8_impl.py`) does not offer them yet.

## Found while migrating (existing kernels, not changed)

- **CK FP8 GEMM, gfx950** (`ck_gemm_fp8`, TENSORWISE and ROWWISE): with an odd `n` the last output
  element is never written, and on many other shapes whose `n` is no multiple of 8 (for TN also
  whose `m` is no multiple of 4) the result is wrong and differs between two calls. Inside those
  limits every swept shape is right (4800 tensorwise, 5174 rowwise). The CK Cells claim only that
  range; the production backend accepts the rest.
- **Triton FP8 GEMM, gfx950**: `k = 1` aborts the GPU queue (`HSA_STATUS_ERROR_EXCEPTION`). The
  Triton FP8 Cell claims `k >= 2`.
- **hipBLASLt GEMM binding**: asserts on a non-contiguous `a` although its backend's `can_handle`
  accepts it. The hipBLASLt Cells declare `contiguous` in `supports`.
- **Triton bf16 GEMM backend**: does not handle fp32; pinning `TRITON` fails fp32 calls. Its
  `can_handle` accepts one bf16 and one fp16 operand, which the kernel cannot compile.

## Still to migrate

| Source | What |
|---|---|
| `primus_turbo/triton/gemm/gemm_kernel.py` | NN, TN and TT on gfx950 and every layout on gfx942; the device kernel stays there for them |
| `csrc/kernels/gemm/ck/` | FP8 BLOCKWISE (needs a `gemm_fp8_blockwise` harness) |
| `csrc/kernels/gemm/hipblaslt_gemm.cu` | MXFP4 (needs a `gemm_mxfp4` harness) |
| `primus_turbo/triton/gemm/gemm_fp8_kernel.py` | FP8 ROWWISE and BLOCKWISE |
| `primus_turbo/flydsl/gemm/` | FP8 tensorwise, MXFP8, MXFP4, MXFP6, a6w4 (gfx950) |
| `primus_turbo/flydsl/gemm/gfx1250/`, `csrc/kernels/zero/gemm/gfx1250/` | gfx1250 kernels; cannot be validated on the hardware available |
| every migrated low-precision Cell | E5M2 and mixed operands, fp16 output: production instantiates them, the Cells take E4M3 and bf16 only |

Then the low-precision dispatcher offers its Cells the same way as the bf16 one.

## Running

```bash
python -m primus_turbo.kernels list --operator gemm
python -m primus_turbo.kernels build gemm/gfx950/fp8_tensorwise_ck           # native Cells; built on first use otherwise
pytest --import-mode=importlib primus_turbo/kernels/gemm/gfx950/<cell>        # one gfx950 GPU
python -m primus_turbo.kernels.gemm.gfx950.<cell>.benchmark.bench [--record]  # one gfx950 GPU nothing else uses
python -m primus_turbo.kernels evidence                                      # which Cells have evidence for their source
pytest tests/pytorch/ops/test_gemm_cell_backend.py                           # the dispatch through Cells
```
