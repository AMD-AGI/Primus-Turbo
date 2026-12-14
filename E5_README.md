# GPT-OSS-20B E5 (HPE MLPerf setup) on MI455X: Primus-Turbo

Branch `yyq/gptoss20b-e5-mlperf-20261214` holds the exact Primus-Turbo sources used by the MI455X E5 training runs.
- **Model and setup:** GPT-OSS-20B, HPE MLPerf Training v6.0 setup.
- **Hardware:** 4x MI455X, TP1 PP1 EP1 DP4, MBS 3, GBS 24, sequence 8192.
- **Arms:** `mi_bf16`, `mi_mxfp8` and `mi_mxfp8_s3`.

The companion Primus branch has the same name and holds the config and the run scripts. The full launch guide is the separate
E5 `LAUNCH.md`, shipped with the launch bundle. This file does not repeat it.

| Commit | Content |
|---|---|
| `91af3640` (base, AMD-AGI/Primus-Turbo) | MI455X Llama 3.1 8B + GPT-OSS 20B optimizations |
| base changes | sign-scheme plumbing (`ops/scheme2.py`, reference Scheme 1/2/3 path) and its hooks in the FP8 GEMM paths |
| fused Scheme 3 | producer-side signs in the MXFP8 quantizers (HIP `quantization_mxfp8.cu`, Gluon dual quantizer) and GEMM epilogues |
| E5 | `ops/gemm_bias_entry.py` (entry point for the GEMM-level accuracy test vs an FP64 reference) and this file |

Submodules (`3rdparty/`) stay at the commits pinned by the base. They were verified identical to the tested tree.

## Image
`amdprimus/amdprimus:tas-20261109` (torch 2.14.0+rocm10.2.0a20261011, HIP 7.17, Triton 3.8.0).

## Triton 3.9 (required)
The Gluon MXFP8 GEMMs need Triton 3.9, and the image ships 3.8. Without 3.9 they silently fall back to other paths.
The runs used an unpatched build of upstream `triton-lang/triton` at commit `83c92283294543e12a2e1ea8980b0a34b66dedd2`
(version string `3.9.0+git83c92283`). All of its Python files are byte-identical to that commit.

Build it inside the image (about 20-30 min) into a directory, then mount that directory read-only at `/ro/triton_main`.
`run_e5.sh` puts it first on `PYTHONPATH`.
```bash
pip install --no-deps --target $TRITON_MAIN \
  "git+https://github.com/triton-lang/triton.git@83c92283294543e12a2e1ea8980b0a34b66dedd2"
```
Reference md5 of the tested build: `triton/_C/libtriton.so` 4f886afb1a83daed04dcb2becb43c65e.

## Kernel build (C++/HIP extension)
Run once, after checkout, inside the image. The command builds in place for gfx1250, and hipify regenerates every `.hip` file from its `.cu`.
```bash
git submodule update --init 3rdparty/composable_kernel 3rdparty/hipify_torch 3rdparty/hipkittens
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v $PWD:/src -w /src amdprimus/amdprimus:tas-20261109 bash -c \
  'PATH=$(tr : "\n" <<< "$PATH" | grep -v openmpi | paste -sd:) GPU_ARCHS=gfx1250 MAX_JOBS=32 python3 setup.py build_ext --inplace'
```
- **Outputs:** `primus_turbo/lib/libprimus_turbo_kernels.so` and `primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so`.
  - The runs import Turbo from the source tree through `PYTHONPATH`, with no `pip install`.
  - The `openmpi` PATH filter keeps rocSHMEM out of the build.
- **Check the fused Scheme 3 kernels are in the library:**
  `nm -D primus_turbo/lib/libprimus_turbo_kernels.so | grep primus_turbo_nb_` must list `primus_turbo_nb_set_sign` and `primus_turbo_nb_pending`.
- **md5 of the tested binaries.** A rebuild is not expected to be bit-identical, so compare these for information only:
  - `primus_turbo/lib/libprimus_turbo_kernels.so` f650a6fd7fa3da7b5128bc2cc2d3a2f9: the library the runs load. It is the base build with `quantization_mxfp8` recompiled and relinked.
  - `primus_turbo/pytorch/_C.cpython-312-x86_64-linux-gnu.so` e13f737cd17a3149c212b8a4673801e3.

## Run
- **Scripts:** `examples/megatron/e5/run_e5.sh` (runs inside the container) and `examples/megatron/e5/job.sh` (host side), on the Primus branch.
- **Settings that must not change:**
  - `dataloader_type: single`: in-order sampler, as MLPerf/HPE use; Primus's default `cyclic` is a random sampler;
  - seed 121;
  - `MAX_STEPS` = `--train_iters 6144`, eval every 512 steps (43 iterations);
  - no checkpoints (no `--save` / `--load`).

**Arm environment** (set by `run_e5.sh`; listed for reference):

| Arm | Environment | Megatron args |
|---|---|---|
| `mi_bf16` | none | none |
| `mi_mxfp8` | `PRIMUS_TURBO_FP8_PAD=1 PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0 NUMBUG_MX_EXPERTS=1 NUMBUG_COUNT=1 NUMBUG_GA=2` | `--fp8 e4m3 --fp8_recipe mxfp8 --use_turbo_gemm True` |
| `mi_mxfp8_s3` | the `mi_mxfp8` environment plus `NUMBUG_SCHEME=s3 NUMBUG_S3_FUSED=1` | as `mi_mxfp8` |

`NUMBUG_GA` is the number of micro-batches per step: GBS / (MBS x DP) = 24 / (3 x 4) = 2.
