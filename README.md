# Primus-Turbo

[![Primus-Turbo-CI](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml)
[![Primus-Turbo-Benchmark](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/benchmark.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/benchmark.yaml)
[![Latest Release](https://img.shields.io/github/v/release/AMD-AGI/Primus-Turbo?label=latest%20release)](https://github.com/AMD-AGI/Primus-Turbo/releases/latest)

[What's Primus-Turbo?](#-whats-primus-turbo) | [What's New](#-whats-new) | [Quick Start](#-quick-start) | [Example](#-example) | [Performance](#-performance) | [Roadmap](#-roadmap) | [Primus Ecosystem](#-primus-ecosystem) | [Acknowledgements](#-acknowledgements) | [License](#-license)

## 🔍 What's Primus-Turbo?
**Primus-Turbo** is a high-performance acceleration library dedicated to large-scale model training on AMD GPUs. Built and optimized for the AMD ROCm platform, it covers the full training stack — including core compute operators (GEMM, Attention, GroupedGEMM), communication primitives ([DeepEP](./docs/features/deep_ep.md)), fused MoE layers ([MegaMoE](./docs/features/mega_moe.md)), low-precision computation (FP8, [MXFP4](./docs/features/mxfp4.md)), and compute–communication overlap kernels.

With **High Performance**, **Full-Featured**, and **Developer-Friendly** as its guiding principles, Primus-Turbo is designed to fully unleash the potential of AMD GPUs for large-scale training workloads, offering a robust and complete acceleration foundation for next-generation AI systems.

<p align="center">
  <img src="docs/images/Primus-Turbo-Architecture.png" width="500"/>
</p>
Note: JAX support is under active development. Optim support is planned but not yet available.

👉 **[Scope and Supported Operators](./docs/supported_ops.md)** — the full list of operators, modules, precisions, and kernel backends.

| Category | Operators |
|---|---|
| GEMM | `gemm` (BF16/FP16), `gemm_fp8` (tensorwise / rowwise / blockwise / MXFP8), `gemm_fp4` (MXFP4), `gemm_fp6` (MXFP6), `mlp_fp4` |
| Grouped GEMM | `grouped_gemm`, `grouped_gemm_fp8`, `grouped_gemm_fp4`, `grouped_mlp_fp8`, `grouped_mlp_fp4` |
| Attention | `flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_fp8_func`, `flash_attn_*_usp_func` (context parallel), `flash_attn_agkv_func` (all-gather-KV context parallel), `ulysses_mega_attn` (Ulysses all-to-all + attention in one kernel), `sparse_mla_func` |
| MoE | `fused_group_topk_routing_with_aux_score`, `moe_permute` / `moe_unpermute`, `moe_dispatch` / `moe_combine`, MegaMoE (BF16 / MXFP8) |
| Norm / Act / RoPE / Loss | `rmsnorm`, `rmsnorm_residual`, `rmsnorm_residual_fp4`, `swiglu_with_probs`, `geglu_with_probs`, `fused_qkv_rope`, `fused_qkv_rmsnorm_rope`, `dit_qk_norm_rope`, `adaln_modulate`, `gated_residual_adaln`, `linear_gelu`, `cross_entropy` |
| Quantization | `quantize_fp8` / `quantize_fp4` (+ `_with_trans`, grouped, dequantize), `weight_deosc_*` |
| Communication | `fused_all_gather_matmul`, `fused_matmul_reduce_scatter`, [fused collective GEMM](./docs/features/fused_collective_gemm.md) (GemmA2A / A2AGemm / AgGemm / GemmRS), `FP8AllToAll`, DeepEP `Buffer` |

> **Part of the Primus Ecosystem**: Primus-Turbo is the high-performance operator layer of the [Primus ecosystem](#-primus-ecosystem), working together with [Primus-LM](https://github.com/AMD-AGI/Primus) (training framework) and [Primus-SaFE](https://github.com/AMD-AGI/Primus-SaFE) (stability & platform).

## 🚀 What's New

- **[2026/11/28]** 🔥 **Ulysses all-to-all fused into attention on MI355X (gfx950)** — `ulysses_mega_attn` runs the q / k / v all-to-all, causal attention and the output all-to-all of Ulysses context parallelism as one kernel, forward and backward, for GQA (head dim 128) and MLA (q / k 192, v 128): attention tiles start as soon as the rows they read have landed, and each output tile goes straight to the rank that owns its tokens. On 4× MI355X at 32K–64K tokens (Qwen3-30B-A3B, Qwen3-235B-A22B, Llama3.1-8B head shapes) it is 1.15–1.36× faster forward and 1.10–1.21× forward + backward than RCCL all-to-alls around the same attention kernels ([#708](https://github.com/AMD-AGI/Primus-Turbo/pull/708)).
- **[2026/11/28]** 🔥 **MLA attention on MI355X (gfx950)** — `flash_attn_func` runs the DeepSeek-V3 / Kimi-K2 MLA head dims (q / k 192, v 128) on FlyDSL kernels on gfx950, forward and backward, causal BF16 with an optional `softmax_scale` (YaRN); the stock and MLA kernels share one forward job body, launcher and backward ([#707](https://github.com/AMD-AGI/Primus-Turbo/pull/707)).
- **[2026/11/26]** 🔥 **All-gather-KV context parallelism fused into attention on MI355X (gfx950)** — `flash_attn_agkv_func` is Llama-3-style context parallelism for causal GQA attention (zigzag split, every rank keeps all heads): the K / V all-gather of the forward and the gradient reduce-scatter of the backward run inside one persistent attention kernel each. On 8× MI355X it is 1.09–1.34× faster than the same attention with RCCL collectives around it, and a Primus step is 1.01–1.18× faster than Transformer Engine's `all_gather` context parallelism at 16K–64K tokens ([#696](https://github.com/AMD-AGI/Primus-Turbo/pull/696)).
- **[2026/11/19–11/26]** 🔥 **FP8 GEMM groundwork for diffusion transformers** — tensorwise `gemm_fp8` is traced by `torch.compile` instead of breaking the graph at every `Float8Linear` ([#662](https://github.com/AMD-AGI/Primus-Turbo/pull/662)); `Float8QuantConfig(default_backend=...)` picks the backend of one model's FP8 GEMMs without process-wide settings ([#663](https://github.com/AMD-AGI/Primus-Turbo/pull/663)); and the tensorwise cast reports its input's amax in the same pass (`quantize_fp8(..., amax_out=)`), the first piece of delayed scaling ([#698](https://github.com/AMD-AGI/Primus-Turbo/pull/698)).
- **[2026/11/19–11/21]** 🔥 **Fused collective GEMM on MI355X (gfx950)** — four kernels that run their own collective in the GEMM launch through a symmetric-memory heap: GemmA2A, A2AGemm, AgGemm and GemmRS ([#669](https://github.com/AMD-AGI/Primus-Turbo/pull/669), [#671](https://github.com/AMD-AGI/Primus-Turbo/pull/671), [#673](https://github.com/AMD-AGI/Primus-Turbo/pull/673), [#674](https://github.com/AMD-AGI/Primus-Turbo/pull/674)), 1.41–1.80× faster than hipBLASLt + RCCL. The Ulysses ops run on them: QKV / o_proj for GQA ([#677](https://github.com/AMD-AGI/Primus-Turbo/pull/677)), and MLA through an all-gather of the latents, `ulysses_mla_latent_up_proj` ([#678](https://github.com/AMD-AGI/Primus-Turbo/pull/678)). Guide: [Fused collective GEMM](./docs/features/fused_collective_gemm.md).
- **[2026/11/19]** 🔥 **Fused DiT block ops for FLUX on MI355X (gfx950)** — `adaln_modulate`, `gated_residual_adaln` and `linear_gelu` replace the adaLN and GELU chains around a DiT block's GEMMs (adaLN modulation 2.26× over compiled PyTorch) ([#649](https://github.com/AMD-AGI/Primus-Turbo/pull/649)), and `dit_qk_norm_rope` does the per-head q / k RMSNorm + RoPE between the QKV GEMM and attention in one op, 3.0–3.5× over compiled PyTorch ([#652](https://github.com/AMD-AGI/Primus-Turbo/pull/652)).
- **[2026/11/19]** 🔥 **JAX grouped GEMM backends for MoE** — hipBLASLt (BF16 / FP16, FP8 on gfx950) and FlyDSL (BF16 / FP8, gfx950) grouped GEMM under `jit` / `shard_map` with a custom VJP, and a fix for the CK tile that spilled registers on gfx942: MaxText Mixtral-8x7B (dropless, FSDP 8) goes from 44.6 to 11.75 s/step ([#638](https://github.com/AMD-AGI/Primus-Turbo/pull/638)).
- **[2026/11/18]** 🔥 **MXFP8 training on MI455X (gfx1250)** — `gemm_fp8`, `grouped_gemm_fp8`, `grouped_mlp_fp8` and the staged MXFP8 MegaMoE run on FlyDSL MXFP8 kernels on gfx1250 (E4M3, BF16 activations), with the weight gradients added straight into a bf16 or fp32 `main_grad` ([Supported Operators](./docs/supported_ops.md)).
- **[2026/11/18]** 🔥 **Release [v0.7.0](https://github.com/AMD-AGI/Primus-Turbo/releases/tag/v0.7.0)** — MoE training on MI455X (gfx1250): BF16 MegaMoE, DeepEP V1 / V2, MLA / flash / sparse-MLA attention and gradient accumulation into `main_grad`; GPT-OSS in MegaMoE; Ulysses GEMM + all-to-all fusion on MI355X; backend choice report and strict dispatch ([CHANGELOG](./CHANGELOG.md#v070--20261118), [changes since v0.6.0](https://github.com/AMD-AGI/Primus-Turbo/compare/v0.6.0...v0.7.0)).

👉 **[Full history](./docs/history.md)** — every update, grouped by the release it shipped in; **[CHANGELOG](./CHANGELOG.md)** — every change in each release.

## 📦 Quick Start

### Requirements

#### Software
- ROCm >= 7.0
- Python >= 3.10
- PyTorch >= 2.6.0 (with ROCm support)
- [AITER](https://github.com/ROCm/aiter) (required for some operators, e.g. FlashAttention / FP8): `pip3 install "amd-aiter @ git+https://github.com/ROCm/aiter.git@v0.1.24.post1"`
- [FlyDSL](https://github.com/ROCm/FlyDSL) (required; provides the FlyDSL kernel backend for GEMM / GroupedGEMM / Attention / MoE)
- rocSHMEM (optional, required for **internode [DeepEP](./docs/features/deep_ep.md)**). See [Install rocSHMEM](./docs/install_dependencies.md).

#### Hardware
| Architecture | Supported GPUs      |
| -------------| --------------------|
| GFX942       | ✅MI300X, ✅MI325X |
| GFX950       | ✅MI350X, ✅MI355X |
| GFX1250      | ✅MI455X |

> See [AMD GPU Architecture](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html#supported-gpus) to find the architecture for your GPU.

### 1. Installation

#### Docker (Recommended)
Use the pre-built AMD ROCm image from [Docker Hub](https://hub.docker.com/r/rocm/primus/tags):
```bash
# PyTorch Ecosystem
docker pull rocm/primus:v26.8

# JAX Ecosystem
docker pull rocm/jax-training:maxtext-v26.8
```

You can also use the official ROCm PyTorch image from [Docker Hub](https://hub.docker.com/r/rocm/pytorch).

#### Install from Prebuilt Index

> **Prerequisite:** install inside an environment that already has **ROCm PyTorch** — e.g. the `rocm/primus` image above, or the official [`rocm/pytorch`](https://hub.docker.com/r/rocm/pytorch) image. Primus-Turbo builds against your existing torch and does **not** install torch for you; in a bare environment `pip` would otherwise pull a non-ROCm torch.

```bash
# PyTorch backend (latest)
pip3 install --no-build-isolation "primus-turbo[pytorch]" \
    --extra-index-url https://amd-agi.github.io/Primus-Turbo/simple/

# Pin a specific version
pip3 install --no-build-isolation "primus-turbo[pytorch]==0.7.0" \
    --extra-index-url https://amd-agi.github.io/Primus-Turbo/simple/
```

> The index currently serves **source distributions (sdist)**, so install compiles HIP kernels locally (needs the ROCm toolchain; supports gfx942 / gfx950). Prebuilt wheels are planned. Keep `--no-build-isolation` so the build uses your preinstalled torch.

#### Install from Source

```bash
git clone https://github.com/AMD-AGI/Primus-Turbo.git
cd Primus-Turbo

# Install build/runtime dependencies first
pip3 install -r requirements.txt

# Default backend: PyTorch
pip3 install --no-build-isolation ".[pytorch]"

# JAX backend
PRIMUS_TURBO_FRAMEWORK="JAX" pip3 install --no-build-isolation ".[jax]"
```

#### Install from GitHub URL (without cloning)

```bash
# Install from default branch
pip3 install --no-build-isolation "git+https://github.com/AMD-AGI/Primus-Turbo.git"

# Install from a specific branch
pip3 install --no-build-isolation "git+https://github.com/AMD-AGI/Primus-Turbo.git@main"
```

> Note:
> - `".[pytorch]"` / `".[jax]"` means install from current local repo with extras.
> - Extras select Python dependencies. Source compilation target is controlled by `PRIMUS_TURBO_FRAMEWORK`.

### 2. Development

For contributors, use editable mode (`-e`) so that code changes take effect immediately without reinstalling.

```bash
git clone https://github.com/AMD-AGI/Primus-Turbo.git
cd Primus-Turbo

pip3 install -r requirements.txt
pip3 install --no-build-isolation -e ".[pytorch]" -v

# (Optional) Set GPU_ARCHS environment variable to specify target AMD GPU architectures.
GPU_ARCHS="gfx942;gfx950" pip3 install --no-build-isolation -e ".[pytorch]" -v

# (Optional) Set PRIMUS_TURBO_FRAMEWORK to compile for a specific framework.
# Supported values: PYTORCH (default), JAX.
# For example, to compile for JAX:
PRIMUS_TURBO_FRAMEWORK="JAX" pip3 install --no-build-isolation -e ".[jax]" -v

# (Optional) ccache/sccache are auto-detected on PATH to speed up incremental rebuilds.
# Just install ccache or sccache and the build will use it automatically.
```

See [Environment variables](./docs/env.md) for every build-time and runtime variable Primus-Turbo reads.

### 3. Testing

**Option 1: Single-process mode (slow but simple)**
```bash
pytest tests/pytorch/    # run all PyTorch tests
pytest tests/jax/        # run all JAX tests
```

**Option 2: Multi-process mode (faster)**
```bash
# PyTorch tests
## single-GPU tests (parallel)
pytest tests/pytorch/ -n 8
## deterministic tests (parallel)
pytest tests/pytorch/ -n 8 --deterministic-only
## multi-GPU tests
pytest tests/pytorch/ --dist-only

# JAX tests
## single-GPU tests (parallel)
pytest tests/jax/ -n 8
## multi-GPU tests
pytest tests/jax/ --dist-only
```

### 4. Packaging

`pip` installation behavior:
1. Use a compatible wheel (`.whl`) if available.
2. Fall back to source distribution (`sdist`, `.tar.gz`) when no wheel matches.

Artifact roles:
- **wheel**: prebuilt binary package, fast install, no local C++/HIP build.
- **sdist**: source package, slower install, requires local toolchain, fallback path.

#### Build artifacts
```bash
# Build wheel (binary distribution)
python3 -m build --wheel --no-isolation

# Build sdist (source distribution)
python3 -m build --sdist --no-isolation
```

#### Verify wheel install
```bash
pip3 install --no-build-isolation ./dist/primus_turbo-XXX.whl
```

#### Verify source fallback install
```bash
pip3 install --no-build-isolation ./dist/primus_turbo-XXX.tar.gz
```

> Tip:
> Run import checks outside the source tree (for example under `/tmp`) to avoid importing local source files by accident.

### 5. Minimal Example
```python
import torch
import primus_turbo.pytorch as turbo

dtype = torch.bfloat16
device = "cuda:0"

a = torch.randn((128, 256), dtype=dtype, device=device)
b = torch.randn((256, 512), dtype=dtype, device=device)
c = turbo.ops.gemm(a, b)

print(c)
print(c.shape)
```

## 💡 Example
See [Examples](./docs/examples.md) for usage examples.


## 📊 Performance
See [Benchmarks](./benchmark/README.md) for detailed performance results and comparisons.

## 📍 Roadmap
[Roadmap: Primus-Turbo Roadmap H1 2027](https://github.com/AMD-AGI/Primus-Turbo/issues/682) · past: [H1 2026](https://github.com/AMD-AGI/Primus-Turbo/issues/211), [H2 2025](https://github.com/AMD-AGI/Primus-Turbo/issues/101)

---

## 🌐 Primus Ecosystem

Primus-Turbo is part of a comprehensive stack for large-model training on AMD GPUs:

### 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                   Primus-SaFE                       │
│         (Stability & Platform Layer)                │
│   Cluster Management | Fault Tolerance | Scheduling │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│                   Primus-LM                         │
│              (Training Framework)                   │
│    Megatron | TorchTitan | Unified CLI | Workflows  │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│                  Primus-Turbo                       │
│           (High-Performance Operators)              │
│  Attention | GEMM | GroupedGEMM | MoE | DeepEP      │
│  MegaMoE | FP8/MXFP8/MXFP4 | AITER | CK | FlyDSL    │
└─────────────────────────────────────────────────────┘
```

### 📦 Component Details

| Component | Role | Key Features | Repository |
|-----------|------|--------------|------------|
| **Primus (Primus-LM)** | Training framework | Multi-backend training (Megatron, TorchTitan, MaxText), unified CLI, projection and tuning agent, MegaMoE integration in Megatron recipes | [Primus](https://github.com/AMD-AGI/Primus) |
| **Primus-Turbo** | Performance layer | FlashAttention-class kernels, GEMM / GroupedGEMM (BF16, FP8, MXFP8, MXFP4), **MegaMoE** (BF16 + MXFP8, GPT-OSS shapes/biases), DeepEP, fused GroupedMLP; backends CK, hipBLASLt, AITER, Triton, FlyDSL | [This repo](https://github.com/AMD-AGI/Primus-Turbo) |
| **Primus-SaFE** | Platform layer | Cluster sanity checks, topology-aware scheduling, fault tolerance | [Primus-SaFE](https://github.com/AMD-AGI/Primus-SaFE) |

### 🔗 How They Work Together

1. **Primus-LM** provides the training framework and workflow orchestration.
2. **Primus-Turbo** supplies the optimized compute kernels (for example MegaMoE, grouped GEMM, attention, and low-precision GEMMs) that Primus recipes call into.
3. **Primus-SaFE** ensures stability and efficient resource utilization at scale.

This separation of concerns allows each component to evolve independently while staying integrated through pinned versions in Primus training images.

## 🙏 Acknowledgements

Primus-Turbo builds on excellent open-source work from the wider community. We especially thank:

- [**FlyDSL**](https://github.com/ROCm/FlyDSL) — a Flexible Layout Python DSL and MLIR compiler stack for authoring high-performance AMD GPU kernels. Many of our kernels (GEMM, GroupedGEMM, Attention, MoE) are built with FlyDSL; those files carry FlyDSL attribution and remain under Apache-2.0 — see `LICENSE` and `LICENSE-APACHE`. We thank the FlyDSL team for their close collaboration and support.
- [**AITER**](https://github.com/ROCm/aiter) — AI Tensor Engine for ROCm, providing high-performance operator backends (e.g. FlashAttention, FP8) that Primus-Turbo integrates.
- [**tritonBLAS**](https://github.com/ROCm/tritonBLAS) — high-quality Triton GEMM kernels for AMD GPUs. Our persistent BF16/FP16 and FP8 GEMM kernels are adapted from it.
- [**Triton**](https://github.com/ROCm/triton) — our Triton attention kernel is adapted from the AMD performance kernels in `python/perf-kernels/flash-attention.py`, which implement the FlashAttention v2 algorithm by Tri Dao.
- [**Triton-distributed**](https://github.com/ByteDance-Seed/Triton-distributed) — a distributed compiler for computation-communication overlapping. Our MegaMoE comm-compute fused kernels reference its overlapping-kernel design.
- [**DeepGEMM**](https://github.com/deepseek-ai/DeepGEMM) — a clean and efficient FP8/BF16 GEMM library. Our MegaMoE barrier and symmetric-heap layout designs reference it.
- [**NVIDIA TransformerEngine**](https://github.com/NVIDIA/TransformerEngine) — our Triton MoE permute/unpermute kernels are adapted from TransformerEngine. That file remains under Apache-2.0 and carries NVIDIA attribution — see `LICENSE` and `LICENSE-APACHE`.
- [**NVIDIA Megatron-LM**](https://github.com/NVIDIA/Megatron-LM) — parts of our MoE token permutation and dispatch layer are adapted from Megatron-LM. Those files carry NVIDIA attribution and remain under the 3-clause BSD license — see `LICENSE`.

## 📜 License

Primus-Turbo is licensed under the MIT License.

© 2025 Advanced Micro Devices, Inc. All rights reserved.
