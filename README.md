# Primus-Turbo

[![Primus-Turbo-CI](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml)
[![Primus-Turbo-Benchmark](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/benchmark.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/benchmark.yaml)
[![Latest Release](https://img.shields.io/github/v/release/AMD-AGI/Primus-Turbo?label=latest%20release)](https://github.com/AMD-AGI/Primus-Turbo/releases/latest)

[What's Primus-Turbo?](#-whats-primus-turbo) | [What's Inside](#-whats-inside) | [What's New](#-whats-new) | [Quick Start](#-quick-start) | [Documentation](#-documentation) | [Primus Ecosystem](#-primus-ecosystem) | [Acknowledgements](#-acknowledgements) | [License](#-license)

## 🔍 What's Primus-Turbo?

**Primus-Turbo** is a high-performance acceleration library dedicated to large-scale model training on AMD GPUs. Built and optimized for the AMD ROCm platform, it covers the full training stack — including core compute operators (GEMM, Attention, GroupedGEMM), communication primitives ([DeepEP](./docs/features/deep_ep.md)), fused MoE layers ([MegaMoE](./docs/features/mega_moe.md)), low-precision computation (FP8, [MXFP4](./docs/features/mxfp4.md)), and compute–communication overlap kernels.

<p align="center">
  <img src="docs/images/Primus-Turbo-Architecture.svg" width="820" alt="Primus-Turbo architecture: PyTorch and JAX frontends, training operators, backend dispatch, kernel backends and supported GPUs"/>
</p>

Each operator registers several kernel backends, either Primus-Turbo's own kernels (HIP C++, FlyDSL, Triton, Gluon) or the hipBLASLt, CK, AITER and HipKittens libraries, and picks one per call: the backend set in code or with `PRIMUS_TURBO_*_BACKEND`, the fastest one under [AutoTune](./docs/examples.md#5-backend-and-autotune), or the default, falling back when a backend can't handle the input. `PRIMUS_TURBO_DISPATCH_REPORT` records which backend ran for each shape and why ([dispatch diagnostics](./docs/env.md#dispatch-diagnostics)).

## 🧩 What's Inside

| Area | What you get |
|---|---|
| GEMM | Dense GEMM in BF16 / FP16, FP8 (tensorwise, rowwise, blockwise, MXFP8), MXFP4 and MXFP6; `Linear` and `Float8Linear` layers; a fused MXFP4 MLP |
| Grouped GEMM | Per-expert GEMM for MoE with a variable-K weight-gradient kernel, and expert MLPs with SwiGLU / GeGLU fused in; BF16, FP8, MXFP8 and MXFP4 |
| Attention | Flash attention (fixed and variable length, FP8, MLA head dims), sparse MLA, [flex attention](./docs/flex_attention.md) with custom score and mask functions, and ring + all-to-all context parallelism |
| MoE & expert parallel | Top-k routing, permute / unpermute, expert-parallel dispatch / combine on [DeepEP](./docs/features/deep_ep.md) or ZeroEP (SDMA engines), and the fused [MegaMoE](./docs/features/mega_moe.md) layer |
| Comm–compute overlap | Async-TP GEMMs, [fused collective GEMM](./docs/features/fused_collective_gemm.md) (GEMM with all-to-all, all-gather or reduce-scatter in one launch), FP8 all-to-all, and context-parallel attention with the all-gather-KV or Ulysses collectives inside the kernel |
| Norm · Act · RoPE · Loss | RMSNorm (with residual), SwiGLU / GeGLU scaled by routing probabilities, fused QKV RMSNorm + RoPE, DiT block ops, and [cross entropy](./docs/cross_entropy.md) |
| Low precision | FP8, MXFP8 and [MXFP4](./docs/features/mxfp4.md) quantization with the transposed copies backward needs, per-expert variants that can fuse the [MoE gather](./docs/moe_gather_quantization.md), and MXFP4 weight de-oscillation |

**JAX** (`primus_turbo.jax.lax`) covers grouped GEMM (BF16 / FP8), RMSNorm, FP8 quantization, and DeepEP dispatch / combine with permute, for MaxText MoE training. Optimizers are not covered yet.

Every operator's precisions, per-GPU support and kernel backends are in **[Scope and Supported Operators](./docs/supported_ops.md)**.

## 🚀 What's New

**Latest release · [v0.8.0](https://github.com/AMD-AGI/Primus-Turbo/releases/tag/v0.8.0) · December 8, 2026.** Adds [fused collective GEMM](./docs/features/fused_collective_gemm.md) and collective-fused attention on MI355X, MXFP8 training, Muse Spark attention and ZeroEP on MI455X, [flex attention](./docs/flex_attention.md), fused DiT block ops for FLUX and Wan, and grouped GEMM and DeepEP for JAX MaxText MoE training.

- **[2026/12/29]** 🔥 **Mega MoE for Muse Spark on MI455X (gfx1250)** — a post-norm stage2 (`fused_mega_moe_stage2(post_norm_weight=...)`) applies the routing weight after a per-expert RMSNorm, with FlyDSL backward kernels for Muse Spark's norm regions and expert SwiGLU and head dim 96 / varlen FlyDSL attention for its vision tower ([#819](https://github.com/AMD-AGI/Primus-Turbo/pull/819), [#896](https://github.com/AMD-AGI/Primus-Turbo/pull/896), [#919](https://github.com/AMD-AGI/Primus-Turbo/pull/919), [MegaMoE](./docs/features/mega_moe.md)).
- **[2026/12/29]** 🔥 **In-kernel expert balance for the BF16 MegaMoE on MI455X (gfx1250)** — `fused_mega_moe(..., balance=BalanceConfig(...))` lends the busiest ranks' hot experts to weight slots on other GPUs inside the Mega MoE launch, +10.22% tokens/s/GPU on a skew-routed DeepSeek-V3 proxy on 4× MI455X; off by default ([#855](https://github.com/AMD-AGI/Primus-Turbo/pull/855), [MegaMoE](./docs/features/mega_moe.md)).
- **[2026/12/22]** 🔥 **Grouped GEMM for replicated experts** — `grouped_gemm` takes up to four weight tensors (local experts and replica slots) in one launch, each with its own `main_grad`, for dynamic expert replication in MoE training. Triton on every GPU; the gfx1250 FlyDSL kernels follow ([#675](https://github.com/AMD-AGI/Primus-Turbo/pull/675)).
- **[2026/12/17–12/22]** 🔥 **Zero: collectives and collective GEMMs on the copy engines of MI455X (gfx1250)** — all-gather, reduce-scatter, all-reduce and all-to-all move on SDMA and leave the CUs to the GEMM; fused with their GEMMs they are 1.33–1.79× faster than RCCL then hipBLASLt on 4× MI455X ([#853](https://github.com/AMD-AGI/Primus-Turbo/pull/853), [#854](https://github.com/AMD-AGI/Primus-Turbo/pull/854), [#858](https://github.com/AMD-AGI/Primus-Turbo/pull/858), [Zero](./docs/features/zero.md)).
- **[2026/12/17–12/22]** 🔥 **MXFP6 MLP on MI355X (gfx950)** — `mlp_fp6` runs a feed-forward block on MXFP6 GEMMs with the bias and GELU folded into the packer, on an opt-in `FLYDSL_HYBRID` backend with MXFP4 backward directions ([#869](https://github.com/AMD-AGI/Primus-Turbo/pull/869), [#842](https://github.com/AMD-AGI/Primus-Turbo/pull/842), [#841](https://github.com/AMD-AGI/Primus-Turbo/pull/841)).
- **[2026/12/17–12/18]** 🔥 **Fused DiT AdaLN ops on MI355X (gfx950)** — `ln_modulate` for the Megatron `[S, B, H]` layout, AdaLN modulation GEMMs for micro-batches up to 64, and `linear_qk_norm_rope` with the QKV bias gradient fused into the norm backward ([#818](https://github.com/AMD-AGI/Primus-Turbo/pull/818), [#817](https://github.com/AMD-AGI/Primus-Turbo/pull/817), [#801](https://github.com/AMD-AGI/Primus-Turbo/pull/801)).
- **[2026/12/16]** 🔥 **MegaMoE on MI455X for Kimi K3.1 and MiniMax-M3** — SiTU and swigluoai expert activations, forward and backward ([#830](https://github.com/AMD-AGI/Primus-Turbo/pull/830), [MegaMoE](./docs/features/mega_moe.md)).
- **[2026/12/11]** 🔥 **FlyDSL BF16 GEMM on MI455X (gfx1250)** — an NT forward backend auto-tune can pick over hipBLASLt. The default stays hipBLASLt ([#816](https://github.com/AMD-AGI/Primus-Turbo/pull/816)).

[Release changelog](./CHANGELOG.md#v080--20261208) · [Full update history](./docs/history.md)

## 📦 Quick Start

### Requirements

| | |
|---|---|
| GPU | MI300X / MI325X (gfx942), MI350X / MI355X (gfx950), MI455X (gfx1250). See [AMD GPU architectures](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html#supported-gpus) to find yours. |
| Software | ROCm >= 7.0, Python >= 3.10, PyTorch >= 2.6.0 with ROCm support |
| Required packages | [FlyDSL](https://github.com/ROCm/FlyDSL), the kernel backend for GEMM / GroupedGEMM / Attention / MoE; [AITER](https://github.com/ROCm/aiter) for some operators (FlashAttention, FP8) |
| Optional | rocSHMEM, only for internode [DeepEP](./docs/features/deep_ep.md) ([install guide](./docs/install_dependencies.md)) |

### Install

**Docker (recommended).** Start from the pre-built images on [Docker Hub](https://hub.docker.com/r/rocm/primus/tags), or from the official [`rocm/pytorch`](https://hub.docker.com/r/rocm/pytorch) image:

```bash
docker pull rocm/primus:v26.8                 # PyTorch ecosystem
docker pull rocm/jax-training:maxtext-v26.8   # JAX ecosystem
```

**pip, from the prebuilt index.** Run this in an environment that already has ROCm PyTorch:

```bash
pip3 install "amd-aiter @ git+https://github.com/ROCm/aiter.git@v0.1.31.post1"
pip3 install --no-build-isolation "primus-turbo[pytorch]" \
    --extra-index-url https://amd-agi.github.io/Primus-Turbo/simple/
# Pin a version with "primus-turbo[pytorch]==0.8.0"
```

> [!IMPORTANT]
> Keep `--no-build-isolation`. Primus-Turbo builds against the torch you already have and never installs torch itself; without the flag, `pip` would pull a non-ROCm torch.
>
> The index currently serves source distributions only, so the install compiles HIP kernels locally (needs the ROCm toolchain; gfx942 / gfx950). Prebuilt wheels are planned.

Installing from source, the JAX backend, editable installs, tests and packaging are covered in the **[installation and development guide](./docs/install.md)**.

### Use

```python
import torch
import primus_turbo.pytorch as turbo

a = torch.randn((128, 256), dtype=torch.bfloat16, device="cuda:0")
b = torch.randn((256, 512), dtype=torch.bfloat16, device="cuda:0")
c = turbo.ops.gemm(a, b)  # shape [128, 512]
```

More operators, modules and low-precision usage are in the [examples](./docs/examples.md).

## 📚 Documentation

| Topic | Link |
|---|---|
| Installation, development, tests, packaging | [Installation and development guide](./docs/install.md) |
| Operators, modules, precisions and backends | [Scope and Supported Operators](./docs/supported_ops.md) |
| Usage examples | [Examples](./docs/examples.md) |
| Feature guides | [DeepEP](./docs/features/deep_ep.md), [MegaMoE](./docs/features/mega_moe.md), [MXFP4](./docs/features/mxfp4.md), [Fused collective GEMM](./docs/features/fused_collective_gemm.md), [Batch-invariant FP32 GEMM](./docs/features/gemm_fp32_batch_invariant.md), [Flex attention](./docs/flex_attention.md) |
| Build and runtime configuration | [Environment variables](./docs/env.md), [Install rocSHMEM](./docs/install_dependencies.md) |
| Performance | [Benchmarks](./benchmark/README.md) |
| Releases | [History](./docs/history.md), [CHANGELOG](./CHANGELOG.md) |
| Plans | [Roadmap H1 2027](https://github.com/AMD-AGI/Primus-Turbo/issues/682) (past: [H1 2026](https://github.com/AMD-AGI/Primus-Turbo/issues/211), [H2 2025](https://github.com/AMD-AGI/Primus-Turbo/issues/101)) |
| Contributing | [CONTRIBUTING](./CONTRIBUTING.md) |

## 🌐 Primus Ecosystem

Primus-Turbo is the operator layer of the Primus stack for large-model training on AMD GPUs. The components evolve on their own and are integrated through pinned versions in the Primus training images.

| Component | Role | Key features |
|---|---|---|
| [**Primus (Primus-LM)**](https://github.com/AMD-AGI/Primus) | Training framework and workflow orchestration | Multi-backend training (Megatron, TorchTitan, MaxText), unified CLI, projection and tuning agent, MegaMoE in Megatron recipes |
| [**Primus-Turbo**](https://github.com/AMD-AGI/Primus-Turbo) | Performance layer that Primus recipes call into | FlashAttention-class kernels, GEMM / GroupedGEMM (BF16, FP8, MXFP8, MXFP4), MegaMoE (BF16 + MXFP8, GPT-OSS shapes and biases), DeepEP and ZeroEP, fused GroupedMLP |
| [**Primus-SaFE**](https://github.com/AMD-AGI/Primus-SaFE) | Stability and resource utilization at scale | Cluster sanity checks, topology-aware scheduling, fault tolerance |

## 🙏 Acknowledgements

Primus-Turbo builds on [FlyDSL](https://github.com/ROCm/FlyDSL), [AITER](https://github.com/ROCm/aiter), [tritonBLAS](https://github.com/ROCm/tritonBLAS), [Triton](https://github.com/ROCm/triton), [Triton-distributed](https://github.com/ByteDance-Seed/Triton-distributed), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [NVIDIA TransformerEngine](https://github.com/NVIDIA/TransformerEngine) and [NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM). What each one contributes, and the attribution of the files adapted from them, is in [docs/acknowledgements.md](./docs/acknowledgements.md).

## 📜 License

Primus-Turbo is licensed under the MIT License. Files adapted from the projects above keep their original licenses; see [`LICENSE`](./LICENSE) and [`LICENSE-APACHE`](./LICENSE-APACHE).

© 2025 Advanced Micro Devices, Inc. All rights reserved.
