# Primus-Turbo

[![Primus-Turbo-CI](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml)
[![Primus-Turbo-Benchmark](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/benchmark.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/benchmark.yaml)
[![Latest Release](https://img.shields.io/github/v/release/AMD-AGI/Primus-Turbo?label=latest%20release)](https://github.com/AMD-AGI/Primus-Turbo/releases/latest)

**Primus-Turbo** is a library of high-performance operators for training large models on AMD GPUs. It is built on ROCm and gives PyTorch (and, in progress, JAX) faster GEMM, attention, MoE, low-precision and communication kernels, each with forward and backward.

[Quick Start](#-quick-start) | [What's Inside](#-whats-inside) | [What's New](#-whats-new) | [Documentation](#-documentation) | [Primus Ecosystem](#-primus-ecosystem)

<p align="center">
  <img src="docs/images/Primus-Turbo-Architecture.png" width="500"/>
</p>

## 📦 Quick Start

### Requirements

| | |
|---|---|
| GPU | MI300X / MI325X (gfx942), MI350X / MI355X (gfx950), MI455X (gfx1250) |
| Software | ROCm >= 7.0, Python >= 3.10, PyTorch >= 2.6.0 with ROCm support |
| Required packages | [FlyDSL](https://github.com/ROCm/FlyDSL), and [AITER](https://github.com/ROCm/aiter) for some operators (FlashAttention, FP8) |
| Optional | rocSHMEM, for internode [DeepEP](./docs/features/deep_ep.md) only ([install guide](./docs/install_dependencies.md)) |

### Install

The simplest way is the pre-built image from [Docker Hub](https://hub.docker.com/r/rocm/primus/tags), which already contains Primus-Turbo and its dependencies:

```bash
docker pull rocm/primus:v26.8
```

To install into an environment that already has ROCm PyTorch (for example the [`rocm/pytorch`](https://hub.docker.com/r/rocm/pytorch) image):

```bash
pip3 install "amd-aiter @ git+https://github.com/ROCm/aiter.git@v0.1.24.post1"
pip3 install --no-build-isolation "primus-turbo[pytorch]" \
    --extra-index-url https://amd-agi.github.io/Primus-Turbo/simple/
```

Keep `--no-build-isolation`: the install compiles against the PyTorch you already have and does not install PyTorch for you.

Installing from source, the JAX backend, editable installs, tests and packaging are covered in the **[installation and development guide](./docs/install.md)**.

### Use

```python
import torch
import primus_turbo.pytorch as turbo

a = torch.randn((128, 256), dtype=torch.bfloat16, device="cuda:0")
b = torch.randn((256, 512), dtype=torch.bfloat16, device="cuda:0")
c = turbo.ops.gemm(a, b)  # [128, 512]
```

More operators, modules, FP8 / MXFP4 and backend selection are shown in the [examples](./docs/examples.md).

## 🔍 What's Inside

| Area | What you get |
|---|---|
| GEMM | Dense GEMM in BF16 / FP16, FP8 (tensorwise, rowwise, blockwise, MXFP8) and MXFP4 |
| Grouped GEMM | Per-expert GEMM and fused MLP for MoE, in BF16, FP8 and MXFP4 |
| Attention | Flash attention (fixed and variable length, FP8, MLA, sparse MLA), flex attention, and context-parallel attention with the collective fused into the kernel |
| MoE | Routing, permute / unpermute, [DeepEP](./docs/features/deep_ep.md) and ZeroEP dispatch / combine, and the fused [MegaMoE](./docs/features/mega_moe.md) layer |
| Low precision | FP8 and [MXFP4](./docs/features/mxfp4.md) quantization, with the transposed variants that backward needs |
| Communication | [Fused collective GEMM](./docs/features/fused_collective_gemm.md) (GEMM with all-to-all, all-gather or reduce-scatter in one launch) and FP8 all-to-all |
| Other | RMSNorm, SwiGLU / GEGLU, RoPE, DiT block ops, cross entropy |

The full list of operators, modules, precisions and kernel backends per GPU is in **[Scope and Supported Operators](./docs/supported_ops.md)**.

## 🚀 What's New

| Date | Update | Result |
|---|---|---|
| 2026/12/07 | **ZeroEP on MI455X**: MoE dispatch and combine on the SDMA copy engines ([#769](https://github.com/AMD-AGI/Primus-Turbo/pull/769)) | 2.45× faster than DeepEP on a dispatch + combine round trip (geomean) |
| 2026/12/02 | **[Flex attention](./docs/flex_attention.md) on MI300X / MI355X**: `score_mod` / `mask_mod` without `torch.compile` ([#564](https://github.com/AMD-AGI/Primus-Turbo/pull/564)) | 1.9–3.1× faster than `torch.compile(flex_attention)` on MI300X |
| 2026/12/01 | **Muse Spark attention on MI455X**: head dim 64 and the causal sliding window ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)) | +42.4% tokens/s over Transformer Engine attention |
| 2026/12/01 | **MXFP8 training on MI455X**: FP8 GEMM, grouped GEMM and MegaMoE ([#738](https://github.com/AMD-AGI/Primus-Turbo/pull/738)) | +33.5% tokens/s over BF16 on a DeepSeek-V3 proxy |
| 2026/11/28 | **Ulysses all-to-all fused into attention on MI355X**: `ulysses_mega_attn` ([#708](https://github.com/AMD-AGI/Primus-Turbo/pull/708)) | 1.10–1.21× faster forward + backward than RCCL all-to-alls |
| 2026/11/28 | **MLA attention on MI355X**: DeepSeek-V3 / Kimi-K2 head dims in `flash_attn_func` ([#707](https://github.com/AMD-AGI/Primus-Turbo/pull/707)) | |
| 2026/11/26 | **All-gather-KV context parallelism fused into attention on MI355X**: `flash_attn_agkv_func` ([#696](https://github.com/AMD-AGI/Primus-Turbo/pull/696)) | 1.09–1.34× faster than RCCL collectives around the same attention |
| 2026/11/18 | **Release [v0.7.0](https://github.com/AMD-AGI/Primus-Turbo/releases/tag/v0.7.0)**: MoE training on MI455X ([CHANGELOG](./CHANGELOG.md#v070--20261118)) | |

The details of each update, and every earlier one, are in the **[history](./docs/history.md)**.

## 📚 Documentation

| Topic | Where |
|---|---|
| Installation, development, tests, packaging | [docs/install.md](./docs/install.md) |
| Usage examples | [docs/examples.md](./docs/examples.md) |
| Supported operators and backends | [docs/supported_ops.md](./docs/supported_ops.md) |
| Feature guides | [DeepEP](./docs/features/deep_ep.md), [MegaMoE](./docs/features/mega_moe.md), [MXFP4](./docs/features/mxfp4.md), [fused collective GEMM](./docs/features/fused_collective_gemm.md), [flex attention](./docs/flex_attention.md) |
| Environment variables | [docs/env.md](./docs/env.md) |
| Benchmarks | [benchmark/README.md](./benchmark/README.md) |
| Releases | [CHANGELOG](./CHANGELOG.md), [history](./docs/history.md) |
| Roadmap | [H1 2027](https://github.com/AMD-AGI/Primus-Turbo/issues/682) (past: [H1 2026](https://github.com/AMD-AGI/Primus-Turbo/issues/211), [H2 2025](https://github.com/AMD-AGI/Primus-Turbo/issues/101)) |
| Contributing | [CONTRIBUTING.md](./CONTRIBUTING.md) |

## 🌐 Primus Ecosystem

Primus-Turbo is the operator layer of a three-part stack for training large models on AMD GPUs. Primus training images pin a matching version of each part.

| Component | Layer | Role |
|---|---|---|
| [Primus-SaFE](https://github.com/AMD-AGI/Primus-SaFE) | Platform | Cluster checks, topology-aware scheduling, fault tolerance |
| [Primus-LM](https://github.com/AMD-AGI/Primus) | Training framework | Megatron, TorchTitan and MaxText backends behind one CLI; its recipes call into Primus-Turbo |
| **Primus-Turbo** (this repo) | Operators | The kernels described above |

## 🙏 Acknowledgements

Primus-Turbo builds on [FlyDSL](https://github.com/ROCm/FlyDSL), [AITER](https://github.com/ROCm/aiter), [tritonBLAS](https://github.com/ROCm/tritonBLAS), [Triton](https://github.com/ROCm/triton), [Triton-distributed](https://github.com/ByteDance-Seed/Triton-distributed), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [NVIDIA TransformerEngine](https://github.com/NVIDIA/TransformerEngine) and [NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM). What each one contributes, and the attribution of the files adapted from them, is in [docs/acknowledgements.md](./docs/acknowledgements.md).

## 📜 License

Primus-Turbo is licensed under the MIT License; files adapted from other projects keep their own licenses, see `LICENSE` and `LICENSE-APACHE`.

© 2025 Advanced Micro Devices, Inc. All rights reserved.
