# Primus-Turbo

[![Primus-Turbo-CI](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml)

**Primus-Turbo** is a high-performance operator library for large-scale model training on AMD GPUs,
built and optimized for the ROCm platform. It provides the training operators that frameworks call:
the core compute operators, kernels that fuse several steps of a layer into one launch, low-precision
computation, and kernels that overlap communication with compute. Each operator has several kernel
backends, Primus-Turbo's own kernels and libraries such as hipBLASLt and Composable Kernel, and picks
one per call.

> **This branch** rebuilds how kernels are organized, built and tested, and carries only the operators
> that prove it: dense GEMM, grouped GEMM and their quantizers. Attention, MoE and communication
> operators are on [`main`](https://github.com/AMD-AGI/Primus-Turbo/tree/main), not here. What
> follows describes the code of this branch.

```text
  PyTorch                               JAX                                 frameworks
     └──────────────┬────────────────────┘
          Training Operators                                                public API, autograd
          first instances: GEMM · Grouped GEMM
                    │
          Backend dispatch                                                  pin > auto-tune > default
        ┌───────────┴─────────────┐
   Kernel Cells              Library backends
   HIP · FlyDSL · Triton     hipBLASLt · CK · AITER
        └───────────┬─────────────┘
          MI300X (gfx942) · MI355X (gfx950) · MI455X (gfx1250)
```

## Kernel Cell architecture

A kernel of Primus-Turbo's own is a **Kernel Cell**: one directory,
`primus_turbo/kernels/<operator>/<arch>/<cell>/`, that holds its source, manifest, tests, benchmark
and recorded results. The build, the dispatch and the tools find it through its manifest. Dense GEMM
and grouped GEMM are the first two operator families on it.

One call, from the framework to the kernel and its evidence:

```python
y = turbo.ops.grouped_gemm(a, w, group_lens, trans_b=True)   # bf16, MI355X, no setting
```

| Step | What happens |
|---|---|
| Framework | [`pytorch/ops/grouped_gemm.py`](primus_turbo/pytorch/ops/grouped_gemm.py): the public operator and its backward |
| Dispatch | [`pytorch/kernels/grouped_gemm/`](primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_impl.py): the default backend on MI355X is FLYDSL; CK or hipBLASLt takes a shape it does not |
| Cell | [`bf16_nt_grouped_m_flydsl`](primus_turbo/kernels/grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl/manifest.yaml): `src/entry.py` checks the operands and launches the kernel |
| Correctness | `python -m primus_turbo.kernels test grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl`: the same entry against the reference every grouped GEMM is judged by |
| Performance | `python -m primus_turbo.kernels bench grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl`: the same entry, timed beside CK and hipBLASLt |

[Architecture](docs/architecture.md) has the layout, the build and the reasons.

## Quick start

Needs ROCm 7.0 or later, Python 3.10 or later, and a ROCm build of PyTorch 2.6 or later. FlyDSL and
AITER are the packages behind the FLYDSL and AITER backends.

```bash
git clone -b refactor/kernel-cell https://github.com/AMD-AGI/Primus-Turbo.git && cd Primus-Turbo
pip install -r requirements.txt
GPU_ARCHS="gfx950" pip install --no-build-isolation ".[pytorch]"   # default: the GPUs of this machine
```

Editable installs, JAX, wheels and tests: [Install](docs/install.md).

```python
import torch
import primus_turbo.pytorch as turbo

a = torch.randn(4096, 8192, dtype=torch.bfloat16, device="cuda")       # [M, K]
w = torch.randn(2048, 8192, dtype=torch.bfloat16, device="cuda")       # [N, K]
y = turbo.ops.gemm(a, w, trans_b=True)                                  # [M, N]

lens = torch.tensor([1024, 512, 2048, 512], device="cuda")              # rows of each expert
we = torch.randn(4, 2048, 8192, dtype=torch.bfloat16, device="cuda")    # [G, N, K]
ye = turbo.ops.grouped_gemm(a, we, lens, trans_b=True)                  # [M, N]
```

| Operator family | Precisions | MI300X | MI355X | MI455X |
|---|---|:-:|:-:|:-:|
| **Dense GEMM** | BF16 / FP16 / FP32, FP8 (tensorwise, rowwise, blockwise) | ✅ | ✅ | ✅ |
| | MXFP8 | — | ✅ | ✅ |
| | MXFP6, MXFP4 | — | ✅ | — |
| **Grouped GEMM** (one GEMM per expert) | BF16 / FP16, FP8 tensorwise | ✅ | ✅ | ✅ |
| | FP8 rowwise | ✅ | ✅ | — |
| | MXFP8 | — | ✅ | ✅ |

Both families have forward and backward in PyTorch; grouped GEMM also has JAX bindings
(`primus_turbo.jax`). Per operator: [Supported operators](docs/supported_ops.md).

## Work on a kernel

```bash
python -m primus_turbo.kernels list                       # the Cells, from their manifests
python -m primus_turbo.kernels new grouped_gemm/gfx950/<cell> --harness grouped_gemm --backend flydsl --owner <team>
python -m primus_turbo.kernels check                      # manifests, layout, dependencies: no GPU
python -m primus_turbo.kernels test  <kernel id>          # its tests, against the reference of its harness
python -m primus_turbo.kernels bench <kernel id> --record # its benchmark, beside its baselines
python -m primus_turbo.kernels evidence                   # which Cells have passing records for their source
```

One shape, without writing a script:

```bash
# which tuned configuration the shape runs (no GPU), then the check and the time
python -m primus_turbo.kernels explain grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl g=32 n=6144 k=6144 m=16384
python -m primus_turbo.kernels run     grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl g=32 n=6144 k=6144 m=16384 --bench
```

The rules a Cell keeps: [`primus_turbo/kernels/README.md`](primus_turbo/kernels/README.md). The GEMMs of whole models
through the public operators: [`benchmark/`](benchmark/README.md).

## Layout

```text
primus_turbo/
  pytorch/   jax/      # public operators, autograd, backend dispatch, framework bindings (C++)
  kernels/             # Kernel Cells: <operator>/<arch>/<cell>/, and each operator's harness
  common/              # components several kernels are built from, and package utilities
  capabilities.py      # what an installed Primus-Turbo has, for other repositories to ask
tools/  setup.py       # build: compiles what the manifests of Cells and components list
tests/                 # public operators and tooling; a Cell's own tests are in the Cell
benchmark/             # model shapes through the public operators
docs/                  # usage, architecture, install, environment variables
agent/                 # skills for coding agents: develop, review, optimize a kernel
```

## Documentation

- [Install and build](docs/install.md) · [Environment variables](docs/env.md)
- [Dense GEMM](docs/operators/gemm.md) · [Grouped GEMM](docs/operators/grouped_gemm.md) ·
  [MXFP4](docs/features/mxfp4.md) · [Supported operators](docs/supported_ops.md)
- [Architecture](docs/architecture.md) · [Kernel Cell rules](primus_turbo/kernels/README.md) ·
  [Components](primus_turbo/common/README.md)
- [Contributing](CONTRIBUTING.md) · [History](docs/history.md) · [Acknowledgements](docs/acknowledgements.md)

## License

MIT, see [LICENSE](LICENSE); files adapted from other projects keep their license and are listed there.
