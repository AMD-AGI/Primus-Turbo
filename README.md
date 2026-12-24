# Primus-Turbo

[![Primus-Turbo-CI](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml/badge.svg)](https://github.com/AMD-AGI/Primus-Turbo/actions/workflows/ci.yaml)

GEMM kernels for training large models on AMD GPUs (MI300X `gfx942`, MI355X `gfx950`, MI455X
`gfx1250`), behind two operator families:

| Family | Computes | Precisions |
|---|---|---|
| **Dense GEMM** | `out = op(a) @ op(b)` | BF16 / FP16 / FP32, FP8 (tensorwise, rowwise, blockwise), MXFP8, MXFP6, MXFP4 |
| **Grouped GEMM** | one GEMM per group (expert) in one launch, forward and both gradients | BF16 / FP16, FP8 (tensorwise, rowwise, blockwise), MXFP8, MXFP4 |

Both have autograd, PyTorch bindings (`primus_turbo.pytorch`), and the quantizers their low-precision
forms need; grouped GEMM also has JAX bindings (`primus_turbo.jax`). What runs on which GPU is in
[Supported operators](docs/supported_ops.md).

## Three ways in

### 1. Call an operator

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

Usage, low-precision configs and backend selection: [Dense GEMM](docs/operators/gemm.md),
[Grouped GEMM](docs/operators/grouped_gemm.md). Install: [docs/install.md](docs/install.md).

### 2. Write or change a kernel

A kernel is a **Kernel Cell**: one directory, `primus_turbo/kernels/<operator>/<arch>/<cell>/`, with
its implementation, manifest, tests, benchmark and recorded results. A new Cell edits nothing outside
its directory.

```bash
python -m primus_turbo.kernels list                       # the Cells, from their manifests
python -m primus_turbo.kernels new grouped_gemm/gfx950/<cell> --harness grouped_gemm --backend flydsl --owner <team>
python -m primus_turbo.kernels check                      # manifests, layout, dependencies: no GPU
python -m primus_turbo.kernels test  <kernel id>          # its tests, against the reference of its harness
python -m primus_turbo.kernels bench <kernel id> --record # its benchmark, beside its baselines
python -m primus_turbo.kernels evidence                   # which Cells have passing records for their source
```

Rules: [`primus_turbo/kernels/README.md`](primus_turbo/kernels/README.md). How the pieces fit:
[Architecture](docs/architecture.md).

### 3. Check the performance of one shape

```bash
# which tuned configuration a shape runs, and where that changes along one dimension
python -m primus_turbo.kernels explain grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl g=32 n=6144 k=6144 m=16384
python -m primus_turbo.kernels explain grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl g=32 n=6144 k=6144 m=4096:65536

# check that shape against the reference and time it beside the Cell's baselines
python -m primus_turbo.kernels run grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl g=32 n=6144 k=6144 m=16384 --bench
```

Every record names the Cell, the shape, the configuration, the source hash and the command that
reproduces it. The shapes of whole models through the public operators:
[`benchmark/`](benchmark/README.md).

## Layout

```text
primus_turbo/
  pytorch/   jax/      # public operators, autograd, backend dispatch, framework bindings (C++)
  kernels/             # Kernel Cells: <operator>/<arch>/<cell>/, and each operator's harness
  common/              # components several Cells are built from, and package utilities
  flydsl/   triton/    # kernels that are not Cells yet (see Architecture)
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
