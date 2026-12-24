# Dense GEMM kernels

The kernels that compute `out[m, n] = op(a) @ op(b)` for one pair of matrices, in every operand format
(bf16, fp16, fp32, FP8, MX formats). Not here: grouped GEMM, and GEMMs fused with communication or an
activation; each is an operator of its own.

This directory is for people who write kernels. To call the GEMM, see
[`docs/operators/gemm.md`](../../../docs/operators/gemm.md).

## Layout

```text
gemm/<gfx ID>/<cell>/     # Cells written for one architecture
gemm/generic/<cell>/      # Cells whose source fits several; the manifest names them
gemm/_harness/            # the contracts the Cells implement and are judged by
```

## Finding a kernel

```bash
python -m primus_turbo.kernels list --operator gemm [--arch gfx950] [--json]
```

This reads the manifests, which are the only place where a kernel's precision, layout, shapes and backend
are stated. A new Cell shows up by itself: nothing in this file or above it is edited.

## Contract

A Cell implements one harness: its call signature, operand layouts, reference result, tolerances and
timing. The manifest names it with `harness`, by default `gemm`. They are the `gemm*.py` modules of
[`_harness/`](_harness/__init__.py); each module's docstring is the contract.

## Direct Kernel Invocation

```python
import torch
from primus_turbo import kernels

a = torch.randn(512, 768, dtype=torch.bfloat16, device="cuda")  # [m, k]
b = torch.randn(384, 768, dtype=torch.bfloat16, device="cuda")  # [n, k]
out = torch.empty(512, 384, dtype=torch.bfloat16, device="cuda")  # [m, n]

gemm_nt = kernels.entry("gemm/gfx950/bf16_persistent_triton", "nt")
gemm_nt(a, b, out)  # out = a @ b.T
```

This runs the Cell with that kernel ID and nothing else: there is no operator dispatch and no fallback.
The names of its entries and their contract are in its manifest; a Cell with one entry needs no name.

- **The caller** allocates `out`, puts all operands on one GPU, and synchronizes: the kernel is
  enqueued on torch's current stream. A native Cell may compile on its first use.
- **A request outside the contract** (dtype, shape, device) raises `ValueError` and writes nothing.
- **Not checked by `entry`:** that the GPU is of the Cell's architecture, and that the Cell has
  current evidence. Compare the manifest's `arch` with the device, and run `evidence` below.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules). For one Cell, on a GPU of its architecture:

```bash
python -m primus_turbo.kernels new gemm/<arch>/<cell> --harness <harness> --backend <backend> --owner <team>
python -m primus_turbo.kernels check
python -m primus_turbo.kernels test  gemm/<arch>/<cell>
python -m primus_turbo.kernels run   gemm/<arch>/<cell> m=4096 n=4096 k=4096 --bench   # one shape
python -m primus_turbo.kernels bench gemm/<arch>/<cell> --record    # nothing else on the GPU
python -m primus_turbo.kernels evidence gemm/<arch>/<cell>
```
