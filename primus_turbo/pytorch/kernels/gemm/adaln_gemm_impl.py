###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""torch ops over the FlyDSL AdaLN modulation GEMMs (``primus_turbo.flydsl.gemm.adaln_gemm_kernel``).

The modulation linear of a DiT's adaptive LayerNorm, ``y[M, N] = x[M, K] @ w[N, K]^T + b`` with M the micro-batch
(at most 64), as three opaque ops a training framework can call from a compiled region:

* ``primus_turbo::adaln_gemm_fwd(x, w, bias)``           -> ``x @ w^T + bias``      ``[M, N]``
* ``primus_turbo::adaln_gemm_dgrad(dy, w)``              -> ``dy @ w``              ``[M, K]``
* ``primus_turbo::adaln_gemm_wgrad(dy, x)``              -> ``dy^T @ x``            ``[N, K]``
* ``primus_turbo::adaln_gemm_wgrad_out(dy, x, out, record_ownership)``: ``dy^T @ x`` stored into ``out``
  (beta=0: overwritten, not accumulated), e.g. a weight's ``main_grad``

bf16 in and out, fp32 accumulation, deterministic; ``adaln_gemm_supported(m, n, k)`` says whether the kernels serve
a shape, all three passes or one (on gfx950: K a multiple of 128, N a multiple of 256, M / K / N within the pass's
bounds, ``primus_turbo.flydsl.gemm.adaln_gemm_kernel.ENVELOPE``: M up to 64, the dgrad up to 32); elsewhere the
caller uses its general GEMM. Their configurations
follow from the shape by a rule (see :mod:`primus_turbo.flydsl.gemm.adaln_gemm_native`); at Flux's shapes (M 32,
K 3072, N 9216 / 18432) they keep the summation order of hipBLASLt's kernels.

These are kernel-level ops for a framework that wires the backward itself (e.g. the weight gradient straight
into ``main_grad``); there is no autograd function over them. Also exported from ``primus_turbo.pytorch.ops``.

The kernels are plain FlyDSL (no inline asm).

Operands need not be 16-byte aligned or contiguous here (the kernels read every tensor through a flat buffer
resource and require both): such an operand is copied first, and an ``out`` that is not is written through a
temporary. Neither changes a bit of the result.

``adaln_gemm_wgrad_out`` contract:

* it **overwrites** ``out`` (beta = 0, no accumulation). Into a weight's ``main_grad`` that is correct only
  when this is the step's single contribution to that gradient: the caller guarantees it (no gradient
  accumulation over micro-batches into the same buffer, no second producer);
* ``out`` is a bf16 [N, K] tensor on ``dy``'s device (a bf16 ``main_grad``; fp32 is rejected);
* ``record_ownership=True`` reports ``out``'s ``(data_ptr, numel, dtype)`` to
  :mod:`primus_turbo.pytorch.core.grad_ownership` as fully overwritten (not under CUDA-graph capture), so a
  framework that clears gradient buffers before the backward can skip clearing it on the next step and
  validate before communication that the overwrite did arrive. The record is a Python side effect of the op
  body, so it sees the buffer the op is called with: in eager mode and under ``torch.compile`` with Inductor
  (which applies the mutation of a graph input in place) that is the caller's ``out``; a backend that runs
  the functionalized graph without reinplacing (``aot_eager``) passes a temporary, and the consumer then
  finds no record for ``main_grad`` (it clears it, or its validation fails if it had skipped it).
"""

import torch

from primus_turbo.flydsl.gemm import adaln_gemm_kernel as _entry  # host code only; FlyDSL is imported lazily

__all__ = [
    "ADALN_M_MAX",
    "adaln_gemm_supported",
    "adaln_gemm_available",
    "adaln_gemm_fwd",
    "adaln_gemm_dgrad",
    "adaln_gemm_wgrad",
    "adaln_gemm_wgrad_out",
]

ADALN_M_MAX = _entry.M_MAX  # rows of the micro-batch operand, at most


def adaln_gemm_supported(m: int, n: int, k: int, pass_: str | None = None) -> bool:
    """Whether the AdaLN kernels serve ``y[m, n] = x[m, k] @ w[n, k]^T`` -- its forward and dgrad / wgrad, or only
    ``pass_`` ("fwd" / "dgrad" / "wgrad"): ``adaln_gemm_kernel.adaln_gemm_supported(pass_, M, N, K)``. The passes'
    envelopes differ (the dgrad stops at M 32), so a caller may run some passes here and the rest elsewhere.

    Plain arithmetic, so it can be evaluated inside a compiled region; whether this GPU / install can run them
    is ``adaln_gemm_available`` (ask once, outside)."""
    passes = ("fwd", "dgrad", "wgrad") if pass_ is None else (pass_,)
    return all(_entry.adaln_gemm_supported(p, m, n, k) for p in passes)


def adaln_gemm_available(device=None) -> bool:
    """Whether the kernels can run here: FlyDSL importable and a gfx950 device. Queries the device: call it
    once (e.g. when a layer is built), not per step."""
    if not torch.cuda.is_available():
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    return torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0] == "gfx950"


def _kernels():
    return _entry


def _aligned(t: torch.Tensor) -> bool:
    return t.is_contiguous() and t.data_ptr() % 16 == 0


def _operand(t: torch.Tensor) -> torch.Tensor:
    """``t`` as the kernels read it: contiguous and 16-byte aligned (a fresh allocation is both)."""
    return t if _aligned(t) else t.clone(memory_format=torch.contiguous_format)


# ── forward ───────────────────────────────────────────────────────────────────


@torch.library.custom_op("primus_turbo::adaln_gemm_fwd", mutates_args=(), device_types="cuda")
def adaln_gemm_fwd(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``x[M, K] @ w[N, K]^T + bias[N]`` (bf16; fp32 accumulation, the bias added in fp32, one rounding)."""
    out = torch.empty(x.size(0), w.size(0), dtype=x.dtype, device=x.device)
    return _kernels().adaln_fwd(_operand(x), _operand(w), _operand(bias), out)


@adaln_gemm_fwd.register_fake
def _(x, w, bias):
    return x.new_empty(x.size(0), w.size(0))


# ── dgrad ─────────────────────────────────────────────────────────────────────


@torch.library.custom_op("primus_turbo::adaln_gemm_dgrad", mutates_args=(), device_types="cuda")
def adaln_gemm_dgrad(dy: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``dy[M, N] @ w[N, K]`` (bf16)."""
    out = torch.empty(dy.size(0), w.size(1), dtype=dy.dtype, device=dy.device)
    return _kernels().adaln_dgrad(_operand(dy), _operand(w), out)


@adaln_gemm_dgrad.register_fake
def _(dy, w):
    return dy.new_empty(dy.size(0), w.size(1))


# ── wgrad ─────────────────────────────────────────────────────────────────────


@torch.library.custom_op("primus_turbo::adaln_gemm_wgrad", mutates_args=(), device_types="cuda")
def adaln_gemm_wgrad(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``dy[M, N]^T @ x[M, K]`` (bf16) as a new tensor."""
    out = torch.empty(dy.size(1), x.size(1), dtype=dy.dtype, device=dy.device)
    return _kernels().adaln_wgrad(_operand(dy), _operand(x), out)


@adaln_gemm_wgrad.register_fake
def _(dy, x):
    return dy.new_empty(dy.size(1), x.size(1))


def _wgrad_out(dy, x, out, record_ownership):
    if tuple(out.shape) != (dy.size(1), x.size(1)) or out.dtype != torch.bfloat16 or out.device != dy.device:
        raise ValueError(
            f"adaln_gemm_wgrad_out: out must be bf16 [{dy.size(1)}, {x.size(1)}] on {dy.device}, got "
            f"{out.dtype} {tuple(out.shape)} on {out.device}"
        )
    if _aligned(out):
        _kernels().adaln_wgrad(_operand(dy), _operand(x), out)
    else:
        out.copy_(adaln_gemm_wgrad(dy, x))
    # Every element of ``out`` was replaced (beta=0). Not under capture: a graph replay would not repeat this
    # Python side effect.
    if record_ownership and not torch.cuda.is_current_stream_capturing():
        from primus_turbo.pytorch.core import grad_ownership

        grad_ownership.record_overwrite(out)


@torch.library.custom_op("primus_turbo::adaln_gemm_wgrad_out", mutates_args=("out",), device_types="cuda")
def adaln_gemm_wgrad_out(
    dy: torch.Tensor, x: torch.Tensor, out: torch.Tensor, record_ownership: bool = False
) -> None:
    """``out[N, K] = dy[M, N]^T @ x[M, K]`` (bf16), **overwriting** ``out`` (no accumulation): correct for a
    weight's ``main_grad`` only when this is the step's single contribution to it -- the caller decides that.
    ``record_ownership=True`` reports ``out`` to ``grad_ownership`` as fully overwritten. See the module
    docstring for the full contract (bf16 ``main_grad``, one contribution per step, compile backends)."""
    _wgrad_out(dy, x, out, record_ownership)


@adaln_gemm_wgrad_out.register_fake
def _(dy, x, out, record_ownership=False):
    return None
