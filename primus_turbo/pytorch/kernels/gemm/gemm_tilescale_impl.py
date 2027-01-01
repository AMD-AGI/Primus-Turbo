###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The two-segment tilescale GEMM with a gated-residual epilogue: the kernel op (``_gemm_tilescale_cat_out``) and its
operand validation (``_select_cat``) behind the FLYDSL_HYBRID entry of ``gemm_fp6_cat_impl.gemm_fp6_cat_out_impl``.

**Internal, not an entry point.** The op is private and nothing exports it: the only caller is the hybrid entry of the
cat dispatcher (``gemm_fp6_cat_impl``), so selection, the dispatcher's fallback, ``STRICT_DISPATCH`` and
``dispatch_report`` all see every use of the kernel. Call ``gemm_fp6_cat_out_impl`` (pinned or defaulted to
FLYDSL_HYBRID, ``layout="tilescale"``); ask ``gemm_fp6_impl.mxfp6_cat_supported`` first, which answers True inside
``TILESCALE_CAT_ENVELOPE`` (the bounding box of the model shapes the kernel was chosen from by measurement). The kernel
is generated per shape of ``gemm_tilescale_utils.tilescale_cat_shape_ok``: M and N multiples of 256, K and K2 multiples
of 256 (K at least 768, K2 at least 512, K + K2 a multiple of 512), and a gate table whose row count is a power of two
of at most 256 (``gate[row % batch]`` is then one gate row per tile row; any other count, e.g. 24, is refused).

Two A6W6 GEMMs that share an output are summed in one fp32 accumulator -- ``A @ B^T`` over K, then ``A2 @ B2^T``
over K2 -- with a gated residual in the store epilogue for sbhd rows (row = s * batch + b) and a gate table
``gate`` [batch, N]::

    a = bf16(acc);  h32 = float(a) + float(bias);  h = bf16(h32);  out = bf16(fma(gate[row % batch], h32, x))

(fp32 arithmetic, one rounding per stored value; ``h32`` is not rounded before the multiply-add). Operands are in
the tilescale layout (``primus_turbo.pytorch.core.tilescale``): byte buffers of the packed FP6 codes and scale slabs
(B's scales at interleave 0), rows padded to 256. The kernels are FlyDSL kernels
(``primus_turbo.flydsl.gemm.tilescale``), compiled on their first call per device -- outside CUDA graph capture,
like any first FlyDSL call -- and launched on the current stream: one 256-thread workgroup per 256x256 output tile.

One kernel is compiled per shape, **M included** (and per gate row count): each new M is a new compile on its first
call. A workload with a variable M, or a CUDA graph capture, needs a warm-up call per M before it (the kernels are
cached per process and device, not evicted).
"""

import torch

from primus_turbo.pytorch.core.tilescale import FP6, ts_code_bytes, ts_scale_bytes
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import tilescale_cat_kernel_for

__all__: list = []  # nothing here is public: see the module docstring

_ALIGN = 16  # every buffer the kernels read with dwordx4 loads
# The kernels address each buffer through a buffer resource with a 32-bit byte range; a larger buffer would be
# read or written only in part, so the op refuses it.
_MAX_BUFFER_BYTES = (1 << 32) - 1
# The two-segment kernel forms the gate descriptor's byte size, ((batch - 1) * ldg + N) * 2, and the gate's row offsets
# in 32-bit arithmetic from the gate's row stride. A span past 32 bits wraps and the rows past the wrapped size read as
# zero. The op keeps the span inside the non-negative Int32 range, so that no step depends on how the size is widened;
# the limit is conservative, real gate tables are tiny.
_MAX_INT32 = (1 << 31) - 1


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _check_buffer(name: str, t: torch.Tensor, nbytes: int, device: torch.device) -> None:
    """Every check of ``_select_cat`` refuses a call with ``ValueError``, this dtype check too:
    ``_hybrid_refusal`` (behind the hybrid entry's ``can_handle``) turns that one exception type into the
    reason the dispatcher reports, and an untagged operand of another dtype reaches it (the pack tags only
    judge a blob a packer tagged)."""
    if t.element_size() != 1 and t.dtype != torch.int32:
        raise ValueError(f"tilescale GEMM operand {name} must be a byte (or int32) buffer, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"tilescale GEMM operand {name} must be contiguous")
    if _nbytes(t) != nbytes:
        raise ValueError(f"tilescale GEMM operand {name} has {_nbytes(t)} bytes, expected {nbytes}")
    if t.device != device:
        raise ValueError(f"tilescale GEMM operand {name} is on {t.device}, out on {device}")
    if t.data_ptr() % _ALIGN:
        raise ValueError(f"tilescale GEMM operand {name} must be {_ALIGN}-byte aligned")


# ── the two-segment op ─────────────────────────────────────────────────────────────────────────────────────────


def _check_bf16_mn(name: str, t: torch.Tensor, m: int, n: int, device: torch.device) -> None:
    if t.dtype != torch.bfloat16 or tuple(t.shape) != (m, n) or not t.is_contiguous():
        raise ValueError(
            f"tilescale cat GEMM {name} must be a contiguous bf16 [{m}, {n}], got {tuple(t.shape)} {t.dtype}"
        )
    if t.device != device or t.data_ptr() % _ALIGN:
        raise ValueError(f"tilescale cat GEMM {name} must be {_ALIGN}-byte aligned on {device}")


def _span(t: torch.Tensor) -> int:
    """Bytes from ``t``'s first element to just past its last (a strided gate table spans its row stride)."""
    if t.numel() == 0:
        return 0
    return (1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))) * t.element_size()


def _overlap(p: torch.Tensor, q: torch.Tensor) -> bool:
    a0, b0 = p.data_ptr(), q.data_ptr()
    return a0 < b0 + _span(q) and b0 < a0 + _span(p)


def _select_cat(a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2):
    """Validate every operand of a two-segment GEMM and return its kernel (raises if none serves it)."""
    if out.dtype != torch.bfloat16 or out.ndim != 2:
        raise ValueError(f"tilescale cat GEMM writes a 2-D bf16 out, got {tuple(out.shape)} {out.dtype}")
    m, n = out.shape
    if gate.dtype != torch.bfloat16 or gate.ndim != 2 or gate.shape[1] != n or gate.stride(1) != 1:
        raise ValueError(f"tilescale cat GEMM gate must be bf16 [batch, {n}] with unit column stride")
    batch, ldg = gate.shape[0], gate.stride(0)
    kernel = tilescale_cat_kernel_for(m, n, k, k2, batch)
    if kernel is None:
        raise ValueError(f"no tilescale cat kernel for {m}x{n}x({k}+{k2}) with {batch} gate rows")
    device = out.device
    for name, t in (("out", out), ("h", h), ("x", x)):
        _check_bf16_mn(name, t, m, n, device)
    if _overlap(out, h) or _overlap(out, x) or _overlap(h, x):
        raise ValueError(
            "tilescale cat GEMM out, h and x must not overlap (out and h are written while x is read)"
        )
    if batch > 1:
        if ldg < n or ldg % 8:
            raise ValueError(
                f"tilescale cat GEMM gate row stride must be >= {n} and a multiple of 8, got {ldg}"
            )
        gate_bytes = ((batch - 1) * ldg + n) * gate.element_size()
        if gate_bytes > _MAX_INT32:
            raise ValueError(
                f"tilescale cat GEMM gate spans {gate_bytes} bytes ({batch} rows at row stride {ldg}); at most "
                f"{_MAX_INT32} (the kernel forms the gate's size and offsets in 32-bit arithmetic and the host "
                "keeps them inside the signed range)"
            )
    if gate.device != device or gate.data_ptr() % _ALIGN:
        raise ValueError(f"tilescale cat GEMM gate must be {_ALIGN}-byte aligned on {device}")
    if bias.dtype != torch.bfloat16 or bias.ndim != 1 or bias.numel() != n or not bias.is_contiguous():
        raise ValueError(f"tilescale cat GEMM bias must be a contiguous bf16 [{n}], got {tuple(bias.shape)}")
    if bias.device != device or bias.data_ptr() % _ALIGN:
        raise ValueError(f"tilescale cat GEMM bias must be {_ALIGN}-byte aligned on {device}")
    if any(_overlap(r, w) for r in (gate, bias) for w in (out, h)):
        raise ValueError(
            "tilescale cat GEMM gate and bias must not overlap out or h (read while they are written)"
        )
    for seg, (ta, tsa, tb, tsb, kk) in enumerate(
        ((a, a_scale, b, b_scale, k), (a2, a2_scale, b2, b2_scale, k2))
    ):
        _check_buffer(f"a (segment {seg})", ta, ts_code_bytes(m, kk, FP6), device)
        _check_buffer(f"b (segment {seg})", tb, ts_code_bytes(n, kk, FP6), device)
        _check_buffer(f"a_scale (segment {seg})", tsa, ts_scale_bytes(m, kk), device)
        _check_buffer(f"b_scale (segment {seg})", tsb, ts_scale_bytes(n, kk), device)
        for name, t in (("a", ta), ("b", tb)):
            if _nbytes(t) > _MAX_BUFFER_BYTES:
                raise ValueError(
                    f"tilescale cat GEMM {name} (segment {seg}) is {_nbytes(t)} bytes; at most 4 GiB"
                )
        # a finished tile writes out and h while the other tiles still read every operand
        for name, t in (("a", ta), ("a_scale", tsa), ("b", tb), ("b_scale", tsb)):
            if _overlap(t, out) or _overlap(t, h):
                raise ValueError(
                    f"tilescale cat GEMM operand {name} (segment {seg}) must not overlap out or h "
                    "(read while they are written)"
                )
    return kernel


@torch.library.custom_op(
    "primus_turbo::_gemm_tilescale_cat_out", mutates_args=("out", "h"), device_types="cuda"
)
def _gemm_tilescale_cat_out(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    a2: torch.Tensor,
    a2_scale: torch.Tensor,
    b2: torch.Tensor,
    b2_scale: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    h: torch.Tensor,
    k: int,
    k2: int,
) -> None:
    """``h = bf16(bf16(A @ B^T + A2 @ B2^T) + bias)`` and ``out = bf16(fma(gate[row % batch], h32, x))`` with
    ``h32 = float(bf16(acc)) + float(bias)``, the sum before ``h``'s rounding (see the module).

    Internal: run by the FLYDSL_HYBRID entry of ``gemm_fp6_cat_out_impl`` for the shapes of ``tilescale_cat_shape_ok``
    (see the module); any other call raises. A / B (over ``k``) and A2 / B2 (over ``k2``) are A6W6 tilescale buffers (B's scales at
    interleave 0), ``bias`` bf16 [N], ``x`` / ``out`` / ``h`` contiguous bf16 [M, N] in sbhd rows, none
    overlapping and none overlapping ``gate`` / ``bias`` or any operand buffer or scale slab (``out`` and ``h`` are
    written while the other tiles still read them); ``gate`` bf16 [batch, N] with unit column stride and a row stride
    that is a multiple of 8 (a chunk of a modulation table is taken as is) and whose byte span fits a signed 32-bit
    value (the kernel forms the gate's size and offsets in 32-bit arithmetic). M, N from ``out``."""
    _select_cat(a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2)
    if not is_gfx950_device(out.device):
        raise RuntimeError(f"tilescale GEMMs require gfx950, got {out.device}")
    from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel import ts_gemm_a6w6_cat

    ts_gemm_a6w6_cat(a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2)


@_gemm_tilescale_cat_out.register_fake
def _gemm_tilescale_cat_out_fake(
    a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2
) -> None:
    return None
