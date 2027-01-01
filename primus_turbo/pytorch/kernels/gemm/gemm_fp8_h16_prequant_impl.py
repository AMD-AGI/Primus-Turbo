###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""An FP8 weight that arrives pre-quantized: the weight tensor over the gathered FP8 rows and MXFP4 H16 column planes.

:class:`FP8H16PrequantizedWeight` stands for an unsharded ``[N, K]`` weight of the tensorwise FP8 forward with an MXFP4 H16 backward
(``Float8QuantConfig(granularity=TENSORWISE, dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)``) whose two packs were made shard by shard and
all-gathered (``quantization_fp8_h16_prequant``). It has the weight's shape and dtype and no storage; it holds four tensors, and ``gemm_fp8``
takes it where it takes the bf16 weight::

    _fp8      [N, K]     uint8   the E4M3 bytes of the weight cast with ``scale``: the forward GEMM's B operand, read in place
    _scale_inv           float32 0-d: ``1 / scale``, the forward GEMM's dequantization scale (the weight owns this tensor)
    _col_q    [K, N/2]   uint8   the MXFP4 H16 codes of the weight's transpose (the data gradient's B operand), K-major, read in place
    _col_s    [K, N/32]  uint8   their E8M0 scales

* the forward GEMM (``gemm_fp8_h16_prequant_w_fwd_impl`` on it: ``gemm_fp8_h16_planes_fwd_impl``) is the tensorwise FP8 GEMM on ``_fp8`` and
  ``_scale_inv``; the backward GEMM (``gemm_mxfp4_h16_bwd_prequant_w_impl``: ``gemm_mxfp4_h16_planes_bwd_impl``) is
  ``gemm_mxfp4_h16_bwd_impl`` on the column planes. Nothing is packed and nothing is copied;
* anything else raises ``NotImplementedError`` naming the op: a quiet fallback would hide a path that needs the bf16 weight.

An FSDP2 gather of shard packs builds it with :meth:`gather`: the FP8 rows arrive concatenated (dim 0) and the column slabs concatenated
along dim 1 by the gather itself (``AllGatherInput(dim=1)``), which is the K-major layout read as it is. A torch without ``AllGatherInput`` gathers
the three payloads flat (``FP8H16ShardPacker(..., col_layout="rank_major")``): the slabs arrive stacked by rank, the weight keeps them as they
arrived (FSDP2's own buffers, read in place like the rows) and regroups them into the K-major planes where the data gradient reads them
(``fp8_h16_col_regroup``, into a transient buffer: nothing stays allocated between steps).

FSDP2 calls ``fsdp_post_all_gather(out=...)`` on every gather after the first, with the weight the first one built: the gathered buffers
are the same, re-filled, so the planes need nothing, but the scale of this step is a new value. :meth:`refill` writes it into the weight's
own ``_scale_inv`` in place, so every view of the weight (the parameter FSDP2 holds, the one autograd saved) and every compiled graph that
holds the tensor reads the new scale. A ``refill`` that is not called leaves every step after the first casting with the first step's scale.

The gradient of the weight is returned as the MXFP4 backward returns it (a bf16 ``[N, K]`` ``grad_w``): ``gemm_fp8`` refuses
``fuse_bgrad_accum_pattern`` for this recipe, so the weight takes no ``main_grad``.
"""

import contextlib
from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import ScalingGranularity, float8_e4m3
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl
from primus_turbo.pytorch.kernels.gemm.gemm_mxfp4_h16_bwd_impl import (
    gemm_mxfp4_h16_bwd_impl,
    mxfp4_h16_bwd_shape_error,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_prequant import (
    COL_LAYOUTS,
    fp8_h16_col_regroup,
    fp8_h16_shard_unsupported,
)

__all__ = [
    "FP8H16PrequantizedWeight",
    "gemm_fp8_h16_planes_fwd_impl",
    "gemm_fp8_h16_prequant_w_fwd_impl",
    "gemm_mxfp4_h16_bwd_prequant_w_impl",
    "gemm_mxfp4_h16_planes_bwd_impl",
]

_aten = torch.ops.aten
_FWD_ARGS = (("x_fp8",), ("x_scale_inv",), ("w",), ("default_backend",))
_BWD_ARGS = (("grad_out",), ("w",), ("x_col",), ("x_col_s",), ("want_dgrad", True), ("want_wgrad", True))


def _bind(args, kwargs, schema) -> list:
    """The values of an op call by ``schema`` (``(name,)`` or ``(name, default)`` each), from its positional and keyword
    arguments as ``__torch_dispatch__`` gets them."""
    values = []
    for i, entry in enumerate(schema):
        if i < len(args):
            values.append(args[i])
        elif entry[0] in kwargs:
            values.append(kwargs[entry[0]])
        elif len(entry) == 2:
            values.append(entry[1])
        else:
            raise TypeError(f"missing argument {entry[0]!r}")
    return values


def _keep_version(*tensors: torch.Tensor):
    """A context in which writing ``tensors`` does not change their version counters (what a refill of the scale a backward
    saved must not do: the value written is the one the saved tensor holds, as after a reshard)."""
    keep = getattr(torch.autograd, "_unsafe_preserve_version_counter", None)
    if (
        keep is None
    ):  # pragma: no cover - older torch: the counters move, which only matters for a refill between forward and backward
        return contextlib.nullcontext()
    stack = contextlib.ExitStack()
    for t in tensors:
        stack.enter_context(keep(t))
    return stack


# ---------------------------------------------------------------------------------------------------------------------
# the two ops that take the weight tensor: what the weight's __torch_dispatch__ answers, on the planes
# ---------------------------------------------------------------------------------------------------------------------


def gemm_fp8_h16_planes_fwd_impl(
    x_fp8: torch.Tensor, x_scale_inv: torch.Tensor, w: "FP8H16PrequantizedWeight", default_backend: int
) -> torch.Tensor:
    """``out [M, N]`` (bf16) = the tensorwise FP8 GEMM of the packed activation ``x_fp8 [M, K]`` (E4M3, scale ``x_scale_inv``) by the weight's
    gathered FP8 rows and scale: the GEMM ``gemm_fp8`` runs on a weight it packed itself, with nothing packed."""
    return gemm_fp8_impl(
        x_fp8,
        x_scale_inv,
        False,
        w._fp8.view(float8_e4m3),
        w._scale_inv,
        True,
        torch.bfloat16,
        False,
        granularity=ScalingGranularity.TENSORWISE.value,
        default_backend=default_backend,
    )


def gemm_mxfp4_h16_planes_bwd_impl(
    grad_out: torch.Tensor,
    w: "FP8H16PrequantizedWeight",
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(grad_x, grad_w)`` of ``gemm_mxfp4_h16_bwd_impl`` with the weight's gathered column planes as ``w_col`` / ``w_col_s``.
    The planes are the data gradient's operand, so they are read (a rank-major weight regroups them into new planes) only with
    ``want_dgrad``; without it the call passes empty planes, which the backward does not read."""
    if want_dgrad:
        w_col, w_col_s = w._col_pack()
    else:
        w_col = w_col_s = grad_out.new_empty((0,), dtype=torch.uint8)
    return gemm_mxfp4_h16_bwd_impl(grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad)


def _fwd_error(x_fp8: torch.Tensor, x_scale_inv: torch.Tensor, w: torch.Tensor):
    if x_fp8.ndim != 2 or w.ndim != 2:
        return f"x_fp8 [M, K] and the weight [N, K] must be 2D, got {x_fp8.ndim}D and {w.ndim}D"
    if x_fp8.shape[1] != w.shape[1]:
        return f"K mismatch: x_fp8 is {tuple(x_fp8.shape)} and the weight is {tuple(w.shape)}"
    if x_scale_inv.numel() != 1 or x_scale_inv.dtype != torch.float32:
        return f"x_scale_inv must be a one-element float32 tensor, got {x_scale_inv.dtype} {tuple(x_scale_inv.shape)}"
    return None


@torch.library.custom_op(
    "primus_turbo::gemm_fp8_h16_prequant_w_fwd_impl", mutates_args=(), device_types="cuda"
)
def gemm_fp8_h16_prequant_w_fwd_impl(
    x_fp8: torch.Tensor, x_scale_inv: torch.Tensor, w: torch.Tensor, default_backend: int
) -> torch.Tensor:
    """The forward GEMM of ``gemm_fp8`` (tensorwise FP8, MXFP4 H16 backward) when the weight ``w [N, K]`` is an :class:`FP8H16PrequantizedWeight`:
    ``out [M, N]`` bf16 from the packed activation ``x_fp8 [M, K]`` and its scale. The op exists for the weight's ``__torch_dispatch__``, which
    answers it with :func:`gemm_fp8_h16_planes_fwd_impl`; a plain tensor as ``w`` has no pack to read and raises."""
    raise NotImplementedError(
        "gemm_fp8_h16_prequant_w_fwd_impl is only defined for an FP8H16PrequantizedWeight as the weight (a bf16 weight is packed by "
        f"gemm_fp8 itself), got {type(w).__name__}"
    )


@gemm_fp8_h16_prequant_w_fwd_impl.register_fake
def _gemm_fp8_h16_prequant_w_fwd_impl_fake(
    x_fp8: torch.Tensor, x_scale_inv: torch.Tensor, w: torch.Tensor, default_backend: int
):
    err = _fwd_error(x_fp8, x_scale_inv, w)
    if err is not None:
        raise ValueError(f"FP8 forward on a pre-quantized weight: {err}")
    return x_fp8.new_empty((x_fp8.shape[0], w.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op(
    "primus_turbo::gemm_mxfp4_h16_bwd_prequant_w_impl", mutates_args=(), device_types="cuda"
)
def gemm_mxfp4_h16_bwd_prequant_w_impl(
    grad_out: torch.Tensor,
    w: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``gemm_mxfp4_h16_bwd_impl`` when the weight is an :class:`FP8H16PrequantizedWeight`: its column planes are the data gradient's operand
    (``w_col`` / ``w_col_s``), so the call takes the weight tensor instead of the two packs. The op exists for the weight's
    ``__torch_dispatch__`` (:func:`gemm_mxfp4_h16_planes_bwd_impl`); a plain tensor as ``w`` has no pack to read and raises."""
    raise NotImplementedError(
        "gemm_mxfp4_h16_bwd_prequant_w_impl is only defined for an FP8H16PrequantizedWeight as the weight, got "
        f"{type(w).__name__}"
    )


@gemm_mxfp4_h16_bwd_prequant_w_impl.register_fake
def _gemm_mxfp4_h16_bwd_prequant_w_impl_fake(
    grad_out: torch.Tensor,
    w: torch.Tensor,
    x_col: torch.Tensor,
    x_col_s: torch.Tensor,
    want_dgrad: bool = True,
    want_wgrad: bool = True,
):
    if w.ndim != 2 or grad_out.ndim != 2 or w.shape[0] != grad_out.shape[1]:
        raise ValueError(
            f"MXFP4 H16 backward on a pre-quantized weight: grad_out [M, N] and the weight [N, K] disagree on N, got "
            f"{tuple(grad_out.shape)} and {tuple(w.shape)}"
        )
    m, n = grad_out.shape
    k = w.shape[1]
    stub = lambda *shape: grad_out.new_empty(shape, dtype=torch.uint8)  # noqa: E731
    err = mxfp4_h16_bwd_shape_error(
        grad_out, stub(k, n // 2), stub(k, n // 32), x_col, x_col_s, want_dgrad, want_wgrad
    )
    if err is not None:
        raise ValueError(f"MXFP4 H16 backward on a pre-quantized weight: {err}")
    return (
        grad_out.new_empty((m, k) if want_dgrad else (0,), dtype=torch.bfloat16),
        grad_out.new_empty((n, k) if want_wgrad else (0,), dtype=torch.bfloat16),
    )


# ---------------------------------------------------------------------------------------------------------------------
# the weight
# ---------------------------------------------------------------------------------------------------------------------


def _scale_inv_error(scale_inv, device) -> Optional[str]:
    if (
        not isinstance(scale_inv, torch.Tensor)
        or scale_inv.dtype != torch.float32
        or scale_inv.numel() != 1
        or scale_inv.device != device
    ):
        return (
            "scale_inv must be a one-element float32 tensor on the weight's device, got "
            f"{getattr(scale_inv, 'dtype', type(scale_inv))} shape={tuple(getattr(scale_inv, 'shape', ()))} "
            f"device={getattr(scale_inv, 'device', None)}"
        )
    return None


def _use_on_current_stream(t: torch.Tensor) -> None:
    """``t`` was made on FSDP2's copy-in stream and is read on the current one: tell the allocator, so that it is not reused before that read."""
    if t.is_cuda:
        t.record_stream(torch.cuda.current_stream(t.device))


class FP8H16PrequantizedWeight(torch.Tensor):
    """An unsharded ``[n, k]`` weight held as its FP8 and MXFP4 H16 packs: ``_fp8`` / ``_col_q`` / ``_col_s`` (uint8, the gathered buffers, read in
    place) and ``_scale_inv`` (0-d float32, owned); see the module docstring. Made by :meth:`gather` from the all-gathered shard packs."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(
        cls, fp8, scale_inv, col_q, col_s, n: int, k: int, dtype: torch.dtype = torch.bfloat16, world: int = 0
    ):
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), strides=(k, 1), dtype=dtype, device=fp8.device, requires_grad=False
        )

    def __init__(
        self,
        fp8,
        scale_inv,
        col_q,
        col_s,
        n: int,
        k: int,
        dtype: torch.dtype = torch.bfloat16,
        world: int = 0,
    ):
        self._fp8, self._scale_inv, self._col_q, self._col_s = fp8, scale_inv, col_q, col_s
        self._n, self._k = n, k
        #: 0 for a K-major gather (the planes are the full ones); the number of ranks for a rank-major one (the planes are the stacked slabs)
        self._world = world

    @classmethod
    def gather(
        cls,
        g_fp8,
        g_col_q,
        g_col_s,
        scale_inv,
        n: int,
        k: int,
        world: int,
        dtype=torch.bfloat16,
        *,
        col_layout: str = "k_major",
        requires_grad: bool = False,
    ):
        """The weight of the all-gathered shard packs of an ``[n, k]`` weight over ``world`` FSDP2 ranks (``FP8H16ShardPacker``'s payloads, gathered;
        contiguous): ``g_fp8`` (``n*k`` bytes, 16-byte aligned) is the shards' FP8 rows concatenated, which is the full FP8 pack. ``col_layout`` says
        how the column slabs (``n*k/2`` and ``n*k/32`` bytes) arrived. ``"k_major"``: uint8, ``g_col_q`` (16-byte aligned, shape ``[k, n/2]``) and
        ``g_col_s`` (``[k, n/32]``) are the shards' slabs concatenated along dim 1 (FSDP2's ``AllGatherInput(dim=1)``), which is the full K-major
        column pack. ``"rank_major"``: the payloads are flat, of any dtype (``FP8H16ShardPacker(..., col_layout="rank_major")`` returns bf16 views),
        and the slabs are stacked by rank, ``[world, k, ns/2]`` and ``[world, k, ns/32]``; the weight regroups them where the data gradient reads
        them. Either way the weight is the same one to ``gemm_fp8``. The three are read in place: they must stay allocated while the weight is used.
        ``scale_inv`` is this step's (one float32 element, the same on every rank): the weight copies it into a tensor of its own, which
        :meth:`refill` writes on every later gather. ``requires_grad``: the weight takes part in autograd (``gemm_fp8`` computes a weight gradient
        only for a parameter that requires one); a pre-quantized weight takes no ``main_grad``."""
        if col_layout not in COL_LAYOUTS:
            raise ValueError(f"col_layout must be one of {COL_LAYOUTS}, got {col_layout!r}")
        k_major = col_layout == "k_major"
        reason = fp8_h16_shard_unsupported(n, k, world)
        if reason is not None:
            raise ValueError(f"FP8 pre-quantized gather: {reason}")
        planes = {
            "g_fp8": (g_fp8, n * k, 16),
            "g_col_q": (g_col_q, n * k // 2, 16 if k_major else 1),
            "g_col_s": (g_col_s, n * k // 32, 1),
        }
        for name, (t, _, _) in planes.items():
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"{name} must be a tensor, got {type(t).__name__}")
        if len({t.device for t, _, _ in planes.values()}) != 1:
            raise ValueError("the planes of a pre-quantized weight must share one device")
        for name, (t, nbytes, align) in planes.items():
            # a rank-major gather is flat payloads of any dtype (bf16 views of the bytes); a k_major one is uint8
            if (
                (k_major and t.dtype != torch.uint8)
                or t.numel() * t.element_size() != nbytes
                or not t.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous {'uint8 tensor' if k_major else 'tensor'} of {nbytes} bytes for a [{n}, {k}] weight over {world} ranks, got "
                    f"{t.dtype} {tuple(t.shape)}"
                )
            if t.data_ptr() % align:
                raise ValueError(f"{name} must be {align}-byte aligned")
        # a gather that does not concatenate along dim 1 leaves [world, k, x] or a flat buffer of the same byte count: read as K-major it would
        # be a wrong weight without an error; and a K-major buffer read as stacked slabs would be one as well
        for name, nbytes in (("g_col_q", n * k // 2), ("g_col_s", n * k // 32)):
            t = planes[name][0]
            if k_major and tuple(t.shape) != (k, nbytes // k):
                raise ValueError(
                    f"{name} of a k_major gather must have shape {(k, nbytes // k)} (each rank's [{k}, ns] slab concatenated along dim 1), got "
                    f"{t.dtype} {tuple(t.shape)}; a gather of flat payloads is col_layout='rank_major'"
                )
            if not k_major and t.dim() != 1:
                raise ValueError(
                    f"{name} of a rank_major gather must be flat (the {world} ranks' slabs stacked), got {t.dtype} {tuple(t.shape)}; a gather "
                    "that concatenated the slabs along dim 1 is col_layout='k_major'"
                )
        err = _scale_inv_error(scale_inv, g_fp8.device)
        if err is not None:
            raise ValueError(err)
        _use_on_current_stream(scale_inv)
        if k_major:
            weight = cls(
                g_fp8.reshape(n, k),
                scale_inv.detach().reshape(()).clone(),
                g_col_q.reshape(k, n // 2),
                g_col_s.reshape(k, n // 32),
                n,
                k,
                dtype,
            )
        else:
            weight = cls(
                g_fp8.view(torch.uint8).reshape(n, k),
                scale_inv.detach().reshape(()).clone(),
                g_col_q.view(torch.uint8),
                g_col_s.view(torch.uint8),
                n,
                k,
                dtype,
                world,
            )
        if requires_grad:
            weight.requires_grad_(True)
        return weight

    def refill(self, scale_inv) -> None:
        """Write this step's ``scale_inv`` (one float32 element) into the weight's own scale, in place: the call a step makes on the weight FSDP2
        built on its first gather, after every later gather (``fsdp_post_all_gather(out=...)``; the gathered buffers are the same ones, re-filled,
        so the planes need nothing). Every view of the weight shares the tensor, so all of them read the new scale. Does not move the version
        counter of the scale."""
        err = _scale_inv_error(scale_inv, self._scale_inv.device)
        if err is not None:
            raise ValueError(err)
        _use_on_current_stream(scale_inv)
        with torch.no_grad(), _keep_version(self._scale_inv):
            self._scale_inv.copy_(scale_inv.reshape(()))

    @property
    def owned_buffers(self):
        """The buffers FSDP2 may free with the gathered ones (``fsdp_post_all_gather``'s second return value): none. The weight reads the gathered
        planes in place, and its scale is not part of the gathered buffers: it must outlive a reshard, so FSDP2 must not free it."""
        return ()

    def _rewrap(self):
        return type(self)(
            self._fp8, self._scale_inv, self._col_q, self._col_s, self._n, self._k, self.dtype, self._world
        )

    def __tensor_flatten__(self):
        # a K-major weight's context is (n, k, dtype); a rank-major one adds the number of ranks, which its graph reads (the regroup)
        ctx = (self._n, self._k, self.dtype) + ((self._world,) if self._world else ())
        return ["_fp8", "_scale_inv", "_col_q", "_col_s"], ctx

    @classmethod
    def __metadata_guard__(cls, orig, other):
        """``torch.compile``'s guard on the flatten context of a weight it was given: ``(n, k, dtype)``, and the number of ranks of a rank-major
        gather, shape the graph (the plane-reading ops and their fakes read the planes, ``n`` and ``k``; the regroup reads the world). The scale is a
        tensor, an input of the graph, so a new value is not a new graph."""
        return orig == other

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        n, k, dtype, *world = ctx
        return FP8H16PrequantizedWeight(
            inner_tensors["_fp8"],
            inner_tensors["_scale_inv"],
            inner_tensors["_col_q"],
            inner_tensors["_col_s"],
            n,
            k,
            dtype,
            world[0] if world else 0,
        )

    def __repr__(self):
        return f"FP8H16PrequantizedWeight(shape=({self._n}, {self._k}), dtype={self.dtype})"

    def _col_pack(self):
        """``(w_col [K, N/2], w_col_s [K, N/32])`` uint8: the data gradient's operand, as ``flydsl_quant_mxfp4_h16_col(w)`` writes it. A K-major
        weight returns the gathered planes themselves; a rank-major one regroups its stacked slabs into new planes on every call (the data gradient
        reads them once per backward of the weight, so once per micro-batch with gradient accumulation, and nothing stays allocated between the calls)."""
        if self._world:
            return fp8_h16_col_regroup(self._col_q, self._col_s, self._n, self._k, self._world)
        return self._col_q, self._col_s

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        ops = torch.ops.primus_turbo
        if func in (_aten.detach.default, _aten.alias.default):
            return args[0]._rewrap()
        if func in (_aten.as_strided.default, _aten.view.default):
            self = args[0]
            if tuple(args[1]) != tuple(self.shape):
                raise NotImplementedError(
                    f"{func} to {tuple(args[1])} of a pre-quantized weight {tuple(self.shape)}"
                )
            return self._rewrap()
        if func == _aten._to_copy.default:
            self = args[0]
            if kwargs.get("dtype") not in (None, self.dtype) or kwargs.get("device") not in (
                None,
                self.device,
            ):
                raise NotImplementedError(
                    "a pre-quantized FP8 weight is only valid in the dtype and on the device it was gathered to"
                )
            return self._rewrap()
        if func == ops.gemm_fp8_h16_prequant_w_fwd_impl.default:
            x_fp8, x_scale_inv, w, default_backend = _bind(args, kwargs, _FWD_ARGS)
            _only_as_the_weight(func, x_fp8, w)
            return gemm_fp8_h16_planes_fwd_impl(x_fp8, x_scale_inv, w, default_backend)
        if func == ops.gemm_mxfp4_h16_bwd_prequant_w_impl.default:
            grad_out, w, x_col, x_col_s, want_dgrad, want_wgrad = _bind(args, kwargs, _BWD_ARGS)
            _only_as_the_weight(func, grad_out, w)
            return gemm_mxfp4_h16_planes_bwd_impl(grad_out, w, x_col, x_col_s, want_dgrad, want_wgrad)
        raise NotImplementedError(
            f"{func} on a pre-quantized FP8 weight: the weight has no bf16 copy, and only gemm_fp8 with an MXFP4 backward "
            "(Float8QuantConfig dgrad_format / wgrad_format = E2M1_X2) is defined on it"
        )


def _only_as_the_weight(func, activation, w) -> None:
    if not isinstance(w, FP8H16PrequantizedWeight) or isinstance(activation, FP8H16PrequantizedWeight):
        raise NotImplementedError(
            f"{func}: a pre-quantized FP8 weight is only served as the weight operand of gemm_fp8 with an MXFP4 backward"
        )
