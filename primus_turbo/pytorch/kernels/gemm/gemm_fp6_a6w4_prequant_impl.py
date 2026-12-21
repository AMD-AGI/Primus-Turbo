###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""An A6W4 weight that arrives pre-quantized: the weight tensor over the ``a6w4h16`` planes of a flat bucket.

:class:`MXFP6A6W4PrequantizedWeight` stands for an unsharded ``[N, K]`` weight of the A6W4 recipe
(``Float6QuantConfig(fprop_weight_format=Format.E2M1_X2)``) whose two packs were made range by range and all-gathered
(``quantization_fp6_range``, format ``a6w4h16``). It has the weight's shape and dtype and no storage; it holds four byte
buffers and ``gemm_fp6`` takes it where it takes the bf16 weight:

* the forward pack ``r4`` (``N*K/2`` bytes) and ``rs`` (``N*K/32``) are the bytes of ``a6w4_quant.quant_w_a6w4(w)``, and the
  dgrad pack ``col_q`` / ``col_s`` those of ``flydsl_quant_mxfp4_h16_col(w)``, as ``[K, N/2]`` and ``[K, N/32]``;
* ``gemm_fp6_a6w4_fwd_impl`` / ``gemm_fp6_a6w4_bwd_impl`` on it run ``gemm_fp6_a6w4_planes_fwd_impl`` /
  ``gemm_fp6_a6w4_planes_bwd_impl``: the same GEMMs on the packs as views of the buffers (``wq [N, K/2]`` and ``sb`` of the
  forward, ``w_col`` and ``w_col_s`` of the backward), nothing copied and nothing packed;
* anything else raises ``NotImplementedError`` naming the op: a quiet fallback would hide a path that needs the bf16 weight.

The forward planes are the owners' packs as they arrive. The dgrad planes of a weight that one owner packed whole are the full
pack, read in place; a weight cut by shard boundaries has the dgrad packs of its pieces at their byte offsets, and
:meth:`refill_ranges` writes the full pack from them (one strided copy per piece and plane:
``quantization_fp6_range.mxfp6_a6w4_dgrad_relayout``) after every gather.

An FSDP2 gather of shard packs (``quantization_fp6_a6w4_prequant``) builds the same weight with :meth:`gather`: the forward planes arrive as the
shards' planes concatenated, which is the full pack, and the dgrad planes either arrive K-major (``col_layout="k_major"``: the all-gather concatenated each
shard's ``[K, ns/2]`` slab along dim 1) or rank-major (``"rank_major"``: ``[world, K, ns/2]``, regrouped into buffers the weight owns).

The gradient of the weight is returned as the A6W4 backward returns it (a bf16 ``[N, K]`` ``grad_w``): ``gemm_fp6`` refuses
``fuse_bgrad_accum_pattern`` for this recipe, so the weight takes no ``main_grad``.
"""

import contextlib
from typing import Optional

import torch

from primus_turbo.pytorch.kernels.gemm import gemm_fp6_a6w4_impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_prequant_impl import _bind
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_prequant import (
    mxfp6_a6w4_gather_regroup,
    mxfp6_a6w4_shard_unsupported,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_range import (
    mxfp6_a6w4_dgrad_relayout,
    mxfp6_range_unsupported,
)
from primus_turbo.triton.quantization.mxfp6_dgrad_relayout import check_cuts

__all__ = ["MXFP6A6W4PrequantizedWeight"]

_aten = torch.ops.aten
_FWD_ARGS = (("x",), ("w",), ("bias",), ("want_wgrad",))
_BWD_ARGS = (
    ("grad_out",),
    ("w",),
    ("x_col",),
    ("x_col_s",),
    ("want_bias_grad",),
    ("want_dgrad", True),
    ("want_wgrad", True),
)


def _keep_version(*tensors: torch.Tensor):
    """A context in which writing ``tensors`` does not change their version counters (what a refill of the buffers a
    backward saved must not do: the bytes written are the ones the saved tensors hold, as after a reshard)."""
    keep = getattr(torch.autograd, "_unsafe_preserve_version_counter", None)
    if (
        keep is None
    ):  # pragma: no cover - older torch: the counters move, which only matters for a refill between forward and backward
        return contextlib.nullcontext()
    stack = contextlib.ExitStack()
    for t in tensors:
        stack.enter_context(keep(t))
    return stack


class MXFP6A6W4PrequantizedWeight(torch.Tensor):
    """An unsharded ``[n, k]`` weight held as its A6W4 packs: ``r4`` / ``rs`` (the forward pack's codes and scales) and
    ``col_q`` / ``col_s`` (the dgrad pack), all uint8, contiguous; see the module docstring. Made by :meth:`from_planes`
    (``MXFP6PrequantizedWeight.from_format_planes("a6w4h16", planes, n, k)`` builds the same) from the planes of a flat bucket, or by :meth:`gather`
    from the all-gathered shard packs of an FSDP2 weight."""

    __torch_function__ = torch._C._disabled_torch_function_impl
    #: the plane format of ``quantization_fp6_range.PLANE_FORMATS`` whose planes this weight reads
    plane_format = "a6w4h16"

    @staticmethod
    def __new__(cls, r4, rs, col_q, col_s, n: int, k: int, dtype: torch.dtype = torch.bfloat16):
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), strides=(k, 1), dtype=dtype, device=r4.device, requires_grad=False
        )

    def __init__(self, r4, rs, col_q, col_s, n: int, k: int, dtype: torch.dtype = torch.bfloat16):
        self._r4, self._rs, self._col_q, self._col_s = r4, rs, col_q, col_s
        self._n, self._k = n, k
        # the gathered dgrad pieces and their cuts (a weight in several ranges), or the world size of a rank-major FSDP2 gather: not tensors
        # of the flattened weight
        self._ranges, self._ranges_lost, self._regroup = None, False, None

    @classmethod
    def from_planes(
        cls,
        r4,
        rs,
        col_q,
        col_s,
        n: int,
        k: int,
        *,
        cuts=None,
        dtype=torch.bfloat16,
        requires_grad: bool = False,
        main_grad=None,
    ):
        """The weight of the ``a6w4h16`` planes of a flat bucket: ``r4`` / ``rs`` are the weight's slices of the gathered
        forward planes (``n*k/2`` and ``n*k/32`` bytes, any 1-D dtype, read as bytes, ``r4`` 16-byte aligned) and the forward
        operands as they are: nothing is copied. ``col_q`` / ``col_s`` (``n*k/2``, ``n*k/32`` bytes) are the weight's slices
        of the gathered dgrad planes, packed range by range at the byte offsets ``row * k / 2`` and ``row * k / 32`` of the
        ranges ``[cuts[i], cuts[i+1])`` (``cuts``: row boundaries from 0 to ``n``, multiples of 256; ``None``: one range). One
        range needs no re-layout and the weight reads the gathered dgrad planes; more allocate the full dgrad pack once
        (:attr:`owned_buffers`) and write it with :meth:`refill_ranges`, which the caller launches after every gather (this
        method does it once, so the weight is valid on return). The gathered buffers must stay allocated while the weight is
        used. ``requires_grad``: the weight takes part in autograd (``gemm_fp6`` computes a weight gradient only for a
        parameter that requires one). ``main_grad`` is refused: the A6W4 forward returns the weight gradient."""
        if main_grad is not None:
            raise ValueError(
                "an A6W4 pre-quantized weight takes no main_grad: gemm_fp6 returns its weight gradient (the A6W4 forward "
                "does not accept fuse_bgrad_accum_pattern)"
            )
        reason = mxfp6_range_unsupported(n, k, "a6w4h16")
        if reason is not None:
            raise ValueError(f"A6W4 pre-quantized planes: {reason}")
        cuts = (0, n) if cuts is None else check_cuts(n, cuts)
        col_q_align = 16 if len(cuts) == 2 else 4
        planes = {
            "r4": (r4, n * k // 2, 16),
            "rs": (rs, n * k // 32, 1),
            "col_q": (col_q, n * k // 2, col_q_align),
            "col_s": (col_s, n * k // 32, 1),
        }
        for name, (t, _, _) in planes.items():
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"{name} must be a tensor, got {type(t).__name__}")
        if len({t.device for t, _, _ in planes.values()}) != 1:
            raise ValueError("the planes of a pre-quantized weight must share one device")
        for name, (t, nbytes, align) in planes.items():
            if t.numel() * t.element_size() != nbytes or not t.is_contiguous() or t.ndim != 1:
                raise ValueError(
                    f"{name} must be a contiguous 1-D tensor of {nbytes} bytes for a [{n}, {k}] weight, got "
                    f"{t.dtype} {tuple(t.shape)}"
                )
            if t.data_ptr() % align:
                raise ValueError(f"{name} must be {align}-byte aligned")
        r4, rs, g_col_q, g_col_s = (t.view(torch.uint8) for t, _, _ in planes.values())
        if len(cuts) == 2:
            weight = cls(r4, rs, g_col_q, g_col_s, n, k, dtype)
        else:
            dev = r4.device
            weight = cls(
                r4,
                rs,
                torch.empty(n * k // 2, dtype=torch.uint8, device=dev),
                torch.empty(n * k // 32, dtype=torch.uint8, device=dev),
                n,
                k,
                dtype,
            )
            weight._ranges = (cuts, g_col_q, g_col_s)
            weight.refill_ranges()
        if requires_grad:
            weight.requires_grad_(True)
        return weight

    @classmethod
    def gather(
        cls,
        g_r4,
        g_rs,
        g_col_q,
        g_col_s,
        n: int,
        k: int,
        world: int,
        dtype=torch.bfloat16,
        *,
        col_layout: str = "k_major",
        requires_grad: bool = False,
    ):
        """The weight of the all-gathered shard packs of an ``[n, k]`` weight over ``world`` FSDP2 ranks (``A6W4ShardPacker``'s four payloads,
        gathered; any dtype, read as bytes, contiguous): ``g_r4`` (``n*k/2`` bytes, 16-byte aligned) and ``g_rs`` (``n*k/32``) are the shards'
        forward planes concatenated, which is the full forward pack, and the weight reads them as they are: nothing is copied.

        ``col_layout`` says how the dgrad slabs (``n*k/2`` and ``n*k/32`` bytes) arrived. ``"k_major"``: the gather concatenated each shard's
        ``[k, ns/2]`` / ``[k, ns/32]`` slab along dim 1 (FSDP2's ``AllGatherInput``), so they are the full ``[k, n/2]`` / ``[k, n/32]`` pack
        and are read as they are (``g_col_q`` 16-byte aligned). ``"rank_major"``: the slabs are stacked ``[world, k, ns/2]`` / ``[world, k, ns/32]``
        and the weight allocates the two planes and regroups them (:attr:`owned_buffers`; :meth:`refill` after FSDP2 re-allocated the gathered
        buffers). Either way the weight is the same one to ``gemm_fp6`` and to ``torch.compile``: the layout is not part of its guard. The gathered
        buffers of the planes the weight reads in place must stay allocated while it is used. ``requires_grad``: as for :meth:`from_planes`;
        a pre-quantized weight takes no ``main_grad``."""
        if col_layout not in ("k_major", "rank_major"):
            raise ValueError(f"col_layout must be 'k_major' or 'rank_major', got {col_layout!r}")
        # the bf16 payloads' extra row rule belongs to the packer: the gathered bytes are checked below
        reason = mxfp6_a6w4_shard_unsupported(n, k, world, one_pass_copy_out=True)
        if reason is not None:
            raise ValueError(f"A6W4 pre-quantized gather: {reason}")
        planes = {
            "g_r4": (g_r4, n * k // 2, 16),
            "g_rs": (g_rs, n * k // 32, 1),
            "g_col_q": (g_col_q, n * k // 2, 16 if col_layout == "k_major" else 1),
            "g_col_s": (g_col_s, n * k // 32, 1),
        }
        for name, (t, _, _) in planes.items():
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"{name} must be a tensor, got {type(t).__name__}")
        if len({t.device for t, _, _ in planes.values()}) != 1:
            raise ValueError("the planes of a pre-quantized weight must share one device")
        for name, (t, nbytes, align) in planes.items():
            if t.numel() * t.element_size() != nbytes or not t.is_contiguous():
                raise ValueError(
                    f"{name} must be a contiguous tensor of {nbytes} bytes for a [{n}, {k}] weight over {world} ranks, got "
                    f"{t.dtype} {tuple(t.shape)}"
                )
            if t.data_ptr() % align:
                raise ValueError(f"{name} must be {align}-byte aligned")
        if col_layout == "k_major":
            # a rank-major gather (no concatenation along dim 1) leaves [world, k, x] or a flat buffer of the same byte count: read as K-major
            # it would be a wrong weight without an error
            for name, nbytes in (("g_col_q", n * k // 2), ("g_col_s", n * k // 32)):
                t = planes[name][0]
                want = (k, nbytes // k // t.element_size())
                if tuple(t.shape) != want:
                    raise ValueError(
                        f"{name} of a k_major gather must have shape {want} (each rank's [{k}, ns] slab concatenated along dim 1), got "
                        f"{t.dtype} {tuple(t.shape)}; a gather that does not concatenate along dim 1 is col_layout='rank_major'"
                    )
        r4, rs, gq, gs = (t.view(torch.uint8).reshape(-1) for t, _, _ in planes.values())
        if col_layout == "k_major":
            weight = cls(r4, rs, gq, gs, n, k, dtype)
        else:
            dev = r4.device
            weight = cls(
                r4,
                rs,
                torch.empty(n * k // 2, dtype=torch.uint8, device=dev),
                torch.empty(n * k // 32, dtype=torch.uint8, device=dev),
                n,
                k,
                dtype,
            )
            weight._regroup = world
            weight.refill(gq, gs)
        if requires_grad:
            weight.requires_grad_(True)
        return weight

    def refill(self, g_col_q, g_col_s) -> None:
        """Write the dgrad planes again from the gathered dgrad slabs (``g_col_q`` / ``g_col_s``: the rank-major buffers, any dtype, read as bytes)
        into the planes the weight owns: for a ``"rank_major"`` weight whose gathered buffers FSDP2 freed and allocated again, the call a step
        makes after the gather; a no-op for a ``"k_major"`` weight (its planes are the gathered ones). Does not move the version counters of the
        planes it writes."""
        world = self._regroup
        if world is None:
            if self._ranges_lost:
                raise RuntimeError(
                    "this weight was rebuilt from its flattened tensors (torch.compile / FSDP2) and no longer knows its gathered "
                    "dgrad slabs: call refill on the weight gather returned"
                )
            if self._ranges is not None:
                raise RuntimeError(
                    "this weight was built from several ranges, whose gathered packs refill does not know: call refill_ranges"
                )
            return
        with torch.no_grad(), _keep_version(self._col_q, self._col_s):
            mxfp6_a6w4_gather_regroup(g_col_q, g_col_s, self._col_q, self._col_s, self._n, self._k, world)

    def refill_ranges(self) -> None:
        """Write the full dgrad pack again from the gathered range packs (the buffers the weight holds, in place): the call a
        step makes after the gather of a weight that :meth:`from_planes` was given more than one range for; a no-op for one
        range. Does not move the version counters of the buffers it writes."""
        ranges = self._ranges
        if ranges is None:
            if self._ranges_lost:
                raise RuntimeError(
                    "this weight was rebuilt from its flattened tensors (torch.compile / FSDP2) and no longer holds the "
                    "gathered range packs: call refill_ranges on the weight from_planes returned"
                )
            return
        cuts, g_col_q, g_col_s = ranges
        with torch.no_grad(), _keep_version(self._col_q, self._col_s):
            mxfp6_a6w4_dgrad_relayout(g_col_q, g_col_s, self._col_q, self._col_s, self._n, self._k, cuts)

    @property
    def owned_buffers(self):
        """The buffers :meth:`from_planes` allocated (the full dgrad pack of a weight in several ranges) or :meth:`gather` allocated (the
        regrouped dgrad pack of a ``"rank_major"`` weight); the others are the gathered planes, whose owner frees them."""
        return (self._col_q, self._col_s) if self._owns_dgrad_planes() else ()

    def _owns_dgrad_planes(self) -> bool:
        return self._ranges is not None or self._ranges_lost or self._regroup is not None

    def _rewrap(self):
        weight = type(self)(self._r4, self._rs, self._col_q, self._col_s, self._n, self._k, self.dtype)
        weight._ranges, weight._ranges_lost, weight._regroup = self._ranges, self._ranges_lost, self._regroup
        for name in ("main_grad", "grad_added_to_main_grad"):  # what a framework sets on a parameter
            if hasattr(self, name):
                setattr(weight, name, getattr(self, name))
        return weight

    def __tensor_flatten__(self):
        # 0: the dgrad planes are the gathered ones (one range, or a K-major gather), 1: the weight owns them (several ranges, or a
        # rank-major gather: the gathered packs are not tensors of the flattened weight, so the rebuilt weight cannot refill)
        multi = 1 if self._owns_dgrad_planes() else 0
        return ["_r4", "_rs", "_col_q", "_col_s"], (self._n, self._k, self.dtype, multi)

    @classmethod
    def __metadata_guard__(cls, orig, other):
        """``torch.compile``'s guard on the flatten context of a weight it was given: ``(n, k, dtype)`` shape the graph (the
        plane-reading ops and their fakes read the planes, ``n`` and ``k``); the range flag does not: ``refill_ranges`` / ``refill``
        and ``owned_buffers`` run on the host, on the weight :meth:`from_planes` or :meth:`gather` made, and a rebuilt weight only refuses them
        (so neither the range flag nor the layout of a gather is guarded). Without
        this guard every distinct pattern of cut weights in a block class is one more compiled graph (and one more entry of
        dynamo's per-class cache, which ``fullgraph=True`` turns into an error at its limit)."""
        return orig[:3] == other[:3]

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        n, k, dtype, multi = ctx
        weight = MXFP6A6W4PrequantizedWeight(
            inner_tensors["_r4"],
            inner_tensors["_rs"],
            inner_tensors["_col_q"],
            inner_tensors["_col_s"],
            n,
            k,
            dtype,
        )
        weight._ranges_lost = multi == 1
        return weight

    def __repr__(self):
        return f"MXFP6A6W4PrequantizedWeight(shape=({self._n}, {self._k}), dtype={self.dtype})"

    def _row_pack(self):
        """``(wq [N, K/2], sb [N*K/32])``: the forward pack, as ``quant_w_a6w4`` returns it."""
        return self._r4.view(self._n, self._k // 2), self._rs

    def _col_pack(self):
        """``(w_col [K, N/2], w_col_s [K, N/32])`` uint8: the dgrad pack."""
        return self._col_q.view(self._k, self._n // 2), self._col_s.view(self._k, self._n // 32)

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
                    "a pre-quantized A6W4 weight is only valid in the dtype and on the device it was gathered to"
                )
            return self._rewrap()
        if func == ops.gemm_fp6_a6w4_fwd_impl.default:
            x, w, bias, want_wgrad = _bind(args, kwargs, _FWD_ARGS)
            _only_as_the_weight(func, x, w)
            wq, sb = w._row_pack()
            return gemm_fp6_a6w4_impl.gemm_fp6_a6w4_planes_fwd_impl(x, wq, sb, bias, want_wgrad)
        if func == ops.gemm_fp6_a6w4_bwd_impl.default:
            grad_out, w, x_col, x_col_s, want_bias_grad, want_dgrad, want_wgrad = _bind(
                args, kwargs, _BWD_ARGS
            )
            _only_as_the_weight(func, grad_out, w)
            w_col, w_col_s = w._col_pack()
            return gemm_fp6_a6w4_impl.gemm_fp6_a6w4_planes_bwd_impl(
                grad_out, w_col, w_col_s, x_col, x_col_s, want_bias_grad, want_dgrad, want_wgrad
            )
        raise NotImplementedError(
            f"{func} on a pre-quantized A6W4 weight: the weight has no bf16 copy, and only gemm_fp6 on the A6W4 recipe "
            "is defined on it"
        )


def _only_as_the_weight(func, activation: Optional[torch.Tensor], w) -> None:
    if not isinstance(w, MXFP6A6W4PrequantizedWeight) or isinstance(activation, MXFP6A6W4PrequantizedWeight):
        raise NotImplementedError(
            f"{func}: a pre-quantized A6W4 weight is only served as the weight operand of the A6W4 forward and backward"
        )
