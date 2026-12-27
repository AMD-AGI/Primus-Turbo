###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A weight that arrives pre-quantized: the gathered-weight tensor, and the GEMM that reads its planes.

:class:`MXFP6PrequantizedWeight` stands for an unsharded ``[N, K]`` weight whose MXFP6 / MXFP4 packs were made on the shards
and all-gathered (``quantization_fp6_prequant``). It has the weight's shape and dtype and no storage; it holds the five
byte buffers the GEMMs read. Every op Turbo's MXFP6 linears run on a weight is served from them, so ``gemm_fp6``,
``mlp_fp6`` and ``mlp_proj_fp6`` (and every framework module around them) take it where they take the bf16 weight:

* ``quantize_mxfp6_dual_impl`` / ``quantize_mxfp6_impl`` on it return the held packs (the layouts asked must be the
  forward ``"ts_b"`` and dgrad ``"fp4_b"`` ones: there is no bf16 weight to repack from, so any other layout raises);
* the forward pack is returned as a :class:`_PlanePair` (the C0 and C1 planes, still apart), which ``gemm_fp6_impl`` serves
  with :func:`gemm_fp6_planes_impl`, the tilescale kernels on two plane pointers: the one-buffer ``[C0, C1]`` blob a plain
  GEMM reads would cost a copy of the whole forward pack;
* the composite ops ``mlp_fp6_fwd_impl`` / ``mlp_proj_fp6_fwd_impl`` (and the A6W6 joined ones: ``mlp_proj_fp6_joined_fwd_impl``,
  ``mlp_proj_fp6_joined_act_fwd_impl``, ``linear_act_fp6_a6w6_fwd_impl``) run their plain-Python bodies, which call the above.

Anything else raises ``NotImplementedError`` naming the op: a quiet fallback would hide a path that needs the bf16 weight.

This is not :class:`~primus_turbo.pytorch.core.quantized_tensor.QuantizedTensor`, the repository's quantized-weight
wrapper: that one carries FP8 (E4M3 / E5M2) or FP4 data in ``_data`` with one ``_scale_inv``, one pack per axis, and
dispatches views, transposes and detach. The weight here holds the MXFP6 forward pack as two code planes at two addresses
(C0 and C1, which the tilescale GEMM reads without the copy a single blob costs), its scale slab, and the MXFP4 dgrad
pack and slab, and its dispatch is the interception of Turbo's own pack ops (``quantize_mxfp6_*_impl``, ``mlp_*_fwd_impl``):
the ops that would quantize the weight return the held packs instead.
"""

from typing import Optional

import torch

from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_op import (
    gemm_mxfp6_tilescale_flydsl_kernel,
    kblk_takes,
)
from primus_turbo.pytorch.core.low_precision import MXFP6_TILE_SIZE, ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    _bias_out_ok,
    _gemm_fp6,
    _hybrid_reads_ts,
    _ts_kcls,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    tag_mxfp6_pack,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_prequant import (
    mxfp6_prequant_geometry,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_range import (
    mxfp6_range_unsupported,
)
from primus_turbo.triton.quantization.mxfp6_dgrad_relayout import (
    check_cuts,
    dgrad_chunk_table,
    dgrad_relayout_launch,
)
from primus_turbo.triton.quantization.mxfp6_prequant_fixup import (
    mxfp6_prequant_fixup_launch,
)

__all__ = ["MXFP6PrequantizedWeight", "gemm_fp6_planes_impl"]

_MX = ScalingGranularity.MX_BLOCKWISE.value
_ROW, _COL = "ts_b", "fp4_b"
_aten = torch.ops.aten


def _planes_ok(a, a_scale, b_c0, b_c1, b_scale, m, n, k, out_dtype, granularity, bias) -> bool:
    """Whether the plane kernels read this GEMM: ``_ts_contract_ok`` and ``_hybrid_takes`` for operands in which B's two
    code planes are separate buffers. bf16 out, MX scaling, M, N and K multiples of 256, one-dimensional contiguous uint8
    operands of the tilescale sizes on one gfx950 device, 16-byte aligned (the bias 4-byte, 16-byte where a tilescale
    kernel is to read it), and a tilescale or ``kblk`` kernel that takes the shape."""
    if out_dtype != torch.bfloat16 or granularity != _MX or min(m, n, k) <= 0:
        return False
    if m % MXFP6_TILE_SIZE or n % MXFP6_TILE_SIZE or k % MXFP6_TILE_SIZE:
        return False
    operands = (
        (a, m * k * 3 // 4),
        (a_scale, m * k // 32),
        (b_c0, n * k // 2),
        (b_c1, n * k // 4),
        (b_scale, n * k // 32),
    )
    for t, nbytes in operands:
        if (
            t.dtype != torch.uint8
            or t.ndim != 1
            or t.numel() != nbytes
            or not t.is_contiguous()
            or t.data_ptr() % 16
        ):
            return False
    if len({t.device for t, _ in operands}) != 1 or not is_gfx950_device(a.device):
        return False
    if not _bias_out_ok(bias, None, m, n, a.device) or (bias is not None and bias.data_ptr() % 4):
        return False
    if bias is not None and bias.data_ptr() % 16:
        return kblk_takes(m, n, k)  # the tilescale kernels read the bias with 16-byte loads
    return _hybrid_reads_ts(m, n, k, bias is not None)


@torch.library.custom_op("primus_turbo::gemm_fp6_planes_impl", mutates_args=(), device_types="cuda")
def gemm_fp6_planes_impl(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b_c0: torch.Tensor,
    b_c1: torch.Tensor,
    b_scale: torch.Tensor,
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    granularity: int,
    bias: Optional[torch.Tensor] = None,
    default_backend: Optional[int] = None,
) -> torch.Tensor:
    """``A[M, K] @ B[N, K].T (+ bias[N])`` on tilescale operands in which B's two code planes are separate buffers:
    ``b_c0`` is its C0 plane (``N*K/2`` bytes), ``b_c1`` its C1 plane (``N*K/4``), ``b_scale`` its scale slab. The bits
    are those of ``gemm_fp6_impl(layout="tilescale")`` on the one-buffer ``[C0, C1]`` blob (the same kernels, on the
    planes' addresses). A GEMM those kernels do not read joins the planes (one copy) and runs ``gemm_fp6_impl``'s body,
    which raises the specific error for what it refuses. ``default_backend``: as for ``gemm_fp6_impl``."""
    if _planes_ok(a, a_scale, b_c0, b_c1, b_scale, m, n, k, out_dtype, granularity, bias):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        kcls = None if bias is not None and bias.data_ptr() % 16 else _ts_kcls(m, n, k, bias is not None)
        gemm_mxfp6_tilescale_flydsl_kernel(
            a, a_scale, b_c0, b_scale, out, k, ts_kcls=kcls, bias=bias, b_c1=b_c1
        )
        return out
    return _gemm_fp6(
        a,
        a_scale,
        torch.cat((b_c0, b_c1)),
        b_scale,
        m,
        n,
        k,
        out_dtype,
        granularity,
        bias,
        "tilescale",
        default_backend,
    )


@gemm_fp6_planes_impl.register_fake
def _gemm_fp6_planes_impl_fake(
    a, a_scale, b_c0, b_c1, b_scale, m, n, k, out_dtype, granularity, bias=None, default_backend=None
):
    # Arithmetic only, like gemm_fp6_impl's fake.
    return a.new_empty((m, n), dtype=out_dtype)


# ``gemm_fp6_impl``'s schema: name -> default (a required argument has none).
_GEMM_FP6_ARGS = (
    ("a",),
    ("a_scale",),
    ("b",),
    ("b_scale",),
    ("m",),
    ("n",),
    ("k",),
    ("out_dtype",),
    ("granularity",),
    ("bias", None),
    ("layout", "aiter"),
    ("default_backend", None),
)


_MLP_FP6_ARGS = tuple(
    (name,) if name not in ("default_backend",) else (name, None)
    for name in ("x", "w1", "b1", "w2", "fc1_layouts", "fc2_layouts", "want_grad", "default_backend")
)
_MLP_PROJ_FP6_ARGS = tuple(
    (name,) if name not in ("default_backend",) else (name, None)
    for name in (
        "x_row",
        "x_row_s",
        "w1",
        "b1",
        "w2",
        "o",
        "wo",
        "fc1_layouts",
        "fc2_layouts",
        "proj_layouts",
        "want_grad",
        "default_backend",
    )
) + (
    ("merged_act_pack", False),
)  # the single block's merged activation pack (mlp_proj_fp6(..., merged_act_pack=True))


# the A6W6 joined / pending-activation ops' schemas (``mlp_proj_fp6_joined_impl``, ``linear_act_fp6_a6w6_impl``)
_MLP_PROJ_FP6_JOINED_ARGS = (
    ("x_row",),
    ("x_row_s",),
    ("w1",),
    ("b1",),
    ("o",),
    ("w_o",),
    ("fc1_layouts",),
    ("proj_layouts",),
    ("want_grad",),
    ("default_backend", None),
)
_MLP_PROJ_FP6_JOINED_ACT_ARGS = (
    ("o",),
    ("act",),
    ("bias",),
    ("w_o",),
    ("proj_layouts",),
    ("want_grad",),
    ("default_backend", None),
)
_LINEAR_ACT_FP6_A6W6_ARGS = (("x",), ("w",), ("layouts",), ("want_grad",), ("default_backend", None))


def _registered_op(name: str):
    """``torch.ops.primus_turbo.<name>.default`` if the op is registered (its module imported), else None: a dispatch that
    reaches the ops of a module nothing imported raises ``NotImplementedError`` below, not ``AttributeError``."""
    packet = getattr(torch.ops.primus_turbo, name, None)
    return None if packet is None else packet.default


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


class _PlanePair(torch.Tensor):
    """The forward pack of a pre-quantized weight: its C0 and C1 planes as one logical ``[N*K*3/4]`` uint8 operand. Only
    ``gemm_fp6_impl`` on it as the B operand is defined (it runs :func:`gemm_fp6_planes_impl`)."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, c0: torch.Tensor, c1: torch.Tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls, (c0.numel() + c1.numel(),), dtype=torch.uint8, device=c0.device, requires_grad=False
        )

    def __init__(self, c0: torch.Tensor, c1: torch.Tensor):
        self._c0 = c0
        self._c1 = c1

    def __tensor_flatten__(self):
        return ["_c0", "_c1"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        return _PlanePair(inner_tensors["_c0"], inner_tensors["_c1"])

    def __repr__(self):
        return f"_PlanePair({self._c0.numel()} + {self._c1.numel()} bytes)"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.primus_turbo.gemm_fp6_impl.default:
            a, a_scale, b, b_scale, m, n, k, out_dtype, granularity, bias, layout, default_backend = _bind(
                args, kwargs, _GEMM_FP6_ARGS
            )
            if not isinstance(b, _PlanePair) or isinstance(a, _PlanePair):
                raise NotImplementedError(
                    "a pre-quantized forward pack is only served as the B operand of gemm_fp6_impl"
                )
            if layout != "tilescale":
                raise RuntimeError(
                    f"the pre-quantized weight carries the tilescale layout, but the GEMM plan asked for {layout!r}: "
                    "the pre-quantized gather needs the FLYDSL_HYBRID backend (Float6QuantConfig.default_backend)"
                )
            return torch.ops.primus_turbo.gemm_fp6_planes_impl(
                a, a_scale, b._c0, b._c1, b_scale, m, n, k, out_dtype, granularity, bias, default_backend
            )
        raise NotImplementedError(
            f"{func} on a pre-quantized MXFP6 forward pack: only gemm_fp6_impl is defined (the weight has no bf16 copy)"
        )


class MXFP6PrequantizedWeight(torch.Tensor):
    """An unsharded ``[n, k]`` weight held as its gathered packs: ``c0`` / ``c1`` (the forward codes' planes), ``row_s``
    (their scale slab), ``col_q`` / ``col_s`` (the MXFP4 dgrad codes and slab). All uint8, contiguous; see the module
    docstring for what it serves. ``world``: the number of shards the packs were gathered from. Made by :meth:`gather`
    from the all-gathered payloads of ``mxfp6_prequant_payloads``, or by :meth:`from_planes` from the range-closed planes
    of a flat bucket (``quantization_fp6_range``)."""

    __torch_function__ = torch._C._disabled_torch_function_impl
    #: the plane format of ``quantization_fp6_range.PLANE_FORMATS`` whose planes :meth:`from_planes` reads
    plane_format = "a6w6"

    @staticmethod
    def __new__(
        cls, c0, c1, row_s, col_q, col_s, n: int, k: int, world: int, dtype: torch.dtype = torch.bfloat16
    ):
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), strides=(k, 1), dtype=dtype, device=c0.device, requires_grad=False
        )

    def __init__(
        self, c0, c1, row_s, col_q, col_s, n: int, k: int, world: int, dtype: torch.dtype = torch.bfloat16
    ):
        self._c0, self._c1, self._row_s, self._col_q, self._col_s = c0, c1, row_s, col_q, col_s
        self._n, self._k, self._world = n, k, world
        self._planes, self._ranges, self._ranges_lost = (
            False,
            None,
            False,
        )  # from_planes sets them (a gathered weight: off)
        self._geo = mxfp6_prequant_geometry(n, k, world)
        tag_mxfp6_pack(_ROW, c0, c1, row_s)
        tag_mxfp6_pack(_COL, col_q, col_s)

    @classmethod
    def gather(cls, g_c0, g_c1, g_row_s, g_col_q, g_col_s, n: int, k: int, world: int, dtype=torch.bfloat16):
        """The weight of the all-gathered payloads of an ``[n, k]`` weight over ``world`` ranks (the outputs of
        ``mxfp6_prequant_payloads``' five payloads, in order, any 1-D dtype, bytes as gathered): the planes stay where they
        are, the dgrad codes and the slabs are re-laid by one fix-up launch into buffers allocated here
        (:attr:`owned_buffers`). The result reads the gathered buffers: they must stay allocated while it is used."""
        geo = mxfp6_prequant_geometry(n, k, world)
        g_c0, g_c1, g_row_s, g_col_q, g_col_s = (
            t.view(torch.uint8) for t in (g_c0, g_c1, g_row_s, g_col_q, g_col_s)
        )
        dev = g_c0.device
        col_q = torch.empty(geo.full_col_bytes[0], dtype=torch.uint8, device=dev)
        col_s = torch.empty(geo.full_col_bytes[1], dtype=torch.uint8, device=dev)
        row_s = torch.empty(geo.full_row_bytes[2], dtype=torch.uint8, device=dev) if geo.fix_row else g_row_s
        weight = cls(g_c0, g_c1, row_s, col_q, col_s, n, k, world, dtype)
        weight.refill(g_row_s, g_col_q, g_col_s)
        return weight

    def refill(self, g_row_s, g_col_q, g_col_s) -> None:
        """Write the re-laid slabs and dgrad codes again from the gathered payloads (the buffers the weight holds, in place):
        for a weight whose buffers were freed and allocated again, such as an FSDP2 parameter after a reshard. The
        payloads may be of any dtype (they are read as bytes). This is the call a training step makes for every weight
        every step: the operand checks are the cheap ones, and the launch is the Triton one itself, not the public
        ``mxfp6_prequant_fixup`` op (whose mutation would also bump the version counters of the buffers ``gemm_fp6`` saved
        for backward: the bytes written are the ones already there after a reshard)."""
        if self._planes:
            raise RuntimeError(
                "this weight was built by from_planes: its planes are the gathered ones, already final (the dgrad codes "
                "of a weight in several ranges are written by refill_ranges), and refill's fix-up of a gathered "
                "payload would overwrite them"
            )
        geo = self._geo
        for name, t, nbytes in (
            ("g_col_q", g_col_q, geo.world * geo.col_q),
            ("g_col_s", g_col_s, geo.world * geo.col_s),
            ("g_row_s", g_row_s, geo.world * geo.row_s if geo.fix_row else 0),
        ):
            if nbytes and (
                t.numel() * t.element_size() != nbytes or not t.is_contiguous() or t.data_ptr() % 4
            ):
                raise ValueError(
                    f"{name} must be a contiguous, 4-byte aligned tensor of {nbytes} bytes for a [{geo.n}, {geo.k}] "
                    f"weight over {geo.world} ranks, got {t.dtype} {tuple(t.shape)}"
                )
        mxfp6_prequant_fixup_launch(
            g_row_s,
            g_col_q,
            g_col_s,
            self._row_s if geo.fix_row else None,
            self._col_q,
            self._col_s,
            geo.n,
            geo.k,
            geo.world,
        )

    @classmethod
    def from_planes(
        cls,
        c0,
        c1,
        row_s,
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
        """The weight of the range-closed planes of a flat bucket (``quantization_fp6_range``): ``c0`` / ``c1`` /
        ``row_s`` are the weight's slices of the gathered forward planes (``n*k/2``, ``n*k/4`` and ``n*k/32`` bytes, any
        1-D dtype, read as bytes, each 16-byte aligned) and the forward operands as they are: nothing is copied. ``col_q`` /
        ``col_s`` (``n*k/2``, ``n*k/32`` bytes; with one range both 16-byte aligned, the GEMM reads them as they are; with
        several, ``col_q`` 4-byte aligned for the re-layout kernel) are the weight's slices of the gathered dgrad planes, packed range by range
        at the byte offsets ``row * k / 2`` and ``row * k / 32`` of the ranges ``[cuts[i], cuts[i+1])`` (``cuts``: row
        boundaries from 0 to ``n``, multiples of 256; ``None``: one range). One range needs no re-layout and the weight
        reads the gathered dgrad planes; more allocate the full dgrad pack once (:attr:`owned_buffers`) and write it with
        :meth:`refill_ranges`, which the caller launches after every gather (this method does it once, so the weight is
        valid on return). The gathered buffers must stay allocated while the weight is used.

        ``requires_grad``: the weight takes part in autograd (``gemm_fp6`` computes a weight gradient only for a
        parameter that requires one). ``main_grad``: the buffer the weight gradient goes to with ``fuse_bgrad_accum_pattern=
        "megatron"`` / ``wgrad_overwrite`` (``gemm_fp6``, ``mlp_fp6``, ``mlp_proj_fp6``): set as ``weight.main_grad``, with
        ``weight.grad_added_to_main_grad = False``, as the framework sets them on a parameter."""
        reason = mxfp6_range_unsupported(n, k)
        if reason is not None:
            raise ValueError(f"MXFP6 pre-quantized planes: {reason}")
        cuts = (0, n) if cuts is None else check_cuts(n, cuts)
        # one range: the dgrad GEMM reads both gathered dgrad planes itself (16 bytes); several: the re-layout kernel
        # reads the codes as words and the slab as bytes
        one_range = len(cuts) == 2
        planes = {
            "c0": (c0, n * k // 2, 16),
            "c1": (c1, n * k // 4, 16),
            "row_s": (row_s, n * k // 32, 16),
            "col_q": (col_q, n * k // 2, 16 if one_range else 4),
            "col_s": (col_s, n * k // 32, 16 if one_range else 1),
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
        c0, c1, row_s, g_col_q, g_col_s = (t.view(torch.uint8) for t, _, _ in planes.values())
        if len(cuts) == 2:
            weight = cls(c0, c1, row_s, g_col_q, g_col_s, n, k, 1, dtype)
            weight._planes, weight._ranges = True, None
        else:
            dev = c0.device
            col_q_full = torch.empty(n * k // 2, dtype=torch.uint8, device=dev)
            col_s_full = torch.empty(n * k // 32, dtype=torch.uint8, device=dev)
            weight = cls(c0, c1, row_s, col_q_full, col_s_full, n, k, 1, dtype)
            weight._planes = True
            weight._ranges = (cuts, g_col_q, g_col_s, dgrad_chunk_table(n, k, cuts, dev))
            weight.refill_ranges()
        if requires_grad:
            weight.requires_grad_(True)
        if main_grad is not None:
            weight.main_grad = main_grad
            weight.grad_added_to_main_grad = False
        return weight

    @classmethod
    def from_format_planes(cls, fmt, planes, n: int, k: int, **kwargs):
        """The weight of the range-closed planes of a flat bucket in plane format ``fmt`` (``planes``: plane name -> the
        weight's 1-D slice of that plane, the names of ``PLANE_FORMATS[fmt].planes``; ``kwargs``: those of
        :meth:`from_planes`): ``a6w6`` builds this class's weight from its five planes, ``a6w4h16`` the A6W4 weight
        (:class:`MXFP6A6W4PrequantizedWeight`: no C1 plane, the A6W4 GEMMs' operands). Either has ``plane_format``,
        ``refill_ranges`` and ``owned_buffers``. A format that has no weight tensor raises ``NotImplementedError``."""
        fmt = getattr(fmt, "name", fmt)
        want = {
            "a6w6": ("c0", "c1", "rs", "cc", "cs"),
            "a6w4h16": ("r4", "rs", "cc", "cs"),
        }
        if fmt not in want:
            raise NotImplementedError(
                f"no pre-quantized weight tensor reads the planes of format {fmt!r} (built: {', '.join(want)})"
            )
        if sorted(planes) != sorted(want[fmt]):
            raise ValueError(f"the planes of format {fmt!r} are {list(want[fmt])}; got {sorted(planes)}")
        if fmt == "a6w6":
            return cls.from_planes(*(planes[p] for p in want[fmt]), n, k, **kwargs)
        from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_prequant_impl import (
            MXFP6A6W4PrequantizedWeight,
        )

        return MXFP6A6W4PrequantizedWeight.from_planes(*(planes[p] for p in want[fmt]), n, k, **kwargs)

    def refill_ranges(self) -> None:
        """Write the full dgrad pack again from the gathered range packs (the buffers the weight holds, in place): the
        call a step makes after the gather of a weight that :meth:`from_planes` was given more than one range for; a no-op
        for one range. Launches the Triton kernel directly (as :meth:`refill`: no op wrapper whose mutation would bump the
        version counters of the buffers ``gemm_fp6`` saved for backward)."""
        ranges = self._ranges
        if ranges is None:
            if self._ranges_lost:
                raise RuntimeError(
                    "this weight was rebuilt from its flattened tensors (torch.compile / FSDP2) and no longer holds the "
                    "gathered range packs: call refill_ranges on the weight from_planes returned"
                )
            return
        _cuts, g_col_q, g_col_s, table = ranges
        dgrad_relayout_launch(g_col_q, g_col_s, self._col_q, self._col_s, table, self._n, self._k)

    @property
    def owned_buffers(self):
        """The buffers :meth:`gather` (or :meth:`from_planes` with several ranges) allocated; the others are the gathered
        payloads, whose owner frees them."""
        if self._planes:
            return (self._col_q, self._col_s) if self._ranges is not None or self._ranges_lost else ()
        return (self._col_q, self._col_s) + ((self._row_s,) if self._geo.fix_row else ())

    def _rewrap(self):
        weight = type(self)(
            self._c0,
            self._c1,
            self._row_s,
            self._col_q,
            self._col_s,
            self._n,
            self._k,
            self._world,
            self.dtype,
        )
        weight._planes, weight._ranges, weight._ranges_lost = self._planes, self._ranges, self._ranges_lost
        for name in ("main_grad", "grad_added_to_main_grad"):  # what a framework sets on a parameter
            if hasattr(self, name):
                setattr(weight, name, getattr(self, name))
        return weight

    def __tensor_flatten__(self):
        # planes state: 0 a gathered weight, 1 from_planes in one range, 2 from_planes in several (the gathered range packs
        # and the chunk table are not tensors of the flattened weight: the rebuilt weight cannot refill_ranges)
        planes = 0 if not self._planes else (1 if self._ranges is None and not self._ranges_lost else 2)
        return ["_c0", "_c1", "_row_s", "_col_q", "_col_s"], (
            self._n,
            self._k,
            self._world,
            self.dtype,
            planes,
        )

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        n, k, world, dtype, planes = ctx
        weight = MXFP6PrequantizedWeight(
            inner_tensors["_c0"],
            inner_tensors["_c1"],
            inner_tensors["_row_s"],
            inner_tensors["_col_q"],
            inner_tensors["_col_s"],
            n,
            k,
            world,
            dtype,
        )
        weight._planes, weight._ranges_lost = planes > 0, planes == 2
        return weight

    @classmethod
    def __metadata_guard__(cls, orig, other) -> bool:
        """What ``torch.compile`` guards on in the flattened metadata ``(n, k, world, dtype, planes)``. The compiled graph
        runs on the five inner tensors and never reads which of the planes states a weight is in beyond whether it was
        built from planes at all: a weight cut in one range, in several, or rebuilt from its flattened tensors (``planes``
        1, 2 and 2) all run the graph compiled on any of them, so ``planes`` is compared as ``planes > 0`` and not by
        value (the default, equality of the whole tuple, would recompile for each)."""
        n, k, world, dtype, planes = orig
        n2, k2, world2, dtype2, planes2 = other
        return (n, k, world, dtype, planes > 0) == (n2, k2, world2, dtype2, planes2 > 0)

    def __repr__(self):
        return (
            f"MXFP6PrequantizedWeight(shape=({self._n}, {self._k}), dtype={self.dtype}, world={self._world})"
        )

    def _row_pack(self, layout: str):
        if layout != _ROW:
            raise RuntimeError(
                f"the pre-quantized MXFP6 weight carries the forward pack as {_ROW!r}, but {layout!r} was asked: the "
                "GEMM plan resolved to another operand layout (the pre-quantized gather needs the FLYDSL_HYBRID backend "
                "on the tilescale layout) and there is no bf16 weight to repack from"
            )
        return _PlanePair(self._c0, self._c1), self._row_s

    def _col_pack(self, layout: str):
        if layout != _COL:
            raise RuntimeError(
                f"the pre-quantized MXFP6 weight carries the dgrad pack as {_COL!r}, but {layout!r} was asked: the "
                "backward plan did not resolve to the MXFP4 GEMM (mxfp6_backward: mxfp4 on a shape it tiles at 256 x 256) "
                "and there is no bf16 weight to repack from"
            )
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
                    "a pre-quantized MXFP6 weight is only valid in the dtype and on the device it was gathered to"
                )
            return self._rewrap()
        if func == ops.quantize_mxfp6_dual_impl.default:
            self, row_layout, col_layout = _bind(
                args, kwargs, (("x",), ("row_layout", "aiter"), ("col_layout", "aiter"))
            )
            return (*self._row_pack(row_layout), *self._col_pack(col_layout))
        if func == ops.quantize_mxfp6_impl.default:
            self, axis, layout = _bind(args, kwargs, (("x",), ("axis",), ("layout", "aiter")))
            return self._row_pack(layout) if axis in (1, -1) else self._col_pack(layout)
        if func == ops.mlp_fp6_fwd_impl.default:
            from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import _mlp_fp6_fwd

            return _mlp_fp6_fwd(*_bind(args, kwargs, _MLP_FP6_ARGS))
        if func == ops.mlp_proj_fp6_fwd_impl.default:
            from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl import (
                _mlp_proj_fp6_fwd,
            )

            return _mlp_proj_fp6_fwd(*_bind(args, kwargs, _MLP_PROJ_FP6_ARGS))
        if func == _registered_op("mlp_proj_fp6_joined_fwd_impl"):
            from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_joined_impl import (
                _mlp_proj_fp6_joined_fwd,
            )

            return _mlp_proj_fp6_joined_fwd(*_bind(args, kwargs, _MLP_PROJ_FP6_JOINED_ARGS))
        if func == _registered_op("mlp_proj_fp6_joined_act_fwd_impl"):
            from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_joined_impl import (
                _mlp_proj_fp6_joined_act_fwd,
            )

            return _mlp_proj_fp6_joined_act_fwd(*_bind(args, kwargs, _MLP_PROJ_FP6_JOINED_ACT_ARGS))
        if func == _registered_op("linear_act_fp6_a6w6_fwd_impl"):
            from primus_turbo.pytorch.kernels.gemm.linear_act_fp6_a6w6_impl import (
                _linear_act_fp6_a6w6_fwd,
            )

            return _linear_act_fp6_a6w6_fwd(*_bind(args, kwargs, _LINEAR_ACT_FP6_A6W6_ARGS))
        raise NotImplementedError(
            f"{func} on a pre-quantized MXFP6 weight: the weight has no bf16 copy, and only the MXFP6 linear ops "
            "(gemm_fp6, mlp_fp6, mlp_proj_fp6) are defined on it"
        )
