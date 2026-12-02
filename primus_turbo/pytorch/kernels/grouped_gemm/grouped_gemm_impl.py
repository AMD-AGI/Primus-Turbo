###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import List

import torch

from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendChoice,
    BackendEntry,
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
    TuneCache,
)
from primus_turbo.pytorch.core.utils import build_ck, is_gfx950, is_gfx1250
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_ck_ws_heuristic import (
    approximate_ck_standard_total_tiles,
    compute_ck_variable_k_total_tiles,
    resolve_ck_ws_local_per_xcd,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
    BaseGroupedGEMMKernelDispatcher,
    BaseGroupedGEMMVariableKKernelDispatcher,
)
from primus_turbo.triton.grouped_gemm.grouped_gemm_helper import (
    grouped_gemm_output_tail_kernel,
)
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import (
    MAX_SEGMENTS,
    grouped_gemm_triton_kernel,
    grouped_gemm_variable_k_triton_kernel,
)

_COMMON_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)

# Supported schedule values exposed at the public op layer.
#   "static"      -- static-stride persistent kernel (default).
#   "work_steal"  -- work-stealing persistent kernel with the kernel-aware
#                    heuristic that picks the WS sub-mode (per-XCD /
#                    global / hierarchical) from tensor metadata.
#                    Triton + CK backends.
_SUPPORTED_SCHEDULES: tuple[str, ...] = ("static", "work_steal")
_WS_SUPPORTED_SCHEDULES: tuple[str, ...] = ("static", "work_steal")
_NON_WS_SUPPORTED_SCHEDULES: tuple[str, ...] = ("static",)

# Per-device cache for the CK work-stealing counter buffer.
#
# Layout: [xcd0..xcd7, global, done] -- 10 int32 slots. The kernel self-resets
# every slot to 0 before exit (last-out CTA pattern, see
# grouped_gemm_kernel_ws.hpp), so the only zero we ever need is the one
# ``torch.zeros`` does at first allocation. Caching one buffer per device makes
# that allocation a one-shot cost per process.
#
# Caveat: the singleton is not stream-safe. Concurrent WS launches on different
# streams of the same device would race on the same slots. Safe under the
# typical single-stream autograd graph. The public ``grouped_gemm()`` op also
# rejects ``schedule="work_steal"`` paired with ``num_cu != None``, so partial-
# grid launches never reach the WS path from the high level.
_CK_WS_COUNTER_NUM_SLOTS = 10
_ck_ws_counters: dict[torch.device, torch.Tensor] = {}


def _get_ck_ws_counter(device: torch.device) -> torch.Tensor:
    buf = _ck_ws_counters.get(device)
    if buf is None:
        buf = torch.zeros(_CK_WS_COUNTER_NUM_SLOTS, dtype=torch.int32, device=device)
        _ck_ws_counters[device] = buf
    return buf


def _num_cus(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class GroupedGEMMCKBackend(KernelBackend):
    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = True
        supported &= build_ck()
        supported &= not is_gfx1250()
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= not trans_a
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        # The CK WS kernel needs 4 extra bytes of LDS for the atomicAdd
        # broadcast slot, which fits on gfx950 (MI355X) but overflows
        # gfx942's 64 KB LDS budget. The device-side WS body is stubbed
        # out on gfx942, so refuse to dispatch WS to CK on that arch.
        if schedule == "work_steal" and not is_gfx950():
            supported = False
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> torch.Tensor:
        work_steal = schedule == "work_steal"
        ws_counter: torch.Tensor | None = None
        resolved_lpx = 0
        if work_steal:
            ws_counter = _get_ck_ws_counter(a.device)
            # Sync-free: derive total_tiles from tensor metadata. Use the
            # transpose-aware M dimension (``can_handle`` already rejects
            # trans_a=True on this backend, but keep the shape logic honest
            # so it stays correct if that constraint is ever relaxed).
            total_m = a.size(1) if trans_a else a.size(0)
            n = b.size(1) if trans_b else b.size(2)
            total_tiles = approximate_ck_standard_total_tiles(
                total_m,
                group_lens.numel(),
                n,
            )
            resolved_lpx = resolve_ck_ws_local_per_xcd(
                "auto",
                total_tiles,
                num_cu or _num_cus(a.device),
                kernel_kind="standard",
            )
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm(
            a,
            b,
            group_lens,
            group_offs,
            trans_a,
            trans_b,
            num_cu,
            work_steal,
            ws_counter,
            resolved_lpx,
        )


class GroupedGEMMVariableKCKBackend(KernelBackend):
    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        supported &= build_ck()
        supported &= not is_gfx1250()
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= trans_a and not trans_b
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        # See GroupedGEMMCKBackend.can_handle: the CK WS kernel is
        # gfx950-only due to LDS budget.
        if schedule == "work_steal" and not is_gfx950():
            supported = False
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> torch.Tensor:
        if trans_c:
            lhs, rhs = b, a
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            trans_lhs, trans_rhs = trans_a, trans_b
        work_steal = schedule == "work_steal"
        ws_counter: torch.Tensor | None = None
        resolved_lpx = 0
        if work_steal:
            ws_counter = _get_ck_ws_counter(lhs.device)
            # Variable-K total_tiles depends only on tensor shapes
            # (lhs.size, rhs.size, group_lens.numel) -- exact and sync-free.
            m_out = lhs.size(1) if trans_lhs else lhs.size(0)
            n_out = rhs.size(0) if trans_rhs else rhs.size(1)
            total_tiles = compute_ck_variable_k_total_tiles(
                group_lens.numel(),
                m_out,
                n_out,
            )
            resolved_lpx = resolve_ck_ws_local_per_xcd(
                "auto",
                total_tiles,
                num_cu or _num_cus(lhs.device),
                kernel_kind="variable_k",
            )
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm_variable_k(
            lhs,
            rhs,
            group_lens,
            group_offs,
            trans_lhs,
            trans_rhs,
            num_cu,
            work_steal,
            ws_counter,
            resolved_lpx,
        )


class GroupedGEMMHipblasltBackend(KernelBackend):
    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= not trans_a
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        maybe_pre_sync: bool = False,
        schedule: str = "static",
        **kwargs,
    ) -> torch.Tensor:
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm(
            a, b, group_lens, group_offs, trans_a, trans_b, maybe_pre_sync
        )


class GroupedGEMMVariableKHipblasltBackend(KernelBackend):
    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= trans_a and not trans_b
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and (out.dtype == a.dtype or out.dtype == torch.float32)

        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        maybe_pre_sync: bool = False,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if trans_c:
            lhs, rhs = b, a
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            trans_lhs, trans_rhs = trans_a, trans_b

        beta = 1.0 if inplace_add_to_out else 0.0
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm(
            lhs, rhs, group_lens, group_offs, trans_lhs, trans_rhs, maybe_pre_sync, beta, out
        )


class GroupedGEMMTritonBackend(KernelBackend):
    """Triton persistent-kernel backend for grouped GEMM (CPU-sync-free)."""

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= not trans_a
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> torch.Tensor:
        return grouped_gemm_triton_kernel(
            a,
            b,
            group_offs,
            trans_b=trans_b,
            num_cu=num_cu,
            work_steal=(schedule == "work_steal"),
            ws_mode="auto",
        )


def _cap_cu(num_cu: int | None, device: torch.device) -> int:
    """Turn the dispatcher's CU count into a budget the kernels act on. Callers routinely pass
    the full device count meaning "no limit", and honouring that literally would launch a
    persistent grid where the tuned one-tile-per-WG launch is both simpler and faster, so it
    reads as 0."""
    if num_cu is None or num_cu >= _num_cus(device):
        return 0
    return int(num_cu)


def _gfx1250_grouped_gemm_shapes_ok(
    a: torch.Tensor, b: torch.Tensor | List[torch.Tensor], trans_b: bool
) -> bool:
    """Whether the gfx1250 NT/NN entries can run this shape *natively*.

    The gate has to live at selection time, because neither thing it checks fails
    loudly on its own:

    * **``K % tile_k``** -- the gfx1250 K loop is a compile-time tile count, so the
      kernel ``assert``s divisibility. gfx950 chunks K at runtime and has no such rule.
    * **The native-NN shape rules** (``nn_native_unsupported_reason``), chiefly
      ``N % 8 == 0``: ``ds_load_tr16_b128`` needs 16-byte-aligned column bases and
      silently degrades to a plain non-transposing load otherwise. The kernel guards
      itself by materialising a transposed weight copy, so no call is ever wrong --
      but that fallback measured 0.32x Triton, so it is not a path to select into.

    Both are asked of the kernel module rather than reimplemented here: ``tile_k``
    comes out of ``_pick_config``, whose thresholds that docstring marks as fitted,
    so a second copy of the rule would turn a Triton fallback into an
    ``AssertionError`` the moment the two drift.

    ``b`` may be a list of weight segments, judged as the one tensor holding all their groups.
    """
    from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
        grouped_gemm_bf16_nn_supported,
        grouped_gemm_bf16_nt_supported,
    )

    segs = [b] if isinstance(b, torch.Tensor) else b
    # TDM reads whole tiles straight out of the operands, so a non-contiguous view
    # would be read as if it were packed.
    if not (a.is_contiguous() and all(s.is_contiguous() for s in segs)):
        return False

    G = sum(s.shape[0] for s in segs)
    b = segs[0]
    avg_m = max(1, a.shape[0] // max(G, 1))
    if trans_b:  # NT, b is [G, N, K]
        return grouped_gemm_bf16_nt_supported(b.shape[1], a.shape[1], avg_m, G)
    # NN, b is [G, K, N]: K is the reduction, N the output width.
    return grouped_gemm_bf16_nn_supported(b.shape[2], b.shape[1], avg_m, G)


class GroupedGEMMFlyDSLBackend(KernelBackend):
    """FlyDSL bf16 grouped GEMM backend (gfx950 and gfx1250).

    M-grouped operator, both directions of the forward pair:
      - trans_b=True  -> NT, b is [G, N, K] (forward)
      - trans_b=False -> NN, b is [G, K, N] (dgrad)

    Tiles are cut per expert rather than on a global row-block grid, so neither the token
    count nor the per-expert run lengths have to land on the tile boundary.

    Two separate kernel modules back this: ``grouped_gemm_bf16_kernel`` (gfx950, MFMA /
    wave64 / SRD) and ``grouped_gemm_bf16_kernel_gfx1250`` (gfx1250, WMMA / wave32 / TDM).
    They share the entry-point names and the operand contract and nothing below that.
    """

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        gfx950, gfx1250 = is_gfx950(), is_gfx1250()
        supported = True
        # gfx950 (CDNA4) builds the body on mfma_f32_16x16x32_bf16; gfx1250 (RDNA-class
        # matrix cores) on v_wmma_f32_16x16x32_bf16. No other part has a port.
        supported &= gfx950 or gfx1250
        # No work-stealing variant, and the grid is sized from the tile count, so a CU budget
        # could only be ignored -- better to decline than to accept and not honour it.
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES
        supported &= a.dim() == 2 and b.dim() == 3
        # Both 16-bit float formats: same pipeline, the mfma atom picks bf16 vs f16. Mixed
        # operand types have no atom, so the pair has to agree.
        supported &= a.dtype in (torch.bfloat16, torch.float16) and b.dtype == a.dtype
        supported &= not trans_a
        if supported and gfx1250:
            # cap_cu raises on gfx1250 rather than being silently ignored, so decline here
            # and let the registry's default fall through to Triton instead.
            supported &= _cap_cu(num_cu, a.device) == 0
            supported &= _gfx1250_grouped_gemm_shapes_ok(a, b, trans_b)
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> torch.Tensor:
        if is_gfx1250():
            from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
                grouped_gemm_bf16_nn_flydsl_kernel,
                grouped_gemm_bf16_nt_flydsl_kernel,
            )

            kernel = grouped_gemm_bf16_nt_flydsl_kernel if trans_b else grouped_gemm_bf16_nn_flydsl_kernel
            # cap_cu is not passed: can_handle has already established it would be 0, and a
            # non-zero value raises here. The NN entry reads b[G,K,N] in place through
            # ds_load_tr16_b128, so no b_nt and no transposed weight copy.
            return kernel(a, b, group_offs, out_dtype=a.dtype)

        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel import (
            grouped_gemm_bf16_nn_flydsl_kernel,
            grouped_gemm_bf16_nt_flydsl_kernel,
        )

        kernel = grouped_gemm_bf16_nt_flydsl_kernel if trans_b else grouped_gemm_bf16_nn_flydsl_kernel
        return kernel(a, b, group_offs, out_dtype=a.dtype, cap_cu=_cap_cu(num_cu, a.device))


_GROUPED_GEMM_BACKENDS = {
    BackendType.CK: BackendEntry(GroupedGEMMCKBackend),
    BackendType.HIPBLASLT: BackendEntry(GroupedGEMMHipblasltBackend, autotune=False),
    BackendType.TRITON: BackendEntry(GroupedGEMMTritonBackend),
    BackendType.FLYDSL: BackendEntry(GroupedGEMMFlyDSLBackend),
}


class GroupedGEMMVariableKTritonBackend(KernelBackend):
    """Triton persistent-kernel backend for variable-K grouped GEMM (backward pass)."""

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= trans_a and not trans_b
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if trans_c:
            lhs, rhs = b, a
        else:
            lhs, rhs = a, b
        return grouped_gemm_variable_k_triton_kernel(
            lhs,
            rhs,
            group_offs,
            num_cu=num_cu,
            work_steal=(schedule == "work_steal"),
            ws_mode="auto",
            beta=(1.0 if inplace_add_to_out else 0.0),
            out=out,
        )


class GroupedGEMMVariableKFlyDSLBackend(KernelBackend):
    """FlyDSL bf16 variable-K grouped GEMM backend (gfx950 and gfx1250).

    wgrad: C[g] = a[offs[g] : offs[g] + lens[g]]^T @ b[the same rows] -- the contraction
    length varies per group. The kernel walks it with a runtime scf.for and reads the group
    table on-device, so a padded ``group_offs`` paired with the true ``group_lens`` costs no
    host sync.

    """

    # A real measured boundary on gfx950 (clean through G=65, wrong at G=80 and G=96). On
    # gfx1250 the kernel has no expert-count limit of its own: the expert table is read
    # from memory per tile, and every offset that scales with the expert index is 64-bit.
    # There the cap is the largest count measured, G=224 -- Kimi K3.1 at EP4 (896 experts),
    # the overwrite and the accumulate epilogue against an fp32 reference under even,
    # adversarial and lognormal routing -- since a smaller one makes a pinned FlyDSL backend
    # raise on that model's wgrad.
    MAX_G = 64
    MAX_G_GFX1250 = 224

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        gfx950, gfx1250 = is_gfx950(), is_gfx1250()
        supported = True
        # gfx950 (CDNA4) builds the body on mfma_f32_16x16x32_bf16; gfx1250 on
        # v_wmma_f32_16x16x32_bf16 with the transpose done by ds_load_tr16_b128 in LDS.
        supported &= gfx950 or gfx1250
        # beta=1 exists on gfx1250 only, into an fp32 or an operand-dtype out (a weight's main_grad).
        out = kwargs.get("out")
        if inplace_add_to_out:
            supported &= gfx1250 and out is not None and out.is_contiguous()
            supported &= (
                out is not None and out.dtype in (torch.float32, a.dtype) and out.data_ptr() % 16 == 0
            )
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES
        supported &= a.dim() == 2 and b.dim() == 2 and a.shape[0] == b.shape[0]
        supported &= a.dtype in (torch.bfloat16, torch.float16) and b.dtype == a.dtype
        supported &= trans_a and not trans_b
        supported &= group_lens.numel() <= (
            GroupedGEMMVariableKFlyDSLBackend.MAX_G_GFX1250
            if gfx1250
            else GroupedGEMMVariableKFlyDSLBackend.MAX_G
        )
        if supported and gfx1250:
            from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
                grouped_gemm_bf16_variable_k_supported,
            )

            # cap_cu raises on gfx1250; decline so the registry can fall through to Triton.
            supported &= _cap_cu(num_cu, a.device) == 0
            supported &= a.is_contiguous() and b.is_contiguous()
            # Judged on the post-swap operands, because that is what execute() calls with.
            lhs, rhs = (b, a) if trans_c else (a, b)
            avg_m = max(1, a.shape[0] // max(group_lens.numel(), 1))
            supported &= grouped_gemm_bf16_variable_k_supported(lhs.shape[1], rhs.shape[1], avg_m)
            if supported and inplace_add_to_out:
                from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
                    grouped_gemm_bf16_variable_k_accum_supported,
                )

                supported &= grouped_gemm_bf16_variable_k_accum_supported(
                    lhs.shape[1], rhs.shape[1], avg_m, out.dtype
                )
                supported &= tuple(out.shape) == (group_lens.numel(), lhs.shape[1], rhs.shape[1])
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if is_gfx1250():
            from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
                grouped_gemm_bf16_variable_k_flydsl_kernel,
            )

            # gfx1250 has no transposed-store epilogue, so trans_c=True raises there. But
            # (A.T B).T = B.T A, so swapping the operands computes the transposed output
            # with the untransposed store -- the same trick the CK and Triton backends
            # already use, and free: both operands are [M_total, *] over the same rows, so
            # group_offs and masked_k apply unchanged either way.
            lhs, rhs = (b, a) if trans_c else (a, b)
            if inplace_add_to_out:
                return grouped_gemm_bf16_variable_k_flydsl_kernel(
                    lhs,
                    rhs,
                    group_offs,
                    masked_k=group_lens,
                    out=out,
                    accumulate=1,
                )
            return grouped_gemm_bf16_variable_k_flydsl_kernel(
                lhs,
                rhs,
                group_offs,
                masked_k=group_lens,
                out_dtype=a.dtype,
            )

        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel import (
            grouped_gemm_bf16_variable_k_flydsl_kernel,
        )

        # trans_c is native here -- the store writes the transposed tile -- so unlike the CK
        # and Triton backends there is no operand swap. group_lens goes in as the per-group
        # valid contraction length, which is what lets group_offs carry padding.
        return grouped_gemm_bf16_variable_k_flydsl_kernel(
            a,
            b,
            group_offs,
            masked_k=group_lens,
            out_dtype=a.dtype,
            trans_c=trans_c,
            cap_cu=_cap_cu(num_cu, a.device),
        )


_GROUPED_GEMM_VARIABLE_K_BACKENDS = {
    BackendType.CK: BackendEntry(GroupedGEMMVariableKCKBackend),
    BackendType.HIPBLASLT: BackendEntry(GroupedGEMMVariableKHipblasltBackend, autotune=False),
    BackendType.TRITON: BackendEntry(GroupedGEMMVariableKTritonBackend),
    BackendType.FLYDSL: BackendEntry(GroupedGEMMVariableKFlyDSLBackend),
}


class GroupedGEMMKernelDispatcher(BaseGroupedGEMMKernelDispatcher):
    _backends = _GROUPED_GEMM_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, a, b, group_lens, group_offs, trans_a, trans_b, num_cu, **kwargs):
        bs = b.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        # bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c
        return (bs, m, n, k, a.dtype, b.dtype, a.dtype, trans_a, trans_b, False)


class GroupedGEMMVariableKKernelDispatcher(BaseGroupedGEMMVariableKKernelDispatcher):
    _backends = _GROUPED_GEMM_VARIABLE_K_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls,
        a,
        b,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        num_cu,
        maybe_pre_sync,
        inplace_add_to_out=False,
        **kwargs,
    ):
        bs = group_lens.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        if trans_c:
            m, n = n, m
        # CK cannot accumulate and FlyDSL only on gfx1250 into an fp32 or an operand-dtype out, while Triton
        # and hipBLASLt can. A cache hit skips can_handle, so overwrite and beta=1 calls must never share a
        # backend choice, nor beta=1 calls into outs of different dtypes.
        return (
            bs,
            m,
            n,
            k,
            a.dtype,
            b.dtype,
            a.dtype,
            trans_a,
            trans_b,
            trans_c,
            maybe_pre_sync,
            inplace_add_to_out,
            getattr(kwargs.get("out"), "dtype", None) if inplace_add_to_out else None,
        )


# -- Segmented weights: b (forward / dgrad) or out (wgrad) is a list of [G_s, ...] tensors whose groups follow
# one another (see grouped_gemm_kernel.MAX_SEGMENTS). The Triton kernels take segments in every direction, the
# gfx1250 FlyDSL kernels in the forward, the dgrad and the accumulating wgrad (the unfused wgrad is one output
# tensor, split afterwards), so the dispatchers below register those alone: a pinned
# backend without segment support raises as for any unregistered backend, and a default other than these falls
# back (an error under PRIMUS_TURBO_STRICT_DISPATCH). The segments call exists to save a copy of the weights,
# so its backends are not tuned against one another, hence autotune=False.


class GroupedGEMMSegmentsTritonBackend(GroupedGEMMTritonBackend):
    """``GroupedGEMMTritonBackend`` with ``b`` given as a list of weight segments."""

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: List[torch.Tensor],
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = True
        supported &= 1 <= len(b) <= MAX_SEGMENTS
        supported &= a.dim() == 2 and all(s.dim() == 3 for s in b)
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and all(s.dtype == b[0].dtype for s in b)
        supported &= b[0].dtype in _COMMON_SUPPORTED_DTYPES
        supported &= not trans_a
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        return supported


class GroupedGEMMSegmentsFlyDSLBackend(KernelBackend):
    """``GroupedGEMMFlyDSLBackend`` with ``b`` given as a list of weight segments, gfx1250 only: the gfx1250
    kernel adds each segment's offset to the expert's slab address in its TDM descriptors, so the call runs
    the same tiles as on the one tensor holding all the groups and gives the same result."""

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: List[torch.Tensor],
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = is_gfx1250()
        supported &= 1 <= len(b) <= MAX_SEGMENTS
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES
        supported &= a.dim() == 2 and all(s.dim() == 3 for s in b)
        supported &= a.dtype in (torch.bfloat16, torch.float16) and all(s.dtype == a.dtype for s in b)
        supported &= not trans_a
        if supported:
            # An empty segment is never read, and its strides are whatever the allocator left.
            full = [s for s in b if s.shape[0]] or b[:1]
            supported &= all(s.shape[1:] == b[0].shape[1:] for s in b)
            supported &= all(s.stride() == full[0].stride() and s.data_ptr() % 16 == 0 for s in full)
            supported &= _cap_cu(num_cu, a.device) == 0
            supported &= _gfx1250_grouped_gemm_shapes_ok(a, b, trans_b)
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: List[torch.Tensor],
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> torch.Tensor:
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_nn_flydsl_kernel,
            grouped_gemm_bf16_nt_flydsl_kernel,
        )

        kernel = grouped_gemm_bf16_nt_flydsl_kernel if trans_b else grouped_gemm_bf16_nn_flydsl_kernel
        return kernel(a, b, group_offs, out_dtype=a.dtype)


class GroupedGEMMSegmentsKernelDispatcher(AutoKernelDispatcher):
    _backends = {
        BackendType.TRITON: BackendEntry(GroupedGEMMSegmentsTritonBackend, autotune=False),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMSegmentsFlyDSLBackend, autotune=False),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, a, b, group_lens, group_offs, trans_a, trans_b, num_cu, **kwargs):
        segment_groups = tuple(s.shape[0] for s in b)
        m = a.shape[0]
        n = b[0].shape[-2] if trans_b else b[0].shape[-1]
        k = a.shape[1]
        return (segment_groups, m, n, k, a.dtype, b[0].dtype, a.dtype, trans_a, trans_b, False)


class GroupedGEMMVariableKSegmentsFlyDSLBackend(GroupedGEMMVariableKFlyDSLBackend):
    """``GroupedGEMMVariableKFlyDSLBackend`` accumulating into output segments (each weight segment's fp32
    ``main_grad``), gfx1250 only: the kernel adds each segment's offset to the expert's output address. ``execute``
    passes ``out`` through as the parent's does."""

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        out: List[torch.Tensor] | None = None,
        **kwargs,
    ) -> bool:
        if not (is_gfx1250() and inplace_add_to_out and out is not None and 1 <= len(out) <= MAX_SEGMENTS):
            return False
        # The overwriting single-output gate covers the operands, the group cap and the shape.
        if not GroupedGEMMVariableKFlyDSLBackend.can_handle(
            a, b, group_lens, group_offs, trans_a, trans_b, trans_c, num_cu, schedule, **kwargs
        ):
            return False
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_variable_k_accum_supported,
        )

        lhs, rhs = (b, a) if trans_c else (a, b)
        out_shape = (lhs.shape[1], rhs.shape[1])
        avg_m = max(1, a.shape[0] // max(group_lens.numel(), 1))
        # An empty segment is never written, and its strides are whatever the allocator left.
        full = [o for o in out if o.shape[0]]
        return (
            grouped_gemm_bf16_variable_k_accum_supported(*out_shape, avg_m)
            and sum(o.shape[0] for o in out) == group_lens.numel()
            and all(
                o.dim() == 3 and tuple(o.shape[1:]) == out_shape and o.dtype == torch.float32 for o in out
            )
            and all(o.is_contiguous() and o.data_ptr() % 16 == 0 for o in full)
        )


class GroupedGEMMVariableKSegmentsKernelDispatcher(AutoKernelDispatcher):
    # Both backends pass ``out`` through to their kernels, which take segments as they are.
    _backends = {
        BackendType.TRITON: BackendEntry(GroupedGEMMVariableKTritonBackend, autotune=False),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMVariableKSegmentsFlyDSLBackend, autotune=False),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls,
        a,
        b,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        num_cu,
        maybe_pre_sync,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        segment_groups = tuple(o.shape[0] for o in out)
        m, n = a.shape[1], b.shape[1]
        if trans_c:
            m, n = n, m
        return (
            segment_groups,
            m,
            n,
            a.shape[0],
            a.dtype,
            b.dtype,
            out[0].dtype,
            trans_a,
            trans_b,
            trans_c,
            maybe_pre_sync,
            inplace_add_to_out,
        )


_torch_custom_op_wrapper = torch.library.custom_op


@_torch_custom_op_wrapper("primus_turbo::grouped_gemm_impl", mutates_args=(), device_types="cuda")
def grouped_gemm_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    num_cu: int | None,
    default_backend: int,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> torch.Tensor:
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)

    kwargs = dict(
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        schedule=schedule,
    )

    out = GroupedGEMMKernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)
    out = grouped_gemm_output_tail_kernel(out, group_offs)
    return out


@_torch_custom_op_wrapper("primus_turbo::grouped_gemm_variable_k_impl", mutates_args=(), device_types="cuda")
def grouped_gemm_variable_k_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    num_cu: int | None,
    default_backend: int,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> torch.Tensor:
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)
    kwargs = dict(
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        schedule=schedule,
    )
    return GroupedGEMMVariableKKernelDispatcher.dispatch(
        default_backend_choice, user_backend_choice, **kwargs
    )


@grouped_gemm_impl.register_fake
def grouped_gemm_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    num_cu: int | None,
    default_backend: int,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 3, f"b must be 3D, got {b.shape}"
    assert a.dtype in [torch.float16, torch.bfloat16], f"a must be float16 or bfloat16, got {a.dtype}"
    assert b.dtype in [torch.float16, torch.bfloat16], f"b must be float16 or bfloat16, got {b.dtype}"
    assert trans_a == False, "Only trans_a=False is supported."

    m = a.shape[1] if trans_a else a.shape[0]
    n = b.shape[-2] if trans_b else b.shape[-1]
    return torch.empty((m, n), device=a.device, dtype=a.dtype)


@_torch_custom_op_wrapper(
    "primus_turbo::grouped_gemm_variable_k_accum_impl", mutates_args={"out"}, device_types="cuda"
)
def grouped_gemm_variable_k_accum_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    num_cu: int | None,
    default_backend: int,
    out: torch.Tensor,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> None:
    """Variable-K grouped BF16/FP16 GEMM that accumulates into ``out``.

    Computes ``out += A^T @ B`` per group, folding the accumulation into the GEMM
    epilogue (beta=1)
    """
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)
    kwargs = dict(
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        schedule=schedule,
        inplace_add_to_out=True,
        out=out,
    )

    # The tuner launches each candidate repeatedly, so tuning on the caller's buffer would add
    # the wgrad once per warmup and timing launch. Whichever switch asks for auto-tune (per op
    # or global), the first lookup of an accumulation key tunes against scratch instead.
    user_selected_backend = user_backend_choice is not None and user_backend_choice.backend is not None
    should_autotune = not user_selected_backend and (
        (user_backend_choice is not None and user_backend_choice.auto_tune)
        or default_backend_choice.auto_tune
        or GlobalBackendManager.auto_tune_enabled()
    )
    tuning_kwargs = None
    if should_autotune and not GroupedGEMMVariableKKernelDispatcher._is_graph_capturing():
        key = GroupedGEMMVariableKKernelDispatcher.make_key(**kwargs)
        if key not in GroupedGEMMVariableKKernelDispatcher._cache:
            tuning_kwargs = {**kwargs, "out": torch.zeros_like(out)}

    GroupedGEMMVariableKKernelDispatcher.dispatch(
        default_backend_choice,
        user_backend_choice,
        tuning_kwargs=tuning_kwargs,
        **kwargs,
    )


@grouped_gemm_variable_k_accum_impl.register_fake
def grouped_gemm_variable_k_accum_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    num_cu: int | None,
    default_backend: int,
    out: torch.Tensor,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> None:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert out.dim() == 3, f"out must be 3D, got {out.shape}"
    return None


@grouped_gemm_variable_k_impl.register_fake
def grouped_gemm_variable_k_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    num_cu: int | None,
    default_backend: int,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert a.dtype in [torch.float16, torch.bfloat16], f"a must be float16 or bfloat16, got {a.dtype}"
    assert b.dtype in [torch.float16, torch.bfloat16], f"b must be float16 or bfloat16, got {b.dtype}"
    assert trans_a and not trans_b, "Only trans_a=True and trans_b=False are supported."

    bs = group_lens.shape[0]
    m = a.shape[1] if trans_a else a.shape[0]
    n = b.shape[-2] if trans_b else b.shape[-1]
    if trans_c:
        m, n = n, m
    return torch.empty((bs, m, n), device=a.device, dtype=a.dtype)


@_torch_custom_op_wrapper("primus_turbo::grouped_gemm_segments_impl", mutates_args=(), device_types="cuda")
def grouped_gemm_segments_impl(
    a: torch.Tensor,
    b: List[torch.Tensor],
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    num_cu: int | None,
    default_backend: int,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> torch.Tensor:
    """``grouped_gemm_impl`` with the weights given as segments ``b[s]`` of shape [G_s, ...], sum(G_s) = G."""
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)
    kwargs = dict(
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        schedule=schedule,
    )
    out = GroupedGEMMSegmentsKernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)
    return grouped_gemm_output_tail_kernel(out, group_offs)


@grouped_gemm_segments_impl.register_fake
def grouped_gemm_segments_impl_meta(
    a: torch.Tensor,
    b: List[torch.Tensor],
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    num_cu: int | None,
    default_backend: int,
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert 1 <= len(b) <= MAX_SEGMENTS, f"b must have 1 to {MAX_SEGMENTS} segments, got {len(b)}"
    assert all(s.dim() == 3 for s in b), f"b segments must be 3D, got {[tuple(s.shape) for s in b]}"
    assert a.dtype in [torch.float16, torch.bfloat16], f"a must be float16 or bfloat16, got {a.dtype}"
    assert trans_a == False, "Only trans_a=False is supported."

    n = b[0].shape[-2] if trans_b else b[0].shape[-1]
    return torch.empty((a.shape[0], n), device=a.device, dtype=a.dtype)


@_torch_custom_op_wrapper(
    "primus_turbo::grouped_gemm_variable_k_segments_accum_impl", mutates_args={"out"}, device_types="cuda"
)
def grouped_gemm_variable_k_segments_accum_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    num_cu: int | None,
    default_backend: int,
    out: List[torch.Tensor],
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> None:
    """``grouped_gemm_variable_k_accum_impl`` into output segments: group g of segment s accumulates into
    ``out[s][g - sum(G_0..G_{s-1})]``, e.g. each weight segment's own gradient buffer. All segments share a dtype.
    """
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)
    GroupedGEMMVariableKSegmentsKernelDispatcher.dispatch(
        default_backend_choice,
        user_backend_choice,
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        schedule=schedule,
        inplace_add_to_out=True,
        out=out,
    )


@grouped_gemm_variable_k_segments_accum_impl.register_fake
def grouped_gemm_variable_k_segments_accum_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    num_cu: int | None,
    default_backend: int,
    out: List[torch.Tensor],
    maybe_pre_sync: bool = False,
    schedule: str = "static",
) -> None:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert 1 <= len(out) <= MAX_SEGMENTS, f"out must have 1 to {MAX_SEGMENTS} segments, got {len(out)}"
    assert all(o.dim() == 3 for o in out), f"out segments must be 3D, got {[tuple(o.shape) for o in out]}"
    return None
