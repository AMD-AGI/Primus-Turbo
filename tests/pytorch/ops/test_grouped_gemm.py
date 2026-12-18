###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch
import triton
import triton.language as tl

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import (
    get_device_compute_capability,
    get_num_cus,
    is_gfx950,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
    grouped_gemm_variable_k_impl,
)
from primus_turbo.pytorch.ops import grouped_gemm
from primus_turbo.triton.grouped_gemm import grouped_gemm_kernel as gg_kernel
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import (
    _get_gg_bf16_vk_alt_kwargs,
    _vk_use_alt,
    grouped_gemm_variable_k_triton_kernel,
)
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    ACCUM_GROUPED_SHAPE,
    DET_DTYPES,
    _det_seed,
    check_determinism,
    check_fused_grad_accum,
    grouped_ref,
    make_generator,
    randn,
    require_gfx950,
    skip_flydsl_on_gfx942,
    unbalanced_group_lens,
)
from tests.pytorch.ops.gemm_shapes_helper import GROUPED_GEMM_SHAPES
from tests.pytorch.ref.gemm_ref import (
    generate_grouped_gemm_group_lens,
    grouped_gemm_ref,
)
from tests.pytorch.test_utils import compute_snr, get_tolerances

# On gfx1250 too: bf16 grouped GEMM through the backend registry is Triton plus the FlyDSL WMMA / TDM
# kernels of grouped_gemm_bf16_kernel_gfx1250.py.
pytestmark = pytest.mark.gfx1250

# (backend, auto_tune, reduce_num_cu): auto_tune is ignored under a pinned backend, and
# hipBLASLt (which the tuner may pick) rejects a reduced CU count.
_FUNC_BACKEND_CONFIGS = [
    (None, False, 0),
    (None, False, 32),
    (None, True, 0),
    (BackendType.CK, False, 0),
    (BackendType.CK, False, 32),
    (BackendType.HIPBLASLT, False, 0),
    (BackendType.TRITON, False, 0),
    (BackendType.TRITON, False, 32),
    (BackendType.FLYDSL, False, 0),
    (BackendType.FLYDSL, False, 32),
]


@pytest.mark.parametrize("B, M, N, K", GROUPED_GEMM_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("backend, auto_tune, reduce_num_cu", _FUNC_BACKEND_CONFIGS)
def test_grouped_gemm_func(B, M, N, K, dtype, trans_b, backend, auto_tune, reduce_num_cu):
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if backend is BackendType.CK and get_device_compute_capability() == (12, 5):
        # CK is gated off on gfx1250 twice over: setup.py force-disables the CK backend
        # for this arch, and GroupedGEMM{,VariableK}CKBackend.can_handle carries
        # `not is_gfx1250()`. A pinned backend that can_handle declines raises rather
        # than falling back, so this combination cannot pass by construction.
        pytest.skip("CK has no gfx1250 support (backend not built, and can_handle declines)")

    if backend is BackendType.FLYDSL:
        # Two ports exist: gfx950 (mfma_f32_16x16x32_bf16) and gfx1250
        # (v_wmma_f32_16x16x32_bf16). An explicitly pinned backend that can_handle
        # declines is an error, not a fallback, so every combination reaching the
        # backend has to be one it accepts.
        if get_device_compute_capability() not in ((9, 5), (12, 5)):
            pytest.skip("FlyDSL bf16 grouped GEMM is implemented for gfx950 and gfx1250 only")
        if reduce_num_cu > 0 and get_device_compute_capability() == (12, 5):
            # cap_cu is not implemented on gfx1250: the kernel launches one workgroup
            # per output tile with no persistent loop for a CU budget to bound, so
            # can_handle declines a partial grid rather than accepting and ignoring it.
            pytest.skip("FlyDSL gfx1250 does not support reduce_num_cu > 0 (cap_cu unimplemented)")

    # TODO(xiaobochen-amd): On gfx942, the hipBLASLt path can exhibit
    # intermittent/flake failures when M <= 512. This has not been reproduced on MI355.
    # We skip for now to keep CI stable while we investigate the root cause.
    # (Also skip when auto_tune=True because the tuner may select hipBLASLt.)
    if (
        M <= 512
        and (backend is BackendType.HIPBLASLT or auto_tune is True)
        and get_device_compute_capability() == (9, 4)
    ):
        pytest.skip(
            "Intermittent flake on gfx942 with hipBLASLt when M <= 512; "
            "skipping pending root-cause investigation (not reproduced on MI355)."
        )

    # Set backend and auto_tune config
    GlobalBackendManager.set_grouped_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(auto_tune)

    device = "cuda"
    props = torch.cuda.get_device_properties(device)
    num_cu = props.multi_processor_count - reduce_num_cu

    group_lens = generate_grouped_gemm_group_lens(B, M, balance=False).to(device)
    print(B, M, N, K, dtype, trans_b, num_cu, backend, auto_tune)

    b_shape = (B, N, K) if trans_b else (B, K, N)

    a = torch.randn((B * M, K), dtype=torch.float32, device=device)
    b = torch.randn(b_shape, dtype=torch.float32, device=device)
    a = a.to(dtype).requires_grad_(True)
    b = b.to(dtype).requires_grad_(True)

    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)

    # FWD
    out = grouped_gemm(a, b, group_lens, trans_b=trans_b, num_cu=num_cu)
    out_ref = grouped_gemm_ref(a_ref, b_ref, group_lens.clone(), trans_b)
    torch.testing.assert_close(out_ref, out, **get_tolerances(dtype))

    # BWD
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out.backward(grad_out)

    # Set SNR threshold based on dtype
    snr_threshold = 45 if dtype == torch.bfloat16 else 50

    out_snr = compute_snr(out_ref, out)
    print(f"Out-SNR: {out_snr:.2f} dB")
    assert out_snr > snr_threshold, f"out_snr too low (threshold: {snr_threshold} dB)"

    a_grad_snr = compute_snr(a_ref.grad, a.grad)
    print(f"AGrad-SNR: {a_grad_snr:.2f} dB")
    assert a_grad_snr > snr_threshold, f"a_grad_snr too low (threshold: {snr_threshold} dB)"

    b_grad_snr = compute_snr(b_ref.grad, b.grad)
    print(f"BGrad-SNR: {b_grad_snr:.2f} dB")
    assert b_grad_snr > snr_threshold, f"b_grad_snr too low (threshold: {snr_threshold} dB)"
    torch.testing.assert_close(a_ref.grad, a.grad, **get_tolerances(dtype))
    torch.testing.assert_close(b_ref.grad, b.grad, **get_tolerances(dtype))

    # Reset config and caches
    GlobalBackendManager.reset()


def generate_grouped_gemm_group_lens_with_zeros(b, m, num_zero):
    assert num_zero < b, f"num_zero ({num_zero}) must be less than b ({b})"

    total = b * m
    num_nonzero = b - num_zero
    group_lens = torch.zeros(b, dtype=torch.int64)

    nonzero_indices = torch.randperm(b)[:num_nonzero]

    base = total // num_nonzero
    remainder = total % num_nonzero

    group_lens[nonzero_indices] = base
    group_lens[nonzero_indices[:remainder]] += 1

    return group_lens


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("num_zero", [0, 2])
@pytest.mark.parametrize("backend", [None, BackendType.TRITON, BackendType.HIPBLASLT])
def test_grouped_gemm_fused_grad_accum(dtype, trans_b, num_zero, backend):
    """``fuse_bgrad_accum_pattern`` must leave ``main_grad`` holding previous + wgrad.

    The fused path hands the weight's ``main_grad`` to the wgrad GEMM as a beta=1
    accumulate target instead of returning a gradient for autograd to add on top, so
    the check is that the buffer moved by exactly the wgrad the ordinary path produces.
    Experts that got no tokens must come out untouched rather than zeroed -- zeroing
    an empty group's slice is right for a fresh output buffer but would wipe the
    caller's running sum here.
    """
    # A pinned backend exercises that backend's beta=1 accumulate epilogue; ``None``
    # leaves the dispatcher to resolve one, which is how training actually runs.
    GlobalBackendManager.set_grouped_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)
    _check_fused_grad_accum(dtype, trans_b, num_zero)
    GlobalBackendManager.reset()


@pytest.mark.parametrize("auto_tune", ["per_op", "global"])
def test_grouped_gemm_fused_grad_accum_auto_tune(auto_tune, request):
    """Auto-tuning the accumulating wgrad must leave ``main_grad`` holding previous + wgrad.

    The tuner launches every candidate repeatedly, so timing them on the caller's buffer
    would add the wgrad once per launch. The baseline backward runs first and tunes the
    same shapes for an overwriting wgrad; that choice must not reach the accumulating
    call either, since the backend picked to overwrite may be unable to accumulate.
    """
    GlobalBackendManager.reset()
    request.addfinalizer(GlobalBackendManager.reset)
    if auto_tune == "per_op":
        GlobalBackendManager.set_grouped_gemm_backend(precision=PrecisionType.BF16_FP16_FP32, auto_tune=True)
    else:
        GlobalBackendManager.set_auto_tune(True)
    _check_fused_grad_accum(torch.bfloat16, trans_b=True, num_zero=0)


def _check_fused_grad_accum(dtype, trans_b, num_zero):
    """Ordinary backward, then the fused one on a copy: ``main_grad`` must move by the wgrad."""
    B, M, N, K = 4, 256, 512, 256
    device = "cuda"
    torch.manual_seed(42)

    if num_zero:
        group_lens = generate_grouped_gemm_group_lens_with_zeros(B, M, num_zero=num_zero).to(device)
    else:
        group_lens = generate_grouped_gemm_group_lens(B, M, balance=False).to(device)

    b_shape = (B, N, K) if trans_b else (B, K, N)
    a = torch.randn((B * M, K), dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(b_shape, dtype=dtype, device=device, requires_grad=True)
    grad_out = torch.randn((B * M, N), dtype=dtype, device=device)
    a_fused = a.detach().clone().requires_grad_(True)
    b_fused = b.detach().clone().requires_grad_(True)

    # Baseline: ordinary autograd, b.grad holds the weight gradient.
    out = grouped_gemm(a, b, group_lens, trans_b=trans_b)
    out.backward(grad_out)

    # Fused: the wgrad is accumulated into a pre-seeded main_grad buffer.
    previous = torch.randn(b_fused.shape, dtype=torch.float32, device=device)
    b_fused.main_grad = previous.clone()
    b_fused.grad_added_to_main_grad = False

    out_fused = grouped_gemm(
        a_fused, b_fused, group_lens, trans_b=trans_b, fuse_bgrad_accum_pattern="megatron"
    )
    out_fused.backward(grad_out)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_fused, out)
    assert b_fused.grad_added_to_main_grad is True, "weight must be flagged during forward"
    torch.testing.assert_close(a.grad, a_fused.grad, **get_tolerances(dtype))

    # Compare the accumulated buffer rather than the wgrad recovered by subtracting
    # `previous`: that subtraction cancels the leading digits and blows the rounding up
    # past any sensible tolerance. Tolerances follow the GEMM's dtype, since the
    # baseline wgrad was rounded to it before autograd stored it.
    expected = previous + b.grad.float()
    torch.testing.assert_close(b_fused.main_grad, expected, **get_tolerances(dtype))


@pytest.mark.parametrize("B", [8])
@pytest.mark.parametrize("M", [2048])
@pytest.mark.parametrize("N_K", [(4096, 4096)])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("trans_b", [True])
@pytest.mark.parametrize("backend", [BackendType.CK])
@pytest.mark.parametrize("num_zero", [1, 2])
def test_grouped_gemm_with_zero_length_groups(B, M, N_K, dtype, trans_b, backend, num_zero):
    GlobalBackendManager.set_grouped_gemm_backend(backend)

    device = "cuda"
    N, K = N_K
    group_lens = generate_grouped_gemm_group_lens_with_zeros(B, M, num_zero=num_zero).to(device)
    print(B, M, N, K, dtype, trans_b, backend, num_zero)
    print(f"group_lens: {group_lens}")

    b_shape = (B, N, K) if trans_b else (B, K, N)
    a = torch.randn((B * M, K), dtype=torch.float32, device=device)
    b = torch.randn(b_shape, dtype=torch.float32, device=device)
    a = a.to(dtype).requires_grad_(True)
    b = b.to(dtype).requires_grad_(True)

    zero_mask = group_lens == 0
    zero_count = int(zero_mask.sum().item())
    assert zero_count == num_zero, (
        f"expected num_zero={num_zero}, but got {zero_count}; group_lens={group_lens}"
    )
    zero_indices = torch.nonzero(zero_mask, as_tuple=False).flatten().tolist()
    print(f"zero_indices: {zero_indices}")

    out = grouped_gemm(a, b, group_lens, trans_b=trans_b)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert b.grad is not None
    for idx in zero_indices:
        torch.testing.assert_close(
            b.grad[idx],
            torch.zeros_like(b.grad[idx]),
            rtol=0.0,
            atol=0.0,
            msg=f"Expected b.grad[{idx}] to be all zeros when group_len==0 (group_lens={group_lens}).",
        )

    GlobalBackendManager.reset()


# Empty groups before non-empty ones: a backend that skips an empty group must still step past
# its weight slice, or every later group runs with a neighbour's weights.
EMPTY_GROUP_LENS = [
    [256, 0, 256, 256],  # empty in the middle
    [0, 256, 256, 256],  # empty first
    [256, 256, 256, 0],  # empty last
    [300, 0, 17, 0, 0, 211, 0, 496],  # ragged, several empty
]


@pytest.mark.parametrize("group_lens_list", EMPTY_GROUP_LENS)
@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("backend", [BackendType.HIPBLASLT, BackendType.TRITON, BackendType.CK])
def test_grouped_gemm_empty_groups_match_reference(group_lens_list, trans_b, backend):
    """Forward and both gradients of every group against a per-group fp32 reference,
    with empty groups anywhere in ``group_lens``."""
    if backend is BackendType.CK and get_device_compute_capability() == (12, 5):
        pytest.skip("CK has no gfx1250 support")
    dtype, device = torch.bfloat16, "cuda"
    N, K = 512, 256
    G = len(group_lens_list)
    group_lens = torch.tensor(group_lens_list, dtype=torch.int64, device=device)
    M = sum(group_lens_list)

    torch.manual_seed(0)
    b_shape = (G, N, K) if trans_b else (G, K, N)
    a = torch.randn((M, K), dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(b_shape, dtype=dtype, device=device, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)

    GlobalBackendManager.set_grouped_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)
    try:
        out = grouped_gemm(a, b, group_lens, trans_b=trans_b)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
    finally:
        GlobalBackendManager.reset()
    out_ref = grouped_gemm_ref(a_ref, b_ref, group_lens, trans_b)
    out_ref.backward(grad_out)

    tol = get_tolerances(dtype)
    start = 0
    for g, n in enumerate(group_lens_list):
        rows = slice(start, start + n)
        msg = f"{backend.name} group {g} of group_lens={group_lens_list}, trans_b={trans_b}"
        torch.testing.assert_close(out[rows], out_ref[rows], **tol, msg=f"out: {msg}")
        torch.testing.assert_close(a.grad[rows], a_ref.grad[rows], **tol, msg=f"a.grad: {msg}")
        torch.testing.assert_close(b.grad[g], b_ref.grad[g], **tol, msg=f"b.grad: {msg}")
        start += n


# ---------------------------------------------------------------------------
# Work-stealing tests
#
# Public API: ``schedule="work_steal"`` enables the work-stealing kernel on
# the Triton and CK backends. The integration tests use the public API
# end-to-end (forward + backward via autograd). Per-ws_mode kernel
# correctness is covered by the lower-level ``grouped_gemm_triton_kernel``
# test that follows (the public API exposes only ``"static" | "work_steal"``;
# internal modes ``"global" / "per-xcd" / "hierarchical"`` are kernel-level
# tuning knobs).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B, M, N, K", [(4, 4096, 2048, 1536), (8, 1024, 4096, 7168), (8, 4096, 2048, 1536)])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("backend", [BackendType.TRITON, BackendType.CK])
def test_grouped_gemm_schedule_work_steal(B, M, N, K, dtype, trans_b, backend):
    """``schedule="work_steal"`` on each WS-capable backend matches the static
    path bit-for-bit for forward and backward (per-tile accumulator order is
    identical to the static schedule; there is no cross-tile reduction)."""
    # CK WS is gfx950-only (see GroupedGEMMCKBackend.can_handle): the kernel
    # body is stubbed out on gfx942 due to the 64 KB LDS budget, and the
    # backend advertises unsupported so the dispatcher raises. Skip the
    # combination on non-gfx950 hardware.
    if backend is BackendType.CK and get_device_compute_capability() != (9, 5):
        pytest.skip("CK schedule='work_steal' is gfx950-only (LDS budget)")

    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    GlobalBackendManager.set_grouped_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)

    device = "cuda"
    group_lens = generate_grouped_gemm_group_lens(B, M, balance=False).to(device)

    b_shape = (B, N, K) if trans_b else (B, K, N)
    a0 = torch.randn((B * M, K), dtype=torch.float32, device=device).to(dtype)
    b0 = torch.randn(b_shape, dtype=torch.float32, device=device).to(dtype)

    # Static reference
    a_ref = a0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    out_ref = grouped_gemm(a_ref, b_ref, group_lens, trans_b=trans_b, schedule="static")
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)

    # Work-stealing
    a_ws = a0.clone().requires_grad_(True)
    b_ws = b0.clone().requires_grad_(True)
    out_ws = grouped_gemm(a_ws, b_ws, group_lens, trans_b=trans_b, schedule="work_steal")
    out_ws.backward(grad_out)

    torch.testing.assert_close(out_ref, out_ws, rtol=0.0, atol=0.0)
    torch.testing.assert_close(a_ref.grad, a_ws.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(b_ref.grad, b_ws.grad, rtol=0.0, atol=0.0)

    GlobalBackendManager.reset()


@pytest.mark.parametrize("backend", [BackendType.TRITON, BackendType.CK])
def test_grouped_gemm_schedule_work_steal_single_group(backend):
    """Single-group degenerate case (G=1): the dispatcher special-cases this
    to call non-grouped gemm; ``schedule`` must be accepted (and ignored)
    in that branch."""
    GlobalBackendManager.set_grouped_gemm_backend(backend)
    device = "cuda"
    torch.manual_seed(0)
    M, K, N = 1024, 1280, 2560
    a = torch.randn(M, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(1, N, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    group_lens = torch.tensor([M], dtype=torch.int64, device=device)

    out_ws = grouped_gemm(a, b, group_lens, trans_b=True, schedule="work_steal")
    out_ref = a @ b.squeeze(0).t()
    torch.testing.assert_close(out_ref, out_ws, **get_tolerances(torch.bfloat16))
    GlobalBackendManager.reset()


def test_grouped_gemm_schedule_work_steal_rejects_hipblaslt():
    """Explicit selection of HIPBLASLT together with ``schedule="work_steal"``
    must fail at dispatch -- hipblaslt has no WS kernel and advertises only
    ``"static"`` via ``can_handle``."""
    GlobalBackendManager.set_grouped_gemm_backend(BackendType.HIPBLASLT)
    device = "cuda"
    torch.manual_seed(0)
    B, M, K, N = 4, 1024, 1280, 2560
    a = torch.randn(B * M, K, device=device, dtype=torch.bfloat16)
    b = torch.randn(B, N, K, device=device, dtype=torch.bfloat16)
    group_lens = torch.full((B,), M, dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="cannot handle"):
        grouped_gemm(a, b, group_lens, trans_b=True, schedule="work_steal")
    GlobalBackendManager.reset()


@pytest.mark.parametrize("num_cu", [64, 128, 240, 256])
def test_grouped_gemm_schedule_work_steal_rejects_num_cu(num_cu):
    """``schedule="work_steal"`` combined with an explicit ``num_cu`` must
    raise: the WS heuristic and per-XCD slot layout assume the persistent
    grid spans every XCD, so partial-grid launches are unsupported at the
    public op layer."""
    GlobalBackendManager.set_grouped_gemm_backend(BackendType.TRITON)
    device = "cuda"
    torch.manual_seed(0)
    B, M, K, N = 4, 1024, 1280, 2560
    a = torch.randn(B * M, K, device=device, dtype=torch.bfloat16)
    b = torch.randn(B, N, K, device=device, dtype=torch.bfloat16)
    group_lens = torch.full((B,), M, dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="num_cu=None"):
        grouped_gemm(a, b, group_lens, trans_b=True, num_cu=num_cu, schedule="work_steal")
    GlobalBackendManager.reset()


# ---------------------------------------------------------------------------
# Kernel-level WS test: cover each ws_mode (the internal tuning knob) at the
# low-level ``grouped_gemm_triton_kernel`` entry point. Not reachable from
# the public API, which exposes only ``"static" | "work_steal"``.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ws_mode", ["auto", "global", "per-xcd", "hierarchical"])
@pytest.mark.parametrize("trans_b", [True, False])
def test_grouped_gemm_triton_kernel_ws_modes(ws_mode, trans_b):
    """Each WS mode produces bit-identical output to the static-stride kernel
    at the low-level Triton entry point."""
    from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import (
        grouped_gemm_triton_kernel,
    )

    device = "cuda"
    torch.manual_seed(0)
    B, M, N, K = 4, 4096, 2048, 1536
    a = torch.randn((B * M, K), dtype=torch.bfloat16, device=device)
    b_shape = (B, N, K) if trans_b else (B, K, N)
    b = torch.randn(b_shape, dtype=torch.bfloat16, device=device)
    group_lens = generate_grouped_gemm_group_lens(B, M, balance=True).to(device)
    group_offs = torch.zeros(B + 1, dtype=torch.int64, device=device)
    group_offs[1:] = torch.cumsum(group_lens, dim=0)

    out_ref = grouped_gemm_triton_kernel(a, b, group_offs, trans_b=trans_b, work_steal=False)
    out_ws = grouped_gemm_triton_kernel(a, b, group_offs, trans_b=trans_b, work_steal=True, ws_mode=ws_mode)
    torch.testing.assert_close(out_ref, out_ws, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("num_cu", [4, 6, 7, 8, 16])
@pytest.mark.parametrize("ws_mode", ["per-xcd", "hierarchical"])
def test_grouped_gemm_triton_kernel_ws_num_cu_below_num_xcds(num_cu, ws_mode):
    """Regression: ``num_cu < NUM_XCDS`` (=8) on a per-XCD-style ws_mode used
    to silently drop tiles in the gap between ``num_cu * per_xcd`` and
    ``NUM_XCDS * per_xcd`` (phase-2 started past where phase-1 actually
    ended). With the ``ACTIVE_XCDS = min(NUM_SMS, NUM_XCDS)`` fix the kernel
    matches static at any grid size. (The public API now blocks num_cu
    together with schedule="work_steal", but the low-level kernel entry
    point still accepts the combination -- belt-and-braces defense.)"""
    from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import (
        grouped_gemm_triton_kernel,
    )

    device = "cuda"
    torch.manual_seed(0)
    B, M, N, K = 4, 1024, 2048, 1408
    a = torch.randn((B * M, K), dtype=torch.bfloat16, device=device)
    b = torch.randn((B, N, K), dtype=torch.bfloat16, device=device)
    group_lens = torch.full((B,), M, dtype=torch.int64, device=device)
    group_offs = torch.zeros(B + 1, dtype=torch.int64, device=device)
    group_offs[1:] = torch.cumsum(group_lens, dim=0)

    out_ref = grouped_gemm_triton_kernel(a, b, group_offs, trans_b=True, work_steal=False)
    out_ws = grouped_gemm_triton_kernel(
        a, b, group_offs, trans_b=True, num_cu=num_cu, work_steal=True, ws_mode=ws_mode
    )
    torch.testing.assert_close(out_ref, out_ws, rtol=0.0, atol=0.0)


@pytest.mark.skipif(
    get_device_compute_capability() != (9, 5),
    reason="CK WS kernel body is stubbed on non-gfx950 (LDS budget); the "
    "cpp op would produce a no-op result. See GroupedGEMMCKBackend.can_handle.",
)
@pytest.mark.parametrize("num_cu", [4, 6, 7, 8, 16])
def test_ck_grouped_gemm_op_ws_num_cu_below_num_xcds(num_cu):
    """Regression: ``num_cu < NUM_XCDS_WS`` (=8) on the CK WS kernel used to
    silently drop tiles in the gap between ``num_cu * per_xcd`` and
    ``NUM_XCDS_WS * per_xcd`` (phase 2 starting past where phase 1 actually
    ended). With the ``active_xcds = min(gridDim.x, NUM_XCDS_WS)`` fix the
    kernel matches static at any grid size. Mirrors the equivalent Triton
    regression in ``test_grouped_gemm_triton_kernel_ws_num_cu_below_num_xcds``.
    (The public API rejects num_cu != None + schedule="work_steal", but the
    cpp op ``ck_grouped_gemm`` still accepts the combination -- belt-and-
    braces.)"""
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_ck_ws_heuristic import (
        approximate_ck_standard_total_tiles,
        resolve_ck_ws_local_per_xcd,
    )
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
        _get_ck_ws_counter,
    )

    device = "cuda"
    torch.manual_seed(0)
    B, M, N, K = 4, 1024, 2048, 1408
    a = torch.randn((B * M, K), dtype=torch.bfloat16, device=device)
    b = torch.randn((B, N, K), dtype=torch.bfloat16, device=device)
    group_lens = torch.full((B,), M, dtype=torch.int64, device=device)
    group_offs = torch.zeros(B + 1, dtype=torch.int64, device=device)
    group_offs[1:] = torch.cumsum(group_lens, dim=0)

    # Static reference (no WS).
    out_ref = torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm(
        a, b, group_lens, group_offs, False, True, num_cu, False, None, 0
    )
    # Force a per-XCD-style local_per_xcd so phase 1 actually runs and the
    # gap bug (pre-fix) would surface.
    total_tiles = approximate_ck_standard_total_tiles(a.size(0), B, N)
    local_per_xcd = resolve_ck_ws_local_per_xcd("per-xcd", total_tiles, num_cu, kernel_kind="standard")
    counter = _get_ck_ws_counter(a.device)
    out_ws = torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm(
        a, b, group_lens, group_offs, False, True, num_cu, True, counter, local_per_xcd
    )
    torch.testing.assert_close(out_ref, out_ws, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Over-allocated output tail must be zeroed (mirrors the FP8/FP4 sibling tests).
# ---------------------------------------------------------------------------
def _poison_alloc_pool(shape, dtype, device, sentinel, n=24):
    """Fill and free caching-allocator blocks of ``shape`` with ``sentinel`` so a
    subsequent same-shape allocation reuses a dirty (non-zero) block instead of a
    fresh, driver-zeroed page. Lets us detect output regions the kernel never wrote."""
    blocks = [torch.full(shape, sentinel, dtype=dtype, device=device) for _ in range(n)]
    for x in blocks:
        x.add_(0.0)
    del blocks


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("backend", [BackendType.CK, BackendType.HIPBLASLT, BackendType.TRITON])
def test_grouped_gemm_padded_tail_zeroed(dtype, trans_b, backend):
    """Over-allocated output tail [sum(group_lens):M_total] must be zeroed, not left as
    caching-allocator garbage."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    torch.manual_seed(42)
    device = "cuda:0"
    G, K, N = 8, 2048, 2880
    group_lens = torch.tensor([4096, 0, 3072, 0, 0, 5120, 0, 0], dtype=torch.int64, device=device)
    S = int(group_lens.sum())
    PAD = 224
    M_total = S + PAD  # simulate over-allocated (fixed-capacity permute) activation rows
    sentinel = 12288.0  # exactly representable in bf16 and fp16
    print(f"\ndtype={dtype}, trans_b={trans_b}, backend={backend}, S={S}, M_total={M_total}")

    GlobalBackendManager.set_grouped_gemm_backend(backend)

    b_shape = (G, N, K) if trans_b else (G, K, N)
    a = torch.randn((M_total, K), dtype=dtype, device=device)
    b = torch.randn(b_shape, dtype=dtype, device=device)

    # Warm up (JIT/autotune), then poison the pool so any unwritten padding rows
    # surface the sentinel instead of a fresh zeroed page.
    grouped_gemm(a, b, group_lens, trans_b=trans_b)
    torch.cuda.synchronize()
    _poison_alloc_pool((M_total, N), dtype, device, sentinel)

    out = grouped_gemm(a, b, group_lens, trans_b=trans_b)
    torch.cuda.synchronize()

    pad_tail = out[S:M_total]
    assert torch.isfinite(pad_tail).all(), f"{backend.name}: padding tail non-finite"
    torch.testing.assert_close(
        pad_tail,
        torch.zeros_like(pad_tail),
        rtol=0.0,
        atol=0.0,
        msg=f"{backend.name}: padding tail [{S}:{M_total}] must be zeroed",
    )

    GlobalBackendManager.reset()


# test_grouped_gemm_func covers the pair through autograd; this pins the variable-K op the way
# the backward calls it, so the wgrad's own edges get their own matrix: ragged group lengths, an
# OUT_M off the block grid, and the expert count at the cap.
@pytest.mark.parametrize(
    "B, M, N, K",
    [
        (1, 512, 2048, 1536),
        (4, 256, 320, 2880),
        (16, 512, 512, 768),
        (64, 256, 2048, 1536),
        (64, 512, 320, 2880),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("trans_c", [False, True])
@pytest.mark.parametrize("backend", [BackendType.TRITON, BackendType.FLYDSL], ids=["TRITON", "FLYDSL"])
def test_grouped_gemm_variable_k_backend(B, M, N, K, dtype, trans_c, backend):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if backend is BackendType.FLYDSL and get_device_compute_capability() not in ((9, 5), (12, 5)):
        pytest.skip("FlyDSL bf16 variable-K grouped GEMM is implemented for gfx950 and gfx1250 only")

    torch.manual_seed(42)
    device = "cuda"

    group_lens = generate_grouped_gemm_group_lens(B, M, balance=False).to(device)
    group_offs = torch.zeros(B + 1, dtype=torch.int64, device=device)
    group_offs[1:] = group_lens.cumsum(0)
    total_m = int(group_offs[-1].item())

    a = torch.randn((total_m, N), dtype=dtype, device=device)
    b = torch.randn((total_m, K), dtype=dtype, device=device)

    GlobalBackendManager.set_grouped_gemm_backend(None)
    GlobalBackendManager.set_auto_tune(False)
    out = grouped_gemm_variable_k_impl(
        a,
        b,
        group_lens,
        group_offs,
        trans_a=True,
        trans_b=False,
        trans_c=trans_c,
        num_cu=None,
        default_backend=backend.value,
    )

    ref = torch.stack(
        [
            (
                a[int(group_offs[g]) : int(group_offs[g + 1])].float().T
                @ b[int(group_offs[g]) : int(group_offs[g + 1])].float()
            )
            for g in range(B)
        ]
    ).to(dtype)
    if trans_c:
        ref = ref.transpose(1, 2).contiguous()

    assert out.shape == ref.shape
    snr = compute_snr(ref, out)
    assert snr > 45.0, f"snr {snr:.2f} dB too low"
    torch.testing.assert_close(out, ref, **get_tolerances(dtype))


# An OUT_N that is not a multiple of the tile width leaves a partial last N tile. With beta=1 every
# output store is a read-modify-write, so columns of that tile must not be stored onto another tile's
# columns: the wgrad would be added twice whenever the two tiles do not run at the same moment. A
# one-CTA grid runs every tile in turn, which makes that failure deterministic instead of a race.
@pytest.mark.parametrize("OUT_M, OUT_N", [(512, 320), (320, 2880)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("work_steal", [False, True], ids=["static", "work_steal"])
def test_grouped_gemm_variable_k_triton_accumulate_partial_n_tile(OUT_M, OUT_N, dtype, work_steal):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    torch.manual_seed(42)
    device = "cuda"
    B, M = 3, 512

    group_lens = generate_grouped_gemm_group_lens(B, M, balance=False).to(device)
    group_offs = torch.zeros(B + 1, dtype=torch.int64, device=device)
    group_offs[1:] = group_lens.cumsum(0)
    total_m = int(group_offs[-1].item())

    lhs = torch.randn((total_m, OUT_M), dtype=dtype, device=device)
    rhs = torch.randn((total_m, OUT_N), dtype=dtype, device=device)
    previous = torch.randn((B, OUT_M, OUT_N), dtype=torch.float32, device=device)
    wgrad = torch.stack(
        [
            lhs[int(group_offs[g]) : int(group_offs[g + 1])].float().T
            @ rhs[int(group_offs[g]) : int(group_offs[g + 1])].float()
            for g in range(B)
        ]
    )

    out = previous.clone()
    grouped_gemm_variable_k_triton_kernel(
        lhs, rhs, group_offs, num_cu=1, work_steal=work_steal, beta=1.0, out=out
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(out, previous + wgrad, rtol=1e-4, atol=1e-3)


# beta=1 on the whole GPU, static and work-stealing, at an MoE wgrad shape with a partial last N tile and an
# empty group, into an fp32 main_grad and a bf16 one. On gfx950 the fp32 static case runs the two-CTA launch
# (asserted below); the others, and every case on other archs, run the overwrite tile.
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("work_steal", [False, True], ids=["static", "work_steal"])
def test_grouped_gemm_variable_k_triton_accumulate_full_grid(out_dtype, work_steal):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    torch.manual_seed(7)
    device = "cuda"
    OUT_M, OUT_N = 1536, 2880
    group_lens = torch.tensor([700, 0, 1300, 381], dtype=torch.int64, device=device)
    B = group_lens.numel()
    group_offs = torch.zeros(B + 1, dtype=torch.int64, device=device)
    group_offs[1:] = group_lens.cumsum(0)
    total_m = int(group_offs[-1].item())

    lhs = torch.randn((total_m, OUT_M), dtype=torch.bfloat16, device=device)
    rhs = torch.randn((total_m, OUT_N), dtype=torch.bfloat16, device=device)
    previous = torch.randn((B, OUT_M, OUT_N), dtype=torch.float32, device=device).to(out_dtype)
    wgrad = torch.stack(
        [
            lhs[int(group_offs[g]) : int(group_offs[g + 1])].float().T
            @ rhs[int(group_offs[g]) : int(group_offs[g + 1])].float()
            for g in range(B)
        ]
    )

    cus = get_num_cus()
    two_ctas = gg_kernel._get_gg_bf16_vk_accum_launch(cus, cus, out_dtype, work_steal)
    if is_gfx950() and out_dtype == torch.float32 and not work_steal:
        assert two_ctas is not None and two_ctas[-1] == 2 * cus

    out = previous.clone()
    grouped_gemm_variable_k_triton_kernel(lhs, rhs, group_offs, work_steal=work_steal, beta=1.0, out=out)
    torch.cuda.synchronize()

    expected = (previous.float() + wgrad).to(out_dtype)
    torch.testing.assert_close(out, expected, **get_tolerances(out_dtype))
    torch.testing.assert_close(out[1], previous[1], rtol=0, atol=0)  # the empty group is left as it was


# The accumulating tile sums each output element's K terms in the order the overwrite tile does, so a
# fused fp32 accumulation equals previous + the fp32 wgrad bit for bit, whatever tile either runs.
@pytest.mark.parametrize("num_cu", [None, 64], ids=["two_ctas_per_cu", "num_cu_64"])
def test_grouped_gemm_variable_k_triton_accumulate_matches_overwrite_bitwise(num_cu):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    torch.manual_seed(11)
    device = "cuda"
    group_lens = torch.tensor([1078, 995, 1084, 1047], dtype=torch.int64, device=device)
    B = group_lens.numel()
    group_offs = torch.zeros(B + 1, dtype=torch.int64, device=device)
    group_offs[1:] = group_lens.cumsum(0)
    total_m = int(group_offs[-1].item())
    lhs = torch.randn((total_m, 1024), dtype=torch.bfloat16, device=device)
    rhs = torch.randn((total_m, 768), dtype=torch.bfloat16, device=device)
    previous = torch.randn((B, 1024, 768), dtype=torch.float32, device=device)

    wgrad = torch.empty_like(previous)
    grouped_gemm_variable_k_triton_kernel(lhs, rhs, group_offs, num_cu=num_cu, out=wgrad)
    out = previous.clone()
    grouped_gemm_variable_k_triton_kernel(lhs, rhs, group_offs, num_cu=num_cu, beta=1.0, out=out)
    torch.cuda.synchronize()

    assert torch.equal(out, previous + wgrad)


@pytest.fixture
def vk_accum_launch(monkeypatch):
    from primus_turbo.triton.grouped_gemm import grouped_gemm_kernel as gg_kernel

    def launch(gfx950, num_sms, device_num_cus=256, out_dtype=torch.float32, work_steal=False):
        monkeypatch.setattr(gg_kernel, "is_gfx950", lambda: gfx950)
        return gg_kernel._get_gg_bf16_vk_accum_launch(num_sms, device_num_cus, out_dtype, work_steal)

    return launch


def test_variable_k_accumulate_launch_gfx950(vk_accum_launch):
    # The whole GPU: two CTAs per CU, on a tile that leaves room for them (at most 128x128 on 4 warps).
    bm, bn, _, warps, _, waves_per_eu, grid = vk_accum_launch(True, 256)
    assert grid == 512 and waves_per_eu == 2 and bm * bn <= 128 * 128 and warps <= 4
    # Any cap below the device's CUs, even by one, keeps one CTA per CU: the grid stays within the cap.
    for num_sms in (255, 64):
        assert vk_accum_launch(True, num_sms)[-1] == num_sms
    # A cap at or above the device's CUs is the whole GPU.
    assert vk_accum_launch(True, 300)[-1] == 600


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_variable_k_accumulate_launch_16bit_out(vk_accum_launch, out_dtype):
    # A 16-bit main_grad keeps the overwrite config.
    assert vk_accum_launch(True, 256, out_dtype=out_dtype) is None


def test_variable_k_accumulate_launch_keeps_work_stealing_and_other_archs(vk_accum_launch):
    # The work-stealing schedule and other archs keep the overwrite config for beta=1.
    assert vk_accum_launch(True, 256, work_steal=True) is None
    assert vk_accum_launch(False, 304, 304) is None


# ---------------------------------------------------------------------------
# Determinism (--deterministic-only): bit-exact across repeats on determinism_helper's harness.
# ---------------------------------------------------------------------------
def _check_grouped_gemm_det(nodeid, seed, B, M, N, K, dtype, trans_b, **kwargs):
    """fwd, dgrad and the variable-K wgrad; ``kwargs`` go to ``grouped_gemm``."""
    gen = make_generator(seed)
    group_lens = unbalanced_group_lens(B, M, seed)
    a0 = randn((B * M, K), dtype, gen, normalize=True)
    b0 = randn((B, N, K) if trans_b else (B, K, N), dtype, gen, normalize=True)
    g = randn((B * M, N), dtype, gen)

    def run_once(mid):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        out = grouped_gemm(a, b, group_lens, trans_b=trans_b, **kwargs)
        mid()
        out.backward(g)
        return {"out": out, "dgrad": a.grad, "wgrad": b.grad}

    check_determinism(nodeid, run_once, grouped_ref(a0, b0, group_lens, trans_b, g), snr_floor=40)


# Ragged groups; N=320 off the tile grid; 8 experts with a deeper K; G=64 at the expert cap; a
# single group; two large groups with K=7168.
DET_SHAPES = [
    (4, 1024, 2048, 1536),
    (8, 256, 320, 2880),
    (8, 512, 2048, 1536),
    (64, 256, 2048, 1536),
    (1, 4096, 2048, 1536),
    (2, 2048, 4096, 7168),
]

# (backend, reduce_num_cu): a reduced CU budget only for backends that act on num_cu (CK and
# Triton size their persistent grid from it, FlyDSL caps its CUs with it).
_DET_BACKEND_CU = [
    pytest.param(None, 0, id="default-fullcu"),
    pytest.param(BackendType.HIPBLASLT, 0, id="HIPBLASLT-fullcu"),
    pytest.param(BackendType.CK, 0, id="CK-fullcu"),
    pytest.param(BackendType.CK, 32, id="CK-cu-32"),
    pytest.param(BackendType.TRITON, 0, id="TRITON-fullcu"),
    pytest.param(BackendType.TRITON, 32, id="TRITON-cu-32"),
    pytest.param(BackendType.FLYDSL, 0, id="FLYDSL-fullcu"),
    pytest.param(BackendType.FLYDSL, 32, id="FLYDSL-cu-32"),
]


@pytest.mark.parametrize("B, M, N, K", DET_SHAPES)
@pytest.mark.parametrize("dtype", DET_DTYPES)
@pytest.mark.parametrize("trans_b", [True, False], ids=["NT", "NN"])
@pytest.mark.parametrize("backend, reduce_num_cu", _DET_BACKEND_CU)
@pytest.mark.deterministic
def test_det_grouped_gemm(request, det_seed, B, M, N, K, dtype, trans_b, backend, reduce_num_cu):
    skip_flydsl_on_gfx942(backend)
    if M <= 512 and backend is BackendType.HIPBLASLT and get_device_compute_capability() == (9, 4):
        pytest.skip("Intermittent flake on gfx942 with hipBLASLt when M <= 512; skip temporarily")
    GlobalBackendManager.set_grouped_gemm_backend(backend)
    num_cu = torch.cuda.get_device_properties("cuda").multi_processor_count - reduce_num_cu
    _check_grouped_gemm_det(request.node.nodeid, det_seed, B, M, N, K, dtype, trans_b, num_cu=num_cu)


@pytest.mark.parametrize("B, M, N, K", [(4, 4096, 2048, 1536), (8, 1024, 4096, 7168), (8, 512, 2048, 1536)])
@pytest.mark.parametrize("trans_b", [True, False], ids=["NT", "NN"])
@pytest.mark.parametrize("backend", [BackendType.TRITON, BackendType.CK], ids=["TRITON", "CK"])
@pytest.mark.deterministic
def test_det_grouped_gemm_work_steal(request, det_seed, B, M, N, K, trans_b, backend):
    """The same work_steal configuration, run repeatedly, must reproduce itself."""
    if backend == BackendType.CK:
        require_gfx950("CK schedule='work_steal'")
    GlobalBackendManager.set_grouped_gemm_backend(backend)
    _check_grouped_gemm_det(
        request.node.nodeid, det_seed, B, M, N, K, torch.bfloat16, trans_b, schedule="work_steal"
    )


@pytest.mark.parametrize("microbatches", [1, 2], ids=["mb1", "mb2"])
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(BackendType.HIPBLASLT, id="grouped-bf16-HIPBLASLT"),
        pytest.param(BackendType.TRITON, id="grouped-bf16-TRITON"),
    ],
)
@pytest.mark.deterministic
def test_det_fused_grad_accum(request, det_seed, backend, microbatches):
    GlobalBackendManager.set_grouped_gemm_backend(backend)
    check_fused_grad_accum(
        request.node.nodeid,
        det_seed,
        lambda a, b, group_lens: grouped_gemm(
            a, b, group_lens, trans_b=True, fuse_bgrad_accum_pattern="megatron"
        ),
        ACCUM_GROUPED_SHAPE,
        torch.float32,
        40,
        microbatches,
    )


# ---------------------------------------------------------------------------
# Triton variable-K tile selection (gfx942)
# ---------------------------------------------------------------------------
# The gfx942 variable-K tile choice is plain arithmetic on (G, OUT_M, OUT_N, num_sms); it runs the
# function body only, so no kernel is launched and the arch lookup is patched.
@pytest.fixture
def gfx942_vk_config(monkeypatch):
    from primus_turbo.triton.grouped_gemm import grouped_gemm_kernel as gg_kernel

    monkeypatch.setattr(gg_kernel, "is_gfx950", lambda: False)

    def config(G, OUT_M, OUT_N, num_sms=304):
        # __wrapped__ skips the lru_cache, which is keyed without the patched arch.
        args = (OUT_M, OUT_N, 4096, torch.bfloat16, torch.bfloat16, G, num_sms)
        return gg_kernel._get_gg_bf16_vk_config.__wrapped__(*args)[:3]

    return config


@pytest.mark.parametrize(
    "G, OUT_M, OUT_N",
    [(2, 2048, 1536), (2, 1408, 2048), (3, 2048, 1408)],
    ids=["G2-2048x1536", "G2-1408x2048", "G3-N1408"],
)
def test_gfx942_variable_k_tile_splits_when_it_fits_one_round(gfx942_vk_config, G, OUT_M, OUT_N):
    # Under-filled grid: 256x256 tiles use 96-144 of the 304 CUs, and the split tiles still fit in one round.
    assert gfx942_vk_config(G, OUT_M, OUT_N) == (256, 128, 64)


@pytest.mark.parametrize(
    "G, OUT_M, OUT_N",
    [(16, 2048, 768), (8, 2816, 2048), (1, 4096, 7168), (16, 1536, 2048)],
    ids=["fc2-wgrad", "G8-2816x2048", "G1-4096x7168", "fc1-wgrad"],
)
def test_gfx942_variable_k_tile_keeps_default_when_split_needs_more_rounds(gfx942_vk_config, G, OUT_M, OUT_N):
    # The split tiles would need several rounds; stacking tiles of different groups on one CTA is
    # slower than 256x256 for some token distributions, so the default stays.
    assert gfx942_vk_config(G, OUT_M, OUT_N) == (256, 256, 32)


def test_gfx942_variable_k_tile_follows_num_sms(gfx942_vk_config):
    # 3 x 8 x 11 = 264 split tiles: one round on 304 CUs, two on 200.
    assert gfx942_vk_config(3, 2048, 1408, num_sms=304) == (256, 128, 64)
    assert gfx942_vk_config(3, 2048, 1408, num_sms=200) == (256, 256, 32)


@pytest.mark.parametrize("G, OUT_M, OUT_N", [(2, 2048, 320), (4, 256, 320)], ids=["N320", "G4-N320"])
def test_gfx942_variable_k_tile_keeps_partial_n_tile_off(gfx942_vk_config, G, OUT_M, OUT_N):
    # The split tiles fit in one round, but OUT_N % 128 != 0 would leave a partial last N tile.
    assert gfx942_vk_config(G, OUT_M, OUT_N) == (256, 256, 32)


# ---------------------------------------------------------------------------
# gfx942 variable-K: the tile shape picked on the device when the grid has several rounds
# ---------------------------------------------------------------------------
# With 2-4 rounds of 256x128 tiles the better shape depends on the group sizes, which only the
# device knows: the static schedule gives tile t to CTA t % num_sms, and a tile costs about its
# group's K. The kernel compares both shapes' makespan before it starts (_vk_use_alt).
@pytest.fixture
def gfx942_vk_alt(monkeypatch):
    from primus_turbo.triton.grouped_gemm import grouped_gemm_kernel as gg_kernel

    monkeypatch.setattr(gg_kernel, "is_gfx950", lambda: False)

    def alt(G, OUT_M, OUT_N, num_sms=304):
        args = (OUT_M, OUT_N, G, num_sms, 256, 256)
        return gg_kernel._get_gg_bf16_vk_alt_tile.__wrapped__(*args)

    return alt


@pytest.mark.parametrize(
    "G, OUT_M, OUT_N",
    [(16, 2048, 768), (16, 2048, 1024), (8, 4096, 1024)],
    ids=["fc2-wgrad", "G16-2048x1024", "G8-4096x1024"],
)
def test_gfx942_variable_k_alt_tile_offered_for_a_few_rounds(gfx942_vk_alt, G, OUT_M, OUT_N):
    # 256x256 needs 2+ rounds and 256x128 needs at most 4: the kernel gets to choose.
    assert gfx942_vk_alt(G, OUT_M, OUT_N) == (256, 128)


@pytest.mark.parametrize(
    "G, OUT_M, OUT_N",
    [
        (2, 2048, 1536),  # 256x128 fits one round: chosen on the host
        (4, 256, 1024),  # 256x256 already fits one round
        (16, 1536, 2048),  # fc1 wgrad: 6 rounds of 256x128
        (8, 2816, 2048),  # 5 rounds of 256x128
        (16, 2048, 320),  # OUT_N % 128 != 0
    ],
    ids=["one-round-split", "one-round-default", "fc1-wgrad", "G8-2816x2048", "N320"],
)
def test_gfx942_variable_k_alt_tile_not_offered_otherwise(gfx942_vk_alt, G, OUT_M, OUT_N):
    assert gfx942_vk_alt(G, OUT_M, OUT_N) is None


def test_gfx942_variable_k_alt_tile_follows_num_sms(gfx942_vk_alt):
    # fc2 wgrad: 384 tiles of 256x256, 768 of 256x128. 304 CUs -> 2 and 3 rounds; 150 CUs -> 3 and 6.
    assert gfx942_vk_alt(16, 2048, 768, num_sms=304) == (256, 128)
    assert gfx942_vk_alt(16, 2048, 768, num_sms=150) is None


def _vk_gfx942_only():
    if not torch.cuda.is_available() or get_device_compute_capability() != (9, 4):
        pytest.skip("device-side variable-K tile choice is for gfx942")


def _fc2_lens(kind, rows=65536, G=16):
    """Group sizes for the fc2 wgrad shape (G=16, 2048 x 768, 304 CUs)."""
    if kind == "even":
        return [rows // G] * G
    if kind == "heavy":  # one group holds 55% of the rows
        big = rows * 55 // 100
        return [(rows - big) // (G - 1)] * (G - 1) + [big]
    # Two long groups six apart: 256x128 tiles stack them on one CTA, 256x256 tiles do not.
    assert kind == "pair"
    big, small = rows * 45 // 100, rows // 100
    return [small] * 6 + [big] + [small] * 5 + [big] + [small] * 3


@triton.jit
def _vk_use_alt_probe(
    group_offs_ptr,
    out_ptr,
    G,
    tiles_per_group,
    tiles_per_group_alt,
    NUM_SMS: tl.constexpr,
    SMS_POW2: tl.constexpr,
    BIG_ROUNDS: tl.constexpr,
    ALT_ROUNDS: tl.constexpr,
    COST_BIG0: tl.constexpr,
    COST_BIGK: tl.constexpr,
    COST_ALT0: tl.constexpr,
    COST_ALTK: tl.constexpr,
    ALT_MAX_PCT: tl.constexpr,
):
    use_alt = _vk_use_alt(
        group_offs_ptr,
        G,
        tiles_per_group,
        tiles_per_group_alt,
        NUM_SMS,
        SMS_POW2,
        BIG_ROUNDS,
        ALT_ROUNDS,
        COST_BIG0,
        COST_BIGK,
        COST_ALT0,
        COST_ALTK,
        ALT_MAX_PCT,
    )
    tl.store(out_ptr, use_alt.to(tl.int32))


@pytest.mark.parametrize(
    "kind, picks_alt", [("even", True), ("heavy", True), ("pair", False)], ids=["even", "heavy", "pair"]
)
def test_gfx942_variable_k_device_picks_the_faster_layout(kind, picks_alt):
    _vk_gfx942_only()
    lens = torch.tensor(_fc2_lens(kind), dtype=torch.int64, device="cuda")
    offs = torch.zeros(lens.numel() + 1, dtype=torch.int64, device="cuda")
    offs[1:] = lens.cumsum(0)
    G, OUT_M, OUT_N, num_sms = (
        lens.numel(),
        2048,
        768,
        torch.cuda.get_device_properties(0).multi_processor_count,
    )
    kw = _get_gg_bf16_vk_alt_kwargs(OUT_M, OUT_N, G, num_sms, 256, 256, 65536 / G)
    assert kw, "fc2 wgrad must be offered the alternative tile"
    kw = {k: v for k, v in kw.items() if not k.startswith("ALT_BLOCK")}
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    # tiles per group: 8 x 3 of 256x256, 8 x 6 of 256x128
    _vk_use_alt_probe[(1,)](offs, out, G, 8 * 3, 8 * 6, NUM_SMS=num_sms, **kw)
    assert bool(out.item()) is picks_alt


@pytest.mark.parametrize("kind", ["even", "heavy", "pair"])
@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_gfx942_variable_k_both_tile_layouts_agree_bitwise(monkeypatch, kind, beta):
    _vk_gfx942_only()
    G, OUT_M, OUT_N = 16, 2048, 768
    lens = torch.tensor(_fc2_lens(kind, rows=16384), dtype=torch.int64, device="cuda")
    offs = torch.zeros(G + 1, dtype=torch.int64, device="cuda")
    offs[1:] = lens.cumsum(0)
    total = int(offs[-1])
    gen = make_generator(7)
    lhs = randn((total, OUT_M), torch.bfloat16, gen)
    rhs = randn((total, OUT_N), torch.bfloat16, gen)
    prior = randn((G, OUT_M, OUT_N), torch.bfloat16, gen)
    selected_pct = gg_kernel._VK_ALT_MAX_PCT
    monkeypatch.setattr(gg_kernel, "_VK_ALT_MIN_US", 0)  # this input is too short for the time gate

    def run(pct):
        monkeypatch.setattr(gg_kernel, "_VK_ALT_MAX_PCT", pct)
        out = prior.clone() if beta else None
        return grouped_gemm_variable_k_triton_kernel(lhs, rhs, offs, beta=beta, out=out)

    default_tile, alt_tile = run(0), run(10**6)  # never / always take the alternative tile
    assert torch.equal(default_tile, alt_tile)
    assert torch.equal(default_tile, run(selected_pct))

    ref = torch.stack(
        [
            lhs[int(offs[g]) : int(offs[g + 1])].float().T @ rhs[int(offs[g]) : int(offs[g + 1])].float()
            for g in range(G)
        ]
    )
    if beta:
        ref += prior.float()
    assert compute_snr(ref, default_tile.float()) > 45.0
