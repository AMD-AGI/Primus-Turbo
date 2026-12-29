###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for ``moe_permute`` / ``moe_unpermute`` (Triton + HIP backends)."""

import pytest
import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import (
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
from primus_turbo.pytorch.kernels.moe.moe_permute_impl import (
    moe_permute_impl,
    moe_permute_routed_amax_impl,
    moe_unpermute_impl,
)
from primus_turbo.pytorch.ops.moe.moe_permute import moe_permute, moe_unpermute
from tests.pytorch.ref.permuatation_ref import (
    pytorch_permute_mask_map,
    pytorch_unpermute_mask_map,
)
from tests.pytorch.test_utils import get_tolerances

# Shared by every architecture; the marker also runs it on gfx1250 (tests/conftest.py).
pytestmark = pytest.mark.gfx1250

BACKENDS = [BackendType.TRITON, BackendType.TURBO]


def default_backend() -> BackendType:
    """The backend ``moe_permute`` picks for a plain routing_map request."""
    return BackendType.TRITON


def routing_kwargs(routing_map: torch.Tensor, expert_map: torch.Tensor, kind: str) -> dict:
    """Map an ``expert_map_kind`` onto the two routing arguments of ``moe_permute``."""
    if kind == "routing_map":
        return {"routing_map": expert_map}
    return {"topk_indices": expert_map}


def generate_routing_map(num_tokens: int, num_experts: int, num_topk: int, *, seed: int) -> torch.Tensor:
    """Bool routing_map ``[num_tokens, num_experts]`` with exactly ``num_topk`` ones per row."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.argsort(torch.rand(num_tokens, num_experts, generator=g, device="cuda"), dim=1)
    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool, device="cuda")
    routing_map.scatter_(1, perm[:, :num_topk], True)
    return routing_map


def routing_map_to_expert_map(routing_map: torch.Tensor, num_topk: int, kind: str) -> torch.Tensor:
    """Return ``routing_map`` itself for the bool path, or ``topk_idx[num_tokens, num_topk]`` otherwise."""
    if kind == "routing_map":
        return routing_map
    dtype = {"topk_idx_int32": torch.int32, "topk_idx_int64": torch.int64}[kind]
    num_tokens, num_experts = routing_map.shape
    expert_ids = torch.arange(num_experts, device="cuda").unsqueeze(0).expand(num_tokens, -1).contiguous()
    return expert_ids[routing_map].view(num_tokens, num_topk).to(dtype)


def expected_permuted_layout(routing_map: torch.Tensor, pad_multiple: int):
    """Per-row (token_id, expert_idx) source map of the expert-major output.

    Padding is per-expert (``[e0 real | e0 pad | e1 real | ...]``, -1 rows), so the
    real entries are not a contiguous prefix when ``pad_multiple > 0``.
    """
    device = routing_map.device
    num_tokens, num_experts = routing_map.shape
    real_per_expert = routing_map.sum(dim=0).tolist()
    if pad_multiple > 0:
        padded_per_expert = [((r + pad_multiple - 1) // pad_multiple) * pad_multiple for r in real_per_expert]
    else:
        padded_per_expert = list(real_per_expert)
    total = sum(padded_per_expert)

    src_token = torch.full((total,), -1, dtype=torch.long, device=device)
    src_expert = torch.full((total,), -1, dtype=torch.long, device=device)
    offset = 0
    for e in range(num_experts):
        real_e = real_per_expert[e]
        if real_e > 0:
            routed = routing_map[:, e].nonzero(as_tuple=True)[0]
            src_token[offset : offset + real_e] = routed
            src_expert[offset : offset + real_e] = e
        offset += padded_per_expert[e]
    assert offset == total
    return src_token, src_expert, total


# --- Forward + backward correctness (pad_multiple = 0) ---


@pytest.mark.parametrize("num_topk", [1, 2, 4, 5, 8])
@pytest.mark.parametrize("expert_map_kind", ["routing_map", "topk_idx_int32", "topk_idx_int64"])
@pytest.mark.parametrize("num_tokens", [4096])
@pytest.mark.parametrize("num_experts", [7, 16])
@pytest.mark.parametrize("hidden_size", [4096])
@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permutation(num_topk, expert_map_kind, num_tokens, num_experts, hidden_size, backend):
    if num_topk > num_experts:
        pytest.skip("num_topk must not exceed num_experts")
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=1234)
    expert_map = routing_map_to_expert_map(routing_map, num_topk, expert_map_kind)

    base = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    tokens_ref = base.detach().clone().requires_grad_(True)
    tokens_turbo = base.detach().clone().requires_grad_(True)

    # --- reference -------------------------------------------------------
    ref_perm, sorted_idx = pytorch_permute_mask_map(tokens_ref, routing_map)
    grad_perm = torch.randn_like(ref_perm)
    ref_perm.backward(grad_perm, retain_graph=True)

    ref_unp_in = ref_perm.detach().clone().requires_grad_(True)
    ref_unp_out = pytorch_unpermute_mask_map(ref_unp_in, sorted_idx, tokens_ref.shape, probs=None)
    grad_unp = torch.randn_like(ref_unp_out)
    ref_unp_out.backward(grad_unp, retain_graph=True)

    # --- turbo: permute (forward + backward) -----------------------------
    permuted_tokens, row_id_map, tokens_per_expert, overflow_flag, _, _ = moe_permute(
        tokens_turbo,
        num_local_experts=num_experts,
        num_topk=0 if expert_map_kind == "routing_map" else num_topk,
        probs_layout="routing_map",
        backend=backend,
        **routing_kwargs(routing_map, expert_map, expert_map_kind),
    )
    assert int(overflow_flag.item()) == 0
    torch.testing.assert_close(
        tokens_per_expert.cpu(),
        routing_map.sum(dim=0).to(torch.int64).cpu(),
    )
    permuted_tokens.backward(grad_perm, retain_graph=True)

    # --- turbo: unpermute (forward + backward) ---------------------------
    turbo_unp_in = permuted_tokens.detach().clone().requires_grad_(True)
    turbo_unp_out, _ = moe_unpermute(
        turbo_unp_in,
        row_id_map,
        restore_shape=tokens_turbo.shape,
        num_local_experts=num_experts,
        backend=backend,
    )
    turbo_unp_out.backward(grad_unp, retain_graph=True)

    tol = get_tolerances(permuted_tokens.dtype)
    # Reference accumulates bwd grads in bf16, less accurate than turbo.
    bwd_tol = dict(atol=max(tol["atol"], 0.01 * num_topk), rtol=max(tol["rtol"], 0.01 * num_topk))

    # --- compare ---------------------------------------------------------
    torch.testing.assert_close(permuted_tokens, ref_perm, **tol)
    torch.testing.assert_close(tokens_turbo.grad, tokens_ref.grad, **bwd_tol)
    torch.testing.assert_close(turbo_unp_out, ref_unp_out, **tol)
    torch.testing.assert_close(turbo_unp_in.grad, ref_unp_in.grad, **bwd_tol)


# --- pad_multiple: tokens_per_expert is rounded up to the requested alignment ---


@pytest.mark.parametrize("num_topk", [1, 2, 4])
@pytest.mark.parametrize("pad_multiple", [8, 16, 64])
def test_moe_permute_pad_multiple(num_topk, pad_multiple):
    """``pad_multiple > 0`` rounds each expert's count up, vs the pad-free baseline."""
    num_tokens, num_experts, hidden_size = 1024, 8, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=1234)
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")

    _, _, base_per_expert, _, _, _ = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=0,
        probs_layout="routing_map",
    )
    _, _, padded_per_expert, _, _, _ = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        probs_layout="routing_map",
    )

    expected = ((base_per_expert + pad_multiple - 1) // pad_multiple) * pad_multiple
    torch.testing.assert_close(padded_per_expert, expected)
    assert (padded_per_expert % pad_multiple == 0).all()


@pytest.mark.parametrize("pad_multiple", [8, 16])
def test_moe_permute_padding_rows_zero_with_unrouted_tail(pad_multiple):
    """Padding rows are zeroed even when the routed count is below the token rows.

    A worst-case dispatch buffer ends in unrouted rows; the padding rows of row_id_map
    still sit after every token row, not right after the routed ones.
    """
    num_tokens, num_routed, num_experts, num_topk, hidden_size = 1024, 300, 8, 2, 256
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=21)
    routing_map[num_routed:] = False
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    src_token, _, total = expected_permuted_layout(routing_map, pad_multiple)
    pad_rows = src_token < 0
    assert pad_rows.any()

    # Hand the output allocation NaN-filled memory, so an unwritten row cannot pass as zero.
    poison = torch.full((total, hidden_size), float("nan"), dtype=torch.bfloat16, device="cuda")
    del poison
    permuted, _, _, _, _, _ = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        backend=BackendType.TURBO,
    )
    assert permuted.shape[0] == total
    assert torch.equal(permuted[pad_rows], torch.zeros_like(permuted[pad_rows]))
    assert torch.equal(permuted[~pad_rows], tokens[src_token[~pad_rows]])


# --- overflow_flag ---


@pytest.mark.parametrize(
    "pad_multiple,cap_kind,expected",
    [
        (0, "uncapped", 0),
        (0, ("real", 0), 0),
        (0, ("real", +256), 0),
        (0, "half", 1),
        (0, "tiny", 1),
        (8, ("padded", 0), 0),
        (8, ("padded", +8), 0),
        (8, ("real", 0), 1),
        (8, "half", 1),
        (64, ("padded", 0), 0),
        (64, ("real", 0), 1),
    ],
)
def test_overflow_flag(pad_multiple, cap_kind, expected):
    num_tokens, num_experts, num_topk = 1024, 8, 2
    hidden_size = 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=4321)
    real_per_expert = routing_map.sum(dim=0)
    real = int(real_per_expert.sum().item())
    padded = int(
        (((real_per_expert + pad_multiple - 1) // pad_multiple) * pad_multiple).sum().item()
        if pad_multiple > 0
        else real
    )

    if cap_kind == "uncapped":
        cap = -1
    elif cap_kind == "half":
        cap = real // 2
    elif cap_kind == "tiny":
        cap = 1
    else:
        base, delta = cap_kind
        cap = (real if base == "real" else padded) + delta

    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    # overflow detection lives in the HIP preprocessing kernel only.
    _, _, _, overflow_flag, _, _ = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        num_permuted_tokens=cap,
        probs_layout="routing_map",
        backend=BackendType.TURBO,
    )
    torch.cuda.synchronize()

    assert int(overflow_flag.item()) == expected


# --- Fast path: num_tokens = 0 short-circuits fwd+bwd without the preprocessing kernel ---


@pytest.mark.parametrize("with_probs", [False, True])
@pytest.mark.parametrize("pad_multiple", [0, 8])
@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permute_empty_input(with_probs, pad_multiple, backend):
    """Empty dispatch (``num_tokens == 0``) takes the Python-side fast path."""
    if backend is BackendType.TRITON and pad_multiple > 0:
        pytest.skip("TRITON has no padding support")
    num_experts, hidden_size = 8, 64
    routing_map = torch.zeros((0, num_experts), dtype=torch.bool, device="cuda")
    tokens = torch.randn((0, hidden_size), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    probs = (
        torch.zeros((0, num_experts), dtype=torch.float32, device="cuda", requires_grad=True)
        if with_probs
        else None
    )

    (
        permuted_tokens,
        row_id_map,
        tokens_per_expert,
        overflow_flag,
        _,
        permuted_probs,
    ) = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        probs=probs,
        probs_layout="routing_map",
        backend=backend,
    )

    # Triton keeps a padding-free row_id_map; HIP reserves the padding rows.
    expected_map_rows = 0 if backend is BackendType.TRITON else pad_multiple

    assert permuted_tokens.shape == (0, hidden_size)
    assert tokens_per_expert.shape == (num_experts,)
    assert int(tokens_per_expert.sum().item()) == 0
    assert int(overflow_flag.item()) == 0
    assert row_id_map.shape == (expected_map_rows, 2 * num_experts + 1)
    if with_probs:
        assert permuted_probs is not None
        assert permuted_probs.numel() == 0
    else:
        assert permuted_probs is None

    # Backward over an empty permuted_tokens must not launch the kernel.
    grad_perm = torch.zeros_like(permuted_tokens)
    if with_probs:
        grad_pp = torch.zeros_like(permuted_probs)
        torch.autograd.backward([permuted_tokens, permuted_probs], [grad_perm, grad_pp])
    else:
        permuted_tokens.backward(grad_perm)

    assert tokens.grad is not None
    assert tokens.grad.shape == (0, hidden_size)
    if with_probs:
        assert probs.grad is not None
        assert probs.grad.shape == (0, num_experts)

    # moe_unpermute fast path: zero permuted rows back to zero dispatched rows.
    permuted = torch.zeros((0, hidden_size), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    unpermuted, _ = moe_unpermute(
        permuted,
        row_id_map,
        restore_shape=tokens.shape,
        num_local_experts=num_experts,
        backend=backend,
    )
    assert unpermuted.shape == (0, hidden_size)
    unpermuted.backward(torch.zeros_like(unpermuted))
    assert permuted.grad is not None and permuted.grad.shape == (0, hidden_size)


# --- Probs path: [T, E] multihot probs forward and their backward ---


@pytest.mark.parametrize("num_topk", [1, 2, 4])
@pytest.mark.parametrize("pad_multiple", [0, 16])
@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permute_with_probs_fwd_bwd(num_topk, pad_multiple, backend):
    if backend is BackendType.TRITON and pad_multiple > 0:
        pytest.skip("TRITON has no padding support")
    num_tokens, num_experts, hidden_size = 256, 8, 128
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=7)

    tokens = torch.randn(
        (num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device="cuda",
        requires_grad=True,
    )
    # Random multihot probs; non-routed slots stay zero by contract.
    probs_dense = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="cuda")
    probs_dense = probs_dense * routing_map.float()
    probs = probs_dense.detach().clone().requires_grad_(True)

    permuted_tokens, row_id_map, _, overflow_flag, _, permuted_probs = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        probs=probs,
        probs_layout="routing_map",
        backend=backend,
    )
    assert int(overflow_flag.item()) == 0
    assert permuted_probs is not None
    assert permuted_probs.dtype == torch.float32
    assert permuted_probs.shape[0] == permuted_tokens.shape[0]

    # Reference: gather probs[T, E] into expert-major order with padding zeros.
    src_token, src_expert, total = expected_permuted_layout(routing_map, pad_multiple)
    assert permuted_probs.shape[0] == total
    real_mask = src_token >= 0
    expected_pp = torch.zeros(total, dtype=torch.float32, device="cuda")
    expected_pp[real_mask] = probs[src_token[real_mask], src_expert[real_mask]]
    torch.testing.assert_close(permuted_probs.float(), expected_pp, atol=0.0, rtol=0.0)

    # Backward: grad lands on matching [token_id, expert_idx] slots only.
    grad_perm = torch.randn_like(permuted_tokens)
    grad_pp = torch.randn_like(permuted_probs)
    torch.autograd.backward([permuted_tokens, permuted_probs], [grad_perm, grad_pp])

    expected_probs_grad = torch.zeros_like(probs)
    expected_probs_grad[src_token[real_mask], src_expert[real_mask]] = grad_pp[real_mask]

    torch.testing.assert_close(probs.grad, expected_probs_grad, atol=1e-5, rtol=1e-5)
    assert tokens.grad is not None
    assert tokens.grad.shape == tokens.shape


@pytest.mark.parametrize("num_topk", [1, 2, 4])
def test_moe_permute_triton_matches_hip_mask_map(num_topk):
    """The two backends must agree on the routing_map + multihot probs path."""
    num_tokens, num_experts, hidden_size = 256, 8, 128
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=9)
    base_tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    base_probs = (
        torch.rand((num_tokens, num_experts), dtype=torch.float32, device="cuda") * routing_map.float()
    )

    outputs = {}
    for backend in BACKENDS:
        tokens = base_tokens.detach().clone().requires_grad_(True)
        probs = base_probs.detach().clone().requires_grad_(True)
        output = moe_permute(
            tokens,
            routing_map=routing_map,
            num_local_experts=num_experts,
            probs=probs,
            probs_layout="routing_map",
            backend=backend,
        )
        outputs[backend] = (output, tokens, probs)

    hip_output, hip_tokens, hip_probs = outputs[BackendType.TURBO]
    triton_output, triton_tokens, triton_probs = outputs[BackendType.TRITON]
    torch.testing.assert_close(triton_output[0], hip_output[0], atol=0, rtol=0)
    torch.testing.assert_close(triton_output[2], hip_output[2], atol=0, rtol=0)
    torch.testing.assert_close(triton_output[5], hip_output[5], atol=0, rtol=0)

    grad_tokens = torch.randn_like(hip_output[0])
    grad_probs = torch.randn_like(hip_output[5])
    torch.autograd.backward([hip_output[0], hip_output[5]], [grad_tokens, grad_probs])
    torch.autograd.backward([triton_output[0], triton_output[5]], [grad_tokens, grad_probs])
    torch.testing.assert_close(triton_tokens.grad, hip_tokens.grad, **get_tolerances(torch.bfloat16))
    torch.testing.assert_close(triton_probs.grad, hip_probs.grad, atol=1e-5, rtol=1e-5)


# --- Backend selection: an explicit backend must reject what it cannot do ---


def test_moe_permute_triton_rejects_padding():
    num_tokens, num_experts, num_topk, hidden_size = 128, 8, 2, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=11)
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")

    with pytest.raises(AssertionError, match="TRITON"):
        moe_permute(
            tokens,
            routing_map=routing_map,
            num_local_experts=num_experts,
            pad_multiple=16,
            backend=BackendType.TRITON,
        )


@pytest.mark.parametrize("num_experts, num_topk", [(8, 2), (7, 5)])
def test_moe_permute_triton_converts_topk_inputs(num_experts, num_topk):
    num_tokens, hidden_size = 128, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=13)
    topk_indices = routing_map_to_expert_map(routing_map, num_topk, "topk_idx_int32")
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    probs = torch.rand(
        (num_tokens, num_topk),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )

    permuted_tokens, _, _, _, _, permuted_probs = moe_permute(
        tokens,
        topk_indices=topk_indices,
        num_local_experts=num_experts,
        num_topk=num_topk,
        probs=probs,
        probs_layout="topk",
        backend=BackendType.TRITON,
    )

    src_token, src_expert, _ = expected_permuted_layout(routing_map, pad_multiple=0)
    dense_probs = torch.zeros((num_tokens, num_experts), dtype=probs.dtype, device=probs.device).scatter(
        1, topk_indices.long(), probs.detach()
    )
    torch.testing.assert_close(permuted_tokens, tokens[src_token], atol=0, rtol=0)
    torch.testing.assert_close(permuted_probs, dense_probs[src_token, src_expert], atol=0, rtol=0)

    grad_pp = torch.randn_like(permuted_probs)
    permuted_probs.backward(grad_pp)
    dense_grad = torch.zeros((num_tokens, num_experts), dtype=probs.dtype, device=probs.device)
    dense_grad[src_token, src_expert] = grad_pp
    torch.testing.assert_close(probs.grad, dense_grad.gather(1, topk_indices.long()), atol=0, rtol=0)


def test_moe_permute_default_backend_falls_back_for_padding():
    """With no backend requested, padding must pick a backend that supports it."""
    num_tokens, num_experts, num_topk, hidden_size = 128, 8, 2, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=12)
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")

    _, row_id_map, tokens_per_expert, _, _, _ = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=16,
    )
    # HIP layout: row_id_map reserves the padding rows.
    assert row_id_map.shape[0] >= num_tokens
    assert (tokens_per_expert % 16 == 0).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permute_capacity_truncation(backend):
    """A too-small ``num_permuted_tokens`` must drop rows, not corrupt memory."""
    if backend is BackendType.TRITON:
        pytest.skip("TRITON has no capacity kernel; the value is an upper bound")
    num_tokens, num_experts, num_topk, hidden_size = 128, 4, 2, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=23)
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    capacity = num_tokens  # half of num_tokens * num_topk

    (
        permuted_tokens,
        row_id_map,
        tokens_per_expert,
        overflow_flag,
        _,
        _,
    ) = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        num_permuted_tokens=capacity,
        backend=backend,
    )
    assert permuted_tokens.shape == (capacity, hidden_size)
    # Both backends must flag the dropped rows.
    assert int(overflow_flag.item()) == 1
    # Dropped rows must leave the counts too, or the grouped GEMM overreads.
    assert int(tokens_per_expert.sum().item()) <= capacity
    # Survivors are the leading `capacity` rows of the expert-major layout.
    src_token, _, _ = expected_permuted_layout(routing_map, pad_multiple=0)
    torch.testing.assert_close(permuted_tokens, tokens.detach()[src_token[:capacity]], atol=0, rtol=0)
    torch.cuda.synchronize()

    out = moe_unpermute(
        permuted_tokens,
        row_id_map,
        restore_shape=tokens.shape,
        num_local_experts=num_experts,
        backend=backend,
    )[0]
    assert out.shape == (num_tokens, hidden_size)
    assert torch.isfinite(out.float()).all()
    torch.cuda.synchronize()


@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_unpermute_backward_probs_output_unused(backend):
    """A None probs grad (probs output unused) must not zero the activation grad."""
    num_tokens, num_experts, num_topk, hidden_size = 64, 8, 2, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=31)
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    probs = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="cuda") * routing_map.float()

    permuted_tokens, row_id_map, _, _, _, permuted_probs = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        probs=probs,
        probs_layout="routing_map",
        backend=backend,
    )
    permuted_in = permuted_tokens.detach().clone().requires_grad_(True)
    probs_in = permuted_probs.detach().clone().requires_grad_(True)

    unpermuted_tokens, _ = moe_unpermute(
        permuted_in,
        row_id_map,
        restore_shape=tokens.shape,
        num_local_experts=num_experts,
        backend=backend,
        permuted_probs=probs_in,
    )
    grad_unp = torch.randn_like(unpermuted_tokens)
    unpermuted_tokens.backward(grad_unp)

    src_token, _, _ = expected_permuted_layout(routing_map, pad_multiple=0)
    torch.testing.assert_close(permuted_in.grad, grad_unp[src_token].to(permuted_in.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permute_zero_prob_row_is_not_zeroed(backend):
    """A routed slot whose prob happens to be 0.0 is still a real token."""
    if backend is BackendType.TRITON:
        # Triton reads prob == 0.0 as padding; DeepEP's capacity path needs this.
        pytest.skip("TRITON treats a zero prob as padding")
    num_tokens, num_experts, num_topk, hidden_size = 64, 8, 2, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=32)
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    probs = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="cuda") * routing_map.float()
    zero_token = 0
    zero_expert = int(routing_map[zero_token].nonzero()[0].item())
    probs[zero_token, zero_expert] = 0.0

    permuted_tokens = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        probs=probs,
        probs_layout="routing_map",
        backend=backend,
    )[0]

    src_token, src_expert, _ = expected_permuted_layout(routing_map, pad_multiple=0)
    row = int(((src_token == zero_token) & (src_expert == zero_expert)).nonzero()[0])
    torch.testing.assert_close(permuted_tokens[row], tokens[zero_token], atol=0, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permute_unrouted_tokens_roundtrip_to_zero(backend):
    """An unrouted token occupies no permuted row and comes back as zeros.

    Also covers the default ``restore_shape[0]`` dispatched-token bound.
    """
    num_tokens, num_experts, num_topk, hidden_size = 64, 8, 2, 64
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=33)
    unrouted = [5, 17]
    routing_map[unrouted] = False
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")

    permuted_tokens, row_id_map, tokens_per_expert, _, _, _ = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        backend=backend,
    )
    # Unrouted tokens contribute no rows to the permuted buffer.
    assert int(tokens_per_expert.sum().item()) == (num_tokens - len(unrouted)) * num_topk

    unpermuted, _ = moe_unpermute(
        permuted_tokens,
        row_id_map,
        restore_shape=tokens.shape,
        num_local_experts=num_experts,
        backend=backend,
    )
    assert unpermuted.shape == (num_tokens, hidden_size)
    torch.testing.assert_close(unpermuted[unrouted], torch.zeros_like(unpermuted[unrouted]), atol=0, rtol=0)
    routed = [t for t in range(num_tokens) if t not in unrouted]
    assert (unpermuted[routed] != 0).any(dim=1).all()


# --- Unpermute probs backward: unpermuted_probs grad flows to permuted_probs.grad ---


def test_moe_unpermute_with_probs_fwd_bwd():
    num_tokens, num_experts, num_topk, hidden_size = 256, 8, 2, 128
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=11)

    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    probs = torch.rand((num_tokens, num_experts), dtype=torch.float32, device="cuda") * routing_map.float()
    # Pick once: permute and unpermute must agree on the row_id_map layout.
    resolved = default_backend()
    permuted_tokens, row_id_map, _, _, _, permuted_probs = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        probs=probs,
        probs_layout="routing_map",
        backend=resolved,
    )

    permuted_probs = permuted_probs.detach().clone().requires_grad_(True)
    permuted_in = permuted_tokens.detach().clone().requires_grad_(True)
    unpermuted_tokens, unpermuted_probs = moe_unpermute(
        permuted_in,
        row_id_map,
        restore_shape=tokens.shape,
        num_local_experts=num_experts,
        backend=resolved,
        permuted_probs=permuted_probs,
    )

    assert unpermuted_probs is not None
    assert unpermuted_probs.shape == (num_tokens, num_experts)

    grad_unp = torch.randn_like(unpermuted_tokens)
    grad_unp_probs = torch.randn_like(unpermuted_probs)
    torch.autograd.backward([unpermuted_tokens, unpermuted_probs], [grad_unp, grad_unp_probs])

    assert permuted_in.grad is not None and permuted_in.grad.shape == permuted_tokens.shape
    assert permuted_probs.grad is not None and permuted_probs.grad.shape == permuted_probs.shape

    # permuted_probs grad at row r comes from the (token, expert) pair at row r.
    src_token, src_expert, total = expected_permuted_layout(routing_map, pad_multiple=0)
    real_mask = src_token >= 0
    expected_pp_grad = torch.zeros_like(permuted_probs)
    expected_pp_grad[real_mask] = grad_unp_probs[src_token[real_mask], src_expert[real_mask]]
    torch.testing.assert_close(permuted_probs.grad, expected_pp_grad, atol=1e-5, rtol=1e-5)


# --- fp16 dtype: forward + backward through the unpermute fp16 dispatch ---


@pytest.mark.parametrize("num_topk", [1, 4])
def test_moe_permute_fp16_fwd_bwd(num_topk):
    num_tokens, num_experts, hidden_size = 1024, 8, 256
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=21)

    base = torch.randn((num_tokens, hidden_size), dtype=torch.float16, device="cuda")
    tokens_ref = base.detach().clone().requires_grad_(True)
    tokens_turbo = base.detach().clone().requires_grad_(True)

    ref_perm, sorted_idx = pytorch_permute_mask_map(tokens_ref, routing_map)
    grad_perm = torch.randn_like(ref_perm)
    ref_perm.backward(grad_perm, retain_graph=True)

    ref_unp_in = ref_perm.detach().clone().requires_grad_(True)
    ref_unp_out = pytorch_unpermute_mask_map(ref_unp_in, sorted_idx, tokens_ref.shape, probs=None)
    grad_unp = torch.randn_like(ref_unp_out)
    ref_unp_out.backward(grad_unp, retain_graph=True)

    resolved = default_backend()
    permuted_tokens, row_id_map, _, overflow_flag, _, _ = moe_permute(
        tokens_turbo,
        routing_map=routing_map,
        num_local_experts=num_experts,
        probs_layout="routing_map",
        backend=resolved,
    )
    assert int(overflow_flag.item()) == 0
    permuted_tokens.backward(grad_perm, retain_graph=True)

    turbo_unp_in = permuted_tokens.detach().clone().requires_grad_(True)
    turbo_unp_out, _ = moe_unpermute(
        turbo_unp_in,
        row_id_map,
        restore_shape=tokens_turbo.shape,
        num_local_experts=num_experts,
        backend=resolved,
    )
    assert turbo_unp_out.dtype == torch.float16
    turbo_unp_out.backward(grad_unp, retain_graph=True)

    tol = get_tolerances(torch.float16)
    bwd_tol = dict(atol=max(tol["atol"], 0.01 * num_topk), rtol=max(tol["rtol"], 0.01 * num_topk))

    torch.testing.assert_close(permuted_tokens, ref_perm, **tol)
    torch.testing.assert_close(tokens_turbo.grad, tokens_ref.grad, **bwd_tol)
    torch.testing.assert_close(turbo_unp_out, ref_unp_out, **tol)
    torch.testing.assert_close(turbo_unp_in.grad, ref_unp_in.grad, **bwd_tol)


# --- pad_multiple > 0: end-to-end forward + backward against the pad-free baseline ---


@pytest.mark.parametrize("num_topk", [1, 2, 4])
@pytest.mark.parametrize("pad_multiple", [8, 64])
@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permute_pad_multiple_fwd_bwd(num_topk, pad_multiple, backend):
    if backend is BackendType.TRITON:
        pytest.skip("TRITON has no padding support")
    num_tokens, num_experts, hidden_size = 512, 8, 128
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=33)

    base = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")

    # Reference: pad_multiple = 0.
    tokens_ref = base.detach().clone().requires_grad_(True)
    perm_ref, row_id_map_ref, _, _, _, _ = moe_permute(
        tokens_ref,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=0,
        probs_layout="routing_map",
        backend=backend,
    )
    grad_perm_ref = torch.randn_like(perm_ref)
    perm_ref.backward(grad_perm_ref, retain_graph=True)

    unp_in_ref = perm_ref.detach().clone().requires_grad_(True)
    unp_out_ref, _ = moe_unpermute(
        unp_in_ref,
        row_id_map_ref,
        restore_shape=tokens_ref.shape,
        num_local_experts=num_experts,
        backend=backend,
    )
    grad_unp_ref = torch.randn_like(unp_out_ref)
    unp_out_ref.backward(grad_unp_ref, retain_graph=True)

    # Padding is interleaved per expert, so real rows are not a contiguous prefix.
    tokens_pad = base.detach().clone().requires_grad_(True)
    perm_pad, row_id_map_pad, tokens_per_expert_pad, _, _, _ = moe_permute(
        tokens_pad,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        probs_layout="routing_map",
        backend=backend,
    )
    src_token_pad, _src_expert_pad, total_pad = expected_permuted_layout(routing_map, pad_multiple)
    real_mask_pad = src_token_pad >= 0
    real_total = perm_ref.shape[0]
    assert perm_pad.shape[0] == total_pad
    assert int(real_mask_pad.sum().item()) == real_total
    assert int(tokens_per_expert_pad.sum().item()) == perm_pad.shape[0]

    # Real rows must match the reference; padded rows must be zeros.
    torch.testing.assert_close(perm_pad[real_mask_pad], perm_ref, **get_tolerances(torch.bfloat16))
    if perm_pad.shape[0] > real_total:
        assert torch.all(perm_pad[~real_mask_pad] == 0)

    # Backward: feed the same gradient on real rows, zeros on padded rows.
    grad_perm_pad = torch.zeros_like(perm_pad)
    grad_perm_pad[real_mask_pad] = grad_perm_ref
    perm_pad.backward(grad_perm_pad, retain_graph=True)

    tol = get_tolerances(torch.bfloat16)
    torch.testing.assert_close(tokens_pad.grad, tokens_ref.grad, **tol)

    # Unpermute strips padding via ``restore_shape``.
    unp_in_pad = perm_pad.detach().clone().requires_grad_(True)
    unp_out_pad, _ = moe_unpermute(
        unp_in_pad,
        row_id_map_pad,
        restore_shape=tokens_pad.shape,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        # pad_multiple > 0 always resolves to HIP.
        backend=BackendType.TURBO,
    )
    assert unp_out_pad.shape == (num_tokens, hidden_size)
    torch.testing.assert_close(unp_out_pad, unp_out_ref, **tol)

    # Unpermute backward: real rows match the baseline, padded rows stay zero.
    unp_out_pad.backward(grad_unp_ref, retain_graph=True)
    assert unp_in_pad.grad is not None
    torch.testing.assert_close(unp_in_pad.grad[real_mask_pad], unp_in_ref.grad, **tol)
    if unp_in_pad.grad.shape[0] > real_total:
        assert torch.all(unp_in_pad.grad[~real_mask_pad] == 0)


# --- torch.compile: the custom ops trace as one graph and match eager ---


@pytest.mark.parametrize("preallocated", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_moe_permute_torch_compile(preallocated, backend):
    num_tokens, num_experts, num_topk, hidden_size = 512, 8, 2, 128
    # Exact count, not a looser bound: the tail rows would stay uninitialised.
    num_permuted_tokens = num_tokens * num_topk if preallocated else -1
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=77)
    base = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")

    def roundtrip(tokens):
        permuted, row_id_map, tokens_per_expert, _, _, _ = moe_permute(
            tokens,
            routing_map=routing_map,
            num_local_experts=num_experts,
            num_permuted_tokens=num_permuted_tokens,
            probs_layout="routing_map",
            backend=backend,
        )
        unpermuted, _ = moe_unpermute(
            permuted,
            row_id_map,
            restore_shape=tokens.shape,
            num_local_experts=num_experts,
            backend=backend,
        )
        return permuted, tokens_per_expert, unpermuted

    # Inference skips the autograd.Function ctx, so the roundtrip must be a single graph.
    with torch.no_grad():
        eager_out = roundtrip(base)
        compiled_out = torch.compile(roundtrip, fullgraph=True)(base)
    for compiled, eager in zip(compiled_out, eager_out):
        torch.testing.assert_close(compiled, eager, atol=0, rtol=0)

    # Training: forward and backward must stay bit-identical to eager.
    tokens_eager = base.detach().clone().requires_grad_(True)
    tokens_compiled = base.detach().clone().requires_grad_(True)
    grad_out = torch.randn_like(base)
    roundtrip(tokens_eager)[2].backward(grad_out)
    torch.compile(roundtrip)(tokens_compiled)[2].backward(grad_out)
    torch.testing.assert_close(tokens_compiled.grad, tokens_eager.grad, atol=0, rtol=0)


# --- Tensorwise-FP8 permute output / unpermute gradient (TURBO) ---

QUANT_DTYPES = [float8_e4m3, float8_e5m2]
# 1000 is not a multiple of the 128-column grouped-GEMM alignment, so the FP8 rows get padded.
QUANT_HIDDEN_SIZES = [2048, 1000]


def _routing_with_unrouted_outlier(num_tokens, num_experts, num_topk, hidden_size, *, seed):
    """topk_indices ending in unrouted tokens (a worst-case dispatch buffer's layout) that
    hold values far above the rest.

    Permute never copies them, so they must not reach the tensorwise scale either.
    """
    routing_map = generate_routing_map(num_tokens, num_experts, num_topk, seed=seed)
    topk_indices = routing_map_to_expert_map(routing_map, num_topk, "topk_idx_int64")
    unrouted = list(range(num_tokens - 37, num_tokens))
    topk_indices[unrouted] = -1
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    tokens[unrouted] = 3.0e4
    return topk_indices, tokens, unrouted


def _assert_same_quantized(got: QuantizedTensor, want: QuantizedTensor):
    assert got.shape == want.shape
    assert torch.equal(got.qdata.view(torch.uint8), want.qdata.view(torch.uint8))
    assert torch.equal(got.scale_inv, want.scale_inv)


@pytest.mark.parametrize("quantize_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("hidden_size", QUANT_HIDDEN_SIZES)
@pytest.mark.parametrize("pad_multiple", [0, 16])
@pytest.mark.parametrize("with_probs", [False, True])
def test_moe_permute_quantize_tensorwise(quantize_dtype, hidden_size, pad_multiple, with_probs):
    """The FP8 output is bit-identical to quantizing the bf16 permute; backward is unchanged."""
    num_tokens, num_experts, num_topk = 1024, 16, 4
    topk_indices, tokens, unrouted = _routing_with_unrouted_outlier(
        num_tokens, num_experts, num_topk, hidden_size, seed=91
    )
    probs = torch.rand((num_tokens, num_topk), dtype=torch.float32, device="cuda") if with_probs else None
    kwargs = dict(
        topk_indices=topk_indices,
        num_local_experts=num_experts,
        num_topk=num_topk,
        pad_multiple=pad_multiple,
        probs=probs,
        backend=BackendType.TURBO,
    )

    ref_tokens = tokens.clone().requires_grad_(True)
    ref, _, ref_tpe, _, _, ref_probs = moe_permute(ref_tokens, **kwargs)
    ref_q = QuantizedTensor.quantize(
        ref.detach(),
        quantize_dtype,
        ScalingGranularity.TENSORWISE,
        axis=-1,
        group_lens=ref_tpe,
        pad_align_last=128,
    )

    got_tokens = tokens.clone().requires_grad_(True)
    got, _, tokens_per_expert, _, scaling_factor, got_probs = moe_permute(
        got_tokens, quantize_dtype=quantize_dtype, **kwargs
    )
    assert isinstance(got, QuantizedTensor) and got._is_grouped_tensor
    assert scaling_factor is None
    _assert_same_quantized(got, ref_q)
    assert torch.equal(got.group_offs, ref_q.group_offs)
    assert torch.equal(tokens_per_expert, ref_tpe)
    if with_probs:
        assert torch.equal(got_probs, ref_probs)

    grad = torch.randn(ref.shape, dtype=torch.bfloat16, device="cuda")
    ref.backward(grad)
    got.backward(grad)
    # TURBO unpermute leaves the gradient rows past the routed count unwritten.
    num_routed = num_tokens - len(unrouted)
    assert torch.equal(got_tokens.grad[:num_routed], ref_tokens.grad[:num_routed])


class _CaptureGrad(torch.autograd.Function):
    """Identity whose backward records the incoming gradient as-is."""

    grads = []

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        _CaptureGrad.grads.append(grad)
        return torch.zeros(grad.shape, dtype=torch.bfloat16, device=grad.device)


@pytest.mark.parametrize("quantize_dtype", QUANT_DTYPES)
@pytest.mark.parametrize("hidden_size", QUANT_HIDDEN_SIZES)
@pytest.mark.parametrize("pad_multiple", [0, 16])
def test_moe_unpermute_grad_quantize_tensorwise(quantize_dtype, hidden_size, pad_multiple):
    """Backward hands ``permuted_tokens`` the tensorwise-FP8 cast of its bf16 gradient."""
    num_tokens, num_experts, num_topk = 1024, 16, 4
    topk_indices, tokens, unrouted = _routing_with_unrouted_outlier(
        num_tokens, num_experts, num_topk, hidden_size, seed=93
    )
    permuted, row_id_map, _, _, _, _ = moe_permute(
        tokens,
        topk_indices=topk_indices,
        num_local_experts=num_experts,
        num_topk=num_topk,
        pad_multiple=pad_multiple,
        backend=BackendType.TURBO,
    )
    grad_out = torch.randn_like(tokens)
    grad_out[unrouted] = 3.0e4
    kwargs = dict(
        restore_shape=tokens.shape,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        backend=BackendType.TURBO,
    )

    x = permuted.detach().requires_grad_(True)
    (ref_grad,) = torch.autograd.grad(moe_unpermute(x, row_id_map, **kwargs)[0], x, grad_out)
    ref_q = QuantizedTensor.quantize(
        ref_grad, quantize_dtype, ScalingGranularity.TENSORWISE, axis=-1, pad_align_last=128
    )

    _CaptureGrad.grads.clear()
    y = _CaptureGrad.apply(permuted.detach().requires_grad_(True))
    out, _ = moe_unpermute(y, row_id_map, grad_quantize_dtype=quantize_dtype, **kwargs)
    out.backward(grad_out)
    (got,) = _CaptureGrad.grads
    assert isinstance(got, QuantizedTensor)
    _assert_same_quantized(got, ref_q)


def test_moe_permute_quantize_requires_turbo():
    """Both options read the TURBO row_id_map layout; any other backend is refused."""
    tokens = torch.randn((64, 128), dtype=torch.bfloat16, device="cuda")
    routing_map = generate_routing_map(64, 8, 2, seed=5)
    with pytest.raises(ValueError, match="TURBO"):
        moe_permute(tokens, routing_map=routing_map, num_local_experts=8, quantize_dtype=float8_e4m3)
    permuted, row_id_map, _, _, _, _ = moe_permute(tokens, routing_map=routing_map, num_local_experts=8)
    with pytest.raises(ValueError, match="TURBO"):
        moe_unpermute(
            permuted,
            row_id_map,
            restore_shape=tokens.shape,
            num_local_experts=8,
            grad_quantize_dtype=float8_e4m3,
        )


@pytest.mark.parametrize("pad_multiple", [0, 16])
def test_moe_permute_quantize_empty_input(pad_multiple):
    tokens = torch.randn((0, 256), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    topk_indices = torch.zeros((0, 2), dtype=torch.int64, device="cuda")
    got, _, _, _, _, _ = moe_permute(
        tokens,
        topk_indices=topk_indices,
        num_local_experts=4,
        num_topk=2,
        pad_multiple=pad_multiple,
        backend=BackendType.TURBO,
        quantize_dtype=float8_e4m3,
    )
    assert isinstance(got, QuantizedTensor)
    assert got.shape == (0, 256) and got.qdata.shape == (0, 256)


# --- HIP permute / unpermute against an exact reference, bit for bit ---
# Hidden sizes cover gfx1250's register-resident forms (every pack count they take) and the chunked
# kernels; a worst-case receive buffer has rows past num_dispatched_tokens.


def _exact_permute_reference(x, probs, row_id_map, num_tokens, num_experts, num_permuted):
    """Permuted tokens / probs as the kernels write them: each routed row a copy of its token's row (its
    prob), every other row (padding, dropped) zero."""
    rows = row_id_map[:num_tokens].long()
    n_routed = rows[:, 2 * num_experts]
    out = torch.zeros(num_permuted, x.shape[1], dtype=x.dtype, device=x.device)
    out_p = torch.zeros(num_permuted, dtype=probs.dtype, device=x.device)
    for idx in range(int(n_routed.max())):
        dst = rows[:, idx]
        live = (idx < n_routed) & (dst > 0)
        tok = live.nonzero(as_tuple=True)[0]
        out[dst[tok] - 1] = x[tok]
        out_p[dst[tok] - 1] = probs[tok, rows[tok, num_experts + idx]]
    return out, out_p


def _exact_unpermute_reference(perm, pprobs, row_id_map, num_tokens, num_experts, probs_width):
    """Each token's routed rows summed in fp32 in row_id_map order, rounded once; its probs scattered back."""
    rows = row_id_map[:num_tokens].long()
    n_routed = rows[:, 2 * num_experts]
    acc = torch.zeros(num_tokens, perm.shape[1], dtype=torch.float32, device=perm.device)
    probs = torch.zeros(num_tokens, probs_width, dtype=pprobs.dtype, device=perm.device)
    for idx in range(int(n_routed.max())):
        src = rows[:, idx]
        live = (idx < n_routed) & (src > 0)
        acc += torch.where(live[:, None], perm[torch.where(live, src - 1, 0)].float(), 0.0)
        tok = live.nonzero(as_tuple=True)[0]
        probs[tok, rows[tok, num_experts + idx]] = pprobs[src[tok] - 1]
    return acc.to(perm.dtype), probs


@pytest.mark.parametrize("hidden_size", [512, 1024, 2048, 4096, 7168, 8192])
@pytest.mark.parametrize("pad_multiple", [0, 16])
@pytest.mark.parametrize("worst_case_buffer", [False, True])
def test_turbo_permute_unpermute_bitwise(hidden_size, pad_multiple, worst_case_buffer):
    from primus_turbo.pytorch.kernels.moe.moe_permute_impl import TurboBackend

    num_tokens, num_experts, num_topk = 1500, 16, 8
    rows = num_tokens + 300 if worst_case_buffer else num_tokens
    g = torch.Generator(device="cuda").manual_seed(hidden_size + pad_multiple)
    experts = torch.rand(rows, 64, generator=g, device="cuda").topk(num_topk, dim=-1).indices - 24
    topk = torch.where((experts >= 0) & (experts < num_experts), experts, -1).to(torch.int64)
    # every received token has a local expert (an expert-parallel receive buffer holds only those)
    topk[:, 0] = torch.randint(0, num_experts, (rows,), generator=g, device="cuda")
    topk[:, 1:] = torch.where(topk[:, 1:] == topk[:, :1], -1, topk[:, 1:])
    topk[num_tokens:] = -1
    x = torch.randn(rows, hidden_size, generator=g, device="cuda").to(torch.bfloat16)
    probs = torch.rand(rows, num_topk, generator=g, device="cuda")
    row_id_map, tokens_per_expert, _, num_dispatched = (
        torch.ops.primus_turbo_cpp_extension.permute_preprocessing(
            topk, num_experts, num_topk, pad_multiple, -1, num_topk
        )
    )
    num_permuted = int(tokens_per_expert.sum())

    perm, _, pprobs = TurboBackend.permute(
        x,
        row_id_map,
        num_dispatched,
        num_permuted,
        num_experts,
        hidden_size,
        pad_multiple,
        None,
        probs,
        0,
        False,
        num_topk,
    )
    want, want_p = _exact_permute_reference(x, probs, row_id_map, num_tokens, num_experts, num_permuted)
    assert torch.equal(perm, want)
    assert torch.equal(pprobs, want_p)

    unp, unp_p = TurboBackend.unpermute(
        perm, row_id_map, num_dispatched, rows, num_experts, hidden_size, pprobs, num_topk, None
    )
    want_u, want_up = _exact_unpermute_reference(perm, pprobs, row_id_map, num_tokens, num_experts, num_topk)
    assert torch.equal(unp[:num_tokens], want_u)
    assert torch.equal(unp_p[:num_tokens], want_up)


def _turbo_case(pad_multiple, with_probs, seed=3):
    num_tokens, num_experts, hidden_size = 256, 8, 128
    routing_map = generate_routing_map(num_tokens, num_experts, 2, seed=seed)
    tokens = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    probs = torch.rand((num_tokens, num_experts), device="cuda") * routing_map.float() if with_probs else None
    permuted, row_id_map, _, _, _, permuted_probs = moe_permute(
        tokens,
        routing_map=routing_map,
        num_local_experts=num_experts,
        pad_multiple=pad_multiple,
        probs=probs,
        probs_layout="routing_map",
        backend=BackendType.TURBO,
    )
    return tokens, probs, permuted, permuted_probs, row_id_map, num_experts


def _turbo_permute(tokens, row_id_map, bound, num_permuted, num_experts, pad_multiple, probs):
    return moe_permute_impl(
        BackendType.TURBO,
        tokens,
        row_id_map,
        bound,
        num_permuted,
        num_experts,
        tokens.shape[1],
        pad_multiple,
        None,
        probs,
        0,
        False,
        0,
    )


@pytest.mark.parametrize("pad_multiple", [0, 16])
@pytest.mark.parametrize("with_probs", [False, True])
def test_turbo_default_row_bound_matches_a_caller_count(pad_multiple, with_probs):
    """Without ``num_dispatched_tokens`` the TURBO kernels bound the rows by the host count: bitwise the results of
    passing that count as a device tensor (permute, unpermute forward and backward, routed amax)."""
    tokens, probs, permuted, permuted_probs, row_id_map, num_experts = _turbo_case(pad_multiple, with_probs)
    num_tokens, hidden_size = tokens.shape
    count = torch.full((1,), num_tokens, dtype=torch.int32, device="cuda")

    perm = [
        _turbo_permute(tokens, row_id_map, b, permuted.shape[0], num_experts, pad_multiple, probs)
        for b in (None, count)
    ]
    for a, b in zip(*perm):
        assert (a is None and b is None) or torch.equal(a, b)
    assert torch.equal(perm[0][0], permuted)

    unperm = [
        moe_unpermute_impl(
            BackendType.TURBO,
            permuted,
            row_id_map,
            b,
            num_tokens,
            num_experts,
            hidden_size,
            permuted_probs,
            0,
            None,
        )
        for b in (None, count)
    ]
    for a, b in zip(*unperm):
        assert (a is None and b is None) or torch.equal(a, b)

    amax = [moe_permute_routed_amax_impl(tokens, row_id_map, b, num_experts) for b in (None, count)]
    assert torch.equal(amax[0], amax[1])

    grads = []
    for b in (None, count):
        x = permuted.detach().clone().requires_grad_()
        out, _ = moe_unpermute(
            x,
            row_id_map,
            b,
            restore_shape=tokens.shape,
            num_local_experts=num_experts,
            pad_multiple=pad_multiple,
            backend=BackendType.TURBO,
        )
        out.backward(torch.ones_like(out))
        grads.append((out.detach(), x.grad))
    for a, b in zip(*grads):
        assert torch.equal(a, b)


def test_turbo_permute_default_row_bound_in_a_cuda_graph():
    """A TURBO permute with the default row bound captures into a CUDA graph (no device tensor made for the bound)
    and replays bitwise the eager result on new tokens."""
    tokens, _, permuted, _, row_id_map, num_experts = _turbo_case(16, False)
    num_permuted = permuted.shape[0]
    static_tokens = tokens.clone()

    def run():
        return _turbo_permute(static_tokens, row_id_map, None, num_permuted, num_experts, 16, None)[0]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    fresh = torch.randn_like(tokens)
    static_tokens.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    eager = _turbo_permute(fresh, row_id_map, None, num_permuted, num_experts, 16, None)[0]
    assert torch.equal(out, eager)
