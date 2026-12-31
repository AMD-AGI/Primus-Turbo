###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import math

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.ops import quantize_sparse_mla_fp8, sparse_mla_fp8_fwd_func

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx950(),
    reason="Native FP8 sparse-MLA forward kernel targets gfx950",
)


def _fp32_sparse_mla_ref(q, kv, topk_indices, attn_sink=None, scale=None, has_rope=False):
    T_len, H, d_q = q.shape
    d_v = 512
    if scale is None:
        scale = 1.0 / math.sqrt(576 if has_rope else 512)
    kv_2d = kv.squeeze(1) if kv.ndim == 3 else kv
    outs, lses = [], []
    for t in range(T_len):
        idx = topk_indices[t]
        valid = idx >= 0
        k_sel = kv_2d[idx.clamp(min=0)].float()
        s = q[t, :, :d_v].float() @ k_sel[:, :d_v].T
        if has_rope:
            s = s + (q[t, :, d_v:576].float() @ k_sel[:, d_v:576].T)
        s = (s * scale).masked_fill(~valid.unsqueeze(0), -1e30)
        if attn_sink is not None:
            logits = torch.cat([s, attn_sink.float().unsqueeze(1)], dim=1)
            lse_t = torch.logsumexp(logits, dim=1)
            p = torch.softmax(logits, dim=1)[:, :-1] * valid.unsqueeze(0).float()
        else:
            has_any = valid.any()
            if has_any:
                lse_t = torch.logsumexp(s, dim=1)
                p = torch.softmax(s, dim=1) * valid.unsqueeze(0).float()
            else:
                lse_t = torch.full((H,), -3.4028234663852886e38, dtype=torch.float32, device=q.device)
                p = torch.zeros_like(s)
        outs.append(p @ k_sel[:, :d_v])
        lses.append(lse_t)
    return torch.stack(outs, dim=0), torch.stack(lses, dim=0)


def _snr_db(ref, out):
    r, o = ref.float(), out.float()
    return 10.0 * math.log10(max((r * r).sum().item(), 1e-30) / max(((r - o) ** 2).sum().item(), 1e-30))


def _cos_sim(ref, out):
    return torch.nn.functional.cosine_similarity(ref.float().reshape(1, -1), out.float().reshape(1, -1)).item()


@pytest.mark.parametrize("num_heads", [64, 128])
@pytest.mark.parametrize("has_rope", [False, True])
@pytest.mark.parametrize("kv_scale_mode", ["tensor", "token"])
@pytest.mark.parametrize("with_sink", [True, False])
def test_sparse_mla_fp8_fwd_accuracy_and_determinism(num_heads, has_rope, kv_scale_mode, with_sink):
    dev = torch.device("cuda")
    T_len, num_kv, K_len = 64, 384, 300  # non-multiple-of-128 K_len exercises tail masking
    d_in = 576 if has_rope else 512
    g = torch.Generator(device=dev).manual_seed(17 + num_heads + int(has_rope) * 3)
    q = torch.randn((T_len, num_heads, d_in), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    kv = torch.randn((num_kv, d_in), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    if kv_scale_mode == "tensor":
        kv = kv / kv.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(torch.bfloat16) * 0.5
    else:
        row_gain = torch.linspace(0.25, 4.0, num_kv, device=dev, dtype=torch.bfloat16).unsqueeze(1)
        kv = kv * row_gain
    topk = torch.randint(0, num_kv, (T_len, K_len), generator=g, device=dev, dtype=torch.int32)
    topk[0:4, 80:] = -1
    topk[5, :] = -1  # all-masked token
    sink = torch.randn((num_heads,), generator=g, device=dev, dtype=torch.float32) * 0.5 if with_sink else None
    scale = 1.0 / math.sqrt(d_in)

    q_fp8, kv_fp8, q_scale, kv_scale = quantize_sparse_mla_fp8(q, kv, kv_scale_mode=kv_scale_mode)
    o_ref, lse_ref = _fp32_sparse_mla_ref(q, kv, topk, attn_sink=sink, scale=scale, has_rope=has_rope)

    o1, lse1 = sparse_mla_fp8_fwd_func(
        q_fp8,
        kv_fp8,
        q_scale,
        kv_scale,
        topk,
        attn_sink=sink,
        scale=scale,
        has_rope=has_rope,
        return_lse=True,
    )
    o2, lse2 = sparse_mla_fp8_fwd_func(
        q_fp8,
        kv_fp8,
        q_scale,
        kv_scale,
        topk,
        attn_sink=sink,
        scale=scale,
        has_rope=has_rope,
        return_lse=True,
    )

    assert torch.equal(o1, o2), "Output is non-deterministic"
    assert torch.equal(lse1, lse2), "LSE is non-deterministic"
    assert not torch.isnan(o1).any()
    assert not torch.isnan(lse1).any()
    assert torch.all(o1[5] == 0), "All-masked row must produce zero output"
    if with_sink:
        torch.testing.assert_close(lse1[5], sink, atol=1e-4, rtol=1e-4)

    # Compare active rows (excluding all-masked row 5 where lse is -FLT_MAX when sink is None)
    active = torch.arange(T_len, device=dev) != 5
    cos = _cos_sim(o_ref[active], o1[active])
    snr = _snr_db(o_ref[active], o1[active])
    rel_frob = (o_ref[active] - o1[active].float()).norm() / o_ref[active].norm().clamp(min=1e-12)
    lse_err = (lse_ref[active] - lse1[active]).abs().max().item()
    assert cos > 0.9985, f"cos too low: {cos:.6f}"
    assert snr > 26.0, f"SNR too low: {snr:.2f} dB"
    assert rel_frob.item() < 0.06, f"rel_frob too high: {rel_frob.item():.4f}"
    lse_tol = 0.05 if kv_scale_mode == "token" else 0.02
    assert lse_err < lse_tol, f"lse_err too high: {lse_err:.4f}"


@pytest.mark.parametrize("num_heads", [64, 128])
@pytest.mark.parametrize("has_rope", [False, True])
def test_sparse_mla_fp8_fwd_fast_path_and_split_pe(num_heads, has_rope):
    dev = torch.device("cuda")
    T_len, num_kv, K_len = 64, 512, 256
    d_in = 576 if has_rope else 512
    g = torch.Generator(device=dev).manual_seed(101 + num_heads)
    q = torch.randn((T_len, num_heads, d_in), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    kv = torch.randn((num_kv, 1, d_in), generator=g, device=dev, dtype=torch.bfloat16) * 0.5
    kv = kv / kv.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(torch.bfloat16) * 0.5
    topk = torch.randint(0, num_kv, (T_len, K_len), generator=g, device=dev, dtype=torch.int32)
    sink = torch.randn((num_heads,), generator=g, device=dev, dtype=torch.float32) * 0.5
    scale = 1.0 / math.sqrt(d_in)

    q_fp8, kv_fp8, q_scale, kv_scale = quantize_sparse_mla_fp8(q, kv, kv_scale_mode="tensor")
    o_ref, lse_ref = _fp32_sparse_mla_ref(q, kv, topk, attn_sink=sink, scale=scale, has_rope=has_rope)

    if has_rope:
        q_nope, q_pe = q_fp8[..., :512].contiguous(), q_fp8[..., 512:].contiguous()
        kv_nope, kv_pe = kv_fp8[:, 0, :512].contiguous(), kv_fp8[:, 0, 512:].contiguous()
    else:
        q_nope, q_pe, kv_nope, kv_pe = q_fp8, None, kv_fp8, None

    o1, lse1 = sparse_mla_fp8_fwd_func(
        q_nope,
        kv_nope,
        q_scale,
        kv_scale,
        topk,
        attn_sink=sink,
        q_pe_fp8=q_pe,
        kv_pe_fp8=kv_pe,
        scale=scale,
        has_rope=has_rope,
        return_lse=True,
        fast_path=True,
    )
    o2, lse2 = sparse_mla_fp8_fwd_func(
        q_nope,
        kv_nope,
        q_scale,
        kv_scale,
        topk,
        attn_sink=sink,
        q_pe_fp8=q_pe,
        kv_pe_fp8=kv_pe,
        scale=scale,
        has_rope=has_rope,
        return_lse=True,
        fast_path=True,
    )

    assert torch.equal(o1, o2) and torch.equal(lse1, lse2), "fast_path non-deterministic"
    assert _cos_sim(o_ref, o1) > 0.9985
    assert _snr_db(o_ref, o1) > 26.0
    assert (lse_ref - lse1).abs().max().item() < 0.02


def test_sparse_mla_fp8_fwd_edge_and_validation():
    dev = torch.device("cuda")
    # Empty token batch
    q_e = torch.empty((0, 64, 512), dtype=torch.float8_e4m3fn, device=dev)
    kv_e = torch.empty((16, 512), dtype=torch.float8_e4m3fn, device=dev)
    qs_e = torch.empty((0, 64), dtype=torch.float32, device=dev)
    tk_e = torch.empty((0, 128), dtype=torch.int32, device=dev)
    o_e, l_e = sparse_mla_fp8_fwd_func(q_e, kv_e, qs_e, 1.0, tk_e, return_lse=True)
    assert o_e.shape == (0, 64, 512) and l_e.shape == (0, 64)

    # Validation checks
    q_bad = torch.empty((4, 64, 512), dtype=torch.bfloat16, device=dev)
    qs_ok = torch.ones((4, 64), dtype=torch.float32, device=dev)
    tk_ok = torch.zeros((4, 128), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        sparse_mla_fp8_fwd_func(q_bad, kv_e, qs_ok, 1.0, tk_ok)
    with pytest.raises(ValueError, match="num_heads"):
        sparse_mla_fp8_fwd_func(
            torch.empty((4, 32, 512), dtype=torch.float8_e4m3fn, device=dev),
            kv_e,
            torch.ones((4, 32), dtype=torch.float32, device=dev),
            1.0,
            tk_ok,
        )
