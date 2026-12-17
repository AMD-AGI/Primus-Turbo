###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL AdaLN modulation GEMMs (skinny M, gfx950):
``primus_turbo.flydsl.gemm.adaln_gemm_kernel`` and its native kernels (``adaln_gemm_native``).

* Host-only: the supported family; the configuration rule (Flux's shapes get the configurations tuned for them,
  every workload shape a valid one); the native kernels' summation-order parameters at Flux's shapes (StaggerU,
  the dgrad's K split) against the argument blocks hipBLASLt launches its kernels for these shapes with; the
  config overrides.
* Any GPU: operand validation (every error is raised before the arch check).
* gfx950: each pass against an fp64 reference at torch's error and deterministic over repeated calls, over the
  DiT workload shapes at M 32 / 64 and the corners of the family (M not a multiple of the M tile, the K / N
  bounds); M below the tile gives the bits of the padded problem (rows are independent in fwd / dgrad, zero rows
  add nothing in wgrad); the dgrad's arrival counters back at zero and the fused dgrad giving the same sums;
  writes only ``out``; a CUDA-graph replay of the dgrad (two launches and fused); the non-default configs
  across the swept configurations bitwise equal to the default (none of them changes the summation order).
"""

import struct

import pytest
import torch

pytest.importorskip("flydsl", reason="the AdaLN GEMMs are FlyDSL kernels")

from primus_turbo.flydsl.gemm import adaln_gemm_kernel as A  # noqa: E402

K = 3072  # Flux (hidden 3072)

# The DiT modulation shapes (K, N) the family is measured on: Flux.1 (3072: double / single blocks, norm_out),
# SD3 / SD3.5-medium / Wan2.1-1.3B (1536), SD3.5-large (2432), Wan2.1-14B / 2.2-A14B (5120), Ideogram4 (512).
WORKLOADS = [
    (3072, 18432),
    (3072, 9216),
    (3072, 6144),
    (1536, 9216),
    (1536, 13824),
    (1536, 3072),
    (2432, 14592),
    (2432, 4864),
    (5120, 30720),
    (512, 18432),
    (512, 4608),
]

# hipBLASLt's argument blocks for these kernels at M = 32, K = 3072 (captured launches, pointers zeroed):
# {(pass, N or K splits): {byte offset: 32-bit word}} of the non-zero words.
# fmt: off
_HIPBLASLT = {
    ("fwd", 18432): {0: 1, 4: 0x80000, 8: 0x10001, 12: 0xC0, 16: 0x4800, 20: 0x20, 24: 1, 28: 0xC00,
                     80: 0x4800, 88: 0x4800, 96: 0xC00, 104: 0xC00, 112: 0x3F800000, 120: 0xC,
                     124: 0xAAAAAAAB, 128: 3, 132: 0xC, 136: 0xC0, 140: 0xC0, 160: 7},
    ("fwd", 9216): {0: 1, 8: 0x10001, 12: 0x90, 16: 0x2400, 20: 0x20, 24: 1, 28: 0xC00, 80: 0x2400,
                    88: 0x2400, 96: 0xC00, 104: 0xC00, 112: 0x3F800000, 120: 0xC, 124: 0xAAAAAAAB, 128: 3,
                    132: 0xC, 136: 0x90, 140: 0x90, 160: 7},
    ("dgrad", 18432): {0: 1, 8: 0x80001, 12: 0xF0, 16: 0xC00, 20: 0x20, 24: 1, 28: 0x4800, 80: 0xC00,
                       84: 0x18000, 88: 0xC00, 92: 0x18000, 96: 0xC00, 104: 0x4800, 112: 0x3F800000,
                       120: 0x90, 124: 0x38E38E39, 128: 5, 132: 0xE, 136: 0xF0, 140: 0xA},
    ("dgrad", 9216): {0: 1, 8: 0x80001, 12: 0xD8, 16: 0xC00, 20: 0x20, 24: 1, 28: 0x2400, 80: 0xC00,
                      84: 0x18000, 88: 0xC00, 92: 0x18000, 96: 0xC00, 104: 0x2400, 112: 0x3F800000,
                      120: 0x48, 124: 0x38E38E39, 128: 4, 132: 8, 136: 0xD8, 140: 9},
    ("reduce", 10): {40: 0x3F800000, 60: 0xC00, 68: 0xC00, 72: 0x18000, 76: 0xC00, 88: 0xC00, 92: 0x20,
                     96: 1, 100: 0xA},
    ("reduce", 9): {40: 0x3F800000, 60: 0xC00, 68: 0xC00, 72: 0x18000, 76: 0xC00, 88: 0xC00, 92: 0x20,
                    96: 1, 100: 9},
}
# fmt: on


def _nonzero(words, upto):
    raw = struct.pack(f"<{len(words)}i", *words)
    return {o: v for o in range(0, upto, 4) if (v := struct.unpack_from("<I", raw, o)[0])}


def test_supported_family():
    """Per pass: K a multiple of 128, N of 256, M / K / N within the pass's measured bounds."""
    assert A.ENVELOPE == {
        "fwd": (64, 512, 3072, 3072, 18432),
        "dgrad": (32, 1536, 3072, 3072, 18432),
        "wgrad": (64, 512, 5120, 3072, 30720),
    }
    for p, (m_max, k_min, k_max, n_min, n_max) in A.ENVELOPE.items():
        for k, n in WORKLOADS:
            inside = k_min <= k <= k_max and n_min <= n <= n_max
            for m in (1, 17, 32, 33, 64):
                assert A.adaln_gemm_supported(p, m, n, k) == (inside and m <= m_max)
        for m, n, k in ((1, n_min, k_min), (m_max, n_max, k_max), (m_max, n_min, k_max)):
            assert A.adaln_gemm_supported(p, m, n, k)
        for m, n, k in ((0, 9216, K), (m_max + 1, 9216, K), (32, 9216 + 128, K), (32, 9216, K + 64),
                        (32, n_min - 256, K), (32, n_max + 256, K), (32, 9216, k_min - 128), (32, 9216, k_max + 128)):  # fmt: skip
            assert not A.adaln_gemm_supported(p, m, n, k)
    for k, n in ((3072, 18432), (3072, 9216)):  # Flux: every pass at M 32
        assert all(A.adaln_gemm_supported(p, 32, n, k) for p in A.ENVELOPE)
    assert not A.adaln_gemm_supported("bwd", 32, 9216, K)


_CUS = 256  # MI355X


def test_config_rule():
    """The rule gives Flux's shapes the configurations tuned for them (and hipBLASLt's order parameters, see
    ``test_native_summation_order_matches_hipblaslt``), and every shape the kernels take a valid
    configuration: the forward's grid within one workgroup per CU, its LDS stages within 160 KiB; the dgrad's grid
    within the CUs, slices of at least 8 blocks of 128 rows when that covers 3/4 of the CUs, else at least 4 (unless
    the split is 1)."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    for m in (1, 32):
        assert NAT._fwd_rule(m, 18432, K, _CUS) == ((96, 3, 0, 0, 0, 4, 128), 96)
        assert NAT._fwd_rule(m, 9216, K, _CUS) == ((64, 2, 0, 0, 0, 4, 128), 0)
        assert NAT._dgrad_splits(m, 18432, K, _CUS) == 10
        assert NAT._dgrad_splits(m, 9216, K, _CUS) == 9
    assert NAT._dgrad_cfg(32, 18432, K) == (2, 8, 0, 0, 0, 0, 4)
    assert NAT._wgrad_cfg(32, 9216, K) == (1, 0, 1)
    shapes = WORKLOADS + [(k, n) for k in (512, 5120) for n in (3072, 30720)]
    for k, n in shapes:
        for m in (1, 32, 33, 64):
            cfg, st = NAT._fwd_rule(m, n, k, _CUS)
            assert NAT._fwd_cfg(m, n, k, None, _CUS) == cfg  # passes the config checks
            bn, nt, _, _, _, stg, sk = cfg
            assert n % bn == 0 and n // bn <= _CUS and nt == bn // 32 and 2 <= stg <= 4
            assert stg * (bn + NAT._mp(m)) * 2 * sk <= 160 * 1024
            assert st in (0, bn) and (not st or k % 256 == 0)
            s = NAT._dgrad_splits(m, n, k, _CUS)
            assert 1 <= s and (k // 128) * s <= _CUS
            deep = min(_CUS // (k // 128), n // 1024)  # the split into slices of >= 8 blocks
            if 4 * (k // 128) * deep >= 3 * _CUS:
                assert s == deep
            assert s == 1 or n // 128 // s >= 4
    assert NAT._mp(1) == NAT._mp(32) == 32 and NAT._mp(33) == NAT._mp(64) == 64
    # N 6144: slices of 8 blocks would occupy 144 of the 256 CUs, so slices of 4
    assert NAT._dgrad_splits(32, 6144, K, _CUS) == 10
    assert NAT._dgrad_splits(32, 14592, 2432, _CUS) == 13
    # fewer CUs: smaller splits, wider column blocks
    assert NAT._dgrad_splits(32, 18432, K, 128) == 5
    assert NAT._fwd_rule(32, 18432, K, 128)[0][0] == 192


def _legacy_fwd_rule(M, N, K, cus):
    """The rule before the small-CU fallback (no fallback: a ValueError when the grid cannot fit the CUs)."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    bn = next((b for b in range(32, 257, 32) if N % b == 0 and N // b <= cus), None)
    if bn is None:
        raise ValueError(f"adaln native fwd: no column block for N {N} on {cus} CUs")
    stg = min(4, NAT._LDS_MAX // ((bn + NAT._mp(M)) * 2 * NAT._SK))
    stagger = bn if K % 256 == 0 and 4 * (N // bn) >= 3 * cus else 0
    return (bn, bn // 32, 0, 0, 0, stg, NAT._SK), stagger


def test_fwd_rule_256_cus_unchanged():
    """On 256 CUs the rule is the one the kernels were tuned with: every shape the family takes, M 8..64."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    shapes = WORKLOADS + [(k, n) for k in (512, 5120) for n in (3072, 30720)]
    for k, n in shapes:
        for m in (8, 16, 32, 64):
            assert NAT._fwd_rule(m, n, k, 256) == _legacy_fwd_rule(m, n, k, 256)


@pytest.mark.parametrize("cus", [64, 128])
def test_fwd_rule_fewer_cus(cus):
    """A device with fewer CUs than the grid wants (a 64-CU compute partition): the rule never raises for a shape
    ``adaln_gemm_supported`` takes, gives a ``BN`` that tiles N and a configuration ``_fwd_cfg`` accepts; the grid
    stays within the CUs whenever some ``BN`` allows it, and otherwise ``BN`` is the largest one possible."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    shapes = WORKLOADS + [(k, n) for k in (512, 5120) for n in (3072, 30720)] + [(3072, 18432 - 256)]
    for k, n in shapes:
        for m in (1, 8, 16, 32, 33, 64):
            cfg, st = NAT._fwd_rule(m, n, k, cus)
            assert NAT._fwd_cfg(m, n, k, None, cus) == cfg
            bn, nt, _, _, _, stg, sk = cfg
            assert 32 <= bn <= 256 and bn % 32 == 0 and n % bn == 0 and nt == bn // 32
            assert 2 <= stg <= 4 and stg * (bn + NAT._mp(m)) * 2 * sk <= 160 * 1024
            assert st in (0, bn) and (not st or k % 256 == 0)
            if n // 256 <= cus:  # the grid can fit: the old rule applies unchanged
                assert n // bn <= cus
                assert (cfg, st) == _legacy_fwd_rule(m, n, k, cus)
            else:  # it cannot: the largest block
                assert bn == 256
            if st:
                assert 4 * (n // bn) >= 3 * cus  # the stagger only where the grid covers 3/4 of the CUs
    if cus == 64:  # N 18432: 288 columns would be needed; 256 gives 72 workgroups
        assert NAT._fwd_rule(32, 18432, K, 64) == ((256, 8, 0, 0, 0, 2, 128), 256)
        assert NAT._fwd_rule(64, 18432, K, 64)[0][0] == 256


def test_rules_agree_with_supported():
    """Every shape ``adaln_gemm_supported`` accepts has a forward configuration and a dgrad split on small devices."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    for cus in (64, 128, 256):
        for k in range(512, 5121, 128):
            for n in range(256, 30721 + 1, 256):
                for m in (1, 32, 33, 64):
                    if A.adaln_gemm_supported("fwd", m, n, k):
                        assert NAT._fwd_cfg(m, n, k, None, cus)[0] <= 256
                    if A.adaln_gemm_supported("dgrad", m, n, k):
                        s = NAT._dgrad_splits(m, n, k, cus)
                        assert 1 <= s and (k // 128) * s <= cus


# ── gfx950 ────────────────────────────────────────────────────────────────────


def _is_gfx950():
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"
    )


gpu = pytest.mark.skipif(not _is_gfx950(), reason="gfx950 only")


def _operands(N, seed, M=32, k=K):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, k, dtype=torch.bfloat16, device="cuda", generator=g)
    w = torch.randn(N, k, dtype=torch.bfloat16, device="cuda", generator=g) * 0.02
    bias = torch.randn(N, dtype=torch.bfloat16, device="cuda", generator=g)
    dy = torch.randn(M, N, dtype=torch.bfloat16, device="cuda", generator=g)
    return x, w, bias, dy


def _rel_err(out, gold):
    return ((out.double() - gold).abs().max() / gold.abs().max()).item()


def _run(pass_, N, x, w, bias, dy):
    M, k = x.shape
    if pass_ == "fwd":
        out = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        return A.adaln_fwd(x, w, bias, out), x.double() @ w.double().T + bias.double()
    if pass_ == "dgrad":
        out = torch.empty(M, k, dtype=torch.bfloat16, device="cuda")
        return A.adaln_dgrad(dy, w, out), dy.double() @ w.double()
    out = torch.empty(N, k, dtype=torch.bfloat16, device="cuda")
    return A.adaln_wgrad(dy, x, out), dy.double().T @ x.double()


def _grid(p):
    """(pass, M, K, N) inside pass ``p``'s envelope: the workload shapes at M 32 and the pass's M max; M off the
    tile (1, 17, 31, 33, 63); the envelope's corners."""
    m_max, k_min, k_max, n_min, n_max = A.ENVELOPE[p]
    g = [(m, k, n) for k, n in WORKLOADS for m in sorted({32, m_max})]
    g += [(1, 3072, 9216), (17, 2432, 4864), (31, 1536, 13824), (33, 3072, 6144), (63, 5120, 30720)]
    g += [(1, k_min, n_min), (m_max, k_min, n_max), (9, k_max, n_min), (m_max, k_max, n_max)]
    return [(p,) + s for s in g if A.adaln_gemm_supported(p, s[0], s[2], s[1])]


@gpu
@pytest.mark.parametrize("pass_,M,k,N", _grid("fwd") + _grid("dgrad") + _grid("wgrad"), ids=lambda v: str(v))
def test_adaln_numerics_and_determinism(pass_, M, k, N):
    x, w, bias, dy = _operands(N, N + k + M + len(pass_), M, k)
    out, gold = _run(pass_, N, x, w, bias, dy)
    ref = {"fwd": lambda: torch.addmm(bias, x, w.T), "dgrad": lambda: dy @ w, "wgrad": lambda: dy.T @ x}[
        pass_
    ]()
    torch.cuda.synchronize()
    # as accurate as torch's own GEMM (bf16 output rounding dominates)
    assert _rel_err(out, gold) <= 1.5 * _rel_err(ref, gold) + 1e-3
    first = out.clone()
    for _ in range(3):
        again, _ = _run(pass_, N, x, w, bias, dy)
        assert torch.equal(again.view(torch.int16), first.view(torch.int16))
    if pass_ == "dgrad":
        from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

        S = NAT._dgrad_splits(M, N, k, NAT._cus(dy.device))
        for _ in range(2):
            one = NAT.dgrad(dy, w, torch.empty_like(out), fused=True)  # reduce in the same launch: same sums
            torch.cuda.synchronize()
            assert torch.equal(one.view(torch.int16), out.view(torch.int16))
        _, cnt = NAT._dgrad_workspace(dy.device, M, N, k, S)
        assert int(cnt.abs().sum()) == 0, "dgrad arrival counters not reset"


@gpu
@pytest.mark.parametrize("M", [1, 17, 31, 33, 50])
@pytest.mark.parametrize("pass_", ["fwd", "dgrad", "wgrad"])
@pytest.mark.parametrize("N", [18432, 9216])
def test_adaln_rows_below_the_tile_bitwise(pass_, N, M):
    """M below the M tile (32 or 64) is the padded problem, bit for bit: the M rows of x / dy run as rows of a
    tile-sized operand whose other rows are zeros (fwd / dgrad outputs are per row; zero rows add +0 in wgrad)."""
    MP = 32 if M <= 32 else 64
    if not A.adaln_gemm_supported(pass_, MP, N, K):
        pytest.skip(f"{pass_} serves M <= {A.ENVELOPE[pass_][0]}")
    x, w, bias, dy = _operands(N, 5 * N + M + len(pass_), MP)
    x[M:] = 0
    dy[M:] = 0
    padded, _ = _run(pass_, N, x, w, bias, dy)
    out, _ = _run(pass_, N, x[:M].contiguous(), w, bias, dy[:M].contiguous())
    torch.cuda.synchronize()
    want = padded if pass_ == "wgrad" else padded[:M]
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))


@gpu
@pytest.mark.parametrize("M", [32, 7])
def test_adaln_wgrad_writes_only_out(M):
    N = 9216
    x, w, bias, dy = _operands(N, 7, M)
    big = torch.full((N + 64, K), 7.0, dtype=torch.bfloat16, device="cuda")
    out = big[32 : 32 + N]  # a contiguous, 16-byte aligned view (e.g. a slice of a flat main_grad)
    A.adaln_wgrad(dy, x, out)
    assert torch.equal(big[:32], torch.full_like(big[:32], 7.0))
    assert torch.equal(big[32 + N :], torch.full_like(big[32 + N :], 7.0))
    gold = dy.double().T @ x.double()
    assert _rel_err(out, gold) <= 1.5 * _rel_err(dy.T @ x, gold) + 1e-3


@gpu
@pytest.mark.parametrize("pass_", ["fwd", "dgrad"])
def test_adaln_writes_only_the_m_rows(pass_):
    """At M below the tile the padded rows' stores land past the output buffer: the memory after ``out`` is
    untouched."""
    N, M = 9216, 5
    x, w, bias, dy = _operands(N, 3, M)
    cols = N if pass_ == "fwd" else K
    big = torch.full((40, cols), 7.0, dtype=torch.bfloat16, device="cuda")
    out = big[:M]
    if pass_ == "fwd":
        A.adaln_fwd(x, w, bias, out)
    else:
        A.adaln_dgrad(dy, w, out)
    assert torch.equal(big[M:], torch.full_like(big[M:], 7.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_adaln_operand_validation():
    N = 9216
    x, w, bias, dy = _operands(N, 1)
    out = torch.empty(32, N, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="bfloat16"):
        A.adaln_fwd(x.float(), w, bias, out)
    with pytest.raises(ValueError, match="micro-batch"):
        x65 = torch.cat([x, x, x[:1]])
        A.adaln_fwd(x65, w, bias, torch.empty(65, N, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="no AdaLN GEMM kernel"):  # the dgrad stops at M 32
        A.adaln_dgrad(torch.cat([dy, dy]), w, torch.empty(64, K, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="contiguous"):
        A.adaln_dgrad(dy, w.T.contiguous().T, torch.empty(32, K, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="aligned"):
        flat = torch.empty(N * K + 1, dtype=torch.bfloat16, device="cuda")
        A.adaln_wgrad(dy, x, flat[1:].view(N, K))
    with pytest.raises(ValueError, match="no AdaLN GEMM kernel"):
        A.adaln_fwd(x, w[:4000], bias[:4000], torch.empty(32, 4000, dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="no AdaLN GEMM kernel"):
        A.adaln_dgrad(
            dy, w[:, :3000].contiguous(), torch.empty(32, 3000, dtype=torch.bfloat16, device="cuda")
        )
    with pytest.raises(ValueError, match="shapes"):
        A.adaln_fwd(x, w, bias, torch.empty(32, N - 1, dtype=torch.bfloat16, device="cuda"))
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    with pytest.raises(ValueError, match="bfloat16"):  # the native entries check too
        NAT.fwd(x.float(), w, bias, out)
    with pytest.raises(ValueError, match="aligned"):
        NAT.wgrad(dy, x, flat[1:].view(N, K))


# ── native kernels ────────────────────────────────────────────────────────────


def test_native_summation_order_matches_hipblaslt():
    """The order parameters the rule gives Flux's shapes (M 32, K 3072, on an MI355X's 256 CUs) are those of
    hipBLASLt's kernels for these shapes, read from the argument blocks it launches them with: the forward's
    StaggerU (info0 bits 16-23: 8 -> K blocks start at (96-column tile mod 8), 0 -> at block 0) and macro tile
    (the grid), and the dgrad's stream-K split (iterations per tile = N / 128, per workgroup ``skw``, the first
    ``ipt - S * skw`` slices one more)."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    for N in (18432, 9216):
        fwd = _HIPBLASLT[("fwd", N)]
        stagger_u = (fwd.get(4, 0) >> 16) & 0xFF
        assert stagger_u in (0, 8)
        cfg, st = NAT._fwd_rule(32, N, K, _CUS)
        assert st == (96 if stagger_u == 8 else 0)  # the stagger tile: hipBLASLt's 96-column macro tile
        assert N // cfg[0] == fwd[12]  # macro tile = N / workgroups
        dg = _HIPBLASLT[("dgrad", N)]
        S = NAT._dgrad_splits(32, N, K, _CUS)
        ipt, skw, sktiles, grid = dg[120], dg[132], dg[140], dg[12]
        assert (K // 128) * S == grid
        base, extra = NAT._dgrad_split(N, S)
        assert (ipt, sktiles) == (N // 128, S) and base == skw and extra == ipt - S * skw


def _ulp_diff(a, b):
    """Max distance in bf16 ulps (ordered integer view)."""
    ia, ib = a.view(torch.int16).int(), b.view(torch.int16).int()
    oa = torch.where(ia < 0, -32768 - ia, ia)
    ob = torch.where(ib < 0, -32768 - ib, ib)
    return int((oa - ob).abs().max())


def test_native_config_overrides():
    """Configs are scalar tuples (FlyDSL cache keys); a prefix overrides, the rest stays the default."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    f18, f9 = NAT._fwd_rule(32, 18432, K)[0], NAT._fwd_rule(32, 9216, K)[0]
    assert NAT._fwd_cfg(32, 9216, K) == f9
    assert NAT._fwd_cfg(32, 18432, K, (96, 6)) == (96, 6) + f18[2:]
    assert NAT._fwd_cfg(32, 9216, K, (64, 2, 12)) == (64, 2, 12) + f9[3:]
    assert NAT._dgrad_cfg(32, 18432, K, (4, 8)) == (4, 8) + NAT._DGRAD[2:]
    assert NAT._dgrad_build(32, 18432, K, None, pf=6, fused=True)[1] == (6, 8, 1) + NAT._DGRAD[3:]
    with pytest.raises(ValueError):
        NAT._fwd_cfg(32, 18432, K, (96, 4))  # 64 columns per wave cross a 96-column stagger tile
    with pytest.raises(ValueError):
        NAT._dgrad_cfg(32, 9216, K, (6, 2))
    with pytest.raises(ValueError):
        NAT._wgrad_cfg(32, 9216, K, (0, 200 * 1024))
    with pytest.raises(ValueError):
        NAT._wgrad_cfg(32, 9216, K, (0, 0, 0, 0))
    with pytest.raises(ValueError):
        NAT._fwd_cfg(32, 9216, K, (64, 2, 0, 0, 0, 4, 256))  # 4 stages of 48 KiB exceed the LDS
    with pytest.raises(ValueError):
        NAT._fwd_cfg(32, 4864, 2432, (32, 1, 0, 0, 0, 4, 256))  # K 2432 is not a multiple of 256
    with pytest.raises(ValueError):
        NAT._fwd_cfg(64, 30720, 5120, (128, 4, 0, 0, 0, 4))  # 4 stages of 48 KiB (M tile 64) exceed the LDS
    assert all(
        isinstance(v, int)
        for v in NAT._fwd_cfg(32, 9216, K) + NAT._dgrad_cfg(32, 9216, K) + NAT._wgrad_cfg(32, 9216, K)
    )


# Non-default native configs (swept configurations): none changes the summation order, so each is compared bit for bit
# to the default.
_NATIVE_VARIANTS = [
    ("fwd", 18432, (96, 3, 8, 0, 0, 0)),  # the register kernel (two waves of NT 3)
    ("fwd", 18432, (96, 6, 8, 0, 0, 0)),  # the register kernel, an earlier default
    ("fwd", 9216, (64, 4, 10, 0, 0, 0)),  # the register kernel, an earlier default
    ("fwd", 18432, (96, 6, 6, 0, 0, 0)),
    ("fwd", 18432, (96, 3, 8, 1, 0, 0)),
    ("fwd", 9216, (64, 4, 6, 0, 0, 0)),  # an earlier default
    ("fwd", 9216, (64, 2, 12, 0, 98304, 0)),
    ("dgrad", 18432, (6, 8, 0)),
    ("dgrad", 9216, (6, 4)),  # two waves of CPL 4
    ("dgrad", 9216, (4, 8, 1)),
    ("dgrad", 18432, (6, 4, 0, 1, 98304)),
    ("wgrad", 18432, (0, 0, 0)),  # an earlier default
    ("wgrad", 18432, (1, 40960, 0)),  # x per wave
    ("wgrad", 9216, (1, 98304, 0)),
    # LDS-staged forward (STG stages of SK K values, NW = 2 BN / (16 NT) waves sharing w and x)
    ("fwd", 9216, (64, 2, 0, 1, 0, 3, 256)),
    ("fwd", 9216, (64, 1, 0, 0, 0, 6, 128)),
    ("fwd", 9216, (64, 4, 0, 1, 0, 2, 256)),
    ("fwd", 18432, (96, 3, 0, 1, 0, 4, 128)),
    ("fwd", 18432, (96, 6, 0, 0, 0, 2, 256)),
    ("fwd", 18432, (96, 3, 0, 1, 0, 8, 64)),
    # dgrad w through LDS stages (LDS-DMA), one wave of CPL 8
    ("dgrad", 18432, (4, 8, 0, 0, 0, 3, 4)),
    ("dgrad", 9216, (4, 8, 0, 0, 0, 4, 4)),
    ("dgrad", 18432, (6, 8, 0, 1, 0, 4, 4)),
    ("dgrad", 9216, (2, 8, 0, 0, 0, 8, 2)),
    # wgrad x tile through LDS once per workgroup
    ("wgrad", 9216, (1, 0, 1)),
    ("wgrad", 18432, (1, 40960, 1)),  # an LDS reservation that allows 4 workgroups per CU
    ("wgrad", 18432, (0, 0, 1)),
    # dgrad PF 4 and 3
    ("dgrad", 18432, (4, 8)),
    ("dgrad", 9216, (4, 8)),
    ("dgrad", 18432, (3, 8)),
]


@gpu
@pytest.mark.parametrize("pass_,N,cfg", _NATIVE_VARIANTS, ids=lambda v: str(v).replace(" ", ""))
def test_native_variants_bitwise(pass_, N, cfg):
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    x, w, bias, dy = _operands(N, 7 * N + len(pass_))
    default, _ = _run(pass_, N, x, w, bias, dy)
    for _ in range(2):  # twice: the fused dgrad's counters must come back to zero
        if pass_ == "fwd":
            out = NAT.fwd(x, w, bias, torch.empty_like(default), cfg=cfg)
        elif pass_ == "dgrad":
            out = NAT.dgrad(dy, w, torch.empty_like(default), cfg=cfg)
        else:
            out = NAT.wgrad(dy, x, torch.empty_like(default), cfg=cfg)
        torch.cuda.synchronize()
        differs = (out.view(torch.int16) != default.view(torch.int16)).float().mean().item()
        assert torch.equal(out.view(torch.int16), default.view(torch.int16)), (
            f"native {cfg} vs the default: {differs * 100:.3f}% differ, max {_ulp_diff(out, default)} ulp"
        )


@gpu
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("N", [18432, 9216])
def test_native_dgrad_graph_replay(N, fused):
    """The native dgrad (two launches, or fused: fp32 partials + arrival counters from the graph's pool)
    replays exactly."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    x, w, bias, dy = _operands(N, 13)
    eager = torch.empty(32, K, dtype=torch.bfloat16, device="cuda")
    NAT.dgrad(dy, w, eager, fused=fused)  # compiles outside the capture
    out = torch.empty_like(eager)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            NAT.dgrad(dy, w, out, fused=fused)
    torch.cuda.current_stream().wait_stream(s)
    for _ in range(3):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16))


@gpu
@pytest.mark.parametrize("M", [32, 64])
@pytest.mark.parametrize("k", [2432, 3072])
def test_fwd_small_cu_fallback_on_this_device(monkeypatch, k, M):
    """The forward block the rule picks for a 64-CU partition (N 18432: BN 256, 72 workgroups, more than the CUs of
    a 64-CU device) launches and is as accurate as torch's GEMM. Without the K-block stagger (K not a multiple of
    256) BN does not change the summation order, so the output equals the default configuration's bit for bit;
    with it the rotation is per BN-column tile, so only the accuracy is compared."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    N = 18432
    x, w, bias, dy = _operands(N, 5 * N + k + M, M, k)
    default, gold = _run("fwd", N, x, w, bias, dy)
    monkeypatch.setattr(NAT, "_cus", lambda device: 64)
    cfg, st = NAT._fwd_rule(M, N, k, 64)
    assert cfg[0] == 256 and bool(st) == (k % 256 == 0)
    assert NAT._fwd_rule(M, N, k)[0][0] != 256  # the default (256 CUs) differs
    out = A.adaln_fwd(x, w, bias, torch.empty_like(default))
    torch.cuda.synchronize()
    ref = torch.addmm(bias, x, w.T)
    assert _rel_err(out, gold) <= 1.5 * _rel_err(ref, gold) + 1e-3
    if not st:
        assert torch.equal(out.view(torch.int16), default.view(torch.int16))
    again = A.adaln_fwd(x, w, bias, torch.empty_like(default))
    assert torch.equal(again.view(torch.int16), out.view(torch.int16))


@gpu
@pytest.mark.parametrize("N", [18432, 9216])
def test_dgrad_small_cu_split_on_this_device(monkeypatch, N):
    """The dgrad split for 64 CUs (smaller than on 256) launches and is as accurate as torch's GEMM."""
    from primus_turbo.flydsl.gemm import adaln_gemm_native as NAT

    x, w, bias, dy = _operands(N, 11 * N)
    monkeypatch.setattr(NAT, "_cus", lambda device: 64)
    assert NAT._dgrad_splits(32, N, K, 64) < NAT._dgrad_splits(32, N, K)
    out, gold = _run("dgrad", N, x, w, bias, dy)
    torch.cuda.synchronize()
    assert _rel_err(out, gold) <= 1.5 * _rel_err(dy @ w, gold) + 1e-3
