###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250 MXFP8 GEMM kernels, dense (the Kernel Cell ``gemm/gfx1250/mxfp8_nt_tdm_flydsl``) and grouped
(``grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl`` and ``mxfp8_variable_k_tdm_flydsl``), against the recipe
reference, bitwise: integer-valued operands (exact in fp32) in the GEMM layout (packed scales, a and b in 16x16 blocks).
Outputs sit between NaN guard rows: a missed store leaves NaN, a stray one past ``out`` hits a guard."""

import math

import pytest
import torch

from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.config import MXGemmConfig as C
from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src.config import pick_config
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.config import SCHED_P384
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.config import (
    pick_config as pick_grouped_m,
)
from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src.config import (
    pick_config as pick_variable_k,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from tests.pytorch.ref.mxfp8_ref import (
    PAD_SCALE,
    gemm_ref,
    int_valued_operands,
    pack_scales,
    preshuffle_b16,
    quant_rows,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()), reason="needs a gfx1250 GPU"
)

if is_gfx1250():
    from primus_turbo.kernels.gemm.gfx1250.mxfp8_nt_tdm_flydsl.src import entry as CELL
    from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src import entry as NT
    from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src import entry as VK

DEV = "cuda"
BF16, F32 = torch.bfloat16, torch.float32
GROUPED_M, VARIABLE_K = 0, 1
DEFAULT = C(256, 256, 2, 2, 2, 2)
KP1_C2X4 = C(256, 256, 4, 1, 2, 4)  # dense o_proj fwd; the routed experts' grouped-M


def gemm_mxfp8(a, sa, b, sb, out=None, accumulate=False, config=None):
    """The dense GEMM into ``out``, a new bf16 tensor unless given."""
    if out is None:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=BF16, device=a.device)
    CELL.gemm_nt_into(a, sa, b, sb, out, accumulate, config)
    return out


def grouped_gemm_mxfp8(a, sa, b, sb, offs, offs_padded, m, out=None, config=None):
    """The forward / dgrad Cell into ``out``, a new bf16 tensor unless given."""
    if out is None:
        out = torch.empty((m, b.shape[1]), dtype=BF16, device=a.device)
    NT.grouped_gemm_nt_into(a, sa, b, sb, offs_padded, offs, out, config)
    return out


def grouped_gemm_mxfp8_variable_k(a, sa, b, sb, offs, out=None, accumulate=False, config=None):
    """The wgrad Cell into ``out``, a new bf16 tensor unless given."""
    if out is None:
        out = torch.empty((offs.numel() - 1, a.shape[0], b.shape[0]), dtype=BF16, device=a.device)
    VK.grouped_gemm_variable_k_into(a, sa, b, sb, offs, out, accumulate, config)
    return out


def _slack(t, extra=4096):
    """``t`` in a new storage with ``extra`` bytes after it (the MX quantizers allocate that slack after their
    outputs). extra = 0: at 10 MiB or more the allocation is a segment of its own, so the tensor likely ends where
    the mapping does (best effort: the address range after it may still be mapped)."""
    if not extra:
        torch.cuda.empty_cache()
    n = t.numel() * t.element_size()
    v = torch.empty(n + extra, dtype=torch.uint8, device=t.device)[:n].view(t.dtype).view(t.shape)
    return v.copy_(t)


def _blocked(a, extra=4096):
    """``a [M, K]`` in the 16x16 blocks the kernel reads, in a new storage that holds its last (zero-padded) 16-row
    block and ``extra`` bytes after it."""
    M, K = a.shape
    full = torch.zeros(-(-M // 16) * 16, K, dtype=torch.uint8, device=a.device)
    full[:M] = a.view(torch.uint8)
    return _slack(preshuffle_b16(full.view(a.dtype)), extra)[:M]


def _guarded(shape, dtype, init=None):
    """An output of ``shape`` between two NaN guard rows (of its last dim), NaN itself unless ``init`` is given:
    (out, check), where check() asserts the guards are untouched."""
    buf = torch.full((math.prod(shape[:-1]) + 2, shape[-1]), float("nan"), dtype=dtype, device=DEV)
    out = buf[1:-1].view(shape)
    if init is not None:
        out.copy_(init)

    def check():
        assert torch.isnan(buf[0]).all() and torch.isnan(buf[-1]).all(), "a store past out"

    return out, check


def _eq(out, ref):
    torch.testing.assert_close(out, ref.to(out.dtype), rtol=0, atol=0)


def _old_c(shape, dtype, seed):
    """The contents of an accumulation target before the call."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(shape, device=DEV, generator=g) * 64).to(dtype)


def _run_dense(cfg, M, N, K, dt, acc):
    """One dense call into a guarded out: == the exact result, or round(fp32 result + C) (beta = 1, rounded once)."""
    a, sa, b, sb = int_valued_operands(M, N, K, seed=M + N + K)
    ref = gemm_ref(a, sa, b, sb).float()
    c0 = _old_c((M, N), dt, seed=M + N)
    out, check = _guarded((M, N), dt, c0 if acc else None)
    a, sa, b, sb = _blocked(a), pack_scales(sa), _slack(preshuffle_b16(b)), pack_scales(sb)
    gemm_mxfp8(a, sa, b, sb, out=out, config=cfg, accumulate=acc)
    _eq(out, (ref + c0.float()) if acc else ref)
    check()


# DeepSeek-V3's MXFP8 linears (N_out, K_in): MLA q_down, q_up, kv_down, kv_up, o_proj, the shared expert's fc1, fc2.
# On T tokens each runs fwd (T, N, K), dgrad (T, K, N) and wgrad (N, K, T): plain, and into a bf16 / fp32 main_grad.
# T = 8192 is the config table's token count; kv_down at 4096 tokens adds the grid-fill rule's three 128x128 kernels.
LINEARS = [(1536, 7168), (24576, 1536), (576, 7168), (32768, 512), (7168, 16384), (4096, 7168), (7168, 2048)]
SHAPES = [(8192, n_out, k_in) for n_out, k_in in LINEARS] + [(4096, 576, 7168)]


def _production_kernels():
    """{constexprs: (config, (m, n, k), out dtype, accumulate)}: the distinct kernels of those GEMMs (K padded to
    128, as the quantizers pad it), each with a reduced shape that compiles to the same constexprs: the cluster the
    entry point shrinks to, an M tail, the N and K tails of the production shape, K past one pipeline revolution; a
    persistent kernel gets more tiles than workgroups, so that workgroups run several."""
    kernels, n_cus = {}, CELL._num_cus(0)
    for T, n_out, k_in in SHAPES:
        calls = [(T, n_out, k_in, BF16, False), (T, k_in, n_out, BF16, False)]
        calls += [(n_out, k_in, T, dt, acc) for dt, acc in ((BF16, False), (BF16, True), (F32, True))]
        for M, N, K, dt, acc in calls:
            K = -(-K // 128) * 128
            cfg = pick_config(M, N, K, beta1=acc and dt == BF16)
            step = 128 * cfg.kpair
            const = CELL.constexprs(cfg, M, N, K % step != 0, dt == F32, acc, n_cus)
            cm, cn, persist = const[4], const[5], const[10]
            nt = 3 * cn  # odd multiples of the cluster: the entry point keeps it
            mt = cm * (2 * (150 // (cm * nt)) + 1 if persist else 3)
            m, n = mt * cfg.tile_m - 100, nt * cfg.tile_n - (48 if N % cfg.tile_n else 0)
            k = (cfg.num_buffers + 1) * step + (128 if K % step else 0)
            assert CELL.constexprs(cfg, m, n, k % step != 0, dt == F32, acc, n_cus) == const
            kernels.setdefault(const, (cfg, (m, n, k), dt, acc))
    return kernels


def _kernel_id(c):
    flags = zip(("_kt", "_f32", "_acc", "_ce", "_p"), c[6:11])
    return f"t{c[0]}x{c[1]}_nb{c[2]}_kp{c[3]}_c{c[4]}x{c[5]}" + "".join(f for f, on in flags if on is True)


PRODUCTION = _production_kernels() if is_gfx1250() else {}
DENSE_CASES = [(_kernel_id(const), *case) for const, case in PRODUCTION.items()] + [
    # a clustered kernel on a grid with z > 1 (40 M tiles: grid (8, 2, 5)), as the wide MLA projections launch it:
    # plain, and beta = 1 into bf16 with the early old-C fetch (kv_up's wgrad into main_grad)
    ("grid_z", C(256, 256, 4, 1, 2, 2), (40 * 256 - 100, 512, 1280), BF16, False),
    ("grid_z_acc", DEFAULT, (40 * 256 - 100, 512, 1280), BF16, True),
    # beta = 1 into bf16 with a partial N tile: no early old-C fetch, the old C is read at the stores (and a
    # persistent config runs non-persistent)
    ("partial_n_acc", DEFAULT, (300, 720, 1024), BF16, True),
    ("partial_n_acc_persist", C(256, 256, 2, 2, 2, 2, persist=True), (300, 720, 1024), BF16, True),
    ("f32_plain", DEFAULT, (1024, 2048, 4224), F32, False),  # fp32 out without beta = 1, a half last K step
]


@pytest.mark.parametrize("cfg, shape, dt, acc", [c[1:] for c in DENSE_CASES], ids=[c[0] for c in DENSE_CASES])
def test_dense_kernels(cfg, shape, dt, acc):
    """Every kernel the DeepSeek-V3 linears launch, and launch shapes their reduced shapes do not have, bitwise."""
    _run_dense(cfg, *shape, dt, acc)


def _grouped(lens, N, K, seed):
    """A row copy padded to 32 rows per expert (zero rows, scale 127) and b [G, N, K], int-valued, as the kernel
    takes them; the tight and the padded offsets; the exact result."""
    pads = [-(-n // 32) * 32 for n in lens]
    a, sa, _, _ = int_valued_operands(max(sum(pads), 1), 16, K, seed=seed)
    a, sa = a[: sum(pads)].clone(), sa[: sum(pads)].clone()
    offs = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int64, device=DEV)
    offs_p = torch.tensor([0] + torch.tensor(pads).cumsum(0).tolist(), dtype=torch.int64, device=DEV)
    for g, n in enumerate(lens):
        a[int(offs_p[g]) + n : int(offs_p[g + 1])] = 0
        sa[int(offs_p[g]) + n : int(offs_p[g + 1])] = 127
    bb = [int_valued_operands(N, 16, K, seed=seed + 1 + g)[:2] for g in range(len(lens))]
    b, sb = torch.stack([x[0] for x in bb]), torch.stack([x[1] for x in bb])
    ref = torch.zeros(sum(lens), N, dtype=torch.float64, device=DEV)
    for g, n in enumerate(lens):
        r0, rp = int(offs[g]), int(offs_p[g])
        ref[r0 : r0 + n] = gemm_ref(a[rp : rp + n], sa[rp : rp + n], b[g], sb[g])
    return _blocked(a), pack_scales(sa), _slack(preshuffle_b16(b)), pack_scales(sb), offs, offs_p, ref.float()


# 32 experts, as production. m tiles of 256 rows per expert: 1 3 0 0 1 1 3, four times, then 2 0 1 0 (39). Of the
# 2x4 clusters (two consecutive m tiles share B) those that straddle two experts load B per workgroup, those inside
# an expert multicast it, and the last one has a dead second tile.
RAGGED = [1, 513, 0, 0, 64, 255, 700] * 4 + [300, 0, 2, 0]


def test_grouped_gemm_mxfp8():
    """Routed experts fwd / dgrad with ragged, one-row and empty experts, the default config (K >= 2048: c2x4); and
    no expert with rows (out untouched)."""
    N, K = 1024, 2048
    a, sa, b, sb, offs, offs_p, ref = _grouped(RAGGED, N, K, seed=7)
    out, check = _guarded((sum(RAGGED), N), BF16)
    grouped_gemm_mxfp8(a, sa, b, sb, offs, offs_p, sum(RAGGED), out=out)
    _eq(out, ref)
    check()
    zero = torch.zeros_like(offs)
    out, check = _guarded((64, N), BF16)
    grouped_gemm_mxfp8(a, sa, b, sb, zero, zero, 64, out=out)
    assert torch.isnan(out).all()
    check()


@pytest.mark.parametrize("K", [640, 2048], ids=["persistent", "c2x4"])
def test_grouped_gemm_mxfp8_many_experts(K):
    """48 experts (two 32-lane lookup chunks), ~2 m tiles each, with the default configs: K below 2048 runs
    persistent kpair 2 (a half last K step), K = 2048 the 2x4 clusters."""
    lens = [(53 * i) % 900 for i in range(48)]
    N = 1024
    a, sa, b, sb, offs, offs_p, ref = _grouped(lens, N, K, seed=11)
    out, check = _guarded((sum(lens), N), BF16)
    grouped_gemm_mxfp8(a, sa, b, sb, offs, offs_p, sum(lens), out=out)
    _eq(out, ref)
    check()


def _vk(lens, M, N, seed, extra=4096):
    """Variable-K operands over each expert's 128-padded tokens (padding: zero codes, PAD_SCALE for the 32-blocks
    with no token), as the kernel takes them (``extra``: the bytes after a's and b's storage); the offsets; the
    exact per-expert results [G, M, N]."""
    pads = [-(-n // 128) * 128 for n in lens]
    a, sa, b, sb = int_valued_operands(M, N, max(sum(pads), 128), seed=seed)
    offs = torch.tensor([0] + torch.tensor(pads).cumsum(0).tolist(), dtype=torch.int64, device=DEV)
    o = [int(x) for x in offs]
    for g, n in enumerate(lens):
        t0, t1 = o[g] + n, o[g + 1]
        a[:, t0:t1], b[:, t0:t1] = 0, 0
        sa[:, -(-t0 // 32) : t1 // 32], sb[:, -(-t0 // 32) : t1 // 32] = PAD_SCALE, PAD_SCALE
    ref = [
        gemm_ref(a[:, t0:t1], sa[:, t0 // 32 : t1 // 32], b[:, t0:t1], sb[:, t0 // 32 : t1 // 32])
        for t0, t1 in zip(o, o[1:])
    ]
    a, sa, b, sb = _blocked(a, extra), pack_scales(sa), _slack(preshuffle_b16(b), extra), pack_scales(sb)
    return a, sa, b, sb, offs, torch.stack(ref).float()


def _vk_lens(G):
    """Empty experts and odd counts of 128 tokens (a half last K step)."""
    return [128 * (i % 5) + (0 if i % 7 == 3 else 37 * (i % 3)) for i in range(G)]


@pytest.mark.parametrize(
    "G, N, kinds",
    [
        # 2x2 clusters; fp32: not persistent, and its plain store (the first write of a main_grad)
        (32, 2560, ((BF16, True), (BF16, False), (F32, True), (F32, False))),
        (32, 2048, ((BF16, True), (BF16, False))),  # a narrow N into bf16: no cluster, 2 tiles per workgroup
        (40, 2560, ((BF16, True),)),  # more than 32 experts: offsets read per tile, not from a lane table
    ],
    ids=["G32", "G32-narrow", "G40"],
)
def test_grouped_gemm_mxfp8_variable_k(G, N, kinds):
    """Routed experts wgrad with an M tail and the default configs, as production runs them: beta = 1 into a bf16
    main_grad (persistent, the old C fetched early), bf16 out (persistent) and beta = 1 into fp32 (the old C read
    at the stores); an empty expert leaves its slice unchanged (or zero)."""
    M = 320
    a, sa, b, sb, offs, ref = _vk(_vk_lens(G), M, N, seed=13)
    for dt, acc in kinds:
        c0 = _old_c((G, M, N), dt, seed=G + N)
        out, check = _guarded((G, M, N), dt, c0 if acc else None)
        grouped_gemm_mxfp8_variable_k(a, sa, b, sb, offs, out=out, accumulate=acc)
        _eq(out, (ref + c0.float()) if acc else ref)
        check()


# The routed experts with tuned configs in the Cells' ``pick_config``, at micro-batch 1 / 2 / 4: Kimi K3.1 Pro's 224
# local experts (896 at EP 4), fc1 (6144, 3584), fc2 (3584, 3072), 293 / 585 / 1170 rows per expert; MiniMax-M3's 32
# local experts, fc1 (6144, 6144), fc2 (6144, 3072), 512 / 1024 / 2048 rows per expert.
KIMI_G = 224
KIMI_LINEARS = ((6144, 3584), (3584, 3072))
KIMI_ROWS = (293, 585, 1170)
MINIMAX_G = 32
MINIMAX_LINEARS = ((6144, 6144), (6144, 3072))
MINIMAX_ROWS = (512, 1024, 2048)


def _table_kernels(G, linears, all_rows, k):
    """[(mode, config, N, K / out rows, rows per expert)]: the distinct kernels (by constexprs) the configs of G
    experts' ``linears`` compile to at ``all_rows``, each with the smallest whole-tile N (variable-K: and out rows)
    that compiles to the production call's constexprs (``SCHED_CONST_SHAPE``: the production out [G, N_out, K_in]
    itself, whose shape they hold). Grouped-M K is cut to ``k`` K steps of 128, past the slot ring, so the refills
    carry over to the next tile (a multiple of 3 for the 256 x 384 tiles: whole revolutions of their 3 slots, as in
    production)."""
    kernels, n_cus = {}, CELL._num_cus(0)
    for rows in all_rows:
        for n_out, k_in in linears:
            for N, K in ((n_out, k_in), (k_in, n_out)):  # fwd, dgrad
                cfg = pick_grouped_m(N, K, True, G * rows, G)
                const = NT.constexprs(cfg, N, G, False, False, n_cus)
                n = next(
                    t * 256
                    for t in range(1, N // 256 + 1)
                    if NT.constexprs(cfg, t * 256, G, False, False, n_cus) == const
                )
                kernels.setdefault((GROUPED_M, const), (GROUPED_M, cfg, n, k * 128, rows))
            # wgrad into [G, n_out, k_in] over the column copies' 128-padded tokens (the table's rows: T // G)
            T = G * (-(-rows // 128) * 128)
            cfg = pick_variable_k(n_out, k_in, T, True, G)
            const = VK.constexprs(cfg, n_out, k_in, G, True, False, False, k_in, n_cus)
            m, n = next(
                (mt * 256, nt * 256)
                for mt in range(1, n_out // 256 + 1)
                for nt in range(1, k_in // 256 + 1)
                if VK.constexprs(cfg, mt * 256, nt * 256, G, True, False, False, nt * 256, n_cus) == const
            )
            kernels.setdefault((VARIABLE_K, const), (VARIABLE_K, cfg, n, m, rows))
    return sorted(kernels.values(), key=lambda c: (c[0], c[4], c[2], c[3], c[1]))


KIMI = _table_kernels(KIMI_G, KIMI_LINEARS, KIMI_ROWS, 8) if is_gfx1250() else []
# (MiniMax: 27 K steps, the persistent 256 x 384 tiles' steady loop past a cluster sync)
MINIMAX = _table_kernels(MINIMAX_G, MINIMAX_LINEARS, MINIMAX_ROWS, 27) if is_gfx1250() else []


def _table_kernel_ids(kernels):
    return [
        f"{('vark', 'grouped')[c[0] == GROUPED_M]}{c[4]}_t{c[1].tile_m}x{c[1].tile_n}_c{c[1].cluster_m}x"
        f"{c[1].cluster_n}{'_p' * c[1].persist}_x{c[1].sched:x}_n{c[2]}_{'mk'[c[0] == GROUPED_M]}{c[3]}"
        for c in kernels
    ]


def _ragged_lens(G, rows, seed):
    """G ragged row counts around ``rows``: every 7th expert empty, every 13th one row, the rest 0.25 to 1.75 times
    ``rows``."""
    g = torch.Generator().manual_seed(seed)
    lens = ((torch.rand(G, generator=g) * 1.5 + 0.25) * rows).round().int().tolist()
    for e in range(0, G, 7):
        lens[e] = 0
    for e in range(3, G, 13):
        lens[e] = 1
    return lens


def _run_table_kernel(G, mode, cfg, N, km, rows):
    """G ragged experts (empty ones, one row, partial tiles; wgrad: odd counts of 128 tokens) through one kernel,
    bitwise against the exact result in a guarded out, and again bit for bit into a NaN-filled out."""
    lens = _ragged_lens(G, rows, seed=rows + N + km)
    if mode == GROUPED_M:
        a, sa, b, sb, offs, offs_p, ref = _grouped(lens, N, km, seed=rows)

        def call(out):
            return grouped_gemm_mxfp8(a, sa, b, sb, offs, offs_p, sum(lens), out=out, config=cfg)

        shape = (sum(lens), N)
    else:
        a, sa, b, sb, offs, ref = _vk(lens, km, N, seed=rows)

        def call(out):
            return grouped_gemm_mxfp8_variable_k(a, sa, b, sb, offs, out=out, config=cfg)

        shape = (G, km, N)
    out, check = _guarded(shape, BF16)
    call(out)
    _eq(out, ref)
    check()
    again, check = _guarded(shape, BF16)
    call(again)
    assert torch.equal(again, out)
    check()


@pytest.mark.parametrize("mode, cfg, N, km, rows", KIMI, ids=_table_kernel_ids(KIMI))
def test_grouped_gemm_mxfp8_kimi(mode, cfg, N, km, rows):
    """Every kernel the Kimi K3.1 Pro configs compile to, at its production constexprs (224 experts)."""
    _run_table_kernel(KIMI_G, mode, cfg, N, km, rows)


@pytest.mark.parametrize("mode, cfg, N, km, rows", MINIMAX, ids=_table_kernel_ids(MINIMAX))
def test_grouped_gemm_mxfp8_minimax(mode, cfg, N, km, rows):
    """Every kernel the MiniMax-M3 configs compile to, at its production constexprs (32 experts)."""
    _run_table_kernel(MINIMAX_G, mode, cfg, N, km, rows)


# the persistent 256 x 384 kernels (SCHED_P384) on the shortest K they run: 6 K steps, two revolutions of their 3 slots
P384_SHORT = [(m, c, n, 6 * 128, r) for m, c, n, _, r in MINIMAX if c.persist and c.sched & SCHED_P384]


@pytest.mark.parametrize("mode, cfg, N, km, rows", P384_SHORT, ids=_table_kernel_ids(P384_SHORT))
def test_grouped_gemm_mxfp8_384_two_revolutions(mode, cfg, N, km, rows):
    """The persistent 256 x 384 kernels on 6 K steps: one steady revolution (``SCHED_P384_FIRST_SETS_C``: the peeled
    one, no loop), then the drain."""
    _run_table_kernel(MINIMAX_G, mode, cfg, N, km, rows)


def test_grouped_gemm_mxfp8_384_non_persistent():
    """A persistent 256 x 384 config (``SCHED_P384``) on a K that is not whole revolutions of its 3 slots (8 K steps)
    runs non-persistent: the 256 x 384 tile with its plain staged epilogue (three column blocks a row)."""
    cfg = pick_grouped_m(6144, 6144, True, MINIMAX_G * 512, MINIMAX_G)
    assert cfg.persist and cfg.sched & SCHED_P384
    plain = cfg._replace(persist=False, sched=cfg.sched & ~SCHED_P384)
    _run_table_kernel(MINIMAX_G, GROUPED_M, cfg, 1280, 1024, 512)
    gpu = torch.cuda.current_device()
    const = NT.constexprs(plain, 1280, MINIMAX_G, False, False, CELL._num_cus(gpu))
    assert (*const, gpu) in NT._COMPILED


def test_gemm_mxfp8_deterministic():
    """The production kernels repeat bit for bit (operands prepared once): dense c2x4 on random data, grouped-M
    c2x4 and the persistent variable-K wgrad into bf16."""
    g = torch.Generator(device=DEV).manual_seed(7)
    a, sa = quant_rows(torch.randn(1000, 7168, device=DEV, generator=g))
    b, sb = quant_rows(torch.randn(2048, 7168, device=DEV, generator=g))
    dense = _blocked(a), pack_scales(sa), _slack(preshuffle_b16(b)), pack_scales(sb)
    *grouped, _ = _grouped(RAGGED, 1024, 2048, seed=7)
    *vk, _ = _vk(_vk_lens(32), 320, 2560, seed=13)
    c0 = _old_c((32, 320, 2560), BF16, seed=7)
    wgrad = grouped_gemm_mxfp8_variable_k
    calls = (
        (lambda out: gemm_mxfp8(*dense, out=out, config=KP1_C2X4), (1000, 2048)),
        (lambda out: grouped_gemm_mxfp8(*grouped, sum(RAGGED), out=out), (sum(RAGGED), 1024)),
        (lambda out: wgrad(*vk, out=out.copy_(c0), accumulate=True), (32, 320, 2560)),
    )
    for call, shape in calls:
        first = torch.empty(shape, dtype=BF16, device=DEV)
        call(first)
        out = torch.empty_like(first)
        for _ in range(100):
            call(out)
            assert torch.equal(out, first)


def test_gemm_mxfp8_tail_at_allocation_end():
    """Operands that end exactly where their (10 MiB or more) allocation does, so a read past them could fault
    (best effort). With the default configs: a half last K step at kpair 2 reads whole block rows of a and b, so an
    a or b without its slack makes the entry fall back to kpair 1 (never persistent); the variable-K wgrad's empty
    last expert reads inside the operands, and without any token nothing is launched."""
    M, N, K = 16384, 256, 640  # dense default: 128x128, kpair 2 (a half last K step)
    a, sa, b, sb = int_valued_operands(M, N, K, seed=1)
    ref = gemm_ref(a, sa, b, sb).float()
    a0, a = _blocked(a, 0), _blocked(a)
    assert a0.numel() == 10 << 20 and NT._slack(a0) == 0
    sa, sb, bs = pack_scales(sa), pack_scales(sb), preshuffle_b16(b)
    _eq(gemm_mxfp8(a, sa, _slack(bs), sb), ref)
    _eq(gemm_mxfp8(a0, sa, _slack(bs), sb), ref)  # a without slack: kpair 1
    _eq(gemm_mxfp8(a, sa, _slack(bs, 0), sb), ref)  # b without slack: kpair 1
    # beta = 1 into bf16, K % 256 == 128: the persistent c2x2 default needs b's slack; without it kpair 1
    M, N, K = 4096, 3072, 4224
    a, sa, b, sb = int_valued_operands(M, N, K, seed=2)
    ref = gemm_ref(a, sa, b, sb).float()
    out = _old_c((M, N), BF16, seed=2)
    ref = ref + out.float()
    a, sa, b, sb = _blocked(a), pack_scales(sa), _slack(preshuffle_b16(b), 0), pack_scales(sb)
    gemm_mxfp8(a, sa, b, sb, out=out, accumulate=True)
    _eq(out, ref)
    # grouped-M, K < 2048 (the persistent kpair-2 default), K % 256 == 128, b without its slack: kpair 1
    a, sa, b, sb, offs, offs_p, ref = _grouped([5000, 0, 6000, 4000], 512, 640, seed=3)
    _eq(grouped_gemm_mxfp8(a, sa, _slack(b, 0), sb, offs, offs_p, 15000), ref)
    # variable-K, odd counts of 128 tokens and an empty last expert (its K step starts at T, the end of a and b)
    lens = [384, 128, 1408, 2048, 1152, 0]
    a, sa, b, sb, offs, ref = _vk(lens, 2048, 2048, seed=4)
    a0, _, b0, _, _, _ = _vk(lens, 2048, 2048, seed=4, extra=0)
    for x, y in ((a, b), (a0, b), (a, b0)):  # kpair 2 with half steps; a or b without slack: kpair 1
        _eq(grouped_gemm_mxfp8_variable_k(x, sa, y, sb, offs), ref)
    out = grouped_gemm_mxfp8_variable_k(a[:, :0], sa[:, :0], b[:, :0], sb[:, :0], offs * 0)
    assert out.shape == ref.shape and not out.any()


def test_gemm_mxfp8_rejects():
    a, sa, b, sb = int_valued_operands(256, 256, 256)
    sa4, sb4, bs = pack_scales(sa), pack_scales(sb), preshuffle_b16(b)
    with pytest.raises(ValueError, match="16x16 blocks"):  # N % 16 != 0
        gemm_mxfp8(a, sa4, bs[:248], sb4)
    with pytest.raises(ValueError, match="multiple of 128"):  # (the quantizers pad K)
        gemm_mxfp8(a[:, :192].contiguous(), sa4, bs[:, :192].contiguous(), sb4)
    with pytest.raises(ValueError, match="packed"):  # raw scales [rows, K / 32]
        gemm_mxfp8(a, sa, bs, sb)
    with pytest.raises(ValueError, match="E8M0"):
        gemm_mxfp8(a, sa4.float(), bs, sb4)
    with pytest.raises(ValueError, match="last 16-row block"):  # 250 rows, a storage of 250 rows
        gemm_mxfp8(a[:250].clone(), sa4, bs, sb4)
    with pytest.raises(ValueError, match="dense"):  # strided rows
        gemm_mxfp8(a[:, :128], sa4[:, :1].contiguous(), bs[:, :128].contiguous(), sb4[:, :1].contiguous())
    with pytest.raises(ValueError, match="persist=True needs"):
        gemm_mxfp8(a, sa4, bs, sb4, config=C(256, 256, 4, 1, 1, 1, persist=True))
    out = torch.empty(256 * 128 + 128, dtype=BF16, device=DEV).as_strided((256, 256), (128, 1))
    with pytest.raises(ValueError, match="row stride"):  # overlapping output rows
        gemm_mxfp8(a, sa4, bs, sb4, out=out)
    offs = torch.tensor([0, 128, 256, 256], dtype=torch.int64, device=DEV)
    with pytest.raises(ValueError, match="contiguous int64"):
        grouped_gemm_mxfp8(a, sa4, bs.view(1, 256, 256), sb4.view(1, 8, 2, 32, 4), offs[::2], offs[::2], 256)
