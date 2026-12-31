###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx950/fp8_tensorwise_nn_grouped_m_flydsl against the harness (fp64 reference), for
every split of the rows it knows, every precision and form the Cell takes, every configuration the race may pick, and
what the harness has no case for.

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx950/fp8_tensorwise_nn_grouped_m_flydsl

Needs one gfx950 GPU (two for test_runs_on_every_gpu), torch and flydsl; skipped with the reason otherwise.
"""

import functools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo import kernels  # noqa: E402
from primus_turbo.common.flydsl.autotune import runtime  # noqa: E402
from primus_turbo.dispatch.grouped_gemm.contracts import (  # noqa: E402
    grouped_gemm_fp8_tensorwise as harness,
)
from primus_turbo.kernels.grouped_gemm.gfx950.fp8_tensorwise_nn_grouped_m_flydsl.src import (  # noqa: E402
    config,
    entry,
)

run = entry.run
KERNEL_ID = "grouped_gemm/gfx950/fp8_tensorwise_nn_grouped_m_flydsl"
LAYOUT = "NN"
BF16 = torch.bfloat16
G_HI, M_HI, N_HI, K_HI = 1024, 4194304, 65536, 16384  # the claimed range; n and k multiples of 4, k from 132

SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range
    (1, 1, 4, 132),
    (G_HI, 5000, 48, 256),
    (2, M_HI, 4, 256),
    (3, 40, N_HI, 256),
    (3, 40, 36, K_HI),
    # around a tile (256 or 128 x 256) and a K step (128), n and k at every 4-byte alignment of the rows; with
    # k % 128 == 64, a is read line-aligned
    (4, 1024, 256, 132),
    (5, 1283, 36, 140),
    (3, 700, 64, 200),
    (3, 700, 100, 320),
    (7, 65, 128, 380),
    (3, 900, 160, 640),
    (3, 700, 252, 700),
    (3, 700, 260, 1000),
    (9, 700, 512 + 52, 836),
    (8, 600, 300, 132),
    # the groups: up to 8 in SGPRs, more in lanes, one wave of lanes ends at 64
    (9, 2000, 600, 512),
    (63, 4000, 300, 256),
    (64, 4000, 300, 256),
    (65, 4000, 300, 256),
    (200, 9000, 520, 384),
    # b of all groups past 2^31 bytes: 64-bit addresses
    (64, 4096, 4096, 8192),
    # tiles of 256 rows that fill the GPU, in the order the race would pick, and the same with k % 128 == 64
    (8, 16384, 4096, 1024),
    (8, 16384, 4096, 320),
    (8, 16384, 300, 2048),
    # DeepSeek-V3: 8 experts of a rank, both layers of an expert
    (8, 32768, 2048, 7168),
    (8, 32768, 7168, 2048),
    (32, 4096, 2048, 7168),  # 128 rows per expert
]
FIELDS = ("g", "m", "n", "k")


def _shape(dims):
    return dict(zip(FIELDS, dims))


def assert_right(fn, dims, precision="fp8_e4m3", form=None):
    result = harness.check(fn, _shape(dims), LAYOUT, precision, form=form)
    assert result["status"] == "pass", result


def inputs(dims, **kwargs):
    return harness.inputs(_shape(dims), LAYOUT, **kwargs)


@pytest.mark.parametrize("dims", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(dims):
    assert_right(run, dims)


@pytest.mark.parametrize("dims", harness.REQUIRED, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("out", ("bf16", "fp16"))
@pytest.mark.parametrize("precision", harness.PRECISIONS)
def test_every_precision(precision, out, dims):
    assert_right(run, dims, precision, {"out": out})


@pytest.mark.parametrize("precision", harness.PRECISIONS)
@pytest.mark.parametrize("cap_cu", (1, 32, 100000))
def test_capped_to_some_cus(cap_cu, precision):
    """Persistent workgroups, one of them that computes everything, and more than the GPU has CUs; n a multiple of 8."""
    fn = functools.partial(run, cap_cu=cap_cu)
    for dims in ((5, 1900, 256, 256), (5, 1900, 296, 132), (9, 3000, 600, 640), (70, 5000, 1000, 512)):
        for out in ("bf16", "fp16"):
            assert_right(fn, dims, precision, {"out": out})


CONFIGS = sorted(
    {c for n, k, g in ((300, 4096, 8), (7168, 2048, 64), (2048, 1024, 8)) for c in config.candidates(n, k, g)}
)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: "-".join(map(str, c)))
def test_every_configuration(cfg, monkeypatch):
    """What the race may pick: each configuration alone, on shapes whose tiles of 256 rows fill the GPU."""
    monkeypatch.setattr(config, "candidates", lambda n, k, g: [cfg])
    runtime.clear()
    try:
        for dims in (
            (8, 16384, 2048, 256),
            (3, 30000, 1000, 640),
            (20, 40000, 1000, 132),
            (8, 16384, 600, 320),
        ):
            assert not config.small_m(dims[2], dims[0], dims[1], torch.cuda.current_device())
            assert_right(run, dims)
    finally:
        runtime.clear()  # or later tests run this configuration


def test_small_m():
    """Shapes whose tiles of 256 rows would not fill the GPU run tiles of 128 rows."""
    for dims in ((5, 2900, 600, 256), (3, 900, 300, 640), (64, 4096, 768, 256), (8, 2048, 2048, 320)):
        assert config.small_m(dims[2], dims[0], dims[1], torch.cuda.current_device())
        assert_right(run, dims)


def test_the_race():
    """Where auto-tune is on, the configurations race at the first call of a shape; any pick is right."""
    runtime.force(True)
    runtime.clear()
    try:
        for dims in ((8, 4096, 2048, 1024), (5, 3000, 1000, 512)):
            assert_right(run, dims)
    finally:
        runtime.force(None)
        runtime.clear()


def test_repeats_bit_for_bit():
    operands = inputs((8, 5000, 1000, 1024), split="skewed")
    outs = [torch.zeros((5000, 1000), dtype=BF16, device="cuda") for _ in range(4)]
    for out in outs:
        run(*operands, out)
    for out in outs[1:]:
        assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))


def test_no_rows():
    a, sa, b, sb, offs = inputs((3, 60, 48, 256))
    run(a[:0], sa, b, sb, torch.zeros_like(offs), torch.empty((0, 48), dtype=BF16, device="cuda"))
    out = torch.full((60, 48), 7.0, dtype=BF16, device="cuda")
    run(a, sa, b, sb, torch.zeros_like(offs), out)  # rows that no group covers
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_operands_at_any_byte():
    """a and b that start 1 to 15 bytes past a 16-byte boundary give the same bits."""
    a, sa, b, sb, offs = inputs((3, 700, 600, 256))
    want, got = (torch.zeros((700, 600), dtype=BF16, device="cuda") for _ in range(2))
    run(a, sa, b, sb, offs, want)
    for shift in (1, 2, 3, 4, 8, 15):
        moved = []
        for x in (a, b):
            room = torch.zeros(x.numel() + 16, dtype=torch.uint8, device="cuda")
            moved.append(room[shift : shift + x.numel()].view(x.dtype).view(x.shape).copy_(x))
        got.zero_()
        run(moved[0], sa, moved[1], sb, offs, got)
        assert torch.equal(got, want), shift


def test_replays_in_a_graph():
    """A captured call reads the offsets again at each replay: the groups may be cut differently."""
    operands, others = (inputs((8, 3000, 600, 512), split=split) for split in ("ragged", "skewed"))
    got, want = (torch.zeros((3000, 600), dtype=BF16, device="cuda") for _ in range(2))
    run(*operands, got)  # compiles, which a capture cannot
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(*operands, got)
    run(*others, want)
    for tensor, other in zip(operands, others):
        tensor.copy_(other)
    got.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got, want)


def test_runs_on_every_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two visible GPUs")
    for index in (0, 1, 0):
        with torch.cuda.device(index):
            result = harness.check(run, _shape((3, 300, 520, 256)), LAYOUT, device=f"cuda:{index}")
            assert result["status"] == "pass", result


def test_refuses_what_is_outside_the_contract():
    a, sa, b, sb, offs = inputs((3, 256, 48, 256))
    out = torch.full((256, 48), 7.0, dtype=BF16, device="cuda")
    cut = lambda k: (a[:, :k].contiguous(), sa, b[:, :k].contiguous(), sb, offs, out)  # noqa: E731
    refused = {
        "k of 128": cut(128),
        "k that is not a multiple of 4": cut(130),
        "an n that is not a multiple of 4": (
            a,
            sa,
            b[..., :47].contiguous(),
            sb,
            offs,
            out[:, :47].contiguous(),
        ),
        "k that does not agree": (a[:, :200].contiguous(), sa, b, sb, offs, out),
        "an operand that is not contiguous": (a[:, ::2], sa, b[:, ::2], sb, offs, out),
        "a b that is an expanded view": (a, sa, b[:1].expand(3, 256, 48), sb, offs, out),
        "bf16 operands": (a.to(BF16), sa, b.to(BF16), sb, offs, out),
        "fnuz operands": (a.view(torch.float8_e4m3fnuz), sa, b.view(torch.float8_e4m3fnuz), sb, offs, out),
        "a 2-D b": (a, sa, b[0], sb, offs, out),
        "scales of two elements": (a, sa.repeat(2), b, sb, offs, out),
        "bf16 scales": (a, sa.to(BF16), b, sb, offs, out),
        "offsets of int32": (a, sa, b, sb, offs.int(), out),
        "offsets of another number of groups": (a, sa, b, sb, offs[:-1], out),
        "an fp32 output": (a, sa, b, sb, offs, out.float()),
        "an output of another n": (a, sa, b, sb, offs, out[:, :-1].contiguous()),
        "an output that is not contiguous": (
            *(a, sa, b, sb, offs),
            torch.full((48, 256), 7.0, dtype=BF16, device="cuda").t(),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in (a, sa, b, sb, offs, out)),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"
    # the persistent kernel stores 16 bytes of a row of out at once
    a, sa, b, sb, offs = inputs((3, 256, 300, 256))
    out = torch.full((256, 300), 7.0, dtype=BF16, device="cuda")
    with pytest.raises(ValueError, match="multiple of 8"):
        run(a, sa, b, sb, offs, out, cap_cu=32)
    torch.cuda.synchronize()
    assert (out == 7.0).all()


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id(KERNEL_ID)
    for dims in ((3, 256, 48, 256), (1, 1, 4, 132), (3, 256, 48, 128), (3, 256, 47, 1000), (3, 256, 48, 134)):
        request = kernels.request(cell, _shape(dims), LAYOUT)
        try:
            run(*inputs(dims), torch.empty(dims[1:3], dtype=BF16, device="cuda"))
            taken = True
        except ValueError:
            taken = False
        assert taken == kernels.accepts(cell, request), request
    good = _shape((3, 256, 48, 256))
    assert not kernels.accepts(cell, kernels.request(cell, good, LAYOUT, contiguous=False))
    assert kernels.accepts(cell, kernels.request(cell, good, LAYOUT, form={"cap_cu": True}))
    capped = kernels.request(cell, _shape((3, 256, 300, 256)), LAYOUT, form={"cap_cu": True})
    assert not kernels.accepts(cell, capped)
    assert not kernels.accepts(cell, kernels.request(cell, _shape((1, 256, 1 << 22, 256)), LAYOUT))
