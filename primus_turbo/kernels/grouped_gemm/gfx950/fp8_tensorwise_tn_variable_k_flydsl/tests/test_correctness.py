###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of grouped_gemm/gfx950/fp8_tensorwise_tn_variable_k_flydsl against the harness (fp64 reference), for
every split of the rows it knows (padding rows between the groups, which hold NaN, included), every precision and form
the Cell takes, every configuration the pick may take, and what the harness has no case for.

    pytest --import-mode=importlib primus_turbo/kernels/grouped_gemm/gfx950/fp8_tensorwise_tn_variable_k_flydsl

Needs one gfx950 GPU (two for test_runs_on_every_gpu), torch and flydsl; skipped with the reason otherwise.
"""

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
    grouped_gemm_fp8_tensorwise_variable_k as harness,
)
from primus_turbo.kernels.grouped_gemm.gfx950.fp8_tensorwise_tn_variable_k_flydsl.src import (  # noqa: E402
    config,
    entry,
)

run = entry.run
KERNEL_ID = "grouped_gemm/gfx950/fp8_tensorwise_tn_variable_k_flydsl"
BF16 = torch.bfloat16
G_HI, M_HI, N_HI, K_HI = 1024, 65536, 65536, 1048576  # the claimed range; m and n multiples of 4, k from 1

SHAPES = [  # (g, m, n, k)
    # the ends of the claimed range
    (1, 4, 4, 1),
    (G_HI, 64, 48, 20000),
    (2, M_HI, 4, 3000),
    (2, 4, N_HI, 3000),
    (4, 256, 256, K_HI),
    (1, 32768, 16384, 1000),  # one group's out of 1 GiB
    # around a tile (256 x 256) and a K step (128), m and n at every 4-byte alignment of the rows
    (3, 252, 260, 1000),
    (5, 300, 200, 129),
    (3, 516, 100, 383),
    (7, 132, 1004, 2001),
    (3, 1000, 776, 3000),
    # deep groups that are cut into pieces (the first ones) and many groups, which are not
    (8, 2048, 1024, 65536),
    (32, 4096, 2048, 512),
    (32, 2048, 2048, 131072),
    (63, 1024, 1024, 20000),
    (64, 1024, 1024, 20000),
    (200, 512, 768, 50000),
    # DeepSeek-V3: the weights of 8 experts of a rank, 4096 tokens each
    (8, 2048, 7168, 32768),
    (8, 7168, 2048, 32768),
]
FIELDS = ("g", "m", "n", "k")


def _shape(dims):
    return dict(zip(FIELDS, dims))


def assert_right(fn, dims, precision="fp8_e4m3", form=None):
    result = harness.check(fn, _shape(dims), "TN", precision, form=form)
    assert result["status"] == "pass", result


def inputs(dims, **kwargs):
    return harness.inputs(_shape(dims), "TN", **kwargs)


@pytest.mark.parametrize("dims", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_matches_the_reference(dims):
    assert_right(run, dims)


@pytest.mark.parametrize("dims", harness.REQUIRED, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("precision", harness.PRECISIONS)
def test_every_precision(precision, dims):
    assert_right(run, dims, precision)


@pytest.mark.parametrize("dims", [*harness.REQUIRED_FORMS, (3, 252, 260, 1000), (32, 2048, 2048, 131072)])
@pytest.mark.parametrize("out", ("bf16", "fp16", "fp32"))
@pytest.mark.parametrize("write", ("overwrite", "add"))
def test_every_form(write, out, dims):
    for precision in ("fp8_e4m3", "fp8_e5m2xe4m3"):
        assert_right(run, dims, precision, {"write": write, "out": out})


def _deep_and_shallow():
    found = []
    for dims in ((32, 4096, 2048, 4096), (8, 1000, 776, 3000), (8, 2048, 7168, 8192)):
        for cfg in config.four_wave_candidates(dims[1], dims[2], dims[0], 256):
            found.append((dims, cfg))
    return found


@pytest.mark.parametrize("dims,cfg", _deep_and_shallow(), ids=str)
def test_every_configuration(dims, cfg, monkeypatch):
    """What the pick may take: each 4-wave configuration of a shape alone, overwriting and adding."""
    monkeypatch.setattr(config, "four_wave_candidates", lambda *a, **k: (cfg,))
    runtime.clear()
    try:
        for form in ({}, {"write": "add", "out": "fp32"}):
            assert_right(run, dims, form=form)
    finally:
        runtime.clear()  # or later tests run this configuration


def test_the_masked_kernel(monkeypatch):
    """The fallback, where the first 4-wave configuration does not build: n a multiple of 8, bfloat16 or float16, and
    no addition into bfloat16 (it rounds the product first); the rest is refused, writing nothing."""
    monkeypatch.setattr(config, "four_wave_candidates", lambda *a, **k: (("does not build",),))
    runtime.clear()
    try:
        for dims in ((5, 1000, 776, 3000), (8, 2048, 1024, 4096)):
            for form in ({}, {"out": "fp16"}, {"write": "add", "out": "fp16"}):
                assert_right(run, dims, form=form)
        for dims, dtype, write in (
            ((5, 1000, 776, 3000), torch.float32, "overwrite"),
            ((5, 1000, 776, 3000), BF16, "add"),
            ((5, 1000, 772, 3000), BF16, "overwrite"),
        ):
            a, sa, b, sb, offs, lens = inputs(dims)
            out = torch.full(dims[:3], 7.0, dtype=dtype, device="cuda")
            with pytest.raises(ValueError, match="masked"):
                run(a, sa, b, sb, offs, lens, out, write=write)
            torch.cuda.synchronize()
            assert (out == 7.0).all()
    finally:
        runtime.clear()


def test_64_bit_addresses():
    """m * k past 2^32: the masked kernel with 64-bit addresses for every load; what it cannot store is refused."""
    assert_right(run, (2, 4096, 256, 1 << 20))
    assert_right(run, (2, 4096, 256, 1 << 20), form={"write": "add", "out": "fp16"})
    cell = kernels.by_id(KERNEL_ID)
    for dims, form in (
        ((2, 4096, 256, 1 << 20), {"out": "fp32"}),
        ((2, 4096, 256, 1 << 20), {"write": "add"}),
        ((2, 4096, 252, 1 << 20), {}),
    ):
        assert not kernels.accepts(cell, kernels.request(cell, _shape(dims), "TN", form=form)), (dims, form)
    a, sa, b, sb, offs, lens = inputs((2, 4096, 256, 1 << 20))
    out = torch.full((2, 4096, 256), 7.0, dtype=BF16, device="cuda")
    with pytest.raises(ValueError, match="masked"):
        run(a, sa, b, sb, offs, lens, out, write="add")
    torch.cuda.synchronize()
    assert (out == 7.0).all()


@pytest.mark.parametrize(
    "dims,out",
    [((8, 2048, 7168, 32768), "bf16"), ((32, 2048, 2048, 131072), "bf16"), ((32, 2048, 2044, 8192), "fp16")],
    ids=str,
)
def test_deep_groups_where_main_splits_wrong(dims, out):
    """A deep group (skewed, single) with a bfloat16 out, and an fp16 out of n % 8 != 0 where the split would leave the
    masked kernel: computed without the split here, in both forms."""
    for write in ("overwrite", "add"):
        assert_right(run, dims, form={"out": out, "write": write})


def test_the_race():
    """Where auto-tune is on, the configurations race at the first call of a shape, at its write; any pick is right."""
    runtime.force(True)
    runtime.clear()
    try:
        for dims in ((8, 2048, 1024, 4096), (32, 4096, 2048, 512)):
            for form in ({}, {"write": "add", "out": "fp32"}):
                assert_right(run, dims, form=form)
    finally:
        runtime.force(None)
        runtime.clear()


def test_repeats_bit_for_bit():
    operands = inputs((8, 2048, 1024, 65536), split="skewed", padded=True)
    outs = [torch.zeros((8, 2048, 1024), dtype=BF16, device="cuda") for _ in range(4)]
    for out in outs:
        run(*operands, out)
    for out in outs[1:]:
        assert torch.equal(out.view(torch.int16), outs[0].view(torch.int16))


def test_no_rows():
    a, sa, b, sb, offs, lens = inputs((3, 60, 48, 256))
    out = torch.full((3, 60, 48), 7.0, dtype=BF16, device="cuda")
    run(a[:0], sa, b[:0], sb, torch.zeros_like(offs), torch.zeros_like(lens), out, write="add")
    torch.cuda.synchronize()
    assert (out == 7.0).all()
    run(a[:0], sa, b[:0], sb, torch.zeros_like(offs), torch.zeros_like(lens), out)
    torch.cuda.synchronize()
    assert (out == 0).all()


def test_operands_at_any_byte():
    """a and b that start 1 to 15 bytes past a 16-byte boundary give the same bits."""
    a, sa, b, sb, offs, lens = inputs((3, 700, 600, 2000))
    want, got = (torch.zeros((3, 700, 600), dtype=BF16, device="cuda") for _ in range(2))
    run(a, sa, b, sb, offs, lens, want)
    for shift in (1, 2, 3, 4, 8, 15):
        moved = []
        for x in (a, b):
            room = torch.zeros(x.numel() + 16, dtype=torch.uint8, device="cuda")
            moved.append(room[shift : shift + x.numel()].view(x.dtype).view(x.shape).copy_(x))
        got.zero_()
        run(moved[0], sa, moved[1], sb, offs, lens, got)
        assert torch.equal(got, want), shift


def test_two_streams_at_once():
    """Calls of one shape on two streams at once: each stream has its own workspace for the cut groups (a skewed
    split cuts the deep group; fp16 out, which is cut, unlike bfloat16)."""
    dims = (8, 2048, 7168, 32768)
    first, second = inputs(dims, split="skewed", seed=1), inputs(dims, split="skewed", seed=2)
    want = [torch.zeros((8, 2048, 7168), dtype=torch.float16, device="cuda") for _ in range(2)]
    run(*first, want[0])
    run(*second, want[1])
    got = [torch.zeros_like(w) for w in want]
    streams = [torch.cuda.Stream() for _ in range(2)]
    torch.cuda.synchronize()
    for _ in range(3):
        for stream, operands, out in zip(streams, (first, second), got):
            with torch.cuda.stream(stream):
                run(*operands, out)
    torch.cuda.synchronize()
    for g, w in zip(got, want):
        assert torch.equal(g, w)


def test_replays_in_a_graph():
    """A captured call reads the offsets and lengths again at each replay: the groups may be cut differently (fp16
    out, which cuts deep groups)."""
    operands, others = (
        inputs((8, 2048, 7168, 32768), split=split, padded=True) for split in ("ragged", "skewed")
    )
    got, want = (torch.zeros((8, 2048, 7168), dtype=torch.float16, device="cuda") for _ in range(2))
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
            result = harness.check(run, _shape((8, 1000, 776, 3000)), "TN", device=f"cuda:{index}")
            assert result["status"] == "pass", result


def test_refuses_what_is_outside_the_contract():
    a, sa, b, sb, offs, lens = inputs((3, 256, 48, 1000))
    out = torch.full((3, 256, 48), 7.0, dtype=BF16, device="cuda")
    refused = {
        "k that does not agree": (a[:999].contiguous(), sa, b, sb, offs, lens, out),
        "an operand that is not contiguous": (a[:, ::2], sa, b, sb, offs, lens, out[:, :128].contiguous()),
        "a b that is an expanded view": (a, sa, b[:1].expand(1000, 48), sb, offs, lens, out),
        "bf16 operands": (a.to(BF16), sa, b.to(BF16), sb, offs, lens, out),
        "fnuz operands": (
            a.view(torch.float8_e4m3fnuz),
            sa,
            b.view(torch.float8_e4m3fnuz),
            sb,
            offs,
            lens,
            out,
        ),
        "a 3-D b": (a, sa, b[None], sb, offs, lens, out),
        "scales of two elements": (a, sa.repeat(2), b, sb, offs, lens, out),
        "bf16 scales": (a, sa.to(BF16), b, sb, offs, lens, out),
        "offsets of int32": (a, sa, b, sb, offs.int(), lens, out),
        "lengths of int32": (a, sa, b, sb, offs, lens.int(), out),
        "offsets of another number of groups": (a, sa, b, sb, offs[:-1], lens, out),
        "an output of another n": (a, sa, b, sb, offs, lens, out[..., :-1].contiguous()),
        "a transposed output": (a, sa, b, sb, offs, lens, out.transpose(1, 2).contiguous()),
        "an output that is not contiguous": (
            *(a, sa, b, sb, offs, lens),
            torch.full((3, 48, 256), 7.0, dtype=BF16, device="cuda").transpose(1, 2),
        ),
        "an m that is not a multiple of 4": (
            *(a[:, :255].contiguous(), sa, b, sb, offs, lens),
            torch.full((3, 255, 48), 7.0, dtype=BF16, device="cuda"),
        ),
        "an n that is not a multiple of 4": (
            *(a, sa, b[:, :47].contiguous(), sb, offs, lens),
            torch.full((3, 256, 47), 7.0, dtype=BF16, device="cuda"),
        ),
        "operands that are not on a GPU": tuple(t.cpu() for t in (a, sa, b, sb, offs, lens, out)),
    }
    for what, operands in refused.items():
        with pytest.raises(ValueError):
            run(*operands)
            pytest.fail(f"accepted {what}")
        torch.cuda.synchronize()
        assert (operands[-1] == 7.0).all(), f"wrote to the output of {what}"
    with pytest.raises(ValueError):
        run(a, sa, b, sb, offs, lens, out, write="accumulate")


def test_supports_agrees_with_the_kernel():
    cell = kernels.by_id(KERNEL_ID)
    for dims, out_dtype in (
        ((3, 256, 48, 1000), BF16),
        ((1, 4, 4, 1), torch.float32),
        ((3, 255, 48, 1000), torch.float32),
        ((3, 256, 48, 1000), torch.float32),
        ((3, 256, 47, 1000), torch.float16),
    ):
        name = {BF16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}[out_dtype]
        request = kernels.request(cell, _shape(dims), "TN", form={"out": name})
        try:
            run(*inputs(dims), torch.empty((dims[0], dims[1], dims[2]), dtype=out_dtype, device="cuda"))
            taken = True
        except ValueError:
            taken = False
        assert taken == kernels.accepts(cell, request), request
    good = _shape((3, 256, 48, 1000))
    assert not kernels.accepts(cell, kernels.request(cell, good, "TN", contiguous=False))
    assert not kernels.accepts(cell, kernels.request(cell, _shape((1, 65536, 65536, 1000)), "TN"))
