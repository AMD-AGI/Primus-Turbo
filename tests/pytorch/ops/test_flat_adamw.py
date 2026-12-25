###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``flat_adamw_``: the fused AdamW step over a flat shard.

The kernel is a port of torch's fused AdamW (``torch._fused_adamw_``), so its gate is bitwise equality with
``torch._fused_adamw_`` on the fp32 gradient followed by ``.to(torch.bfloat16)``, for the master, both moments and the
bf16 copy. The gradient scale and ``found_inf`` paths, step 1 and a late step, weight decay on and off, the bucket sizes
of a Flux transformer's flat parameter buffer (one rank of eight), and ragged and misaligned operands are covered. Every operand refusal
and the registered fake are tested too; the checks that need no memory run on meta tensors, so they need no GPU.
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.optimizer.flat_adamw_impl import flat_adamw_impl
from primus_turbo.pytorch.ops import flat_adamw_

# supported on gfx950 only (docs/supported_ops.md): the gfx942 CI job builds the kernel but does not run these
HAS_GPU = torch.cuda.is_available() and is_gfx950()
needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="flat_adamw_ is supported on gfx950 only")

# The shard of each bucket on one rank (padded numel / 8) of the Flux transformer's flat layout at dp 8: the four
# distinct sizes of its 59 buckets, the last the double blocks' and the first the smallest group.
BUCKET_NUMELS = (2384704, 4352256, 17699008, 42478912)

LR, BETA1, BETA2, EPS = 2e-4, 0.9, 0.95, 1e-8
# 0 ulp: the op is bitwise equal to torch's kernel. (A 1 ulp bound on the fp32 master would be the fallback.)
MAX_ULP = 0

# (grad_scale, found_inf): none, a scale that is not a power of two (the division rounds), a found_inf that is not
# set, both, and a found_inf that is set (the call must change nothing).
SCALE_CASES = [(None, None), (1.37, None), (None, 0.0), (1.37, 0.0), (None, 1.0), (1.37, 1.0)]


def _scalar(value, device):
    return None if value is None else torch.tensor(value, dtype=torch.float32, device=device)


def _make_state(n, seed, wide=False, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    master = torch.randn(n, generator=g, device=device) * 0.05
    exp_avg = torch.randn(n, generator=g, device=device) * 1e-3
    exp_avg_sq = torch.rand(n, generator=g, device=device) * 1e-6
    grad = torch.randn(n, generator=g, device=device) * 1e-2
    if wide:  # exponents spread over +-12 binades
        for t in (master, exp_avg, grad):
            t.mul_(torch.exp2(torch.randint(-12, 12, (n,), generator=g, device=device).float()))
        exp_avg_sq = (
            torch.randn(n, generator=g, device=device)
            * torch.exp2(torch.randint(-12, 12, (n,), generator=g, device=device).float())
        ) ** 2
    return master, exp_avg, exp_avg_sq, grad.to(torch.bfloat16)


def _reference(master, exp_avg, exp_avg_sq, grad_bf16, step, wd, grad_scale, found_inf):
    """torch's fused AdamW on the fp32 gradient, then the bf16 rounding of the master."""
    p, m, v = master.clone(), exp_avg.clone(), exp_avg_sq.clone()
    g = grad_bf16.float()
    torch._fused_adamw_(
        [p],
        [g],
        [m],
        [v],
        [],
        [step],
        lr=LR,
        beta1=BETA1,
        beta2=BETA2,
        weight_decay=wd,
        eps=EPS,
        amsgrad=False,
        maximize=False,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )
    return p, m, v, p.to(torch.bfloat16)


def _bits(t):
    return t.view(torch.int32 if t.dtype == torch.float32 else torch.int16).to(torch.int64)


def _assert_bits(name, got, want):
    gi, wi = _bits(got), _bits(want)
    diff = (gi - wi).abs()
    if int(diff.max()) > MAX_ULP:
        bad = int((diff > 0).sum())
        i = int((diff > 0).nonzero()[0])
        pytest.fail(
            f"{name}: {bad} of {got.numel()} elements differ, max {int(diff.max())} ulp; first at {i}: "
            f"got {got[i].item()!r} want {want[i].item()!r}"
        )


def _run(n, seed, step, wd, scale, found, wide=False):
    master, exp_avg, exp_avg_sq, grad = _make_state(n, seed, wide)
    step_t = torch.tensor(float(step), device="cuda")
    gs, fi = _scalar(scale, "cuda"), _scalar(found, "cuda")
    want_p, want_m, want_v, want_out = _reference(master, exp_avg, exp_avg_sq, grad, step_t, wd, gs, fi)
    sentinel = torch.full((n,), 7.0, device="cuda").to(torch.bfloat16)
    out = sentinel.clone()
    if found == 1.0:  # a dropped step: nothing changes, the output buffer included
        want_out = sentinel
    flat_adamw_(master, exp_avg, exp_avg_sq, grad, out, step_t, LR, BETA1, BETA2, EPS, wd, gs, fi)
    _assert_bits("master", master, want_p)
    _assert_bits("exp_avg", exp_avg, want_m)
    _assert_bits("exp_avg_sq", exp_avg_sq, want_v)
    _assert_bits("out_bf16", out, want_out)


# ── numerics ───────────────────────────────────────────────────────────────────────────────────────────────────


@needs_gpu
@pytest.mark.parametrize("n", BUCKET_NUMELS)
@pytest.mark.parametrize("step", [1, 1000])
@pytest.mark.parametrize("wd", [0.0, 0.1])
@pytest.mark.parametrize("scale,found", SCALE_CASES)
def test_matches_torch_fused_adamw(n, step, wd, scale, found):
    _run(n, seed=n + step, step=step, wd=wd, scale=scale, found=found)


@needs_gpu
@pytest.mark.parametrize("step", [1, 1000])
@pytest.mark.parametrize("wd", [0.0, 0.1])
@pytest.mark.parametrize("scale", [None, 3.0])
def test_wide_dynamic_range(step, wd, scale):
    _run(1 << 20, seed=11, step=step, wd=wd, scale=scale, found=None, wide=True)


@needs_gpu
@pytest.mark.parametrize("n", [1, 2, 7, 8, 9, 15, 63, 257, 1000003])
def test_ragged_numel(n):
    _run(n, seed=n, step=5, wd=0.1, scale=1.37, found=0.0)


@needs_gpu
@pytest.mark.parametrize(
    "offsets", [(1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 3)]
)
def test_misaligned_operands(offsets):
    """Operands that are views at an offset not a multiple of 16 bytes take the one-element-per-thread kernel."""
    n = 5000
    master0, exp_avg0, exp_avg_sq0, grad0 = _make_state(n, seed=3)
    step_t = torch.tensor(9.0, device="cuda")
    want_p, want_m, want_v, want_out = _reference(
        master0, exp_avg0, exp_avg_sq0, grad0, step_t, 0.1, None, None
    )
    names = ("master", "exp_avg", "exp_avg_sq", "grad", "out")
    bufs = {}
    for name, off, src in zip(
        names, offsets, (master0, exp_avg0, exp_avg_sq0, grad0, torch.zeros_like(grad0))
    ):
        buf = torch.zeros(n + 8, dtype=src.dtype, device="cuda")
        buf[off : off + n] = src
        bufs[name] = buf
    views = {name: bufs[name][off : off + n] for name, off in zip(names, offsets)}
    flat_adamw_(
        views["master"], views["exp_avg"], views["exp_avg_sq"], views["grad"], views["out"], step_t, LR, BETA1, BETA2,
        EPS, 0.1,
    )  # fmt: skip
    _assert_bits("master", views["master"], want_p)
    _assert_bits("exp_avg", views["exp_avg"], want_m)
    _assert_bits("exp_avg_sq", views["exp_avg_sq"], want_v)
    _assert_bits("out_bf16", views["out"], want_out)


@needs_gpu
def test_out_is_the_rank_chunk_of_a_gather_buffer():
    """``out_bf16`` is the chunk of the all-gather output this rank owns: the other chunks are not touched."""
    shard, world, rank = 1 << 18, 8, 3
    master, exp_avg, exp_avg_sq, grad = _make_state(shard, seed=5)
    step_t = torch.tensor(2.0, device="cuda")
    want_p, want_m, want_v, want_out = _reference(master, exp_avg, exp_avg_sq, grad, step_t, 0.1, None, None)
    param_buf = torch.full((world * shard,), 7.0, device="cuda").to(torch.bfloat16)
    chunk = param_buf[rank * shard : (rank + 1) * shard]
    flat_adamw_(master, exp_avg, exp_avg_sq, grad, chunk, step_t, LR, BETA1, BETA2, EPS, 0.1)
    _assert_bits("master", master, want_p)
    _assert_bits("out chunk", chunk, want_out)
    rest = torch.cat([param_buf[: rank * shard], param_buf[(rank + 1) * shard :]])
    assert bool((rest == 7.0).all())


@needs_gpu
def test_steps_chain():
    """Three consecutive updates, the state of each fed to the next, as a training loop does."""
    n = 1 << 20
    master, exp_avg, exp_avg_sq, grad = _make_state(n, seed=21)
    p, m, v = master.clone(), exp_avg.clone(), exp_avg_sq.clone()
    out = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    step_t = torch.zeros((), device="cuda")
    gs = torch.tensor(1.5, device="cuda")
    for i in range(3):
        step_t += 1
        g = torch.Generator(device="cuda").manual_seed(100 + i)
        grad_i = (torch.randn(n, generator=g, device="cuda") * 1e-2).to(torch.bfloat16)
        torch._fused_adamw_(
            [p], [grad_i.float()], [m], [v], [], [step_t], lr=LR, beta1=BETA1, beta2=BETA2, weight_decay=0.1, eps=EPS,
            amsgrad=False, maximize=False, grad_scale=gs, found_inf=None,
        )  # fmt: skip
        flat_adamw_(master, exp_avg, exp_avg_sq, grad_i, out, step_t, LR, BETA1, BETA2, EPS, 0.1, gs, None)
        _assert_bits(f"master after step {i + 1}", master, p)
        _assert_bits(f"exp_avg after step {i + 1}", exp_avg, m)
        _assert_bits(f"exp_avg_sq after step {i + 1}", exp_avg_sq, v)
        _assert_bits(f"out_bf16 after step {i + 1}", out, p.to(torch.bfloat16))


@needs_gpu
def test_empty_shard_is_a_no_op():
    z32, zb = torch.empty(0, device="cuda"), torch.empty(0, dtype=torch.bfloat16, device="cuda")
    flat_adamw_(
        z32,
        z32.clone(),
        z32.clone(),
        zb,
        zb.clone(),
        torch.tensor(1.0, device="cuda"),
        LR,
        BETA1,
        BETA2,
        EPS,
        0.1,
    )


@needs_gpu
def test_gradient_is_not_modified():
    """Unlike torch's kernel, the op does not write ``grad / grad_scale`` back."""
    master, exp_avg, exp_avg_sq, grad = _make_state(4096, seed=8)
    before = grad.clone()
    flat_adamw_(
        master, exp_avg, exp_avg_sq, grad, torch.empty_like(grad), torch.tensor(1.0, device="cuda"), LR, BETA1, BETA2,
        EPS, 0.1, torch.tensor(4.0, device="cuda"),
    )  # fmt: skip
    assert torch.equal(grad, before)


# ── operands: refusals ─────────────────────────────────────────────────────────────────────────────────────────

DEVICES = ["meta"] + (["cuda"] if HAS_GPU else [])


def _operands(device, n=64):
    return dict(
        master_fp32=torch.zeros(n, dtype=torch.float32, device=device),
        exp_avg=torch.zeros(n, dtype=torch.float32, device=device),
        exp_avg_sq=torch.zeros(n, dtype=torch.float32, device=device),
        grad_bf16=torch.zeros(n, dtype=torch.bfloat16, device=device),
        out_bf16=torch.zeros(n, dtype=torch.bfloat16, device=device),
        step=torch.ones((), dtype=torch.float32, device=device),
        lr=LR,
        beta1=BETA1,
        beta2=BETA2,
        eps=EPS,
        weight_decay=0.1,
        grad_scale=None,
        found_inf=None,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_valid_call_passes_the_checks(device):
    kw = _operands(device)
    kw["grad_scale"], kw["found_inf"] = _scalar(2.0, device), _scalar(0.0, device)
    flat_adamw_(**kw)  # a fake call returns None; a real one updates zeros


def _wrong_dtype(name, dtype):
    return lambda kw: kw.__setitem__(name, kw[name].to(dtype))


def _strided(name):
    def f(kw):
        t = kw[name]
        kw[name] = torch.zeros(2 * t.numel(), dtype=t.dtype, device=t.device)[::2]

    return f


def _shorter(name):
    return lambda kw: kw.__setitem__(name, kw[name][:-1])


def _set(name, value):
    return lambda kw: kw.__setitem__(name, value)


def _out_outside_storage(kw):
    """out_bf16 becomes a view that reaches past the end of its storage.

    On real memory torch refuses to build such a view (as_strided checks the storage), so the
    storage is shrunk under the view instead; a meta tensor has no such check.
    """
    out = kw["out_bf16"]
    if out.device.type == "meta":
        buf = torch.zeros(out.numel() // 2, dtype=out.dtype, device=out.device)
        kw["out_bf16"] = buf.as_strided((out.numel(),), (1,), 0)
    else:
        out.untyped_storage().resize_(out.numel() * out.element_size() // 2)


REFUSALS = [
    ("master dtype", _wrong_dtype("master_fp32", torch.bfloat16), "master_fp32 must be float32"),
    ("exp_avg dtype", _wrong_dtype("exp_avg", torch.float16), "exp_avg must be float32"),
    ("exp_avg_sq dtype", _wrong_dtype("exp_avg_sq", torch.float64), "exp_avg_sq must be float32"),
    ("grad dtype", _wrong_dtype("grad_bf16", torch.float32), "grad_bf16 must be bfloat16"),
    ("out dtype", _wrong_dtype("out_bf16", torch.float16), "out_bf16 must be bfloat16"),
    ("master strided", _strided("master_fp32"), "master_fp32 must be contiguous"),
    ("exp_avg strided", _strided("exp_avg"), "exp_avg must be contiguous"),
    ("exp_avg_sq strided", _strided("exp_avg_sq"), "exp_avg_sq must be contiguous"),
    ("grad strided", _strided("grad_bf16"), "grad_bf16 must be contiguous"),
    ("out strided", _strided("out_bf16"), "out_bf16 must be contiguous"),
    ("exp_avg numel", _shorter("exp_avg"), "exp_avg has 63 elements"),
    ("exp_avg_sq numel", _shorter("exp_avg_sq"), "exp_avg_sq has 63 elements"),
    ("grad numel", _shorter("grad_bf16"), "grad_bf16 has 63 elements"),
    ("out numel", _shorter("out_bf16"), "out_bf16 has 63 elements"),
    ("out outside its storage", _out_outside_storage, "does not lie inside its storage"),
    ("step dtype", _wrong_dtype("step", torch.float64), "step must be a float32 tensor with one element"),
    (
        "step numel",
        lambda kw: kw.__setitem__("step", kw["step"].reshape(1).expand(2).contiguous()),
        "step must be",
    ),
    ("lr negative", _set("lr", -1e-3), "lr must be finite and non-negative"),
    ("lr nan", _set("lr", float("nan")), "lr must be finite and non-negative"),
    ("beta1 one", _set("beta1", 1.0), "beta1 and beta2 must be in"),
    ("beta2 negative", _set("beta2", -0.1), "beta1 and beta2 must be in"),
    ("eps negative", _set("eps", -1e-8), "eps must be finite and non-negative"),
    ("eps inf", _set("eps", float("inf")), "eps must be finite and non-negative"),
    ("weight_decay negative", _set("weight_decay", -0.1), "weight_decay must be finite and non-negative"),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("label,mutate,message", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_refuses(device, label, mutate, message):
    kw = _operands(device)
    mutate(kw)
    with pytest.raises(ValueError, match=message):
        flat_adamw_(**kw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["grad_scale", "found_inf"])
@pytest.mark.parametrize("bad", ["dtype", "numel"])
def test_refuses_a_bad_optional_scalar(device, name, bad):
    kw = _operands(device)
    kw[name] = (
        torch.ones((), dtype=torch.float64, device=device) if bad == "dtype" else torch.ones(2, device=device)
    )
    with pytest.raises(ValueError, match=f"{name} must be a float32 tensor with one element"):
        flat_adamw_(**kw)


@needs_gpu
def test_refuses_cpu_tensors():
    kw = _operands("cpu")
    # the custom op is registered for CUDA only, so the dispatcher refuses a CPU tensor before the
    # operand checks run (a stand-in without that registration reaches them: ValueError)
    with pytest.raises((NotImplementedError, ValueError), match="CPU|must be CUDA tensors"):
        flat_adamw_(**kw)


@needs_gpu
def test_refuses_an_operand_on_another_device():
    kw = _operands("cuda")
    kw["grad_bf16"] = kw["grad_bf16"].cpu()
    with pytest.raises(ValueError, match="grad_bf16 is on cpu"):
        flat_adamw_(**kw)
    kw = _operands("cuda")
    kw["step"] = kw["step"].cpu()
    with pytest.raises(ValueError, match="step is on cpu"):
        flat_adamw_(**kw)


@needs_gpu
@pytest.mark.parametrize(
    "alias",
    [("exp_avg", "master_fp32"), ("exp_avg_sq", "exp_avg"), ("out_bf16", "grad_bf16")],
    ids=["master=exp_avg", "exp_avg=exp_avg_sq", "out=grad"],
)
def test_refuses_overlapping_operands(alias):
    a, b = alias
    kw = _operands("cuda")
    kw[a] = kw[b]
    with pytest.raises(ValueError, match="overlap"):
        flat_adamw_(**kw)


@needs_gpu
def test_refuses_a_partially_overlapping_view():
    kw = _operands("cuda", n=64)
    buf = torch.zeros(128, device="cuda")
    kw["master_fp32"], kw["exp_avg"] = buf[:64], buf[32:96]
    with pytest.raises(ValueError, match="overlap"):
        flat_adamw_(**kw)


@needs_gpu
@pytest.mark.parametrize("scalar", ["step", "grad_scale", "found_inf"])
@pytest.mark.parametrize("operand", ["master_fp32", "out_bf16"])
def test_refuses_a_scalar_that_lies_inside_an_operand(scalar, operand):
    """The scalars are read while the shard is written: a one-element view of an operand is refused."""
    kw = _operands("cuda")
    if operand == "master_fp32":
        kw[scalar] = kw[operand][:1]
    else:  # a float32 element inside the bf16 copy's bytes
        kw[scalar] = kw[operand].view(torch.float32)[:1]
    with pytest.raises(ValueError, match="overlap"):
        flat_adamw_(**kw)


@needs_gpu
def test_disjoint_slices_of_one_buffer_are_accepted():
    """The shard stores are one buffer each, split into per-bucket views: disjoint views of a buffer are fine."""
    kw = _operands("cuda", n=64)
    buf = torch.zeros(192, device="cuda")
    kw["master_fp32"], kw["exp_avg"], kw["exp_avg_sq"] = buf[:64], buf[64:128], buf[128:]
    flat_adamw_(**kw)


@needs_gpu
def test_cpp_op_refuses_what_unsafe_memory_access_would_follow():
    """The C++ checks stand behind the Python ones for a direct call of the registered op."""
    op = torch.ops.primus_turbo_cpp_extension.flat_adamw
    kw = _operands("cuda")
    args = lambda kw: [kw[k] for k in (  # noqa: E731
        "master_fp32", "exp_avg", "exp_avg_sq", "grad_bf16", "out_bf16", "step", "lr", "beta1", "beta2", "eps",
        "weight_decay", "grad_scale", "found_inf",
    )]  # fmt: skip
    op(*args(kw))
    bad = _operands("cuda")
    bad["grad_bf16"] = bad["grad_bf16"].float()
    with pytest.raises(RuntimeError, match="grad_bf16 must be BFloat16"):
        op(*args(bad))
    bad = _operands("cuda")
    _out_outside_storage(bad)
    with pytest.raises(RuntimeError, match="out_bf16"):
        op(*args(bad))
    bad = _operands("cuda")
    bad["exp_avg"] = bad["master_fp32"]
    with pytest.raises(RuntimeError, match="unsupported operation"):
        op(*args(bad))
    bad = _operands("cuda")
    bad["found_inf"] = torch.ones(2, device="cuda")
    with pytest.raises(RuntimeError, match="found_inf must be"):
        op(*args(bad))


# ── registration and the fake ───────────────────────────────────────────────────────────────────────────────────


def test_registered_schema_marks_the_mutated_operands():
    schema = torch.ops.primus_turbo_cpp_extension.flat_adamw.default._schema
    written = {a.name for a in schema.arguments if a.alias_info is not None and a.alias_info.is_write}
    assert written == {"master_fp32", "exp_avg", "exp_avg_sq", "out_bf16"}
    schema = torch.ops.primus_turbo.flat_adamw_impl.default._schema
    written = {a.name for a in schema.arguments if a.alias_info is not None and a.alias_info.is_write}
    assert written == {"master_fp32", "exp_avg", "exp_avg_sq", "out_bf16"}


def test_fake_returns_nothing_and_touches_nothing():
    kw = _operands("meta", n=1 << 20)
    kw["grad_scale"], kw["found_inf"] = _scalar(2.0, "meta"), _scalar(0.0, "meta")
    assert flat_adamw_(**kw) is None
    assert flat_adamw_impl(*(kw[k] for k in kw)) is None


def test_fake_tensor_mode_runs_the_fake():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        kw = _operands("cpu", n=4096)
        flat_adamw_(**kw)  # a fake CPU tensor: the fake does not ask for memory or a CUDA device
        kw["grad_bf16"] = kw["grad_bf16"].float()
        with pytest.raises(ValueError, match="grad_bf16 must be bfloat16"):
            flat_adamw_(**kw)


@needs_gpu
def test_opcheck_schema_and_faketensor():
    """``mutates_args`` is what the kernel writes, and the fake agrees with the real op on fake inputs."""
    n = 4096
    master, exp_avg, exp_avg_sq, grad = _make_state(n, seed=1)
    args = (
        master, exp_avg, exp_avg_sq, grad, torch.zeros(n, dtype=torch.bfloat16, device="cuda"),
        torch.tensor(3.0, device="cuda"), LR, BETA1, BETA2, EPS, 0.1, torch.tensor(2.0, device="cuda"), None,
    )  # fmt: skip
    torch.library.opcheck(flat_adamw_impl, args, test_utils=("test_schema", "test_faketensor"))
