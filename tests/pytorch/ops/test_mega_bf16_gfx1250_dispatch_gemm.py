###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx1250 fused Mega dispatch + L1 GEMM on one GPU (EP1), against torch.

EP1 still runs the whole protocol -- prologue tables, comm workgroups pushing into the
symmetric dispatch buffer, the per-expert flag epoch, GEMM workgroups waiting on it and
gathering A through TDM -- only every peer is this rank. Each case runs several calls with
fresh tokens and routing, so a GEMM that read the previous call's buffer or flag would fail.
"""

import os
import re
import socket
import subprocess
import sys
import textwrap

import pytest
import torch
import torch.distributed as dist

import primus_turbo.pytorch  # noqa: F401
from primus_turbo.pytorch.core.utils import is_gfx1250

pytestmark = pytest.mark.skipif(not is_gfx1250(), reason="gfx1250 kernel")

_CALLS = 4


@pytest.fixture(scope="module")
def ep1_group():
    owned = not dist.is_initialized()
    if owned:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(port)
        dev = torch.device("cuda", torch.cuda.current_device())
        dist.init_process_group("nccl", rank=0, world_size=1, device_id=dev)
    yield dist.group.WORLD
    if owned:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "num_tokens, hidden, inter, num_experts, num_topk, num_empty",
    [
        (1024, 7168, 2048, 32, 8, 0),  # DeepSeek-V3 GateUp, EP1 slice of the expert set
        (333, 7168, 2048, 32, 8, 5),  # ragged token count, five experts receive nothing
        (2048, 2048, 1408, 16, 4, 0),  # N = 2816 = 11 tiles, a different hidden
        (1, 7168, 2048, 32, 8, 0),  # one token: every live tile is mostly padding
        # GPT-OSS: 5760-byte rows end mid 256-byte line (64-wide k-tiles), so a row's edge shares a line
        # with its neighbour's; a stale read of that line shows from the 2nd call on
        (1024, 2880, 2880, 32, 4, 0),
    ],
)
def test_dispatch_gemm_nt_ep1(ep1_group, num_tokens, hidden, inter, num_experts, num_topk, num_empty):
    from primus_turbo.flydsl.mega.gfx1250.bf16.dispatch_gemm_kernel import (
        dispatch_gemm_nt_gfx1250,
    )
    from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (
        run_dispatch_prologue,
    )

    torch.manual_seed(num_tokens + num_empty)
    w1 = (torch.randn(num_experts, 2 * inter, hidden, device="cuda") / hidden**0.5).to(torch.bfloat16)
    for _ in range(_CALLS):
        x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
        scores = torch.randn(num_tokens, num_experts, device="cuda")
        scores[:, num_experts - num_empty :] = float("-inf")
        topk_w, topk_idx = scores.softmax(-1).topk(num_topk, dim=-1)
        handle, _ = run_dispatch_prologue(x, w1, ep1_group, topk_idx, topk_w)
        out = dispatch_gemm_nt_gfx1250(x, w1, handle)

        prefix = handle.num_tokens_per_expert_prefix.tolist()
        counts = handle.num_tokens_per_expert.tolist()
        assert counts == torch.bincount(topk_idx.flatten(), minlength=num_experts).tolist()
        token = handle.pool_row_to_recv_token.long()
        for e in range(num_experts):
            rows = slice(prefix[e], prefix[e] + counts[e])
            ref = x.float()[token[rows]] @ w1[e].float().T
            torch.testing.assert_close(out[rows].float(), ref, rtol=1.6e-2, atol=1e-2, msg=f"expert {e}")


def test_combine_buffer_capacity_is_checked():
    """The combine buffer's 32-bit offsets bound the tokens per rank (host-only: the check where the heap is sized,
    for the bf16 and the MXFP8 Mega): DeepSeek-V3's top-8 and hidden 7168 take 37,376 tokens, not one more."""
    from primus_turbo.flydsl.mega.gfx1250.symm_buffer import check_combine_capacity

    check_combine_capacity(37376, 8, 7168)
    check_combine_capacity(65536, 8, 2048)
    for tokens in (37377, 65536):
        with pytest.raises(ValueError, match="at most 37376 tokens per rank at top-8, hidden 7168"):
            check_combine_capacity(tokens, 8, 7168)


def test_dispatch_only_ep1(ep1_group):
    """The dispatch-only launch (the comm role without the GEMM role) lands every token at its receive row."""
    from primus_turbo.flydsl.mega.gfx1250.bf16.dispatch_gemm_kernel import (
        dispatch_only_gfx1250,
    )
    from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (
        run_dispatch_prologue,
    )

    num_tokens, hidden, num_experts, num_topk = 333, 2048, 16, 4
    torch.manual_seed(num_tokens)
    w1 = torch.empty(num_experts, 512, hidden, device="cuda", dtype=torch.bfloat16)  # only its shape is read
    for _ in range(2):
        x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
        topk_w, topk_idx = (
            torch.randn(num_tokens, num_experts, device="cuda").softmax(-1).topk(num_topk, dim=-1)
        )
        handle, _ = run_dispatch_prologue(x, w1, ep1_group, topk_idx, topk_w)
        received = dispatch_only_gfx1250(x, handle)  # at EP1 token t's receive row is t
        assert torch.equal(received[:num_tokens].view(torch.int16), x.view(torch.int16))


@pytest.mark.parametrize(
    "num_tokens, num_experts, num_topk, num_empty",
    [(333, 8, 4, 2), (8192, 32, 8, 0)],
)
def test_dispatch_prologue_pool_order_ep1(ep1_group, num_tokens, num_experts, num_topk, num_empty):
    """Each part of an expert's pool segment (the rows the combine folds a token's routes into, then the others)
    lists its tokens in increasing order, and so does each send list: the tables depend on the routing alone, not
    on the grid the prologue was tuned to or on the order its workgroups ran in, so the wgrads, which contract over
    the pool rows, are the same in every run."""
    from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (
        run_dispatch_prologue,
    )

    torch.manual_seed(num_tokens + num_empty)
    x = torch.randn(num_tokens, 1024, device="cuda", dtype=torch.bfloat16)
    w1 = torch.empty(num_experts, 512, 1024, device="cuda", dtype=torch.bfloat16)  # only its shape is read
    scores = torch.randn(num_tokens, num_experts, device="cuda")
    scores[:, num_experts - num_empty :] = float("-inf")
    topk_w, topk_idx = scores.softmax(-1).topk(num_topk, dim=-1)
    tables = []
    for _ in range(2):
        handle, weights = run_dispatch_prologue(x, w1, ep1_group, topk_idx, topk_w)
        start = handle.combine_recv_start_row.tolist()
        fold = handle.combine_recv_fold_count.tolist()
        counts = handle.num_tokens_per_expert.tolist()
        token = handle.pool_row_to_recv_token.tolist()
        for e in range(num_experts):
            for lo, hi in ((start[e], start[e] + fold[e]), (start[e] + fold[e], start[e] + counts[e])):
                assert token[lo:hi] == sorted(set(token[lo:hi])), (
                    f"expert {e}: pool rows {lo}..{hi} out of order"
                )
        send_offset = handle.expert_send_offset.tolist()
        send_count = handle.expert_send_count.tolist()
        sent = handle.dispatched_token_idx.tolist()
        for e in range(num_experts):
            part = sent[send_offset[e] : send_offset[e] + send_count[e]]
            assert part == sorted(set(part)), f"expert {e}: send list out of order"
        num_sent = sum(send_count)
        tables.append(
            [handle.pool_row_to_recv_token, handle.pool_row_to_route, handle.recv_token_to_pool_rows, weights]
            + [handle.dispatched_token_idx[:num_sent]]
        )
    for a, b, what in zip(
        *tables,
        (
            "pool_row_to_recv_token",
            "pool_row_to_route",
            "recv_token_to_pool_rows",
            "dispatch weights",
            "dispatched_token_idx",
        ),
    ):
        assert torch.equal(a, b), f"{what} differs between two calls"


# the plain schedule first, then issue_first alone, then every option on (lds_cosched needs issue_first)
_SCHEDULES = [
    dict(issue_first=0, lds_cosched=0, wmma_b2b=0),
    dict(issue_first=1, lds_cosched=0, wmma_b2b=0),
    dict(issue_first=1, lds_cosched=1, wmma_b2b=1),
]


@pytest.mark.parametrize("b_nn", [False, True], ids=["nt", "nn"])
def test_dispatch_gemm_scheduling_is_bit_identical(ep1_group, b_nn):
    """``issue_first``, ``lds_cosched`` and ``wmma_b2b`` reorder each k-tile's loads and matrix ops, not any
    output's k-step sequence: every schedule gives the bits of the plain one, for the forward L1 (NT) and
    the backward's dispatch of dy against w2 (``b_nn``)."""
    from primus_turbo.flydsl.mega.gfx1250.bf16.dispatch_gemm_kernel import (
        dispatch_gemm_nt_gfx1250,
    )
    from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (
        run_dispatch_prologue,
    )

    num_tokens, hidden, inter, num_experts, num_topk = 1024, 7168, 2048, 32, 8
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    topk_w, topk_idx = torch.randn(num_tokens, num_experts, device="cuda").softmax(-1).topk(num_topk, dim=-1)
    w1 = (torch.randn(num_experts, 2 * inter, hidden, device="cuda") / hidden**0.5).to(torch.bfloat16)
    handle, _ = run_dispatch_prologue(x, w1, ep1_group, topk_idx, topk_w)
    w = w1
    if b_nn:
        w = (torch.randn(num_experts, hidden, inter, device="cuda") / hidden**0.5).to(torch.bfloat16)
    # the padding rows of each expert's pool block are undefined
    prefix = handle.num_tokens_per_expert_prefix.tolist()
    counts = handle.num_tokens_per_expert.tolist()
    rows = torch.cat([torch.arange(p, p + c, device="cuda") for p, c in zip(prefix, counts)])
    outs = [dispatch_gemm_nt_gfx1250(x, w, handle, b_nn=b_nn, **opts)[rows] for opts in _SCHEDULES]
    for opts, out in zip(_SCHEDULES[1:], outs[1:]):
        assert torch.equal(out, outs[0]), f"{opts} changed the result"


def test_dispatch_gemm_gathered_rows_over_many_calls_ep1(ep1_group):
    """DeepSeek-V3 L1 at 8192 tokens, 16 calls with fresh tokens and routing: every pool row against fp32. The
    gathered-A hazard (design note, gfx1250 section) shows in some runs only; the ISA test below checks the code."""
    from primus_turbo.flydsl.mega.gfx1250.bf16.dispatch_gemm_kernel import (
        dispatch_gemm_nt_gfx1250,
    )
    from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import (
        run_dispatch_prologue,
    )

    num_tokens, hidden, inter, num_experts, num_topk = 8192, 7168, 2048, 32, 8
    torch.manual_seed(0)
    w1 = (torch.randn(num_experts, 2 * inter, hidden, device="cuda") / hidden**0.5).to(torch.bfloat16)
    for call in range(16):
        x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
        topk_w, topk_idx = (
            torch.randn(num_tokens, num_experts, device="cuda").softmax(-1).topk(num_topk, dim=-1)
        )
        handle, _ = run_dispatch_prologue(x, w1, ep1_group, topk_idx, topk_w)
        out = dispatch_gemm_nt_gfx1250(x, w1, handle)
        prefix = handle.num_tokens_per_expert_prefix.tolist()
        counts = handle.num_tokens_per_expert.tolist()
        token = handle.pool_row_to_recv_token.long()
        xf = x.float()
        for e in range(num_experts):
            rows = slice(prefix[e], prefix[e] + counts[e])
            ref = xf[token[rows]] @ w1[e].float().T
            rel = (out[rows].float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
            bad = (rel > 0.02).nonzero().flatten() + prefix[e]
            assert bad.numel() == 0, (
                f"call {call}, expert {e}: {bad.numel()} wrong rows, from {bad[:8].tolist()}"
            )


_ISA_SCRIPT = textwrap.dedent(
    """
    import os, socket, sys, torch
    import torch.distributed as dist
    from primus_turbo.flydsl.mega.gfx1250.bf16.dispatch_gemm_kernel import dispatch_gemm_nt_gfx1250
    from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import run_dispatch_prologue

    hidden, inter, num_experts, num_topk, b_nn = (int(v) for v in sys.argv[1:6])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(s.getsockname()[1]))
    dist.init_process_group("nccl", rank=0, world_size=1, device_id=torch.device("cuda", 0))
    torch.manual_seed(0)
    x = torch.randn(1024, hidden, device="cuda", dtype=torch.bfloat16)
    topk_w, topk_idx = torch.randn(1024, num_experts, device="cuda").softmax(-1).topk(num_topk, dim=-1)
    w1 = torch.zeros(num_experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16)  # only the code is read
    w2 = torch.zeros(num_experts, hidden, inter, device="cuda", dtype=torch.bfloat16)
    handle, _ = run_dispatch_prologue(x, w1, dist.group.WORLD, topk_idx, topk_w)
    # the L1 forward (NT), or the L2 dgrad's dispatch of dy against w2 (NN)
    dispatch_gemm_nt_gfx1250(x, w2 if b_nn else w1, handle, b_nn=bool(b_nn))
    torch.cuda.synchronize()
    dist.destroy_process_group()
    """
)

_VMEM = re.compile(r"^(global_|buffer_|flat_|scratch_)")
# the counter whose wait at 0 also ends an instruction's operand reads (first match)
_COUNTER = [("global_load_async", "asynccnt"), ("global_store", "storecnt"), ("buffer_store", "storecnt"),
            ("flat_store", "storecnt"), ("scratch_store", "storecnt"), ("global_atomic", "storecnt"),
            ("buffer_atomic", "storecnt"), ("flat_atomic", "storecnt")]  # fmt: skip


def _vgprs(line):
    """The VGPR numbers an instruction names; from v256 on the assembly spells a VGPR by its low 8 bits and
    gives its number in a comment."""
    high = [int(r) for r in re.findall(r"/\*v\[?(\d+)", line)]
    rest = re.sub(r"\S+\s*/\*v[^*]*\*/", "", line)
    plain = [int(r) for r in re.findall(r"(?<![\w$.\[])v\[?(\d+)", rest)]
    return high + plain


def _msb_switches_before_operand_reads(lines):
    """Each s_set_vgpr_msb behind a VMEM instruction with VGPR operands and no wait in between for its operand
    reads (depctr_vm_vsrc(0), xcnt 0, or its counter at 0). A straight scan: a path through a branch is not
    followed."""
    pending, sites = [], []
    for i, line in enumerate(lines):
        op, args = (line.split(None, 1) + [""])[:2]
        if _VMEM.match(op) and _vgprs(args):
            pending.append((i, next((c for p, c in _COUNTER if op.startswith(p)), "loadcnt")))
        elif (op == "s_wait_alu" and "depctr_vm_vsrc(0)" in args) or (
            op == "s_wait_xcnt" and args in ("0", "0x0")
        ):
            pending.clear()
        elif op in ("s_wait_loadcnt", "s_wait_storecnt", "s_wait_asynccnt") and args in ("0", "0x0"):
            pending = [p for p in pending if p[1] != op[7:]]
        elif op == "s_set_vgpr_msb" and pending:
            sites.append(f"{lines[pending[-1][0]]} | {line}")
        elif op == "s_endpgm":
            pending.clear()
    return sites


def _check_no_msb_switch_before_operand_reads(path, b_nn):
    what = f"{'NN' if b_nn else 'NT'} {path}"
    code = path.read_text().split(".amdgpu_metadata")[0]
    lines = [x for x in (ln.split(";")[0].split("//")[0].strip() for ln in code.splitlines()) if x]
    lines = [x for x in lines if not x.startswith(".") and not x.endswith(":")]
    assert any(x.startswith("ds_load_tr16") for x in lines) == bool(b_nn), (
        f"{what}: the other layout's kernel"
    )
    # the scan only means something where the hazard can be: MSB switches (A is gathered by TDM loads, which take
    # their descriptors in SGPRs; the row-index loads and the epilogue's stores still name VGPRs)
    assert any(x.startswith("s_set_vgpr_msb") for x in lines), f"{what}: no s_set_vgpr_msb"
    assert any(x.startswith("tensor_load_to_lds") for x in lines), f"{what}: no TDM load"
    assert not any(x.startswith("global_load_async_to_lds") for x in lines), (
        f"{what}: A gathered by async copies"
    )
    sites = _msb_switches_before_operand_reads(lines)
    assert not sites, f"{what}: {len(sites)} MSB switches before operand reads, first {sites[:2]}"


@pytest.mark.parametrize(
    "hidden, inter, num_experts, num_topk",
    [(7168, 2048, 32, 8), (3584, 3072, 224, 16)],
    ids=["deepseek_v3", "kimi"],
)
def test_dispatch_gemm_isa_waits_for_operand_reads(tmp_path, hidden, inter, num_experts, num_topk):
    """The gathered-A hazard (design note, gfx1250 section) in the compiled dispatch + GEMM kernels, NT and NN, at
    EP1 and 1024 tokens: no s_set_vgpr_msb may follow a VMEM instruction before it has read its operands. Compiles
    each in its own child process with the IR dump on: both are dumped under the same kernel name."""
    for b_nn in (0, 1):
        dump = tmp_path / ("nn" if b_nn else "nt")
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=str(dump), FLYDSL_RUNTIME_ENABLE_CACHE="0")
        args = [str(v) for v in (hidden, inter, num_experts, num_topk, b_nn)]
        r = subprocess.run([sys.executable, "-c", _ISA_SCRIPT, *args], env=env, capture_output=True, text=True,
                           timeout=900)  # fmt: skip
        assert r.returncode == 0, r.stderr[-4000:]
        isa = [p for p in dump.rglob("*final_isa.s") if "dispatch_gemm" in str(p.relative_to(dump))]
        assert len(isa) == 1, f"dispatch_gemm ISA dumped under {dump}: {isa}"
        _check_no_msb_switch_before_operand_reads(isa[0], b_nn)


@pytest.mark.parametrize(
    "tile_n, issue_first, requested, resolved",
    [
        (256, 1, -1, 1),  # the default tile: 24 fragment reads for 32 matrix ops
        (256, 0, -1, 0),  # co-scheduling needs issue_first
        (128, 1, -1, 0),  # 16 reads for 16 matrix ops
        (256, 1, 0, 0),
    ],
)
def test_lds_cosched_auto(tile_n, issue_first, requested, resolved):
    """-1, the default of dispatch_gemm and gemm_combine, turns lds_cosched on where it can run."""
    from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import resolve_lds_cosched

    assert resolve_lds_cosched(requested, issue_first, 256, tile_n, 4, 2) == resolved


@pytest.mark.parametrize("tile_n, issue_first", [(128, 1), (256, 0)])
def test_lds_cosched_rejects_what_it_cannot_schedule(tile_n, issue_first):
    """An explicit lds_cosched=1 the tile cannot take raises, under python -O too."""
    from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import resolve_lds_cosched

    with pytest.raises(ValueError, match="lds_cosched=1"):
        resolve_lds_cosched(1, issue_first, 256, tile_n, 4, 2)
