###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of ep_dispatch_combine/generic/deepep_intranode_v1_flydsl on 2 and 4 GPUs of one node.

    pytest --import-mode=importlib primus_turbo/kernels/ep_dispatch_combine/generic/deepep_intranode_v1_flydsl

The reference shares no code with the kernels: the layout from whole-tensor torch ops, the tokens moved with
torch.distributed all_to_all_single (RCCL) and summed in fp32. Each test starts one process per rank (this file
run as a script) on the first 2 or 4 visible GPUs; a group size with fewer GPUs is skipped. Needs gfx942 or
gfx950 and FlyDSL; FlyDSL compiles a kernel at the first call of a shape, into FLYDSL_RUNTIME_CACHE_DIR (set it
where the default is not writable).
"""

import os
import socket
import subprocess
import sys

KERNEL = "ep_dispatch_combine/generic/deepep_intranode_v1_flydsl"
TIMEOUT = 2400  # seconds per group (a first call compiles): a hung protocol fails the test instead of the run

if __name__ != "__main__":
    import pytest

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs GPUs", allow_module_level=True)
    ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if ARCH not in ("gfx942", "gfx950"):
        pytest.skip(f"validated on gfx942 and gfx950, not {ARCH}", allow_module_level=True)

    def _free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _run_group(world, scenario):
        if torch.cuda.device_count() < world:
            pytest.skip(f"needs {world} GPUs, {torch.cuda.device_count()} visible")
        port = _free_port()
        procs = []
        for rank in range(world):
            env = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(world), MASTER_PORT=str(port))
            cmd = [sys.executable, os.path.abspath(__file__), scenario]
            procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        outputs, failed = [], False
        for rank, p in enumerate(procs):
            try:
                out, _ = p.communicate(timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                for q in procs:
                    q.kill()
                out, failed = f"rank {rank}: timed out after {TIMEOUT} s", True
            failed |= p.returncode != 0
            outputs.append(f"--- rank {rank} (exit {p.returncode})\n{out[-6000:]}")
        assert not failed, "\n".join(outputs)
        print(outputs[0])

    SCENARIOS = ["round_trip", "precisions", "streams", "edges", "refusals"]

    @pytest.mark.parametrize("world", [2, 4])
    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_group(world, scenario):
        _run_group(world, scenario)


# ---- the worker: one rank -----------------------------------------------------------------------

if __name__ == "__main__":
    import torch
    import torch.distributed as dist

    RANK, WORLD = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(RANK)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}",
        rank=RANK,
        world_size=WORLD,
        device_id=torch.device("cuda", RANK),
    )
    GROUP = dist.group.WORLD

    from primus_turbo import kernels

    CONTEXT = kernels.entry(KERNEL, "context")
    DISPATCH = kernels.entry(KERNEL, "dispatch")
    COMBINE = kernels.entry(KERNEL, "combine")
    runtime = sys.modules[DISPATCH.__module__]
    config_module = sys.modules[DISPATCH.__module__.rsplit(".", 1)[0] + ".config"]
    Config = config_module.Config

    def log(*args):
        if RANK == 0:
            print(*args, flush=True)

    # -- the reference ------------------------------------------------------------------------

    def ref_layout(topk_idx, num_experts):
        idx = topk_idx.long()
        per_rank = num_experts // WORLD
        rank_of = torch.where(idx >= 0, idx // per_rank, torch.full_like(idx, -1))
        is_token_in_rank = (rank_of.unsqueeze(-1) == torch.arange(WORLD, device="cuda")).any(dim=1)
        experts = torch.arange(num_experts, device="cuda")
        num_tokens_per_expert = (idx.unsqueeze(-1) == experts).sum(dim=(0, 1)).int()
        return is_token_in_rank.sum(dim=0).int(), is_token_in_rank, num_tokens_per_expert

    def all_to_all(rows, send_counts, recv_counts):
        """rows grouped by destination rank -> rows grouped by source rank."""
        out = torch.empty((sum(recv_counts), *rows.shape[1:]), dtype=rows.dtype, device="cuda")
        if rows.dtype in (torch.float8_e4m3fn, torch.bool):
            dist.all_to_all_single(out.view(torch.uint8), rows.view(torch.uint8), recv_counts, send_counts)
        else:
            dist.all_to_all_single(out, rows, recv_counts, send_counts)
        return out

    def ref_dispatch(x, topk_idx, topk_weights, is_token_in_rank, num_experts, scales=None):
        """What this rank receives, by source rank then token, and the counts for the way back."""
        send_counts = is_token_in_rank.sum(dim=0).tolist()
        counts = torch.tensor(send_counts, dtype=torch.int64, device="cuda")
        gathered = [torch.empty_like(counts) for _ in range(WORLD)]
        dist.all_gather(gathered, counts)
        recv_counts = [int(g[RANK]) for g in gathered]
        order = [torch.nonzero(is_token_in_rank[:, d]).flatten() for d in range(WORLD)]
        src_idx = torch.cat(order).int()
        out = {"x": all_to_all(x[torch.cat(order)].contiguous(), send_counts, recv_counts)}
        out["src_idx"] = all_to_all(src_idx, send_counts, recv_counts)
        if scales is not None:
            out["scales"] = all_to_all(scales[torch.cat(order)].contiguous(), send_counts, recv_counts)
        if topk_idx is not None:
            per_rank = num_experts // WORLD
            rows = []
            for d in range(WORLD):
                idx = topk_idx[order[d]]
                local = (idx >= d * per_rank) & (idx < (d + 1) * per_rank)
                rows.append(torch.where(local, idx - d * per_rank, torch.full_like(idx, -1)))
            out["topk_idx"] = all_to_all(torch.cat(rows), send_counts, recv_counts)
            weights = [
                torch.where(r >= 0, topk_weights[order[d]], torch.zeros_like(topk_weights[order[d]]))
                for d, r in enumerate(rows)
            ]
            out["topk_weights"] = all_to_all(torch.cat(weights), send_counts, recv_counts)
        return out, send_counts, recv_counts, order

    def ref_combine(y, send_counts, recv_counts, order, num_tokens, extra=None):
        """y [received rows, ...] back to the source ranks, summed per token in fp32."""
        back = all_to_all(y.contiguous(), recv_counts, send_counts).float()
        out = torch.zeros((num_tokens, *y.shape[1:]), dtype=torch.float32, device="cuda")
        out.index_add_(0, torch.cat(order), back)
        return out if extra is None else out + extra

    def routing(num_tokens, num_topk, num_experts, kind, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        scores = torch.rand((num_tokens, num_experts), device="cuda", generator=g)
        if kind == "skip0":  # no token goes to rank 0
            scores[:, : num_experts // WORLD] = -1
        idx = torch.topk(scores, num_topk, dim=-1, sorted=False)[1]
        if kind == "masked":
            idx = idx.masked_fill(torch.rand(idx.shape, device="cuda", generator=g) < 0.2, -1)
        return idx.contiguous()

    def check_round_trip(
        ctx,
        num_tokens,
        hidden,
        num_topk,
        num_experts,
        kind="random",
        dtype=torch.bfloat16,
        with_topk=True,
        cached=False,
        worst=False,
        alignment=1,
        bias=None,
        config=None,
        async_finish=False,
        previous=False,
        on_comm=False,
        seed=0,
    ):
        what = (
            f"T={num_tokens} H={hidden} K={num_topk} E={num_experts} {kind} {dtype} topk={with_topk} "
            f"cached={cached} worst={worst} align={alignment} bias={bias} async={async_finish} prev={previous} "
            f"comm={on_comm}"
        )
        g = torch.Generator(device="cuda").manual_seed(seed * 100 + RANK)
        topk_idx = routing(num_tokens, num_topk, num_experts, kind, seed * 100 + RANK)
        topk_weights = torch.rand((num_tokens, num_topk), device="cuda", generator=g)
        base = torch.randn((num_tokens, hidden), device="cuda", generator=g)
        scales = None
        if dtype == torch.float8_e4m3fn:
            x = base.to(torch.float8_e4m3fn)
            scales = torch.rand((num_tokens, hidden // 128), device="cuda", generator=g) + 0.5
            payload = (x, scales)
        else:
            x = base.to(dtype)
            payload = x
        per_rank, in_rank, per_expert = ref_layout(topk_idx, num_experts)
        ref, send_counts, recv_counts, order = ref_dispatch(
            x, topk_idx if with_topk else None, topk_weights, in_rank, num_experts, scales
        )
        kwargs = dict(
            num_tokens_per_rank=per_rank,
            is_token_in_rank=in_rank,
            num_tokens_per_expert=per_expert,
            expert_alignment=alignment,
            config=config,
            async_finish=async_finish,
            allocate_on_comm_stream=on_comm,
        )
        if with_topk:
            kwargs.update(topk_idx=topk_idx, topk_weights=topk_weights)
        if worst:
            kwargs.update(num_worst_tokens=num_tokens * WORLD)
        if previous:
            kwargs.update(previous_event=runtime.capture())
        recv, recv_topk_idx, recv_topk_weights, per_expert_list, handle, event = DISPATCH(ctx, payload, **kwargs)
        if async_finish:
            assert event is not None, what
            event.current_stream_wait()
        else:
            assert event is None, what
        recv_x, recv_scales = recv if isinstance(recv, tuple) else (recv, None)
        n = sum(recv_counts)
        rows = n if not worst else num_tokens * WORLD
        assert recv_x.shape == (rows, hidden) and recv_x.dtype == x.dtype, what
        assert torch.equal(recv_x[:n].view(torch.uint8), ref["x"].view(torch.uint8)), what
        assert torch.equal(handle[3][:n], ref["src_idx"]), what
        if scales is not None:
            assert torch.equal(recv_scales[:n], ref["scales"]), what
        if with_topk:
            assert torch.equal(recv_topk_idx[:n], ref["topk_idx"]), what
            assert torch.equal(recv_topk_weights[:n], ref["topk_weights"]), what
            if worst:
                assert per_expert_list == [], what
                assert bool((recv_topk_idx[n:] == -1).all()), what
            else:
                local = ref["topk_idx"]
                want = [int((local == e).sum()) for e in range(num_experts // WORLD)]
                want = [(c + alignment - 1) // alignment * alignment for c in want]
                assert per_expert_list == want, what
        if worst:
            return  # the worst-case rows of the combine are those of a dispatch with the exact count
        if cached:
            kwargs_cached = dict(handle=handle, config=config, async_finish=async_finish)
            if previous:
                kwargs_cached.update(previous_event=runtime.capture())
            again, *_rest, event = DISPATCH(ctx, payload, **kwargs_cached)
            if async_finish:
                event.current_stream_wait()
            again_x = again[0] if isinstance(again, tuple) else again
            assert torch.equal(again_x.view(torch.uint8), recv_x.view(torch.uint8)), what
            if scales is not None:
                assert torch.equal(again[1], recv_scales), what
        # combine: every rank sends back its own function of the rows it received
        if dtype == torch.float8_e4m3fn:
            y = (recv_x.float() * recv_scales.repeat_interleave(128, dim=1)).to(torch.bfloat16)
        else:
            y = recv_x
        y = (y.float() * (RANK + 1)).to(y.dtype)
        extra, bias_arg = None, None
        if bias == "one":
            b0 = torch.randn((num_tokens, hidden), device="cuda", generator=g).to(y.dtype)
            extra, bias_arg = b0.float(), b0
        elif bias == "two":
            b0 = torch.randn((num_tokens, hidden), device="cuda", generator=g).to(y.dtype)
            b1 = torch.randn((num_tokens, hidden), device="cuda", generator=g).to(y.dtype)
            extra, bias_arg = b0.float() + b1.float(), (b0, b1)
        ckw = dict(config=config, async_finish=async_finish, bias=bias_arg)
        if with_topk:
            ckw.update(topk_weights=recv_topk_weights)
        if previous:
            ckw.update(previous_event=runtime.capture())
        combined, combined_weights, event = COMBINE(ctx, y, handle, **ckw)
        if async_finish:
            event.current_stream_wait()
        want = ref_combine(y, send_counts, recv_counts, order, num_tokens, extra)
        assert combined.shape == (num_tokens, hidden) and combined.dtype == y.dtype, what
        tol = 1e-5 if y.dtype == torch.float32 else 2e-2
        torch.testing.assert_close(combined.float(), want, rtol=tol, atol=tol, msg=what)
        if with_topk:
            want_w = ref_combine(recv_topk_weights, send_counts, recv_counts, order, num_tokens)
            torch.testing.assert_close(combined_weights, want_w, rtol=1e-6, atol=1e-6, msg=what)
        log("ok", what)

    def expect_refusal(fn, what):
        try:
            fn()
        except ValueError as e:
            log("refused", what, "->", str(e)[:120])
            return
        raise AssertionError(f"not refused: {what}")

    # -- scenarios ------------------------------------------------------------------------------

    def round_trip(ctx):
        E = 32 * WORLD
        for T, H, K, kind in [
            (4096, 7168, 8, "random"),
            (4096, 4096, 8, "masked"),
            (1, 7168, 8, "random"),
            (3, 2056, 6, "masked"),
            (777, 2048, 1, "random"),
            (8192, 7168, 8, "random"),
        ]:
            check_round_trip(ctx, T, H, K, E, kind=kind, seed=T + H + K)
        check_round_trip(ctx, 2048, 7168, 8, 128 * WORLD, seed=5)  # the most local experts claimed
        check_round_trip(ctx, 2048, 7168, 8, 8 * WORLD, seed=6)
        check_round_trip(ctx, 2048, 256, 4, 4 * WORLD, seed=7)  # the smallest hidden claimed
        check_round_trip(ctx, 1024, 2048, 1, WORLD, seed=4)  # one expert per rank
        check_round_trip(ctx, 2048, 4096, 8, 64, with_topk=False, cached=True, seed=8)
        check_round_trip(ctx, 2048, 4096, 8, 64, worst=True, seed=9)
        check_round_trip(ctx, 2048, 4096, 8, 64, alignment=4, seed=10)
        check_round_trip(ctx, 2048, 4096, 8, 64, bias="one", seed=11)
        check_round_trip(ctx, 2048, 4096, 8, 64, bias="two", seed=12)

    def precisions(ctx):
        E = 64
        for T, H in [(4096, 7168), (129, 2048)]:
            check_round_trip(ctx, T, H, 8, E, dtype=torch.float8_e4m3fn, seed=T)
            check_round_trip(ctx, T, H, 8, E, dtype=torch.float8_e4m3fn, with_topk=False, cached=True, seed=T + 1)
            check_round_trip(ctx, T, H, 8, E, dtype=torch.float8_e4m3fn, worst=True, seed=T + 2)
        check_round_trip(ctx, 2048, 4096, 8, E, dtype=torch.float32, seed=21)
        check_round_trip(ctx, 1000, 1028, 4, E, dtype=torch.float32, kind="masked", seed=22)

    def streams(ctx):
        E = 64
        for async_finish, previous, on_comm in [
            (True, False, False),
            (True, True, False),
            (True, True, True),
            (False, True, False),
        ]:
            check_round_trip(
                ctx, 4096, 7168, 8, E, async_finish=async_finish, previous=previous, on_comm=on_comm, seed=31
            )
        check_round_trip(ctx, 4096, 7168, 8, E, async_finish=True, previous=True, cached=True, with_topk=False)
        # the kernels on the caller's stream: a context with force_current_stream
        other = CONTEXT(GROUP, ctx.num_nvl_bytes, force_current_stream=True)
        try:
            check_round_trip(other, 4096, 7168, 8, E, seed=32)
            check_round_trip(other, 4096, 7168, 8, E, async_finish=True, seed=33)
            side = torch.cuda.Stream()
            with torch.cuda.stream(side):
                check_round_trip(other, 1024, 2048, 8, E, seed=34)
        finally:
            other.destroy()
        # a given comm stream
        stream = torch.cuda.Stream()
        third = CONTEXT(GROUP, ctx.num_nvl_bytes, comm_stream=stream)
        try:
            check_round_trip(third, 1024, 2048, 8, E, async_finish=True, seed=35)
        finally:
            third.destroy()

    def edges(ctx):
        E = 64
        check_round_trip(ctx, 512, 4096, 4, E, kind="skip0", seed=41)  # rank 0 receives nothing
        check_round_trip(ctx, 512, 4096, 4, E, kind="skip0", with_topk=False, cached=True, seed=42)
        # every configuration the defaults of main use, and a small ring at the bound of the combine
        check_round_trip(ctx, 4096, 7168, 8, E, config=Config(24, 8, 256), seed=43)
        check_round_trip(ctx, 4096, 7168, 8, E, config=Config(64, 6, 256), seed=44)
        check_round_trip(ctx, 4096, 7168, 8, E, config=Config(2, 4, 32), seed=45)
        # a context made, used and destroyed again; a destroyed one refuses
        for i in range(2):
            c = CONTEXT(GROUP, ctx.num_nvl_bytes)
            check_round_trip(c, 256, 2048, 8, E, seed=46 + i)
            c.destroy()
        expect_refusal(lambda: check_round_trip(c, 256, 2048, 8, E), "a destroyed context")

    def refusals(ctx):
        E = 64
        x = torch.randn((128, 4096), device="cuda").to(torch.bfloat16)
        topk_idx = routing(128, 8, E, "random", 50)
        per_rank, in_rank, per_expert = ref_layout(topk_idx, E)
        w = torch.rand((128, 8), device="cuda")
        lay = dict(num_tokens_per_rank=per_rank, is_token_in_rank=in_rank, num_tokens_per_expert=per_expert)
        expect_refusal(lambda: DISPATCH(ctx, x[:, :4092], **lay), "a row of no multiple of 16 bytes")
        expect_refusal(lambda: DISPATCH(ctx, x[:, ::2], **lay), "strided x")
        expect_refusal(lambda: DISPATCH(ctx, x.half(), **lay), "fp16 x")
        expect_refusal(lambda: DISPATCH(ctx, x, topk_idx=topk_idx.int(), topk_weights=w, **lay), "int32 topk_idx")
        big = torch.zeros((128, 9), dtype=torch.int64, device="cuda")
        expect_refusal(lambda: DISPATCH(ctx, x, topk_idx=big, topk_weights=torch.rand((128, 9), device="cuda"), **lay), "topk 9")
        expect_refusal(lambda: DISPATCH(ctx, x, config=Config(19, 6, 256), **lay), "odd num_sms")
        expect_refusal(lambda: DISPATCH(ctx, x.to(torch.float8_e4m3fn), **lay), "fp8 without scales")
        many = torch.zeros(129 * WORLD, dtype=torch.int32, device="cuda")
        expect_refusal(
            lambda: DISPATCH(ctx, x, num_tokens_per_rank=per_rank, is_token_in_rank=in_rank, num_tokens_per_expert=many),
            "129 experts per rank",
        )
        expect_refusal(lambda: DISPATCH(ctx, x, num_worst_tokens=256, **lay), "num_worst_tokens without top-k")
        recv, _, _, _, handle, _ = DISPATCH(ctx, x, **lay)
        expect_refusal(lambda: COMBINE(ctx, recv.half(), handle), "fp16 combine")
        expect_refusal(lambda: COMBINE(ctx, recv, handle, config=Config(20, 6, 18)), "a combine ring that can deadlock")
        expect_refusal(lambda: CONTEXT(GROUP, 1000), "num_nvl_bytes no multiple of 128")
        small = CONTEXT(GROUP, 1 << 20)
        try:
            expect_refusal(lambda: DISPATCH(small, x, **lay), "a buffer too small for the dispatch")
        finally:
            small.destroy()
        torch.cuda.synchronize()

    scenario = sys.argv[1]
    ctx = CONTEXT(GROUP, int(1e9) // 128 * 128)
    try:
        {
            "round_trip": round_trip,
            "precisions": precisions,
            "streams": streams,
            "edges": edges,
            "refusals": refusals,
        }[scenario](ctx)
        torch.cuda.synchronize()
    finally:
        ctx.destroy()
        dist.destroy_process_group()
    log(f"{scenario}: passed on {WORLD} ranks")
