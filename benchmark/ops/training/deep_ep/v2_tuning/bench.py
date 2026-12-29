###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Time one uncached BF16 forward call on a single node."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
from build import EXPERIMENTS
from dispatcher import Dispatcher, V2Config

E, H, K = 256, 7168, 8


def gather_object(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def gather(t):
    values = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(values, t)
    return torch.cat(values)


def sync():
    torch.cuda.synchronize()
    dist.barrier()


def generate(tokens, seed):
    generator = torch.Generator(device="cuda").manual_seed(1234 + seed)
    scores = torch.randn(tokens, E, device="cuda", generator=generator).sigmoid()
    groups = scores.view(tokens, 8, -1).topk(2, dim=-1).values.sum(dim=-1)
    keep = torch.zeros_like(groups).scatter_(1, groups.topk(4, dim=-1, sorted=False).indices, 1)
    mask = keep.unsqueeze(-1).expand(tokens, 8, E // 8).reshape(tokens, E)
    p, idx = scores.masked_fill(~mask.bool(), -torch.inf).topk(K, dim=-1)
    p = p / p.sum(1, keepdim=True) * 2.5
    dense = torch.zeros_like(scores).scatter_(1, idx, p)
    x = torch.randn(
        tokens, H, device="cuda", dtype=torch.bfloat16, generator=generator.manual_seed(4321 + seed)
    )
    return x, idx, p, dense


def dispatch(op, sample):
    x, idx, _, dense = sample
    return op.token_dispatch(x, dense, indices=idx)


def weight(result):
    rows, _, weights = result
    return rows * weights[:, None].to(rows.dtype)


def check(op, sample):
    """Compare the multiset of (expert, source token), full rows and FP32 weights."""
    x, idx, w, _ = sample
    rows, counts, p = dispatch(op, sample)
    xa, ia, wa = map(gather, (x, idx, w))

    def key(a):
        return a[:, :4].contiguous().view(torch.int64).flatten()

    keys, order = key(xa).sort()
    pos = torch.searchsorted(keys, key(rows))
    ids = order[pos.clamp_max(len(keys) - 1)]
    ne = E // dist.get_world_size()
    first = dist.get_rank() * ne
    local = ia - first
    tok, j = ((local >= 0) & (local < ne)).nonzero(as_tuple=True)
    ref, ix = (local[tok, j] * len(keys) + tok).sort()
    es = torch.repeat_interleave(torch.arange(ne, device="cuda"), counts.cuda().long())
    actual, k = (es * len(keys) + ids).sort()
    ok = (
        not bool((keys[1:] == keys[:-1]).any())
        and torch.equal(actual, ref)
        and torch.equal(rows, xa[ids])
        and torch.equal(p.flatten()[k], wa[tok, j][ix])
    )
    out = op.token_combine((rows.float() * (p.float() * (1 + (es + first).float() / E))[:, None]).bfloat16())
    want = x.float() * (w * (1 + idx.float() / E)).sum(1, keepdim=True)
    err = float((out.float() - want).norm() / want.norm().clamp_min(1e-8))
    results = gather_object((ok, err, len(rows)))
    if not all(good and e < 0.01 for good, e, _ in results):
        raise RuntimeError(f"Incorrect dispatch or combine {results}")
    return results


def config(tag):
    if tag in ("auto", "auto_joint"):
        return None, None
    if tag in EXPERIMENTS:
        engine = "tdm" if EXPERIMENTS[tag].get("PEER_TDM") else "sdma"
        return V2Config(True, engine, True, "tdm", 64, "tile4", tag), None
    if tag in ("Dr", "Dh", "Dd", "Dy", "Dg", "Dp"):
        return V2Config(True, "sdma", True, "sdma" if tag == "Dp" else "tdm"), "s" + tag[1]
    if len(tag) < 2 or tag[0] not in "ABCD" or tag[1] not in "ABCDijklmn":
        raise ValueError(f"Unknown case {tag!r}")
    a, b = tag[:2]
    tuning = "normal"
    if b.islower():
        tuning = ("tile1", "tile4", "routed")["ijklmn".index(b) % 3]
        b = "D" if b in "lmn" else "C"
    return V2Config(
        a in "CD",
        "sdma" if a in "BD" else "tdm",
        b in "CD",
        "sdma" if b in "BD" else "tdm",
        int(tag[2:] or 64),
        tuning,
    ), None


class Timer:
    def __init__(self, args):
        self.args = args
        self.side = torch.cuda.Stream()
        self.main = torch.cuda.current_stream()
        self.flush = torch.empty(512 << 20, device="cuda", dtype=torch.uint8)
        stride = 1000 if args.experts == "weight" else 991
        self.data = [
            generate(args.tokens, args.seed + stride * i + dist.get_rank()) for i in range(args.sets)
        ]

        self.expert = weight
        self.references = None
        if args.experts != "weight":
            from expert_mlp import ExpertMLP

            self.expert = ExpertMLP(args.experts, args.weight_seed, E, H)
            self.references = [self.expert.reference(s, gather) for s in self.data]

        def matrix(m, n):
            return torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

        self.matrices = [
            (matrix(args.tokens, 4096), matrix(4096, 4096), matrix(args.tokens, 4096)) for _ in range(8)
        ]
        self.gemm(0)

    def gemm(self, i):
        for j in range(4):
            a, b, c = self.matrices[(i + j) % 8]
            torch.mm(a, b, out=c)

    def check_experts(self, op, index):
        y = op.token_combine(self.expert(dispatch(op, self.data[index])))
        ref = self.references[index]
        diff = y.float() - ref
        norm = diff.norm() / ref.norm().clamp_min(1e-10)
        peak = (diff.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-10)).max()
        errors = gather_object((float(norm), float(peak)))
        if not all(0 <= e < 0.01 and 0 <= p < 0.01 for e, p in errors):
            raise RuntimeError(f"Expert output failed validation: {errors}")
        return errors

    def measure(self, op, mode):
        # Bracket setup and teardown outside the isolated intervals. For joint
        # timing both streams start at the same event and join before stop.
        args = self.args
        medians = []
        for r in range(args.rounds):
            events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.iters + 3)]
            for triplet in events:
                for event in triplet:
                    event.record()
            values = []
            for i, (start, end, stop) in enumerate(events):
                sample = self.data[(r * args.iters + i - 3) % len(self.data)]
                if mode == "combine":
                    y = weight(dispatch(op, sample))
                elif mode == "raw_dispatch":
                    x, idx, w, _ = sample
                    ii = idx.int()
                elif mode == "raw_combine":
                    packed = op.pack(weight(dispatch(op, sample)))
                self.flush.zero_()
                sync()
                start.record()
                if mode in ("gemm", "joint"):
                    self.side.wait_event(start)
                    with torch.cuda.stream(self.side):
                        self.gemm(i)
                        end.record()
                if mode == "dispatch":
                    rows = dispatch(op, sample)
                elif mode == "combine":
                    op.token_combine(y)
                elif mode == "raw_dispatch":
                    raw = op.raw(x, w, ii)
                elif mode == "raw_combine":
                    op.send(packed)
                elif mode in ("pair", "joint"):
                    op.token_combine(self.expert(dispatch(op, sample)))
                if mode in ("gemm", "joint"):
                    self.main.wait_event(end)
                stop.record()
                if mode == "dispatch":
                    op.token_combine(weight(rows))
                if mode == "raw_dispatch":
                    op.token_combine(weight(op.expand(raw)))
                torch.cuda.synchronize()
                if i >= 3:
                    values.append(start.elapsed_time(stop) * 1000)
            medians.append(statistics.median(map(max, zip(*gather_object(values)))))
        return medians


@torch.no_grad()
def run(args, gate=None):
    rank = dist.get_rank()
    world = dist.get_world_size()
    tags = args.cases.split(",")
    if world not in (2, 4) or not 1 <= args.tokens <= 8192 or min(args.iters, args.rounds, args.sets) < 1:
        raise ValueError("Expected EP2 or EP4, up to 8192 tokens and positive sample counts")
    if not torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx1250"):
        raise RuntimeError("This experiment requires MI455X")
    if (
        len(
            set(
                gather_object(
                    (
                        args.tokens,
                        args.cases,
                        args.seed,
                        args.sets,
                        args.iters,
                        args.rounds,
                        args.check_only,
                        args.experts,
                        args.weight_seed,
                    )
                )
            )
        )
        != 1
    ):
        raise ValueError("Benchmark arguments differ between ranks")
    if any(tag.startswith("M") for tag in tags):
        from mori_adapter import Mori, connect

        comm = connect()
    timer = Timer(args)
    sync()
    report = dict(world=world, args=vars(args), measurements=[], checks=[], settings={}, expert_checks=[])
    for rep, seq in enumerate([tags, tags[::-1]]):
        for tag in ["-"] + seq:
            modes = ["dispatch", "combine", "pair", "joint"]
            if tag == "-":
                op = None
                modes = ["gemm"]
            elif tag.startswith("M"):
                op = Mori(comm, args.tokens, tag[1:])
                report["settings"][tag] = op.geom
                modes += ["raw_dispatch", "raw_combine"]
            else:
                cfg, variant = config(tag)
                op = Dispatcher(
                    dist.group.WORLD, args.tokens, H, cfg, concurrent=tag == "auto_joint", variant=variant
                )
                if tag == "auto":
                    modes = ["dispatch", "combine", "pair"]
                if tag == "auto_joint":
                    modes = ["joint"]
                report["settings"][tag] = [vars(op.cfg), op.module.__name__ if op.module else None]
            if isinstance(op, Dispatcher) and op.cfg.dispatch_fused:
                # Only one rank supplies a duplicate, twice on consecutive votes.
                # The next legal route must still use the first data generation.
                x, idx, _, dense = timer.data[0]
                for trial in range(2):
                    bad = idx.clone()
                    if rank == trial:
                        bad[-1, -1] = bad[-1, 0]
                    try:
                        op.token_dispatch(x, dense, indices=bad)
                    except ValueError as exc:
                        if "repeated expert" not in str(exc):
                            raise
                    else:
                        raise RuntimeError("Validation accepted a duplicate")
            if op is not None:
                if timer.references is not None:
                    modes = [mode for mode in modes if mode in ("pair", "joint")]
                for index, sample in enumerate(timer.data):
                    report["checks"].append((tag, rep, check(op, sample)))
                    if timer.references is not None:
                        report["expert_checks"].append((tag, rep, timer.check_experts(op, index)))
            sync()
            if not args.check_only:
                for attempt in range(3):
                    before = gate((tag, rep, attempt, "start")) if gate else None
                    rows = {mode: timer.measure(op, mode) for mode in modes}
                    sync()
                    if not gate or gate((tag, rep, attempt, "end")) == before:
                        break
                else:
                    raise RuntimeError("Unstable timing environment")
                report["measurements"].append(dict(rep=rep, tag=tag, us=rows))
                if rank == 0:
                    print(rep, tag, {k: round(statistics.mean(v), 2) for k, v in rows.items()}, flush=True)
            if op is not None:
                report["checks"].append((tag, rep, check(op, timer.data[0])))
                if timer.references is not None:
                    report["expert_checks"].append((tag, rep, timer.check_experts(op, 0)))
                sync()
            if tag.startswith("M"):
                op.op.close()
            elif op is not None:
                op.close()
            del op
            sync()
    if rank == 0:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        print("PASS", args.output, flush=True)
    sync()


def main(gate=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experts",
        choices=("weight", "separate", "fused"),
        default="weight",
        help="Row weighting only, or a bias-free SwiGLU MLP with separate or fused weighting",
    )
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--cases", default="AA,Dj,auto,auto_joint")
    parser.add_argument("--weight-seed", type=int, default=91018)
    parser.add_argument("--seed", type=int, default=28193)
    parser.add_argument("--sets", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", default="timings.json")
    args = parser.parse_args()
    import os

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        if args.experts == "weight":
            run(args, gate)
        else:
            from expert_mlp import isolated_compile

            with isolated_compile():
                run(args, gate)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
