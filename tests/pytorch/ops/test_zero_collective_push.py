###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* pushes between real ranks, without a GEMM: ZeroPusher.push (data + flags into the
peers' banks), the counter-gated push and notify + pull (the receiver's engines copy from the
sender's bank once its flag is up). Every epoch first poisons this rank's bank, and every byte that
lands is checked against what its source sent.

    torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_collective_push.py [--iters 6]
    pytest tests/pytorch/ops/test_zero_collective_push.py      (2 ranks and every GPU count the node has)
"""

import argparse
import os
import subprocess
import sys
import time

import pytest
import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250

# On gfx1250 (MI455X) too.
pytestmark = pytest.mark.gfx1250

POISON = 0xA5


def _data(epoch, src, dst, nbytes):
    """The bytes rank src sends rank dst in an epoch."""
    gen = torch.Generator(device="cuda").manual_seed(epoch * 1009 + src * 31 + dst)
    return torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="cuda", generator=gen)


def _bank(ws, epoch, nbytes):
    """This rank's bank ``epoch & 1`` as bytes."""
    off = (epoch & 1) * ws.bank_bytes
    return ws.banks()[off : off + nbytes]


def _wait_flags(flags, want, what, timeout=30.0):
    start = time.monotonic()
    while not bool((flags >= want).all()):
        if time.monotonic() - start > timeout:
            raise TimeoutError(f"{what}: flags {flags.tolist()} not at {want} after {timeout}s")
        time.sleep(0.001)


def _check(got, want, what):
    if not torch.equal(got, want):
        bad = (got != want).nonzero()
        raise AssertionError(f"{what}: {bad.numel()} bytes differ, first at {bad[0].item()}")


def run(iters):
    from primus_turbo.pytorch.kernels.zero import workspace as zc
    from primus_turbo.pytorch.kernels.zero.pusher import get_zero_pusher

    rank, R = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    chunks, chunk = 4, (3 << 20) + 4096  # pieces just under 3 MiB, odd sizes: one COPY each on gfx950
    per_src = chunks * chunk
    pusher = get_zero_pusher(group, R * per_src)
    ws = pusher.ws
    peers = pusher.peers
    region = zc.AG_FLAG_REGION

    # push: piece c of peer j from src[j] to the peer's bank at rank * per_src
    for _ in range(iters):
        epoch = pusher.begin()
        bank = _bank(ws, epoch, R * per_src)
        bank.fill_(POISON)
        torch.cuda.synchronize()
        dist.barrier()
        src = torch.stack([_data(epoch, rank, p, per_src) for p in peers]) if peers else None
        pusher.push(
            0, 0, chunk, chunks, rank * per_src, region, srcs=[src[j].data_ptr() for j in range(len(peers))]
        )
        pusher.join()
        for p in peers:
            flags = ws.flags(rank, region)[p * zc.MAX_CHUNKS : p * zc.MAX_CHUNKS + chunks]
            _wait_flags(flags, epoch, f"push epoch {epoch} from rank {p}")
            _check(
                bank[p * per_src : (p + 1) * per_src],
                _data(epoch, p, rank, per_src),
                f"push epoch {epoch} from rank {p}",
            )
        torch.cuda.synchronize()
        dist.barrier()
    print(f"rank {rank}: push ok ({iters} epochs, {len(peers)} peers, {chunks} x {chunk} B)", flush=True)

    # counter-gated push: no piece moves before the counters reach the target
    add = 3
    for _ in range(iters):
        epoch = pusher.begin()
        bank = _bank(ws, epoch, R * per_src)
        bank.fill_(POISON)
        torch.cuda.synchronize()
        dist.barrier()
        src = torch.stack([_data(epoch, rank, p, per_src) for p in peers]) if peers else None
        pusher.push(
            0,
            0,
            chunk,
            chunks,
            rank * per_src,
            region,
            counter_add=add,
            srcs=[src[j].data_ptr() for j in range(len(peers))],
        )
        counters = pusher.counters(chunks)
        torch.cuda.synchronize()
        time.sleep(0.05)
        dist.barrier()
        for p in peers:  # nothing may have landed while every sender's counters stand still
            flags = ws.flags(rank, region)[p * zc.MAX_CHUNKS : p * zc.MAX_CHUNKS + chunks]
            assert bool((flags < epoch).all()), (
                f"gated push epoch {epoch}: rank {p} sent before its counters moved"
            )
        dist.barrier()
        counters += add  # a kernel on the stream, as the GEMM's tiles would
        pusher.join()
        for p in peers:
            flags = ws.flags(rank, region)[p * zc.MAX_CHUNKS : p * zc.MAX_CHUNKS + chunks]
            _wait_flags(flags, epoch, f"gated push epoch {epoch} from rank {p}")
            _check(
                bank[p * per_src : (p + 1) * per_src],
                _data(epoch, p, rank, per_src),
                f"gated push epoch {epoch} from rank {p}",
            )
        torch.cuda.synchronize()
        dist.barrier()
    print(f"rank {rank}: counter-gated push ok", flush=True)

    # notify + pull: stage in the own bank, raise the peers' flags, the receivers pull with POLL >=
    region = zc.GEMM_A2A_FLAG_REGION
    for _ in range(iters):
        epoch = pusher.begin()
        bank = _bank(ws, epoch, R * per_src)
        for j, p in enumerate(peers):  # the piece for peer p at slot j of this rank's bank
            bank[j * per_src : (j + 1) * per_src].copy_(_data(epoch, rank, p, per_src))
        out = torch.full((R, per_src), POISON, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        dist.barrier()
        pusher.notify(chunks, region, defer=True)
        srcs = [pusher.bank_addr(p, epoch) + peers_of(p, R).index(rank) * per_src for p in peers]
        pusher.pull(chunk, chunks, srcs, [out[p].data_ptr() for p in peers], region)
        pusher.join()
        torch.cuda.synchronize()
        for p in peers:
            _check(out[p], _data(epoch, p, rank, per_src), f"pull epoch {epoch} from rank {p}")
        dist.barrier()
    print(f"rank {rank}: notify + pull ok", flush=True)


def peers_of(rank, R):
    return [(rank + i) % R for i in range(1, R)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=6)
    args = p.parse_args()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    try:
        run(args.iters)
        dist.barrier()
        if dist.get_rank() == 0:
            print("all cases passed", flush=True)
    finally:
        dist.destroy_process_group()


def _torchrun(nproc):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", __file__]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
    }
    return subprocess.run(cmd, cwd=root, env=env, timeout=600).returncode


@pytest.mark.skipif(
    not (torch.cuda.is_available() and (is_gfx1250() or is_gfx950())),
    reason="the Zero* pushes need a gfx1250 or gfx950 GPU",
)
@pytest.mark.parametrize("nproc", [2, 3, 4, 8])
def test_zero_collective_push(nproc):
    if torch.cuda.device_count() < nproc:
        pytest.skip(f"needs {nproc} GPUs")
    assert _torchrun(nproc) == 0


if __name__ == "__main__":
    main()
