###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""primus_zero.runtime: on a GPU the extension is built for, primus_zero._C loads and reports that
architecture (an extension that fails to load fails here, while every other Zero test would skip);
primus_zero imports without Primus-Turbo; SymmetricMemory maps every rank's buffer and signal pad.

    pytest zero/tests/runtime/test_zero_runtime.py
    torchrun --nproc_per_node 4 zero/tests/runtime/test_zero_runtime.py
"""

import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from primus_zero.runtime import SymmetricMemory, device_arch, is_gfx950, is_gfx1250

_ZERO_GPU = torch.cuda.is_available() and (is_gfx1250() or is_gfx950())


def _env():
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
    }


@pytest.mark.skipif(not _ZERO_GPU, reason="primus_zero._C is built for gfx1250 or gfx950")
def test_extension_loads():
    import primus_zero._C as ext

    assert ext.collective.arch() == device_arch()
    assert ext.ep.Engine.arch() == device_arch()


_NO_TURBO = """
import sys

class NoTurbo:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "primus_turbo":
            raise ImportError(f"primus_zero imported {name}")

sys.meta_path.insert(0, NoTurbo())
import primus_zero.runtime, primus_zero.ep, primus_zero.collective, primus_zero.gemm, primus_zero.collective_gemm
"""


def test_imports_without_turbo():
    result = subprocess.run([sys.executable, "-c", _NO_TURBO], env=_env(), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not _ZERO_GPU, reason="primus_zero._C is built for gfx1250 or gfx950")
def test_extension_imports_first():
    """``import primus_zero._C`` in a fresh interpreter, before anything has loaded torch."""
    result = subprocess.run(
        [sys.executable, "-c", "import primus_zero._C"], env=_env(), capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def check_symmetric_memory(group, failures, uncached):
    world, rank = group.size(), group.rank()
    tag = f"SymmetricMemory uncached={uncached}"
    n = 1 << 16
    sm = SymmetricMemory(group, n * 4, 8 * world, uncached_signal_pad=uncached, uncached_buffer=uncached)
    if len(sm.buffer_ptrs) != world or len(sm.signal_pad_ptrs) != world or len(set(sm.buffer_ptrs)) != world:
        failures.append(f"{tag}: pointers {sm.buffer_ptrs} / {sm.signal_pad_ptrs}")
    own = sm.get_buffer(rank, (n,), torch.int32)
    if not bool((own == 0).all()):
        failures.append(f"{tag}: buffer not zeroed")
    own.copy_(torch.arange(n, dtype=torch.int32, device=own.device) + rank * n)
    _signal_pad(sm, rank, world)[:world] = rank + 1
    if uncached:
        # this rank's slot in every peer's pad: a store the owner sees only past its L2
        for peer in range(world):
            _signal_pad(sm, peer, world)[world + rank] = rank + 1
    torch.cuda.synchronize()
    dist.barrier(group=group)
    for peer in range(world):
        got = sm.get_buffer(peer, (n,), torch.int32)
        want = torch.arange(n, dtype=torch.int32, device=got.device) + peer * n
        if not torch.equal(got, want):
            failures.append(f"{tag}: rank {peer}'s buffer read wrong through its mapping")
        if _signal_pad(sm, peer, world)[:world].tolist() != [peer + 1] * world:
            failures.append(f"{tag}: rank {peer}'s signal pad read wrong through its mapping")
    if uncached and _signal_pad(sm, rank, world)[world:].tolist() != list(range(1, world + 1)):
        failures.append(
            f"{tag}: the peers' stores into this rank's signal pad: {_signal_pad(sm, rank, world)}"
        )
    torch.cuda.synchronize()
    dist.barrier(group=group)
    sm.destroy(barrier=True)


def _signal_pad(sm, rank, world):
    from primus_zero.runtime.symm_mem import _tensor_from_device_ptr

    return _tensor_from_device_ptr(sm.signal_pad_ptrs[rank], (2 * world,), torch.int32, sm.device)


def main():
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    group, failures = dist.group.WORLD, []
    # twice each: after destroy(barrier=True) the group allocates again
    for uncached in (False, True, False, True):
        check_symmetric_memory(group, failures, uncached)
    gathered = [None] * group.size()
    dist.all_gather_object(gathered, failures, group=group)
    if group.rank() == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print("\n".join(all_failures) if all_failures else f"symmetric memory: passed (n={group.size()})")
    sys.stdout.flush()
    os._exit(0 if not any(gathered) else 1)


@pytest.mark.skipif(not _ZERO_GPU, reason="needs a gfx1250 or gfx950 GPU")
@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_symmetric_memory(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={world_size}", __file__]
    zero_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert subprocess.run(cmd, cwd=zero_root, env=_env(), timeout=600).returncode == 0


if __name__ == "__main__":
    main()
