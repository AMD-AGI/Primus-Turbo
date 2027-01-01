###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The ring merge (``update_out_and_lse`` of ``usp/attention_ring.py``) gives the same bits on every call, the first
call in a process included, and the same bits in every process.

The merge used to be a ``torch.jit.script`` function. TorchScript runs the first calls of each input signature unfused
and the later calls fused, and the two round differently, so the first ring merge in a process differed from the later
ones, and a restarted run differed from one that never stopped. Each check starts fresh Python processes, because the
property is about the first call of a process.
"""

import json
import subprocess
import sys

import pytest
import torch

from tests.pytorch.test_utils import child_process_env

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# Runs in a child process: the ring's own merge sequence (the first block starts the running state, the next ones are
# merged in), repeated ``REPEATS`` times over the same blocks. Prints the sha256 of every running state, as JSON:
# {config: [[step digest, ...] per repeat]}. The blocks come from a CPU generator, so the processes get the same bits.
_CHILD = r"""
import hashlib, itertools, json, sys
import torch
from primus_turbo.pytorch.ops.attention.usp.attention_ring import update_out_and_lse

REPEATS, BLOCKS = 3, 4
dev = torch.device("cuda")

def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]

def block(b, s, h, d, dtype, layout, gen):
    # the attention kernel's output in [b, s, h, d] with the qkv format in its strides, and its lse as [b, h, s]
    shape = {"bshd": (b, s, h, d), "sbhd": (s, b, h, d), "bhsd": (b, h, s, d)}[layout]
    x = torch.randn(shape, generator=gen).to(dtype)
    x = {"bshd": x, "sbhd": x.transpose(0, 1), "bhsd": x.transpose(1, 2)}[layout]
    return x.to(dev), (torch.randn(b, h, s, generator=gen) * 2 + 3).to(dev)

result = {}
shapes = [(1, 2048, 5, 128), (2, 517, 8, 64)]
for (b, s, h, d), dtype, layout in itertools.product(shapes, (torch.bfloat16, torch.float16, torch.float32), ("bshd", "sbhd", "bhsd")):
    gen = torch.Generator().manual_seed(1234)
    blocks = [block(b, s, h, d, dtype, layout, gen) for _ in range(BLOCKS)]
    runs = []
    for _ in range(REPEATS):
        out = lse = None
        steps = []
        for bo, bl in blocks:
            out, lse = update_out_and_lse(out, lse, bo, bl)
            torch.cuda.synchronize()
            steps.append(digest(out) + "/" + digest(lse))
        runs.append(steps)
    result[f"{(b, s, h, d)} {dtype} {layout}"] = runs
json.dump(result, sys.stdout)
"""


def _fresh_process():
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        env=child_process_env(),
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout[proc.stdout.index("{") :])


def test_the_first_merge_of_a_process_equals_the_later_ones():
    """Within one process, repeat 1 (the first merges of the process) equals repeats 2 and 3, for every merge step."""
    result = _fresh_process()
    bad = [
        f"{config}: repeat {i + 1}, steps {[k for k in range(len(runs[0])) if runs[0][k] != runs[i][k]]}"
        for config, runs in result.items()
        for i in range(1, len(runs))
        if runs[0] != runs[i]
    ]
    assert not bad, "a later call differs from the first call of the process:\n" + "\n".join(bad)


def test_a_restarted_process_gives_the_bits_of_one_that_never_stopped():
    """The first merges of a fresh process equal the same merges made late in another process, and the fresh
    processes agree with each other: the merge adds no difference between a restarted run and one that did not stop."""
    first, second = _fresh_process(), _fresh_process()
    late = {config: runs[-1] for config, runs in first.items()}
    bad = [config for config in first if second[config][0] != late[config] or second[config] != first[config]]
    assert not bad, f"a restarted process differs from the one that did not stop, for: {bad}"
