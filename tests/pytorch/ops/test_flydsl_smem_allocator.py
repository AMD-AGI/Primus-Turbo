###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FlyDSL attention kernels that place their LDS by hand (``SmemAllocator`` / ``SmemPtr``).

FlyDSL 0.6 removed ``flydsl.utils.smem_allocator``. Five attention modules imported it at module level and
``import primus_turbo.pytorch`` loads them, so under FlyDSL 0.6 the package could not be imported at all. They now
take the same allocator from ``primus_turbo.flydsl.utils.smem_allocator``.

* ``test_smem_allocator_kernels_build`` (compile only, no GPU): a sparse-MLA kernel and a flash-attention kernel that
  use the allocator build for gfx950 under the installed flydsl.
* ``test_smem_allocator_matches_flydsl`` (compile only; skipped on a flydsl without ``flydsl.utils.smem_allocator``):
  built with FlyDSL's own allocator instead, both kernels give the same ISA.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

from tests.pytorch.test_utils import child_process_env

pytest.importorskip("flydsl")

_BUILD = textwrap.dedent(
    """
    import sys

    import torch
    from flydsl.expr.typing import Stream

    kernel, allocator = sys.argv[1], sys.argv[2]
    if kernel == "sparse_mla_bwd_delta":
        import primus_turbo.flydsl.attention.sparse_mla_bwd as mod
    else:
        import primus_turbo.flydsl.attention.flash_attn_bwd_flux as mod
    if allocator == "flydsl":
        from flydsl.utils import smem_allocator

        mod.SmemAllocator, mod.SmemPtr = smem_allocator.SmemAllocator, smem_allocator.SmemPtr
    if kernel == "sparse_mla_bwd_delta":
        rows = 4096
        o = torch.empty(rows, mod.D, dtype=torch.bfloat16)
        delta = torch.empty(rows, dtype=torch.float32)
        mod.build_delta().compile(o, torch.empty_like(o), delta, rows, Stream(None))
    else:
        B, Sq, Hq = 2, 4096, 64
        lse, out = torch.empty(B, Sq, Hq, dtype=torch.float32), torch.empty(B, Hq, Sq, dtype=torch.float32)
        mod.build_flash_attn_bwd_lset_module(B, Sq, Hq, 1.0).compile(lse, out, Stream(None))
    """
)

KERNELS = ["sparse_mla_bwd_delta", "flash_attn_bwd_lset"]


def _isa(tmp_path, kernel, allocator):
    """The final ISA of ``kernel`` built for gfx950 with ``allocator``'s SmemAllocator, in a child process."""
    tmp_path.mkdir()
    env = child_process_env()
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_COMPILE_COMPILE_ONLY="1",
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_DUMP_IR="1",
        FLYDSL_DUMP_DIR=str(tmp_path),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    subprocess.run([sys.executable, "-c", _BUILD, kernel, allocator], env=env, check=True, cwd=tmp_path)
    found = sorted(
        os.path.join(d, f) for d, _, fs in os.walk(tmp_path) for f in fs if f.endswith("_final_isa.s")
    )
    assert len(found) == 1, found
    with open(found[0]) as f:
        return f.read()


@pytest.mark.parametrize("kernel", KERNELS)
def test_smem_allocator_kernels_build(tmp_path, kernel):
    assert ".amdhsa_kernel" in _isa(tmp_path / "isa", kernel, "primus_turbo")


@pytest.mark.parametrize("kernel", KERNELS)
def test_smem_allocator_matches_flydsl(tmp_path, kernel):
    if importlib.util.find_spec("flydsl.utils.smem_allocator") is None:
        pytest.skip("the installed flydsl has no flydsl.utils.smem_allocator (removed in FlyDSL 0.6)")
    ours = _isa(tmp_path / "primus_turbo", kernel, "primus_turbo")
    assert ours == _isa(tmp_path / "flydsl", kernel, "flydsl")
