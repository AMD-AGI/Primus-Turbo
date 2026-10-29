###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx950 FlyDSL flash-attention kernels request FP32 denormal flush; check it reaches the code object.

The request is a function attribute, and two spellings of it compile without a word yet do nothing:
a ``"denormal-fp-math-f32"`` string in ``llvm.passthrough`` reaches the LLVM IR but no longer sets
the mode, and a ``denormal_fpenv`` attribute under a key without the ``llvm.`` prefix is dropped by
``convert-gpu-to-rocdl``. Only the kernel descriptor tells, so these tests read
``.amdhsa_float_denorm_mode_32`` from FlyDSL's ISA dump (0 = flush in and out, 3 = keep). They
compile for gfx950 with FlyDSL's compile-only mode and launch nothing, so no GPU is needed.
"""

import re

import pytest
import torch

S, B, H = 1024, 1, 16


@pytest.fixture
def isa_dump(monkeypatch, tmp_path):
    """Compile-only for gfx950, with the IR/ISA dump in ``tmp_path``; returns a reader of the
    dumped kernels' FP32 denormal modes."""
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    def modes():
        out = {}
        for isa in sorted(tmp_path.glob("*/*final_isa.s")):
            found = re.findall(r"\.amdhsa_float_denorm_mode_32\s+(\d+)", isa.read_text())
            assert found, f"no descriptor in {isa}"
            out[isa.parent.name] = {int(m) for m in found}
        assert out, "FlyDSL wrote no ISA dump"
        return out

    return modes


@pytest.mark.parametrize("daz", [True, False])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_fwd_denorm_mode(isa_dump, head_dim, daz):
    from primus_turbo.flydsl.attention.flash_attn_fwd_stock import (
        build_flash_attn_dualwave_swp_module,
    )

    # The build the op layer uses for a dense SBHD causal forward (``_fwd_module``).
    launch = build_flash_attn_dualwave_swp_module(
        num_heads=H,
        head_dim=head_dim,
        causal=True,
        num_kv_heads=H,
        emit_lse=True,
        sbhd=True,
        daz=daz,
        waves_per_eu=2,
        dualwave_swp_enable_stagger=False,
        block_m=64 if head_dim == 64 else 128,
    )
    q = torch.empty((S, B, H, head_dim), dtype=torch.bfloat16)
    launch.compile(q, q, q, torch.empty_like(q), B, S)
    assert set().union(*isa_dump().values()) == ({0} if daz else {3})


@pytest.mark.parametrize("head_dim", [64, 128])
def test_bwd_dkdv_denorm_mode(isa_dump, head_dim):
    import flydsl.expr as fx

    from primus_turbo.flydsl.attention.flash_attn_bwd_stock import (
        build_flash_attn_bwd_dkdv_module,
    )

    launch = build_flash_attn_bwd_dkdv_module(num_heads=H, head_dim=head_dim, causal=True, batch_size=B)
    t = torch.empty((B, S, H, head_dim), dtype=torch.bfloat16)
    f = torch.empty((B * H * S,), dtype=torch.float32)
    cu = torch.empty((B + 1,), dtype=torch.int32)
    launch.compile(t, t, t, t, f, f, t, t, cu, cu, f, B, S, S, B * S, fx.Stream(None))
    assert set().union(*isa_dump().values()) == {0}
