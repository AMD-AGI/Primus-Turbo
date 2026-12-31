###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The P3 AITER FP4 GEMM backend accepts the dispatcher's kwargs.

``GEMMFP4KernelDispatcher`` passes ``bias=None`` (and the packed scales, when present) to every backend's
``execute``. The P3 ``GEMMFP4AITERBackend.execute`` took neither, so any dispatch that reached it (all
``use_preshuffle=True`` calls) raised ``TypeError: ... unexpected keyword argument 'bias'``. The P3 variant is
chosen at import by ``FLUX_FP4_PASSES``, so each check runs in a child process with the flag set.

* ``customop``: ``gemm_fp4`` forward and backward with ``use_preshuffle=True`` through the registered custom op
  reaches the AITER backend and returns finite results.
* ``bitwise``: AITER ``execute`` on raw inputs (``preshuffled=False``) equals ``execute`` on inputs shuffled by
  the quantizer (``preshuffled=True``): the same kernel on the same data.
"""

import os
import subprocess
import sys
import textwrap

import pytest

from tests.pytorch.ops.determinism_helper import require_gfx950, require_mxfp4

pytest.importorskip("flydsl")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_CHILD = textwrap.dedent(
    """
    import sys
    import torch
    import primus_turbo.pytorch.ops
    ops_gemm_fp4 = sys.modules["primus_turbo.pytorch.ops.gemm_fp4"]
    from primus_turbo.pytorch.core.low_precision import (
        Float4QuantConfig, Format, ScaleDtype, ScalingGranularity, ScalingRecipe,
    )
    from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl_p3 as P3
    from primus_turbo.pytorch.kernels.quantization.quantization_impl import quantize_mxfp4_impl

    assert ops_gemm_fp4.gemm_fp4_impl is P3.gemm_fp4_impl, "gemm_fp4 does not use the P3 impl"
    mode = sys.argv[1]
    torch.manual_seed(0)

    if mode == "customop":
        calls = []
        real_execute = P3.GEMMFP4AITERBackend.execute

        def counting(*args, **kwargs):
            calls.append(1)
            return real_execute(*args, **kwargs)

        P3.GEMMFP4AITERBackend.execute = staticmethod(counting)
        config = Float4QuantConfig(
            granularity=ScalingGranularity.MX_BLOCKWISE,
            format=Format.E2M1_X2,
            block_size=32,
            scale_dtype=ScaleDtype.E8M0,
            use_preshuffle=True,
        )
        a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = ops_gemm_fp4.gemm_fp4(a, b, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=config)
        out.backward(torch.randn_like(out))
        torch.cuda.synchronize()
        assert len(calls) >= 1, "the AITER backend was not reached"
        for name, t in (("out", out), ("a.grad", a.grad), ("b.grad", b.grad)):
            assert t is not None and torch.isfinite(t.float()).all(), name
    else:
        a = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)

        def quant(x, shuffle_scale, shuffle_out):
            recipe = ScalingRecipe(
                use_2d_block=False, use_sr=False, use_rht=False,
                shuffle_scale=shuffle_scale, shuffle_out=shuffle_out,
            )
            return quantize_mxfp4_impl(x, torch.float4_e2m1fn_x2, 1, 32, scaling_recipe=recipe)

        def run(a_q, a_s, b_q, b_s, preshuffled):
            return P3.GEMMFP4AITERBackend.execute(
                a_q, a_s, False, b_q, b_s, True, torch.bfloat16, False,
                ScalingGranularity.MX_BLOCKWISE, preshuffled=preshuffled, bias=None,
            )

        raw = run(*quant(a, False, False), *quant(b, False, False), False)
        a_q, a_s = quant(a, True, False)
        b_q, b_s = quant(b, True, True)
        shuffled = run(a_q, a_s, b_q, b_s, True)
        torch.cuda.synchronize()
        assert torch.isfinite(raw.float()).all()
        assert torch.equal(raw, shuffled), "raw inputs and preshuffled inputs give different bits"
    print("OK")
    """
)


@pytest.mark.parametrize("mode", ["customop", "bitwise"])
def test_gemm_fp4_p3_aiter_execute(mode):
    require_mxfp4()
    require_gfx950("AITER MXFP4 GEMM")
    # A forced backend or autotune would change which backend runs, so strip them with the FLUX_* flags.
    stripped = ("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_") and k not in stripped}
    env.update(FLUX_FP4_PASSES="dgrad,wgrad")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_REPO_ROOT, env.get("PYTHONPATH")) if p)
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, mode],
        env=env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stdout + result.stderr
