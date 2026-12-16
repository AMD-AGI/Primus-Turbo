###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``FLUX_FP4_DISPATCH=host_dispatch`` runs ``gemm_fp4`` forward and backward.

The host-dispatch path (``_gemm_fp4_impl_eager`` in ``gemm_fp4_impl_p3``) calls the GEMM dispatcher directly,
which takes a ``BackendChoice``; it used to pass a bare ``BackendType`` and failed with
``AttributeError: 'BackendType' object has no attribute 'auto_tune'``. The flag is read at import, so the
GEMM runs in a child process with the flag set. The child also runs the registered custom-op path
(``_gemm_fp4_impl_custom_op``) on the same inputs and requires bit-identical outputs and gradients.
"""

import os
import subprocess
import sys
import textwrap

import pytest

from tests.pytorch.ops.determinism_helper import require_gfx950, require_mxfp4

# gemm_fp4_impl_p3 imports the FlyDSL kernel at module level, so the module needs flydsl even though this test
# reaches the hipBLASLt backend.
pytest.importorskip("flydsl")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_CHILD = textwrap.dedent(
    """
    import sys
    import torch
    import primus_turbo.pytorch.ops
    ops_gemm_fp4 = sys.modules["primus_turbo.pytorch.ops.gemm_fp4"]
    from primus_turbo.pytorch.core.low_precision import (
        Float4QuantConfig, Format, ScaleDtype, ScalingGranularity,
    )
    from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl_p3 as P3

    assert hasattr(P3, "_gemm_fp4_impl_custom_op"), "host dispatch is off"
    host_dispatch_impl = P3.gemm_fp4_impl
    assert host_dispatch_impl is not P3._gemm_fp4_impl_custom_op
    assert ops_gemm_fp4.gemm_fp4_impl is host_dispatch_impl, "gemm_fp4 does not use the P3 impl"

    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return host_dispatch_impl(*args, **kwargs)

    config = Float4QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        format=Format.E2M1_X2,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        use_preshuffle=sys.argv[1] == "1",
    )

    def run(impl):
        ops_gemm_fp4.gemm_fp4_impl = impl
        torch.manual_seed(0)
        a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = ops_gemm_fp4.gemm_fp4(a, b, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=config)
        out.backward(torch.randn_like(out))
        torch.cuda.synchronize()
        return out.detach(), a.grad, b.grad

    host = run(counting)
    assert len(calls) >= 3, f"gemm_fp4 did not go through P3 host dispatch for fwd+dgrad+wgrad: {len(calls)}"
    ref = run(P3._gemm_fp4_impl_custom_op)
    for name, h, r in zip(("out", "a.grad", "b.grad"), host, ref):
        assert h is not None and torch.isfinite(h.float()).all(), name
        assert torch.equal(h, r), f"{name}: host dispatch differs from the custom-op path"
    print("OK")
    """
)


# use_preshuffle=True routes to the AITER backend; its P3 ``execute`` does not yet accept the dispatcher's
# extra kwargs (a separate fix), so only the raw-input layout is covered here.
@pytest.mark.parametrize("use_preshuffle", [False])
def test_gemm_fp4_host_dispatch_fwd_bwd(use_preshuffle):
    require_mxfp4()
    require_gfx950("MXFP4 GEMM")
    # A forced backend or autotune would change which backend runs, so strip them with the FLUX_* flags.
    stripped = ("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_") and k not in stripped}
    env.update(FLUX_FP4_PASSES="dgrad,wgrad", FLUX_FP4_DISPATCH="host_dispatch")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_REPO_ROOT, env.get("PYTHONPATH")) if p)
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, "1" if use_preshuffle else "0"],
        env=env,
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stdout + result.stderr
