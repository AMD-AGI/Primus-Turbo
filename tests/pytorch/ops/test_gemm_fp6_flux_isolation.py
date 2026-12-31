###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``FLUX_*`` settings do not reach the MXFP6 GEMM code (CPU, no device).

``primus_turbo.common.flux`` makes some modules (``flydsl.utils.gemm_helper``, ...) resolve to a Flux fork at import
time when ``FLUX_*`` variables are set. The native MXFP6 FlyDSL kernel imports the stock helper by name, so its
epilogue and loaders are the same with or without them. The variables are read once at import, so each case runs in
a fresh interpreter.
"""

import os
import subprocess
import sys

import pytest

pytest.importorskip("flydsl")

_FLUX_ENV = {
    "FLUX_FP4_PASSES": "full",
    "FLUX_FP8_FUSE_BIAS_EPILOGUE": "1",
    "FLUX_FP4_DISPATCH": "fusion",
}

_CODE = """
import primus_turbo.common.flux as flux
import primus_turbo.flydsl.gemm.gemm_mxfp6_native_kernel as native
import primus_turbo.flydsl.utils.gemm_helper_stock as stock

assert flux.fp8_bias_enabled() == (sys.argv[1] == "flux"), "the Flux selection is not in the state this case wants"
for name in ("G2SLoader", "StoreCPerTensor", "xcd_remap_pid", "make_row_band_resource"):
    obj = getattr(native, name)
    assert obj is getattr(stock, name), f"{name} is not the stock helper's"
print("ok")
"""


@pytest.mark.parametrize("state", ["off", "flux"])
def test_native_mxfp6_kernel_uses_the_stock_helper(state):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_")}
    if state == "flux":
        env.update(_FLUX_ENV)
    env.setdefault("HIP_VISIBLE_DEVICES", "")
    out = subprocess.run(
        [sys.executable, "-c", "import sys\n" + _CODE, state], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0 and "ok" in out.stdout, out.stdout + out.stderr


_CODE_HYBRID = """
import primus_turbo.common.flux as flux
import primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl as impl
import primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock as fp4_stock
import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as k_stock
import primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_kernel as hybrid
import primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel as ts
import primus_turbo.flydsl.utils.gemm_helper_stock as h_stock

want = sys.argv[1] == "flux"
assert flux.p3_enabled() == want and flux.fp8_bias_enabled() == want, "the Flux selection is not in the state this case wants"
# The MXFP4 backward direction: the stock dispatcher, its FLYDSL backend, and the stock launch replay.
assert impl.GEMMFP4KernelDispatcher is fp4_stock.GEMMFP4KernelDispatcher
assert impl.GEMMFP4FlyDSLBackend is fp4_stock.GEMMFP4FlyDSLBackend
assert impl.gemm_mxfp4_prepacked_out is k_stock.gemm_mxfp4_prepacked_out
assert impl.mxfp4_packed_scale_tile is k_stock.mxfp4_packed_scale_tile
# The hybrid kernels' MXFP4 / helper imports.
assert hybrid.preshuffle_mxfp4_scales_for_tile is k_stock.preshuffle_mxfp4_scales_for_tile
assert hybrid.address_kernel is h_stock.address_kernel and ts.address_kernel is h_stock.address_kernel
assert ts.grouped_xcd_pid is k_stock.grouped_xcd_pid
print("ok")
"""


@pytest.mark.parametrize("state", ["off", "flux"])
def test_hybrid_and_fp4_backward_paths_use_the_stock_modules(state):
    """With the Flux settings that select the P3 MXFP4 backend and the Flux helper forks, the MXFP4 backward
    direction and the hybrid kernels still run the stock modules, as without them."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_")}
    if state == "flux":
        env.update(_FLUX_ENV)
    env.setdefault("HIP_VISIBLE_DEVICES", "")
    out = subprocess.run(
        [sys.executable, "-c", "import sys\n" + _CODE_HYBRID, state], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0 and "ok" in out.stdout, out.stdout + out.stderr


_CODE_FP4_GEMM = """
import torch
import primus_turbo.common.flux as flux
import primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock as k_stock
import primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl as impl
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import quantize_mxfp6_row

assert flux.p3_enabled(), "the Flux selection is not in the state this case wants"
if not is_gfx950():
    print("skip")
    raise SystemExit(0)


def x(rows, cols, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(rows, cols, device="cuda", generator=g) * 2).to(torch.bfloat16)


m, n, k = 1024, 768, 3072
ap, a_s = quantize_mxfp6_row(x(m, k, 1), "fp4_a")
bp, b_s = quantize_mxfp6_row(x(n, k, 2), "fp4_b")
ref = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
k_stock.gemm_mxfp4_flydsl_kernel(
    ap.view(m, k // 2), a_s.view(torch.int32), bp.view(n, k // 2), b_s.view(torch.int32),
    out=ref, scales_prepacked=True, k=k, allow_narrow_n_tile=False,
)
out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
impl.gemm_fp6_out_impl(ap, a_s, bp, b_s, out, m, n, k, ScalingGranularity.MX_BLOCKWISE.value, layout="fp4")
torch.cuda.synchronize()
assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), "not the stock kernel's bits"
print("ok")
"""


def test_fp4_backward_gemm_runs_with_the_p3_backend_selected(monkeypatch):
    """With the Flux settings that select the P3 MXFP4 kernel, the MXFP4 backward GEMM (``layout="fp4"``) still
    runs the stock kernel, the only one that takes prepacked scales, ``k`` and ``allow_narrow_n_tile``."""
    for key in [k for k in os.environ if k.startswith("FLUX_")]:
        monkeypatch.delenv(key)
    for key, value in _FLUX_ENV.items():
        monkeypatch.setenv(key, value)
    out = subprocess.run(
        [sys.executable, "-c", _CODE_FP4_GEMM], env=os.environ.copy(), capture_output=True, text=True
    )
    if "skip" in out.stdout:
        pytest.skip("needs gfx950")
    assert out.returncode == 0 and "ok" in out.stdout, out.stdout + out.stderr
