###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Check: the Flux P3 FP4 GEMM impls accept (and ignore) allow_narrow_n_tile.

Run with: python tests/test_flux_p3_fp4_options.py
Needs FlyDSL and a visible GPU (importing primus_turbo.pytorch initialises the CUDA device); the
calls themselves run on meta tensors and launch no kernel.
"""

import importlib.util
import os
import subprocess
import sys
import unittest


def _gpu_available():
    import torch

    return torch.cuda.is_available()


@unittest.skipUnless(importlib.util.find_spec("flydsl"), "requires FlyDSL")
@unittest.skipUnless(_gpu_available(), "requires a visible GPU (primus_turbo.pytorch init)")
class FluxP3Fp4OptionsTest(unittest.TestCase):
    def test_p3_impls_take_allow_narrow_n_tile(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_")}
        env["FLUX_FP4_PASSES"] = "dgrad,wgrad"
        code = """
import torch
from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl as impl
assert impl._implementation.__name__.endswith('gemm_fp4_impl_p3'), impl._implementation.__name__
dev = 'meta'
m, n, k = 256, 512, 1024
a = torch.empty(m, k // 2, dtype=torch.uint8, device=dev)
b = torch.empty(n, k // 2, dtype=torch.uint8, device=dev)
a_s = torch.empty(m, k // 32, dtype=torch.uint8, device=dev)
b_s = torch.empty(n, k // 32, dtype=torch.uint8, device=dev)
common = dict(trans_a=False, trans_b=True, out_dtype=torch.bfloat16, trans_c=False,
              granularity=2, default_backend=0, allow_narrow_n_tile=False)
out = impl.gemm_fp4_impl(a, a_s, b=b, b_scale_inv=b_s, **common)
assert tuple(out.shape) == (m, n), out.shape
acc = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
impl.gemm_fp4_accum_impl(a, a_s, b=b, b_scale_inv=b_s, out=acc, **common)
"""
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_p3_host_dispatch_impl_takes_allow_narrow_n_tile(self):
        # Signature only: the host-dispatch path would launch a real kernel.
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_")}
        env["FLUX_FP4_PASSES"] = "dgrad,wgrad"
        env["FLUX_FP4_DISPATCH"] = "host_dispatch"
        code = """
import inspect
from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl as impl
mod = impl._implementation
assert mod.__name__.endswith('gemm_fp4_impl_p3'), mod.__name__
assert hasattr(mod, '_gemm_fp4_impl_custom_op'), 'host_dispatch path not active'
for fn in (mod.gemm_fp4_impl, mod._gemm_fp4_impl_eager):
    p = inspect.signature(fn).parameters
    assert 'allow_narrow_n_tile' in p and p['allow_narrow_n_tile'].default is True, fn
"""
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
