###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU check: the Flux P3 FP4 GEMM impls accept (and ignore) allow_narrow_n_tile.

Run with: python tests/test_flux_p3_fp4_options.py
Requires the FlyDSL/Triton runtime, but no GPU or Turbo native extension.
"""

import importlib.util
import os
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("flydsl"), "requires FlyDSL")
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


if __name__ == "__main__":
    unittest.main()
