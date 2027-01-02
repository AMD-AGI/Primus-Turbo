###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU import checks; each recipe gets a fresh custom-op registration namespace.

Run with: python tests/test_flux_selection.py
Requires the FlyDSL/Triton runtime, but no GPU or Turbo native extension.
"""

import importlib.util
import os
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("flydsl"), "requires FlyDSL")
class FluxSelectionTest(unittest.TestCase):
    def test_recipes(self):
        cases = [
            ({}, ("stock", "stock", "stock", "stock", "tuned")),
            (
                {
                    "FLUX_FP4_PASSES": "dgrad,wgrad",
                    "FLUX_FP8_FUSE_BIAS_EPILOGUE": "1",
                    "FLUX_ATTN_FLYDSL": "1",
                },
                ("p3", "flux", "flux", "flux", "tuned"),
            ),
            (
                {"FLUX_FP4_PASSES": "dgrad,wgrad", "FLUX_FP4_H16_STOCK": "1"},
                ("stock", "pre_dual", "stock", "stock", "tuned"),
            ),
            (
                {"FLUX_FP4_PASSES": "dgrad,wgrad", "FLUX_MXFP4_P3_GEMM": "0", "FLUX_A6W4_GEMM_V0": "1"},
                ("stock", "flux", "stock", "stock", "v0"),
            ),
            (
                {"FLUX_FP4_PASSES": "dgrad,wgrad", "FLUX_FP4_DISPATCH": "host_dispatch"},
                ("p3", "flux", "stock", "stock", "tuned"),
            ),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith("FLUX_") and k != "PRIMUS_TURBO_MXFP4_GEMM_IMPL"
                }
                env.update(flags)
                code = """
import importlib
import sys
modules = [
    'gemm.gemm_mxfp4_kernel', 'quantization.mxfp4_quant_kernel',
    'gemm.gemm_fp8_kernel', 'attention.flash_attn_fwd', 'gemm.gemm_a6w4_kernel',
]
for name, suffix in zip(modules, sys.argv[1:]):
    full = 'primus_turbo.flydsl.' + name
    m = importlib.import_module(full)
    assert m._implementation.__name__ == full + '_' + suffix, (name, suffix)
    # The shims import the stock module as the fallback for names a fork lacks, so it may be loaded.
    assert not any(full + '_' + other in sys.modules
                   for other in ('flux', 'p3', 'pre_dual', 'v0', 'tuned')
                   if other != suffix), full
importlib.import_module('primus_turbo.flydsl.attention.flash_attn_bwd')
importlib.import_module('primus_turbo.flydsl.quantization.a6w4_quant')
importlib.import_module('primus_turbo.flydsl.quantization.a6w4_quant_triton')
"""
                result = subprocess.run(
                    [sys.executable, "-c", code, *expected], env=env, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_attn_bwd_impl(self):
        code = "import primus_turbo.flydsl.attention.flash_attn_bwd as m; print(m._implementation.__name__)"
        cases = [
            ({}, "primus_turbo.flydsl.attention.flash_attn_bwd_stock"),
            ({"PRIMUS_TURBO_ATTN_BWD_IMPL": "mlperf"}, "primus_turbo.flydsl.attention.flash_attn_bwd_mlperf"),
            ({"PRIMUS_TURBO_ATTN_BWD_IMPL": "bogus"}, "ValueError"),
            ({"PRIMUS_TURBO_ATTN_BWD_IMPL": "mlperf", "FLUX_ATTN_FLYDSL": "1"}, "ValueError"),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith("FLUX_") and k != "PRIMUS_TURBO_ATTN_BWD_IMPL"
                }
                env.update(flags)
                result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
                if expected == "ValueError":
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("ValueError", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)

    def test_mxfp4_gemm_impl(self):
        """PRIMUS_TURBO_MXFP4_GEMM_IMPL picks the MXFP4 GEMM module; mlperf refuses the FLUX P3 GEMM."""
        code = """
import importlib
import sys
try:
    m = importlib.import_module('primus_turbo.flydsl.gemm.gemm_mxfp4_kernel')
except ValueError as e:
    print('ValueError:', e)
    sys.exit(3)
name = m._implementation.__name__.rsplit('_', 1)[-1]
# The dense / glu / dglu entry points gemm_fp4_impl binds follow the switch too.
import primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock as impl
kern = impl.gemm_mxfp4_glu_quant_flydsl_kernel.__module__.rsplit('_', 1)[-1]
dense = impl.gemm_mxfp4_flydsl_kernel.__module__
assert kern == name, (kern, name)
assert (dense == impl.__name__) == (name == 'mlperf'), dense
print(name)
"""
        cases = [
            ({"PRIMUS_TURBO_MXFP4_GEMM_IMPL": "mlperf"}, 0, "mlperf"),
            ({"PRIMUS_TURBO_MXFP4_GEMM_IMPL": ""}, 0, "stock"),
            ({"PRIMUS_TURBO_MXFP4_GEMM_IMPL": "fast"}, 3, "PRIMUS_TURBO_MXFP4_GEMM_IMPL"),
            ({"PRIMUS_TURBO_MXFP4_GEMM_IMPL": "mlperf", "FLUX_FP4_PASSES": "dgrad,wgrad"}, 3, "FLUX P3"),
            (
                {
                    "PRIMUS_TURBO_MXFP4_GEMM_IMPL": "mlperf",
                    "FLUX_FP4_PASSES": "dgrad,wgrad",
                    "FLUX_MXFP4_P3_GEMM": "0",
                },
                0,
                "mlperf",
            ),
        ]
        for flags, code_expected, text in cases:
            with self.subTest(flags=flags):
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith("FLUX_") and k != "PRIMUS_TURBO_MXFP4_GEMM_IMPL"
                }
                env.update(flags)
                result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, code_expected, result.stdout + result.stderr)
                self.assertIn(text, result.stdout)


if __name__ == "__main__":
    unittest.main()
