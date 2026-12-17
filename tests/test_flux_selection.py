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

# The H16 packers are one module that takes its switches as arguments; the selector hands out the legacy-environment view
# of it (mxfp4_h16_legacy_env.view), which reports that module's name.
H16 = "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel"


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
                ("p3", H16, "flux", "flux", "tuned"),
            ),
            (
                {"FLUX_FP4_PASSES": "dgrad,wgrad", "FLUX_FP4_H16_STOCK": "1"},
                ("stock", "pre_dual", "stock", "stock", "tuned"),
            ),
            (
                {"FLUX_FP4_PASSES": "dgrad,wgrad", "FLUX_MXFP4_P3_GEMM": "0", "FLUX_A6W4_GEMM_V0": "1"},
                ("stock", H16, "stock", "stock", "v0"),
            ),
            (
                {"FLUX_FP4_PASSES": "dgrad,wgrad", "FLUX_FP4_DISPATCH": "host_dispatch"},
                ("p3", H16, "stock", "stock", "tuned"),
            ),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags):
                env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_")}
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
    expected = suffix if suffix.startswith('primus_turbo.') else full + '_' + suffix
    assert m._implementation.__name__ == expected, (name, suffix)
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


if __name__ == "__main__":
    unittest.main()
