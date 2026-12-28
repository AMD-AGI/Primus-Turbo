###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo/common/operand_format/mx.py``, the one definition of how MXFP8 operands are stored: held to orders
written out here element by element, not to its own code. Host-only."""

import pytest
import torch

from primus_turbo.common.operand_format import mx

ROWS, K = 37, 256  # a last 16-row block and a last 32-row group of scales that are not whole


def _codes(rows=ROWS, k=K):
    return torch.arange(rows * k, dtype=torch.int64).remainder(251).to(torch.uint8).view(rows, k)


def test_codes_in_16x16_blocks():
    codes = _codes()
    packed = mx.pack_codes(codes.view(torch.float8_e4m3fn), slack=64)
    assert packed.shape == (ROWS, K) and packed.dtype == torch.float8_e4m3fn
    storage = torch.empty(0, dtype=torch.uint8).set_(packed.untyped_storage())
    full = -(-ROWS // 16) * 16
    assert storage.numel() == full * K + 64  # the whole last block, and the slack after it
    for r in range(full):
        for c in range(K):
            want = int(codes[r, c]) if r < ROWS else 0x7F
            at = ((r // 16) * (K // 16) + c // 16) * 256 + (r % 16) * 16 + c % 16
            assert int(storage[at]) == want, (r, c)
    assert (storage[full * K :] == 0x7F).all()
    assert torch.equal(mx.unpack_codes(packed).view(torch.uint8), codes)


def test_scales_in_groups_of_32_rows_and_4_k_blocks():
    scales = _codes(ROWS, K // mx.MX_BLOCK)
    packed = mx.pack_scales(scales.view(torch.float8_e8m0fnu))
    assert packed.shape == mx.scale_shape(ROWS, K, mx.BLOCK16) == (2, K // 128, 32, 4)
    bits = packed.view(torch.uint8)
    for s in range(2):
        for t in range(K // 128):
            for r in range(32):
                for j in range(4):
                    row = 32 * s + r
                    want = int(scales[row, 4 * t + j]) if row < ROWS else 0
                    assert int(bits[s, t, r, j]) == want, (s, t, r, j)
    assert torch.equal(mx.unpack_scales(packed, ROWS).view(torch.uint8), scales)
    assert mx.scale_shape(ROWS, K) == (ROWS, K // 32)


def test_the_codes_of_k_blocked_weights_in_128_wide_blocks_of_k():
    groups, rows, k = 2, ROWS, K
    codes = torch.stack([_codes(rows, k) + g for g in range(groups)])
    packed = mx.pack_k_blocked(codes.view(torch.float8_e5m2))
    assert packed.shape == (groups, rows, k) and packed.dtype == torch.float8_e5m2 and packed.is_contiguous()
    storage = packed.view(torch.uint8).reshape(-1)
    for g in range(groups):
        for r in range(rows):
            for c in range(k):
                at = g * rows * k + (c // 128) * rows * 128 + r * 128 + c % 128
                assert int(storage[at]) == int(codes[g, r, c]), (g, r, c)
    assert torch.equal(mx.unpack_k_blocked(packed).view(torch.uint8), codes)


def test_a_call_in_block16():
    a = mx.pack_codes(_codes(ROWS, K).view(torch.float8_e4m3fn))
    b = mx.pack_codes(_codes(48, K).view(torch.float8_e4m3fn))
    sa = mx.pack_scales(_codes(ROWS, K // 32).view(torch.float8_e8m0fnu))
    sb = mx.pack_scales(_codes(48, K // 32).view(torch.float8_e8m0fnu))
    assert mx.is_block16(a, sa, b, sb)
    assert not mx.is_block16(a, _codes(ROWS, K // 32), b, sb)  # row-major scales
    assert not mx.is_block16(a, sa, b[:40], sb)  # n not a multiple of 16
    assert not mx.is_block16(a.view(torch.uint8).view(torch.float8_e5m2), sa, b, sb)  # not E4M3


def test_the_quantizers_of_gfx1250_allocate_the_slack_of_block16():
    pytest.importorskip("flydsl")
    from primus_turbo.common.flydsl.quantization.gfx1250 import mxfp8_quant_kernel

    assert mxfp8_quant_kernel.GEMM_SLACK == mx.SLACK


def test_importing_it_imports_no_framework():
    import subprocess
    import sys

    code = "import sys, primus_turbo.common.operand_format.mx; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
