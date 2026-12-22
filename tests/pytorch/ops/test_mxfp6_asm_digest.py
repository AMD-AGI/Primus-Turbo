###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""sha256 of the generated asm text of every MXFP6 block variant (CPU only: no compile, no GPU, no FlyDSL).

The ISA budget test pins instruction *counts*, so a reorder at an equal count passes it. This test pins the text: the
sha256 of ``text + constraints + result type`` of each variant the budget test builds, and one digest per group of the
variant matrix of the hazard test. Only the digests are committed, never the text. A commit that changes a generator
deliberately updates the table below, and its message says why (and what the ISA diff is); any other change of the
text -- a refactor that was meant to leave it alone -- fails here.

To refresh after a deliberate change::

    pytest -s --print-digests tests/pytorch/ops/test_mxfp6_asm_digest.py
"""

import hashlib

import pytest

from primus_turbo.flydsl.gemm import gemm_mxfp6_hybrid_asm as M
from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_asm as T


def _sha(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\0")
    return h.hexdigest()


def _entry(layout, bias, m, n, k):
    """The entry block ``gemm_mxfp6_hybrid_kernel._build_mxfp6_hybrid_kernel`` builds for (M, N, K)."""
    b = M.mxfp6_hybrid_asm(k // 128, k // 2, k // 4, n * 2, bias, layout)
    return _sha(b.text, b.constraints, b.result_type)


def _generic(kcls, bias):
    b = T.ts_gemm_asm(T.generic_ref_nb(kcls), bias=bias)
    return _sha(b.text, b.constraints, b.result_type)


def _cat(m, n, k, k2, g):
    b = T.ts_gemm_cat_asm(T.TsCat(k // 128, k2 // 128, m, n, g))
    return _sha(b.text, b.constraints, b.result_type)


# the variants of test_mxfp6_isa_budget._VARIANTS (the same arguments), name -> builder
_BUILDERS = {
    "aiter": lambda: _entry("aiter", False, 4096, 4096, 3072),
    "aiter_bias": lambda: _entry("aiter", True, 4096, 4096, 3072),
    "aiter_deep_k": lambda: _entry("aiter", False, 3072, 3072, 16384),
    "kblk": lambda: _entry("kblk", False, 4096, 4096, 3072),
    "tilescale_kc0": lambda: _generic(0, False),
    "tilescale_kc0_bias": lambda: _generic(0, True),
    "tilescale_kc4": lambda: _generic(4, False),
    "tilescale_kc4_bias": lambda: _generic(4, True),
    "tilescale_kc8": lambda: _generic(8, False),
    "tilescale_kc8_bias": lambda: _generic(8, True),
    "cat_flux_g32": lambda: _cat(16384, 3072, 3072, 12288, 32),
    "cat_flux_g64": lambda: _cat(16384, 3072, 3072, 12288, 64),
}

_DIGESTS = {
    "aiter": "d75189444096cbddfb0970eee82d1a4c497b2365989abde9d2328c139e2db360",
    "aiter_bias": "b6989153c3a8bf2415bff61f268c6ffda4cfc1caaa8150789629373c83c1eb4f",
    "aiter_deep_k": "772fed00a555dbf9428a262b1084c077cdbf760a5c223122be825d039586989a",
    "kblk": "f1451dbe90f9fdbaea00ac766b2869f9611fef9d6b0f1fcf796fba2aad37dce5",
    "tilescale_kc0": "035762fa0ce9f52409e7d03132dbbd577683d8630bc441d57cc2d3b89f0fa7bc",
    "tilescale_kc0_bias": "fcb0d3fe09b55504cc796362a7015589022ffb19bb9eacdc24481b4ea0cc7c72",
    "tilescale_kc4": "69c8ab32f33379be120bace1c3e0bdcff565bed6766ea68068c4c18a4cec9650",
    "tilescale_kc4_bias": "70dec1f4f292fc0de5fa7a3a3c8b8c6fd0016f53ae3c95c021c85a46aa040ac4",
    "tilescale_kc8": "11339be5fb4f7ae4d23931c52271477835ebb78ab7d210861b80d338337dfa47",
    "tilescale_kc8_bias": "42ff735e527a22ba0def07879da86d78055fbf47bf74e5d1b32baf6e09d9a63b",
    "cat_flux_g32": "8edab777c9bc01d67563d7702a8427cb0d6c53039b6d9bbe39b79d7b2e65ebd8",
    "cat_flux_g64": "aa63a05b6c9c3ff43f203e8838c4d8c1265b597ed35a4099bb56d3ba643c3bf8",
}

# The matrix the hazard test walks: every (layout, bias, K128 steps) of the entry generator and the generic
# block of each K-loop class it serves, one digest per (layout, bias) group. Generating the whole matrix in one
# test takes longer than the CI timeout on a loaded runner; a group fits.
_ENTRY_NB = (2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 60, 96, 128)
_MATRIX_DIGESTS = {
    "aiter bias=0": "fc6ac4abd4961b938744a0b9d71b6bb81471169de02c95ec2769ed67a0e9fd58",
    "aiter bias=1": "a9685790121b9f0494c42a04c3d0c1c7e308d1f504bb5dc9602f1c85b21741e7",
    "kblk bias=0": "9c922de91369de14b526e1fb8b10e525fd38d576ac045df2c9848da8eb9e37c7",
    "kblk bias=1": "3bbc0132f89b08e26b1225d270c2048161ad1952d09e987f8f25409a585408a7",
    "tilescale": "8bab9f2673bbd8f182a325ca65e497ce16b64f47a9c2bb5c374dc836bdd42247",
    # the two-segment (cat) blocks of the hazard test, one group per shape of ``_CAT_SHAPES``
    "cat flux g32": "8edab777c9bc01d67563d7702a8427cb0d6c53039b6d9bbe39b79d7b2e65ebd8",
    "cat g64 (per-unit gate rows)": "aa63a05b6c9c3ff43f203e8838c4d8c1265b597ed35a4099bb56d3ba643c3bf8",
    "cat g256": "2e05dbb384b29f751d28bca1a50c27ba180b19aafb7e237b33e6139413d3e553",
    "cat g1": "8edab777c9bc01d67563d7702a8427cb0d6c53039b6d9bbe39b79d7b2e65ebd8",
    "cat k2 below k": "88fee3b5bcae8d392602d564d9d8ef91d4a3983a324779286b78161ad87f4643",
    "cat no k loop": "7c0858e7729a116282e7c45412ee3841ce0c87cb3d48caeb74d5478f3fd3b77f",
    "cat flux.2 dev": "046dc04c687df95918c364659791ac62884658dbbcbb510cf322dacc568a3e2b",
    "cat hunyuanimage": "e5a5749d391131cca549611afe128b0b402c2d8d201be8560d04a26518a96168",
}
# the eight two-segment shapes of the hazard test (both segments' K steps, the segment switch, per-unit gate rows),
# named as it names them: (M, N, K, K2, gate rows)
_CAT_SHAPES = {
    "cat flux g32": (16384, 3072, 3072, 12288, 32),
    "cat g64 (per-unit gate rows)": (16384, 3072, 3072, 12288, 64),
    "cat g256": (2048, 3072, 3072, 12288, 256),
    "cat g1": (16384, 3072, 3072, 12288, 1),
    "cat k2 below k": (1024, 512, 4096, 1024, 32),
    "cat no k loop": (512, 256, 2048, 2048, 256),
    "cat flux.2 dev": (16384, 6144, 6144, 18432, 8),
    "cat hunyuanimage": (16384, 3584, 3584, 14336, 16),
}


def _matrix(group: str) -> str:
    if group in _CAT_SHAPES:
        return _cat(*_CAT_SHAPES[group])
    h = hashlib.sha256()
    layout, _, bias = group.partition(" bias=")
    if layout == "tilescale":
        for kcls in (0, 4, 8):
            for b in (False, True):
                h.update(_generic(kcls, b).encode())
        return h.hexdigest()
    bias = bias == "1"
    for nb in _ENTRY_NB:
        if M.k_supported(nb):
            b = M.mxfp6_hybrid_asm(nb, nb * 64, nb * 32, 3072 * 2, bias, layout)
            h.update(_sha(f"{layout} {bias} {nb}", b.text, b.constraints, b.result_type).encode())
    return h.hexdigest()


def _print(request, name, got):
    if request.config.getoption("--print-digests"):
        print(f'DIGEST {name} "{got}"')


@pytest.mark.parametrize("name", list(_BUILDERS))
def test_block_text_digest(request, name):
    got = _BUILDERS[name]()
    _print(request, name, got)
    assert got == _DIGESTS[name], f"{name}: the generated text changed ({got})"


@pytest.mark.parametrize("group", list(_MATRIX_DIGESTS))
def test_matrix_digest(request, group):
    got = _matrix(group)
    _print(request, f"matrix {group}", got)
    assert got == _MATRIX_DIGESTS[group], f"the generated text of the {group} variant matrix changed ({got})"
