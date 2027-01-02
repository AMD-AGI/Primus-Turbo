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
from tests.pytorch.ops.gemm_cat_shapes_helper import CAT_SHAPES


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
    "cat flux1_g32": "8edab777c9bc01d67563d7702a8427cb0d6c53039b6d9bbe39b79d7b2e65ebd8",
    "cat flux1_g64": "aa63a05b6c9c3ff43f203e8838c4d8c1265b597ed35a4099bb56d3ba643c3bf8",
    "cat flux1_g1": "8edab777c9bc01d67563d7702a8427cb0d6c53039b6d9bbe39b79d7b2e65ebd8",
    "cat flux2_dev": "046dc04c687df95918c364659791ac62884658dbbcbb510cf322dacc568a3e2b",
    "cat flux2_klein4b": "03c24e2e8e87efc128104434da00aadfe6e4716992c70136765a157678f378e8",
    "cat hunyuanimage": "e5a5749d391131cca549611afe128b0b402c2d8d201be8560d04a26518a96168",
    "cat flux1_g64_top": "241a4520e85ac25aff0f4f0c886d54a01bb869dc278c60dcedcca96f4089e5c0",
    "cat flux1_g32_m8192": "d17ad0524f621dbdad10a2ccd83e558497fc72068f46f067d6e29d7e3f3ba1e0",
    "cat flux1_g8_m4096": "b195d5c271bbf73a00ee9cbaff4e29e7500f694a54ce846ee29903c4aa39b2c2",
    "cat hunyuanvideo_g1": "35377724c8c3a2c051674d8a9b8db60e4c74dc71bcd6f731c05d868f82e2c402",
    "cat flux1_g64_m2048": "db3620b35280040c122315d5281cb1d9c85cb345b66aad72ae003ee25d5a9d6d",
    "cat flux1_g1_m2048": "9493797bc651fea8b28213c354c76bf823581f7ab4f5f0be3b82659d188ed77c",
    "cat flux1_g4_m2048": "9493797bc651fea8b28213c354c76bf823581f7ab4f5f0be3b82659d188ed77c",
    "cat flux1_g256_m2048": "2e05dbb384b29f751d28bca1a50c27ba180b19aafb7e237b33e6139413d3e553",
    "cat flux2_dev_m1024": "f0166ea6c148319db1473f7f55f66bd6530976265d678bdd29d3921746711221",
    "cat flux2_klein4b_m1024": "019e720fbf439228b7af13c382355c42a389502e907e1a24d0272ad00ffffd5f",
    "cat hunyuanimage_m1024": "869962fb26120d56f90532602662728c0ef4d263934571bdfed32039dc6e8f17",
    "cat k2_below_k": "88fee3b5bcae8d392602d564d9d8ef91d4a3983a324779286b78161ad87f4643",
    "cat k2_below_k_g128": "f535f9588b68d7969c24bd6a0580952b37e42a1d9501392c3d2b1acb7e5bb4f7",
    "cat no_kloop_g256": "7c0858e7729a116282e7c45412ee3841ce0c87cb3d48caeb74d5478f3fd3b77f",
    "cat no_kloop_g64": "7bcf09d6eccfc599a317128867146f1204b94442a96da3037916fe81c1940e74",
}
# the two-segment shapes of the hazard test, named as it names them (``gemm_cat_shapes_helper.CAT_SHAPES``):
# (M, N, K, K2, gate rows)
_CAT_SHAPES = {f"cat {name}": shape for name, shape in CAT_SHAPES.items()}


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


def test_every_shared_cat_shape_has_a_digest():
    """The digest groups above are walked by ``test_matrix_digest``, not by the shared shape list: a shape added to
    ``gemm_cat_shapes_helper`` without its digest would be generated and hazard-checked but not pinned."""
    assert {group for group in _MATRIX_DIGESTS if group.startswith("cat ")} == set(_CAT_SHAPES)
