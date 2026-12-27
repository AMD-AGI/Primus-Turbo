###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Each ``primus_turbo::gemm_fp4_*`` custom op is registered once, in either import order (host, no device needed).

``gemm_fp4_impl_stock`` and ``gemm_fp4_impl_p3`` both define ``primus_turbo::gemm_fp4_impl`` and ``gemm_fp4_accum_impl``.
A second ``torch.library.custom_op`` with a name that is already registered does not raise: it replaces the first
registration and ``torch.compile`` then segfaults inside the op. ``gemm_fp4_op_registry`` registers each name by
whichever module loads first, so the order of the two imports does not matter.
"""

import json
import os
import subprocess
import sys
import textwrap
from typing import Optional, Tuple

import pytest
import torch

from primus_turbo.pytorch.kernels.gemm import gemm_fp4_op_registry

# A subprocess starts without a GPU on a host: pretend one gfx950 device, as the host test runner does.
_PRELUDE = textwrap.dedent(
    """
    import json, os, sys, types
    import torch
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda d=0: types.SimpleNamespace(
            major=9, minor=5, multi_processor_count=256, name="gfx950-shim")
    """
)

_REGISTRATION_BODY = """
    names = []
    real = torch.library.custom_op
    def spy(name, *a, **kw):
        names.append(name)
        return real(name, *a, **kw)
    torch.library.custom_op = spy
    ORDER
    is_op = lambda f: type(f).__name__ in ("CustomOpDef", "OpOverloadPacket")  # the op, or the packet of a reused one
    schema = str(torch.ops.primus_turbo.gemm_fp4_impl.default._schema)
    accum = str(torch.ops.primus_turbo.gemm_fp4_accum_impl.default._schema)
    print(json.dumps({
        "dups": sorted({n for n in names if names.count(n) > 1}),
        "fp4_impl_registered": names.count("primus_turbo::gemm_fp4_impl"),
        "accum_registered": names.count("primus_turbo::gemm_fp4_accum_impl"),
        "schema_has_bias": "bias" in schema,
        "accum_schema_ok": "out" in accum,
        "stock_is_op": is_op(stock.gemm_fp4_impl),
        "p3_is_op": is_op(p3.gemm_fp4_impl),
        "stock_accum_is_op": is_op(stock.gemm_fp4_accum_impl),
        "p3_accum_is_op": is_op(p3.gemm_fp4_accum_impl),
    }))
"""

_IMPORTS = """
    import primus_turbo.pytorch  # the package loads the selector, which loads whichever module the settings pick first
    import primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock as stock
    import primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_p3 as p3
"""


def _run(body: str, env_extra=None) -> dict:
    """Run ``body`` in a fresh interpreter, with no ``FLUX_*`` variable but ``env_extra``, whose last line prints a
    JSON object; return it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLUX_")}
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "env, schema_has_bias, p3_is_op",
    [
        # the FLUX selector loads the P3 module first, which defines its op; the stock module then reuses it
        ({"FLUX_FP4_PASSES": "dgrad,wgrad"}, True, True),
        # nothing selects the P3 module, so the stock one is first (as gemm_fp6_impl loads it, before any selector
        # runs); the P3 module, whose schema has a bias and packed scales the stock op lacks, imported by name keeps
        # its definition as a plain function instead of replacing the op
        ({}, False, False),
    ],
    ids=["p3_first", "stock_first"],
)
def test_gemm_fp4_ops_are_registered_once_in_either_import_order(env, schema_has_bias, p3_is_op):
    out = _run(_REGISTRATION_BODY.replace("ORDER", _IMPORTS.strip()), env_extra=env)
    assert out["dups"] == []
    assert out["fp4_impl_registered"] == 1
    assert out["accum_registered"] == 1
    assert out["schema_has_bias"] is schema_has_bias
    assert out["accum_schema_ok"]
    assert out["stock_is_op"] is True
    assert out["p3_is_op"] is p3_is_op
    assert out["stock_accum_is_op"] and out["p3_accum_is_op"]


def test_importing_the_package_registers_gemm_fp4_impl_once():
    """The whole package import (ops, selector, gemm_fp6_impl, ...) defines the op once."""
    out = _run(
        """
        names = []
        real = torch.library.custom_op
        def spy(name, *a, **kw):
            names.append(name)
            return real(name, *a, **kw)
        torch.library.custom_op = spy
        import primus_turbo.pytorch  # noqa
        import primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl  # noqa
        print(json.dumps({"dups": sorted({n for n in names if names.count(n) > 1}),
                          "fp4": sorted(n for n in set(names) if "gemm_fp4" in n)}))
        """
    )
    assert out["dups"] == []
    assert "primus_turbo::gemm_fp4_impl" in out["fp4"]


def test_loading_the_stock_module_again_reuses_every_op_and_registers_no_fake():
    """The reuse path of the stock module, GLU epilogue ops included, registers neither an op nor a fake twice.

    The stock module is loaded a second time under another module name, so every ``custom_op_once`` in it finds its
    op registered and gets an ``OpOverloadPacket`` back, which has no ``register_fake``: each fake must go through
    ``register_fake_once``, which skips an op the module does not own.
    """
    out = _run(
        """
        import importlib.util
        import primus_turbo.pytorch  # noqa
        import primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock as stock
        names = []
        real = torch.library.custom_op
        def spy(name, *a, **kw):
            names.append(name)
            return real(name, *a, **kw)
        torch.library.custom_op = spy
        spec = importlib.util.spec_from_file_location("gemm_fp4_impl_stock_again", stock.__file__)
        again = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(again)  # raised AttributeError at the GLU ops' register_fake before
        ops = ("gemm_fp4_impl", "gemm_fp4_accum_impl", "gemm_fp4_glu_quant_impl", "gemm_fp4_dglu_quant_impl")
        print(json.dumps({
            "registered": names,
            "reused": [type(getattr(again, n)).__name__ for n in ops],
            "same_op": [getattr(again, n) is getattr(torch.ops.primus_turbo, n) for n in ops],
        }))
        """
    )
    assert out["registered"] == []
    assert out["reused"] == ["OpOverloadPacket"] * 4
    assert out["same_op"] == [True] * 4


def test_a_compiled_gemm_fp4_runs_after_the_stock_module_and_then_the_p3_module():
    """gfx950: the order that segfaulted, compiled. The stock module loads first (the package import, no selector flag);
    the P3 module is then imported by name and keeps its definition as a plain function. ``torch.compile`` of a
    ``gemm_fp4`` call, which goes through ``primus_turbo::gemm_fp4_impl``, must run with ``fullgraph=True`` and give
    the bits of the eager call."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support
    from primus_turbo.pytorch.core.utils import is_gfx950

    ok, reason = check_mxfp4_support()
    if not ok:
        pytest.skip(reason)
    if not is_gfx950():
        pytest.skip("the MXFP4 GEMM of this test is gfx950-only")
    out = _run(
        """
        import primus_turbo.pytorch  # noqa  (loads the stock module first: no FLUX_* variable is set)
        import primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_stock as stock
        import primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl_p3 as p3  # by name, after the stock module
        from primus_turbo.pytorch.core.low_precision import Float4QuantConfig, Format, ScaleDtype, ScalingGranularity
        from primus_turbo.pytorch.ops.gemm_fp4 import gemm_fp4
        config = Float4QuantConfig(
            granularity=ScalingGranularity.MX_BLOCKWISE, format=Format.E2M1_X2, block_size=32, scale_dtype=ScaleDtype.E8M0
        )
        torch.manual_seed(0)
        a = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
        fn = lambda x, w: gemm_fp4(x, w, False, True, torch.bfloat16, config)
        eager = fn(a, b)
        torch._dynamo.reset()
        compiled = torch.compile(fn, fullgraph=True)(a, b)
        torch.cuda.synchronize()
        print(json.dumps({
            "stock_is_op": type(stock.gemm_fp4_impl).__name__ == "CustomOpDef",
            "p3_is_plain": type(p3.gemm_fp4_impl).__name__ == "function",
            "finite": bool(torch.isfinite(compiled).all()),
            "bitwise": bool(torch.equal(eager, compiled)),
        }))
        """
    )
    assert out["stock_is_op"] and out["p3_is_plain"]
    assert out["finite"] and out["bitwise"]


_NS = "primus_turbo_once_test"  # a namespace nothing else registers into


@pytest.fixture(scope="module")
def registered_op():
    """``custom_op_once`` registers ``(Tensor a, int n, bool flag=False, Tensor? bias=None) -> Tensor`` once."""

    @gemm_fp4_op_registry.custom_op_once(f"{_NS}::t_op", device_types="cuda")
    def t_op(
        a: torch.Tensor, n: int, flag: bool = False, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return a

    assert type(t_op).__name__ == "CustomOpDef"
    return getattr(torch.ops, _NS).t_op


def _same(
    a: torch.Tensor, n: int, flag: bool = False, bias: Optional[torch.Tensor] = None
) -> torch.Tensor: ...


def _fewer(
    a: torch.Tensor, n: int, flag: bool = False
) -> torch.Tensor: ...  # the registered op's extra bias has a default


def _reordered(
    a: torch.Tensor, n: int, bias: Optional[torch.Tensor] = None, flag: bool = False
) -> torch.Tensor: ...


def _other_type(a: torch.Tensor, n: int, flag: int = 0) -> torch.Tensor: ...


def _other_default(a: torch.Tensor, n: int, flag: bool = True) -> torch.Tensor: ...


def _more(
    a: torch.Tensor,
    n: int,
    flag: bool = False,
    bias: Optional[torch.Tensor] = None,
    extra: Optional[torch.Tensor] = None,
) -> torch.Tensor: ...


def _lacks_required(a: torch.Tensor, flag: bool = False) -> torch.Tensor: ...  # the registered op requires n


def _other_returns(a: torch.Tensor, n: int, flag: bool = False) -> Tuple[torch.Tensor, torch.Tensor]: ...


def test_custom_op_once_reuses_an_op_that_accepts_every_call(registered_op):
    for fn in (_same, _fewer):
        assert gemm_fp4_op_registry.custom_op_once(f"{_NS}::t_op")(fn) is registered_op
    assert "t_op" in gemm_fp4_op_registry._NOT_OWNED


@pytest.mark.parametrize(
    "fn, gap",
    [
        (_reordered, "another order"),
        (_other_type, "'flag'"),
        (_other_default, "another default"),
        (_more, "no argument 'extra'"),
        (_lacks_required, "required argument 'n'"),
        (_other_returns, "returns differ"),
    ],
)
def test_custom_op_once_refuses_an_op_that_cannot_stand_in(registered_op, fn, gap):
    with pytest.raises(ValueError, match="cannot stand in") as err:
        gemm_fp4_op_registry.custom_op_once(f"{_NS}::t_op")(fn)
    assert gap in str(err.value)
    assert "registered:" in str(err.value) and "this one:" in str(err.value)
    # the plain option keeps the function itself instead
    assert gemm_fp4_op_registry.custom_op_once(f"{_NS}::t_op", on_duplicate="plain")(fn) is fn


def test_register_fake_once_registers_for_the_owner_only(monkeypatch):
    monkeypatch.setattr(gemm_fp4_op_registry, "_NOT_OWNED", {"t_op"})
    calls = []
    op = type("Op", (), {"register_fake": staticmethod(lambda fn: calls.append(fn) or fn)})()
    gemm_fp4_op_registry.register_fake_once(op, "other")(lambda: 0)
    gemm_fp4_op_registry.register_fake_once(op, "t_op")(lambda: 1)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="on_duplicate"):
        gemm_fp4_op_registry.custom_op_once(f"{_NS}::t_op", on_duplicate="x")
