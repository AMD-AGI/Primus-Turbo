###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The one place that decides whether a ``primus_turbo::gemm_fp4_*`` custom op is registered.

The stock GEMM module (``gemm_fp4_impl_stock``) and the flux one (``gemm_fp4_impl_p3``) both define
``primus_turbo::gemm_fp4_impl`` and ``primus_turbo::gemm_fp4_accum_impl``; the flux selector (``gemm_fp4_impl``) loads one of
them for the ops and the stock one for the names the other lacks, and ``gemm_fp6_impl`` loads the stock one on its own, before
any selector runs. A second ``torch.library.custom_op`` with a name that is already registered does not raise: it replaces the
first registration, and ``torch.compile`` then segfaults inside the op. Every definition of these ops goes through
:func:`custom_op_once`, so each name is registered by whichever module loads first, whatever the import order.
"""

from typing import Callable, Optional

import torch

from primus_turbo.common.logger import logger

__all__ = ["custom_op_once", "register_fake_once"]

# Short names whose definition in the calling module is not the registered op (reused, or kept as a plain function):
# their fake must not be registered a second time.
_NOT_OWNED = set()


def _schema_gap(registered: torch._C.FunctionSchema, wanted: torch._C.FunctionSchema) -> Optional[str]:
    """Why a registered op cannot stand in for a new definition, or ``None`` when it can.

    The registered op can stand in when it accepts every call the new definition accepts: each argument of the new
    definition is there by name with the same type and mutation, a default the new definition has is the same, an
    argument that only the registered op has carries a default, the new arguments keep their relative order, and the
    returns are the same. Callers pass the arguments past the first that differs by keyword, as every ``gemm_fp4_impl``
    caller does (``*inputs, **options``).
    """
    have = {a.name: a for a in registered.arguments}
    wanted_names = [a.name for a in wanted.arguments]
    for a in wanted.arguments:
        b = have.get(a.name)
        if b is None:
            return f"it has no argument {a.name!r}"
        if str(a.type) != str(b.type):
            return f"argument {a.name!r} is {b.type}, not {a.type}"
        if (a.alias_info is None) != (b.alias_info is None):
            return f"argument {a.name!r} differs in mutation"
        if a.has_default_value() and (
            not b.has_default_value() or str(a.default_value) != str(b.default_value)
        ):
            return f"argument {a.name!r} has another default"
    for b in registered.arguments:
        if b.name not in wanted_names and not b.has_default_value():
            return f"it has the required argument {b.name!r}"
    if [a.name for a in registered.arguments if a.name in wanted_names] != wanted_names:
        return "its arguments are in another order"
    if [str(r.type) for r in registered.returns] != [str(r.type) for r in wanted.returns]:
        return "its returns differ"
    return None


def custom_op_once(
    name: str, mutates_args=(), device_types="cuda", on_duplicate: str = "reuse"
) -> Callable[[Callable], Callable]:
    """``torch.library.custom_op`` that registers ``name`` once per process.

    If ``primus_turbo::<short>`` is already registered, the registered op is reused when it accepts every call the
    decorated function accepts (the same schema, or one with extra trailing-by-name arguments that have defaults; see
    :func:`_schema_gap`). When it does not, ``on_duplicate`` decides what happens:

    * ``"reuse"``: raise ``ValueError`` naming the two schemas, since reusing the op would drop or change arguments;
    * ``"plain"``: the decorated name becomes the function itself, an ordinary Python function that is not an op (the
      flux ``gemm_fp4_impl`` takes ``bias`` and packed scales the stock op lacks, so reusing the stock op would drop
      them). Eager calls run it as written; ``torch.compile`` traces into it instead of calling an opaque op. It logs
      once.
    """
    if on_duplicate not in ("reuse", "plain"):
        raise ValueError(f"on_duplicate must be 'reuse' or 'plain', got {on_duplicate!r}")

    def deco(fn: Callable) -> Callable:
        namespace_name, short = name.split("::", 1)
        namespace = getattr(torch.ops, namespace_name, None)
        if namespace is not None and hasattr(namespace, short):
            registered = getattr(namespace, short)
            wanted = torch._C.parse_schema(name + torch.library.infer_schema(fn, mutates_args=mutates_args))
            gap = _schema_gap(registered.default._schema, wanted)
            if gap is None:
                _NOT_OWNED.add(short)
                return registered
            if on_duplicate == "reuse":
                raise ValueError(
                    f"{name} is already registered and cannot stand in for {fn.__module__}.{fn.__name__}: {gap}.\n"
                    f"  registered: {registered.default._schema}\n  this one:   {wanted}"
                )
            _NOT_OWNED.add(short)
            logger.warning(
                f"{name} is already registered with another schema ({gap}): {fn.__module__}.{fn.__name__} stays a plain "
                "Python function and is not a custom op"
            )
            return fn
        return torch.library.custom_op(name, mutates_args=mutates_args, device_types=device_types)(fn)

    return deco


def register_fake_once(op, short: str) -> Callable[[Callable], Callable]:
    """``op.register_fake`` for an op ``custom_op_once`` registered; a no-op when it reused or declined an op."""

    def deco(fn: Callable) -> Callable:
        if short in _NOT_OWNED:
            return fn
        return op.register_fake(fn)

    return deco
