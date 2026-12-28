###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A call of an operator as the Kernels side reads it: its request metadata, what a dispatch may read of the tensors of
a call (never their values), and :class:`Call`, one call in the words of a harness. The contracts of an operator
(``kernels/<operator>/contracts/``) word calls from the metadata alone, and the admission of its libraries
(``kernels/<operator>/libraries/``) reads nothing else. Importing it imports no framework: a tensor is read through its
attributes."""

from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

__all__ = ["ALIGNMENT_CAP", "Call", "dtype_name", "meta_contiguous", "shape_meta", "tensor_meta"]


class Call(NamedTuple):
    """One call as a harness words it. The same product can have several wordings (transposed, or with the operands
    exchanged); ``how`` tells the operator's ``run`` which one this is."""

    arch: str
    layout: str
    precision: str
    shape: Tuple[Tuple[str, int], ...]
    contiguous: bool = True
    form: Tuple[Tuple[str, Union[str, bool]], ...] = ()  # what differs from the harness's default form
    how: Tuple = ()
    harness: Optional[str] = None  # whose words these are, where the operator has several; None: its only one

    def words(self) -> dict:
        shape = {"layout": self.layout, "precision": self.precision, **dict(self.shape), **dict(self.form)}
        return {**shape, "contiguous": self.contiguous}


def dtype_name(dtype) -> str:
    """The name of a dtype without its framework's prefix: ``bfloat16``, ``float8_e4m3fn``."""
    return str(dtype).replace("torch.", "")


_DTYPE_NAMES: Dict[Any, str] = {}
ALIGNMENT_CAP = 256  # bytes: no admission asks for more


def tensor_meta(t) -> tuple:
    """What a dispatch reads of a tensor (its request metadata), never its values: shape, dtype name, strides, the
    alignment of its data (the largest power of two that divides the address, up to :data:`ALIGNMENT_CAP` bytes) and
    its GPU (-1 on the host)."""
    name = _DTYPE_NAMES.get(t.dtype)
    if name is None:
        name = _DTYPE_NAMES[t.dtype] = dtype_name(t.dtype)
    ptr = t.data_ptr()
    return (
        tuple(t.shape),
        name,
        t.stride(),
        min(ptr & -ptr, ALIGNMENT_CAP) if ptr else ALIGNMENT_CAP,
        t.get_device(),
    )


def shape_meta(t) -> tuple:
    """The request metadata of a tensor whose strides and alignment no admission reads (an operand the kernels copy
    contiguous before they read it): shape, dtype name, GPU (-1 on the host) and whether it is contiguous, which the
    copy costs and which tells a tuned winner apart."""
    name = _DTYPE_NAMES.get(t.dtype)
    if name is None:
        name = _DTYPE_NAMES[t.dtype] = dtype_name(t.dtype)
    return tuple(t.shape), name, t.get_device(), t.is_contiguous()


def meta_contiguous(shape: tuple, stride: tuple) -> bool:
    """``Tensor.is_contiguous()`` of a tensor's metadata: dimensions of one element have any stride, an empty tensor
    is contiguous."""
    if 0 in shape:
        return True
    expected = 1
    for size, step in zip(reversed(shape), reversed(stride)):
        if size != 1 and step != expected:
            return False
        expected *= size
    return True
