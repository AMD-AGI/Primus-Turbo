###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How the operands of the MXFP8 GEMMs are stored: the one definition for the harnesses, the Kernel Cells, their
dispatch and the front ends. A Cell names the format it reads in its manifest (``operand_format``) and takes it by
keyword where it is not the default.

An operand is FP8 codes ``[rows, k]`` with one E8M0 scale per row and ``MX_BLOCK`` (32) consecutive elements along
``k``, the contraction. The tensor of the codes has this shape in every format; what differs is where an element is.

``row_major``  the default: codes in row-major order, scales ``[rows, k / 32]``.
``block16``    what the MXFP8 GEMMs of gfx1250 read and its quantizers write. The codes are 16x16 blocks,
               ``[rows / 16][k / 16][16][16]``, ``k`` a multiple of ``K_STEP`` (128). The scales are packed
               ``[ceil(rows / 32), k / 128, 32, 4]``: element ``[s, t, r, j]`` is that of row ``32 s + r`` and of
               the elements ``128 t + 32 j`` to ``128 t + 32 j + 31``. The codes start at a multiple of
               ``ALIGNMENT`` bytes; their storage holds the whole last block, whose rows past ``rows`` mean nothing,
               and ``SLACK`` more bytes that a kernel may read and does not rely on.
``b_k_blocked``  the operands of a grouped GEMM whose weights come as gfx950's quantizer of expert weights writes
               them (``quant_mxfp8_raw_batched(..., kblk=True)``): ``a`` and every scale as in ``row_major``; the
               codes of ``b``, one ``[rows, k]`` per group, each stored ``[k / 128, rows, 128]``, ``k`` a multiple
               of ``K_STEP``.

The quantizers of gfx1250 (``common/flydsl/quantization/gfx1250``) allocate what they write themselves, with the same
``SLACK``; a test holds them to this module. Importing it imports no framework.
"""

ROW_MAJOR, BLOCK16, B_K_BLOCKED = "row_major", "block16", "b_k_blocked"

MX_BLOCK = 32  # elements along k that share a scale
K_STEP = 128  # k of a packed operand is a multiple of it
BLOCK = 16  # rows and columns of a block of codes
SCALE_ROWS = 32  # rows of a group of packed scales
ALIGNMENT = 16  # bytes, of the codes of block16
SLACK = 4096  # bytes of storage after the codes of block16

_FILL = 0x7F  # the code of a row that is no part of the operand: a NaN in E4M3 and in E5M2


def scale_shape(rows: int, k: int, operand_format: str = ROW_MAJOR) -> tuple:
    """The shape of the scales of an operand ``[rows, k]``."""
    if operand_format == BLOCK16:
        return (-(-rows // SCALE_ROWS), k // K_STEP, SCALE_ROWS, K_STEP // MX_BLOCK)
    return (rows, k // MX_BLOCK)


def pack_codes(codes, slack: int = SLACK):
    """Row-major codes ``[rows, k]`` in ``block16``: a tensor of the same shape and dtype, at the start of a storage that
    holds its last block and ``slack`` bytes after it."""
    import torch

    rows, k = codes.shape
    full = -(-rows // BLOCK) * BLOCK
    storage = torch.full((full * k + slack,), _FILL, dtype=torch.uint8, device=codes.device)
    plain = torch.full((full, k), _FILL, dtype=torch.uint8, device=codes.device)
    plain[:rows] = codes.view(torch.uint8)
    storage[: full * k] = plain.view(full // BLOCK, BLOCK, k // BLOCK, BLOCK).transpose(1, 2).reshape(-1)
    return storage[: rows * k].view(codes.dtype).view(rows, k)


def unpack_codes(codes):
    """The codes ``[rows, k]`` of a ``block16`` operand in row-major order."""
    import torch

    rows, k = codes.shape
    full = -(-rows // BLOCK) * BLOCK
    whole = codes.view(torch.uint8).as_strided((full // BLOCK, k // BLOCK, BLOCK, BLOCK), _strides(k))
    return whole.transpose(1, 2).reshape(full, k)[:rows].contiguous().view(codes.dtype)


def _strides(k: int) -> tuple:
    return (BLOCK * k, BLOCK * BLOCK, BLOCK, 1)


def pack_scales(scales):
    """Scales ``[rows, k / 32]`` as ``block16`` has them, zero bytes for the rows past the last one."""
    import torch

    rows, columns = scales.shape
    shape = scale_shape(rows, columns * MX_BLOCK, BLOCK16)
    plain = torch.zeros((shape[0] * SCALE_ROWS, columns), dtype=torch.uint8, device=scales.device)
    plain[:rows] = scales.view(torch.uint8)
    return plain.view(shape[0], SCALE_ROWS, *shape[1::2]).transpose(1, 2).contiguous().view(scales.dtype)


def unpack_scales(scales, rows: int):
    """The scales ``[rows, k / 32]`` of a ``block16`` operand."""
    import torch

    groups, steps, _, per_step = scales.shape
    plain = scales.view(torch.uint8).transpose(1, 2).reshape(groups * SCALE_ROWS, steps * per_step)
    return plain[:rows].contiguous().view(scales.dtype)


def pack_k_blocked(codes):
    """Row-major codes ``[*groups, rows, k]`` with each ``[rows, k]`` stored ``[k / 128, rows, 128]``, as ``b`` of
    ``b_k_blocked`` has them: a contiguous tensor of the same shape and dtype."""
    import torch

    *groups, rows, k = codes.shape
    blocks = codes.view(torch.uint8).view(*groups, rows, k // K_STEP, K_STEP).transpose(-3, -2)
    return blocks.contiguous().view(*groups, rows, k).view(codes.dtype)


def unpack_k_blocked(codes):
    """The codes ``[*groups, rows, k]`` of ``b`` of ``b_k_blocked`` in row-major order."""
    import torch

    *groups, rows, k = codes.shape
    blocks = codes.view(torch.uint8).view(*groups, k // K_STEP, rows, K_STEP).transpose(-3, -2)
    return blocks.reshape(*groups, rows, k).view(codes.dtype)


def is_block16(a, a_scale, b, b_scale, batch: tuple = ()) -> bool:
    """Whether the operands of a call are a ``block16`` pair that gfx1250's MXFP8 GEMMs read: E4M3 ``a`` ``[m, k]`` and
    ``b`` ``[*batch, n, k]``, dense, ``n`` a multiple of 16, with packed scales."""
    import torch

    k = a.shape[-1]
    ok = b.shape[-1] == k and k % K_STEP == 0 and b.shape[-2] % BLOCK == 0 and b.is_contiguous()
    ok = ok and a.is_contiguous()
    for t, scale, lead in ((a, a_scale, ()), (b, b_scale, batch)):
        ok = ok and t.dtype == torch.float8_e4m3fn and t.data_ptr() % ALIGNMENT == 0 and scale.is_contiguous()
        # (scale_shape written out: every call of a GEMM passes here)
        ok = ok and scale.shape == (*lead, -(-t.shape[-2] // SCALE_ROWS), k // K_STEP, SCALE_ROWS, 4)
    return ok
