###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Tuple, Union

import torch

from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    MXFP4_PADDING_ALIGN_SIZE,
    MXFP8_BLOCK_SIZE,
    MXFP8_PADDING_ALIGN_SIZE,
    Float4QuantConfig,
    Float8QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp4_support,
    check_mxfp8_support,
    float4_e2m1fn_x2,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.utils import is_gfx1250

_SUPPORTED_QUANTIZED_DTYPES = [float8_e4m3, float8_e5m2, float4_e2m1fn_x2]
_SUPPORTED_QUANTIZED_GRANS = [
    ScalingGranularity.ROWWISE,
    ScalingGranularity.TENSORWISE,
    ScalingGranularity.BLOCKWISE,
    ScalingGranularity.MX_BLOCKWISE,
]
_SUPPORTED_GROUPED_QUANTIZED_GRANS = [
    ScalingGranularity.ROWWISE,
    ScalingGranularity.TENSORWISE,
    ScalingGranularity.BLOCKWISE,
    ScalingGranularity.MX_BLOCKWISE,
]


def _pad_inner_dim(shape, align):
    """Pad the last dimension of *shape* to a multiple of *align*,
    mirroring the C++ ``cdiv(N, ALIGN) * ALIGN`` logic used by
    ``quantize_mxfp8_dual`` / ``quantize_mxfp4_dual``."""
    if len(shape) == 0:
        return shape
    # Tensorwise / rowwise paths do not require inner-dim padding.
    # Treat align<=1 as a no-op to avoid divide-by-zero for align==0.
    if align <= 1:
        return shape
    last = shape[-1]
    padded = (last + align - 1) // align * align
    if padded == last:
        return shape
    return (*shape[:-1], padded)


def _get_padding_align_size(tensor: QuantizedTensor):
    """Return the padding alignment for *tensor* based on its granularity."""
    assert isinstance(tensor, QuantizedTensor), "tensor must be a QuantizedTensor"
    if tensor._granularity == ScalingGranularity.TENSORWISE:
        # Report the pad alignment only when the buffer is actually padded, so unpadded stays 0.
        return 128 if tensor._data.size(-1) != tensor.size(-1) else 0
    if (
        tensor._granularity == ScalingGranularity.ROWWISE
        or tensor._granularity == ScalingGranularity.BLOCKWISE
    ):
        return 0
    else:
        if tensor._dest_dtype == float4_e2m1fn_x2:
            return MXFP4_PADDING_ALIGN_SIZE
        else:
            assert tensor._dest_dtype == float8_e4m3 or tensor._dest_dtype == float8_e5m2
            return MXFP8_PADDING_ALIGN_SIZE


def _get_packing_factor(tensor: QuantizedTensor):
    """fp4 packs 2 values per element; fp8 has 1 value per element."""
    assert isinstance(tensor, QuantizedTensor), "tensor must be a QuantizedTensor"
    if tensor._dest_dtype == float4_e2m1fn_x2:
        return 2
    return 1


def _normalize_axis(axis: Optional[int], ndim: int) -> Optional[int]:
    """Resolve a possibly-negative ``axis`` against ``ndim``.

    The wrapper APIs (``QuantizedTensor._quantize`` etc.) expose ``axis=-1`` /
    ``axis=-2`` so that 2D and 3D inputs share the same call sites
    (``-1`` = inner-K, ``-2`` = inner-M).  Several low-level kernels — most
    notably the C++ MXFP8/MXFP4 ones — strictly require a non-negative axis,
    so we normalise *before* dispatching downwards.
    """
    if axis is None:
        return None
    return axis if axis >= 0 else axis + ndim


def _compute_scale_shape(data_shape, block_size: int, packing_factor: int):
    """Derive the scale tensor shape from the data tensor shape.

    Per quantization.cpp (rowwise, no shuffle)::

        N_pad  = data_last_dim * packing_factor
        scale  = [*data_leading_dims, cdiv(N_pad, block_size)]
    """
    n_pad = data_shape[-1] * packing_factor
    scale_last = (n_pad + block_size - 1) // block_size
    return (*data_shape[:-1], scale_last)


def check_quantized_tensor(
    quantized_tensor: QuantizedTensor,
    config: Any,
    axis: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
) -> None:
    """Assert a QuantizedTensor's granularity / block_size (and optionally
    scaling recipes) match the given quant config.

    ``config`` is duck-typed: any object exposing ``granularity`` and
    ``block_size`` attributes (e.g. ``Float8QuantConfig`` / ``Float4QuantConfig``)
    is accepted.
    """
    assert quantized_tensor.granularity == config.granularity, (
        f"QuantizedTensor granularity {quantized_tensor.granularity} does not match config "
        f"granularity {config.granularity}"
    )
    assert quantized_tensor.block_size == config.block_size, (
        f"QuantizedTensor block_size {quantized_tensor.block_size} does not match config "
        f"block_size {config.block_size}"
    )
    if isinstance(config, Float4QuantConfig):
        assert quantized_tensor.scale_rounding_mode == config.scale_rounding_mode, (
            f"QuantizedTensor scale_rounding_mode {quantized_tensor.scale_rounding_mode} "
            f"does not match config scale_rounding_mode {config.scale_rounding_mode}"
        )

    if axis is not None:
        normalized_axis = _normalize_axis(axis, quantized_tensor.qdata.ndim)
        assert quantized_tensor.quantized_axis == normalized_axis, (
            f"QuantizedTensor quantized_axis {quantized_tensor.quantized_axis} does not match axis={normalized_axis}"
        )

    if scaling_recipe is not None:
        assert quantized_tensor.scaling_recipe == scaling_recipe, (
            f"QuantizedTensor scaling_recipe {quantized_tensor.scaling_recipe} does not match config "
            f"scaling_recipe {scaling_recipe}"
        )


class QuantizedTensor(torch.Tensor):
    """Wrapper subclass that carries low-precision quantized data, scale_inv."""

    @staticmethod
    def __new__(
        cls,
        data: torch.Tensor,
        scale_inv: Optional[torch.Tensor],
        *,
        shape: torch.Size,
        orig_dtype: torch.dtype,
        dest_dtype: torch.dtype,
        granularity: ScalingGranularity,
        orig_group_lens: Optional[torch.Tensor] = None,
        orig_group_offs: Optional[torch.Tensor] = None,
        group_lens: Optional[torch.Tensor] = None,
        group_offs: Optional[torch.Tensor] = None,
        is_grouped_tensor: bool = False,
        block_size: Optional[int] = None,
        scaling_recipe: Optional[ScalingRecipe] = None,
        scale_rounding_mode: int = 0,
        quantized_axis: Optional[int] = None,
        requires_grad: bool = False,
        k_blocked: bool = False,
    ):
        assert dest_dtype in _SUPPORTED_QUANTIZED_DTYPES, "Unsupported quantized dtype"
        assert data.is_contiguous(), "data must be contiguous"
        assert scale_inv.is_contiguous(), "scale_inv must be contiguous"

        self = torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            dtype=orig_dtype,
            layout=data.layout,
            requires_grad=requires_grad,
            device=data.device,
        )
        self._orig_dtype = orig_dtype
        self._dest_dtype = dest_dtype

        self._scaling_recipe = scaling_recipe
        self._granularity = granularity
        self._block_size = block_size
        self._scale_rounding_mode = scale_rounding_mode

        self._group_lens = group_lens
        self._group_offs = group_offs
        self._orig_group_lens = orig_group_lens
        self._orig_group_offs = orig_group_offs
        self._is_grouped_tensor = is_grouped_tensor
        self._quantized_axis = quantized_axis
        self._k_blocked = k_blocked

        self._data, self._scale_inv = data, scale_inv

        return self

    # ------------------------------------------------------------------
    # Factory: quantize a high-precision tensor and wrap the result.
    # ------------------------------------------------------------------
    @classmethod
    def quantize(
        cls,
        hp_tensor: Union[torch.Tensor, torch.nn.Parameter],
        dest_dtype: torch.dtype,
        granularity: ScalingGranularity,
        *,
        axis: Optional[int] = None,
        group_lens: Optional[torch.Tensor] = None,
        block_size: Optional[int] = None,
        scaling_recipe: Optional[ScalingRecipe] = None,
        scale_rounding_mode: int = 0,
        pad_align_last: int = 0,
        pad_align_penultimate: int = 0,
    ) -> "QuantizedTensor":
        """Quantize *hp_tensor* and return a ``QuantizedTensor`` wrapping it.

        ``pad_align_last`` / ``pad_align_penultimate`` are opt-in (default 0, off): when >0 the
        fp8 TENSORWISE cast zero-pads the last / penultimate dim to a multiple of 128 while the
        wrapper keeps the real ``shape``. Only grouped-GEMM weights request it.

        This is the standard way to construct a ``QuantizedTensor`` from a
        high-precision input.  Use ``__new__`` directly only when you already
        hold quantized buffers (e.g. inside a custom kernel's autograd
        Function output, de-serialisation, or wrapper-preserving views).
        """
        assert hp_tensor.ndim in (2, 3), f"data must be a 2D or 3D tensor, got {hp_tensor.ndim}D"
        assert dest_dtype in _SUPPORTED_QUANTIZED_DTYPES, "Unsupported quantized dtype"

        # NOTE: we treat grouped tensors as non-grouped tensors when granularity is TENSORWISE or ROWWISE.
        is_grouped_tensor = group_lens is not None
        if is_grouped_tensor:
            assert granularity in _SUPPORTED_GROUPED_QUANTIZED_GRANS, (
                f"Unsupported grouped granularity {granularity}"
            )
            assert hp_tensor.ndim == 2, (
                f"Grouped quantized tensor expects a 2D packed-M tensor, got {hp_tensor.ndim}D"
            )
            assert dest_dtype in _SUPPORTED_QUANTIZED_DTYPES, "Unsupported quantized dtype"
            # FP4 grouped activations are only supported under MX_BLOCKWISE.
            if dest_dtype == float4_e2m1fn_x2:
                assert granularity == ScalingGranularity.MX_BLOCKWISE, (
                    "FP4 grouped activations only support MX_BLOCKWISE granularity"
                )
            if granularity == ScalingGranularity.MX_BLOCKWISE:
                if dest_dtype == float4_e2m1fn_x2:
                    supported, reason = check_mxfp4_support()
                    assert block_size == MXFP4_BLOCK_SIZE, (
                        "block_size must be MXFP4_BLOCK_SIZE for MX_BLOCKWISE FP4 quantization"
                    )
                    assert supported, reason
                else:
                    assert dest_dtype in [
                        float8_e4m3,
                        float8_e5m2,
                    ], "Unsupported quantized dtype for MX_BLOCKWISE FP8 quantization"

                    supported, reason = check_mxfp8_support()
                    assert block_size == MXFP8_BLOCK_SIZE, (
                        "block_size must be MXFP8_BLOCK_SIZE for MX_BLOCKWISE FP8 quantization"
                    )
                    assert supported, reason
                assert scaling_recipe is not None, "scaling_recipe must be provided for grouped MX_BLOCKWISE"
            elif granularity == ScalingGranularity.BLOCKWISE:
                assert dest_dtype in [
                    float8_e4m3,
                    float8_e5m2,
                ], "Unsupported quantized dtype for grouped BLOCKWISE quantization"
                assert block_size is not None, "block_size must be provided for grouped BLOCKWISE"
        else:
            assert granularity in _SUPPORTED_QUANTIZED_GRANS, f"Unsupported granularity {granularity}"

            if granularity == ScalingGranularity.BLOCKWISE:
                assert dest_dtype in [
                    float8_e4m3,
                    float8_e5m2,
                ], "Unsupported quantized dtype for BLOCKWISE"
                assert block_size is not None, "block_size must be provided for BLOCKWISE"
            elif granularity == ScalingGranularity.MX_BLOCKWISE:
                assert dest_dtype in [
                    float8_e4m3,
                    float8_e5m2,
                    float4_e2m1fn_x2,
                ], "Unsupported quantized dtype for MX_BLOCKWISE"

                if dest_dtype == float4_e2m1fn_x2:
                    supported, reason = check_mxfp4_support()
                    assert supported, reason
                    assert block_size == MXFP4_BLOCK_SIZE, (
                        "block_size must be MXFP4_BLOCK_SIZE for MX_BLOCKWISE"
                    )
                elif dest_dtype in [float8_e4m3, float8_e5m2]:
                    supported, reason = check_mxfp8_support()
                    assert block_size == MXFP8_BLOCK_SIZE, (
                        "block_size must be MXFP8_BLOCK_SIZE for MX_BLOCKWISE"
                    )
                    assert supported, reason

                assert scaling_recipe is not None, "scaling_recipe must be provided for MX_BLOCKWISE"

        if granularity != ScalingGranularity.TENSORWISE:
            assert axis is not None, "axis must be provided for non-TENSORWISE granularity"

        padded_group_lens = padded_group_offs = None
        orig_group_lens = orig_group_offs = None
        if is_grouped_tensor:
            assert group_lens is not None, "group_lens must be provided for grouped tensors"
            assert group_lens.is_cuda, "group_lens must be on CUDA"

            from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
                group_offs_from_lens,
            )

            if granularity in [
                ScalingGranularity.TENSORWISE,
                ScalingGranularity.ROWWISE,
            ]:
                # NOTE: we treat grouped tensors as non-grouped tensors when granularity is TENSORWISE or ROWWISE.
                orig_group_lens = padded_group_lens = group_lens
                orig_group_offs = padded_group_offs = group_offs_from_lens(group_lens)

                data, scale_inv = cls._quantize(
                    hp_tensor,
                    dest_dtype,
                    granularity,
                    block_size=block_size,
                    axis=axis,
                    scaling_recipe=scaling_recipe,
                    scale_rounding_mode=scale_rounding_mode,
                    pad_align_last=pad_align_last,
                    pad_align_penultimate=pad_align_penultimate,
                )
            else:
                orig_group_lens = group_lens
                orig_group_offs = group_offs_from_lens(group_lens)

                data, scale_inv, padded_group_lens, padded_group_offs = cls._grouped_quantize(
                    hp_tensor,
                    dest_dtype,
                    granularity,
                    group_lens=orig_group_lens,
                    group_offs=orig_group_offs,
                    block_size=block_size,
                    axis=axis,
                    scaling_recipe=scaling_recipe,
                    scale_rounding_mode=scale_rounding_mode,
                )
        else:
            data, scale_inv = cls._quantize(
                hp_tensor,
                dest_dtype,
                granularity,
                block_size=block_size,
                axis=axis,
                scaling_recipe=scaling_recipe,
                scale_rounding_mode=scale_rounding_mode,
                pad_align_last=pad_align_last,
                pad_align_penultimate=pad_align_penultimate,
            )

        return cls(
            data,
            scale_inv,
            # NOTE: quantize will do padding internally
            # To keep original shape here is to workaround autograd issues.
            shape=hp_tensor.size(),
            orig_dtype=hp_tensor.dtype,
            dest_dtype=dest_dtype,
            granularity=granularity,
            block_size=block_size,
            scaling_recipe=scaling_recipe,
            scale_rounding_mode=scale_rounding_mode,
            requires_grad=hp_tensor.requires_grad,
            quantized_axis=axis,
            orig_group_lens=orig_group_lens,
            orig_group_offs=orig_group_offs,
            group_lens=padded_group_lens,
            group_offs=padded_group_offs,
            is_grouped_tensor=is_grouped_tensor,
        )

    @classmethod
    @torch.no_grad()
    def _quantize(
        cls,
        data: torch.Tensor,
        dest_dtype: torch.dtype,
        granularity: ScalingGranularity,
        block_size: Optional[int] = None,
        axis: Optional[int] = None,
        scaling_recipe: Optional[ScalingRecipe] = None,
        scale_rounding_mode: int = 0,
        pad_align_last: int = 0,
        pad_align_penultimate: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from primus_turbo.pytorch.ops.quantization import quantize_fp4, quantize_fp8

        axis = _normalize_axis(axis, data.ndim)

        if dest_dtype in [float8_e4m3, float8_e5m2]:
            data_, scale_inv = quantize_fp8(
                data,
                dest_dtype,
                granularity,
                block_size=block_size,
                axis=axis,
                scaling_recipe=scaling_recipe,
                pad_align_last=pad_align_last,
                pad_align_penultimate=pad_align_penultimate,
            )
            return data_, scale_inv
        else:
            assert dest_dtype == float4_e2m1fn_x2
            assert granularity == ScalingGranularity.MX_BLOCKWISE

            data_, scale_inv = quantize_fp4(
                data,
                dest_dtype,
                granularity,
                block_size=block_size,
                axis=axis,
                scaling_recipe=scaling_recipe,
                scale_rounding_mode=scale_rounding_mode,
            )
            return data_, scale_inv

    @classmethod
    @torch.no_grad()
    def _grouped_quantize(
        cls,
        data: torch.Tensor,
        dest_dtype: torch.dtype,
        granularity: ScalingGranularity,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        block_size: Optional[int] = None,
        axis: Optional[int] = None,
        scaling_recipe: Optional[ScalingRecipe] = None,
        scale_rounding_mode: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from primus_turbo.pytorch.ops.quantization import (
            grouped_quantize_fp4,
            grouped_quantize_fp8,
        )

        axis = _normalize_axis(axis, data.ndim)

        if dest_dtype in [float8_e4m3, float8_e5m2]:
            data_, scale_inv, group_lens_padded, group_offs_padded = grouped_quantize_fp8(
                data,
                dest_dtype,
                granularity,
                group_lens=group_lens,
                group_offs=group_offs,
                block_size=block_size,
                axis=axis,
                scaling_recipe=scaling_recipe,
            )
            return data_, scale_inv, group_lens_padded, group_offs_padded

        if dest_dtype == float4_e2m1fn_x2:
            data_, scale_inv, group_lens_padded, group_offs_padded = grouped_quantize_fp4(
                data,
                dest_dtype,
                granularity,
                group_lens=group_lens,
                group_offs=group_offs,
                block_size=block_size,
                axis=axis,
                scaling_recipe=scaling_recipe,
                scale_rounding_mode=scale_rounding_mode,
            )
            return data_, scale_inv, group_lens_padded, group_offs_padded

        raise ValueError(f"Unsupported dtype {dest_dtype} for grouped quantization")

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------
    @property
    def qdata(self) -> torch.Tensor:
        """Quantized inner data buffer."""
        assert self._data is not None, "qdata is None. Please call quantize() to quantize the data."

        return self._data

    @property
    def scale_inv(self) -> torch.Tensor:
        assert self._scale_inv is not None, "scale_inv is None. Please call quantize() to quantize the data."

        return self._scale_inv

    @property
    def group_lens(self) -> torch.Tensor:
        """Padded per-group row counts used by the quantized layout."""
        assert self._is_grouped_tensor, "This is not a grouped tensor."

        return self._group_lens

    @property
    def group_offs(self) -> torch.Tensor:
        """Padded prefix-sum offsets into the quantized M axis."""
        assert self._is_grouped_tensor, "This is not a grouped tensor."

        return self._group_offs

    @property
    def dtype(self) -> torch.dtype:  # type: ignore[override]
        return self._orig_dtype

    @property
    def real_dtype(self) -> torch.dtype:
        return self._data.dtype

    @property
    def granularity(self) -> ScalingGranularity:
        return self._granularity

    @property
    def block_size(self) -> Union[int, None]:
        return self._block_size

    @property
    def scaling_recipe(self) -> ScalingRecipe:
        return self._scaling_recipe

    @property
    def scale_rounding_mode(self) -> int:
        return self._scale_rounding_mode

    @property
    def quantized_axis(self) -> int:
        return _normalize_axis(self._quantized_axis, self._data.ndim)

    @property
    def k_blocked(self) -> bool:
        """``qdata`` keeps its [..., rows, cols] shape, but each [rows, cols] slab is stored
        [cols / 128, rows, 128]. Only the FlyDSL MXFP8 grouped GEMM reads it this way."""
        return self._k_blocked

    def _row_major_data(self) -> torch.Tensor:
        if not self._k_blocked:
            return self._data
        *lead, rows, cols = self._data.shape
        return self._data.view(*lead, cols // 128, rows, 128).transpose(-3, -2).reshape(*lead, rows, cols)

    @torch.no_grad()
    def _grouped_dequantize(self) -> torch.Tensor:
        from primus_turbo.pytorch.ops.quantization import (
            grouped_dequantize_fp4,
            grouped_dequantize_fp8,
        )

        axis = _normalize_axis(self._quantized_axis, self._data.ndim)

        if self._dest_dtype == float4_e2m1fn_x2:
            assert self._granularity == ScalingGranularity.MX_BLOCKWISE, (
                "Grouped dequantization is only supported for MX_BLOCKWISE FP4"
            )
            return grouped_dequantize_fp4(
                self._data,
                self._orig_dtype,
                self._granularity,
                block_size=self._block_size,
                axis=axis,
                scale_inv=self._scale_inv,
                scaling_recipe=self._scaling_recipe,
            )

        if self._dest_dtype in [float8_e4m3, float8_e5m2]:
            assert self._granularity in (
                ScalingGranularity.MX_BLOCKWISE,
                ScalingGranularity.BLOCKWISE,
            ), "Grouped dequantization is only supported for MX_BLOCKWISE / BLOCKWISE FP8"
            assert self._group_lens is not None, "group_lens is missing"
            assert self._group_offs is not None, "group_offs is missing"
            assert self._orig_group_offs is not None, "orig_group_offs is missing"
            out = grouped_dequantize_fp8(
                self._data,
                self._orig_dtype,
                self._granularity,
                self._orig_group_offs,
                self._group_offs,
                block_size=self._block_size,
                axis=axis,
                scale_inv=self._scale_inv,
                scaling_recipe=self._scaling_recipe,
                total_M=self.shape[0],  # original shape
            )
        else:
            raise ValueError(f"Grouped dequantization is not supported for dtype {self._dest_dtype}")

        return out

    @torch.no_grad()
    def _dequantize(self) -> torch.Tensor:
        from primus_turbo.pytorch.ops.quantization import (
            dequantize_fp4,
            dequantize_fp8,
        )

        axis = _normalize_axis(self._quantized_axis, self._data.ndim)

        if self._dest_dtype in [float8_e4m3, float8_e5m2]:
            out = dequantize_fp8(
                self._row_major_data(),
                self._orig_dtype,
                self._granularity,
                block_size=self._block_size,
                axis=axis,
                scale_inv=self._scale_inv,
                scaling_recipe=self._scaling_recipe,
            )
        elif self._dest_dtype == float4_e2m1fn_x2:
            out = dequantize_fp4(
                self._data,
                self._orig_dtype,
                self._granularity,
                block_size=self._block_size,
                axis=axis,
                scale_inv=self._scale_inv,
                scaling_recipe=self._scaling_recipe,
            )
        else:
            raise AssertionError("Unsupported dtype")

        return out

    def dequantize(self) -> torch.Tensor:
        """Dequantize back to the original high-precision dtype."""

        if self._is_grouped_tensor:
            # NOTE: we treat grouped tensors as non-grouped tensors when granularity is TENSORWISE or ROWWISE.
            if self._granularity in [ScalingGranularity.TENSORWISE, ScalingGranularity.ROWWISE]:
                out = self._dequantize()
            else:
                out = self._grouped_dequantize()
        else:
            out = self._dequantize()

        # TODO(ruibin): fused unpad in dequantize kernel
        # Narrow both padded dims (last=K, penultimate=weight N) back to real; no-op copy if unpadded.
        if out.ndim == 2:
            out = out[:, : self.size(-1)]
            if out.size(-2) != self.size(-2):
                out = out[: self.size(-2), :]
            out = out.contiguous()
        elif out.ndim == 3:
            out = out[:, :, : self.size(-1)]
            if out.size(-2) != self.size(-2):
                out = out[:, : self.size(-2), :]
            out = out.contiguous()
        else:
            raise AssertionError("Unsupported ndim")

        return out

    # ------------------------------------------------------------------
    # Serialisation (torch.compile / FSDP)
    # ------------------------------------------------------------------
    def __tensor_flatten__(self):
        tensors = {"_data": self._data, "_scale_inv": self._scale_inv}
        if self._orig_group_lens is not None:
            tensors["_orig_group_lens"] = self._orig_group_lens
        if self._orig_group_offs is not None:
            tensors["_orig_group_offs"] = self._orig_group_offs
        if self._group_lens is not None:
            tensors["_group_lens"] = self._group_lens
        if self._group_offs is not None:
            tensors["_group_offs"] = self._group_offs
        metadata = {
            "_orig_dtype": self._orig_dtype,
            "_dest_dtype": self._dest_dtype,
            "_granularity": self._granularity,
            "_block_size": self._block_size,
            "_scaling_recipe": self._scaling_recipe,
            "_scale_rounding_mode": self._scale_rounding_mode,
            "_is_grouped_tensor": self._is_grouped_tensor,
            "_quantized_axis": self._quantized_axis,
            "_k_blocked": self._k_blocked,
        }
        return list(tensors.keys()), metadata

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        # ``outer_stride`` is provided by PyTorch wrapper-subclass unflatten
        # hooks (e.g. FSDP / torch.compile rebuild paths).
        _ = outer_stride
        return QuantizedTensor(
            inner_tensors["_data"],
            inner_tensors["_scale_inv"],
            shape=outer_size,
            orig_dtype=metadata["_orig_dtype"],
            dest_dtype=metadata["_dest_dtype"],
            granularity=metadata["_granularity"],
            block_size=metadata["_block_size"],
            scaling_recipe=metadata["_scaling_recipe"],
            scale_rounding_mode=metadata.get("_scale_rounding_mode", 0),
            orig_group_lens=inner_tensors.get("_orig_group_lens"),
            orig_group_offs=inner_tensors.get("_orig_group_offs"),
            group_lens=inner_tensors.get("_group_lens"),
            group_offs=inner_tensors.get("_group_offs"),
            is_grouped_tensor=metadata["_is_grouped_tensor"],
            quantized_axis=metadata.get("_quantized_axis"),
            k_blocked=metadata.get("_k_blocked", False),
        )

    # ------------------------------------------------------------------
    # View / reshape helpers
    # ------------------------------------------------------------------
    @classmethod
    def _make_like(
        cls,
        tensor: "QuantizedTensor",
        *,
        data: torch.Tensor,
        scale_inv: torch.Tensor,
        shape: torch.Size,
    ) -> "QuantizedTensor":
        """Construct a new ``QuantizedTensor`` sharing metadata with *tensor*
        but using the supplied *data*, *scale_inv* and *shape*.  Used by
        view / reshape dispatch to avoid a dequantize round-trip.

        Grouped metadata (``orig_group_lens`` / ``orig_group_offs`` /
        ``group_lens`` / ``group_offs`` / ``is_grouped_tensor``) is propagated
        unchanged so packed-M views/reshapes retain their grouped identity.
        """
        return cls(
            data,
            scale_inv,
            shape=shape,
            orig_dtype=tensor._orig_dtype,
            dest_dtype=tensor._dest_dtype,
            granularity=tensor._granularity,
            block_size=tensor._block_size,
            scaling_recipe=tensor._scaling_recipe,
            scale_rounding_mode=tensor._scale_rounding_mode,
            orig_group_lens=tensor._orig_group_lens,
            orig_group_offs=tensor._orig_group_offs,
            group_lens=tensor._group_lens,
            group_offs=tensor._group_offs,
            is_grouped_tensor=tensor._is_grouped_tensor,
            quantized_axis=tensor._quantized_axis,
            requires_grad=data.requires_grad,
            k_blocked=tensor._k_blocked,
        )

    @staticmethod
    def _view_data_and_scale_inv(tensor: QuantizedTensor, target_shape: torch.Size, op: Callable):
        """Apply *op* (``view`` or ``reshape``) to ``_data``, ``_scale_inv``"""
        assert len(target_shape) == tensor.qdata.ndim

        out_shape = torch.Size(target_shape)
        wrapper_shape = tensor.shape

        if out_shape == wrapper_shape:
            return tensor._data, tensor._scale_inv, out_shape

        assert not tensor._k_blocked, "a K-blocked QuantizedTensor cannot be viewed or reshaped"
        recipe = tensor._scaling_recipe
        assert not (
            recipe is not None
            and (recipe.shuffle_scale or recipe.shuffle_out)
            and tensor._dest_dtype in (float8_e4m3, float8_e5m2)
            and is_gfx1250()
        ), "an MXFP8 QuantizedTensor in gfx1250's MX GEMM layout cannot be viewed or reshaped"
        align = _get_padding_align_size(tensor)
        padded_target_shape = _pad_inner_dim(target_shape, align)

        packing = _get_packing_factor(tensor)
        assert padded_target_shape[-1] % packing == 0, (
            f"padded inner dim {padded_target_shape[-1]} must be divisible by packing factor {packing}"
        )
        data_target_shape = (
            *padded_target_shape[:-1],
            padded_target_shape[-1] // packing,
        )

        out_data = op(tensor._data, *data_target_shape)

        out_scale_inv = tensor._scale_inv
        if tensor._granularity == ScalingGranularity.MX_BLOCKWISE and tensor._scale_inv is not None:
            block_size = tensor._block_size
            scale_target_shape = _compute_scale_shape(data_target_shape, block_size, packing)
            out_scale_inv = op(tensor._scale_inv, *scale_target_shape)

        return out_data, out_scale_inv, out_shape

    def view(self, *shape) -> "QuantizedTensor":
        """View without dequantizing (autograd-aware)."""
        return _ViewFunc.apply(self, shape)

    def reshape(self, *shape) -> "QuantizedTensor":
        """Reshape without dequantizing (autograd-aware)."""
        return _ReshapeFunc.apply(self, shape)

    @classmethod
    def _transpose(cls, tensor: "QuantizedTensor", dim0: int, dim1: int) -> "QuantizedTensor":
        """Return the transpose of *tensor* as a ``QuantizedTensor``.

        * TENSORWISE: the scale is a single scalar, so the transpose is exact -
          we just transpose the quantized buffer (no dequantize round-trip).
        * ROWWISE / MX_BLOCKWISE: per-row / per-block scales do not transpose
          trivially (a scaled row becomes a column), so we dequantize and then
          re-quantize the transposed tensor into the (colwise) layout.
        """
        ndim = tensor.dim()
        d0 = dim0 if dim0 >= 0 else dim0 + ndim
        d1 = dim1 if dim1 >= 0 else dim1 + ndim
        if d0 == d1:
            return cls._make_like(tensor, data=tensor._data, scale_inv=tensor._scale_inv, shape=tensor.shape)

        assert not tensor._is_grouped_tensor, "transpose is not supported for grouped QuantizedTensor"

        new_shape = list(tensor.shape)
        new_shape[d0], new_shape[d1] = new_shape[d1], new_shape[d0]
        new_shape = torch.Size(new_shape)

        if tensor._granularity == ScalingGranularity.TENSORWISE:
            new_data = torch.ops.primus_turbo_cpp_extension.transpose_2d(tensor._data.contiguous(), d0, d1)
            return cls._make_like(tensor, data=new_data, scale_inv=tensor._scale_inv, shape=new_shape)

        # Rowwise / MX blockwise: dequantize -> transpose -> re-quantize colwise.
        hp_t = tensor.dequantize()
        return cls.quantize(
            hp_t,
            tensor._dest_dtype,
            tensor._granularity,
            axis=-2,
            block_size=tensor._block_size,
            scaling_recipe=tensor._scaling_recipe,
            scale_rounding_mode=tensor._scale_rounding_mode,
        )

    # ------------------------------------------------------------------
    # Dispatch hooks
    # ------------------------------------------------------------------
    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default):
            tensor = args[0]
            if isinstance(tensor, QuantizedTensor):
                out_data, out_sinv, out_shape = cls._view_data_and_scale_inv(
                    tensor, args[1], torch.Tensor.view
                )
                return cls._make_like(
                    tensor,
                    data=out_data,
                    scale_inv=out_sinv,
                    shape=out_shape,
                )

        if func == torch.ops.aten.reshape.default:
            tensor = args[0]
            if isinstance(tensor, QuantizedTensor):
                out_data, out_sinv, out_shape = cls._view_data_and_scale_inv(
                    tensor, args[1], torch.Tensor.reshape
                )
                return cls._make_like(
                    tensor,
                    data=out_data,
                    scale_inv=out_sinv,
                    shape=out_shape,
                )

        if func == torch.ops.aten.select.int:
            tensor = args[0]
            if isinstance(tensor, QuantizedTensor):
                return func(tensor._row_major_data(), *args[1:], **(kwargs or {}))

        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            tensor = args[0]
            if isinstance(tensor, QuantizedTensor):
                return cls._make_like(
                    tensor,
                    data=tensor._data.detach(),
                    scale_inv=tensor._scale_inv.detach(),
                    shape=tensor.shape,
                )

        if func in (torch.ops.aten.t.default, torch.ops.aten.transpose.int):
            tensor = args[0]
            if isinstance(tensor, QuantizedTensor):
                if func is torch.ops.aten.t.default:
                    assert tensor.dim() == 2, "t() expects a 2D QuantizedTensor"
                    dim0, dim1 = 0, 1
                else:
                    dim0, dim1 = args[1], args[2]
                return cls._transpose(tensor, dim0, dim1)

        raise NotImplementedError(f"Unsupported dispatch: {func}")

    __torch_function__ = torch._C._disabled_torch_function_impl


class _ViewFunc(torch.autograd.Function):
    """View a QuantizedTensor without dequantizing."""

    @staticmethod
    def forward(ctx, tensor: QuantizedTensor, shape: Tuple[int, ...]) -> QuantizedTensor:
        ctx.shape = tensor.shape
        out_data, out_sinv, out_shape = QuantizedTensor._view_data_and_scale_inv(
            tensor, shape, torch.Tensor.view
        )
        # ``_make_like`` propagates all wrapper metadata (including grouped
        # fields ``group_lens`` / ``group_offs`` / ``is_grouped_tensor``), so
        # packed-M wrappers keep their grouped identity through the view.
        return type(tensor)._make_like(
            tensor,
            data=out_data,
            scale_inv=out_sinv,
            shape=out_shape,
        )

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> Tuple[Optional[torch.Tensor], None]:
        return grad.reshape(ctx.shape), None


class _ReshapeFunc(torch.autograd.Function):
    """Reshape a QuantizedTensor without dequantizing."""

    @staticmethod
    def forward(ctx, tensor: QuantizedTensor, shape: Tuple[int, ...]) -> QuantizedTensor:
        ctx.shape = tensor.shape
        out_data, out_sinv, out_shape = QuantizedTensor._view_data_and_scale_inv(
            tensor, shape, torch.Tensor.reshape
        )
        # See ``_ViewFunc.forward`` — ``_make_like`` preserves grouped metadata.
        return type(tensor)._make_like(
            tensor,
            data=out_data,
            scale_inv=out_sinv,
            shape=out_shape,
        )

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> Tuple[Optional[torch.Tensor], None]:
        return grad.reshape(ctx.shape), None


class QuantizedTensorPair(NamedTuple):
    """
    Wrapper for quantized tensors.

    Args:
        data: Row-wise quantized tensor.
        data_t: Column-wise quantized tensor.
    """

    data: QuantizedTensor
    data_t: Optional[QuantizedTensor] = None


def _mxfp8_expert_weight_k_blocked(weight, dest_dtype, quant_config, need_weight_transpose_cache) -> bool:
    """Whether ``create_quantized_weight`` emits this expert weight K-blocked. Both of its
    operands are then B of the FlyDSL MXFP8 grouped NT GEMM (gfx950), which contracts over
    256 and up; the one-launch dual quant that writes the layout takes a 16-bit input. A
    user-forced grouped GEMM backend other than FlyDSL cannot read the layout."""
    from primus_turbo.pytorch.core.backend import (
        BackendType,
        GlobalBackendManager,
        PrecisionType,
    )
    from primus_turbo.pytorch.core.utils import is_gfx950

    if not (
        need_weight_transpose_cache
        and isinstance(quant_config, Float8QuantConfig)
        and quant_config.granularity == ScalingGranularity.MX_BLOCKWISE
        and dest_dtype in (float8_e4m3, float8_e5m2)
        and weight.ndim == 3
        and weight.is_cuda
        and weight.dtype in (torch.bfloat16, torch.float16)
        and min(weight.shape[-2:]) > 128
        and weight.shape[-2] % MXFP8_BLOCK_SIZE == 0
        and weight.shape[-1] % MXFP8_BLOCK_SIZE == 0
        and is_gfx950()
    ):
        return False
    user = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.FP8)
    return user is None or user.backend in (None, BackendType.FLYDSL)


def _create_mxfp8_weight_gfx1250(weight, dest_dtype, quant_config, need_weight_transpose_cache):
    """``create_quantized_weight`` for an MXFP8 weight on gfx1250. Write the requested copies in the MX GEMM
    layout from one read of the weight (32x32 blocks: W and Wᵀ share their scales). Return None for
    a grouped (3-D) weight the FlyDSL MX GEMMs do not take: ``grouped_gemm_fp8`` reads the generic copies then."""
    from primus_turbo.pytorch.ops.quantization import quantize_fp8, quantize_fp8_with_trans
    from primus_turbo.pytorch.ops.utils import _mx1250_transpose_shape, mx1250_recipes

    who, dense = "create_quantized_weight", weight.dim() == 2
    recipes = mx1250_recipes(who, quant_config, torch.bfloat16, None, None, weight, strict=dense)
    if recipes is None:
        return None
    recipe = recipes[2]
    with torch.no_grad():
        if not need_weight_transpose_cache and _mx1250_transpose_shape(weight.shape):
            row, row_scale = quantize_fp8(
                weight.detach(),
                dest_dtype,
                quant_config.granularity,
                block_size=quant_config.block_size,
                axis=weight.ndim - 1,
                scaling_recipe=recipe,
            )
        else:
            row, row_scale, col, col_scale = quantize_fp8_with_trans(
                weight.detach(),
                dest_dtype,
                quant_config.granularity,
                block_size=quant_config.block_size,
                scaling_recipe=recipe,
                scaling_recipe_for_trans=recipe,
            )
    meta = dict(
        shape=weight.size(),
        orig_dtype=weight.dtype,
        dest_dtype=dest_dtype,
        granularity=quant_config.granularity,
        block_size=quant_config.block_size,
        scaling_recipe=recipe,
        requires_grad=weight.requires_grad,
    )
    quantized_weight = QuantizedTensor(row, row_scale, quantized_axis=-1, **meta)
    if not need_weight_transpose_cache:
        return quantized_weight, None
    return quantized_weight, QuantizedTensor(col, col_scale, quantized_axis=-2, **meta)


def create_quantized_weight(
    weight,
    dest_dtype: torch.dtype,
    quant_config: Union[Float4QuantConfig, Float8QuantConfig],
    need_weight_transpose_cache: bool = False,
) -> Tuple[QuantizedTensor, Optional[QuantizedTensor]]:
    def _weight_scaling_recipe(quant_config: Union[Float4QuantConfig, Float8QuantConfig]) -> ScalingRecipe:
        if isinstance(quant_config, Float4QuantConfig):
            weight_scaling_recipe = ScalingRecipe(
                use_2d_block=True,
                shuffle_scale=quant_config.use_preshuffle,
                shuffle_out=quant_config.use_preshuffle,
            )

        if isinstance(quant_config, Float8QuantConfig):
            if quant_config.granularity in [ScalingGranularity.BLOCKWISE, ScalingGranularity.MX_BLOCKWISE]:
                weight_scaling_recipe = ScalingRecipe(use_2d_block=True)
            else:
                weight_scaling_recipe = ScalingRecipe()

        return weight_scaling_recipe

    if _mxfp8_expert_weight_k_blocked(weight, dest_dtype, quant_config, need_weight_transpose_cache):
        from primus_turbo.flydsl.quantization.mxfp8_quant_flydsl import (
            quant_mxfp8_raw_batched,
        )

        with torch.no_grad():
            row, row_scale, col, col_scale = quant_mxfp8_raw_batched(
                weight.detach().contiguous(), dest_dtype, row_2d=True, col_2d=True, kblk=True
            )
        meta = dict(
            shape=weight.size(),
            orig_dtype=weight.dtype,
            dest_dtype=dest_dtype,
            granularity=quant_config.granularity,
            block_size=quant_config.block_size,
            scaling_recipe=_weight_scaling_recipe(quant_config),
            requires_grad=weight.requires_grad,
            k_blocked=True,
        )
        return (
            QuantizedTensor(row, row_scale, quantized_axis=-1, **meta),
            QuantizedTensor(col, col_scale, quantized_axis=-2, **meta),
        )

    if (
        isinstance(quant_config, Float8QuantConfig)
        and quant_config.granularity == ScalingGranularity.MX_BLOCKWISE
        and weight.dim() in (2, 3)
        and is_gfx1250()
    ):
        pair = _create_mxfp8_weight_gfx1250(weight, dest_dtype, quant_config, need_weight_transpose_cache)
        if pair is not None:
            return pair

    scale_rounding_mode = (
        quant_config.scale_rounding_mode if isinstance(quant_config, Float4QuantConfig) else 0
    )
    quantized_weight = QuantizedTensor.quantize(
        weight,
        dest_dtype=dest_dtype,
        granularity=quant_config.granularity,
        block_size=quant_config.block_size,
        scaling_recipe=_weight_scaling_recipe(quant_config),
        scale_rounding_mode=scale_rounding_mode,
        axis=-1,
    )

    quantized_weight_t = None
    if need_weight_transpose_cache:
        granularity = quant_config.granularity
        if granularity == ScalingGranularity.TENSORWISE:
            quantized_weight_t = quantized_weight.transpose(-2, -1)
        elif granularity == ScalingGranularity.ROWWISE:
            # NOTE: rowwise quantization not support transpose, so we need to quantize the transposed weight manually.
            quantized_weight_t = QuantizedTensor.quantize(
                torch.ops.primus_turbo_cpp_extension.transpose_2d(weight.contiguous(), -2, -1),
                dest_dtype=dest_dtype,
                granularity=quant_config.granularity,
                block_size=quant_config.block_size,
                scaling_recipe=_weight_scaling_recipe(quant_config),
                scale_rounding_mode=scale_rounding_mode,
                axis=-2,
            )
        elif granularity in [ScalingGranularity.BLOCKWISE, ScalingGranularity.MX_BLOCKWISE]:
            quantized_weight_t = QuantizedTensor.quantize(
                weight,
                dest_dtype=dest_dtype,
                granularity=quant_config.granularity,
                block_size=quant_config.block_size,
                scaling_recipe=_weight_scaling_recipe(quant_config),
                scale_rounding_mode=scale_rounding_mode,
                # axis=-2 means quant weight along axis 2 which will get a transposed quantized weight.
                axis=-2,
            )
        else:
            raise ValueError(f"Unsupported granularity: {granularity}")

    return quantized_weight, quantized_weight_t
