###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import dataclasses
from typing import Optional

import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling, DelayedScalingState
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    ScalingStrategy,
)
from primus_turbo.pytorch.ops.gemm_fp8 import gemm_fp8

__all__ = ["Float8Linear"]


class Float8Linear(torch.nn.Linear):
    """
    Linear layer with FP8 quantization.

    Supports multiple quantization granularities: TENSORWISE, ROWWISE, BLOCKWISE, MX_BLOCKWISE.

    Args:
        in_features: Input feature dimension
        out_features: Output feature dimension
        bias: Whether to include bias term (default: True)
        config: Float8QuantConfig for quantization settings (default: TENSORWISE)
        delayed_scaling: The ``DelayedScaling`` recipe that updates this layer's scales, required
            with a ``ScalingStrategy.DELAYED`` config and rejected otherwise. The layer's
            ``scaling_state`` lives on its weight's device and moves with it. Eval-mode forwards
            cast dynamically and leave the state alone.
        **kwargs: Additional args passed to torch.nn.Linear (device, dtype, etc.)

    Examples:
        >>> # Default tensorwise quantization
        >>> linear = Float8Linear(512, 256)
        >>>
        >>> # Custom config
        >>> config = Float8QuantConfig(granularity=ScalingGranularity.BLOCKWISE, block_size=128)
        >>> linear = Float8Linear(512, 256, config=config)
        >>>
        >>> # Delayed tensorwise scaling: call recipe.step() once per optimizer step
        >>> recipe = DelayedScaling()
        >>> config = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
        >>> linear = Float8Linear(512, 256, config=config, delayed_scaling=recipe)
        >>>
        >>> # Convert from existing Linear (in-place)
        >>> fp8_linear = Float8Linear.from_float(torch_linear, config)
        >>>
        >>> # Convert without modifying original
        >>> fp8_linear = Float8Linear.from_float(torch_linear, config, inplace=False)
    """

    # For modules that did not run __init__: swapped in by other code, or pickled before delayed scaling.
    scaling_state: Optional[DelayedScalingState] = None
    _eval_config: Optional[Float8QuantConfig] = None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: Optional[Float8QuantConfig] = None,
        delayed_scaling: Optional[DelayedScaling] = None,
        **kwargs,
    ):
        super().__init__(in_features, out_features, bias, **kwargs)
        if config is None:
            config = Float8QuantConfig(granularity=ScalingGranularity.TENSORWISE)
        self._set_config(config, delayed_scaling)

    @property
    def config(self) -> Float8QuantConfig:
        """The quantization config. Assigning one validates it again: a delayed layer keeps its
        recipe and gets a new state made for the new config."""
        return self._config

    @config.setter
    def config(self, config: Float8QuantConfig) -> None:
        state = self.scaling_state
        recipe = state._recipe() if state is not None and state._recipe is not None else None
        self._set_config(config, recipe if config.strategy == ScalingStrategy.DELAYED else None)

    def _set_config(self, config: Float8QuantConfig, delayed_scaling: Optional[DelayedScaling]) -> None:
        if config.granularity == ScalingGranularity.TENSORWISE and config.mxfp4_backward():
            raise ValueError(
                "Float8Linear does not take a TENSORWISE config with an E2M1_X2 dgrad_format / wgrad_format (the FP8 "
                "forward with an MXFP4 H16 backward): it makes a plain DelayedScalingState, which also holds an "
                "output-gradient slot that this backward never records, and it evaluates with a DYNAMIC copy of the "
                "config, which Float8QuantConfig refuses (a TENSORWISE MXFP4 backward needs DELAYED). Call gemm_fp8 "
                "with a ForwardDelayedScalingState instead "
                "(primus_turbo.pytorch.core.make_forward_state(recipe, config, device) as scaling_state)."
            )
        delayed = config.strategy == ScalingStrategy.DELAYED
        if delayed != (delayed_scaling is not None):
            raise ValueError(
                "Float8Linear takes a delayed_scaling recipe with a ScalingStrategy.DELAYED config "
                f"and only then, got strategy={config.strategy}"
            )
        self._config = config
        self.scaling_state = delayed_scaling.make_state(config, self.weight.device) if delayed else None
        self._eval_config = dataclasses.replace(config, strategy=ScalingStrategy.DYNAMIC) if delayed else None

    def __setstate__(self, state):
        # A Float8Linear pickled before ``config`` became a property holds it under that name.
        if "config" in state and "_config" not in state:
            state = dict(state)
            state["_config"] = state.pop("config")
        super().__setstate__(state)

    def _apply(self, fn, recurse=True):
        module = super()._apply(fn, recurse)
        if getattr(self, "scaling_state", None) is not None:
            self.scaling_state.to(self.weight.device)
        return module

    def forward(self, x):
        flatten_shapes = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)

        if self.scaling_state is not None and self.training:
            out_2d = gemm_fp8(
                x_2d,
                self.weight,
                trans_a=False,
                trans_b=True,
                out_dtype=x.dtype,
                config=self.config,
                scaling_state=self.scaling_state,
            )
        else:
            config = self.config if self.scaling_state is None else self._eval_config
            out_2d = gemm_fp8(
                x_2d, self.weight, trans_a=False, trans_b=True, out_dtype=x.dtype, config=config
            )

        if self.bias is not None:
            out_2d = out_2d + self.bias

        return out_2d.view(*flatten_shapes, self.out_features)

    @classmethod
    @torch.no_grad()
    def from_float(
        cls,
        mod: torch.nn.Linear,
        config: Optional[Float8QuantConfig] = None,
        inplace: bool = True,
        delayed_scaling: Optional[DelayedScaling] = None,
    ):
        """
        Convert a torch.nn.Linear module to Float8Linear.

        Args:
            mod: The Linear module to convert
            config: FP8 quantization config (default: TENSORWISE)
            inplace: If True, modify mod in-place; if False, create new module (default: True)
            delayed_scaling: The recipe for a ``ScalingStrategy.DELAYED`` config (default: None)

        Returns:
            Float8Linear: The converted module
        """
        assert isinstance(mod, torch.nn.Linear), f"Expected torch.nn.Linear, got {type(mod)}"

        if config is None:
            config = Float8QuantConfig(granularity=ScalingGranularity.TENSORWISE)

        if inplace:
            # Validate before changing the class, so a mismatched config and recipe leave a Linear.
            Float8Linear._set_config(mod, config, delayed_scaling)
            mod.__class__ = Float8Linear
            return mod
        else:
            # Create new module
            fp8_linear = cls(
                mod.in_features,
                mod.out_features,
                bias=mod.bias is not None,
                config=config,
                delayed_scaling=delayed_scaling,
                device=mod.weight.device,
                dtype=mod.weight.dtype,
            )
            fp8_linear.weight.copy_(mod.weight)
            if mod.bias is not None:
                fp8_linear.bias.copy_(mod.bias)
            return fp8_linear

    def extra_repr(self):
        return f"{super().extra_repr()}, config={getattr(self, 'config', None)}"
