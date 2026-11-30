# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modifications Copyright (c) Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the BSD-3-Clause license.

import importlib
import os
from dataclasses import dataclass, field, fields
from importlib.util import find_spec
from typing import Any, Literal

import torch

from torchtitan.components.quantization import QuantizationConverter
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.nn_modules import Linear
from torchtitan.protocols.module import Module
from torchtitan.tools.logging import logger
from torchtitan.tools.utils import (
    get_device_info,
    has_cuda_capability,
    has_neuron_capability,
)

from .utils import swap_token_dispatcher


def set_mxfp8_tuned_configs(model_config, path: str) -> int:
    """Point every MXFP8 linear in ``model_config`` at the tuned-config JSON ``path``.

    Called by the trainer for ``mxfp8_matmul_configs`` after the model
    converters have run, so the recipe does not change. Covers ``MXFP8Linear`` and the
    generated MXFP8 Linear subclasses (both carry ``nki_tuned_configs``). Returns the
    number of linears updated.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"mxfp8_matmul_configs: {path} does not exist; it must be "
            "readable on every rank"
        )
    count = 0
    for _fqn, cfg, _parent, _attr in model_config.traverse(Linear.Config):
        if hasattr(cfg, "nki_tuned_configs"):
            cfg.nki_tuned_configs = path
            count += 1
    if count:
        logger.info(f"MXFP8 tuned matmul configs from {path} on {count} linears")
    else:
        logger.warning(
            f"mxfp8_matmul_configs={path} is set but the model has no "
            "MXFP8 linears; it has no effect"
        )
    return count


try:
    from torchao.prototype.moe_training.mxfp8_linear import (
        _to_mxfp8_then_scaled_mm,
        MXFP8Linear as TorchAOMXFP8Linear,
    )
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

    class MXFP8Linear(TorchAOMXFP8Linear, Module):
        """Inherits from Module (not Linear) to satisfy the Module protocol
        (init_states, _param_init) while avoiding MRO conflicts with
        Linear.__init__. Config still inherits from Linear.Config for
        field compatibility.
        """

        @dataclass(kw_only=True, slots=True)
        class Config(Linear.Config):
            """Drop-in replacement for Linear.Config that builds MXFP8Linear."""

            kernel_preference: str = "auto"
            """
            torchao ``KernelPreference`` name for the MXFP8 GEMMs. Kept as a
            plain string so this config tree imports without torchao installed.
            """

            nki_tuned_configs: str | None = None
            """
            Tuned-config JSON for the Neuron NKI MXFP8 matmul kernels, forwarded to
            torchao. Set by the trainer from ``mxfp8_matmul_configs``
            (see ``set_mxfp8_tuned_configs``); None leaves tiling to the kernel.
            """

        def __init__(self, config: Config):
            TorchAOMXFP8Linear.__init__(
                self,
                config.in_features,
                config.out_features,
                bias=config.bias,
                kernel_preference=KernelPreference(config.kernel_preference),
                nki_tuned_configs=config.nki_tuned_configs,
            )

except ImportError:
    MXFP8Linear = None


_mxfp8_linear_cache: dict[type, type] = {}


def _get_mxfp8_linear_cls(parent_cls: type) -> type:
    """Get or create an MXFP8-quantized subclass of the Linear subclass *parent_cls*.

    *parent_cls* opts in with ``quantizable_matmul = True`` and routes its only
    matmul through ``_linear(input, weight, bias)``. The returned class overrides
    just that hook, so the rest of the parent's forward (e.g. the gpt-oss 1/TP
    bias scale) still runs. It has a proper ``_owner`` set by ``__init_subclass__``.
    """
    if parent_cls in _mxfp8_linear_cache:
        return _mxfp8_linear_cache[parent_cls]

    parent_config_cls = parent_cls.Config  # type: ignore[attr-defined]

    class MXFP8LinearSubclass(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[misc]
            kernel_preference: str = "auto"
            """Same as ``MXFP8Linear.Config.kernel_preference``."""

            nki_tuned_configs: str | None = None
            """Same as ``MXFP8Linear.Config.nki_tuned_configs``."""

        def __init__(self, config: Config):
            super().__init__(config)
            # Same attributes and defaults as torchao MXFP8Linear.
            self.kernel_preference = KernelPreference(config.kernel_preference)
            self.scale_calculation_mode = ScaleCalculationMode.RCEIL
            self.wgrad_with_hp = False
            self.nki_tuned_configs = config.nki_tuned_configs

        def _linear(
            self,
            input: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> torch.Tensor:
            # Same GEMM as torchao MXFP8Linear.forward.
            output = _to_mxfp8_then_scaled_mm(
                input,
                weight,
                kernel_preference=self.kernel_preference,
                scale_calculation_mode=self.scale_calculation_mode,
                wgrad_with_hp=self.wgrad_with_hp,
                nki_tuned_configs=self.nki_tuned_configs,
            )
            if bias is not None:
                output = output + bias.to(output.dtype)
            return output

    name = f"MXFP8{parent_cls.__name__}"
    MXFP8LinearSubclass.__name__ = name
    MXFP8LinearSubclass.__qualname__ = name
    MXFP8LinearSubclass.Config.__qualname__ = f"{name}.Config"
    # Bound by that name here, so pickle (e.g. torch.compile's precompile guards on
    # the module type) can find the class.
    globals()[name] = MXFP8LinearSubclass
    _mxfp8_linear_cache[parent_cls] = MXFP8LinearSubclass
    return MXFP8LinearSubclass


# Pre-quantized weight schedules a device impl may implement; see
# torchtitan_neuron/components/quantization/mx_prequant.py.
MXFP8PrequantSchedule = Literal["before_gather", "after_optimizer"]

# Device packages whose import registers an MXFP8LinearConverter impl.
_DEVICE_CONVERTER_MODULES = {
    "neuron": "torchtitan_neuron.components.quantization.mx_prequant"
}


def _device_converter(device: str):
    """The impl registered for ``device``, importing its package on first use."""
    impl = MXFP8LinearConverter._device_converters.get(device)
    if impl is None and device in _DEVICE_CONVERTER_MODULES:
        try:
            importlib.import_module(_DEVICE_CONVERTER_MODULES[device])  # registers
        except ImportError as e:
            logger.warning(f"No MXFP8LinearConverter impl for {device}: {e}")
            return None
        impl = MXFP8LinearConverter._device_converters.get(device)
    return impl


class MXFP8LinearConverter(QuantizationConverter):
    """Replace matching Linear.Config with MXFP8Linear.Config.

    A matching Linear subclass that sets ``quantizable_matmul = True`` on its
    own class is swapped to a generated MXFP8 subclass instead (see
    ``_get_mxfp8_linear_cls``), which keeps its forward logic.

    A device package can register a per-device implementation
    (``register_device_converter(device, impl)``) that ``convert`` delegates to when running
    on that device, so recipes name this class, not a device-specific one; the device logic
    stays in its own package. The impl is looked up when the converter is constructed,
    importing the package listed in ``_DEVICE_CONVERTER_MODULES`` if it has not registered
    yet, so delegation does not depend on import order. ``backend_options`` /
    ``prequantize_weights`` are read only by those implementations; the stock path rejects
    them.
    """

    _device_converters: dict = {}

    @classmethod
    def register_device_converter(cls, device: str, impl):
        """Register the implementation ``convert()`` delegates to on ``device`` (the
        ``get_device_info()`` device type, e.g. ``"neuron"``)."""
        cls._device_converters[device] = impl

    @dataclass(kw_only=True, slots=True)
    class Config(QuantizationConverter.Config):
        fqns: list[str] = field(default_factory=list)
        """
        List of fully qualified names of modules to apply MXFP8 quantization to.
        Only Linear.Config entries whose FQN contains a match are converted.
        If empty, all Linear modules are converted.
        """
        kernel_preference: str = "auto"
        """
        torchao ``KernelPreference`` name forwarded to each converted config.
        """
        backend_options: Any = None
        """torchao ``NeuronMXFP8BackendOptions`` for the Neuron kernels; read only by the
        registered Neuron impl. None means torchao's defaults, including the two-GEMM
        backward (``NkiKernelOptions.fused_backward=False``)."""
        prequantize_weights: bool | MXFP8PrequantSchedule = False
        """Opt in to the Neuron pre-quantized weight path, and pick its schedule; read only
        by that impl. ``True`` means ``"before_gather"``. See the
        ``torchtitan_neuron.components.quantization.mx_prequant`` module docstring for the
        schedule tradeoff."""

    def __init__(self, config: Config):
        self.config = config
        self._delegate = None

        # The `type(self) is` guard keeps the impl's own super().__init__ from
        # re-delegating.
        impl = (
            _device_converter(get_device_info()[0])
            if type(self) is MXFP8LinearConverter
            else None
        )
        if impl is not None:
            self._delegate = impl(config)
            return
        if type(self) is MXFP8LinearConverter and (
            config.backend_options is not None or config.prequantize_weights
        ):
            raise ValueError(
                "MXFP8LinearConverter backend_options / prequantize_weights need a "
                "registered device impl (e.g. Neuron with the torchao Neuron build); "
                "the stock MXFP8 path does not support them."
            )
        if type(self) is MXFP8LinearConverter and has_neuron_capability("mxfp8"):
            raise ValueError(
                "MXFP8 on Neuron needs the registered Neuron MXFP8LinearConverter impl "
                "(torchtitan_neuron with the torchao Neuron build); the stock torchao "
                "MXFP8 GEMM does not run on Neuron."
            )

        if MXFP8Linear is None:
            raise ImportError(
                "torchao is not installed. Please install it to use MXFP8 linear layers."
            )

        if not (has_cuda_capability(10, 0) or has_neuron_capability("mxfp8")):
            raise ValueError(
                "MXFP8 is only supported on CUDA SM100 or later, or Neuron trn3 or later"
            )

        if not self.config.model_compile_enabled:
            logger.warning(
                "torch.compile enablement is required for highest performance "
                "of MXFP8 dynamic quantization."
            )

    def convert(self, model_config):
        if self._delegate is not None:
            return self._delegate.convert(model_config)
        assert MXFP8Linear is not None
        fqns = self.config.fqns
        for fqn, config, parent, attr in model_config.traverse(Linear.Config):
            if not fqns or any(target_fqn in fqn for target_fqn in fqns):
                owner = type(config)._owner
                if vars(owner).get("quantizable_matmul", False):
                    new_config = _get_mxfp8_linear_cls(owner).Config(
                        **{f.name: getattr(config, f.name) for f in fields(config)},
                        kernel_preference=self.config.kernel_preference,
                    )
                else:
                    new_config = MXFP8Linear.Config(
                        in_features=config.in_features,
                        out_features=config.out_features,
                        bias=config.bias,
                        param_init=config.param_init,
                        kernel_preference=self.config.kernel_preference,
                    )
                if parent is None:
                    model_config = new_config
                elif isinstance(parent, list):
                    parent[attr] = new_config
                else:
                    setattr(parent, attr, new_config)

        logger.info("Converted Linear layers to MXFP8Linear")
        return model_config


_mxfp8_experts_cache: dict[type, type] = {}


def _get_mxfp8_grouped_experts_cls(parent_cls: type) -> type:
    """Get or create an MXFP8-quantized subclass of *parent_cls*.

    Works for any ``GroupedExperts`` subclass (e.g. gpt-oss variants).
    The returned class has a proper ``_owner`` set by ``__init_subclass__``.
    """
    if parent_cls in _mxfp8_experts_cache:
        return _mxfp8_experts_cache[parent_cls]

    parent_config_cls = parent_cls.Config  # type: ignore[attr-defined]

    class MXFP8GroupedExperts(parent_cls):  # type: ignore[valid-type, misc]
        @dataclass(kw_only=True, slots=True)
        class Config(parent_config_cls):  # type: ignore[misc]
            recipe_name: str = "mxfp8_rceil"

        def __init__(self, config: Config):
            super().__init__(config)
            from torchao.prototype.moe_training.config import (
                MXFP8TrainingOpConfig,
                MXFP8TrainingRecipe,
            )
            from torchao.quantization.quant_api import quantize_

            recipe = MXFP8TrainingRecipe(config.recipe_name)
            mxfp8_op_config = MXFP8TrainingOpConfig.from_recipe(recipe)
            quantize_(
                self,
                config=mxfp8_op_config,
                filter_fn=lambda mod, _fqn: isinstance(mod, GroupedExperts),
            )

    MXFP8GroupedExperts.__name__ = f"MXFP8{parent_cls.__name__}"
    MXFP8GroupedExperts.__qualname__ = f"MXFP8{parent_cls.__name__}"
    _mxfp8_experts_cache[parent_cls] = MXFP8GroupedExperts
    return MXFP8GroupedExperts


class MXFP8GroupedExpertsConverter(QuantizationConverter):
    """Apply MXFP8 quantization to MoE expert grouped GEMMs."""

    @dataclass(kw_only=True, slots=True)
    class Config(QuantizationConverter.Config):
        recipe_name: Literal["mxfp8_rceil"] = "mxfp8_rceil"
        """
        Quantization recipe name for grouped GEMMs. Options: ["mxfp8_rceil"]

        - mxfp8_rceil: MXFP8 dynamic quantization with RCEIL rounding mode
          when computing the e8m0 scale factors.
        """
        pad_multiple: int = 32
        """
        Pad per-expert token groups to this multiple for MXFP8 grouped GEMM alignment.
        The CuTeDSL quantization kernel on sm_100 requires multiples of 128.
        """

    def __init__(self, config: Config):
        self.config = config

        if find_spec("torchao") is None:
            raise ImportError(
                "torchao is not installed. Please install it to use MXFP8 MoE training."
            )

        if not has_cuda_capability(10, 0):
            raise ValueError("MXFP8 is only supported on SM100 or later architectures")

        if not self.config.model_compile_enabled:
            logger.warning(
                "torch.compile enablement is required for highest performance "
                "of MXFP8 dynamic quantization."
            )

    def convert(self, model_config):
        for _fqn, config, parent, attr in model_config.traverse(GroupedExperts.Config):
            swap_token_dispatcher(config, self.config.pad_multiple)
            base_module_cls = type(config)._owner
            quantized_cls = _get_mxfp8_grouped_experts_cls(base_module_cls)
            config_cls = quantized_cls.Config  # type: ignore[attr-defined]
            new_config = config_cls(
                **{f.name: getattr(config, f.name) for f in fields(config)},
                recipe_name=self.config.recipe_name,
            )
            if parent is None:
                model_config = new_config
            elif isinstance(parent, list):
                parent[attr] = new_config
            else:
                setattr(parent, attr, new_config)

        logger.info(
            f"Converted GroupedExperts to use dynamic {self.config.recipe_name} "
            "quantization for grouped_mm ops"
        )
        return model_config
