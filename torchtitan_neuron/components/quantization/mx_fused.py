# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Neuron fused MXFP8 dense-linear module (trn3).

``NeuronMXFP8FusedLinear`` is the module the unified ``NeuronMXFP8LinearConverter`` (see
``mx_prequant.py``) swaps in for the fused path. Its ``forward`` runs the fused ``neuron::``
op (via the ``_NeuronFusedMXFP8Linear`` autograd Function) with the kernel chosen by
``backend_options``, resolved to scalar op args in ``__init__`` so the traced forward passes
only primitives. Kept out of core torchtitan because it depends on the fork's ``neuron::``
ops; see ``torchao_supports_neuron``.
"""

from dataclasses import dataclass
from typing import Any

from torchtitan.models.common.nn_modules import Linear

from torchtitan_neuron.components.quantization import torchao_supports_neuron

if torchao_supports_neuron():
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        _NeuronFusedMXFP8Linear,
        resolve_backend_options,
    )

    def _fused_linear(input, weight, bias, fused_args):
        """``input @ weight.T (+ bias)`` via the fused op. ``fused_args`` is the resolved
        scalar tuple (primitives, so it traces cleanly under torch.compile)."""
        out = _NeuronFusedMXFP8Linear.apply(input, weight, *fused_args)
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out

    class NeuronMXFP8FusedLinear(Linear):
        """Dense Linear whose forward runs the Neuron fused MXFP8 op (module swap).
        ``backend_options`` tunes the kernel; the fused path is the module itself, so
        there is no ``kernel_preference``.
        """

        # has_quantization() detects this module-swap path by marker, since its Config is
        # a torchtitan_neuron type core cannot import to list as a quantized Config.
        quantizes_weights = True

        @dataclass(kw_only=True, slots=True)
        class Config(Linear.Config):
            """Drop-in for Linear.Config; ``backend_options`` tunes the fused kernel (None: see
            ``MXFP8LinearConverter.Config.backend_options``)."""

            backend_options: Any = None
            nki_tuned_configs: str | None = None
            """Tuned matmul_mxfp8 config JSON path; set by the trainer's
            ``set_mxfp8_tuned_configs`` hook, same as ``MXFP8Linear``."""

        def __init__(self, config: "NeuronMXFP8FusedLinear.Config"):
            Linear.__init__(self, config)
            self._fused_args = resolve_backend_options(
                config.backend_options, config.nki_tuned_configs
            )

        def forward(self, input):
            return _fused_linear(input, self.weight, self.bias, self._fused_args)

    _neuron_mxfp8_fused_linear_cache: dict[type, type] = {}

    def _get_neuron_mxfp8_fused_linear_cls(parent_cls: type) -> type:
        """Fused-linear subclass of a quantizable Linear subclass.

        *parent_cls* opts in with ``quantizable_matmul = True`` and routes its matmul
        through ``_linear(input, weight, bias)``. This overrides just ``_linear`` (not
        ``forward``), so the rest of the parent's forward (e.g. the gpt-oss 1/TP bias
        scale) still runs. ``_owner`` is set by ``__init_subclass__``.
        """
        if parent_cls in _neuron_mxfp8_fused_linear_cache:
            return _neuron_mxfp8_fused_linear_cache[parent_cls]

        parent_config_cls = parent_cls.Config  # type: ignore[attr-defined]

        class NeuronMXFP8FusedSubclass(parent_cls):  # type: ignore[valid-type, misc]
            quantizes_weights = True  # see NeuronMXFP8FusedLinear

            @dataclass(kw_only=True, slots=True)
            class Config(parent_config_cls):  # type: ignore[misc]
                backend_options: Any = None
                nki_tuned_configs: str | None = None
                """See ``NeuronMXFP8FusedLinear.Config.nki_tuned_configs``."""

            def __init__(self, config: "Config"):
                super().__init__(config)  # parent sets up weight + forward logic
                self._fused_args = resolve_backend_options(
                    config.backend_options, config.nki_tuned_configs
                )

            def _linear(self, input, weight, bias):
                return _fused_linear(input, weight, bias, self._fused_args)

        name = f"NeuronMXFP8Fused{parent_cls.__name__}"
        NeuronMXFP8FusedSubclass.__name__ = name
        NeuronMXFP8FusedSubclass.__qualname__ = name
        NeuronMXFP8FusedSubclass.Config.__qualname__ = f"{name}.Config"
        # Bound by name so pickle finds it; see core mx._get_mxfp8_linear_cls.
        globals()[name] = NeuronMXFP8FusedSubclass
        _neuron_mxfp8_fused_linear_cache[parent_cls] = NeuronMXFP8FusedSubclass
        return NeuronMXFP8FusedSubclass

else:
    NeuronMXFP8FusedLinear = None
    _get_neuron_mxfp8_fused_linear_cls = None
