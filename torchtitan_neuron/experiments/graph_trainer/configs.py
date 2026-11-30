# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Shared configuration helpers for Neuron GraphTrainer recipes."""

from collections.abc import Callable
from dataclasses import replace

from torchtitan.components.quantization import MXFP8LinearConverter
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

# Imported for its import-time side effect: registers the Neuron impl that the core
# MXFP8LinearConverter below delegates to on trn3.
import torchtitan_neuron.components.quantization  # noqa: F401
from torchtitan_neuron.components.quantization.mx_moe import (
    NeuronMXFP8GroupedExpertsConverter,
)
from torchtitan_neuron.components.quantization.mx_prequant import _Schedule
from torchtitan_neuron.models.common.recipes import (
    mxfp8_moe_tuning,
    nki_wrapx_backend_options,
)


def neuron_simple_fsdp(
    base_config: Trainer.Config,
    model_registry: Callable[[str], ModelSpec],
    *,
    model_name: str,
    model_spec: ModelSpec | None = None,
) -> GraphTrainer.Config:
    """Convert a Neuron Trainer recipe to a JIT SimpleFSDP recipe."""
    activation_checkpoint = base_config.activation_checkpoint
    loss = base_config.loss
    compile_config = base_config.compile
    graph_config = to_graph_trainer_config(base_config, model_registry)
    graph_config.model_spec = (
        model_spec
        if model_spec is not None
        else replace(graph_config.model_spec, name=model_name)
    )
    graph_config.activation_checkpoint = activation_checkpoint
    # JIT mode runs the eager chunked loss. The param-grad loss wrapper serves only the
    # aot_fx_trace tracer, and in JIT mode it delays the first backward compile.
    graph_config.loss = loss
    graph_config.compile = GraphTrainerCompileConfig(
        enable=compile_config.enable,
        components=list(compile_config.components),
        backend=compile_config.backend,
        mode="jit",
    )
    return graph_config


def apply_moe_mxfp8(
    config: GraphTrainer.Config,
    fqns: list[str],
    *,
    prequantize_weights: bool | _Schedule = False,
    prequantize_experts: bool | _Schedule | None = None,
    moe_tuning: str | None = None,
) -> GraphTrainer.Config:
    """Convert ``fqns`` linears and the routed MoE experts of ``config`` to MXFP8.

    Applied to a built config, not passed to ``model_registry``: the experts converter
    needs the NKI MoE components that ``select_neuron_components`` installs afterwards.

    ``prequantize_weights`` covers every weight this converts, linears and experts
    alike, so each rank quantizes its own shard and the DP all-gather carries FP8 plus
    E8M0 scales. SimpleFSDP only: the raw parameter has to still be sharded when the
    forward runs. Linears use wrapX unless pre-quantized (1x32 only); experts use 1x32.

    ``prequantize_experts`` overrides it for the experts; ``False`` keeps them on the
    fused path, as the neuron_ep experts need (they have no pre-quantized path).

    ``moe_tuning`` names the experts' shipped kernel tuning (``mxfp8_moe_tuning``);
    ``None`` leaves the kernels' defaults.
    """
    if prequantize_experts is None:
        prequantize_experts = prequantize_weights
    converters = [
        # The core converter, as every recipe names it; on trn3 it delegates to the
        # registered Neuron impl, which reads prequantize_weights.
        MXFP8LinearConverter.Config(
            fqns=fqns,
            model_compile_enabled=config.compile.enable
            and "model" in config.compile.components,
            prequantize_weights=prequantize_weights,
            backend_options=None
            if prequantize_weights
            else nki_wrapx_backend_options(),
        ),
        NeuronMXFP8GroupedExpertsConverter.Config(
            quant_scheme="1x32",
            prequantize_weights=prequantize_experts,
            tuning_path=mxfp8_moe_tuning(moe_tuning) if moe_tuning else None,
        ),
    ]
    for converter in converters:
        config.model_spec.model = converter.build().convert(config.model_spec.model)
    return config
