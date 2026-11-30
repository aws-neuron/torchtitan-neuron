# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Llama3 SimpleFSDP recipes for the Neuron JIT GraphTrainer path."""

from torchtitan.components.quantization import MXFP8LinearConverter
from torchtitan.config import CompileConfig
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.experiments.graph_trainer.llama3 import model_registry
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.models.llama3.config_registry import llama3_70b, llama3_8b
from torchtitan.protocols.model import ModelConfigConverter

from torchtitan_neuron.components.quantization.mx_prequant import (
    NeuronMXFP8LinearConverter,
)
from torchtitan_neuron.experiments.graph_trainer.configs import neuron_simple_fsdp
from torchtitan_neuron.models.common.recipes import (
    MXFP8_LAYER_LINEAR_FQNS,
    nki_wrapx_backend_options,
)


def _neuron_simple_fsdp_llama3_config(
    config_factory,
    *,
    full_ac: bool = False,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> GraphTrainer.Config:
    base = config_factory()
    base.model_spec = model_registry(
        base.model_spec.flavor, attn_backend="sdpa", converters=converters
    )
    # Neuron does not support the RoPE gather; use the prefix-cache positions path.
    for layer in base.model_spec.model.layers:
        layer.attention.rope.use_prefix_cache_for_positions = True
    base.activation_checkpoint = FullAC.Config() if full_ac else SelectiveAC.Config()
    base.compile = CompileConfig(
        enable=True,
        components=["model", "loss", "grad_clip"],
        backend="neuron",
    )
    config = neuron_simple_fsdp(base, model_registry, model_name="simple_fsdp/llama3")
    return config


def simple_fsdp_llama3_8b() -> GraphTrainer.Config:
    return _neuron_simple_fsdp_llama3_config(llama3_8b)


def simple_fsdp_llama3_8b_fullac() -> GraphTrainer.Config:
    return _neuron_simple_fsdp_llama3_config(llama3_8b, full_ac=True)


def simple_fsdp_llama3_70b_fullac() -> GraphTrainer.Config:
    return _neuron_simple_fsdp_llama3_config(llama3_70b, full_ac=True)


def simple_fsdp_llama3_8b_mxfp8() -> GraphTrainer.Config:
    """Llama3-8B SimpleFSDP TP4 x FSDP16 with MXFP8 linears.

    MXFP8 counterpart of ``simple_fsdp_llama3_8b``, same ``8B`` flavor.
    ``fqns=["layers"]`` converts 160 linears (per layer: ``wqkv``, ``wo``,
    ``w1``/``w2``/``w3``); ``lm_head`` and embeddings stay bf16.
    """
    return simple_fsdp_llama3_8b_mxfp8_wprequant()


def simple_fsdp_llama3_70b_fullac_mxfp8() -> GraphTrainer.Config:
    """MXFP8 counterpart of ``simple_fsdp_llama3_70b_fullac`` at TP4, local batch 1 and
    global batch 128, wrapX MXFP8 linears; the weights are not pre-quantized."""
    config = _neuron_simple_fsdp_llama3_config(
        llama3_70b,
        full_ac=True,
        converters=[
            MXFP8LinearConverter.Config(
                fqns=MXFP8_LAYER_LINEAR_FQNS,
                model_compile_enabled=True,
                backend_options=nki_wrapx_backend_options(),
            )
        ],
    )
    # The trn3 MXFP8 speed settings.
    config.parallelism.tensor_parallel_degree = 4
    config.training.local_batch_size = 1
    config.training.global_batch_size = 128
    return config


def simple_fsdp_llama3_8b_fullac_mxfp8() -> GraphTrainer.Config:
    """MXFP8 counterpart of ``simple_fsdp_llama3_8b_fullac``, the recipe the 4-node
    TP4 x FSDP16 x DDP4 (HSDP) target runs: full AC, TP4, global batch 128, wrapX MXFP8
    linears; the weights are not pre-quantized.

    There is deliberately no ``_wprequant`` counterpart. The pre-quantized converter
    opts into dynamic shard-dim selection, which SimpleFSDP supports only under dp mode
    ``fully_shard``; a DDP replicate axis makes the mode ``hybrid_shard``, where it
    raises.
    """
    config = _neuron_simple_fsdp_llama3_config(
        llama3_8b,
        full_ac=True,
        converters=[
            MXFP8LinearConverter.Config(
                fqns=MXFP8_LAYER_LINEAR_FQNS,
                model_compile_enabled=True,
                backend_options=nki_wrapx_backend_options(),
            )
        ],
    )
    # The 4-node HSDP target's TP and global batch (its bf16 entry's overrides).
    config.parallelism.tensor_parallel_degree = 4
    config.training.global_batch_size = 128
    return config


def simple_fsdp_llama3_70b_fullac_mxfp8_wprequant() -> GraphTrainer.Config:
    """Llama3-70B SimpleFSDP full AC, MXFP8 with pre-quantized weights (1x32, fused
    backward), at the 4-node TP4 x FSDP64 geometry, local batch 1, global batch 128.

    The pre-quantized sibling of ``simple_fsdp_llama3_70b_fullac_mxfp8`` (wrapX), which
    stays as is. At TP4 x FSDP64 every local shard keeps a dim divisible by 64 x 32
    (wqkv (2560, 8192), wo (8192, 2048), w1/w3 (7168, 8192), w2 (8192, 7168)), so
    ``shard_aligned_dim`` can place them.
    """
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronMXFP8BackendOptions,
        NkiKernelOptions,
    )

    config = _neuron_simple_fsdp_llama3_config(
        llama3_70b,
        full_ac=True,
        converters=[
            NeuronMXFP8LinearConverter.Config(
                fqns=MXFP8_LAYER_LINEAR_FQNS,
                model_compile_enabled=True,
                prequantize_weights=True,
                backend_options=NeuronMXFP8BackendOptions(
                    nki=NkiKernelOptions(fused_backward=True)
                ),
            )
        ],
    )
    # The trn3 MXFP8 speed settings.
    config.parallelism.tensor_parallel_degree = 4
    config.training.local_batch_size = 1
    config.training.global_batch_size = 128
    return config


def simple_fsdp_llama3_8b_mxfp8_wprequant() -> GraphTrainer.Config:
    """Llama3-8B SimpleFSDP SAC, MXFP8 with pre-quantized weights.

    At the TP4 x FSDP16 geometry the tests run, every local shard keeps a dim
    divisible by 16 x 32 (wqkv (1536, 4096), wo (4096, 1024), w1/w3 (3584, 4096),
    w2 (4096, 3584)), so ``shard_aligned_dim`` can place them.
    """
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronMXFP8BackendOptions,
        NkiKernelOptions,
    )

    config = _neuron_simple_fsdp_llama3_config(
        llama3_8b,
        converters=[
            NeuronMXFP8LinearConverter.Config(
                fqns=["layers"],
                model_compile_enabled=True,
                prequantize_weights=True,
                backend_options=NeuronMXFP8BackendOptions(
                    nki=NkiKernelOptions(fused_backward=True)
                ),
            )
        ],
    )
    config.parallelism.tensor_parallel_degree = 4
    return config
