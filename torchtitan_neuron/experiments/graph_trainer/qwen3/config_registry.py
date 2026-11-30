# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Qwen3 NKI MoE SimpleFSDP Neuron configs."""

from dataclasses import fields, replace

from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import (
    default_adamw,
    register_moe_load_balancing_hook,
)
from torchtitan.components.quantization import MXFP8LinearConverter
from torchtitan.config import CompileConfig
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
    to_graph_trainer_config,
)
from torchtitan.experiments.graph_trainer.qwen3.model import GraphTrainerQwen3Model
from torchtitan.experiments.graph_trainer.qwen3.parallelize import parallelize_qwen3
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.models.qwen3 import model_registry as dense_qwen3_model_registry
from torchtitan.models.qwen3.config_registry import qwen3_32b
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.protocols.model_spec import ModelSpec
from torchtitan.trainer import Trainer

# Import for its side effect: registers the Neuron MXFP8 converter so the core
# MXFP8LinearConverter above delegates to the fused/prequant path on trn3.
import torchtitan_neuron.components.quantization  # noqa: E402,F401

from torchtitan_neuron.experiments.graph_trainer.configs import (
    apply_moe_mxfp8,
    neuron_simple_fsdp,
)
from torchtitan_neuron.models.common.activation_checkpoint import GroupedMmSelectiveAC
from torchtitan_neuron.models.common.recipes import (
    MXFP8_ATTENTION_FQNS,
    neuron_compile,
    nki_wrapx_backend_options,
)
from torchtitan_neuron.models.qwen3.config_registry import (
    _qwen3_30b_a3b_tp2_sac,
    qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile,
    qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile,
    qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile,
    qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile,
    qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile,
    qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile,
    qwen3_235b_scaled_64rank_noep,
    qwen3_30b_a3b_stock_gmm_tp4_fsdp16,
    qwen3_nki_moe_config,
)

from . import model_registry as graph_model_registry


def graph_trainer_qwen3_235b_scaled() -> GraphTrainer.Config:
    config = to_graph_trainer_config(
        qwen3_235b_scaled_64rank_noep(),
        graph_model_registry,
    )
    config.compile = GraphTrainerCompileConfig(enable=True)
    return config


def _neuron_qwen3_simple_fsdp_config(
    flavor: str,
    *,
    tensor_parallel_degree: int,
    global_batch_size: int,
    local_batch_size: int = 1,
    selective_ac: bool = False,
    lr: float | None = None,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> GraphTrainer.Config:
    base = qwen3_32b()
    if lr is not None:
        base.optimizer = default_adamw(lr=lr)
    base.model_spec = dense_qwen3_model_registry(
        flavor,
        attn_backend="sdpa",
        converters=converters,
    )
    for layer in base.model_spec.model.layers:
        layer.attention.rope.use_prefix_cache_for_positions = True
    base.hf_assets_path = f"./assets/hf/Qwen3-{flavor}"
    base.metrics = MetricsProcessor.Config(log_freq=1)
    base.dataloader.dataset = "c4_test"
    base.training.local_batch_size = local_batch_size
    base.training.steps = 10
    base.training.global_batch_size = global_batch_size
    base.parallelism.tensor_parallel_degree = tensor_parallel_degree
    base.parallelism.data_parallel_shard_degree = -1
    base.parallelism.context_parallel_degree = 1
    base.parallelism.pipeline_parallel_degree = 1
    config = to_graph_trainer_config(base, graph_model_registry)
    config.model_spec = replace(config.model_spec, name="simple_fsdp/qwen3")
    config.activation_checkpoint = (
        SelectiveAC.Config() if selective_ac else FullAC.Config()
    )
    config.compile = GraphTrainerCompileConfig(
        enable=True,
        components=["model", "loss", "grad_clip"],
        backend="neuron",
        mode="jit",
    )
    return config


def simple_fsdp_qwen3_0_6b_tp1_fsdp64_fullac() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        "0.6B",
        tensor_parallel_degree=1,
        global_batch_size=64,
        lr=3e-4,
    )


def simple_fsdp_qwen3_1_7b_tp1_fsdp64_fullac() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        "1.7B",
        tensor_parallel_degree=1,
        global_batch_size=64,
    )


def simple_fsdp_qwen3_4b_tp4_fsdp16_sac() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        "4B",
        tensor_parallel_degree=4,
        global_batch_size=16,
        selective_ac=True,
    )


def simple_fsdp_qwen3_8b_tp1_fsdp64_fullac() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        "8B",
        tensor_parallel_degree=1,
        global_batch_size=64,
    )


def simple_fsdp_qwen3_14b_tp4_fsdp16_fullac() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        "14B",
        tensor_parallel_degree=4,
        global_batch_size=16,
    )


def simple_fsdp_qwen3_32b_tp4_fsdp16_fullac() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        "32B",
        tensor_parallel_degree=4,
        global_batch_size=16,
    )


def simple_fsdp_qwen3_32b_tp4_fsdp16_sac() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        "32B",
        tensor_parallel_degree=4,
        global_batch_size=16,
        selective_ac=True,
    )


def qwen3_moe_simple_fsdp_neuron_model_registry(
    base_config: Trainer.Config,
) -> ModelSpec:
    base = base_config.model_spec.model
    model_config = GraphTrainerQwen3Model.Config(
        **{field.name: getattr(base, field.name) for field in fields(base)}
    )
    return ModelSpec(
        name="simple_fsdp/qwen3",
        flavor=base_config.model_spec.flavor,
        model=model_config,
        parallelize_fn=parallelize_qwen3,
        pipelining_fn=None,
        post_optimizer_build_fn=register_moe_load_balancing_hook,
        state_dict_adapter=None,
    )


def _to_qwen3_neuron_graph_trainer_config(
    config: Trainer.Config,
) -> GraphTrainer.Config:
    """Use the core Qwen3 JIT parallelizer while preserving Neuron recipe state."""
    model_spec = qwen3_moe_simple_fsdp_neuron_model_registry(config)
    return neuron_simple_fsdp(
        config,
        lambda _flavor: model_spec,
        model_name="simple_fsdp/qwen3",
        model_spec=model_spec,
    )


def _qwen3_moe_simple_fsdp_neuron_compile(
    preset_name: str,
    *,
    n_layers: int | None = None,
    num_experts: int | None = None,
    top_k: int | None = None,
) -> GraphTrainer.Config:
    config = qwen3_nki_moe_config(
        preset_name,
        compile_config=CompileConfig(
            enable=True,
            components=["model", "loss", "grad_clip"],
            backend="neuron",
        ),
        n_layers=n_layers,
        num_experts=num_experts,
        top_k=top_k,
    )
    return _to_qwen3_neuron_graph_trainer_config(config)


def qwen3_30b_a3b_nki_fullac_simplefsdp() -> GraphTrainer.Config:
    """The Qwen3-30B-A3B pipeline setup: async TP4 x FSDP16 on one trn3 node at local
    batch 4 (global batch 64)."""
    config = _qwen3_moe_simple_fsdp_neuron_compile("30B-A3B")
    config.parallelism.tensor_parallel_degree = 4
    config.parallelism.enable_async_tensor_parallel = True
    config.training.local_batch_size = 4
    return config


def qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8() -> GraphTrainer.Config:
    return qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8_wprequant()


def qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8_wprequant() -> GraphTrainer.Config:
    """MXFP8 with every weight it converts pre-quantized, so each DP all-gather moves
    FP8 plus E8M0 scales instead of bf16."""
    return apply_moe_mxfp8(
        qwen3_30b_a3b_nki_fullac_simplefsdp(),
        MXFP8_ATTENTION_FQNS,
        prequantize_weights=True,
        moe_tuning="qwen3_30b_a3b_tp4_b512_1x32_prequant",
    )


def qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8() -> GraphTrainer.Config:
    return qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8_wprequant()


def qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8_wprequant() -> GraphTrainer.Config:
    """MXFP8 at async TP2, SelectiveAC and local batch 2 with every weight it converts
    pre-quantized."""
    config = _qwen3_30b_a3b_tp2_sac(qwen3_30b_a3b_nki_fullac_simplefsdp())
    return apply_moe_mxfp8(
        config,
        MXFP8_ATTENTION_FQNS,
        prequantize_weights=True,
        moe_tuning="qwen3_30b_a3b_tp2_b256_1x32_prequant",
    )


def qwen3_30b_a3b_stock_gmm_tp4_fsdp16_simplefsdp() -> GraphTrainer.Config:
    """``qwen3_30b_a3b_stock_gmm_tp4_fsdp16`` compiled with SimpleFSDP (JIT)."""
    base = qwen3_30b_a3b_stock_gmm_tp4_fsdp16()
    base.compile = neuron_compile()
    # Saving the gate and the up outputs of every layer runs out of HBM at LBS 4.
    base.activation_checkpoint = GroupedMmSelectiveAC.Config(save_grouped_mm="up")
    return neuron_simple_fsdp(
        base, graph_model_registry, model_name="simple_fsdp/qwen3"
    )


def qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp() -> (
    GraphTrainer.Config
):
    """Six-layer SimpleFSDP neuron_ep compile configuration."""
    config = qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile()
    return _to_qwen3_neuron_graph_trainer_config(config)


def qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp() -> (
    GraphTrainer.Config
):
    """EP128/4K SimpleFSDP counterpart of the FSDP2 configuration."""
    config = qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile()
    return _to_qwen3_neuron_graph_trainer_config(config)


# The SimpleFSDP counterpart of the FSDP2 configuration, on one 4-node Trn3 UltraServer.
def qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_simplefsdp_mxfp8() -> (
    GraphTrainer.Config
):
    return (
        qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_simplefsdp_mxfp8_wprequant()
    )


def qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_simplefsdp_mxfp8_wprequant() -> (
    GraphTrainer.Config
):
    return _qwen3_235b_simplefsdp_mxfp8_wprequant(
        _to_qwen3_neuron_graph_trainer_config(
            qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile()
        ),
        "qwen3_235b_a22b_tp4_b4096_1x32",
    )


def qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp() -> (
    GraphTrainer.Config
):
    """pp=2 (1F1B) SimpleFSDP variant of the reduced-EP config.

    Inherits pp=2 / 1F1B / lbs=16 from the FSDP2 pp2 config, then swaps in the
    SimpleFSDP model_spec. That fresh spec defaults pipelining_fn=None, so we
    restore PP here
    """
    config = qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile()
    config = _to_qwen3_neuron_graph_trainer_config(config)
    config.model_spec = replace(config.model_spec, pipelining_fn=pipeline_llm)
    return config


def qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp() -> (
    GraphTrainer.Config
):
    """pp=2 (1F1B) SimpleFSDP variant of the EP128/4K config (4 Trn3 nodes).

    Inherits pp=2 / 1F1B / lbs=16 from the FSDP2 ep128 pp2 config, then swaps in the
    SimpleFSDP model_spec. That fresh spec defaults pipelining_fn=None, so we
    restore PP here
    """
    config = qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile()
    config = _to_qwen3_neuron_graph_trainer_config(config)
    config.model_spec = replace(config.model_spec, pipelining_fn=pipeline_llm)
    return config


# The Qwen3-235B neuron_ep SimpleFSDP recipes' MXFP8 siblings: linears-only
# pre-quantization (``_mxfp8`` is ``_mxfp8_wprequant``; the neuron_ep experts have no
# pre-quantized path and keep bf16 weights), on the tuning of their balanced block size.
def _qwen3_235b_simplefsdp_mxfp8_wprequant(config, moe_tuning):
    return apply_moe_mxfp8(
        config,
        MXFP8_ATTENTION_FQNS,
        prequantize_weights=True,
        prequantize_experts=False,
        moe_tuning=moe_tuning,
    )


def qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8() -> GraphTrainer.Config:
    return (
        qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant()
    )


def qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant() -> GraphTrainer.Config:
    return _qwen3_235b_simplefsdp_mxfp8_wprequant(
        qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp(),
        "qwen3_235b_a22b_tp4_b4096_1x32",
    )


def qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8() -> GraphTrainer.Config:
    return (
        qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant()
    )


def qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant() -> GraphTrainer.Config:
    return _qwen3_235b_simplefsdp_mxfp8_wprequant(
        qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp(),
        "qwen3_235b_a22b_tp4_b4096_1x32",
    )


# MXFP8 only, no bf16 SimpleFSDP twin: the SimpleFSDP form of the FSDP2 NLE2 recipe.
def qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_simplefsdp_mxfp8() -> GraphTrainer.Config:
    return (
        qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant()
    )


def qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant() -> GraphTrainer.Config:
    return _qwen3_235b_simplefsdp_mxfp8_wprequant(
        _to_qwen3_neuron_graph_trainer_config(
            qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile()
        ),
        "qwen3_235b_a22b_tp4_b2048_1x32",
    )


def qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8() -> GraphTrainer.Config:
    return (
        qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8_wprequant()
    )


def qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8_wprequant() -> GraphTrainer.Config:
    return _qwen3_235b_simplefsdp_mxfp8_wprequant(
        qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp(),
        "qwen3_235b_a22b_tp4_b4096_1x32",
    )


def qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8() -> GraphTrainer.Config:
    return (
        qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8_wprequant()
    )


def qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8_wprequant() -> GraphTrainer.Config:
    return _qwen3_235b_simplefsdp_mxfp8_wprequant(
        qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp(),
        "qwen3_235b_a22b_tp4_b4096_1x32",
    )


# --- Dense Qwen3 SimpleFSDP MXFP8 (reuses the Neuron SimpleFSDP helper) ---


def simple_fsdp_qwen3_32b_tp4_fsdp16_fullac_mxfp8() -> GraphTrainer.Config:
    """Qwen3-32B SimpleFSDP TP4 x FSDP16 FullAC, MXFP8 on all in-layer linears.

    ``fqns=["layers"]`` converts per-layer wqkv/wo/w1/w2/w3; lm_head and embeddings
    stay bf16.
    """
    return simple_fsdp_qwen3_32b_tp4_fsdp16_fullac_mxfp8_wprequant()


def simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8() -> GraphTrainer.Config:
    """Qwen3-32B SimpleFSDP TP4 x FSDP16 SAC, MXFP8 on all in-layer linears."""
    return simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8_wprequant()


def _simple_fsdp_qwen3_32b_mxfp8_fused(backend_options) -> GraphTrainer.Config:
    """Qwen3-32B SimpleFSDP TP4 x FSDP16 SAC fused MXFP8 with the given backend options."""
    config = _neuron_qwen3_simple_fsdp_config(
        "32B",
        tensor_parallel_degree=4,
        global_batch_size=16,
        selective_ac=True,
        converters=[
            MXFP8LinearConverter.Config(
                fqns=["layers"],
                model_compile_enabled=True,
                backend_options=backend_options,
            )
        ],
    )
    # Random init on c4_test, no HF weights -- only the tokenizer is needed, and the
    # in-repo one suffices (the helper's default ./assets/hf/Qwen3-32B is not shipped).
    config.hf_assets_path = "./tests/assets/tokenizer"
    return config


def simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8_wrapx() -> GraphTrainer.Config:
    """Fused MXFP8 with the wrapX layout (always fast-DMA transpose), vs the 1x32 default."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronMXFP8BackendOptions,
        NkiKernelOptions,
        QuantScheme,
    )

    return _simple_fsdp_qwen3_32b_mxfp8_fused(
        NeuronMXFP8BackendOptions(nki=NkiKernelOptions(quant_scheme=QuantScheme.WRAPX))
    )


def simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8_mlir() -> GraphTrainer.Config:
    """Fused MXFP8 with the MLIR (block_scaled_dot) lowering, vs the NKI default."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronLowering,
        NeuronMXFP8BackendOptions,
    )

    return _simple_fsdp_qwen3_32b_mxfp8_fused(
        NeuronMXFP8BackendOptions(lowering=NeuronLowering.MLIR)
    )


def simple_fsdp_qwen3_32b_tp4_fsdp16_sac_mxfp8_wprequant() -> GraphTrainer.Config:
    """Stock Qwen3-32B SimpleFSDP TP4 x FSDP16 SAC, MXFP8 with pre-quantized weights.

    The real 32B shape, no reshaped dev flavor. With the default dim-0 sharding
    ``hidden_dim 25600`` gives w1/w3 a local shard of ``25600/(4*16) = 400``, which the
    quantize kernel cannot take on the contraction dim. ``NeuronMXFP8Linear`` asks
    SimpleFSDP for 32-aligned shards, which keeps the degree at 16 and here means taking
    whichever dim TP did not:

        wqkv col -> (2560,  320)    wo row -> ( 320, 2048)
        w1/w3 col -> (6400, 320)    w2 row -> ( 320, 6400)

    uBS=2 at FSDP16 is global 32, so gradient accumulation stays at 1. The activation-only
    dW GEMM is pinned to 1x32 to match the 1x32 weight encodings.
    """
    config = _neuron_qwen3_simple_fsdp_config(
        "32B",
        tensor_parallel_degree=4,
        global_batch_size=32,
        # uBS=2 at FSDP16 is global 32, so gradient accumulation stays at 1.
        local_batch_size=2,
        selective_ac=True,
        converters=[
            MXFP8LinearConverter.Config(
                fqns=["layers"],
                model_compile_enabled=True,
                prequantize_weights="before_gather",
                backend_options=_prequant_backend_options(),
            )
        ],
    )
    # Random init on c4_test, no HF weights loaded, so only the tokenizer is needed and
    # the in-repo one suffices. The helper points hf_assets_path at ./assets/hf/Qwen3-32B,
    # which this recipe does not need and does not ship.
    config.hf_assets_path = "./tests/assets/tokenizer"
    return config


def _prequant_backend_options():
    """Pre-quantized recipes opt in to the fused dual-GEMM backward."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronMXFP8BackendOptions,
        NkiKernelOptions,
    )

    return NeuronMXFP8BackendOptions(nki=NkiKernelOptions(fused_backward=True))


# --- Dense Qwen3 SimpleFSDP MXFP8 test-matrix recipes ---
# One pair per bf16 SimpleFSDP recipe above, same flavor / TP / AC:
#   ``_mxfp8_wprequant``  pre-quantized SimpleFSDP weight path, where the shapes allow.
#   ``_mxfp8``            its ``_mxfp8_wprequant`` sibling where one exists, else
#                         MXFP8LinearConverter with the quantize fused into the GEMM.
# They keep their bf16 sibling's tokenizer, so precision is the only difference.


def _mxfp8_converters(
    *, prequantize_weights: bool = False
) -> list[ModelConfigConverter.Config]:
    if prequantize_weights:
        return [
            MXFP8LinearConverter.Config(
                fqns=["layers"],
                model_compile_enabled=True,
                prequantize_weights=True,
                backend_options=_prequant_backend_options(),
            )
        ]
    return [
        MXFP8LinearConverter.Config(
            fqns=["layers"],
            model_compile_enabled=True,
            backend_options=nki_wrapx_backend_options(),
        )
    ]


def _neuron_qwen3_simple_fsdp_mxfp8_config(
    flavor: str,
    *,
    tensor_parallel_degree: int,
    global_batch_size: int,
    local_batch_size: int = 1,
    selective_ac: bool = False,
    lr: float | None = None,
    prequantize_weights: bool = False,
) -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_config(
        flavor,
        tensor_parallel_degree=tensor_parallel_degree,
        global_batch_size=global_batch_size,
        local_batch_size=local_batch_size,
        selective_ac=selective_ac,
        lr=lr,
        converters=_mxfp8_converters(prequantize_weights=prequantize_weights),
    )


def simple_fsdp_qwen3_0_6b_tp1_fsdp64_fullac_mxfp8() -> GraphTrainer.Config:
    """No ``_mxfp8_wprequant`` sibling: that path needs a weight dim divisible by
    ``dp_shard_degree * 32``, and 0.6B's MLP weights are (3072, 1024)."""
    return _neuron_qwen3_simple_fsdp_mxfp8_config(
        "0.6B", tensor_parallel_degree=1, global_batch_size=64, lr=3e-4
    )


def simple_fsdp_qwen3_1_7b_tp1_fsdp64_fullac_mxfp8() -> GraphTrainer.Config:
    return simple_fsdp_qwen3_1_7b_tp1_fsdp64_fullac_mxfp8_wprequant()


def simple_fsdp_qwen3_1_7b_tp1_fsdp64_fullac_mxfp8_wprequant() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_mxfp8_config(
        "1.7B",
        tensor_parallel_degree=1,
        global_batch_size=64,
        prequantize_weights=True,
    )


def simple_fsdp_qwen3_4b_tp4_fsdp16_sac_mxfp8() -> GraphTrainer.Config:
    return simple_fsdp_qwen3_4b_tp4_fsdp16_sac_mxfp8_wprequant()


def simple_fsdp_qwen3_4b_tp4_fsdp16_sac_mxfp8_wprequant() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_mxfp8_config(
        "4B",
        tensor_parallel_degree=4,
        # The trn3 MXFP8 speed setting; uBS 2 at FSDP16 keeps gradient accumulation at 1.
        global_batch_size=32,
        local_batch_size=2,
        selective_ac=True,
        prequantize_weights=True,
    )


def simple_fsdp_qwen3_8b_tp1_fsdp64_fullac_mxfp8() -> GraphTrainer.Config:
    return simple_fsdp_qwen3_8b_tp1_fsdp64_fullac_mxfp8_wprequant()


def simple_fsdp_qwen3_8b_tp1_fsdp64_fullac_mxfp8_wprequant() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_mxfp8_config(
        "8B",
        tensor_parallel_degree=1,
        global_batch_size=64,
        prequantize_weights=True,
    )


def simple_fsdp_qwen3_14b_tp4_fsdp16_fullac_mxfp8() -> GraphTrainer.Config:
    return simple_fsdp_qwen3_14b_tp4_fsdp16_fullac_mxfp8_wprequant()


def simple_fsdp_qwen3_14b_tp4_fsdp16_fullac_mxfp8_wprequant() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_mxfp8_config(
        "14B",
        tensor_parallel_degree=4,
        global_batch_size=16,
        prequantize_weights=True,
    )


def simple_fsdp_qwen3_32b_tp4_fsdp16_fullac_mxfp8_wprequant() -> GraphTrainer.Config:
    return _neuron_qwen3_simple_fsdp_mxfp8_config(
        "32B",
        tensor_parallel_degree=4,
        global_batch_size=16,
        prequantize_weights=True,
    )
