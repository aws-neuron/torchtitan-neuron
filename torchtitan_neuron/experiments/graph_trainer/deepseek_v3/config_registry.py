# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""DeepSeek-V3 recipes that require NKI kernels and the Neuron JIT path."""

from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.experiments.graph_trainer.deepseek_v3 import model_registry
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer

from torchtitan_neuron.experiments.graph_trainer.configs import (
    apply_moe_mxfp8,
    neuron_simple_fsdp,
)
from torchtitan_neuron.models.common.recipes import (
    MXFP8_DEEPSEEK_V3_TP4_FQNS,
    neuron_compile,
)
from torchtitan_neuron.models.deepseek_v3.config_registry import (
    deepseek_v3_16b_neuron_tp4_fsdp16,
    deepseek_v3_16b_stock_gmm_tp4_fsdp16,
)


def simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16() -> GraphTrainer.Config:
    config = neuron_simple_fsdp(
        deepseek_v3_16b_neuron_tp4_fsdp16(),
        model_registry,
        model_name="simple_fsdp/deepseek_v3",
    )
    config.training.local_batch_size = 4
    config.training.global_batch_size = 64
    config.training.seq_len = 4096
    config.activation_checkpoint = SelectiveAC.Config()
    return config


def simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8() -> GraphTrainer.Config:
    return simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8_wprequant()


def simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8_wprequant() -> (
    GraphTrainer.Config
):
    """MXFP8 with every weight it converts pre-quantized."""
    return apply_moe_mxfp8(
        simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16(),
        MXFP8_DEEPSEEK_V3_TP4_FQNS,
        prequantize_weights=True,
        moe_tuning="deepseek_v3_16b_tp4_b1024_1x32_prequant",
    )


def simple_fsdp_deepseek_v3_16b_stock_gmm_tp4_fsdp16() -> GraphTrainer.Config:
    """``deepseek_v3_16b_stock_gmm_tp4_fsdp16`` compiled with SimpleFSDP (JIT)."""
    base = deepseek_v3_16b_stock_gmm_tp4_fsdp16()
    base.compile = neuron_compile()
    return neuron_simple_fsdp(
        base, model_registry, model_name="simple_fsdp/deepseek_v3"
    )
