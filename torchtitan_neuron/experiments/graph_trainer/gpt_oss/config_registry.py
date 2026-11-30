# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""GPT-OSS recipes that require NKI kernels and the Neuron JIT path."""

from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer

from torchtitan_neuron.experiments.graph_trainer.configs import (
    apply_moe_mxfp8,
    neuron_simple_fsdp,
)
from torchtitan_neuron.models.common.activation_checkpoint import GroupedMmSelectiveAC
from torchtitan_neuron.models.common.recipes import MXFP8_ATTENTION_FQNS, neuron_compile
from torchtitan_neuron.models.gpt_oss.config_registry import (
    gpt_oss_120b_nki_tp4_fsdp64_4node,
    gpt_oss_20b_nki_tp4_fsdp16,
    gpt_oss_20b_stock_gmm_tp4_fsdp16,
)

from . import model_registry


def simple_fsdp_gpt_oss_20b_nki_tp4_fsdp16() -> GraphTrainer.Config:
    config = neuron_simple_fsdp(
        gpt_oss_20b_nki_tp4_fsdp16(),
        model_registry,
        model_name="simple_fsdp/gpt_oss",
    )
    config.training.local_batch_size = 4
    config.training.seq_len = 4096
    config.activation_checkpoint = FullAC.Config()
    return config


def simple_fsdp_gpt_oss_20b_nki_tp2_fsdp32_mxfp8() -> GraphTrainer.Config:
    """``simple_fsdp_gpt_oss_20b_nki_tp4_fsdp16`` at TP2 (FSDP32), SelectiveAC and local
    batch 2, MXFP8 attention and experts."""
    config = simple_fsdp_gpt_oss_20b_nki_tp4_fsdp16()
    # MXFP8 needs the per-rank expert width in multiples of 32: 2880 / 2 = 1440 is, 2880 / 4 = 720 is not.
    config.parallelism.tensor_parallel_degree = 2
    # SelectiveAC and local batch 2 are the trn3 MXFP8 speed settings.
    config.activation_checkpoint = SelectiveAC.Config()
    config.training.local_batch_size = 2
    return apply_moe_mxfp8(
        config, MXFP8_ATTENTION_FQNS, moe_tuning="gpt_oss_20b_tp2_b512_1x32"
    )


def simple_fsdp_gpt_oss_120b_nki_tp4_fsdp64_4node() -> GraphTrainer.Config:
    """SimpleFSDP twin of gpt_oss_120b_nki_tp4_fsdp64_4node (TP4 x FSDP64, 256 ranks).

    Keeps the FSDP2 recipe's local batch of 1, so the two compare at the same global batch.
    """
    config = neuron_simple_fsdp(
        gpt_oss_120b_nki_tp4_fsdp64_4node(),
        model_registry,
        model_name="simple_fsdp/gpt_oss",
    )
    config.training.seq_len = 4096
    config.activation_checkpoint = FullAC.Config()
    return config


def simple_fsdp_gpt_oss_20b_stock_gmm_tp4_fsdp16() -> GraphTrainer.Config:
    """``gpt_oss_20b_stock_gmm_tp4_fsdp16`` compiled with SimpleFSDP (JIT)."""
    base = gpt_oss_20b_stock_gmm_tp4_fsdp16()
    base.compile = neuron_compile()
    base.activation_checkpoint = GroupedMmSelectiveAC.Config()
    return neuron_simple_fsdp(base, model_registry, model_name="simple_fsdp/gpt_oss")
