# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Neuron-native GPT-OSS trainer configs."""

from typing import Literal

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import default_adamw
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.gpt_oss import model_registry
from torchtitan.trainer import Trainer

from torchtitan_neuron.models.common.activation_checkpoint import GroupedMmSelectiveAC
from torchtitan_neuron.models.common.recipes import (
    MXFP8_ATTENTION_FQNS,
    neuron_tp4_fsdp16_trainer,
    with_mxfp8,
    with_neuron_fused_combine,
    without_compile,
)

from .nki_moe import to_nki_moe_config


def gpt_oss_20b_nki_tp4_fsdp16() -> Trainer.Config:
    return _gpt_oss_nki_tp4(flavor="20b")


def gpt_oss_120b_nki_tp4_fsdp64_4node() -> Trainer.Config:
    """GPT-OSS 120B on one 4-node Trn3 UltraServer (256 ranks): TP4 x FSDP64.

    The GPT-OSS NKI MoE is TP-only (no EP), so every rank runs all 128 experts on
    its TP shard of the expert hidden dim. FSDP takes the remaining 64-way degree
    (``data_parallel_shard_degree=-1``); 120B does not fit one node at TP4 x FSDP16.
    """
    return _gpt_oss_nki_tp4(flavor="120b")


def _gpt_oss_nki_tp4(*, flavor: str) -> Trainer.Config:
    model_spec = model_registry(flavor, attn_backend="nki")
    for layer in model_spec.model.layers:
        layer.moe = to_nki_moe_config(layer.moe)
        # Neuron does not support the RoPE gather; use the prefix-cache path.
        layer.attention.rope.use_prefix_cache_for_positions = True
    return Trainer.Config(
        compile=CompileConfig(
            enable=True,
            components=["model", "loss", "grad_clip"],
            backend="neuron",
        ),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        metrics=MetricsProcessor.Config(log_freq=1),
        model_spec=model_spec,
        dataloader=HuggingFaceTextDataLoader.Config(dataset="c4_test"),
        optimizer=default_adamw(lr=8e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=10,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=1,
            seq_len=4096,
            steps=10,
        ),
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=-1,
            tensor_parallel_degree=4,
            expert_parallel_degree=1,
        ),
        checkpoint=CheckpointManager.Config(interval=10),
        activation_checkpoint=FullAC.Config(),
    )


def _gpt_oss_20b_nki_tp2_fsdp32_mxfp8(
    config: Trainer.Config, *, linear_lowering: Literal["nki", "mlir"] = "nki"
) -> Trainer.Config:
    # MXFP8 needs the per-rank expert width in multiples of 32: 2880 / 2 = 1440 is, 2880 / 4 = 720 is not.
    config.parallelism.tensor_parallel_degree = 2
    # SelectiveAC and local batch 2 are the trn3 MXFP8 speed settings.
    config.activation_checkpoint = SelectiveAC.Config()
    config.training.local_batch_size = 2
    return with_mxfp8(
        config,
        MXFP8_ATTENTION_FQNS,
        moe_experts=True,
        moe_tuning="gpt_oss_20b_tp2_b512_1x32",
        linear_lowering=linear_lowering,
    )


def gpt_oss_20b_nki_tp2_fsdp32_mxfp8() -> Trainer.Config:
    """``gpt_oss_20b_nki_tp4_fsdp16`` at TP2 (FSDP32), SelectiveAC and local batch 2,
    MXFP8 attention and experts."""
    return _gpt_oss_20b_nki_tp2_fsdp32_mxfp8(gpt_oss_20b_nki_tp4_fsdp16())


def gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8() -> Trainer.Config:
    """``gpt_oss_20b_nki_tp2_fsdp32_mxfp8`` without torch.compile (MXFP8 only, no bf16
    twin)."""
    return _gpt_oss_20b_nki_tp2_fsdp32_mxfp8(
        without_compile(gpt_oss_20b_nki_tp4_fsdp16())
    )


def gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8_mlir() -> Trainer.Config:
    """``gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8`` with the attention linears over the
    MLIR lowering."""
    return _gpt_oss_20b_nki_tp2_fsdp32_mxfp8(
        without_compile(gpt_oss_20b_nki_tp4_fsdp16()), linear_lowering="mlir"
    )


def gpt_oss_20b_stock_gmm_tp4_fsdp16() -> Trainer.Config:
    """GPT-OSS-20B with the stock grouped_mm MoE, TP4 x FSDP16, eager."""
    config = neuron_tp4_fsdp16_trainer(
        model_registry("20b"),
        lr=8e-4,
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=10,
            decay_ratio=0.8,
            decay_type="linear",
            min_lr_factor=0.0,
        ),
        training=TrainingConfig(
            local_batch_size=4, global_batch_size=64, seq_len=4096, steps=10
        ),
    )
    config.activation_checkpoint = GroupedMmSelectiveAC.Config()
    return config


def gpt_oss_20b_stock_gmm_fused_combine_tp4_fsdp16() -> Trainer.Config:
    """``gpt_oss_20b_stock_gmm_tp4_fsdp16`` with the fused Neuron MoE combine."""
    return with_neuron_fused_combine(gpt_oss_20b_stock_gmm_tp4_fsdp16())
