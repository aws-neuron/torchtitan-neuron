# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

from dataclasses import dataclass

import torch

from torchtitan.experiments.graph_trainer.simple_fsdp import (
    disable_active_parametrization,
)
from torchtitan.models.common.attention import AttentionMasksType, VarlenAttention
from torchtitan.models.gpt_oss import GptOssModel

from torchtitan_neuron.models.common.varlen import host_varlen_metadata


class GraphTrainerGptOssModel(GptOssModel):
    @dataclass(kw_only=True, slots=True)
    class Config(GptOssModel.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)

    def init_weights(self, *args, **kwargs):
        with disable_active_parametrization():
            super().init_weights(*args, **kwargs)

    def get_attention_masks(self, positions: torch.Tensor) -> AttentionMasksType:
        inner_attention = self.config.layers[0].attention.inner_attention
        if isinstance(inner_attention, VarlenAttention.Config):
            return host_varlen_metadata(
                super().get_attention_masks, positions, compiled=True
            )
        return super().get_attention_masks(positions)
