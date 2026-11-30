# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

import pytest

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.config import derive
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher

from torchtitan_neuron.models.common.activation_checkpoint import GroupedMmSelectiveAC
from torchtitan_neuron.models.common.token_dispatcher import NeuronTokenDispatcher
from torchtitan_neuron.models.deepseek_v3.config_registry import (
    deepseek_v3_16b_stock_gmm_fused_combine_tp4_fsdp16,
    deepseek_v3_16b_stock_gmm_tp4_fsdp16,
)
from torchtitan_neuron.models.gpt_oss.config_registry import (
    gpt_oss_20b_stock_gmm_fused_combine_tp4_fsdp16,
    gpt_oss_20b_stock_gmm_tp4_fsdp16,
)
from torchtitan_neuron.models.qwen3.config_registry import (
    qwen3_30b_a3b_stock_gmm_fused_combine_tp4_fsdp16,
    qwen3_30b_a3b_stock_gmm_tp4_fsdp16,
)

_RECIPES = [
    (
        qwen3_30b_a3b_stock_gmm_fused_combine_tp4_fsdp16,
        qwen3_30b_a3b_stock_gmm_tp4_fsdp16,
    ),
    (
        deepseek_v3_16b_stock_gmm_fused_combine_tp4_fsdp16,
        deepseek_v3_16b_stock_gmm_tp4_fsdp16,
    ),
    (gpt_oss_20b_stock_gmm_fused_combine_tp4_fsdp16, gpt_oss_20b_stock_gmm_tp4_fsdp16),
]
_IDS = [f.__name__ for f, _ in _RECIPES]


def _dispatchers(config):
    return [
        layer.moe.experts.token_dispatcher
        for layer in config.model_spec.model.layers
        if getattr(layer, "moe", None) is not None
    ]


@pytest.mark.parametrize("factory, stock", _RECIPES, ids=_IDS)
def test_fused_combine_recipe_is_stock_recipe_with_neuron_dispatcher(factory, stock):
    config = factory()
    base = stock()

    dispatchers = _dispatchers(config)
    base_dispatchers = _dispatchers(base)
    assert len(dispatchers) == len(base_dispatchers) > 0
    assert {type(d) for d in dispatchers} == {NeuronTokenDispatcher.Config}
    assert {type(d) for d in base_dispatchers} == {AllToAllTokenDispatcher.Config}
    for new, old in zip(dispatchers, base_dispatchers, strict=True):
        assert (new.num_experts, new.top_k) == (old.num_experts, old.top_k)

    assert config.override.imports == base.override.imports == []
    for layer in config.model_spec.model.layers:
        if getattr(layer, "moe", None) is not None:
            layer.moe.experts.token_dispatcher = derive(
                layer.moe.experts.token_dispatcher, AllToAllTokenDispatcher.Config
            )
    # GPT-OSS saves the gate/up grouped_mm outputs only in the fused-combine recipe.
    if type(config.activation_checkpoint) is not type(base.activation_checkpoint):
        assert isinstance(config.activation_checkpoint, GroupedMmSelectiveAC.Config)
        config.activation_checkpoint = base.activation_checkpoint
    assert config.to_dict() == base.to_dict()


@pytest.mark.parametrize("factory, stock", _RECIPES, ids=_IDS)
def test_fused_combine_recipe_keeps_dispatcher_after_update(factory, stock):
    config = factory()
    config.model_spec.model.update_from_config(config=config)
    assert {type(d) for d in _dispatchers(config)} == {NeuronTokenDispatcher.Config}
