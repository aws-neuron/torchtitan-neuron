# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

import pytest

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.common.attention import FlexAttention, VarlenAttention
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.gpt_oss.moe import GptOssGroupedExperts

from torchtitan_neuron.experiments.graph_trainer.deepseek_v3.config_registry import (
    simple_fsdp_deepseek_v3_16b_stock_gmm_tp4_fsdp16,
)
from torchtitan_neuron.experiments.graph_trainer.gpt_oss.config_registry import (
    simple_fsdp_gpt_oss_20b_stock_gmm_tp4_fsdp16,
)
from torchtitan_neuron.experiments.graph_trainer.qwen3.config_registry import (
    qwen3_30b_a3b_stock_gmm_tp4_fsdp16_simplefsdp,
)
from torchtitan_neuron.models.common.activation_checkpoint import GroupedMmSelectiveAC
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
    (qwen3_30b_a3b_stock_gmm_tp4_fsdp16, GroupedExperts.Config),
    (qwen3_30b_a3b_stock_gmm_tp4_fsdp16_simplefsdp, GroupedExperts.Config),
    (deepseek_v3_16b_stock_gmm_tp4_fsdp16, GroupedExperts.Config),
    (simple_fsdp_deepseek_v3_16b_stock_gmm_tp4_fsdp16, GroupedExperts.Config),
    (gpt_oss_20b_stock_gmm_tp4_fsdp16, GptOssGroupedExperts.Config),
    (simple_fsdp_gpt_oss_20b_stock_gmm_tp4_fsdp16, GptOssGroupedExperts.Config),
]


@pytest.mark.parametrize(
    "factory, experts_cls", _RECIPES, ids=[f.__name__ for f, _ in _RECIPES]
)
def test_stock_gmm_recipe_finalizes_with_stock_experts(factory, experts_cls):
    config = factory()
    config.model_spec.model.update_from_config(config=config)

    assert config.parallelism.tensor_parallel_degree == 4
    for layer in config.model_spec.model.layers:
        assert layer.attention.rope.use_prefix_cache_for_positions is True
        if getattr(layer, "moe", None) is not None:
            assert type(layer.moe.experts) is experts_cls
            assert layer.moe.experts.sharding_config is not None


_SIMPLE_FSDP_RECIPES = [
    qwen3_30b_a3b_stock_gmm_tp4_fsdp16_simplefsdp,
    simple_fsdp_deepseek_v3_16b_stock_gmm_tp4_fsdp16,
    simple_fsdp_gpt_oss_20b_stock_gmm_tp4_fsdp16,
]


@pytest.mark.parametrize("factory", _SIMPLE_FSDP_RECIPES, ids=lambda f: f.__name__)
def test_stock_gmm_simple_fsdp_recipe_settings(factory):
    config = factory()

    assert config.compile.enable is True
    assert config.compile.backend == "neuron"


_ALL_RECIPES = [factory for factory, _ in _RECIPES] + [
    qwen3_30b_a3b_stock_gmm_fused_combine_tp4_fsdp16,
    deepseek_v3_16b_stock_gmm_fused_combine_tp4_fsdp16,
    gpt_oss_20b_stock_gmm_fused_combine_tp4_fsdp16,
]


@pytest.mark.parametrize("factory", _ALL_RECIPES, ids=lambda f: f.__name__)
def test_stock_gmm_recipe_training_settings(factory):
    config = factory()

    assert config.training.local_batch_size == 4
    assert config.training.global_batch_size == 64
    assert config.training.seq_len == 4096
    assert config.parallelism.tensor_parallel_degree == 4
    assert config.parallelism.data_parallel_shard_degree == -1


@pytest.mark.parametrize("factory", _ALL_RECIPES, ids=lambda f: f.__name__)
def test_stock_gmm_recipe_uses_selective_ac(factory):
    assert isinstance(factory().activation_checkpoint, SelectiveAC.Config)


# Recipes that also save expert up-projection grouped_mm outputs: (outputs, layer frequency).
# The others keep SelectiveAC.
_GROUPED_MM_SAC_RECIPES = {
    deepseek_v3_16b_stock_gmm_tp4_fsdp16: ("gate_up", 1),
    deepseek_v3_16b_stock_gmm_fused_combine_tp4_fsdp16: ("gate_up", 1),
    simple_fsdp_deepseek_v3_16b_stock_gmm_tp4_fsdp16: ("gate_up", 1),
    gpt_oss_20b_stock_gmm_tp4_fsdp16: ("gate_up", 1),
    gpt_oss_20b_stock_gmm_fused_combine_tp4_fsdp16: ("gate_up", 1),
    simple_fsdp_gpt_oss_20b_stock_gmm_tp4_fsdp16: ("gate_up", 1),
    qwen3_30b_a3b_stock_gmm_tp4_fsdp16_simplefsdp: ("up", 1),
}


@pytest.mark.parametrize("factory", _ALL_RECIPES, ids=lambda f: f.__name__)
def test_stock_gmm_recipe_grouped_mm_save_policy(factory):
    ac = factory().activation_checkpoint
    if factory in _GROUPED_MM_SAC_RECIPES:
        assert type(ac) is GroupedMmSelectiveAC.Config
        save, freq = _GROUPED_MM_SAC_RECIPES[factory]
        assert ac.save_grouped_mm == save
        assert ac.grouped_mm_layer_freq == freq
    else:
        assert type(ac) is SelectiveAC.Config


_GPT_OSS_RECIPES = {
    gpt_oss_20b_stock_gmm_tp4_fsdp16,
    gpt_oss_20b_stock_gmm_fused_combine_tp4_fsdp16,
    simple_fsdp_gpt_oss_20b_stock_gmm_tp4_fsdp16,
}


@pytest.mark.parametrize("factory", _ALL_RECIPES, ids=lambda f: f.__name__)
def test_stock_gmm_recipe_uses_upstream_attention(factory):
    config = factory()
    config.model_spec.model.update_from_config(config=config)

    # The document masks are built from the positions this dataloader emits.
    assert type(config.dataloader) is HuggingFaceTextDataLoader.Config
    attentions = [layer.attention for layer in config.model_spec.model.layers]
    assert all(a.rope.use_prefix_cache_for_positions for a in attentions)
    if factory in _GPT_OSS_RECIPES:
        assert {type(a.inner_attention) for a in attentions} == {VarlenAttention.Config}
        assert [a.sliding_window_size for a in attentions[:2]] == [128, None]
        windows = {
            a.sliding_window_size: a.inner_attention.window_size for a in attentions
        }
        assert windows == {128: (127, 0), None: (-1, 0)}
    else:
        assert {type(a.inner_attention) for a in attentions} == {FlexAttention.Config}
