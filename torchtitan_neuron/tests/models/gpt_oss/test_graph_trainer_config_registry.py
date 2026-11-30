# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

# ruff: noqa: E402

import dataclasses

import pytest

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.components.optimizer import register_moe_load_balancing_hook
from torchtitan.components.quantization.utils import has_quantization
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.models.common.nn_modules import Linear
from torchtitan.tools.utils import has_neuron_capability

from torchtitan_neuron.experiments.graph_trainer.gpt_oss import (
    config_registry as graph_config_registry,
    model_registry,
)
from torchtitan_neuron.experiments.graph_trainer.gpt_oss.model import (
    GraphTrainerGptOssModel,
)
from torchtitan_neuron.experiments.graph_trainer.gpt_oss.parallelize import (
    parallelize_gptoss,
)
from torchtitan_neuron.models.gpt_oss.config_registry import (
    gpt_oss_120b_nki_tp4_fsdp64_4node,
    gpt_oss_20b_nki_tp4_fsdp16,
)
from torchtitan_neuron.models.gpt_oss.nki_attention import NKIFlashAttentionWrapper
from torchtitan_neuron.models.gpt_oss.nki_moe import NKIMoE
from torchtitan_neuron.tests.models.common.mxfp8_test_utils import assert_nki_wrapx


def test_simple_fsdp_gpt_oss_neuron_config_contract():
    base = gpt_oss_20b_nki_tp4_fsdp16()
    config = graph_config_registry.simple_fsdp_gpt_oss_20b_nki_tp4_fsdp16()

    assert config.model_spec.name == "simple_fsdp/gpt_oss"
    assert config.model_spec.flavor == base.model_spec.flavor == "20b"
    assert isinstance(config.model_spec.model, GraphTrainerGptOssModel.Config)
    assert config.model_spec.parallelize_fn is parallelize_gptoss
    assert config.model_spec.post_optimizer_build_fn is register_moe_load_balancing_hook

    assert isinstance(config.compile, GraphTrainerCompileConfig)
    assert config.compile.enable is True
    assert config.compile.backend == "neuron"
    assert config.compile.mode == "jit"
    assert config.compile.components == ["model", "loss", "grad_clip"]
    assert isinstance(config.activation_checkpoint, FullAC.Config)

    for layer in config.model_spec.model.layers:
        assert isinstance(layer.moe, NKIMoE.Config)
        assert isinstance(
            layer.attention.inner_attention,
            NKIFlashAttentionWrapper.Config,
        )


def test_simple_fsdp_gpt_oss_120b_matches_fsdp2_recipe():
    base = gpt_oss_120b_nki_tp4_fsdp64_4node()
    config = graph_config_registry.simple_fsdp_gpt_oss_120b_nki_tp4_fsdp64_4node()

    assert config.model_spec.name == "simple_fsdp/gpt_oss"
    assert config.model_spec.flavor == base.model_spec.flavor == "120b"
    assert isinstance(config.model_spec.model, GraphTrainerGptOssModel.Config)
    assert config.model_spec.parallelize_fn is parallelize_gptoss
    assert len(config.model_spec.model.layers) == 36
    for layer in config.model_spec.model.layers:
        assert isinstance(layer.moe, NKIMoE.Config)
        assert layer.moe.num_experts == 128

    assert isinstance(config.compile, GraphTrainerCompileConfig)
    assert (config.compile.backend, config.compile.mode) == ("neuron", "jit")
    assert isinstance(config.activation_checkpoint, FullAC.Config)
    # Same batch and parallelism as the FSDP2 recipe, so the two entries compare one-to-one.
    assert config.training.local_batch_size == base.training.local_batch_size == 1
    assert config.training.seq_len == base.training.seq_len == 4096
    assert config.parallelism == base.parallelism
    p = config.parallelism
    assert (
        p.tensor_parallel_degree,
        p.data_parallel_shard_degree,
        p.expert_parallel_degree,
    ) == (4, -1, 1)


def test_gpt_oss_model_registry_is_neuron_owned():
    model_spec = model_registry("20b")

    assert model_spec.name == "graph_trainer/gpt_oss"
    assert isinstance(model_spec.model, GraphTrainerGptOssModel.Config)
    assert model_spec.parallelize_fn is parallelize_gptoss


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
def test_simple_fsdp_gpt_oss_20b_mxfp8_is_the_bf16_recipe_at_tp2_sac_lbs2():
    from torchtitan_neuron.models.common.nki_mxfp8_utils import read_tuning
    from torchtitan_neuron.models.common.recipes import mxfp8_moe_tuning

    mx = pytest.importorskip("torchtitan_neuron.models.gpt_oss.nki_moe_mxfp8")
    tuning = read_tuning(mxfp8_moe_tuning("gpt_oss_20b_tp2_b512_1x32"), "1x32")
    config = graph_config_registry.simple_fsdp_gpt_oss_20b_nki_tp2_fsdp32_mxfp8()
    bf16 = graph_config_registry.simple_fsdp_gpt_oss_20b_nki_tp4_fsdp16()
    model = config.model_spec.model
    assert config.model_spec.name == "simple_fsdp/gpt_oss"
    assert isinstance(model, GraphTrainerGptOssModel.Config)

    quantized = []
    for fqn, linear, _parent, _attr in model.traverse(Linear.Config):
        assert has_quantization(linear) == ("attention" in fqn), fqn
        if has_quantization(linear):
            quantized.append(fqn.rsplit(".", 1)[-1])
            assert_nki_wrapx(linear.backend_options)
    assert sorted(quantized) == sorted(["wqkv", "wo"] * len(model.layers))
    for layer in model.layers:
        experts = layer.moe.experts
        assert type(experts) is mx.MXFP8NKIGroupedExperts.Config
        assert (experts.quant_scheme, experts.tuning) == ("1x32", tuning)
        assert experts.hidden_dim // config.parallelism.tensor_parallel_degree % 32 == 0

    parallel_dims = ParallelDims.from_config(config.parallelism, world_size=64)
    assert (parallel_dims.tp, parallel_dims.dp_shard, parallel_dims.ep) == (2, 32, 1)
    assert (
        dataclasses.replace(config.parallelism, tensor_parallel_degree=4)
        == bf16.parallelism
    )
    assert config.training == dataclasses.replace(bf16.training, local_batch_size=2)
    for field in ("compile", "optimizer", "lr_scheduler"):
        assert getattr(config, field) == getattr(bf16, field), field
    assert config.activation_checkpoint == SelectiveAC.Config()
