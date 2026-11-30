# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

import dataclasses
import inspect

import pytest

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.quantization.utils import has_quantization
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.models.common.attention import ScaledDotProductAttention
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.qwen3 import (
    config_registry as core_config_registry,
    model_registry as core_model_registry,
    qwen3_configs,
)
from torchtitan.tools.utils import has_neuron_capability

from torchtitan_neuron.components.quantization import torchao_supports_neuron
from torchtitan_neuron.components.quantization.mx_moe import (
    NeuronMXFP8GroupedExpertsConverter,
)
from torchtitan_neuron.models.qwen3 import config_registry, model_registry, nki_moe
from torchtitan_neuron.tests.models.common.mxfp8_test_utils import assert_nki_wrapx


def _config_factories():
    factories = []
    for name, factory in inspect.getmembers(config_registry, inspect.isfunction):
        if (
            not name.startswith("qwen3_")
            or factory.__module__ != config_registry.__name__
        ):
            continue
        if any(
            parameter.default is inspect.Parameter.empty
            for parameter in inspect.signature(factory).parameters.values()
        ):
            continue
        # MXFP8 recipes attach a torchao-backed converter at build time; skip them
        # unless torchao with Neuron support is installed (public torchao lacks it).
        marks = (
            pytest.mark.skipif(
                not torchao_supports_neuron() or not has_neuron_capability("mxfp8"),
                reason="MXFP8 configs require torchao with Neuron support and trn3",
            )
            if "mxfp8" in name
            else ()
        )
        factories.append(pytest.param(factory, id=name, marks=marks))
    return factories


@pytest.fixture
def recipe_config(config_factory):
    if "mxfp8" in config_factory.__name__:
        pytest.importorskip("torchao")
    return config_factory()


@pytest.mark.parametrize("config_factory", _config_factories())
def test_trainer_recipes_finalize_model_sharding(recipe_config):
    config = recipe_config

    config.model_spec.model.update_from_config(config=config)

    for layer in config.model_spec.model.layers:
        moe = layer.moe
        if isinstance(moe, nki_moe.NKIMoE.Config):
            assert moe.sharding_config is not None
            assert moe.router.gate.sharding_config is not None
            assert moe.experts.sharding_config is not None


def test_model_map_contains_moe_presets_only():
    assert set(config_registry._QWEN3_NKI_MOE_PRESETS) == {
        "30B-A3B",
        "235B-A22B",
    }


def test_qwen3_235b_base_recipe_is_neuron_owned_and_importable():
    assert not hasattr(core_config_registry, "qwen3_235b_a22b")

    config = config_registry.qwen3_235b_a22b()

    assert config.model_spec.flavor == "235B-A22B"
    assert config.hf_assets_path == "./assets/hf/Qwen3-235B-A22B"
    assert config.training.seq_len == 4096
    assert isinstance(config.activation_checkpoint, FullAC.Config)


def test_scaled_235b_model_flavor_is_neuron_owned():
    assert "235B-A22B-scaled" not in qwen3_configs

    config = model_registry("235B-A22B-scaled", attn_backend="sdpa").model

    assert config.dim == 1024
    assert len(config.layers) == 2
    assert config.layers[0].moe.num_experts == 16
    assert config.layers[0].moe.router.top_k == 4


def test_eager_and_compile_recipes_select_the_same_nki_model():
    eager = config_registry.qwen3_30b_a3b_nki_fullac_eager()
    compiled = config_registry.qwen3_30b_a3b_nki_fullac_compile()

    for config in (eager, compiled):
        assert config.model_spec.flavor == "30B-A3B-nki"
        assert len(config.model_spec.model.layers) == 48
        assert config.training.steps == 10
        assert config.dataloader.dataset == "c4_test"

    assert eager.compile.enable is False
    assert eager.override.imports == []
    assert compiled.compile.enable is True
    assert compiled.compile.backend == "neuron"
    assert compiled.compile.components == ["model", "loss", "grad_clip"]
    assert compiled.override.imports == []


def test_mxfp8_experts_converter_moves_the_routed_experts():
    mx = pytest.importorskip("torchtitan_neuron.models.qwen3.nki_moe_mxfp8")
    model = config_registry.qwen3_30b_a3b_nki_fullac_eager().model_spec.model
    bf16_layers = [(layer.moe.router, layer.moe.experts) for layer in model.layers]

    model = NeuronMXFP8GroupedExpertsConverter.Config().build().convert(model)

    for layer, (router, bf16_experts) in zip(model.layers, bf16_layers, strict=True):
        experts = layer.moe.experts
        assert type(experts) is mx.MXFP8NKIGroupedExperts.Config
        assert (experts.quant_scheme, experts.save_gate_up_proj_act) == ("1x32", True)
        assert (
            experts.dim,
            experts.hidden_dim,
            experts.num_experts,
            experts.top_k,
        ) == (
            bf16_experts.dim,
            bf16_experts.hidden_dim,
            bf16_experts.num_experts,
            bf16_experts.top_k,
        )
        assert layer.moe.router is router  # only the experts change


def test_mxfp8_experts_converter_routes_prequantization_to_routed_experts():
    pytest.importorskip("torchtitan_neuron.models.qwen3.nki_moe_mxfp8")
    model = config_registry.qwen3_30b_a3b_nki_fullac_eager().model_spec.model
    converter = NeuronMXFP8GroupedExpertsConverter.Config(prequantize_weights=True)

    converted = converter.build().convert(model)

    # True resolves to before_gather, as in the dense path.
    for layer in converted.layers:
        experts = layer.moe.experts
        assert experts.prequantize_weights is True


def test_mxfp8_experts_converter_rejects_prequantized_neuron_ep_experts():
    """The neuron_ep experts have no pre-quantized path: the ops implement the kernels'
    routed mode only."""
    pytest.importorskip("torchtitan_neuron.models.qwen3.nki_moe_mxfp8")
    model = config_registry.qwen3_235b_a22b_neuron().model_spec.model
    converter = NeuronMXFP8GroupedExpertsConverter.Config(prequantize_weights=True)

    with pytest.raises(ValueError, match="does not implement the pre-quantized"):
        converter.build().convert(model)


@pytest.mark.parametrize(
    "config_factory",
    [
        case
        for case in _config_factories()
        if "nki" not in case.id and "235b" not in case.id
    ],
)
def test_dense_recipes_select_core_prefix_rope(recipe_config):
    config = recipe_config

    for layer in config.model_spec.model.layers:
        assert type(layer.attention.rope) is CosSinRoPE.Config
        assert layer.attention.rope.use_prefix_cache_for_positions is True
    assert config.override.imports == []
    if config.compile.enable:
        assert "grad_clip" in config.compile.components


def test_neuron_recipe_does_not_change_core_model_positions():
    config_registry.qwen3_8b_tp4_fsdp16_sac()
    model = core_model_registry("8B").model

    assert all(
        not layer.attention.rope.use_prefix_cache_for_positions
        for layer in model.layers
    )


def _lr(config):
    return config.optimizer.param_groups[0].optimizer_kwargs["lr"]


def _assert_chunked_cross_entropy_loss(config):
    assert isinstance(config.loss, ChunkedLossWrapper.Config)
    assert isinstance(config.loss.loss_fn, CrossEntropyLoss.Config)


def _assert_sdpa(config):
    assert isinstance(
        config.model_spec.model.layers[0].attention.inner_attention,
        ScaledDotProductAttention.Config,
    )


def test_qwen3_8b_dense_eager_contract():
    config = config_registry.qwen3_8b_tp1_fsdp64_fullac_eager()

    assert config.model_spec.name == "qwen3"
    assert config.model_spec.flavor == "8B"
    _assert_chunked_cross_entropy_loss(config)
    _assert_sdpa(config)
    assert config.parallelism.tensor_parallel_degree == 1
    assert config.parallelism.data_parallel_shard_degree == -1
    assert config.training.local_batch_size == 1
    assert config.training.global_batch_size == 64
    assert _lr(config) == 8e-4
    assert isinstance(config.activation_checkpoint, FullAC.Config)
    assert config.compile.enable is False
    assert config.override.imports == []


def test_qwen3_8b_dense_compile_contract():
    config = config_registry.qwen3_8b_tp1_fsdp64_fullac_compile()

    assert config.model_spec.name == "qwen3"
    assert config.model_spec.flavor == "8B"
    _assert_chunked_cross_entropy_loss(config)
    _assert_sdpa(config)
    assert config.parallelism.tensor_parallel_degree == 1
    assert config.parallelism.data_parallel_shard_degree == -1
    assert config.training.local_batch_size == 1
    assert config.training.global_batch_size == 64
    assert _lr(config) == 8e-4
    assert isinstance(config.activation_checkpoint, FullAC.Config)
    assert config.compile.enable is True
    assert config.compile.backend == "neuron"
    assert config.compile.components == ["model", "loss", "grad_clip"]
    assert config.override.imports == []


def test_qwen3_32b_dense_compile_contract():
    config = config_registry.qwen3_32b_tp4_fsdp16_fullac_compile()

    assert config.model_spec.name == "qwen3"
    assert config.model_spec.flavor == "32B"
    _assert_chunked_cross_entropy_loss(config)
    _assert_sdpa(config)
    assert config.parallelism.tensor_parallel_degree == 4
    assert config.parallelism.data_parallel_shard_degree == -1
    assert config.training.local_batch_size == 1
    assert config.training.global_batch_size == 16
    assert _lr(config) == 8e-4
    assert isinstance(config.activation_checkpoint, FullAC.Config)
    assert config.compile.enable is True
    assert config.compile.backend == "neuron"
    assert config.compile.components == ["model", "loss", "grad_clip"]
    assert config.override.imports == []


@pytest.mark.parametrize(
    "name",
    [
        "qwen3_235b_a22b_neuron",
        "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile",
        "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile",
        "qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile",
        "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile",
    ],
)
def test_qwen3_235b_neuron_ep_sac_recomputes_moe_expert_kernels(name):
    ac = getattr(config_registry, name)().activation_checkpoint
    assert isinstance(ac, SelectiveAC.Config)
    assert ac.save_moe_expert_kernels is False


def test_selective_ac_saves_moe_expert_kernels_by_default():
    # Recipes that do not opt out (e.g. the EP1 routed Qwen3-30B SAC entries).
    assert SelectiveAC.Config().save_moe_expert_kernels is True


def test_qwen3_235b_production_recipe():
    config = config_registry.qwen3_235b_a22b_neuron()

    assert config.model_spec.flavor == "235B-A22B-neuron"
    assert len(config.model_spec.model.layers) == 94
    assert config.training.seq_len == 4096
    assert config.parallelism.tensor_parallel_degree == 4
    assert config.parallelism.data_parallel_shard_degree == 32
    assert config.parallelism.data_parallel_replicate_degree == 4
    assert config.parallelism.pipeline_parallel_degree == 2
    assert config.parallelism.expert_parallel_degree == 128
    assert config.compile.enable is True
    assert config.compile.backend == "neuron"
    for layer in config.model_spec.model.layers:
        assert isinstance(layer.moe.experts, nki_moe.BWMMGroupedExperts.Config)


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
def test_qwen3_8b_mxfp8_runs_the_nki_wrapx_linears():
    model = config_registry.qwen3_8b_mxfp8().model_spec.model
    quantized = [
        linear
        for _fqn, linear, _parent, _attr in model.traverse(Linear.Config)
        if has_quantization(linear)
    ]
    assert quantized
    for linear in quantized:
        assert_nki_wrapx(linear.backend_options)


_DENSE_MXFP8_BASES = [
    "qwen3_0_6b_tp1_fsdp64_sac_eager",
    "qwen3_0_6b_tp1_fsdp64_fullac_compile",
    "qwen3_1_7b_tp1_fsdp64_fullac_eager",
    "qwen3_1_7b_tp1_fsdp64_fullac_compile",
    "qwen3_4b_tp4_fsdp16_sac_eager",
    "qwen3_4b_tp4_fsdp16_sac_compile",
    "qwen3_8b_tp1_fsdp64_fullac_eager",
    "qwen3_8b_tp1_fsdp64_fullac_compile",
    "qwen3_14b_tp4_fsdp16_fullac_eager",
    "qwen3_14b_tp4_fsdp16_fullac_compile",
    "qwen3_32b_tp4_fsdp16_fullac_eager",
    "qwen3_32b_tp4_fsdp16_fullac_compile",
]
_MOE_MXFP8_BASES = [
    "qwen3_30b_a3b_nki_fullac_eager",
    "qwen3_30b_a3b_nki_fullac_compile",
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep",
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile",
    "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile",
    "qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile",
    "qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile",
]
# What a sibling sets on top of its bf16 recipe: (parallelism, training) fields.
_MXFP8_SPEED_SETTINGS = {
    "qwen3_0_6b_tp1_fsdp64_sac_eager": (
        {},
        {"local_batch_size": 4, "global_batch_size": 256},
    ),
    "qwen3_0_6b_tp1_fsdp64_fullac_compile": (
        {},
        {"local_batch_size": 4, "global_batch_size": 256},
    ),
    "qwen3_1_7b_tp1_fsdp64_fullac_eager": (
        {},
        {"local_batch_size": 4, "global_batch_size": 256},
    ),
    "qwen3_1_7b_tp1_fsdp64_fullac_compile": (
        {},
        {"local_batch_size": 4, "global_batch_size": 256},
    ),
    "qwen3_4b_tp4_fsdp16_sac_eager": (
        {},
        {"local_batch_size": 2, "global_batch_size": 32},
    ),
    "qwen3_4b_tp4_fsdp16_sac_compile": (
        {},
        {"local_batch_size": 2, "global_batch_size": 32},
    ),
}


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
@pytest.mark.parametrize("base", _DENSE_MXFP8_BASES + _MOE_MXFP8_BASES)
def test_mxfp8_siblings_quantize_only_their_fqns(base):
    moe = base in _MOE_MXFP8_BASES
    fqns = ["attention"] if moe else ["layers"]
    config = getattr(config_registry, f"{base}_mxfp8")()
    bf16 = getattr(config_registry, base)()
    model = config.model_spec.model

    for fqn, linear, _parent, _attr in model.traverse(Linear.Config):
        assert has_quantization(linear) == any(t in fqn for t in fqns), fqn
        if has_quantization(linear):
            assert_nki_wrapx(linear.backend_options)
    experts = [layer.moe.experts for layer in model.layers if layer.moe is not None]
    assert bool(experts) is moe
    for expert in experts:
        assert expert.quant_scheme == "1x32"
        assert getattr(expert, "prequantize_weights", False) is False
    assert config.compile == bf16.compile
    parallelism, training = _MXFP8_SPEED_SETTINGS.get(base, ({}, {}))
    assert config.parallelism == dataclasses.replace(bf16.parallelism, **parallelism)
    assert config.training == dataclasses.replace(bf16.training, **training)
    assert type(config.activation_checkpoint) is type(bf16.activation_checkpoint)
