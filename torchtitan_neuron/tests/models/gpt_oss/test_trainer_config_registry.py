# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

# ruff: noqa: E402

import dataclasses

import pytest
import torch

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.components.quantization.utils import has_quantization
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.gpt_oss import model_registry
from torchtitan.tools.utils import has_neuron_capability

from torchtitan_neuron.components.quantization.mx_moe import (
    NeuronMXFP8GroupedExpertsConverter,
)
from torchtitan_neuron.models.gpt_oss.config_registry import (
    gpt_oss_120b_nki_tp4_fsdp64_4node,
    gpt_oss_20b_nki_tp2_fsdp32_mxfp8,
    gpt_oss_20b_nki_tp4_fsdp16,
)
from torchtitan_neuron.models.gpt_oss.nki_attention import NKIFlashAttentionWrapper
from torchtitan_neuron.models.gpt_oss.nki_moe import NKIMoE, to_nki_moe_config
from torchtitan_neuron.tests.models.common.mxfp8_test_utils import assert_nki_wrapx

_PARAM_SHAPES = {
    "mlp1_weight": (4, 8, 2, 6),
    "mlp1_bias": (4, 2, 6),
    "mlp2_weight": (4, 6, 8),
    "mlp2_bias": (4, 8),
}
_STOCK_NAMES = {
    "mlp1_weight": "mlp1_weight_EGD",
    "mlp1_bias": "mlp1_bias_EG",
    "mlp2_weight": "mlp2_weight_EDF",
    "mlp2_bias": "mlp2_bias_ED",
}


def _init(fn, shape, seed):
    torch.manual_seed(seed)
    tensor = torch.empty(shape)
    fn(tensor)
    return tensor


def test_to_nki_moe_config_keeps_stock_router_and_init():
    stock = model_registry("20b").model.layers[3].moe
    nki = to_nki_moe_config(stock)

    assert isinstance(nki, NKIMoE.Config)
    assert nki.num_experts == stock.num_experts
    assert nki.load_balance_coeff == stock.load_balance_coeff
    assert nki.router.top_k == nki.experts.top_k == stock.router.top_k
    assert nki.router.gate == stock.router.gate
    assert nki.experts.swiglu_limit == stock.experts.swiglu_limit

    for name, shape in _PARAM_SHAPES.items():
        stock_init = stock.experts.param_init[_STOCK_NAMES[name]]
        expected = _init(stock_init, shape, seed=7)
        if name == "mlp1_bias":
            # GPT-OSS adds +1 to the up bias (index 1 of the packed gate/up axis).
            expected[:, 1, :] += 1.0
        torch.testing.assert_close(
            _init(nki.experts.param_init[name], shape, seed=7), expected
        )


def test_gpt_oss_nki_recipe_uses_nki_modules():
    config = gpt_oss_20b_nki_tp4_fsdp16()
    model = config.model_spec.model
    model.update_from_config(config=config)

    for layer in model.layers:
        assert isinstance(layer.moe, NKIMoE.Config)
        assert isinstance(
            layer.attention.inner_attention, NKIFlashAttentionWrapper.Config
        )
        assert layer.attention.rope.use_prefix_cache_for_positions is True
        # Placements come from NKIFlashAttentionWrapper.Config.set_sharding_config.
        assert set(
            layer.attention.inner_attention.sharding_config.in_src_shardings
        ) == {
            "q",
            "k",
            "v",
            "sinks",
        }


def test_gpt_oss_120b_nki_recipe_is_tp4_fsdp64_on_four_nodes():
    config = gpt_oss_120b_nki_tp4_fsdp64_4node()
    model = config.model_spec.model
    model.update_from_config(config=config)

    assert config.model_spec.name == "gpt_oss"
    assert config.model_spec.flavor == "120b"
    assert (model.dim, model.vocab_size, len(model.layers)) == (2880, 201088, 36)
    for layer in model.layers:
        assert isinstance(layer.moe, NKIMoE.Config)
        assert (layer.moe.num_experts, layer.moe.router.top_k) == (128, 4)
        assert layer.moe.experts.hidden_dim == 2880
        assert isinstance(
            layer.attention.inner_attention, NKIFlashAttentionWrapper.Config
        )
        assert layer.attention.rope.use_prefix_cache_for_positions is True

    # The GPT-OSS NKI MoE is TP-only, so 256 ranks resolve to TP4 x FSDP64 with no EP.
    parallel_dims = ParallelDims.from_config(config.parallelism, world_size=256)
    assert (parallel_dims.tp, parallel_dims.dp_shard, parallel_dims.ep) == (4, 64, 1)
    assert (parallel_dims.dp_replicate, parallel_dims.pp, parallel_dims.cp) == (1, 1, 1)

    # Same training recipe as the 20B one; only the model flavor differs.
    base = gpt_oss_20b_nki_tp4_fsdp16()
    for field in ("training", "parallelism", "compile", "optimizer", "lr_scheduler"):
        assert getattr(config, field) == getattr(base, field)


def test_mxfp8_experts_converter_rejects_prequantization_for_gpt_oss():
    """GPT-OSS's MXFP8 experts do not implement the pre-quantized path: no mixin and no
    `prequantize_weights` field. Passing the flag down anyway would be accepted and
    ignored."""
    pytest.importorskip("torchtitan_neuron.models.gpt_oss.nki_moe_mxfp8")
    model = gpt_oss_20b_nki_tp4_fsdp16().model_spec.model

    with pytest.raises(ValueError, match="does not implement the pre-quantized"):
        NeuronMXFP8GroupedExpertsConverter.Config(
            prequantize_weights=True
        ).build().convert(model)


def test_mxfp8_experts_converter_converts_gpt_oss_experts():
    mx = pytest.importorskip("torchtitan_neuron.models.gpt_oss.nki_moe_mxfp8")
    model = gpt_oss_20b_nki_tp4_fsdp16().model_spec.model
    bf16_layers = [(layer.moe.router, layer.moe.experts) for layer in model.layers]

    model = NeuronMXFP8GroupedExpertsConverter.Config().build().convert(model)

    for layer, (router, bf16_experts) in zip(model.layers, bf16_layers, strict=True):
        experts = layer.moe.experts
        assert type(experts) is mx.MXFP8NKIGroupedExperts.Config
        assert (experts.quant_scheme, experts.save_gate_up_proj_act) == ("1x32", True)
        # The bf16 experts' fields, including the biases' init, carry over.
        for field in ("dim", "hidden_dim", "num_experts", "top_k", "swiglu_limit"):
            assert getattr(experts, field) == getattr(bf16_experts, field)
        assert experts.param_init == bf16_experts.param_init
        assert layer.moe.router is router  # only the experts change


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
def test_gpt_oss_20b_mxfp8_is_the_bf16_recipe_at_tp2_sac_lbs2_with_mxfp8():
    from torchtitan_neuron.models.common.nki_mxfp8_utils import read_tuning
    from torchtitan_neuron.models.common.recipes import mxfp8_moe_tuning

    mx = pytest.importorskip("torchtitan_neuron.models.gpt_oss.nki_moe_mxfp8")
    tuning = read_tuning(mxfp8_moe_tuning("gpt_oss_20b_tp2_b512_1x32"), "1x32")
    config = gpt_oss_20b_nki_tp2_fsdp32_mxfp8()
    bf16 = gpt_oss_20b_nki_tp4_fsdp16()
    model = config.model_spec.model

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
