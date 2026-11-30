# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

import pytest

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.models.common.nn_modules import Linear  # noqa: E402
from torchtitan.tools.utils import has_neuron_capability  # noqa: E402

from torchtitan_neuron.models.common.recipes import (  # noqa: E402
    MXFP8_DEEPSEEK_V3_TP4_FQNS,
)
from torchtitan_neuron.models.deepseek_v3 import config_registry  # noqa: E402
from torchtitan_neuron.tests.models.common.mxfp8_test_utils import (  # noqa: E402
    assert_nki_wrapx,
)


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
def test_mxfp8_sibling_quantizes_only_its_fqns_and_the_routed_experts():
    from torchtitan.components.quantization.utils import has_quantization

    config = config_registry.deepseek_v3_16b_neuron_tp4_fsdp16_mxfp8()
    bf16 = config_registry.deepseek_v3_16b_neuron_tp4_fsdp16()
    model = config.model_spec.model

    for fqn, linear, _parent, _attr in model.traverse(Linear.Config):
        assert has_quantization(linear) == any(
            t in fqn for t in MXFP8_DEEPSEEK_V3_TP4_FQNS
        ), fqn
        if has_quantization(linear):
            assert_nki_wrapx(linear.backend_options)
    experts = [layer.moe.experts for layer in model.layers if layer.moe is not None]
    assert experts
    for expert in experts:
        assert expert.quant_scheme == "1x32"
        assert getattr(expert, "prequantize_weights", False) is False
    assert config.compile == bf16.compile
    assert config.parallelism == bf16.parallelism
    assert config.training == bf16.training


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
@pytest.mark.parametrize(
    "name",
    [
        "simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8",
        "simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8_wprequant",
    ],
)
def test_simple_fsdp_mxfp8_recipes_prequantize_linears_and_experts(name):
    from torchtitan.components.quantization.utils import has_quantization

    from torchtitan_neuron.experiments.graph_trainer.deepseek_v3 import (
        config_registry as graph_config_registry,
    )

    model = getattr(graph_config_registry, name)().model_spec.model
    quantized = [
        linear
        for _fqn, linear, _parent, _attr in model.traverse(Linear.Config)
        if has_quantization(linear)
    ]
    assert quantized
    for linear in quantized:
        assert linear.quantize_before_gather is True
        assert linear.fused_backward is False
    experts = [layer.moe.experts for layer in model.layers if layer.moe is not None]
    assert experts
    for expert in experts:
        assert expert.quant_scheme == "1x32"
        assert expert.prequantize_weights is True
