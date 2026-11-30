# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

from types import SimpleNamespace

import pytest


pytest.importorskip("spmd_types")

from torchtitan.experiments.graph_trainer.configs import (  # noqa: E402
    GraphTrainerCompileConfig,
)
from torchtitan.experiments.graph_trainer.llama3.model import (  # noqa: E402
    GraphTrainerLlama3Model,
)
from torchtitan.models.common.attention import ScaledDotProductAttention  # noqa: E402
from torchtitan.models.llama3.config_registry import llama3_70b, llama3_8b  # noqa: E402

from torchtitan_neuron.experiments.graph_trainer.llama3 import (  # noqa: E402
    config_registry as graph_trainer_llama3_config_registry,
)
from torchtitan_neuron.models.common.recipes import (  # noqa: E402
    MXFP8_LAYER_LINEAR_FQNS,
)
from torchtitan_neuron.tests.models.common.mxfp8_test_utils import (  # noqa: E402
    assert_nki_wrapx,
)


def test_simple_fsdp_llama3_8b_neuron_override_config_contract():
    base = llama3_8b()
    config = graph_trainer_llama3_config_registry.simple_fsdp_llama3_8b()

    assert config.model_spec.name == "simple_fsdp/llama3"
    assert config.model_spec.flavor == base.model_spec.flavor == "8B"
    assert isinstance(config.model_spec.model, GraphTrainerLlama3Model.Config)
    assert len(config.model_spec.model.layers) == len(base.model_spec.model.layers)
    assert isinstance(
        config.model_spec.model.layers[0].attention.inner_attention,
        ScaledDotProductAttention.Config,
    )

    assert isinstance(config.compile, GraphTrainerCompileConfig)
    assert config.compile.enable is True
    assert config.compile.backend == "neuron"
    assert config.compile.mode == "jit"
    assert config.compile.components == ["model", "loss", "grad_clip"]

    assert config.override.imports == []
    assert all(
        layer.attention.rope.use_prefix_cache_for_positions
        for layer in config.model_spec.model.layers
    )


@pytest.mark.parametrize(
    "config_factory",
    [
        graph_trainer_llama3_config_registry.simple_fsdp_llama3_8b,
        graph_trainer_llama3_config_registry.simple_fsdp_llama3_8b_fullac,
        graph_trainer_llama3_config_registry.simple_fsdp_llama3_70b_fullac,
    ],
)
def test_simple_fsdp_llama3_uses_sdpa_backend(config_factory):
    config = config_factory()

    assert config.model_spec is not None
    assert all(
        isinstance(
            layer.attention.inner_attention,
            ScaledDotProductAttention.Config,
        )
        for layer in config.model_spec.model.layers
    )


def test_the_prequant_mxfp8_recipe_opts_in_to_the_fused_backward(monkeypatch):
    """Converter configs are captured before the build, which needs trn3."""
    from torchtitan_neuron.components.quantization import torchao_supports_neuron

    if not torchao_supports_neuron():
        pytest.skip("requires torchao with Neuron MXFP8 support")
    captured = {}

    def capture(_factory, *, converters=None, **_kwargs):
        captured["converters"] = converters
        return SimpleNamespace(parallelism=SimpleNamespace())

    monkeypatch.setattr(
        graph_trainer_llama3_config_registry,
        "_neuron_simple_fsdp_llama3_config",
        capture,
    )
    graph_trainer_llama3_config_registry.simple_fsdp_llama3_8b_mxfp8_wprequant()
    (conv,) = captured["converters"]
    assert conv.prequantize_weights
    assert conv.backend_options.nki.fused_backward is True


def test_the_70b_mxfp8_recipe_runs_unquantized_wrapx_at_tp4(monkeypatch):
    """Converter configs are captured before the build, which needs trn3."""
    from torchtitan.components.quantization import MXFP8LinearConverter

    from torchtitan_neuron.components.quantization import torchao_supports_neuron

    if not torchao_supports_neuron():
        pytest.skip("requires torchao with Neuron MXFP8 support")
    captured = {}

    def capture(_factory, *, full_ac=False, converters=None):
        captured.update(full_ac=full_ac, converters=converters)
        return SimpleNamespace(
            parallelism=SimpleNamespace(tensor_parallel_degree=1),
            training=SimpleNamespace(),
        )

    monkeypatch.setattr(
        graph_trainer_llama3_config_registry,
        "_neuron_simple_fsdp_llama3_config",
        capture,
    )
    config = graph_trainer_llama3_config_registry.simple_fsdp_llama3_70b_fullac_mxfp8()
    assert captured["full_ac"] is True
    (conv,) = captured["converters"]
    assert type(conv) is MXFP8LinearConverter.Config
    assert not conv.prequantize_weights
    assert_nki_wrapx(conv.backend_options)
    assert config.parallelism.tensor_parallel_degree == 4
    assert vars(config.training) == {"local_batch_size": 1, "global_batch_size": 128}


def test_the_8b_hsdp_mxfp8_recipe_runs_unquantized_wrapx_at_tp4(monkeypatch):
    """Converter configs are captured before the build, which needs trn3."""
    from torchtitan.components.quantization import MXFP8LinearConverter

    from torchtitan_neuron.components.quantization import torchao_supports_neuron

    if not torchao_supports_neuron():
        pytest.skip("requires torchao with Neuron MXFP8 support")
    captured = {}

    def capture(factory, *, full_ac=False, converters=None):
        captured.update(factory=factory, full_ac=full_ac, converters=converters)
        return SimpleNamespace(
            parallelism=SimpleNamespace(tensor_parallel_degree=1),
            training=SimpleNamespace(),
        )

    monkeypatch.setattr(
        graph_trainer_llama3_config_registry,
        "_neuron_simple_fsdp_llama3_config",
        capture,
    )
    config = graph_trainer_llama3_config_registry.simple_fsdp_llama3_8b_fullac_mxfp8()
    assert captured["factory"] is llama3_8b
    assert captured["full_ac"] is True
    (conv,) = captured["converters"]
    assert type(conv) is MXFP8LinearConverter.Config
    assert not conv.prequantize_weights
    assert_nki_wrapx(conv.backend_options)
    assert config.parallelism.tensor_parallel_degree == 4
    assert vars(config.training) == {"global_batch_size": 128}


def test_the_70b_prequant_mxfp8_recipe_uses_the_fused_backward_at_tp4(monkeypatch):
    """Converter configs are captured before the build, which needs trn3."""
    from torchtitan_neuron.components.quantization import torchao_supports_neuron

    if not torchao_supports_neuron():
        pytest.skip("requires torchao with Neuron MXFP8 support")
    captured = {}

    def capture(factory, *, full_ac=False, converters=None):
        captured.update(factory=factory, full_ac=full_ac, converters=converters)
        return SimpleNamespace(
            parallelism=SimpleNamespace(tensor_parallel_degree=1),
            training=SimpleNamespace(),
        )

    monkeypatch.setattr(
        graph_trainer_llama3_config_registry,
        "_neuron_simple_fsdp_llama3_config",
        capture,
    )
    config = (
        graph_trainer_llama3_config_registry.simple_fsdp_llama3_70b_fullac_mxfp8_wprequant()
    )
    assert captured["factory"] is llama3_70b
    assert captured["full_ac"] is True
    (conv,) = captured["converters"]
    assert conv.fqns == MXFP8_LAYER_LINEAR_FQNS
    assert conv.prequantize_weights
    assert conv.backend_options.nki.fused_backward is True
    assert config.parallelism.tensor_parallel_degree == 4
    assert vars(config.training) == {"local_batch_size": 1, "global_batch_size": 128}
