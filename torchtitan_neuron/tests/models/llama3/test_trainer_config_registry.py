# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

import dataclasses

import pytest

pytest.importorskip("spmd_types")

from torchtitan.distributed.activation_checkpoint import (  # noqa: E402
    FullAC,
    SelectiveAC,
)
from torchtitan.models.common.attention import ScaledDotProductAttention  # noqa: E402
from torchtitan.models.common.nn_modules import Linear  # noqa: E402
from torchtitan.tools.utils import has_neuron_capability  # noqa: E402

from torchtitan_neuron.models.llama3 import config_registry  # noqa: E402
from torchtitan_neuron.tests.models.common.mxfp8_test_utils import (  # noqa: E402
    assert_nki_wrapx,
)

# (recipe, full_ac, compile, n_layers)
_RECIPES = [
    (config_registry.llama3_8b_sac_eager, False, False, 32),
    (config_registry.llama3_8b_fullac_eager, True, False, 32),
    (config_registry.llama3_70b_fullac_eager, True, False, 80),
    (config_registry.llama3_8b_sac_compile, False, True, 32),
    (config_registry.llama3_8b_fullac_compile, True, True, 32),
    (config_registry.llama3_70b_fullac_compile, True, True, 80),
    (config_registry.llama3_70b_16layers_fullac_compile, True, True, 16),
]


@pytest.mark.parametrize(
    ("recipe", "full_ac", "compile", "n_layers"),
    _RECIPES,
    ids=[r[0].__name__ for r in _RECIPES],
)
def test_neuron_dense_recipe_contract(recipe, full_ac, compile, n_layers):
    config = recipe()
    layers = config.model_spec.model.layers

    assert len(layers) == n_layers
    for layer in layers:
        assert isinstance(
            layer.attention.inner_attention, ScaledDotProductAttention.Config
        )
        assert layer.attention.rope.use_prefix_cache_for_positions is True
    assert isinstance(
        config.activation_checkpoint, FullAC.Config if full_ac else SelectiveAC.Config
    )
    assert config.dataloader.dataset == "c4_test"
    assert config.metrics.log_freq == 1
    assert config.compile.enable is compile
    if compile:
        assert config.compile.backend == "neuron"
        assert config.compile.components == ["model", "loss", "grad_clip"]
    assert config.override.imports == []


_MXFP8_BASES = [
    "llama3_8b_sac_eager",
    "llama3_8b_sac_compile",
    "llama3_8b_fullac_eager",
    "llama3_70b_fullac_eager",
    "llama3_70b_fullac_compile",
]
# What a sibling sets on top of its bf16 recipe: (parallelism, training) fields.
_MXFP8_SPEED_SETTINGS = {
    "llama3_8b_sac_eager": ({"tensor_parallel_degree": 4}, {}),
    "llama3_8b_sac_compile": ({"tensor_parallel_degree": 4}, {}),
    "llama3_70b_fullac_eager": (
        {"tensor_parallel_degree": 4},
        {"local_batch_size": 1, "global_batch_size": 128},
    ),
    "llama3_70b_fullac_compile": (
        {"tensor_parallel_degree": 4},
        {"local_batch_size": 1, "global_batch_size": 128},
    ),
}


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"),
    reason="requires a real Neuron trn3 device (the linear converter build gates on it)",
)
@pytest.mark.parametrize("base", _MXFP8_BASES)
def test_mxfp8_siblings_quantize_the_in_layer_linears(base):
    from torchtitan.components.quantization.utils import has_quantization

    config = getattr(config_registry, f"{base}_mxfp8")()
    bf16 = getattr(config_registry, base)()

    linears = list(config.model_spec.model.traverse(Linear.Config))
    assert linears
    for fqn, linear, _parent, _attr in linears:
        assert has_quantization(linear) == ("layers" in fqn), fqn
        if has_quantization(linear):
            assert_nki_wrapx(linear.backend_options)
    parallelism, training = _MXFP8_SPEED_SETTINGS.get(base, ({}, {}))
    assert config.parallelism == dataclasses.replace(bf16.parallelism, **parallelism)
    assert config.training == dataclasses.replace(bf16.training, **training)
    assert config.compile == bf16.compile
    assert type(config.activation_checkpoint) is type(bf16.activation_checkpoint)
