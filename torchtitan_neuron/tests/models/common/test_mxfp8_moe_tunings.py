# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""The MXFP8 MoE recipes ship their kernel tunings (models/common/mxfp8_moe_tunings)."""

import dataclasses
import importlib
import inspect
import re
from types import SimpleNamespace

import pytest

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torchtitan.components.quantization import MXFP8LinearConverter

from torchtitan_neuron.components.quantization.mx_moe import (
    NeuronMXFP8GroupedExpertsConverter,
)
from torchtitan_neuron.experiments.graph_trainer import configs as graph_configs
from torchtitan_neuron.models.common import recipes
from torchtitan_neuron.models.common.nki_mxfp8_utils import read_tuning

_TRAINER = "torchtitan_neuron.models"
_GRAPH = "torchtitan_neuron.experiments.graph_trainer"
_MOE_REGISTRIES = [
    f"{root}.{model}.config_registry"
    for root in (_TRAINER, _GRAPH)
    for model in ("qwen3", "deepseek_v3", "gpt_oss")
]
_MOE_MODELS = ("30b", "235b", "deepseek", "gpt_oss")

# Each MoE MXFP8 recipe -> its shipped tuning (None: the kernels pick their configs).
_TUNINGS = {
    "qwen3_30b_a3b_nki_fullac_eager_mxfp8": "qwen3_30b_a3b_tp4_b512_1x32",
    "qwen3_30b_a3b_nki_fullac_compile_mxfp8": "qwen3_30b_a3b_tp4_b512_1x32",
    "qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8": "qwen3_30b_a3b_tp4_b512_1x32_prequant",
    "qwen3_30b_a3b_nki_fullac_simplefsdp_mxfp8_wprequant": (
        "qwen3_30b_a3b_tp4_b512_1x32_prequant"
    ),
    "qwen3_30b_a3b_nki_tp2_fsdp32_sac_eager_mxfp8": "qwen3_30b_a3b_tp2_b256_1x32",
    "qwen3_30b_a3b_nki_tp2_fsdp32_sac_compile_mxfp8": "qwen3_30b_a3b_tp2_b256_1x32",
    "qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8": (
        "qwen3_30b_a3b_tp2_b256_1x32_prequant"
    ),
    "qwen3_30b_a3b_nki_tp2_fsdp32_sac_simplefsdp_mxfp8_wprequant": (
        "qwen3_30b_a3b_tp2_b256_1x32_prequant"
    ),
    "deepseek_v3_16b_neuron_tp4_fsdp16_mxfp8": "deepseek_v3_16b_tp4_b1024_1x32",
    "simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8": (
        "deepseek_v3_16b_tp4_b1024_1x32_prequant"
    ),
    "simple_fsdp_deepseek_v3_16b_nki_tp4_fsdp16_mxfp8_wprequant": (
        "deepseek_v3_16b_tp4_b1024_1x32_prequant"
    ),
    "gpt_oss_20b_nki_tp2_fsdp32_mxfp8": "gpt_oss_20b_tp2_b512_1x32",
    "simple_fsdp_gpt_oss_20b_nki_tp2_fsdp32_mxfp8": "gpt_oss_20b_tp2_b512_1x32",
    # Pre-quantized SimpleFSDP: their neuron_ep experts keep bf16 weights.
    "qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_simplefsdp_mxfp8": (
        "qwen3_235b_a22b_tp4_b4096_1x32"
    ),
    "qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_simplefsdp_mxfp8_wprequant": (
        "qwen3_235b_a22b_tp4_b4096_1x32"
    ),
    # Qwen3-235B neuron_ep: the balanced block size picks the tuning; the 4-layer,
    # 512-token and TokenSwitch recipes run other blocks and ship none.
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_mxfp8": "qwen3_235b_a22b_tp4_b2048_1x32",
    "qwen3_235b_94layers_ep128_tp4_fsdp64_pp1_4k_neuron_ep_compile_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep64_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8_wprequant": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8": "qwen3_235b_a22b_tp4_b4096_1x32",
    "qwen3_235b_6layers_ep128_nle1_tp4_neuron_ep_pp2_compile_simplefsdp_mxfp8_wprequant": "qwen3_235b_a22b_tp4_b4096_1x32",
    # MXFP8 only, no bf16 twin: the recipes above in another mode keep their tuning.
    "qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_simplefsdp_mxfp8": "qwen3_235b_a22b_tp4_b2048_1x32",
    "qwen3_235b_6layers_ep64_nle2_tp4_neuron_ep_compile_simplefsdp_mxfp8_wprequant": "qwen3_235b_a22b_tp4_b2048_1x32",
    "gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8": "gpt_oss_20b_tp2_b512_1x32",
    # Eager with MLIR linears: their NKI sibling's tuning.
    "qwen3_30b_a3b_nki_fullac_eager_mxfp8_mlir": "qwen3_30b_a3b_tp4_b512_1x32",
    "qwen3_30b_a3b_nki_tp2_fsdp32_sac_eager_mxfp8_mlir": "qwen3_30b_a3b_tp2_b256_1x32",
    "deepseek_v3_16b_neuron_tp4_fsdp16_eager_mxfp8_mlir": (
        "deepseek_v3_16b_tp4_b1024_1x32"
    ),
    "gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8_mlir": "gpt_oss_20b_tp2_b512_1x32",
}


def _shipped():
    return sorted(recipes._MXFP8_MOE_TUNINGS.glob("*.json"))


@pytest.mark.parametrize("path", _shipped(), ids=lambda p: p.stem)
def test_shipped_tunings_parse(path):
    read_tuning(str(path), "1x32")


def test_every_shipped_tuning_has_a_recipe():
    assert {p.stem for p in _shipped()} == set(_TUNINGS.values()) - {None}


@pytest.fixture
def captured(monkeypatch):
    """The converter configs a recipe builds, captured before the build, which needs
    trn3; the wrapX options need the Neuron torchao fork, so they are stubbed."""
    captured = []

    def capture(converter):
        captured.append(converter)
        return SimpleNamespace(convert=lambda model: model)

    monkeypatch.setattr(MXFP8LinearConverter.Config, "build", capture)
    monkeypatch.setattr(NeuronMXFP8GroupedExpertsConverter.Config, "build", capture)
    for module in (recipes, graph_configs):
        monkeypatch.setattr(module, "nki_wrapx_backend_options", lambda: None)
    monkeypatch.setattr(recipes, "mlir_backend_options", lambda: "mlir")
    return captured


def test_moe_mxfp8_recipes_use_their_tuning(captured):
    """Every zero-arg MoE MXFP8 recipe is listed and passes its tuning to the experts
    converter."""
    seen = {}
    for registry in map(importlib.import_module, _MOE_REGISTRIES):
        for name, factory in inspect.getmembers(registry, inspect.isfunction):
            if (
                "mxfp8" not in name
                or not any(model in name for model in _MOE_MODELS)
                or factory.__module__ != registry.__name__
                or inspect.signature(factory).parameters
            ):
                continue
            captured.clear()
            factory()
            (experts,) = [
                c
                for c in captured
                if isinstance(c, NeuronMXFP8GroupedExpertsConverter.Config)
            ]
            seen[name] = experts.tuning_path
    assert set(seen) == set(_TUNINGS)
    for name, tuning in _TUNINGS.items():
        assert seen[name] == (tuning and recipes.mxfp8_moe_tuning(tuning)), name


def _eager(config):
    config.compile = dataclasses.replace(config.compile, enable=False)
    return config


# MXFP8-only recipes -> (the MXFP8 recipe each is in another mode, that mode).
_MODE_VARIANTS = {
    "gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8": (
        "gpt_oss_20b_nki_tp2_fsdp32_mxfp8",
        _eager,
    ),
}


def _recipe(name):
    for registry in map(importlib.import_module, _MOE_REGISTRIES):
        factory = getattr(registry, name, None)
        if factory is not None and factory.__module__ == registry.__name__:
            return factory
    raise AssertionError(f"no recipe {name}")


@pytest.mark.parametrize("name", _MODE_VARIANTS)
def test_mxfp8_mode_variants_change_only_their_mode(name, captured):
    """Each MXFP8-only trainer recipe is an existing MXFP8 recipe with only its mode
    changed, and its linear converter sees that mode's compile."""

    def build(recipe):
        captured.clear()
        config = _recipe(recipe)()
        return config, list(captured)

    def without_compile_flag(converters):
        return [
            dataclasses.replace(c, model_compile_enabled=None)
            if isinstance(c, MXFP8LinearConverter.Config)
            else c
            for c in converters
        ]

    def fields(config):
        # Each build makes fresh param-init closures: compare them by name.
        return re.sub(r" at 0x[0-9a-f]+", "", repr(config))

    reference_name, mode = _MODE_VARIANTS[name]
    config, converters = build(name)
    reference, reference_converters = build(reference_name)
    assert fields(config) == fields(mode(reference))
    model_compiled = config.compile.enable and "model" in config.compile.components
    (linear,) = [c for c in converters if isinstance(c, MXFP8LinearConverter.Config)]
    assert linear.model_compile_enabled is model_compiled
    assert without_compile_flag(converters) == without_compile_flag(
        reference_converters
    )


# Eager MLIR recipe -> (the NKI recipe it mirrors, that recipe's mode change). Only the
# linear lowering differs, and DeepSeek-V3's NKI recipe is compiled.
_MLIR_SIBLINGS = {
    "qwen3_30b_a3b_nki_fullac_eager_mxfp8_mlir": (
        "qwen3_30b_a3b_nki_fullac_eager_mxfp8",
        lambda config: config,
    ),
    "qwen3_30b_a3b_nki_tp2_fsdp32_sac_eager_mxfp8_mlir": (
        "qwen3_30b_a3b_nki_tp2_fsdp32_sac_eager_mxfp8",
        lambda config: config,
    ),
    "deepseek_v3_16b_neuron_tp4_fsdp16_eager_mxfp8_mlir": (
        "deepseek_v3_16b_neuron_tp4_fsdp16_mxfp8",
        _eager,
    ),
    "gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8_mlir": (
        "gpt_oss_20b_nki_tp2_fsdp32_eager_mxfp8",
        lambda config: config,
    ),
}


@pytest.mark.parametrize("name", _MLIR_SIBLINGS)
def test_eager_mlir_recipes_change_only_the_linear_lowering(name, captured):
    """The NKI recipe, eager, with the linears over MLIR; the experts converter is the
    NKI recipe's."""

    def build(recipe):
        captured.clear()
        config = _recipe(recipe)()
        return config, list(captured)

    def fields(config):
        return re.sub(r" at 0x[0-9a-f]+", "", repr(config))

    sibling_name, mode = _MLIR_SIBLINGS[name]
    config, (linear, experts) = build(name)
    sibling, (sibling_linear, sibling_experts) = build(sibling_name)
    assert config.compile.enable is False
    assert fields(config) == fields(mode(sibling))
    assert linear.backend_options == "mlir"
    assert linear == dataclasses.replace(
        sibling_linear, backend_options="mlir", model_compile_enabled=False
    )
    assert experts == sibling_experts


def test_linear_lowering_is_nki_or_mlir(captured):
    assert recipes.linear_backend_options("nki") is None
    assert recipes.linear_backend_options("mlir") == "mlir"
    with pytest.raises(ValueError, match="Unknown linear lowering"):
        recipes.linear_backend_options("triton")
