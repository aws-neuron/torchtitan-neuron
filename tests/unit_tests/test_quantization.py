# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modifications Copyright (c) Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the BSD-3-Clause license.

import pytest
import torch

from torchtitan.components.quantization import Float8Linear
from torchtitan.components.quantization.float8 import _get_float8_grouped_experts_cls
from torchtitan.components.quantization.mx import _get_mxfp8_grouped_experts_cls
from torchtitan.components.quantization.utils import has_quantization
from torchtitan.config import ConfigManager
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.gpt_oss.model import ScaledBiasRowwiseLinear
from torchtitan.models.gpt_oss.moe import GptOssGroupedExperts


def test_no_float8_by_default():
    config_manager = ConfigManager()
    config = config_manager.parse_args(
        ["--module", "llama3", "--config", "llama3_debugmodel"]
    )
    model_config = config.model_spec.model
    assert not has_quantization(model_config)
    # All Linear.Config instances should remain Linear.Config
    if Float8Linear is not None:
        for _fqn, lc, _parent, _attr in model_config.traverse(Linear.Config):
            assert not isinstance(lc, Float8Linear.Config)


def test_float8_applied_by_model_registry():
    pytest.importorskip("torchao")
    config_manager = ConfigManager()
    config = config_manager.parse_args(
        ["--module", "llama3", "--config", "llama3_debugmodel_float8_emulate_lora"]
    )
    model_config = config.model_spec.model
    assert has_quantization(model_config)
    # Some Linear.Config instances should be swapped to Float8Linear
    converted = [
        fqn
        for fqn, lc, _parent, _attr in model_config.traverse(Linear.Config)
        if isinstance(lc, Float8Linear.Config)
    ]
    assert len(converted) > 0


def test_quantized_grouped_experts():
    """Quantized GroupedExperts: _owner, subclass handling, extra config fields."""
    # Base case
    MXFP8GroupedExperts = _get_mxfp8_grouped_experts_cls(GroupedExperts)
    Float8GroupedExperts = _get_float8_grouped_experts_cls(GroupedExperts)

    assert MXFP8GroupedExperts.Config._owner is MXFP8GroupedExperts
    assert Float8GroupedExperts.Config._owner is Float8GroupedExperts

    # Subclass case (GptOssGroupedExperts has extra swiglu_limit field)
    mxfp8_cls = _get_mxfp8_grouped_experts_cls(GptOssGroupedExperts)
    float8_cls = _get_float8_grouped_experts_cls(GptOssGroupedExperts)

    assert mxfp8_cls.Config._owner is mxfp8_cls
    assert float8_cls.Config._owner is float8_cls
    assert issubclass(mxfp8_cls, GptOssGroupedExperts)
    assert issubclass(float8_cls, GptOssGroupedExperts)
    assert hasattr(mxfp8_cls.Config, "swiglu_limit")
    assert hasattr(float8_cls.Config, "swiglu_limit")


def _attention_linear_configs(model_config) -> dict:
    return {
        fqn: lc
        for fqn, lc, _parent, _attr in model_config.traverse(Linear.Config)
        if ".attention." in fqn
    }


def _use_neuron_mxfp8_converter(monkeypatch):
    """Route MXFP8LinearConverter to the Neuron impl on any host (conversion only)."""
    from torchtitan.components.quantization import mx

    prequant = pytest.importorskip(
        "torchtitan_neuron.components.quantization.mx_prequant"
    )
    if not prequant.torchao_supports_neuron():
        pytest.skip("requires the torchao Neuron build")
    monkeypatch.setattr(mx, "has_neuron_capability", lambda *_: True)
    monkeypatch.setattr(prequant, "has_neuron_capability", lambda *_: True)
    monkeypatch.setattr(
        mx, "_device_converter", lambda _device: prequant.NeuronMXFP8LinearConverter
    )


def test_mxfp8_converts_opted_in_linear_subclasses(monkeypatch):
    """MXFP8 swaps the opted-in gpt-oss wo to a generated subclass of its class."""
    from torchtitan.components.quantization import mx

    _use_neuron_mxfp8_converter(monkeypatch)
    from torchtitan_neuron.components.quantization.mx_fused import (
        _get_neuron_mxfp8_fused_linear_cls,
        NeuronMXFP8FusedLinear,
    )

    converter = mx.MXFP8LinearConverter(
        mx.MXFP8LinearConverter.Config(fqns=["attention"])
    )
    config = ConfigManager().parse_args(
        ["--module", "gpt_oss", "--config", "gpt_oss_debugmodel"]
    )
    before = _attention_linear_configs(config.model_spec.model)

    attention = _attention_linear_configs(converter.convert(config.model_spec.model))

    fused_wo_cls = _get_neuron_mxfp8_fused_linear_cls(ScaledBiasRowwiseLinear)
    assert fused_wo_cls.__name__ == "NeuronMXFP8FusedScaledBiasRowwiseLinear"
    wo = {fqn for fqn in attention if fqn.endswith(".wo")}
    assert wo and attention.keys() == before.keys()
    for fqn, lc in attention.items():
        if fqn in wo:
            assert type(lc) is fused_wo_cls.Config
            assert isinstance(lc, ScaledBiasRowwiseLinear.Config)
        else:
            assert type(lc) is NeuronMXFP8FusedLinear.Config
        assert lc.param_init is before[fqn].param_init
    # Counted on its own, not via the MXFP8Linear siblings.
    assert has_quantization(attention[min(wo)])


def test_mxfp8_scaled_bias_rowwise_linear_wiring(monkeypatch):
    """MXFP8 wo routes its matmul through the torchao MXFP8 GEMM with torchao's
    MXFP8Linear settings, and keeps the forward-only 1/TP bias scale."""
    pytest.importorskip("torchao")
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
    from torchtitan.components.quantization import mx

    if mx.MXFP8Linear is None:
        pytest.skip("requires torchao MXFP8Linear")
    calls = []

    def fake_mxfp8_mm(input, weight, **kwargs):
        calls.append(kwargs)
        return input @ weight.t()

    monkeypatch.setattr(mx, "_to_mxfp8_then_scaled_mm", fake_mxfp8_mm)
    dim = 32
    torch.manual_seed(0)
    wo = (
        mx._get_mxfp8_linear_cls(ScaledBiasRowwiseLinear)
        .Config(in_features=dim, out_features=dim, bias=True, kernel_preference="torch")
        .build()
    )
    with torch.no_grad():
        wo.weight.normal_()
        wo.bias.normal_()
    # Set by hand, as parallelize() does at TP2.
    wo.tp_degree = 2

    x = torch.randn(8, dim)
    out = wo(x)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert calls == [
        {
            "kernel_preference": KernelPreference.TORCH,
            "scale_calculation_mode": ScaleCalculationMode.RCEIL,
            "wgrad_with_hp": False,
            "nki_tuned_configs": None,
        }
    ]
    torch.testing.assert_close(out, x @ wo.weight.t() + wo.bias / 2)
    torch.testing.assert_close(wo.bias.grad, grad_out.sum(0))


def test_mxfp8_matmul_configs_reaches_every_mxfp8_linear(monkeypatch, tmp_path):
    """--mxfp8_matmul_configs is a plain CLI field, and the trainer hook
    sets it on the Neuron fused linears and the generated fused subclasses alike."""
    from torchtitan.components.quantization import mx

    _use_neuron_mxfp8_converter(monkeypatch)
    path = tmp_path / "run_tuned.json"
    path.write_text("{}")
    config = ConfigManager().parse_args(
        [
            "--module",
            "gpt_oss",
            "--config",
            "gpt_oss_debugmodel",
            "--mxfp8_matmul_configs",
            str(path),
        ]
    )
    assert config.mxfp8_matmul_configs == str(path)
    converter = mx.MXFP8LinearConverter(
        mx.MXFP8LinearConverter.Config(fqns=["attention"])
    )
    model_config = converter.convert(config.model_spec.model)

    count = mx.set_mxfp8_tuned_configs(model_config, config.mxfp8_matmul_configs)

    tuned = {
        fqn: lc.nki_tuned_configs
        for fqn, lc, _parent, _attr in model_config.traverse(Linear.Config)
        if hasattr(lc, "nki_tuned_configs")
    }
    assert count == len(tuned) > 0
    assert set(tuned.values()) == {str(path)}
    assert any(fqn.endswith(".wo") for fqn in tuned)  # the generated subclass
    with pytest.raises(FileNotFoundError):
        mx.set_mxfp8_tuned_configs(model_config, str(tmp_path / "missing.json"))


def test_mxfp8_linear_subclass_forwards_tuned_configs(monkeypatch, tmp_path):
    """The generated MXFP8 Linear subclass hands nki_tuned_configs to the torchao GEMM,
    and passes nothing when it is unset."""
    pytest.importorskip("torchao")
    from torchtitan.components.quantization import mx

    if mx.MXFP8Linear is None:
        pytest.skip("requires torchao MXFP8Linear")
    calls = []

    def fake_mxfp8_mm(input, weight, **kwargs):
        calls.append(kwargs)
        return input @ weight.t()

    monkeypatch.setattr(mx, "_to_mxfp8_then_scaled_mm", fake_mxfp8_mm)
    cls = mx._get_mxfp8_linear_cls(ScaledBiasRowwiseLinear)
    for path in (str(tmp_path / "t.json"), None):
        wo = cls.Config(
            in_features=8,
            out_features=8,
            bias=True,
            kernel_preference="torch",
            nki_tuned_configs=path,
        ).build()
        wo(torch.randn(2, 8))
        assert calls[-1].get("nki_tuned_configs") == path


def test_mxfp8_linear_subclass_pickles_by_reference():
    """torch.compile's caching precompile pickles guards on the module type."""
    import pickle

    from torchtitan.components.quantization import mx

    cls = mx._get_mxfp8_linear_cls(ScaledBiasRowwiseLinear)
    assert pickle.loads(pickle.dumps(cls)) is cls
    assert pickle.loads(pickle.dumps(cls.Config)) is cls.Config


def test_mxfp8_converter_loads_the_device_impl_on_construction(monkeypatch):
    """Delegation does not depend on whether the device package was imported first."""
    import sys
    import types

    from torchtitan.components.quantization import mx

    class FakeImpl:
        __slots__ = ("config",)

        def __init__(self, config):
            self.config = config

    def register():
        mx.MXFP8LinearConverter.register_device_converter("fakedev", FakeImpl)

    fake_module = types.ModuleType("fake_mxfp8_device_impl")
    monkeypatch.setitem(sys.modules, "fake_mxfp8_device_impl", fake_module)
    monkeypatch.setattr(mx, "get_device_info", lambda: ("fakedev", None))
    monkeypatch.setattr(mx.MXFP8LinearConverter, "_device_converters", {})
    monkeypatch.setattr(
        mx, "_DEVICE_CONVERTER_MODULES", {"fakedev": "fake_mxfp8_device_impl"}
    )
    imported = []

    def fake_import(name):
        imported.append(name)
        register()
        return fake_module

    monkeypatch.setattr(mx.importlib, "import_module", fake_import)

    config = mx.MXFP8LinearConverter.Config(prequantize_weights=True)
    converter = mx.MXFP8LinearConverter(config)

    assert imported == ["fake_mxfp8_device_impl"]
    assert type(converter._delegate) is FakeImpl
    assert converter._delegate.config is config


@pytest.mark.parametrize(
    "option", [{"backend_options": object()}, {"prequantize_weights": True}]
)
def test_mxfp8_converter_rejects_device_options_without_an_impl(monkeypatch, option):
    from torchtitan.components.quantization import mx

    if mx.MXFP8Linear is None:
        pytest.skip("requires torchao MXFP8Linear")
    monkeypatch.setattr(mx, "_device_converter", lambda _device: None)
    with pytest.raises(ValueError, match="registered device impl"):
        mx.MXFP8LinearConverter(mx.MXFP8LinearConverter.Config(**option))
