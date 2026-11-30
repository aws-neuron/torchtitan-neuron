# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Tests for the Neuron fused MXFP8 dense-linear module swap (mx_fused.py).

Builds ``NeuronMXFP8FusedLinear`` (the converter's fused target, a module swap), confirms
its forward runs the fused ``neuron::`` op and -- on trn3 -- tracks a bf16 reference within
an MXFP8 error bar. The module swap (not a quantize_ weight subclass) is what makes the
fused path survive torch.compile.
"""

import unittest

import pytest
import torch
import torch.nn.functional as F

from torchtitan.tools.utils import has_neuron_capability

from torchtitan_neuron.components.quantization import torchao_supports_neuron

pytestmark = pytest.mark.skipif(
    not torchao_supports_neuron(),
    reason="requires torchao with Neuron MXFP8 support",
)

_IN, _OUT, _TOKENS = 512, 512, 128
_FWD_BAR = 0.10
_GRAD_BAR = 0.10


def _rel_error(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to("cpu").float()
    r = ref.detach().to("cpu").float()
    return (torch.linalg.norm(a - r) / torch.linalg.norm(r)).item()


def _build_fused_linear(backend_options=None, nki_tuned_configs=None):
    """Build a NeuronMXFP8FusedLinear with a known bf16 weight (reference ground truth)."""
    from torchtitan_neuron.components.quantization import NeuronMXFP8FusedLinear

    lin = NeuronMXFP8FusedLinear.Config(
        in_features=_IN,
        out_features=_OUT,
        bias=False,
        backend_options=backend_options,
        nki_tuned_configs=nki_tuned_configs,
    ).build()
    weight = torch.randn(_OUT, _IN, dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(weight)
    return lin, weight


def test_has_quantization_detects_fused_marker():
    """has_quantization() flags the module-swap fused path via the quantizes_weights
    marker (its Config is a torchtitan_neuron type core cannot list as quantized)."""
    from torchtitan.components.quantization.utils import has_quantization
    from torchtitan.models.common.nn_modules import Linear

    from torchtitan_neuron.components.quantization import NeuronMXFP8FusedLinear

    assert NeuronMXFP8FusedLinear.quantizes_weights is True

    class _FakeModelConfig:
        def __init__(self, cfg):
            self._cfg = cfg

        def traverse(self, cfg_type):
            return (
                [("linear", self._cfg, None, None)] if cfg_type is Linear.Config else []
            )

    fused = NeuronMXFP8FusedLinear.Config(
        in_features=_IN, out_features=_OUT, bias=False
    )
    assert has_quantization(_FakeModelConfig(fused))

    plain = Linear.Config(in_features=_IN, out_features=_OUT, bias=False)
    assert not has_quantization(_FakeModelConfig(plain))


def test_nki_tuned_configs_reaches_op_args():
    """The trainer's set_mxfp8_tuned_configs hook sets nki_tuned_configs on the config;
    __init__ must fold that path into the resolved op args (tuned_configs slot)."""
    lin, _ = _build_fused_linear(nki_tuned_configs="/tuned/run.json")
    # _fused_args = (use_nki, quant_scheme, disable_dma_transpose, tuned_configs,
    # use_fused_bwd)
    assert lin._fused_args[3] == "/tuned/run.json"


def test_unset_backend_options_use_two_gemm_backward():
    """No backend_options means the two-GEMM backward (use_fused_bwd slot); recipes that
    want torchao's fused dual-GEMM backward ask for it."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import (
        NeuronMXFP8BackendOptions,
        NkiKernelOptions,
    )

    from torchtitan.models.gpt_oss.model import ScaledBiasRowwiseLinear

    from torchtitan_neuron.components.quantization.mx_fused import (
        _get_neuron_mxfp8_fused_linear_cls,
    )

    lin, _ = _build_fused_linear()
    assert lin._fused_args[4] is False
    sub = _get_neuron_mxfp8_fused_linear_cls(ScaledBiasRowwiseLinear)
    sub_lin = sub.Config(in_features=_IN, out_features=_OUT, bias=False).build()
    assert sub_lin._fused_args[4] is False

    opted_in = NeuronMXFP8BackendOptions(nki=NkiKernelOptions(fused_backward=True))
    lin, _ = _build_fused_linear(backend_options=opted_in)
    assert lin._fused_args[4] is True


def test_fused_linear_subclass_pickles_by_reference():
    """torch.compile's caching precompile pickles guards on the module type."""
    import pickle

    from torchtitan.models.gpt_oss.model import ScaledBiasRowwiseLinear

    from torchtitan_neuron.components.quantization.mx_fused import (
        _get_neuron_mxfp8_fused_linear_cls,
    )

    cls = _get_neuron_mxfp8_fused_linear_cls(ScaledBiasRowwiseLinear)
    assert pickle.loads(pickle.dumps(cls)) is cls
    assert pickle.loads(pickle.dumps(cls.Config)) is cls.Config


@unittest.skipUnless(
    has_neuron_capability("mxfp8"), "requires a real Neuron trn3 device"
)
def test_core_converter_delegates_to_fused_on_neuron():
    """The core MXFP8LinearConverter (the name recipes use) delegates to the registered
    Neuron impl on trn3, which takes the fused path when prequant is off."""
    from torchtitan.components.quantization import MXFP8LinearConverter

    conv = MXFP8LinearConverter.Config(
        fqns=["layers"], model_compile_enabled=True
    ).build()
    assert conv._delegate is not None  # delegated to the registered Neuron impl
    assert conv._delegate._schedule is None  # None => fused path (not prequant)


@unittest.skipUnless(
    has_neuron_capability("mxfp8"), "requires a real Neuron trn3 device"
)
def test_fused_convert_keeps_every_linear_field():
    """The fused swap copies every Linear.Config field (e.g. sharding_config), so TP /
    FSDP sharding survives the conversion."""
    from torchtitan.components.quantization import MXFP8LinearConverter
    from torchtitan.models.common.nn_modules import Linear
    from torchtitan.protocols.sharding import ShardingConfig

    from torchtitan_neuron.components.quantization import NeuronMXFP8FusedLinear

    sharding = ShardingConfig()
    conv = MXFP8LinearConverter.Config(fqns=[], model_compile_enabled=True).build()
    out = conv.convert(
        Linear.Config(
            in_features=_IN, out_features=_OUT, bias=False, sharding_config=sharding
        )
    )
    assert isinstance(out, NeuronMXFP8FusedLinear.Config)
    assert out.sharding_config is sharding


@unittest.skipUnless(
    has_neuron_capability("mxfp8"), "requires a real Neuron trn3 device"
)
def test_quantizable_subclass_keeps_forward():
    """A quantizable_matmul Linear subclass is swapped to a generated fused subclass that
    keeps the parent's forward and overrides _linear (gpt-oss-style path). The parent routes
    its matmul through _linear, so the generated override runs the fused op."""
    from dataclasses import dataclass

    from torchtitan.models.common.nn_modules import Linear

    from torchtitan_neuron.components.quantization.mx_fused import (
        _get_neuron_mxfp8_fused_linear_cls,
    )

    class _ScaledLinear(Linear):
        quantizable_matmul = True

        @dataclass(kw_only=True, slots=True)
        class Config(Linear.Config):
            pass

        def forward(self, input):
            return self._linear(input, self.weight, self.bias)

        def _linear(self, input, weight, bias):
            return F.linear(input, weight, bias)

    cls = _get_neuron_mxfp8_fused_linear_cls(_ScaledLinear)
    assert issubclass(cls, _ScaledLinear)  # parent forward preserved

    torch.manual_seed(0)
    weight = torch.randn(_OUT, 256, dtype=torch.bfloat16)
    mod = cls.Config(in_features=256, out_features=_OUT, bias=False).build()
    with torch.no_grad():
        mod.weight.copy_(weight)
    mod = mod.to(torch.bfloat16).to("neuron")

    x_cpu = torch.randn(128, 256, dtype=torch.bfloat16)
    x = x_cpu.detach().to("neuron").requires_grad_(True)
    out = mod(x)  # _ScaledLinear.forward -> self._linear -> generated fused override
    out.sum().backward()
    assert torch.isfinite(out.to("cpu")).all()
    assert torch.isfinite(mod.weight.grad.to("cpu")).all()

    # Fused MXFP8 forward must track the bf16 reference (and not be the stock bf16 matmul,
    # which would be near-exact -- here it is within the MXFP8 bar, not under it).
    out_ref = F.linear(x_cpu.float(), weight.float())
    assert _rel_error(out, out_ref) < _FWD_BAR


@unittest.skipUnless(
    has_neuron_capability("mxfp8"), "requires a real Neuron trn3 device"
)
class TestNeuronMXFP8FusedNumerics(unittest.TestCase):
    def _run(self, backend_options):
        torch.manual_seed(0)
        lin, weight = _build_fused_linear(backend_options)
        lin = lin.to(torch.bfloat16).to("neuron")

        x_cpu = torch.randn(_TOKENS, _IN, dtype=torch.bfloat16)
        x_dev = x_cpu.detach().to("neuron").requires_grad_(True)
        out = lin(x_dev)
        self.assertEqual(tuple(out.shape), (_TOKENS, _OUT))
        self.assertTrue(torch.isfinite(out.to("cpu")).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(x_dev.grad.to("cpu")).all())
        self.assertTrue(torch.isfinite(lin.weight.grad.to("cpu")).all())

        x_ref = x_cpu.detach().float().requires_grad_(True)
        w_ref = weight.detach().float().requires_grad_(True)
        out_ref = F.linear(x_ref, w_ref)
        out_ref.sum().backward()
        self.assertLess(_rel_error(out, out_ref), _FWD_BAR)
        self.assertLess(_rel_error(x_dev.grad, x_ref.grad), _GRAD_BAR)
        self.assertLess(_rel_error(lin.weight.grad, w_ref.grad), _GRAD_BAR)

    def test_default_options(self):
        self._run(backend_options=None)

    def test_explicit_nki_options(self):
        from torchao.prototype.mx_formats.neuron_mxfp8 import (
            NeuronLowering,
            NeuronMXFP8BackendOptions,
            NkiKernelOptions,
            QuantScheme,
        )

        self._run(
            backend_options=NeuronMXFP8BackendOptions(
                lowering=NeuronLowering.NKI,
                nki=NkiKernelOptions(
                    quant_scheme=QuantScheme.WRAPX, fused_backward=True
                ),
            )
        )
