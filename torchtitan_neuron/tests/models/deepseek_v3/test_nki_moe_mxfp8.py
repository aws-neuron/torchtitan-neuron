# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

# ruff: noqa: E402

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")
mx = pytest.importorskip("torchtitan_neuron.models.deepseek_v3.nki_moe_mxfp8")

from torchtitan.tools.utils import has_neuron_capability

from torchtitan_neuron.components.quantization.mx_moe import (
    NeuronMXFP8GroupedExpertsConverter,
)
from torchtitan_neuron.models.deepseek_v3 import config_registry

# The routed kernel knobs: MXFP8 layout and saved gate/up checkpoint. Every scheme
# runs with a saved checkpoint; recomputing it is rejected until the kernel can.
KERNEL_CONFIGS = [
    pytest.param({"quant_scheme": scheme}, id=scheme) for scheme in ("1x32", "wrapX")
]

# MXFP8-vs-fp32 relative-error bar, as for the dense experts
# (tests/models/common/test_nki_moe_mxfp8.py).
_REL_ERROR_BAR = 0.10


def _experts(dim, hidden_dim, num_experts, top_k, **kernel_config):
    experts = mx.MXFP8NKIGroupedExperts(
        mx.MXFP8NKIGroupedExperts.Config(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            **kernel_config,
        )
    )
    with torch.no_grad():
        experts.w1.normal_(std=dim**-0.5)
        experts.w3.normal_(std=dim**-0.5)
        experts.w2.normal_(std=hidden_dim**-0.5)
    return experts


def _masked_scores(tokens, num_experts, top_k):
    scores_TE = torch.rand(tokens, num_experts)
    top_TK = scores_TE.topk(top_k, dim=-1).indices
    mask_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(-1, top_TK, True)
    masked_TE = scores_TE * mask_TE
    return masked_TE / masked_TE.sum(dim=-1, keepdim=True), mask_TE


def _moe(x_TD, masked_scores_TE, w1_EFD, w2_EDF, w3_EFD):
    """Sum over experts of score * SwiGLU expert."""
    out_TD = torch.zeros_like(x_TD)
    for e in range(w1_EFD.shape[0]):
        h_TF = F.silu(x_TD @ w1_EFD[e].T) * (x_TD @ w3_EFD[e].T)
        out_TD = out_TD + masked_scores_TE[:, e : e + 1] * (h_TF @ w2_EDF[e].T)
    return out_TD


def _rel_error(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to("cpu").float()
    r = ref.detach().to("cpu").float()
    return (torch.linalg.norm(a - r) / torch.linalg.norm(r)).item()


def test_experts_pass_forward_natural_weights_and_their_kernel_config(monkeypatch):
    captured = {}

    def fake_routed_moe(x_TD, scores_TE, gate_up_EFGD, down_EDF, **kernel_args):
        captured["kernel_args"] = kernel_args
        captured["weight_shapes"] = (gate_up_EFGD.shape, down_EDF.shape)
        captured["dtypes"] = {gate_up_EFGD.dtype, down_EDF.dtype}
        return _moe(
            x_TD, scores_TE, gate_up_EFGD[:, :, 0], down_EDF, gate_up_EFGD[:, :, 1]
        )

    monkeypatch.setattr(mx, "mxfp8_routed_moe", fake_routed_moe)
    experts = _experts(8, 16, 4, 2, quant_scheme="wrapX")
    x_TD = torch.randn(64, 8, dtype=torch.bfloat16)
    masked_scores_TE = _masked_scores(64, 4, 2)[0]

    output_TD = experts(x_TD, masked_scores_TE)

    assert captured["kernel_args"] == {
        "top_k": 2,
        "quant_scheme": "wrapX",
        "save_gate_up_proj_act": True,
        "tuning": None,
    }
    # Forward-natural gate/up [E, F, 2, D] and down [E, D, F], in bf16.
    assert captured["weight_shapes"] == ((4, 16, 2, 8), (4, 8, 16))
    assert captured["dtypes"] == {torch.bfloat16}
    torch.testing.assert_close(
        output_TD,
        _moe(
            x_TD,
            masked_scores_TE,
            *(w.bfloat16() for w in (experts.w1, experts.w2, experts.w3)),
        ),
    )


def test_experts_reject_a_recomputed_checkpoint():
    with pytest.raises(ValueError, match="not supported yet"):
        _experts(8, 16, 4, 2, save_gate_up_proj_act=False)


def test_mxfp8_experts_converter_moves_the_routed_experts():
    model = config_registry.deepseek_v3_16b_neuron_tp4_fsdp16().model_spec.model
    moes = [layer.moe for layer in model.layers]
    bf16_experts = [moe and moe.experts for moe in moes]
    bf16_neighbours = [moe and (moe.router, moe.shared_experts) for moe in moes]

    model = NeuronMXFP8GroupedExpertsConverter.Config().build().convert(model)

    assert moes[0] is None  # the dense first layer has no experts
    for moe, bf16, neighbours in zip(
        moes[1:], bf16_experts[1:], bf16_neighbours[1:], strict=True
    ):
        assert type(moe.experts) is mx.MXFP8NKIGroupedExperts.Config
        assert (moe.experts.quant_scheme, moe.experts.save_gate_up_proj_act) == (
            "1x32",
            True,
        )
        assert (moe.experts.dim, moe.experts.hidden_dim, moe.experts.num_experts) == (
            bf16.dim,
            bf16.hidden_dim,
            bf16.num_experts,
        )
        # Only the routed experts change; the router and shared experts stay bf16.
        assert moe.router is neighbours[0] and moe.shared_experts is neighbours[1]


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"), reason="requires a real Neuron trn3 device"
)
@pytest.mark.parametrize("kernel_config", KERNEL_CONFIGS)
def test_mxfp8_routed_experts_track_fp32_reference_on_trn3(kernel_config):
    # Kernel-valid shapes: dims multiples of 128 (wrapX needs them; 1x32 needs 32),
    # and tokens a multiple of 16 routed blocks (nkilib's indexed_flatten needs it).
    # routed_block_size() makes tokens / block = 2 * num_experts / top_k, so 16 / 2.
    tokens, dim, hidden_dim, num_experts, top_k = 8192, 512, 256, 16, 2
    torch.manual_seed(0)
    experts = _experts(dim, hidden_dim, num_experts, top_k, **kernel_config)
    weights_ref = [
        w.detach().bfloat16().float().requires_grad_(True)
        for w in (experts.w1, experts.w2, experts.w3)
    ]
    experts = experts.to("neuron")
    x_TD = torch.randn(tokens, dim, dtype=torch.bfloat16)
    masked_scores_TE, mask_TE = _masked_scores(tokens, num_experts, top_k)
    grad_TD = torch.randn(tokens, dim, dtype=torch.bfloat16)

    x_dev = x_TD.to("neuron").requires_grad_(True)
    scores_dev = masked_scores_TE.to("neuron").requires_grad_(True)
    output_TD = experts(x_dev, scores_dev)
    output_TD.backward(grad_TD.to("neuron"))

    x_ref = x_TD.float().requires_grad_(True)
    scores_ref = masked_scores_TE.bfloat16().float().requires_grad_(True)
    output_ref = _moe(x_ref, scores_ref, *weights_ref)
    output_ref.backward(grad_TD.float())

    pairs = {
        "output": (output_TD, output_ref),
        "x.grad": (x_dev.grad, x_ref.grad),
        # Only routed entries carry a gradient; the router's mask zeroes the rest.
        "scores.grad": (scores_dev.grad.cpu() * mask_TE, scores_ref.grad * mask_TE),
        "w1.grad": (experts.w1.grad, weights_ref[0].grad),
        "w2.grad": (experts.w2.grad, weights_ref[1].grad),
        "w3.grad": (experts.w3.grad, weights_ref[2].grad),
    }
    errors = {name: _rel_error(*pair) for name, pair in pairs.items()}
    assert all(error < _REL_ERROR_BAR for error in errors.values()), errors
