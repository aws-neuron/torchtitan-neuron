# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

# ruff: noqa: E402

import pytest
import torch

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")
mx = pytest.importorskip("torchtitan_neuron.models.gpt_oss.nki_moe_mxfp8")

from torchtitan.tools.utils import has_neuron_capability

# trn3 cases: (dim, hidden_dim, kernel config). Every scheme runs with a saved
# gate/up checkpoint; recomputing it is rejected until the kernel can.
TRN3_CASES = [
    # 128-aligned, so both MXFP8 layouts run.
    *(
        pytest.param(512, 384, {"quant_scheme": scheme}, id=scheme)
        for scheme in ("1x32", "wrapX")
    ),
    # GPT-OSS-20B per rank at TP2. H = 22 * 128 + 64 takes 1x32's non-128-aligned
    # tail; wrapX can't run it.
    pytest.param(2880, 1440, {"quant_scheme": "1x32"}, id="1x32-gpt_oss_20b_tp2"),
]

# MXFP8-vs-fp32 relative-error bar, as for the Qwen3 and DeepSeek-V3 routed experts.
_REL_ERROR_BAR = 0.10


def _experts(dim, hidden_dim, num_experts, top_k, **config):
    experts = mx.MXFP8NKIGroupedExperts(
        mx.MXFP8NKIGroupedExperts.Config(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            **config,
        )
    )
    with torch.no_grad():
        experts.mlp1_weight.normal_(std=dim**-0.5)
        experts.mlp2_weight.normal_(std=hidden_dim**-0.5)
        experts.mlp1_bias.uniform_(-0.5, 0.5)
        experts.mlp1_bias[:, 1] += 1.0  # GPT-OSS's +1 on the up bias
        experts.mlp2_bias.uniform_(-0.5, 0.5)
    return experts


def _masked_scores(tokens, num_experts, top_k):
    scores_TE = torch.rand(tokens, num_experts)
    top_TK = scores_TE.topk(top_k, dim=-1).indices
    mask_TE = torch.zeros_like(scores_TE, dtype=torch.bool).scatter_(-1, top_TK, True)
    masked_TE = scores_TE * mask_TE
    return masked_TE / masked_TE.sum(dim=-1, keepdim=True), mask_TE


def _moe(
    x_TD, scores_TE, gate_up_EDGF, gate_up_bias_EGF, down_EFD, down_bias_ED, limit
):
    """GPT-OSS experts, with the +1 baked into the up bias, from the param layouts."""
    out_TD = torch.zeros(x_TD.shape[0], down_EFD.shape[-1], dtype=x_TD.dtype)
    for e in range(gate_up_EDGF.shape[0]):
        gate_TF = (x_TD @ gate_up_EDGF[e, :, 0] + gate_up_bias_EGF[e, 0]).clamp(
            max=limit
        )
        up_TF = (x_TD @ gate_up_EDGF[e, :, 1] + gate_up_bias_EGF[e, 1]).clamp(
            -limit + 1, limit + 1
        )
        h_TF = gate_TF * torch.sigmoid(1.702 * gate_TF) * up_TF
        out_TD = out_TD + scores_TE[:, e : e + 1] * (
            h_TF @ down_EFD[e] + down_bias_ED[e]
        )
    return out_TD


def _rel_error(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to("cpu").float()
    r = ref.detach().to("cpu").float()
    return (torch.linalg.norm(a - r) / torch.linalg.norm(r)).item()


def test_experts_pass_forward_natural_weights_and_the_gpt_oss_kernel_config(
    monkeypatch,
):
    captured = {}

    def fake_routed_moe(x_TD, scores_TE, gate_up_EFGD, down_EDF, **kernel_args):
        gate_up_bias_EGF = kernel_args.pop("gate_up_bias_EGF")
        down_bias_ED = kernel_args.pop("down_bias_ED")
        captured["kernel_args"] = kernel_args
        captured["shapes"] = tuple(
            t.shape
            for t in (x_TD, gate_up_EFGD, down_EDF, gate_up_bias_EGF, down_bias_ED)
        )
        captured["down_bias_ED"] = down_bias_ED
        return _moe(
            x_TD,
            scores_TE,
            gate_up_EFGD.permute(0, 3, 2, 1),
            gate_up_bias_EGF,
            down_EDF.transpose(1, 2),
            down_bias_ED,
            kernel_args["gate_clamp_upper"],
        )

    monkeypatch.setattr(mx, "mxfp8_routed_moe", fake_routed_moe)
    # tp_degree=2 stands in for a TP mesh: each rank adds half the down bias.
    experts = _experts(64, 32, 4, 2, tp_degree=2, swiglu_limit=1.0)
    x_TD = torch.randn(64, 64, dtype=torch.bfloat16)
    masked_scores_TE = _masked_scores(64, 4, 2)[0].bfloat16()

    output_TD = experts(x_TD, masked_scores_TE)

    assert captured["kernel_args"] == {
        "top_k": 2,
        "quant_scheme": "1x32",
        "save_gate_up_proj_act": True,
        "tuning": None,
        "activation": "swish",
        "gate_clamp_upper": 1.0,
        "up_clamp_lower": 0.0,
        "up_clamp_upper": 2.0,
    }
    # Forward-natural gate/up [E, F, 2, D] and down [E, D, F], and the biases.
    assert captured["shapes"] == (
        (64, 64),
        (4, 32, 2, 64),
        (4, 64, 32),
        (4, 2, 32),
        (4, 64),
    )
    assert captured["down_bias_ED"].dtype == torch.bfloat16
    torch.testing.assert_close(
        captured["down_bias_ED"], (experts.mlp2_bias / 2).bfloat16()
    )
    params = [
        p.bfloat16()
        for p in (
            experts.mlp1_weight,
            experts.mlp1_bias,
            experts.mlp2_weight,
            experts.mlp2_bias / 2,
        )
    ]
    torch.testing.assert_close(
        output_TD, _moe(x_TD, masked_scores_TE, *params, limit=1.0)
    )

    # The halved down bias still gets the full gradient: sum_t score * dY.
    grad_TD = torch.randn_like(output_TD)
    output_TD.backward(grad_TD)
    torch.testing.assert_close(
        experts.mlp2_bias.grad,
        (masked_scores_TE.float().T @ grad_TD.float()),
        atol=0.05,
        rtol=0.02,
    )


def test_experts_reject_an_unknown_quant_scheme():
    with pytest.raises(ValueError, match="QuantScheme"):
        _experts(8, 16, 4, 2, quant_scheme="2x16")


def test_experts_reject_a_recomputed_checkpoint():
    with pytest.raises(ValueError, match="not supported yet"):
        _experts(8, 16, 4, 2, save_gate_up_proj_act=False)


def test_experts_reject_a_dim_the_scheme_cannot_tile():
    # GPT-OSS's 2880 is a multiple of 32 but not of 128.
    _experts(2880, 64, 4, 2)
    with pytest.raises(ValueError, match="dim to be a multiple of 128; got dim=2880"):
        _experts(2880, 64, 4, 2, quant_scheme="wrapX")


def test_experts_reject_a_per_rank_hidden_dim_the_scheme_cannot_tile():
    # 720 is GPT-OSS-20B's per-rank intermediate at TP4.
    experts = _experts(64, 720, 4, 2)
    with pytest.raises(ValueError, match="hidden_dim/tp=720"):
        experts(torch.randn(16, 64), _masked_scores(16, 4, 2)[0])


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"), reason="requires a real Neuron trn3 device"
)
@pytest.mark.parametrize("dim, hidden_dim, kernel_config", TRN3_CASES)
def test_mxfp8_gpt_oss_experts_track_fp32_reference_on_trn3(
    dim, hidden_dim, kernel_config
):
    # Tokens a multiple of 16 routed blocks (nkilib's indexed_flatten needs it).
    # routed_block_size() makes tokens / block = 2 * num_experts / top_k, so 16 / 2.
    # swiglu_limit 3 clamps a few elements; tighter limits put so many near a clamp
    # boundary that MXFP8 noise flips their gradient on or off, and the gate/up
    # gradients miss the bar.
    tokens, num_experts, top_k, limit = 8192, 16, 2, 3.0
    torch.manual_seed(0)
    experts = _experts(
        dim, hidden_dim, num_experts, top_k, swiglu_limit=limit, **kernel_config
    )
    params_ref = [
        p.detach().bfloat16().float().requires_grad_(True)
        for p in (
            experts.mlp1_weight,
            experts.mlp1_bias,
            experts.mlp2_weight,
            experts.mlp2_bias,
        )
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
    output_ref = _moe(x_ref, scores_ref, *params_ref, limit=limit)
    output_ref.backward(grad_TD.float())

    names = ("mlp1_weight", "mlp1_bias", "mlp2_weight", "mlp2_bias")
    pairs = {
        "output": (output_TD, output_ref),
        "x.grad": (x_dev.grad, x_ref.grad),
        # Only routed entries carry a gradient; the router's mask zeroes the rest.
        "scores.grad": (scores_dev.grad.cpu() * mask_TE, scores_ref.grad * mask_TE),
        **{
            f"{name}.grad": (getattr(experts, name).grad, ref.grad)
            for name, ref in zip(names, params_ref, strict=True)
        },
    }
    errors = {name: _rel_error(*pair) for name, pair in pairs.items()}
    assert all(error < _REL_ERROR_BAR for error in errors.values()), errors
