# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Tests for NeuronTokenDispatcher, the AllToAllTokenDispatcher with the fused NKI combine.

With EP=1 its combine must be bitwise equal to the AllToAllTokenDispatcher combine: the
output, the routed-row gradient and the router-score gradient. A call that the kernel does
not take, a call under tracing and a call off Neuron must run the AllToAllTokenDispatcher
combine. The CPU tests need no torch_neuronx. The device tests need torch_neuronx and
TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=1 exported before the process starts.
"""

import importlib.util
import os
from dataclasses import dataclass, field

import pytest
import torch

from torchtitan.config import Configurable
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher

from torchtitan_neuron.models.common.token_dispatcher import (
    fused_combine,
    NeuronTokenDispatcher,
    use_neuron_token_dispatcher,
)

needs_neuron = pytest.mark.skipif(
    importlib.util.find_spec("torch_neuronx") is None
    or os.environ.get("TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS") != "1",
    reason="needs torch_neuronx and TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=1",
)


def _inputs(T, E, K, D, dtype=torch.bfloat16, seed=0):  # noqa: N803
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(T, E, generator=g)
    scores_TK, experts_TK = torch.topk(torch.softmax(logits, -1), K, dim=-1)
    x_TD = (torch.randn(T, D, generator=g) / 4).to(dtype)
    routed_ND = (torch.randn(T * K, D, generator=g) / 4).to(dtype)
    grad_TD = (torch.randn(T, D, generator=g) / 4).to(dtype)
    counts_E = torch.bincount(experts_TK.reshape(-1), minlength=E)
    return x_TD, scores_TK.contiguous(), experts_TK, counts_E, routed_ND, grad_TD


def _run(cls, T, E, K, D, *, device, dtype=torch.bfloat16):  # noqa: N803
    """Dispatch, then combine ``routed`` as the expert output. Returns out, d_routed, d_scores."""
    x_TD, scores_TK, experts_TK, counts_E, routed_ND, grad_TD = _inputs(
        T, E, K, D, dtype
    )
    dispatcher = cls(cls.Config(num_experts=E, top_k=K))
    x_TD = x_TD.to(device)
    scores_TK = scores_TK.to(device).requires_grad_(True)
    _, _, metadata = dispatcher.dispatch(
        x_TD, scores_TK, experts_TK.to(device), counts_E.to(device)
    )
    routed_ND = routed_ND.to(device).requires_grad_(True)
    out_TD = dispatcher.combine(
        routed_ND,
        metadata,
        x_TD,
        num_local_tokens_after_padding=T,
        local_seq_len_after_padding=T,
    )
    out_TD.backward(grad_TD.to(device))
    return out_TD.detach().cpu(), routed_ND.grad.cpu(), scores_TK.grad.cpu()


def _bits_equal(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.view(-1), b.view(-1))
    )


def _score_grads_equal(a, b):
    """Bitwise, except that a zero matches a zero of either sign."""
    same_bits = a.view(torch.int32) == b.view(torch.int32)
    return bool((same_bits | ((a == 0) & (b == 0))).all())


class _Experts(Configurable):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        token_dispatcher: Configurable.Config


class _MoE(Configurable):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        experts: _Experts.Config


class _Layer(Configurable):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        moe: _MoE.Config | None = None


class _Model(Configurable):
    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        layers: list = field(default_factory=list)


class _OtherDispatcher(AllToAllTokenDispatcher):
    @dataclass(kw_only=True, slots=True)
    class Config(AllToAllTokenDispatcher.Config):
        pass


def _layer(dispatcher):
    return _Layer.Config(
        moe=_MoE.Config(experts=_Experts.Config(token_dispatcher=dispatcher))
    )


def test_use_neuron_token_dispatcher_replaces_only_alltoall_configs():
    other = _OtherDispatcher.Config(num_experts=4, top_k=1)
    model = _Model.Config(
        layers=[
            _Layer.Config(),
            _layer(AllToAllTokenDispatcher.Config(num_experts=8, top_k=2)),
            _layer(other),
        ]
    )

    assert use_neuron_token_dispatcher(model) == 1

    new = model.layers[1].moe.experts.token_dispatcher
    assert type(new) is NeuronTokenDispatcher.Config
    assert (new.num_experts, new.top_k) == (8, 2)
    assert model.layers[2].moe.experts.token_dispatcher is other
    assert model.layers[0].moe is None
    assert isinstance(new.build(), NeuronTokenDispatcher)


def test_combine_off_neuron_runs_torchtitan_combine():
    shape = (64, 8, 2, 32)
    x_TD, scores_TK, _, _, routed_ND, _ = _inputs(*shape)
    token_idx_N = torch.arange(routed_ND.shape[0]) // shape[2]
    assert fused_combine(routed_ND, scores_TK.view(-1), token_idx_N, x_TD) is None
    want = _run(AllToAllTokenDispatcher, *shape, device="cpu")
    got = _run(NeuronTokenDispatcher, *shape, device="cpu")
    assert all(_bits_equal(a, b) for a, b in zip(got, want, strict=True))


def test_combine_under_compile_runs_torchtitan_combine():
    T, E, K, D = 64, 8, 2, 32  # noqa: N806
    x_TD, scores_TK, experts_TK, counts_E, routed_ND, _ = _inputs(T, E, K, D)
    dispatcher = NeuronTokenDispatcher(
        NeuronTokenDispatcher.Config(num_experts=E, top_k=K)
    )
    _, _, metadata = dispatcher.dispatch(x_TD, scores_TK, experts_TK, counts_E)
    want = AllToAllTokenDispatcher.combine(
        dispatcher,
        routed_ND,
        metadata,
        x_TD,
        num_local_tokens_after_padding=T,
        local_seq_len_after_padding=T,
    )
    compiled = torch.compile(
        lambda r: dispatcher.combine(
            r,
            metadata,
            x_TD,
            num_local_tokens_after_padding=T,
            local_seq_len_after_padding=T,
        ),
        backend="eager",
        fullgraph=True,
    )
    assert _bits_equal(compiled(routed_ND), want)


# (T, E, K, D): the per-TP-rank MoE shapes of Qwen3-30B-A3B, DeepSeek-V3-16B and GPT-OSS-20B
# at local batch 4 and sequence 4096, then a small shape.
_SHAPES = [
    (16384, 128, 8, 2048),
    (16384, 64, 6, 2048),
    (16384, 32, 4, 2880),
    (512, 8, 2, 2048),
]


def _moe_combine():
    import torch_neuronx  # noqa: F401
    from torch_neuronx.python_ops import moe_combine

    return moe_combine


@needs_neuron
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: "T{}_E{}_K{}_D{}".format(*s))
def test_combine_matches_torchtitan_combine_on_neuron(shape):
    moe_combine = _moe_combine()
    before = dict(moe_combine.stats)
    want = _run(AllToAllTokenDispatcher, *shape, device="neuron")
    assert moe_combine.stats == before
    got = _run(NeuronTokenDispatcher, *shape, device="neuron")
    assert moe_combine.stats["fwd"] == before["fwd"] + 1
    assert moe_combine.stats["bwd"] == before["bwd"] + 1
    assert _bits_equal(got[0], want[0])
    assert _bits_equal(got[1], want[1])
    assert got[2].dtype == want[2].dtype
    assert _score_grads_equal(got[2], want[2])


@needs_neuron
def test_ineligible_combine_runs_torchtitan_combine_on_neuron():
    moe_combine = _moe_combine()
    shape = (512, 8, 2, 2048)
    want = _run(AllToAllTokenDispatcher, *shape, device="neuron", dtype=torch.float32)
    before = dict(moe_combine.stats)
    got = _run(NeuronTokenDispatcher, *shape, device="neuron", dtype=torch.float32)
    assert moe_combine.stats["fwd"] == before["fwd"]
    assert moe_combine.stats["declined"] == before["declined"] + 1
    assert all(_bits_equal(a, b) for a, b in zip(got, want, strict=True))


@needs_neuron
def test_combine_under_compile_runs_torchtitan_combine_on_neuron():
    moe_combine = _moe_combine()
    T, E, K, D = 512, 8, 2, 2048  # noqa: N806
    x_TD, scores_TK, experts_TK, counts_E, routed_ND, _ = _inputs(T, E, K, D)
    dispatcher = NeuronTokenDispatcher(
        NeuronTokenDispatcher.Config(num_experts=E, top_k=K)
    )
    x_TD = x_TD.to("neuron")
    scores_TK = scores_TK.to("neuron").requires_grad_(True)
    _, _, metadata = dispatcher.dispatch(
        x_TD, scores_TK, experts_TK.to("neuron"), counts_E.to("neuron")
    )
    before = dict(moe_combine.stats)
    compiled = torch.compile(
        lambda r: dispatcher.combine(
            r,
            metadata,
            x_TD,
            num_local_tokens_after_padding=T,
            local_seq_len_after_padding=T,
        ),
        backend="eager",
        fullgraph=True,
    )
    routed_ND = routed_ND.to("neuron").requires_grad_(True)
    out_TD = compiled(routed_ND)
    out_TD.sum().backward()
    assert moe_combine.stats == before
    assert out_TD.shape == (T, D)
    assert routed_ND.grad.shape == routed_ND.shape
    assert scores_TK.grad.shape == scores_TK.shape
