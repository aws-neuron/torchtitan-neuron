# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""CPU tests of GroupedMmSelectiveAC: which expert grouped_mm calls the backward recomputes."""

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode
from torchtitan.distributed.activation_checkpoint import SelectiveAC

from torchtitan_neuron.models.common.activation_checkpoint import GroupedMmSelectiveAC

E, D, F, R = 4, 64, 16, 128
# The down projection's input gradient (grad[R, D] x w2[E, D, F]) also narrows its input.
_DOWN_DGRAD = 1


class _Experts(nn.Module):
    def __init__(self, fused: bool):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.fused = fused
        width = 2 * F if fused else F
        self.w1 = nn.Parameter(
            (torch.randn(E, width, D, generator=g) / D**0.5).bfloat16()
        )
        if not fused:
            self.w3 = nn.Parameter(
                (torch.randn(E, F, D, generator=g) / D**0.5).bfloat16()
            )
        self.w2 = nn.Parameter(
            (torch.randn(E, D, F, generator=g) / F**0.5).bfloat16()
        )

    def forward(self, x, offs):
        h = torch._grouped_mm(x, self.w1.transpose(-2, -1), offs=offs)
        if self.fused:
            gate, up = h.chunk(2, dim=-1)
            h = torch.nn.functional.silu(gate) * up
        else:
            up = torch._grouped_mm(x, self.w3.transpose(-2, -1), offs=offs)
            h = torch.nn.functional.silu(h) * up
        return torch._grouped_mm(h, self.w2.transpose(-2, -1), offs=offs)


class _CountUpProjections(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._grouped_mm.default and args[1].dim() == 3:
            if args[1].shape[-1] < args[0].shape[-1]:
                self.count += 1
        return func(*args, **(kwargs or {}))


def _run(policy, *, fused=False, base_fqn="layers.0"):
    module = _Experts(fused)
    if policy is not None:
        module = policy.build()._wrap_block(module, base_fqn=base_fqn)
    x = torch.randn(R, D, generator=torch.Generator().manual_seed(1)).bfloat16()
    x.requires_grad_()
    offs = torch.tensor([20, 60, 60, 128], dtype=torch.int32)
    mode = _CountUpProjections()
    with mode:
        # The weighted sum needs the down output in the backward, as the MoE combine does.
        out = module(x, offs)
        (out.float() * out.detach().float()).sum().backward()
    grads = [x.grad] + [p.grad for p in module.parameters()]
    return mode.count, grads


@pytest.mark.parametrize(
    "fused, save, freq, fqn, recomputed",
    [
        (False, "gate_up", 1, "layers.0", 0),
        (False, "gate", 1, "layers.0", 1),
        (False, "up", 1, "layers.0", 1),
        (False, "gate_up", 2, "layers.2", 0),
        (False, "gate_up", 2, "layers.1", 2),
        (True, "gate_up", 1, "layers.0", 0),
        (True, "up", 1, "layers.0", 1),
    ],
)
def test_recomputes_only_the_unsaved_projections(fused, save, freq, fqn, recomputed):
    policy = GroupedMmSelectiveAC.Config(
        save_grouped_mm=save, grouped_mm_layer_freq=freq
    )
    calls, grads = _run(policy, fused=fused, base_fqn=fqn)
    forward_calls = 1 if fused else 2
    assert calls - forward_calls - _DOWN_DGRAD == recomputed
    _, ref = _run(None, fused=fused)
    for g, r in zip(grads, ref, strict=True):
        assert torch.equal(g, r)


def test_stock_selective_ac_recomputes_every_projection():
    _, ref = _run(None)
    calls, grads = _run(SelectiveAC.Config())
    assert calls == 2 + 2 + _DOWN_DGRAD
    for g, r in zip(grads, ref, strict=True):
        assert torch.equal(g, r)


def test_rejects_a_layer_frequency_below_one():
    with pytest.raises(ValueError, match="grouped_mm_layer_freq"):
        _run(GroupedMmSelectiveAC.Config(grouped_mm_layer_freq=0))


@pytest.mark.parametrize("save, warns", [("up", True), ("gate_up", False)])
def test_warns_when_fused_experts_save_nothing(monkeypatch, save, warns):
    from torchtitan_neuron.models.common import activation_checkpoint as ac

    messages = []
    monkeypatch.setattr(ac, "warn_once", lambda _logger, msg: messages.append(msg))
    _run(GroupedMmSelectiveAC.Config(save_grouped_mm=save), fused=True)
    assert bool(messages) == warns
