# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""MoE token dispatcher that runs the token combine as one fused NKI kernel on Neuron.

``NeuronTokenDispatcher`` is the ``AllToAllTokenDispatcher`` that the MoE models use by
default. With EP=1 its combine calls ``torch_neuronx.python_ops.moe_combine.scaled_combine``,
which runs the score and scatter-add as one NKI kernel. It runs the ``AllToAllTokenDispatcher``
combine when the kernel declines the call, under tracing, off Neuron and with EP > 1. The
dispatch does not change.

Shape suffixes: T tokens, D model dim, R and N routed rows (T * top_k with EP=1).
"""

from dataclasses import dataclass

import torch
from torch._subclasses.fake_tensor import is_fake

from torchtitan.config import derive
from torchtitan.models.common.token_dispatcher import (
    AllToAllDispatchMetadata,
    AllToAllTokenDispatcher,
)


def fused_combine(
    routed_output_RD: torch.Tensor,
    topk_scores_N: torch.Tensor,
    token_indices_N: torch.Tensor,
    x_TD: torch.Tensor,
) -> torch.Tensor | None:
    """The local combine ``scatter_add(zeros_like(x_TD), bf16(fp32(routed) * scores))``, or None.

    Returns None when ``moe_combine.scaled_combine`` declines the call, under tracing and off
    Neuron.
    """
    tensors = (routed_output_RD, topk_scores_N, token_indices_N, x_TD)
    if torch.compiler.is_compiling() or any(is_fake(t) for t in tensors):
        return None
    if x_TD.device.type != "neuron":
        return None
    if x_TD.dim() != 2 or x_TD.dtype != routed_output_RD.dtype:
        return None
    if routed_output_RD.dim() != 2 or routed_output_RD.shape[1] != x_TD.shape[1]:
        return None
    from torch_neuronx.python_ops import moe_combine

    return moe_combine.scaled_combine(
        routed_output_RD, topk_scores_N, token_indices_N, x_TD.shape[0]
    )


class NeuronTokenDispatcher(AllToAllTokenDispatcher):
    """``AllToAllTokenDispatcher`` with the fused NKI combine for EP=1."""

    @dataclass(kw_only=True, slots=True)
    class Config(AllToAllTokenDispatcher.Config):
        pass

    # pyrefly: ignore [bad-override]
    def combine(
        self,
        routed_output_RD: torch.Tensor,
        metadata: AllToAllDispatchMetadata,
        x_TD: torch.Tensor,
        *,
        num_local_tokens_after_padding: int,
        local_seq_len_after_padding: int,
    ) -> torch.Tensor:
        if self.ep_mesh is None:
            out = fused_combine(
                routed_output_RD,
                metadata.topk_scores_experts_sorted_N,
                metadata.token_indices_experts_sorted_N,
                x_TD,
            )
            if out is not None:
                return out
        return super().combine(
            routed_output_RD,
            metadata,
            x_TD,
            num_local_tokens_after_padding=num_local_tokens_after_padding,
            local_seq_len_after_padding=local_seq_len_after_padding,
        )


def use_neuron_token_dispatcher(model_config) -> int:
    """Replace each ``AllToAllTokenDispatcher.Config`` of the MoE layers in place.

    Returns the number of replaced dispatcher configs.
    """
    replaced = 0
    for layer in model_config.layers:
        moe = getattr(layer, "moe", None)
        if moe is None:
            continue
        cfg = moe.experts.token_dispatcher
        if type(cfg) is AllToAllTokenDispatcher.Config:
            moe.experts.token_dispatcher = derive(cfg, NeuronTokenDispatcher.Config)
            replaced += 1
    return replaced
