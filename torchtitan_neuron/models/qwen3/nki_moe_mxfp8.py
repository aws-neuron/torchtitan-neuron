# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Qwen3 ``NKIMoE`` experts on nkilib's MXFP8 routed MoE kernels.

The kernel ops are model-agnostic and live in
``torchtitan_neuron.models.common.nki_mxfp8_utils``; this is the Qwen3 TP-only
``NKIMoE`` glue. Shape suffixes: ``T`` tokens, ``D`` hidden, ``F`` TP-local expert
intermediate, ``E`` experts, ``G`` the gate/up pair (2).
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.distributed.tensor import DTensor

from torchtitan_neuron.components.quantization.mx_prequant import _Schedule
from torchtitan_neuron.models.common.nki_mxfp8_utils import (
    check_kernel_config,
    mxfp8_routed_moe,
    PrequantRoutedExpertsMixin,
    resolve_prequant_schedule,
)

from .nki_moe import NKIGroupedExperts


class MXFP8NKIGroupedExperts(PrequantRoutedExpertsMixin, NKIGroupedExperts):
    """``NKIGroupedExperts`` on the MXFP8 routed kernels.

    Same parameters, sharding and block tables as the bf16 path. The bf16 weights
    are quantized inside the kernels.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(NKIGroupedExperts.Config):
        quant_scheme: Literal["1x32", "wrapX"] = "1x32"
        """MXFP8 layout of every GEMM operand, as nkilib's ``QuantScheme`` values."""

        prequantize_weights: bool | _Schedule = False
        """Quantize the expert weights before the DP all-gather, so it moves FP8.

        ``True`` means ``"before_gather"``, which derives each encoding immediately
        before its own gather. ``"after_optimizer"`` builds both orientations once per
        optimizer step and keeps them resident, trading memory for not re-quantizing
        inside a recomputed forward. See ``resolve_prequant_schedule``.
        """

        save_gate_up_proj_act: bool = True
        """Save the gate/up activations for the backward. Must be on for now."""

        tuning: str | None = None
        """The kernel tunings as ``read_tuning``'s JSON text, which the converter reads
        from its ``tuning_path``. ``None`` leaves every config to the kernels."""

    def __init__(self, config: Config):
        super().__init__(config)
        check_kernel_config(
            config.quant_scheme,
            save_gate_up_proj_act=config.save_gate_up_proj_act,
            routed=True,
            tuning=config.tuning,
        )
        self.schedule = resolve_prequant_schedule(
            config.prequantize_weights, config.quant_scheme
        )
        self._init_prequant()
        self.quant_scheme = config.quant_scheme
        self.save_gate_up_proj_act = config.save_gate_up_proj_act
        self.tuning = config.tuning

    def raw_expert_parameter(self) -> torch.Tensor:
        return self._parameters["gate_up_proj_weight"]

    def local_expert_shards(self) -> tuple[torch.Tensor, torch.Tensor]:
        # The registered layout is gate/up [E, D, 2, F] and down [E, F, D], so both
        # need the permutes the BF16 path applies -- just to the local shard.
        gate_up_local, down_local = (
            w.to_local() if isinstance(w, DTensor) else w
            for w in (
                self._parameters["gate_up_proj_weight"],
                self._parameters["down_proj_weight"],
            )
        )
        return gate_up_local.permute(0, 3, 2, 1), down_local.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        masked_scores: torch.Tensor,
    ) -> torch.Tensor:
        if self.schedule is not None:
            return self.prequantized_forward(hidden_states, masked_scores)
        # TP shards the experts as DTensors; the kernels take this rank's shard.
        gate_up_EDGF, down_EFD = (
            (w.to_local() if isinstance(w, DTensor) else w).bfloat16()
            for w in (self.gate_up_proj_weight, self.down_proj_weight)
        )
        return mxfp8_routed_moe(
            hidden_states,
            masked_scores,
            # Forward-natural layouts: gate/up [E, F, 2, D], down [E, D, F].
            gate_up_EDGF.permute(0, 3, 2, 1),
            down_EFD.transpose(1, 2),
            top_k=self.top_k,
            quant_scheme=self.quant_scheme,
            save_gate_up_proj_act=self.save_gate_up_proj_act,
            tuning=self.tuning,
        )
