# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""GPT-OSS ``NKIMoE`` experts on nkilib's MXFP8 routed MoE kernels.

The kernel ops are model-agnostic and live in
``torchtitan_neuron.models.common.nki_mxfp8_utils``; this is the GPT-OSS TP-only
``NKIMoE`` glue: Swish with the GPT-OSS clamps and gate/up and down biases. The
GPT-OSS models (hidden and intermediate size 2880) run 1x32 only, at TP1 or TP2:
wrapX needs multiples of 128, and 1x32 needs multiples of 32, which the per-rank
intermediate at TP4 (720) and TP8 (360) is not. Shape suffixes: ``T`` tokens,
``D`` hidden, ``F`` TP-local expert intermediate, ``E`` experts, ``G`` the gate/up
pair (2).
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.distributed.tensor import DTensor

from torchtitan.models.gpt_oss.moe import ScaleBiasForward

from torchtitan_neuron.models.common.nki_mxfp8_utils import (
    check_kernel_config,
    mxfp8_routed_moe,
)

from .nki_moe import _local, NKIGroupedExperts

# What the hidden and TP-local intermediate sizes must be multiples of, per scheme.
_DIM_ALIGN = {"1x32": 32, "wrapX": 128}


class MXFP8NKIGroupedExperts(NKIGroupedExperts):
    """``NKIGroupedExperts`` on the MXFP8 routed kernels.

    Same parameters and sharding as the bf16 path. The bf16 weights are quantized
    inside the kernels.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(NKIGroupedExperts.Config):
        quant_scheme: Literal["1x32", "wrapX"] = "1x32"
        """MXFP8 layout of every GEMM operand, as nkilib's ``QuantScheme`` values."""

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
        self.quant_scheme = config.quant_scheme
        self.save_gate_up_proj_act = config.save_gate_up_proj_act
        self.tuning = config.tuning
        # The kernels would reject these shapes deep in the NKI trace; say why here.
        self._align = _DIM_ALIGN[config.quant_scheme]
        if config.dim % self._align:
            raise ValueError(
                f"MXFP8 GPT-OSS experts ({config.quant_scheme}) need dim to be a "
                f"multiple of {self._align}; got dim={config.dim}."
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        masked_scores: torch.Tensor,
    ) -> torch.Tensor:
        # TP shards the experts as DTensors; the kernels take this rank's shard.
        gate_up_EDGF, gate_up_bias_EGF, down_EFD = (
            _local(p).bfloat16()
            for p in (self.mlp1_weight, self.mlp1_bias, self.mlp2_weight)
        )
        tp_degree = self._tp_degree
        if isinstance(self.mlp1_weight, DTensor):
            mesh = self.mlp1_weight.device_mesh
            if "tp" in mesh.mesh_dim_names:
                tp_degree = mesh.size(mesh.mesh_dim_names.index("tp"))
        if gate_up_EDGF.shape[-1] % self._align:
            raise ValueError(
                f"MXFP8 GPT-OSS experts ({self.quant_scheme}) need hidden_dim per TP "
                f"rank to be a multiple of {self._align}; got "
                f"hidden_dim/tp={gate_up_EDGF.shape[-1]} (hidden_dim={self.hidden_dim}, "
                f"tp={tp_degree})."
            )
        # Every TP rank adds the replicated down bias to its partial output, so each
        # adds 1/tp of it; its gradient stays unscaled.
        down_bias_ED = ScaleBiasForward.apply(
            _local(self.mlp2_bias), tp_degree, torch.bfloat16
        )
        limit = self.swiglu_limit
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
            gate_up_bias_EGF=gate_up_bias_EGF,
            down_bias_ED=down_bias_ED,
            activation="swish",
            # GPT-OSS clamps the up to [-limit, limit] before adding 1; the +1 is
            # baked into the up bias, so the window shifts by 1.
            gate_clamp_upper=limit,
            up_clamp_lower=-limit + 1.0,
            up_clamp_upper=limit + 1.0,
        )
