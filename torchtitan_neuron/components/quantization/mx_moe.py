# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Converter that moves NKI MoE experts onto nkilib's MXFP8 MoE kernels."""

from dataclasses import dataclass, fields
from typing import Literal

from torchtitan.components.quantization import QuantizationConverter
from torchtitan.config import derive
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.tools.logging import logger

from torchtitan_neuron.components.quantization.mx_prequant import _Schedule


class NeuronMXFP8GroupedExpertsConverter(QuantizationConverter):
    """Replace the bf16 NKI expert configs with their nkilib MXFP8 counterparts.

    neuron_ep ``BWMMGroupedExperts`` become ``MXFP8BWMMGroupedExperts`` (dense
    kernels). The TP-only Qwen3, DeepSeek-V3 and GPT-OSS ``NKIGroupedExperts`` become
    their ``MXFP8NKIGroupedExperts`` (routed kernels). Any other ``GroupedExperts``
    raises, as does a model without NKI experts: the MXFP8 kernels rely on the NKI
    experts' token layout. Only experts are converted, so the router stays bf16.

    The kernel tunings come from the JSON file at ``tuning_path``, read when the
    converter runs; the experts' configs carry its content, so a config dump
    reproduces the run.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(QuantizationConverter.Config):
        quant_scheme: Literal["1x32", "wrapX"] = "1x32"
        """MXFP8 layout of every GEMM operand, as nkilib's ``QuantScheme`` values."""

        prequantize_weights: bool | _Schedule = False
        """Quantize the expert weights before the DP all-gather, so it moves FP8.

        ``True`` means ``"before_gather"``, as in the dense path; ``"after_optimizer"``
        keeps both encodings resident instead of rebuilding them per use. SimpleFSDP
        only: it needs the raw parameter to still be sharded when the forward runs.

        Only the experts whose MXFP8 config carries this field implement it -- the
        routed TP-only Qwen3 and DeepSeek-V3 experts. Asking for it elsewhere raises.
        """

        save_gate_up_proj_act: bool = True
        """Save the gate/up activations for the backward. Must be on for now."""

        tuning_path: str | None = None
        """JSON file of kernel tunings, per-block-size matmul configs included (see
        ``torchtitan_neuron.models.common.nki_mxfp8_utils.read_tuning``). ``None``
        lets the kernels pick their own configs."""

    def __init__(self, config: Config):
        self.config = config

    def convert(self, model_config):
        # Deferred: older nkilib builds lack the MXFP8 MoE kernels.
        from torchtitan_neuron.models.common.nki_moe_mxfp8 import (
            MXFP8BWMMGroupedExperts,
        )
        from torchtitan_neuron.models.common.nki_mxfp8_utils import read_tuning
        from torchtitan_neuron.models.deepseek_v3 import (
            nki_moe as deepseek_v3_nki_moe,
            nki_moe_mxfp8 as deepseek_v3_nki_moe_mxfp8,
        )
        from torchtitan_neuron.models.gpt_oss import (
            nki_moe as gpt_oss_nki_moe,
            nki_moe_mxfp8 as gpt_oss_nki_moe_mxfp8,
        )
        from torchtitan_neuron.models.qwen3 import (
            nki_moe as qwen3_nki_moe,
            nki_moe_mxfp8 as qwen3_nki_moe_mxfp8,
        )

        bwmm_experts = qwen3_nki_moe.BWMMGroupedExperts.Config
        mxfp8_experts = {
            bwmm_experts: MXFP8BWMMGroupedExperts.Config,
            qwen3_nki_moe.NKIGroupedExperts.Config: (
                qwen3_nki_moe_mxfp8.MXFP8NKIGroupedExperts.Config
            ),
            deepseek_v3_nki_moe.NKIGroupedExperts.Config: (
                deepseek_v3_nki_moe_mxfp8.MXFP8NKIGroupedExperts.Config
            ),
            gpt_oss_nki_moe.NKIGroupedExperts.Config: (
                gpt_oss_nki_moe_mxfp8.MXFP8NKIGroupedExperts.Config
            ),
        }
        # The NKIGroupedExperts are not GroupedExperts, so each needs its own traversal.
        matches = [
            match
            for source_cls in (
                GroupedExperts.Config,
                qwen3_nki_moe.NKIGroupedExperts.Config,
                deepseek_v3_nki_moe.NKIGroupedExperts.Config,
                gpt_oss_nki_moe.NKIGroupedExperts.Config,
            )
            for match in model_config.traverse(source_cls)
        ]
        if not matches:
            raise ValueError("No NKI MoE experts to convert to MXFP8.")
        tuning_path = self.config.tuning_path
        tuning = (
            read_tuning(tuning_path, self.config.quant_scheme) if tuning_path else None
        )
        for fqn, config, parent, attr in matches:
            if type(config) not in mxfp8_experts:
                raise ValueError(
                    f"{fqn}: no MXFP8 MoE kernel for {type(config).__qualname__}."
                )
            kernel_config = {
                "quant_scheme": self.config.quant_scheme,
                "save_gate_up_proj_act": self.config.save_gate_up_proj_act,
                "tuning": tuning,
            }
            target_cls = mxfp8_experts[type(config)]
            if "prequantize_weights" in {f.name for f in fields(target_cls)}:
                kernel_config["prequantize_weights"] = self.config.prequantize_weights
            elif self.config.prequantize_weights:
                raise ValueError(
                    f"{fqn}: {target_cls.__qualname__} does not implement the "
                    "pre-quantized weight path -- it has no prequantize_weights field "
                    "and no PrequantRoutedExpertsMixin. Only the routed TP-only Qwen3 "
                    "and DeepSeek-V3 experts do."
                )
            new_config = derive(config, target_cls, **kernel_config)
            if parent is None:
                model_config = new_config
            elif isinstance(parent, list):
                parent[attr] = new_config
            else:
                setattr(parent, attr, new_config)

        logger.info(
            f"Converted the NKI MoE experts to {self.config.quant_scheme} MXFP8 kernels"
            + (f", tuned by {tuning_path}" if tuning_path else "")
        )
        return model_config
