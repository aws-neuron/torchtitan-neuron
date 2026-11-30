# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Selective activation checkpointing that also saves the MoE expert up-projections."""

from dataclasses import dataclass
from typing import cast, Literal

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.utils.checkpoint import (
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)
from torchtitan.distributed.activation_checkpoint import SelectiveAC
from torchtitan.tools.logging import logger, warn_once

_GROUPED_MM = torch.ops.aten._grouped_mm.default
_MM_OPS = (torch.ops.aten.mm.default, torch.ops.aten.linear.default)


def _is_up_projection(args) -> bool:
    """True for a 2Dx3D grouped_mm whose output is narrower than its input (gate or up)."""
    if len(args) < 2 or not all(isinstance(a, torch.Tensor) for a in args[:2]):
        return False
    a, b = args[0], args[1]
    return a.dim() == 2 and b.dim() == 3 and b.shape[-1] < a.shape[-1]


def _layer_index(base_fqn: str | None) -> int | None:
    tail = (base_fqn or "").rsplit(".", 1)[-1]
    return int(tail) if tail.isdigit() else None


class GroupedMmSelectiveAC(SelectiveAC):
    """``SelectiveAC`` that also saves the expert gate and up ``grouped_mm`` outputs.

    The default save list has no ``aten._grouped_mm``, so ``SelectiveAC`` recomputes every
    expert matmul of an MoE block in the backward. This policy saves the up-projection
    outputs (``[rows, F]``) and still recomputes the down projection (``[rows, D]``). The
    gate is the first up-projection call of a block and the up is the second; a fused
    gate/up projection is one call and counts as the gate, so ``save_grouped_mm="up"``
    saves nothing for fused experts and logs a warning. All other ops follow the
    ``SelectiveAC`` policy, which this class repeats with the extra rule.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(SelectiveAC.Config):
        save_grouped_mm: Literal["gate_up", "gate", "up"] = "gate_up"
        """Which up-projection outputs to save: both, only the first call, or only the second."""

        grouped_mm_layer_freq: int = 1
        """Save them only in the blocks whose layer index is a multiple of this value."""

    def _wrap_block(
        self, module: nn.Module, *, base_fqn: str | None = None
    ) -> nn.Module:
        config = cast("GroupedMmSelectiveAC.Config", self.config)
        if config.grouped_mm_layer_freq < 1:
            raise ValueError(
                f"grouped_mm_layer_freq must be >= 1, got {config.grouped_mm_layer_freq}"
            )
        index = _layer_index(base_fqn)
        if index is not None and index % config.grouped_mm_layer_freq != 0:
            return super()._wrap_block(module, base_fqn=base_fqn)
        if config.matmul_recompute_freq < 0:
            raise ValueError(
                f"matmul_recompute_freq must be >= 0, got {config.matmul_recompute_freq}"
            )
        save_ops = self.get_save_ops()
        mm_recompute_shapes = set()
        for module_fqn, submod in module.named_modules():
            fqn = f"{base_fqn}.{module_fqn}" if base_fqn else module_fqn
            if not any(f in fqn for f in config.force_recompute_mm_shapes_by_fqns):
                continue
            if not isinstance(submod, nn.Linear):
                raise ValueError(
                    "force_recompute_mm_shapes_by_fqns expected to match a nn.Linear, "
                    f"but got: {submod}"
                )
            out_f, in_f = submod.weight.shape
            mm_recompute_shapes.add((in_f, out_f))
        # Plain values only: torch.compile precompile pickles what the closure reaches.
        mm_recompute_freq = config.matmul_recompute_freq
        save_mode = config.save_grouped_mm
        save_calls = {"gate_up": (1, 2), "gate": (1,), "up": (2,)}[
            config.save_grouped_mm
        ]
        first_save_call = min(save_calls)

        def _get_custom_policy():
            meta = {
                "forward_mm": 0,
                "recompute_mm": 0,
                "forward_gmm": 0,
                "recompute_gmm": 0,
            }

            def policy(ctx, func, *args, **kwargs) -> CheckpointPolicy:
                if (
                    func == torch.ops.aten._to_copy.default
                    and "cuda" in str(args[0].device)
                    and str(kwargs.get("device")) == "cpu"
                ):
                    return CheckpointPolicy.MUST_SAVE
                mode = "recompute" if ctx.is_recompute else "forward"
                if func == _GROUPED_MM:
                    if _is_up_projection(args):
                        meta[f"{mode}_gmm"] += 1
                        if meta[f"{mode}_gmm"] in save_calls:
                            return CheckpointPolicy.MUST_SAVE
                    elif mode == "forward" and meta["forward_gmm"] < first_save_call:
                        warn_once(
                            logger,
                            "GroupedMmSelectiveAC: a block made "
                            f"{meta['forward_gmm']} up-projection grouped_mm call(s) "
                            f"before its down projection, so save_grouped_mm="
                            f"{save_mode!r} saves nothing there (fused gate/up experts "
                            "make one call)",
                        )
                    return CheckpointPolicy.PREFER_RECOMPUTE
                if func in _MM_OPS:
                    weight_shape = args[1].shape
                    if func == torch.ops.aten.linear.default:
                        weight_shape = torch.Size((weight_shape[1], weight_shape[0]))
                    if weight_shape in mm_recompute_shapes:
                        return CheckpointPolicy.PREFER_RECOMPUTE
                    meta[f"{mode}_mm"] += 1
                if func in save_ops:
                    if (
                        func in _MM_OPS
                        and mm_recompute_freq != 0
                        and meta[f"{mode}_mm"] % mm_recompute_freq == 0
                    ):
                        return CheckpointPolicy.PREFER_RECOMPUTE
                    return CheckpointPolicy.MUST_SAVE
                return CheckpointPolicy.PREFER_RECOMPUTE

            return policy

        return ptd_checkpoint_wrapper(
            module,
            context_fn=lambda: create_selective_checkpoint_contexts(
                _get_custom_policy()
            ),
            preserve_rng_state=config.preserve_rng_state,
            determinism_check=config.determinism_check,
            early_stop=False,
            debug=config.debug,
        )
