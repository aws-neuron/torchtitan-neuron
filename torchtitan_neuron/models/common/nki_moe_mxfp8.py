# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""``MXFP8BWMMGroupedExperts``: neuron_ep experts on nkilib's MXFP8 dense MoE kernels.

The kernel ops, their configs and the kernel tunings are in ``nki_mxfp8_utils``.

Shape suffixes: ``R`` received rows, ``D`` hidden, ``F`` expert intermediate, ``E``
experts.
"""

import functools
from dataclasses import dataclass
from typing import Literal

import torch
from torch.distributed.tensor import DTensor

from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.token_dispatcher import (
    NeuronEPDispatchMetadata,
    NeuronEPTokenDispatcher,
)

from torchtitan_neuron.models.common.nki_mxfp8_utils import (
    check_kernel_config,
    mxfp8_moe_fwd,
    tuned_blocking,
)

# The kernels run only on LNC2, sharding whole blocks across the two cores.
KERNEL_LNC = 2

# Dense blocks after neuron_ep dispatch: a whole number of 128-row tile pairs, so a
# block halves across the cores.
DENSE_BLOCK_GRANULE = 2 * 128


def _tiles_with_blocks(rows: int, block_size: int) -> bool:
    """Whether ``rows`` is whole blocks of ``block_size``, at least one per core."""
    return rows % block_size == 0 and rows // block_size >= KERNEL_LNC


def _dense_block_size(rows: int) -> int:
    """Largest kernel block that tiles ``rows`` exactly with a block per core."""
    for block_size in (4096, 2048, 1024, 512, 256, 128):
        if _tiles_with_blocks(rows, block_size):
            return block_size
    raise ValueError(
        f"MXFP8 dense MoE needs a multiple of 128 rows, a block per core; got {rows}."
    )


def _num_balanced_rows(num_routed_rows: int, ep_size: int, num_experts: int) -> int:
    """An expert's rows under balanced routing: each EP rank's routed rows, times the
    EP degree, over the experts."""
    return num_routed_rows * ep_size // num_experts


def _balanced_block_size(num_balanced_rows: int) -> int:
    """Half a balanced expert's rows, rounded up to whole tile pairs."""
    half_rows = -(-num_balanced_rows // (2 * DENSE_BLOCK_GRANULE)) * DENSE_BLOCK_GRANULE
    return max(half_rows, DENSE_BLOCK_GRANULE)


def _receive_block_size(
    local_token_count: int,
    ep_size: int,
    *,
    top_k: int,
    num_experts: int,
    block_size: int | None = None,
) -> int:
    """The block size after neuron_ep dispatch of ``local_token_count`` tokens: the
    tuned ``block_size`` when set, else half a balanced expert's rows."""
    if block_size is not None:
        return block_size
    num_routed_rows = local_token_count * top_k
    return _balanced_block_size(
        _num_balanced_rows(num_routed_rows, ep_size, num_experts)
    )


class MXFP8BWMMGroupedExperts(GroupedExperts):
    """``GroupedExperts`` on nkilib's MXFP8 dense MoE kernels, after neuron_ep dispatch.

    One local expert's rows are a plain leading block. After neuron_ep dispatch, a
    block holds half the rows a balanced load gives the expert: the static prefix
    holds a balanced load, and the kernels' dynamic block loop runs only the blocks
    holding the rest. A tuning's forward ``block_size`` / ``num_static_block`` replace
    those choices in both directions. Several local experts' rows, packed back to back
    by neuron_ep as ``[e0 | e1 | ... | padding]``, run in one multi-expert kernel that
    reads each expert's rows in place; they need neuron_ep's per-expert counts.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedExperts.Config):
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
            tuning=config.tuning,
        )
        self.quant_scheme = config.quant_scheme
        self.save_gate_up_proj_act = config.save_gate_up_proj_act
        self.tuning = config.tuning
        # The tuning's blocking, None where TorchTitan Neuron picks it from the load.
        self.block_size, self.num_static_block = tuned_blocking(
            config.tuning, config.quant_scheme
        )
        if isinstance(self.token_dispatcher, NeuronEPTokenDispatcher):
            # The block size follows the load, so the receive buffer must be whole
            # blocks of it. A function set here, not a value set in forward:
            # compiled checkpoint regions reject that mutation.
            self.token_dispatcher.capacity_multiple = functools.partial(
                _receive_block_size,
                top_k=self.token_dispatcher.top_k,
                num_experts=self.num_experts,
                block_size=self.block_size,
            )

    def _experts_forward_with_metadata(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        metadata: object,
    ) -> torch.Tensor:
        # Packed neuron_ep reports the receive capacity as the expert count. The
        # live receive count lets the kernels skip the padded tail of the buffer.
        num_valid_tokens = num_balanced_rows = None
        if isinstance(metadata, NeuronEPDispatchMetadata):
            num_valid_tokens = metadata.recv_counts_1E.sum(dim=1, dtype=torch.int32)
            num_balanced_rows = _num_balanced_rows(
                metadata.topk_scores_experts_sorted_N.numel(),
                metadata.send_counts_Ee.shape[0],
                self.num_experts,
            )
        return self._experts_forward(
            x_RD, num_tokens_per_expert_E, num_valid_tokens, num_balanced_rows
        )

    def _blocking(
        self, rows: int, num_balanced_rows: int | None
    ) -> tuple[int, int | None]:
        """``(block_size, num_static_block)`` for ``rows`` received rows: the tuning's
        where it sets them, else from the load. After neuron_ep dispatch
        (``num_balanced_rows``), a block holds half a balanced expert's rows and the
        static prefix a balanced load. Without it, the largest block that tiles
        ``rows`` runs every block statically (``None``). A tuned block size that
        doesn't tile ``rows`` raises: the run would not be the one tuned."""
        if num_balanced_rows is None:
            block_size = self.block_size or _dense_block_size(rows)
            num_static_block = None
        else:
            block_size = self.block_size or _balanced_block_size(num_balanced_rows)
            num_static_block = self.num_static_block or -(
                -num_balanced_rows // block_size
            )
        # The dispatcher sizes the receive buffer with _receive_block_size.
        if not _tiles_with_blocks(rows, block_size):
            raise ValueError(
                f"MXFP8 dense MoE needs whole {block_size}-row blocks, a block per "
                f"core; got {rows} rows."
            )
        return block_size, num_static_block

    def _experts_forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        num_valid_tokens: torch.Tensor | None = None,
        num_balanced_rows: int | None = None,
    ) -> torch.Tensor:
        """``num_valid_tokens`` counts the received rows and ``num_balanced_rows`` an
        expert's rows under balanced routing; pass both or neither."""
        # EP holds the experts as DTensors; the kernels take this rank's shard.
        w1_EFD, w2_EDF, w3_EFD = (
            (w.to_local() if isinstance(w, DTensor) else w).bfloat16()
            for w in (self.w1_EFD, self.w2_EDF, self.w3_EFD)
        )
        if w1_EFD.shape[0] > 1:
            if num_balanced_rows is None:
                # Without the counts each expert would run a window covering the most
                # rows it can own: under local dispatch, all experts, that is several
                # times the real rows, and one kernel body per expert.
                raise NotImplementedError(
                    "MXFP8BWMMGroupedExperts runs several local experts per rank only "
                    "after neuron_ep dispatch, which counts each expert's received "
                    f"rows; got {w1_EFD.shape[0]} local experts without it."
                )
            return self._multi_expert_forward(
                x_RD,
                num_tokens_per_expert_E,
                torch.stack((w1_EFD, w3_EFD), dim=2),
                w2_EDF,
                num_valid_tokens,
                num_balanced_rows,
            )
        rows = x_RD.shape[0]
        block_size, num_static_block = self._blocking(rows, num_balanced_rows)
        output_RD, _ = mxfp8_moe_fwd(
            x_RD.bfloat16(),
            # Router scores are applied at combine, and padding rows are zero, so
            # unit affinities add nothing to the weight gradients.
            torch.ones((rows, 1), dtype=torch.bfloat16, device=x_RD.device),
            torch.stack((w1_EFD, w3_EFD), dim=2),
            w2_EDF,
            # Dense mode reads no block tables.
            torch.zeros((1,), dtype=torch.int32, device=x_RD.device),
            torch.zeros((1, 1), dtype=torch.int32, device=x_RD.device),
            block_size=block_size,
            quant_scheme=self.quant_scheme,
            save_gate_up_proj_act=self.save_gate_up_proj_act,
            routed=False,
            num_valid_tokens=num_valid_tokens,
            num_static_block=num_static_block,
            tuning=self.tuning,
        )
        return output_RD.type_as(x_RD)

    def _multi_expert_forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        gate_up_EFGD: torch.Tensor,
        down_EDF: torch.Tensor,
        num_valid_tokens: torch.Tensor,
        num_balanced_rows: int,
    ) -> torch.Tensor:
        """Run every local expert in one kernel, each reading its rows in place.

        neuron_ep packs the experts' rows back to back and counts the unused capacity
        in the last expert. From its start row, each expert runs a static prefix
        holding a balanced load, then the kernels' dynamic block loop as far as its own
        rows reach, as one local expert does. Output rows past the received count are
        left undefined.
        """
        rows = x_RD.shape[0]
        counts_E = num_tokens_per_expert_E.to(torch.int32)
        starts_E = torch.cumsum(counts_E, dim=0, dtype=torch.int32) - counts_E
        block_size, num_static_block = self._blocking(rows, num_balanced_rows)
        # The last expert's count carries the unused capacity; its own rows are the
        # received rows the others don't hold.
        others = counts_E[:-1].sum(dtype=torch.int32)
        last = num_valid_tokens.reshape(1).to(torch.int32) - others
        live_E = torch.cat((counts_E[:-1], last))
        offset_ER = (
            torch.arange(rows, device=x_RD.device, dtype=torch.int32)
            - starts_E[:, None]
        )
        owned_ER = (offset_ER >= 0) & (offset_ER < live_E[:, None])
        output_RD, _ = mxfp8_moe_fwd(
            x_RD.bfloat16(),
            # Unit affinities on each expert's rows, as in the one-expert path.
            owned_ER.unsqueeze(-1).bfloat16(),
            gate_up_EFGD,
            down_EDF,
            # Dense mode reads no block tables.
            torch.zeros((1,), dtype=torch.int32, device=x_RD.device),
            torch.zeros((1, 1), dtype=torch.int32, device=x_RD.device),
            block_size=block_size,
            quant_scheme=self.quant_scheme,
            save_gate_up_proj_act=self.save_gate_up_proj_act,
            routed=False,
            num_valid_tokens=live_E,
            num_static_block=num_static_block,
            tuning=self.tuning,
            # One window per expert, from each expert's start row.
            token_offset=starts_E,
        )
        return output_RD.type_as(x_RD)
