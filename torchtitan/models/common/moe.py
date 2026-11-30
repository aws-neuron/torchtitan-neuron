# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Modifications Copyright (c) Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the BSD-3-Clause license.

from dataclasses import dataclass
from typing import cast, Literal, Protocol

import spmd_types as spmd
import torch
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh, spmd_mesh_size
from torchtitan.distributed.utils import get_spmd_backend
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.nn_modules import Linear
from torchtitan.protocols.module import Module

from .token_dispatcher import (
    DeepEPTokenDispatcher,
    LocalTokenDispatcher,
    NeuronEPTokenDispatcher,
)


# Shape suffix legend
# (https://medium.com/@NoamShazeer/shape-suffixes-good-coding-style-f836e72e24fd):
#   B = batch, L = sequence length, D = model dimension,
#   F = hidden (FFN intermediate) dimension, E = num experts,
#   e = num local experts (E / EP, used in token dispatcher for
#       per-local-expert token counts after EP dispatch /_permute),
#   K = top-k, T = num tokens (B*L flattened),
#   N = routed tokens (T*K), R = routed tokens assigned to local experts


class GroupedExperts(Module):
    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hidden_dim: int
        num_experts: int
        token_dispatcher: LocalTokenDispatcher.Config

    def __init__(self, config: Config):
        super().__init__()
        self.num_experts = config.num_experts
        self.w1_EFD = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_dim, config.dim)
        )
        self.w2_EDF = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.hidden_dim)
        )
        self.w3_EFD = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_dim, config.dim)
        )
        self.token_dispatcher = config.token_dispatcher.build()

    def _experts_forward_with_metadata(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        metadata: object,
    ) -> torch.Tensor:
        """Expert computation hook that may consult dispatch metadata (default: ignore it)."""
        return self._experts_forward(x_RD, num_tokens_per_expert_E)

    def _experts_forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        """Raw expert computation without dispatch/combine.

        Shape suffixes here describe logical grouped-mm inputs, not physical
        sharding. Under EP, E may be a local shard of experts; under TP,
        expert weights shard hidden dimensions instead; under SP, R may be a
        local token shard. Keep logical capital suffixes here to avoid encoding
        a specific parallel layout in these local tensor names.
        """
        if isinstance(self.w1_EFD, DTensor):
            # Convert parameters from DTensors to plain Tensors, to work with
            # dynamic-shape inputs in EP which cannot be easily expressed as DTensors.
            w1_EFD = self.w1_EFD.to_local()
            assert isinstance(self.w2_EDF, DTensor)
            w2_EDF = self.w2_EDF.to_local()
            assert isinstance(self.w3_EFD, DTensor)
            w3_EFD = self.w3_EFD.to_local()
        else:
            w1_EFD = self.w1_EFD
            w2_EDF = self.w2_EDF
            w3_EFD = self.w3_EFD

        offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
        if (
            get_spmd_backend() == "spmd_types"
            and spmd.is_type_checking()
            and spmd_mesh_size("ep") == 1
        ):
            for axis in ("dp", "cp"):
                # if no EP, convert to V for grouped_mm, which would otherwise see
                # x:R, w1:V, offsets:P in local SPMD typechecking.
                # spmd.P is not currently allowed to mix with spmd.V.
                # TODO(pianpwk): likely relax this in spmd_types.
                spmd.mutate_type(offsets_E, axis, src=spmd.P, dst=spmd.V)

        h_RF = F.silu(
            torch._grouped_mm(
                x_RD.bfloat16(),
                w1_EFD.bfloat16().transpose(-2, -1),
                offs=offsets_E,
            )
        )
        h_RF = h_RF * torch._grouped_mm(
            x_RD.bfloat16(),
            w3_EFD.bfloat16().transpose(-2, -1),
            offs=offsets_E,
        )
        return torch._grouped_mm(
            h_RF, w2_EDF.bfloat16().transpose(-2, -1), offs=offsets_E
        ).type_as(x_RD)

    def forward(
        self,
        x_BLD: torch.Tensor,
        topk_scores_BLK: torch.Tensor,
        topk_expert_ids_BLK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        num_local_tokens_after_seq_dim_padding: int,
    ) -> torch.Tensor:
        """Dispatch tokens to experts, compute, combine, and scatter_add.

        When parallelized, ``local_map`` (from ``sharding_config``) handles
        DTensor→local conversion on entry and local→DTensor(Partial) wrapping
        on exit. The forward body operates on plain local tensors.
        """
        B, L, D = x_BLD.shape
        K = topk_scores_BLK.size(-1)
        T = B * L
        local_seq_len_after_padding = num_local_tokens_after_seq_dim_padding // B
        x_TD = x_BLD.view(T, D)

        topk_scores_TK = topk_scores_BLK.view(T, K)
        topk_expert_ids_TK = topk_expert_ids_BLK.view(T, K)
        (
            routed_input_RD,
            num_global_tokens_per_local_expert_e,
            metadata,
        ) = self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
        )
        with maybe_set_sparse_mesh():
            routed_output_RD = self._experts_forward_with_metadata(
                routed_input_RD, num_global_tokens_per_local_expert_e, metadata
            )
        out_TD = self.token_dispatcher.combine(
            routed_output_RD,
            metadata,
            x_TD,
            num_local_tokens_after_padding=num_local_tokens_after_seq_dim_padding,
            local_seq_len_after_padding=local_seq_len_after_padding,
        )
        # Un-flatten back to 3-D (B, *, D) so the local_map output sharding
        # won't cause _StridedShard in the downstream view (e.g., CP is used).
        return out_TD.view(B, -1, D)

    def parallelize(self, parallel_dims) -> None:
        """Parallelize expert weights, then wire EP/TP meshes on the dispatcher
        so dispatch/combine see the right meshes at runtime."""
        ep_mesh = parallel_dims.get_optional_mesh("ep")
        if (
            isinstance(self.token_dispatcher, NeuronEPTokenDispatcher)
            and ep_mesh is not None
            and self.num_experts // ep_mesh.size() > 1
            and type(self)._experts_forward is GroupedExperts._experts_forward
        ):
            raise ValueError(
                "neuron_ep with more than one local expert per rank returns "
                "per-expert counts that are not grouped-mm aligned; "
                "use BWMMGroupedExperts."
            )
        super().parallelize(parallel_dims)
        # TODO(@pianpwk): With spmd_types and set_current_spmd_mesh, replace wire_meshes
        # with current_spmd_mesh calls inside AllToAllTokenDispatcher and
        # DeepEPTokenDispatcher.
        self.token_dispatcher.wire_meshes(
            ep_mesh=parallel_dims.get_optional_mesh("ep"),
            tp_mesh=parallel_dims.get_optional_mesh("tp"),
        )


class TokenChoiceTopKRouter(Module):
    """This class implements token-choice routing. In token-choice top-K routing, each token is
        routed to top K experts based on the router scores.

    Optionally supports node-limited (group-limited) routing where experts are divided into groups
    (e.g., by node), and only num_limited_groups groups are considered before selecting top_k experts.
    This reduces cross-node communication in distributed settings.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int
        gate: Linear.Config
        num_expert_groups: int | None = None  # must be a divisor of num_experts
        num_limited_groups: int | None = None
        top_k: int = 1
        score_func: Literal["softmax", "sigmoid"] = "sigmoid"
        route_norm: bool = False
        route_scale: float = 1.0
        _debug_force_load_balance: bool = False

    def __init__(self, config: Config):
        super().__init__()
        self.gate = config.gate.build()
        self.num_experts = config.num_experts
        self.num_expert_groups = config.num_expert_groups
        self.num_limited_groups = config.num_limited_groups
        self.top_k = config.top_k
        self.score_func = config.score_func
        self.route_norm = config.route_norm
        self.route_scale = config.route_scale
        self._debug_force_load_balance = config._debug_force_load_balance

    def _debug_force_load_balance_routing(
        self, scores_BLE: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Balanced round-robin expert assignment.
        Returns (topk_expert_ids_BLK ``(B, L, K)`` LongTensor, topk_scores_BLK ``(B, L, K)`` FloatTensor).

        Under TP/SP the scores are a token-sharded DTensor. The round-robin then runs
        over each rank's local tokens, so every rank sends the same balanced load.
        """
        is_dtensor = isinstance(scores_BLE, DTensor)
        if is_dtensor:
            assert all(
                p.is_replicate() or (p.is_shard() and p.dim != scores_BLE.ndim - 1)
                for p in scores_BLE.placements
            ), f"expected replicated or token-sharded scores, got {scores_BLE.placements}"
        # Only the local shape is read; no gradient flows through to_local here.
        local_BLE = scores_BLE.to_local() if is_dtensor else scores_BLE
        bs, slen, _ = local_BLE.shape
        # Round-robin indices with exact balance
        topk_expert_ids_BLK = (
            torch.arange(
                bs * slen * self.top_k, device=local_BLE.device, dtype=torch.int64
            ).reshape(bs, slen, self.top_k)
            % self.num_experts
        )
        if is_dtensor:
            # gather rejects a plain index on DTensor scores; shard the ids like the
            # scores so each rank gathers its own tokens. The global shape is passed
            # explicitly so uneven sequence shards keep matching the scores.
            global_slen = scores_BLE.shape[1]
            topk_expert_ids_BLK = DTensor.from_local(
                topk_expert_ids_BLK,
                scores_BLE.device_mesh,
                scores_BLE.placements,
                shape=torch.Size((scores_BLE.shape[0], global_slen, self.top_k)),
                stride=(global_slen * self.top_k, self.top_k, 1),
            )
        topk_scores_BLK = scores_BLE.gather(dim=-1, index=topk_expert_ids_BLK)
        return topk_expert_ids_BLK, topk_scores_BLK

    def _get_node_limited_routing_scores(
        self,
        scores_for_choice_BLE: torch.Tensor,
    ) -> torch.Tensor:
        """Select num_limited_groups groups based on group scores,
        and set expert scores in non-selected groups as -inf.

        Args:
            scores_for_choice_BLE: Router scores with expert_bias (if any), shape ``(B, L, E)``.

        Returns:
            scores_for_choice_BLE: shape ``(B, L, E)``.
        """
        if self.num_limited_groups is None:
            raise ValueError(
                "num_limited_groups must be set when num_expert_groups is set"
            )
        assert self.num_expert_groups is not None
        if self.num_experts % self.num_expert_groups != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by num_expert_groups ({self.num_expert_groups})"
            )
        experts_per_group = self.num_experts // self.num_expert_groups
        if experts_per_group < 2:
            raise ValueError(f"experts_per_group ({experts_per_group}) must be >= 2")
        scores_grouped = scores_for_choice_BLE.unflatten(
            -1, (self.num_expert_groups, experts_per_group)
        )
        top2_scores_in_group, _ = scores_grouped.topk(2, dim=-1)
        group_scores = top2_scores_in_group.sum(dim=-1)
        _, group_idx = torch.topk(
            group_scores, k=self.num_limited_groups, dim=-1, sorted=False
        )
        group_mask = torch.ones_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(-1, group_idx, False)  # False = selected groups (keep)
        # Mask out experts from non-selected groups
        scores_for_choice_BLE = scores_grouped.masked_fill(
            group_mask.unsqueeze(-1), float("-inf")
        ).flatten(-2)

        return scores_for_choice_BLE

    def forward(
        self, x_BLD: torch.Tensor, expert_bias_E: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x_BLD: Input ``(B, L, D)``.
            expert_bias_E: Optional load-balancing bias ``(E,)``.

        Returns:
            topk_scores_BLK: Routing scores ``(B, L, K)``.
            topk_expert_ids_BLK: Expert indices ``(B, L, K)``.
            scores_BLE: Full routing scores ``(B, L, E)``.
        """
        # Compute gate in float32 to help stability of expert load balancing.
        with torch.autocast(device_type=x_BLD.device.type, dtype=torch.float32):
            scores_BLE = self.gate(x_BLD)

        # By default, sigmoid or softmax is performed in float32 to avoid loss explosion.
        # scores_BLE is already float32 from the autocast above.
        if self.score_func == "sigmoid":
            scores_BLE = torch.sigmoid(scores_BLE)
        elif self.score_func == "softmax":
            scores_BLE = F.softmax(scores_BLE, dim=-1)
        else:
            raise NotImplementedError(f"Unknown score function {self.score_func}")

        scores_for_choice_BLE = (
            scores_BLE if expert_bias_E is None else scores_BLE + expert_bias_E
        )
        # Apply node-limited routing if configured
        if self.num_expert_groups is not None:
            scores_for_choice_BLE = self._get_node_limited_routing_scores(
                scores_for_choice_BLE
            )
        _, topk_expert_ids_BLK = torch.topk(
            scores_for_choice_BLE, k=self.top_k, dim=-1, sorted=False
        )

        # NOTE: The expert_bias is only used for routing. The gating value
        #       topk_scores_BLK is still derived from the original scores.
        topk_scores_BLK = scores_BLE.gather(dim=-1, index=topk_expert_ids_BLK)

        # debug override: balanced round-robin routing
        if self._debug_force_load_balance:
            (
                topk_expert_ids_BLK,
                topk_scores_BLK,
            ) = self._debug_force_load_balance_routing(scores_BLE)

        if self.route_norm:
            denominator = topk_scores_BLK.sum(dim=-1, keepdim=True) + 1e-20
            topk_scores_BLK = topk_scores_BLK / denominator
        topk_scores_BLK = topk_scores_BLK * self.route_scale

        return (
            topk_scores_BLK,
            topk_expert_ids_BLK,
            scores_BLE,
        )


class MoE(Module):
    """Mixture of Experts layer.

    The forward pass proceeds as:
    1. Router computes expert assignments (stays on DTensor)
    2. GroupedExperts.forward() converts DTensor to local, then handles:
       a. dispatch (TokenDispatcher) — reorder tokens by expert assignment.
          With EP, also performs all-to-all communication to send tokens
          to expert-owning ranks.
       b. expert computation (local tensors)
       c. combine (TokenDispatcher) — reverse the dispatch reordering.
          - LocalTokenDispatcher (no EP): scatter_add only.
          - AllToAll: all-to-all communication, then scatter_add.
          - DeepEP: async combine_tokens (sync deferred to step 4 when
            sp_size == 1; forced inside combine when sp_size > 1).
          - HybridEP: synchronous combine_tokens.
    3. Shared experts run on DTensor. Overlaps with DeepEP async combine
       when sp_size == 1; no overlap otherwise.
    4. Routed and shared expert outputs are summed.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_experts: int = 8
        experts: GroupedExperts.Config
        router: TokenChoiceTopKRouter.Config
        load_balance_coeff: float | None = 1e-3
        # "expert_bias": aux-loss-free bias (default). "global_aux_loss": Qwen3's global-batch
        # load-balancing loss with coefficient load_balance_coeff (see attach_global_batch_lbl).
        load_balancing: Literal["expert_bias", "global_aux_loss"] = "expert_bias"
        shared_experts: FeedForward.Config | None = None
        # TODO(pianpwk): Remove this once MoE combine can derive the local
        # sequence shape directly from the input layout.
        seq_dim_tp_sharded: bool = False

    def __init__(self, config: Config):
        super().__init__()

        num_experts = config.num_experts
        self.seq_dim_tp_sharded = config.seq_dim_tp_sharded
        self.experts = config.experts.build()
        self.router = config.router.build()
        self.shared_experts = (
            config.shared_experts.build() if config.shared_experts is not None else None
        )

        # define fields for auxiliary-loss-free load balancing (https://arxiv.org/abs/2408.15664)
        # NOTE: tokens_per_expert_E is accumulated in the model forward pass.
        #       expert_bias_E is updated outside the model in an optimizer step pre hook
        #       to work with gradient accumulation.
        self.load_balance_coeff = config.load_balance_coeff
        self.load_balancing = config.load_balancing
        if self.load_balancing not in ("expert_bias", "global_aux_loss"):
            raise ValueError(f"unknown load_balancing {self.load_balancing!r}")
        # Set by the trainer for the global-batch loss (see attach_global_batch_lbl).
        self.lbl_batch_mesh: DeviceMesh | None = None
        self.lbl_num_microbatches: int = 1
        if self.load_balance_coeff is not None:
            assert self.load_balance_coeff > 0.0
        if self.load_balance_coeff is not None and self.load_balancing == "expert_bias":
            self.register_buffer(
                "expert_bias_E",
                torch.zeros(num_experts, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.expert_bias_E = None
        # tokens_per_expert_E will be used to track expert usage and to update the expert bias for load balancing
        self.register_buffer(
            "tokens_per_expert_E",
            torch.zeros(num_experts, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x_BLD: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_BLD: Input ``(B, L, D)``.

        Returns:
            Output ``(B, L, D)``.

        Under TP, the MoE wrapper's ``sharding_config`` (set by
        ``set_moe_sharding_config``) handles input/output redistribution:
        input is redistributed from sp_layout to desired_input_layouts;
        output (Partial) is redistributed to sp_layout. MoE.forward()
        operates on DTensors — the DTensor→local conversion happens at
        the GroupedExperts boundary.
        """
        # ---------------------------------------------------------------------
        # TODO: Temporary workaround for #3622. Remove it once short-sequence
        # routing counts can remain Partial.
        # Real padding when seq_len < sp_size: EP routes over sequence-parallel
        # token shards. A sequence shorter than ``sp_size`` cannot shard across
        # all SP ranks, so physically pad to ``sp_size`` and trim before returning.
        # Virtual padding then pads each batch's sequence length up to a multiple
        # of ``sp_size`` without materializing padded tokens.
        B, L, D = x_BLD.shape
        sp_size = getattr(self.experts.token_dispatcher, "sp_size", 1)
        if not isinstance(x_BLD, DTensor) and self.seq_dim_tp_sharded:
            # Local dense activation with SP enabled guarantees even CP*TP
            # sequence sharding, so L is already the local TP sequence length
            # to use for combine indexing.
            seq_pad = 0
            seq_dim_pad_tokens = 0
            num_local_tokens_after_seq_dim_padding = B * L
        else:
            # This covers default/full_dtensor, plus spmd_types inference
            # where CP/SP are off and local sequence length equals global
            # sequence length. Compute the local TP stride from the unsplit
            # MoE-region sequence length.
            seq_pad = sp_size - L if L < sp_size else 0
            if seq_pad:
                x_BLD = F.pad(x_BLD, (0, 0, 0, seq_pad))
                L = L + seq_pad
            seq_dim_pad_tokens = (-L) % sp_size
            local_batch_size = (
                x_BLD._local_tensor.shape[0] if isinstance(x_BLD, DTensor) else B
            )
            num_local_tokens_after_seq_dim_padding = (
                local_batch_size * (L + seq_dim_pad_tokens) // sp_size
            )
        # ---------------------------------------------------------------------

        # topk_scores_BLK and topk_expert_ids_BLK shape (B, L, K)
        # scores_BLE shape (B, L, E)
        (
            topk_scores_BLK,
            topk_expert_ids_BLK,
            scores_BLE,
        ) = self.router(x_BLD, self.expert_bias_E)

        # Build a one-hot routing map (B, L, E) marking the experts each token
        # is routed to. Under TP/SP the router outputs are DTensors sharded on
        # the token dim; scatter_ writes along the (replicated) expert dim, so
        # DTensor runs it as a local op with no redistribution.
        routing_map_BLE = torch.zeros_like(scores_BLE, dtype=torch.bool).scatter_(
            -1,
            topk_expert_ids_BLK,
            True,
        )
        num_local_tokens_per_expert_E = routing_map_BLE.sum(dim=(0, 1))

        # tokens_per_expert_E will be used to update the expert bias for load balancing,
        # and also to count the expert usage.
        # TODO: Activation Checkpointing has the side effect of double counting tokens_per_expert_E --
        #       first in the forward pass, and then in the backward pass. However, this has no
        #       effect on the expert bias update thanks to the torch.sign() operator.
        with torch.no_grad():
            self.tokens_per_expert_E.add_(num_local_tokens_per_expert_E)
        lbl = (
            self.load_balancing == "global_aux_loss"
            and self.load_balance_coeff is not None
            and torch.is_grad_enabled()
        )

        out_BLD = self.experts(
            x_BLD,
            topk_scores_BLK,
            topk_expert_ids_BLK,
            num_local_tokens_per_expert_E,
            num_local_tokens_after_seq_dim_padding=(
                num_local_tokens_after_seq_dim_padding
            ),
        )

        # shared_experts runs in parallel with deepep combine communication.
        shared_out_BLD = (
            self.shared_experts(x_BLD) if self.shared_experts is not None else None
        )

        if (
            isinstance(self.experts.token_dispatcher, DeepEPTokenDispatcher)
            and self.experts.token_dispatcher.sp_size == 1
        ):
            # Sync the combine operation before using routed_output.
            # This inserts a CUDA stream wait, ensuring combine is complete before
            # the subsequent addition or view operations read routed output.
            from torchtitan.distributed.deepep.deepep import sync_combine

            sync_combine()

        if seq_dim_pad_tokens:
            # Combine constructs a sequence-dim padded SP view for each batch
            # row. The input was not physically padded, so trim that logical
            # sequence tail before adding the shared expert output.
            out_BLD = out_BLD[:, :L, :]

        if shared_out_BLD is not None:
            out_BLD = out_BLD + shared_out_BLD

        # ---------------------------------------------------------------------
        # TODO: Temporary workaround for #3622. Paired with the short-sequence
        # padding above; remove it once short-sequence routing counts can remain
        # Partial.
        if seq_pad:
            # Drop the tokens padded on for SP sharding, restoring (B, L, D).
            out_BLD = out_BLD[:, : L - seq_pad, :]
        # ---------------------------------------------------------------------
        if lbl:
            out_BLD = attach_global_batch_lbl(
                out_BLD,
                num_local_tokens_per_expert_E,
                scores_BLE.sum(dim=(0, 1)),
                self,
                top_k=self.router.top_k,
            )
        return out_BLD

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # After ``to_empty()``, the existing buffer records the target device.
            # Reinitialize MoE counters there when no explicit buffer device is passed.
            buffer_device = self.tokens_per_expert_E.device

        with torch.device(buffer_device):
            self.tokens_per_expert_E = torch.zeros(
                self.experts.num_experts, dtype=torch.float32
            )
            if self.expert_bias_E is not None:
                self.expert_bias_E = torch.zeros(
                    self.experts.num_experts, dtype=torch.float32
                )


class _AttachAuxLoss(torch.autograd.Function):
    """Identity on ``x``; backward seeds ``aux`` with 1 inside the caller's own backward."""

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, x, aux):
        ctx.save_for_backward(aux)
        return x

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_x):
        (aux,) = ctx.saved_tensors
        return grad_x, torch.ones_like(aux)


def uses_global_batch_lbl(model: nn.Module) -> bool:
    return any(
        getattr(m, "load_balancing", None) == "global_aux_loss"
        and m.load_balance_coeff is not None
        for m in model.modules()
    )


class _GlobalBatchLBLModule(Protocol):
    """The state ``attach_global_batch_lbl`` reads from an MoE layer (MoE or a backend MoE)."""

    load_balance_coeff: float | None
    lbl_batch_mesh: DeviceMesh | None
    lbl_num_microbatches: int


def configure_global_batch_lbl(
    model_parts: list[nn.Module],
    *,
    batch_mesh: DeviceMesh | None,
    num_forwards: int,
) -> None:
    """Give each global-batch-LBL MoE its token-count group and the step's forward count."""
    for part in model_parts:
        for m in part.modules():
            if getattr(m, "load_balancing", None) == "global_aux_loss":
                lbl_module = cast(_GlobalBatchLBLModule, m)
                lbl_module.lbl_batch_mesh = batch_mesh
                lbl_module.lbl_num_microbatches = num_forwards


def attach_global_batch_lbl(
    x: torch.Tensor,
    counts_E: torch.Tensor,
    prob_mass_E: torch.Tensor,
    moe: _GlobalBatchLBLModule,
    *,
    top_k: int,
) -> torch.Tensor:
    """Attach Qwen3's global-batch load-balancing loss (arXiv 2501.11873) to ``x``.

    ``coeff * E * sum_i f_i * P_i``: ``f_i`` from token counts summed over every rank holding
    distinct tokens (``moe.lbl_batch_mesh``), ``P_i`` this rank's probability mass over the step's
    global token count, so ranks sum to the global-batch loss and micro-batches share the step's
    normalization like the main loss.
    The token count is every routed token, as in Megatron's aux loss (with masked labels it exceeds
    the main loss's valid-token count). It is attached rather than added to the main loss so its gradient flows inside this layer's
    backward: a loss-level term reaches every layer at once and, under activation checkpointing,
    recomputes every block at once (2x peak memory). Each micro-batch uses its own global counts
    (Megatron's running mean is a follow-up).
    """
    counts_E, prob_mass_E = (
        t.full_tensor() if isinstance(t, DTensor) else t
        for t in (counts_E.detach().float(), prob_mass_E)
    )
    if moe.lbl_batch_mesh is not None:
        counts_E = funcol.all_reduce(counts_E, "sum", moe.lbl_batch_mesh)
    global_tokens = counts_E.sum() / top_k * moe.lbl_num_microbatches
    assert moe.load_balance_coeff is not None
    aux = (
        moe.load_balance_coeff
        * counts_E.numel()
        * (counts_E / counts_E.sum() * prob_mass_E).sum()
        / global_tokens
    )
    return _AttachAuxLoss.apply(x, aux)
