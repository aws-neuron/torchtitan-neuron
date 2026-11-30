# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""CPU tests for TokenSwitchDispatcher with a loopback stand-in for TokenSwitchNeuron.

TokenSwitchNeuron's kernels run on Trainium only; its own tests cover the transport.
These cover the dispatcher: what it sends, the expert counts it reports, and that
combine applies the scores so both the tokens and the router get gradients.
"""

import sys
import types
import unittest
import unittest.mock

import torch

from torchtitan.distributed.neuron_ep import gmm_align
from torchtitan.models.common.config_utils import make_token_dispatcher_config
from torchtitan.models.common.token_dispatcher import TokenSwitchDispatcher

EP, NLE, TOP_K, T, D = 8, 2, 2, 6, 16


class _LoopbackTokenSwitch:
    """Every row comes back to this rank, received local-expert-major.

    Matches the TokenSwitchNeuron contract the dispatcher relies on: unused receive
    rows are zero with local id -1, and combine returns rows unweighted.
    """

    def create_routing(self, topk_idx, per_expert_token_counts=None):
        assert per_expert_token_counts is None
        return types.SimpleNamespace(topk_idx=topk_idx)

    def dispatch(self, routing, tokens, topk_weights, max_recv_tokens):
        self.sent = (routing.topk_idx, topk_weights, max_recv_tokens)
        local = routing.topk_idx[:, 0] % NLE
        routing.order = torch.argsort(local, stable=True)
        pad = max_recv_tokens - local.numel()
        received = torch.cat(
            (tokens[routing.order], tokens.new_zeros(pad, tokens.shape[1]))
        )
        ids = torch.cat((local[routing.order], local.new_full((pad,), -1)))
        return received, topk_weights.new_zeros(max_recv_tokens, 1), ids.view(-1, 1)

    def combine(self, routing, expert_tokens):
        n = routing.order.numel()
        out = expert_tokens.new_zeros(n, expert_tokens.shape[1])
        return out.index_copy(0, routing.order, expert_tokens[:n])


def _ep_mesh():
    mesh = unittest.mock.MagicMock()
    mesh.size.return_value = EP
    return mesh


def _wired_dispatcher(switch_cls):
    config = make_token_dispatcher_config(
        num_experts=EP * NLE,
        top_k=TOP_K,
        comm_backend="token_switch_neuron",
        hidden_dim=D,
    )
    config.capacity_per_expert = T
    dispatcher = TokenSwitchDispatcher(config)
    neuron_switch = types.ModuleType("torch_neuronx.distributed.token_switch")
    neuron_switch.TokenSwitchNeuron = switch_cls
    # Import torch_neuronx, if installed, before patch.dict snapshots sys.modules,
    # so the patch does not unload it on exit.
    gmm_align()
    with (
        unittest.mock.patch(
            "torchtitan.models.common.token_dispatcher.build_ep_replica_group_ranks",
            return_value=[list(range(EP))],
        ),
        unittest.mock.patch.dict(
            sys.modules, {"torch_neuronx.distributed.token_switch": neuron_switch}
        ),
    ):
        dispatcher.wire_meshes(ep_mesh=_ep_mesh(), tp_mesh=None)
    return dispatcher


class TestTokenSwitchDispatcher(unittest.TestCase):
    def test_wire_meshes_sizes_switch_for_dispatch_capacity(self):
        switch_cls = unittest.mock.MagicMock()
        dispatcher = _wired_dispatcher(switch_cls)
        kwargs = switch_cls.call_args.kwargs
        # Dispatch passes _packed_capacity(T, ...), which the switch must expect exactly.
        self.assertEqual(
            kwargs["max_recv_tokens_per_rank"], dispatcher._packed_capacity(T, EP, NLE)
        )
        self.assertEqual(kwargs["max_dispatch_tokens_per_rank"], T * TOP_K)
        self.assertEqual(kwargs["max_token_bytes"], D * 4)

    def test_wire_meshes_requires_capacity(self):
        dispatcher = TokenSwitchDispatcher(
            TokenSwitchDispatcher.Config(
                num_experts=EP * NLE, top_k=TOP_K, hidden_dim=D
            )
        )
        with (
            unittest.mock.patch(
                "torchtitan.models.common.token_dispatcher.build_ep_replica_group_ranks",
                return_value=[list(range(EP))],
            ),
            self.assertRaisesRegex(ValueError, "capacity_per_expert"),
        ):
            dispatcher.wire_meshes(ep_mesh=_ep_mesh(), tp_mesh=None)

    def test_roundtrip_applies_scores_and_trains_router(self):
        torch.manual_seed(0)
        switch = _LoopbackTokenSwitch()
        dispatcher = _wired_dispatcher(lambda *args, **kwargs: switch)
        x_TD = torch.randn(T, D, requires_grad=True)
        scores_TK = torch.rand(T, TOP_K, requires_grad=True)
        ids_TK = torch.stack([torch.randperm(EP * NLE)[:TOP_K] for _ in range(T)])

        routed_RD, counts_e, metadata = dispatcher.dispatch(
            x_TD, scores_TK, ids_TK, torch.bincount(ids_TK.view(-1), minlength=EP * NLE)
        )
        capacity = dispatcher._packed_capacity(T, EP, NLE)
        sent_ids, sent_weights, sent_capacity = switch.sent
        torch.testing.assert_close(sent_ids, ids_TK.reshape(-1, 1))
        torch.testing.assert_close(sent_weights, torch.ones(T * TOP_K, 1))
        self.assertEqual(sent_capacity, capacity)
        self.assertEqual(routed_RD.shape, (capacity, D))
        local_counts = torch.bincount(ids_TK.view(-1) % NLE, minlength=NLE)
        self.assertEqual(int(metadata.num_received_tokens_1), T * TOP_K)
        self.assertEqual(int(counts_e[0]), int(local_counts[0]))
        self.assertEqual(int(counts_e.sum()), capacity)

        # Identity experts: the output is the score-weighted sum of each token's copies.
        out_TD = dispatcher.combine(
            routed_RD,
            metadata,
            x_TD,
            num_local_tokens_after_padding=T,
            local_seq_len_after_padding=T,
        )
        grad_TD = torch.randn(T, D)
        out_TD.backward(grad_TD)
        torch.testing.assert_close(out_TD, x_TD * scores_TK.sum(1, keepdim=True))
        torch.testing.assert_close(
            x_TD.grad, grad_TD * scores_TK.sum(1, keepdim=True).detach()
        )
        torch.testing.assert_close(
            scores_TK.grad,
            (x_TD * grad_TD).sum(1, keepdim=True).detach().expand(-1, TOP_K),
        )


if __name__ == "__main__":
    unittest.main()
