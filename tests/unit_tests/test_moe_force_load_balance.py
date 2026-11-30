# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Forced load-balance routing (--debug.moe_force_load_balance) on DTensor scores, on CPU."""

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.models.common.config_utils import make_router_config

TP, B, L_LOCAL, E, K = 4, 2, 8, 8, 2


@pytest.fixture(scope="module")
def tp_mesh():
    """A 1D TP mesh over a fake process group: real DTensors, no real collectives."""
    if dist.is_initialized():
        pytest.skip("needs its own fake process group")
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=TP)
    try:
        yield init_device_mesh("cpu", (TP,), mesh_dim_names=("tp",))
    finally:
        dist.destroy_process_group()


def _router():
    return make_router_config(
        dim=16, num_experts=E, top_k=K, gate_param_init={"weight": lambda x: x}
    ).build()


def _round_robin(num_tokens):
    return (torch.arange(B * num_tokens * K) % E).reshape(B, num_tokens, K)


def test_plain_scores_keep_the_round_robin():
    scores_BLE = torch.rand(B, L_LOCAL, E)
    ids_BLK, topk_scores_BLK = _router()._debug_force_load_balance_routing(scores_BLE)
    assert torch.equal(ids_BLK, _round_robin(L_LOCAL))
    assert torch.equal(topk_scores_BLK, scores_BLE.gather(-1, ids_BLK))


@pytest.mark.parametrize("placement", [Shard(1), Replicate()])
def test_dtensor_scores_route_each_ranks_local_tokens(tp_mesh, placement):
    """KILLS: 'aten.gather.default got mixed torch.Tensor and DTensor' under TP/SP."""
    local_BLE = torch.rand(B, L_LOCAL, E)
    scores_BLE = DTensor.from_local(local_BLE, tp_mesh, [placement])

    ids_BLK, topk_scores_BLK = _router()._debug_force_load_balance_routing(scores_BLE)

    assert isinstance(ids_BLK, DTensor) and isinstance(topk_scores_BLK, DTensor)
    assert (
        tuple(ids_BLK.placements) == tuple(topk_scores_BLK.placements) == (placement,)
    )
    expected_ids = _round_robin(L_LOCAL)
    assert torch.equal(ids_BLK.to_local(), expected_ids)
    assert torch.equal(topk_scores_BLK.to_local(), local_BLE.gather(-1, expected_ids))
    # Every expert gets the same number of slots on this rank.
    assert torch.equal(
        torch.bincount(ids_BLK.to_local().flatten(), minlength=E),
        torch.full((E,), B * L_LOCAL * K // E),
    )


def test_uneven_token_shards_keep_the_scores_global_shape(tp_mesh):
    global_len = TP * L_LOCAL - 2  # rank 0 still holds L_LOCAL tokens
    scores_BLE = DTensor.from_local(
        torch.rand(B, L_LOCAL, E),
        tp_mesh,
        [Shard(1)],
        shape=torch.Size((B, global_len, E)),
        stride=(global_len * E, E, 1),
    )
    ids_BLK, topk_scores_BLK = _router()._debug_force_load_balance_routing(scores_BLE)
    assert ids_BLK.shape == topk_scores_BLK.shape == (B, global_len, K)
    assert ids_BLK.to_local().shape == (B, L_LOCAL, K)


def test_expert_sharded_scores_are_rejected(tp_mesh):
    scores_BLE = DTensor.from_local(
        torch.rand(B, L_LOCAL, E // TP), tp_mesh, [Shard(2)]
    )
    with pytest.raises(AssertionError, match="token-sharded"):
        _router()._debug_force_load_balance_routing(scores_BLE)
