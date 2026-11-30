# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""sync_tp_replicate_grads on a CPU/gloo (dp_shard=2, tp=2) mesh."""

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.distributed.utils import sync_tp_replicate_grads


def _local_grad(
    rank: int, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    g = torch.Generator().manual_seed(100 + rank)
    return torch.randn(shape, generator=g).to(dtype)


class TestSyncTpReplicateGrads(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 4

    @with_comms
    def test_replicate_grads_match_tp_rank0(self):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_shard", "tp"))
        tp_rank = mesh.get_local_rank("tp")
        tp_rank0 = self.rank - tp_rank
        params, expected = [], []
        layouts = [
            ((Shard(0), Replicate()), (4, 3), torch.float32, True),
            ((Shard(0), Replicate()), (2,), torch.bfloat16, True),
            ((Shard(0), Shard(1)), (4, 3), torch.float32, False),
        ]
        for placements, shape, dtype, synced in layouts:
            p = torch.nn.Parameter(
                DTensor.from_local(torch.zeros(shape, dtype=dtype), mesh, placements)
            )
            p.grad = DTensor.from_local(
                _local_grad(self.rank, shape, dtype), mesh, placements
            )
            params.append(p)
            src = tp_rank0 if synced else self.rank
            expected.append(_local_grad(src, shape, dtype))
        plain = torch.nn.Parameter(torch.zeros(3))
        plain.grad = _local_grad(self.rank, (3,), torch.float32)

        sync_tp_replicate_grads(params + params[:1] + [plain])

        for p, want in zip(params, expected):
            self.assertTrue(torch.equal(p.grad.to_local(), want))
        self.assertTrue(
            torch.equal(plain.grad, _local_grad(self.rank, (3,), torch.float32))
        )

    @with_comms
    def test_params_without_tp_dim_are_skipped(self):
        mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp_shard",))
        want = _local_grad(self.rank, (5,), torch.float32)
        p = torch.nn.Parameter(
            DTensor.from_local(torch.zeros(5), mesh, (Replicate(),))
        )
        p.grad = DTensor.from_local(want.clone(), mesh, (Replicate(),))
        sync_tp_replicate_grads([p])
        self.assertTrue(torch.equal(p.grad.to_local(), want))


if __name__ == "__main__":
    run_tests()
