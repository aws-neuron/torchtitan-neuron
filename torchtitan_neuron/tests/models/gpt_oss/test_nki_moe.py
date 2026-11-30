# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# ruff: noqa: E402

"""GPT-OSS NKIMoE at TP=2/4 gives the TP=1 input and router-gate gradients.

The NKI kernel call is replaced by the same expert math on each rank's expert shard, so the
test covers the TP gradient plumbing around it: router, experts' input wrap, MoE boundary.
"""

import copy
from unittest import mock

import pytest
import torch

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torch.distributed.tensor import distribute_tensor, Replicate, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.models.common.nn_modules import Linear
from torchtitan_neuron.models.gpt_oss import nki_moe

_DIM, _HIDDEN_DIM, _NUM_EXPERTS, _TOP_K = 8, 16, 4, 2
_BATCH, _SEQ = 2, 8


def _fake_nki_moe_fwd(
    hidden_states,
    masked_scores,
    mlp1_weight,
    mlp1_bias,
    mlp2_weight,
    mlp2_bias,
    top_k,
    tp_degree,
    block_size,
    swiglu_limit,
):
    del top_k, block_size
    gate = torch.einsum("td,edi->tei", hidden_states, mlp1_weight[:, :, 0])
    up = torch.einsum("td,edi->tei", hidden_states, mlp1_weight[:, :, 1])
    gate = (gate + mlp1_bias[:, 0]).clamp(max=swiglu_limit)
    up = (up + mlp1_bias[:, 1]).clamp(-swiglu_limit + 1.0, swiglu_limit + 1.0)
    expert_output = torch.einsum(
        "tei,eid->ted", gate * torch.sigmoid(1.702 * gate) * up, mlp2_weight
    )
    expert_output = expert_output + mlp2_bias / tp_degree
    output = torch.einsum("te,ted->td", masked_scores, expert_output)
    return (None,) * 4 + (*masked_scores.shape, output)


def _nki_moe(*, enable_sp: bool) -> nki_moe.NKIMoE:
    config = nki_moe.NKIMoE.Config(
        num_experts=_NUM_EXPERTS,
        load_balance_coeff=None,
        router=nki_moe.MaskedScoresTopKRouter.Config(
            gate=Linear.Config(in_features=_DIM, out_features=_NUM_EXPERTS, bias=True),
            top_k=_TOP_K,
        ),
        experts=nki_moe.NKIGroupedExperts.Config(
            dim=_DIM,
            hidden_dim=_HIDDEN_DIM,
            num_experts=_NUM_EXPERTS,
            top_k=_TOP_K,
        ),
    )
    config.set_sharding_config(enable_sp=enable_sp, enable_ep=False)
    torch.manual_seed(0)
    moe = config.build()
    with torch.no_grad():
        for parameter in moe.parameters():
            parameter.normal_(std=0.5)
    return moe


class TestGptOssNKIMoEGradsUnderTP(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @property
    def device_type(self) -> str:
        return "cpu"

    @with_comms
    def test_input_and_gate_grads_match_tp1(self):
        parallel_dims = ParallelDims(
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=self.world_size,
            pp=1,
            ep=1,
            world_size=self.world_size,
        )
        with mock.patch(
            "torchtitan.distributed.parallel_dims.device_type", self.device_type
        ):
            parallel_dims.build_mesh()

        for enable_sp in (False, True):
            moe = _nki_moe(enable_sp=enable_sp)
            reference = copy.deepcopy(moe)
            moe.parallelize(parallel_dims)

            torch.manual_seed(1)
            inputs = torch.randn(_BATCH, _SEQ, _DIM)
            output_grad = torch.randn(_BATCH, _SEQ, _DIM)
            reference_inputs = inputs.clone().requires_grad_()
            tp_inputs = distribute_tensor(
                inputs,
                parallel_dims.get_mesh("tp"),
                (Shard(1),) if enable_sp else (Replicate(),),
            ).requires_grad_()
            with mock.patch.object(nki_moe, "nki_moe_fwd", _fake_nki_moe_fwd):
                (reference(reference_inputs) * output_grad).sum().backward()
                (moe(tp_inputs).full_tensor() * output_grad).sum().backward()

            assert tp_inputs.grad.placements == tp_inputs.placements
            torch.testing.assert_close(
                tp_inputs.grad.full_tensor(),
                reference_inputs.grad,
                msg=lambda m: f"TP{self.world_size} sp={enable_sp} input grad: {m}",
            )
            for name in ("weight", "bias"):
                grad = getattr(moe.router.gate, name).grad
                assert grad.placements == (Replicate(),)
                torch.testing.assert_close(
                    grad.to_local(),
                    getattr(reference.router.gate, name).grad,
                    msg=lambda m: f"TP{self.world_size} sp={enable_sp} gate {name}: {m}",
                )


class TestGptOssNKIMoEGradsUnderTP4(TestGptOssNKIMoEGradsUnderTP):
    @property
    def world_size(self) -> int:
        return 4
