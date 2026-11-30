# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

# ruff: noqa: E402

import contextlib
import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

pytest.importorskip("nkilib")
pytest.importorskip("spmd_types")
pytest.importorskip("torch_neuronx")

from torch.distributed.tensor import DTensor, Partial, Replicate
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.models.common.moe import GroupedExperts, MoE, TokenChoiceTopKRouter
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.common.token_dispatcher import (
    LocalTokenDispatcher,
    NeuronEPTokenDispatcher,
)

from torchtitan_neuron.models.qwen3 import nki_moe


def _fake_nki_fwd(
    hidden_states,
    masked_scores,
    gate_up_proj_weight,
    down_proj_weight,
    top_k,
    block_size,
):
    del gate_up_proj_weight, down_proj_weight, top_k, block_size
    output = hidden_states * masked_scores.sum(dim=-1, keepdim=True).to(
        hidden_states.dtype
    )
    return (
        masked_scores.reshape(-1, 1),
        torch.empty(0, device=hidden_states.device, dtype=hidden_states.dtype),
        torch.empty(0, device=hidden_states.device, dtype=hidden_states.dtype),
        torch.empty(0, device=hidden_states.device, dtype=torch.int64),
        torch.empty(0, device=hidden_states.device, dtype=torch.int64),
        hidden_states.shape[0],
        masked_scores.shape[1],
        output,
    )


def _tiny_nki_moe_config():
    dim = 8
    num_experts = 4
    top_k = 2
    return nki_moe.NKIMoE.Config(
        num_experts=num_experts,
        load_balance_coeff=None,
        router=nki_moe.MaskedScoresTopKRouter.Config(
            gate=Linear.Config(
                in_features=dim,
                out_features=num_experts,
                bias=False,
            ),
            top_k=top_k,
            score_func="sigmoid",
            route_norm=True,
        ),
        experts=nki_moe.NKIGroupedExperts.Config(
            dim=dim,
            hidden_dim=16,
            num_experts=num_experts,
            top_k=top_k,
        ),
    )


def _stock_moe_config():
    num_experts = 4
    top_k = 2
    return MoE.Config(
        num_experts=num_experts,
        load_balance_coeff=1e-3,
        shared_experts=None,
        router=TokenChoiceTopKRouter.Config(
            num_experts=num_experts,
            gate=Linear.Config(in_features=8, out_features=num_experts, bias=False),
            top_k=top_k,
            score_func="sigmoid",
            route_norm=True,
        ),
        experts=GroupedExperts.Config(
            dim=8,
            hidden_dim=16,
            num_experts=num_experts,
            token_dispatcher=LocalTokenDispatcher.Config(
                num_experts=num_experts,
                top_k=top_k,
            ),
        ),
    )


def test_single_expert_block_metadata_maps_rows_in_order():
    tokens, block_size = 1000, 512
    num_blocks = (tokens + block_size - 1) // block_size + 1

    token_position_to_id, block_to_expert = nki_moe._single_expert_block_metadata(
        tokens, num_blocks, block_size, torch.device("cpu")
    )

    positions = torch.arange(num_blocks * block_size, dtype=torch.int32)
    assert torch.equal(
        token_position_to_id, torch.where(positions < tokens, positions, -1)
    )
    assert torch.equal(block_to_expert, torch.zeros(num_blocks, 1, dtype=torch.int32))


def test_nki_fwd_does_not_call_find_nonzero_for_one_expert(monkeypatch):
    # find_nonzero_indices cannot split a single expert across LNC2: it tries
    # to allocate a (1, 0) tile. One-expert calls must build the metadata
    # without it.
    class _Unreachable:
        def __getitem__(self, _):
            raise AssertionError("find_nonzero_indices called with one expert")

    calls = {}

    class _FakeFwd:
        def __getitem__(self, _):
            def fwd(
                hidden_states, affinities, gate_up, down, block_size, pos, b2e, *a, **k
            ):
                calls["pos"], calls["b2e"] = pos, b2e
                return torch.zeros_like(hidden_states), a[0]

            return fwd

    monkeypatch.setattr(nki_moe, "wrapped_find_nonzero", _Unreachable())
    monkeypatch.setattr(nki_moe, "wrapped_indexed_flatten", _Unreachable())
    monkeypatch.setattr(nki_moe, "wrapped_moe_fwd", _FakeFwd())

    tokens, dim, inter, block_size = 1024, 8, 4, 512
    nki_moe.nki_fwd(
        torch.randn(tokens, dim),
        torch.rand(tokens, 1),
        torch.randn(1, dim, 2, inter),
        torch.randn(1, inter, dim),
        1,
        block_size,
    )

    num_blocks = tokens // block_size + 1
    assert calls["pos"].shape == (num_blocks * block_size,)
    assert torch.equal(calls["b2e"], torch.zeros(num_blocks, 1, dtype=torch.int32))


def test_masked_scores_router_executes_and_keeps_top_k_scores():
    torch.manual_seed(0)
    router = nki_moe.MaskedScoresTopKRouter(
        nki_moe.MaskedScoresTopKRouter.Config(
            gate=Linear.Config(in_features=8, out_features=4, bias=False),
            top_k=2,
            score_func="sigmoid",
            route_norm=True,
        )
    )

    scores = router(torch.randn(3, 8))

    assert scores.shape == (3, 4)
    assert torch.count_nonzero(scores, dim=-1).tolist() == [2, 2, 2]
    torch.testing.assert_close(scores.sum(dim=-1), torch.ones(3))


def test_nki_moe_initializes_compiles_and_executes_with_mocked_nki_op(monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(nki_moe, "nki_fwd", _fake_nki_fwd)
    model = nki_moe.NKIMoE(_tiny_nki_moe_config())

    x = torch.randn(2, 3, 8)
    eager_output = model(x)
    compiled_output = torch.compile(model, backend="eager", fullgraph=True)(x)

    assert eager_output.shape == x.shape
    torch.testing.assert_close(compiled_output, eager_output)


def _single_expert_bwmm_experts():
    torch.manual_seed(0)
    experts = nki_moe.BWMMGroupedExperts(
        nki_moe.BWMMGroupedExperts.Config(
            dim=8,
            hidden_dim=16,
            num_experts=1,
            token_dispatcher=LocalTokenDispatcher.Config(num_experts=1, top_k=1),
        )
    )
    with torch.no_grad():
        experts.w1_EFD.normal_(std=0.02)
        experts.w2_EDF.normal_(std=0.02)
        experts.w3_EFD.normal_(std=0.02)
    return experts


def test_bwmm_grouped_experts_packs_single_expert_weights(monkeypatch):
    captured = {}

    def fake_packed_fwd(
        hidden_states, gate_up_proj_weight, down_proj_weight, num_received, block_size
    ):
        captured["gate_up_shape"] = gate_up_proj_weight.shape
        captured["down_shape"] = down_proj_weight.shape
        captured["num_received"] = num_received
        captured["block_size"] = block_size
        gate = hidden_states @ gate_up_proj_weight[0, :, 0, :]
        up = hidden_states @ gate_up_proj_weight[0, :, 1, :]
        output = (torch.nn.functional.silu(gate) * up) @ down_proj_weight[0]
        return output

    monkeypatch.setattr(nki_moe, "nki_packed_fwd", fake_packed_fwd)
    experts = _single_expert_bwmm_experts()
    capacity = nki_moe.BLOCK_SIZE
    x = torch.randn(capacity, 8, dtype=torch.bfloat16, requires_grad=True)
    received = torch.tensor([37], dtype=torch.int32)
    output = experts._experts_forward(
        x, torch.tensor([capacity], dtype=torch.int32), received
    )
    expected = (
        torch.nn.functional.silu(x @ experts.w1_EFD[0].bfloat16().T)
        * (x @ experts.w3_EFD[0].bfloat16().T)
    ) @ experts.w2_EDF[0].bfloat16().T

    assert captured["gate_up_shape"] == (1, 8, 2, 16)
    assert captured["down_shape"] == (1, 16, 8)
    assert captured["block_size"] == nki_moe.BLOCK_SIZE
    assert captured["num_received"] is received
    torch.testing.assert_close(output, expected)

    output.float().sum().backward()
    assert x.grad is not None
    assert experts.w1_EFD.grad is not None
    assert experts.w2_EDF.grad is not None
    assert experts.w3_EFD.grad is not None


def test_bwmm_grouped_experts_without_ep_metadata_receives_every_row(monkeypatch):
    # EP=1 uses the local dispatcher, which returns exactly the routed rows.
    calls = []

    def fake_packed_fwd(hidden_states, gate_up, down, num_received, block_size):
        calls.append(int(num_received.reshape(())))
        return hidden_states.new_zeros(hidden_states.shape)

    monkeypatch.setattr(nki_moe, "nki_packed_fwd", fake_packed_fwd)
    experts = _single_expert_bwmm_experts()
    rows = nki_moe.BLOCK_SIZE
    experts._experts_forward_with_metadata(
        torch.randn(rows, 8, dtype=torch.bfloat16),
        torch.tensor([rows], dtype=torch.int32),
        metadata=None,
    )
    assert calls == [rows]


def test_packed_bwmm_uses_fresh_caller_buffers(monkeypatch):
    """Each call gets new caller-owned buffers, and grads come back in the input dtypes.

    The backward writes every gradient into caller-owned buffers. The hidden-state
    grad past the received rows is left as the kernel wrote it. The kernels run
    with unit affinity, so no affinity tensor reaches them, and there is no down
    checkpoint: the backward reads it only for the affinity grad.
    """
    fwd_buffers, bwd_buffers = [], []

    def fake_fwd_op(x, gate_up, down, received, out, gate_up_act, block):
        fwd_buffers.append((out, gate_up_act))
        out.copy_(x * 2)

    def fake_bwd_op(
        x,
        gate_up,
        down,
        gate_up_act,
        grad,
        received,
        x_grad,
        gate_up_grad,
        down_grad,
        block,
    ):
        bwd_buffers.append((gate_up_act, x_grad, gate_up_grad, down_grad))
        # Like the kernel, leave the rows past the received count undefined.
        x_grad.fill_(float("nan"))
        x_grad[: int(received.reshape(()))].fill_(1.0)
        gate_up_grad.fill_(2.0)
        down_grad.fill_(3.0)

    monkeypatch.setattr(nki_moe, "_nki_packed_fwd_op", fake_fwd_op)
    monkeypatch.setattr(nki_moe, "_nki_packed_bwd_op", fake_bwd_op)
    block = nki_moe.BLOCK_SIZE
    x = torch.randn(2 * block, 8, dtype=torch.bfloat16, requires_grad=True)
    gate_up = torch.randn(1, 8, 2, 16, dtype=torch.bfloat16, requires_grad=True)
    down = torch.randn(1, 16, 8, dtype=torch.bfloat16, requires_grad=True)
    received = torch.tensor([block + 3], dtype=torch.int32)
    outputs = [
        nki_moe.nki_packed_fwd(x, gate_up, down, received, block) for _ in range(2)
    ]

    torch.testing.assert_close(outputs[0], x.detach() * 2)
    assert fwd_buffers[0][0] is not fwd_buffers[1][0]
    assert fwd_buffers[0][1].shape == (2, 2, 16, block)

    outputs[0].float().sum().backward()
    gate_up_act, x_grad, gate_up_grad, down_grad = bwd_buffers[0]
    # The backward reads the forward's gate/up checkpoint.
    assert gate_up_act.data_ptr() == fwd_buffers[0][1].data_ptr()
    assert x_grad.shape == x.shape and x_grad.dtype == x.dtype
    assert gate_up_grad.shape == gate_up.shape and gate_up_grad.dtype == torch.bfloat16
    assert down_grad.shape == down.shape and down_grad.dtype == torch.bfloat16
    # Not torch.empty: it would be the same constant buffer as the forward output.
    assert x_grad is not fwd_buffers[0][0]
    assert x.grad.dtype == gate_up.grad.dtype == down.grad.dtype == torch.bfloat16
    assert bool((x.grad[: block + 3] == 1).all())
    assert bool((gate_up.grad == 2).all()) and bool((down.grad == 3).all())


def test_packed_ops_take_no_down_checkpoint():
    # With unit affinity the backward kernel reads no down checkpoint, so the
    # forward neither fills a caller buffer for one nor saves one.
    for op in (
        torch.ops.qwen3_nki_moe.nki_moe_packed_fwd,
        torch.ops.qwen3_nki_moe.nki_moe_packed_multi_expert_fwd,
    ):
        mutated = [
            arg.name
            for arg in op.default._schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        ]
        assert mutated == ["output_out", "gate_up_activations_out"], mutated
    for op in (
        torch.ops.qwen3_nki_moe.nki_moe_packed_bwd,
        torch.ops.qwen3_nki_moe.nki_moe_packed_multi_expert_bwd,
    ):
        names = [arg.name for arg in op.default._schema.arguments]
        assert "down_activations" not in names, names


def test_bwmm_grouped_experts_align_the_neuron_ep_capacity_to_blocks():
    experts = nki_moe.BWMMGroupedExperts(
        nki_moe.BWMMGroupedExperts.Config(
            dim=8,
            hidden_dim=16,
            num_experts=8,
            token_dispatcher=NeuronEPTokenDispatcher.Config(num_experts=8, top_k=2),
        )
    )
    assert experts.token_dispatcher.capacity_multiple == nki_moe.BLOCK_SIZE
    # tokens * EP8 * min(top_k, 1 local expert) rounds up to whole blocks.
    block = nki_moe.BLOCK_SIZE
    assert experts.token_dispatcher._packed_capacity(60, 8, 1) == block
    assert experts.token_dispatcher._packed_capacity(100, 8, 1) == 2 * block


def test_packed_block_counts_cover_only_received_rows():
    block = nki_moe.BLOCK_SIZE
    valid, active = nki_moe._packed_block_counts(
        torch.tensor([block + 1], dtype=torch.int32), 4, block
    )
    torch.testing.assert_close(
        valid, torch.tensor([[block], [1], [0], [0]], dtype=torch.int32)
    )
    torch.testing.assert_close(active, torch.tensor([[2]], dtype=torch.int32))

    valid, active = nki_moe._packed_block_counts(
        torch.tensor([0], dtype=torch.int32), 4, block
    )
    torch.testing.assert_close(valid, torch.zeros((4, 1), dtype=torch.int32))
    torch.testing.assert_close(active, torch.zeros((1, 1), dtype=torch.int32))


def test_bwmm_grouped_experts_runs_only_received_blocks(monkeypatch):
    calls = []

    def fake_packed_fwd(hidden_states, gate_up, down, num_received, block_size):
        calls.append((int(num_received.reshape(())), block_size))
        return hidden_states.new_zeros(hidden_states.shape)

    monkeypatch.setattr(nki_moe, "nki_packed_fwd", fake_packed_fwd)
    experts = _single_expert_bwmm_experts()
    capacity = 2 * nki_moe.BLOCK_SIZE
    x = torch.randn(capacity, 8, dtype=torch.bfloat16)
    output = experts._experts_forward(
        x,
        torch.tensor([capacity], dtype=torch.int32),
        torch.tensor([37], dtype=torch.int32),
    )

    assert output.shape == x.shape
    assert calls == [(37, nki_moe.BLOCK_SIZE)]


def test_bwmm_grouped_experts_rejects_a_partial_block_capacity():
    experts = _single_expert_bwmm_experts()
    capacity = nki_moe.BLOCK_SIZE + 128
    x = torch.randn(capacity, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="multiple of"):
        experts._experts_forward(
            x,
            torch.tensor([capacity], dtype=torch.int32),
            torch.tensor([37], dtype=torch.int32),
        )


def _brute_force_block_tables(counts, received, num_blocks, block):
    counts = list(counts[:-1]) + [received - sum(counts[:-1])]
    entries, start = [], 0
    for expert, count in enumerate(counts):
        for offset in range(0, count, block):
            entries.append((expert, start + offset, min(block, count - offset)))
        start += count
    table = entries + [(0, 0, 0)] * (num_blocks - len(entries))
    return table, len(entries)


@pytest.mark.parametrize(
    "counts",
    [[300, 77], [0, 512], [513, 0], [512, 512], [1, 0, 1023], [5, 0, 7, 0, 9, 0, 11],
     [100] * 8, [0] * 3],
)
def test_packed_block_tables_match_brute_force(counts):
    block = nki_moe.BLOCK_SIZE
    received = sum(counts)
    capacity = (-(-received // block) + 1) * block
    num_blocks = capacity // block + len(counts)
    # The dispatcher gives the last expert the capacity tail in its count.
    padded = counts[:-1] + [capacity - sum(counts[:-1])]
    expert, row_start, valid, active = nki_moe._packed_block_tables(
        torch.tensor(padded, dtype=torch.int32),
        torch.tensor([received], dtype=torch.int32),
        num_blocks,
        block,
    )
    table, num_active = _brute_force_block_tables(padded, received, num_blocks, block)
    assert int(active) == num_active
    assert expert.dtype == row_start.dtype == valid.dtype == torch.int32
    assert [tuple(int(t[g, 0]) for t in (expert, row_start, valid)) for g in range(num_blocks)] == table


def _expert_mlp(x, gate_up, down, expert):
    gate = x @ gate_up[expert, :, 0, :]
    up = x @ gate_up[expert, :, 1, :]
    return (F.silu(gate) * up) @ down[expert]


def _fake_multi_expert_ops(windows):
    """Stand-ins with the kernels' in-place contract.

    In table order, block g writes all B rows from its first row: its expert's
    MLP on its valid rows and zeros past them, so an expert's last block
    overwrites the next expert's first rows until that expert's blocks rewrite
    them. Rows no block writes are NaN. ``windows`` collects the (start, end)
    rows of every block.
    """

    def tables(counts, received, num_blocks, block):
        return nki_moe._packed_block_tables(counts, received, num_blocks, block)

    def fwd_op(x, gate_up, down, counts, received, out, gate_up_act, block):
        expert, row_start, valid, active = tables(counts, received, gate_up_act.shape[0], block)
        out.fill_(float("nan"))
        for g in range(int(active)):
            e, start, count = (int(t[g, 0]) for t in (expert, row_start, valid))
            assert start + block <= x.shape[0], "a block ran past the capacity"
            windows.append((start, start + block))
            rows = torch.zeros((block, x.shape[1]), dtype=torch.float32)
            rows[:count] = x[start : start + count].float()
            y = _expert_mlp(rows, gate_up.float(), down.float(), e)
            y[count:] = 0
            out[start : start + block] = y.to(out.dtype)

    def bwd_op(
        x,
        gate_up,
        down,
        gate_up_act,
        grad,
        counts,
        received,
        x_grad,
        gate_up_grad_out,
        down_grad_out,
        block,
    ):
        expert, row_start, valid, active = tables(counts, received, gate_up_act.shape[0], block)
        # Every output is caller-owned and uninitialized; the kernel defines the rows of
        # the blocks it runs and every weight-gradient element.
        x_grad.fill_(float("nan"))
        gate_up_grad = torch.zeros_like(gate_up, dtype=torch.float32)
        down_grad = torch.zeros_like(down, dtype=torch.float32)
        for g in range(int(active)):
            e, start, count = (int(t[g, 0]) for t in (expert, row_start, valid))
            assert start + block <= x.shape[0], "a block ran past the capacity"
            # Called from an autograd backward, where grad mode is off.
            with torch.enable_grad():
                rows = x[start : start + count].detach().float().requires_grad_(True)
                w_gate_up = gate_up.detach().float().requires_grad_(True)
                w_down = down.detach().float().requires_grad_(True)
                y = _expert_mlp(rows, w_gate_up, w_down, e)
                y.backward(grad[start : start + count].float())
            window_grad = torch.zeros((block, x.shape[1]), dtype=torch.float32)
            window_grad[:count] = rows.grad
            x_grad[start : start + block] = window_grad.to(x.dtype)
            gate_up_grad += w_gate_up.grad
            down_grad += w_down.grad
        gate_up_grad_out.copy_(gate_up_grad)
        down_grad_out.copy_(down_grad)

    return fwd_op, bwd_op


def _bwmm_experts(num_experts, token_dispatcher):
    torch.manual_seed(0)
    experts = nki_moe.BWMMGroupedExperts(
        nki_moe.BWMMGroupedExperts.Config(
            dim=8,
            hidden_dim=16,
            num_experts=num_experts,
            token_dispatcher=token_dispatcher,
        )
    )
    with torch.no_grad():
        for weight in (experts.w1_EFD, experts.w2_EDF, experts.w3_EFD):
            weight.normal_(std=0.02)
    return experts


def _reference(experts, x, counts):
    """Per-expert MLP on each expert's rows, and its gradients, without the kernels."""
    x = x.detach().float().requires_grad_(True)
    w1 = experts.w1_EFD.detach().bfloat16().float().requires_grad_(True)
    w2 = experts.w2_EDF.detach().bfloat16().float().requires_grad_(True)
    w3 = experts.w3_EFD.detach().bfloat16().float().requires_grad_(True)
    outputs, start = [], 0
    for expert, count in enumerate(counts):
        rows = x[start : start + count]
        outputs.append((F.silu(rows @ w1[expert].T) * (rows @ w3[expert].T)) @ w2[expert].T)
        start += count
    output = torch.cat(outputs)
    output.pow(2).sum().backward()
    return output, x.grad, w1.grad, w2.grad, w3.grad


# Rows per local expert. NLE 2 to 8, odd counts included; empty experts; experts of
# exactly a block; the last expert at 1.2x the balanced count; a full receive buffer.
_MULTI_EXPERT_COUNTS = [
    [300, 77],
    [0, 512],
    [513, 0],
    [512, 512],
    [200, 300, 100],
    [100, 0, 250, 9],
    [64, 64, 64, 64, 77],
    [128, 0, 512, 1, 300, 256],
    [50, 50, 50, 50, 50, 50, 60],
    [100, 100, 100, 100, 100, 100, 100, 120],
    [0, 0],
]


@pytest.mark.parametrize("counts", _MULTI_EXPERT_COUNTS)
def test_bwmm_grouped_experts_runs_all_local_experts_in_place(monkeypatch, counts):
    windows = []
    fwd_op, bwd_op = _fake_multi_expert_ops(windows)
    monkeypatch.setattr(nki_moe, "_nki_packed_multi_expert_fwd_op", fwd_op)
    monkeypatch.setattr(nki_moe, "_nki_packed_multi_expert_bwd_op", bwd_op)
    num_experts = len(counts)
    dispatcher = NeuronEPTokenDispatcher.Config(num_experts=num_experts, top_k=2)
    experts = _bwmm_experts(num_experts, dispatcher)
    # Stand in for an EP mesh, so the experts take the receive buffer as is.
    experts.token_dispatcher.ep_mesh = object()
    block = nki_moe.BLOCK_SIZE
    received = sum(counts)
    # As the dispatcher: whole blocks, with one block of slack past the received rows.
    capacity = (-(-received // block) + 1) * block
    x = torch.randn(capacity, 8, dtype=torch.bfloat16)
    x[received:] = float("nan")  # receive rows past the count are undefined
    x.requires_grad_(True)
    padded = torch.tensor(counts[:-1] + [capacity - sum(counts[:-1])], dtype=torch.int32)

    output = experts._experts_forward(x, padded, torch.tensor([received], dtype=torch.int32))

    assert output.shape == x.shape
    assert len(windows) == sum(-(-count // block) for count in counts)
    expected = _reference(experts, x[:received], counts)
    torch.testing.assert_close(output[:received].float(), expected[0], rtol=2e-2, atol=1e-3)
    output[:received].float().pow(2).sum().backward()
    torch.testing.assert_close(x.grad[:received].float(), expected[1], rtol=2e-2, atol=1e-3)
    for got, want in zip((experts.w1_EFD.grad, experts.w2_EDF.grad, experts.w3_EFD.grad), expected[2:], strict=True):
        torch.testing.assert_close(got.float(), want, rtol=2e-2, atol=1e-3)
    for expert, count in enumerate(counts):
        if count == 0:
            assert bool((experts.w1_EFD.grad[expert] == 0).all())


def test_bwmm_grouped_experts_pad_the_local_dispatcher_rows(monkeypatch):
    # Without an EP mesh the receive buffer is exactly the routed rows, with no
    # slack, so the experts pad it by a block.
    windows = []
    fwd_op, bwd_op = _fake_multi_expert_ops(windows)
    monkeypatch.setattr(nki_moe, "_nki_packed_multi_expert_fwd_op", fwd_op)
    monkeypatch.setattr(nki_moe, "_nki_packed_multi_expert_bwd_op", bwd_op)
    counts = [300, 213]
    experts = _bwmm_experts(2, LocalTokenDispatcher.Config(num_experts=2, top_k=2))
    x = torch.randn(sum(counts), 8, dtype=torch.bfloat16, requires_grad=True)
    output = experts._experts_forward_with_metadata(x, torch.tensor(counts, dtype=torch.int32), metadata=None)
    assert output.shape == x.shape
    torch.testing.assert_close(output.float(), _reference(experts, x, counts)[0], rtol=2e-2, atol=1e-3)


def test_bwmm_grouped_experts_configure_the_neuron_ep_dispatcher():
    experts = _bwmm_experts(16, NeuronEPTokenDispatcher.Config(num_experts=16, top_k=2))
    dispatcher = experts.token_dispatcher
    block = nki_moe.BLOCK_SIZE
    assert dispatcher.zero_recv_tail is False
    # One local expert: whole blocks, no slack.
    assert dispatcher._packed_capacity(64, 8, 1) == block
    # Two local experts: tokens * EP * min(top_k, 2) plus one block of slack.
    assert dispatcher._packed_capacity(64, 8, 2) == 3 * block
    assert dispatcher._packed_capacity(32, 8, 2) == 2 * block


def test_bwmm_grouped_experts_reads_received_count_from_metadata(monkeypatch):
    seen = []

    def fake_experts_forward(x_RD, num_tokens_per_expert_E, num_received_tokens_E):
        seen.append(num_received_tokens_E)
        return x_RD

    experts = _single_expert_bwmm_experts()
    monkeypatch.setattr(experts, "_experts_forward", fake_experts_forward)
    recv_counts_1E = torch.tensor([[3, 0, 5]], dtype=torch.int32)
    metadata = SimpleNamespace(recv_counts_1E=recv_counts_1E)
    monkeypatch.setattr(nki_moe, "NeuronEPDispatchMetadata", SimpleNamespace)
    x = torch.randn(nki_moe.BLOCK_SIZE, 8)
    experts._experts_forward_with_metadata(x, torch.tensor([512]), metadata)
    experts._experts_forward_with_metadata(x, torch.tensor([512]), object())

    torch.testing.assert_close(seen[0], torch.tensor([8], dtype=torch.int32))
    assert seen[1] is None


def test_qwen3_nki_conversion_does_not_preempt_decoder_sharding():
    stock_moe = _stock_moe_config()

    replacement = nki_moe.to_nki_moe_config(stock_moe)

    assert isinstance(replacement, nki_moe.NKIMoE.Config)
    assert replacement.num_experts == stock_moe.num_experts
    assert replacement.load_balance_coeff == stock_moe.load_balance_coeff
    assert isinstance(replacement.router, nki_moe.MaskedScoresTopKRouter.Config)
    assert isinstance(replacement.experts, nki_moe.NKIGroupedExperts.Config)
    assert replacement.router.top_k == stock_moe.router.top_k
    assert replacement.experts.top_k == stock_moe.router.top_k
    assert replacement.sharding_config is None
    assert replacement.router.gate.sharding_config is None
    assert replacement.experts.sharding_config is None


_ROUTER_GRAD_DIM = 8
_ROUTER_GRAD_HIDDEN_DIM = 16
_ROUTER_GRAD_NUM_EXPERTS = 4
_ROUTER_GRAD_TOP_K = 2
_ROUTER_GRAD_BATCH = 2
_ROUTER_GRAD_SEQ = 8


def _router_grad_fake_nki_fwd(score_grads: list[torch.Tensor]):
    def fake_nki_fwd(
        hidden_states,
        masked_scores,
        gate_up_proj_weight,
        down_proj_weight,
        top_k,
        block_size,
    ):
        del top_k, block_size
        masked_scores.register_hook(score_grads.append)
        gate = torch.einsum(
            "bd,edh->beh",
            hidden_states,
            gate_up_proj_weight[:, :, 0, :],
        )
        up = torch.einsum(
            "bd,edh->beh",
            hidden_states,
            gate_up_proj_weight[:, :, 1, :],
        )
        expert_output = torch.einsum(
            "beh,ehd->bed",
            F.silu(gate) * up,
            down_proj_weight,
        )
        output = torch.einsum("be,bed->bd", masked_scores, expert_output)
        tokens, num_experts = masked_scores.shape
        return (None,) * 5 + (tokens, num_experts, output)

    return fake_nki_fwd


def _partial_gate_output(scores):
    if isinstance(scores, DTensor):
        return scores.to_local(
            grad_placements=tuple(Partial() for _ in scores.placements)
        )
    return scores


def _router_grad_nki_moe(*, enable_sp: bool):
    config = nki_moe.NKIMoE.Config(
        num_experts=_ROUTER_GRAD_NUM_EXPERTS,
        load_balance_coeff=None,
        router=nki_moe.MaskedScoresTopKRouter.Config(
            gate=Linear.Config(
                in_features=_ROUTER_GRAD_DIM,
                out_features=_ROUTER_GRAD_NUM_EXPERTS,
                bias=False,
            ),
            top_k=_ROUTER_GRAD_TOP_K,
            score_func="softmax",
            route_norm=True,
        ),
        experts=nki_moe.NKIGroupedExperts.Config(
            dim=_ROUTER_GRAD_DIM,
            hidden_dim=_ROUTER_GRAD_HIDDEN_DIM,
            num_experts=_ROUTER_GRAD_NUM_EXPERTS,
            top_k=_ROUTER_GRAD_TOP_K,
        ),
    )
    config.set_sharding_config(enable_sp=enable_sp, enable_ep=False)
    torch.manual_seed(0)
    moe = config.build()
    with torch.no_grad():
        for parameter in moe.parameters():
            parameter.normal_(std=0.5)
    return moe


def _router_grad_forward_backward(moe, inputs, output_grad, score_grads):
    with mock.patch.object(
        nki_moe,
        "nki_fwd",
        _router_grad_fake_nki_fwd(score_grads),
    ):
        output = moe(inputs)
    if isinstance(output, DTensor):
        output = output.full_tensor()
    (output * output_grad).sum().backward()
    return moe.router.gate.weight.grad


def _all_gather(tensor):
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    return gathered


class TestNKIMoERouterGradUnderTP(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @property
    def device_type(self) -> str:
        return "cpu"

    def _gate_grads(self, *, enable_sp: bool, localize=None):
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
            "torchtitan.distributed.parallel_dims.device_type",
            self.device_type,
        ):
            parallel_dims.build_mesh()

        moe = _router_grad_nki_moe(enable_sp=enable_sp)
        reference = copy.deepcopy(moe)
        moe.parallelize(parallel_dims)

        torch.manual_seed(1)
        inputs = torch.randn(
            _ROUTER_GRAD_BATCH,
            _ROUTER_GRAD_SEQ,
            _ROUTER_GRAD_DIM,
        )
        output_grad = torch.randn(
            _ROUTER_GRAD_BATCH,
            _ROUTER_GRAD_SEQ,
            _ROUTER_GRAD_DIM,
        )
        local_inputs = (
            inputs.chunk(self.world_size, dim=1)[self.rank].contiguous()
            if enable_sp
            else inputs
        )

        reference_score_grads = []
        tp_score_grads = []
        reference_grad = _router_grad_forward_backward(
            reference,
            inputs,
            output_grad,
            reference_score_grads,
        )
        label = (
            mock.patch.object(nki_moe, "_localize_gate_output", localize)
            if localize is not None
            else contextlib.nullcontext()
        )
        with label:
            tp_grad = _router_grad_forward_backward(
                moe,
                local_inputs,
                output_grad,
                tp_score_grads,
            )

        assert len(reference_score_grads) == len(tp_score_grads) == 1
        assert float(reference_grad.norm()) > 0.1
        return (
            tp_grad,
            tp_score_grads[0],
            reference_grad,
            reference_score_grads[0],
        )

    @with_comms
    def test_replicate_label_matches_the_tp1_reference(self):
        for enable_sp in (False, True):
            (
                tp_grad,
                tp_score_grad,
                reference_grad,
                reference_score_grad,
            ) = self._gate_grads(enable_sp=enable_sp)

            shares = _all_gather(tp_score_grad)
            assert not all(torch.equal(share, shares[0]) for share in shares[1:])
            torch.testing.assert_close(
                torch.stack(shares).sum(dim=0),
                reference_score_grad,
            )

            assert isinstance(tp_grad, DTensor)
            assert tuple(tp_grad.placements) == (Replicate(),)
            local_grad = tp_grad.to_local()
            ratio = float(local_grad.norm() / reference_grad.norm())
            torch.testing.assert_close(
                local_grad,
                reference_grad,
                msg=(
                    f"TP{self.world_size} sp={enable_sp}: router gate gradient "
                    f"is {ratio:.6f}x its TP=1 value"
                ),
            )
            for other in _all_gather(local_grad):
                assert torch.equal(other, local_grad)

    @with_comms
    def test_partial_label_scales_the_gradient_by_the_tp_degree(self):
        for enable_sp in (False, True):
            tp_grad, _, reference_grad, _ = self._gate_grads(
                enable_sp=enable_sp,
                localize=_partial_gate_output,
            )
            effective_grad = tp_grad.full_tensor()
            ratio = float(effective_grad.norm() / reference_grad.norm())
            torch.testing.assert_close(
                effective_grad,
                self.world_size * reference_grad,
                msg=(
                    f"TP{self.world_size} sp={enable_sp}: Partial scaled the "
                    f"router gate gradient by {ratio:.6f}x, not "
                    f"{self.world_size}x"
                ),
            )


class TestNKIMoERouterGradUnderTP4(TestNKIMoERouterGradUnderTP):
    @property
    def world_size(self) -> int:
        return 4
