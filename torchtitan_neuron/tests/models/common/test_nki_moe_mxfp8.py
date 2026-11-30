# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

# ruff: noqa: E402

import dataclasses
import functools
import importlib.util
import json

import math
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

pytest.importorskip("nkilib")
pytest.importorskip("torch_neuronx")
mx = pytest.importorskip("torchtitan_neuron.models.common.nki_mxfp8_utils")
mx_experts = pytest.importorskip("torchtitan_neuron.models.common.nki_moe_mxfp8")

from torchtitan.models.common.token_dispatcher import (
    LocalTokenDispatcher,
    NeuronEPTokenDispatcher,
)
from torchtitan.tools.utils import has_neuron_capability

# The kernel knobs: MXFP8 layout and the saved gate/up checkpoint. These dense
# neuron_ep experts always run with bf16 weights: pre-quantization belongs to the
# routed experts, which are the ones with a data-parallel all-gather to shrink.
KERNEL_CONFIGS = [
    pytest.param({"quant_scheme": scheme}, id=scheme) for scheme in ("1x32", "wrapX")
]

# Several local experts need an nkilib whose MoE kernels take one token_offset entry
# per expert (they run each expert's window in turn).
_NKILIB_RUNS_EXPERT_WINDOWS = (
    importlib.util.find_spec("nkilib.experimental.moe_mxfp8._expert_windows")
    is not None
)

# MXFP8-vs-fp32 relative-error bar for the output and every gradient. Measured on
# trn3: 0.066-0.069 for both schemes.
_REL_ERROR_BAR = 0.10


def _experts(dim: int, hidden_dim: int, num_experts: int = 1, **kernel_config):
    experts = mx_experts.MXFP8BWMMGroupedExperts(
        mx_experts.MXFP8BWMMGroupedExperts.Config(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            token_dispatcher=LocalTokenDispatcher.Config(
                num_experts=num_experts, top_k=num_experts
            ),
            **kernel_config,
        )
    )
    with torch.no_grad():
        experts.w1_EFD.normal_(std=dim**-0.5)
        experts.w3_EFD.normal_(std=dim**-0.5)
        experts.w2_EDF.normal_(std=hidden_dim**-0.5)
    return experts


def _swiglu(x_RD, w1_EFD, w3_EFD, w2_EDF):
    return (F.silu(x_RD @ w1_EFD[0].T) * (x_RD @ w3_EFD[0].T)) @ w2_EDF[0].T


def _rel_error(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to("cpu").float()
    r = ref.detach().to("cpu").float()
    return (torch.linalg.norm(a - r) / torch.linalg.norm(r)).item()


@pytest.mark.parametrize(
    ("rows", "block_size"), [(65536, 4096), (6144, 2048), (1024, 512), (256, 128)]
)
def test_dense_block_size_tiles_the_rows_with_a_block_per_core(rows, block_size):
    assert mx_experts._dense_block_size(rows) == block_size


def test_dense_block_size_rejects_rows_off_the_128_grid():
    with pytest.raises(ValueError, match="multiple of 128"):
        mx_experts._dense_block_size(1000)


def test_experts_pass_their_kernel_config_and_weights(monkeypatch):
    captured = {}

    def fake_fwd(x_RD, affinities_R1, gate_up_EFGD, down_EDF, tpti, bte, **kernel_args):
        captured["kernel_args"] = kernel_args
        captured["shapes"] = (
            affinities_R1.shape,
            gate_up_EFGD.shape,
            tpti.shape,
            bte.shape,
        )
        captured["dtypes"] = {
            t.dtype for t in (x_RD, affinities_R1, gate_up_EFGD, down_EDF)
        }
        output_RD = _swiglu(
            x_RD, gate_up_EFGD[:, :, 0], gate_up_EFGD[:, :, 1], down_EDF
        )
        return affinities_R1 * output_RD, x_RD.new_empty(0)

    monkeypatch.setattr(mx_experts, "mxfp8_moe_fwd", fake_fwd)
    experts = _experts(8, 16, quant_scheme="wrapX")
    x_RD = torch.randn(1024, 8, dtype=torch.bfloat16)

    output_RD = experts._experts_forward(x_RD, torch.tensor([1024]))

    assert captured["kernel_args"] == {
        "block_size": 512,
        "quant_scheme": "wrapX",
        "save_gate_up_proj_act": True,
        "routed": False,
        "num_valid_tokens": None,
        "num_static_block": None,
        "tuning": None,
    }
    # Unit affinities, forward-natural gate/up [E, F, 2, D], placeholder block tables.
    assert captured["shapes"] == ((1024, 1), (1, 16, 2, 8), (1,), (1, 1))
    assert captured["dtypes"] == {torch.bfloat16}
    torch.testing.assert_close(
        output_RD,
        _swiglu(
            x_RD,
            experts.w1_EFD.bfloat16(),
            experts.w3_EFD.bfloat16(),
            experts.w2_EDF.bfloat16(),
        ),
    )


def test_experts_read_the_received_count_from_metadata(monkeypatch):
    seen = []

    def fake_experts_forward(x_RD, counts_E, num_valid_tokens, num_balanced_rows):
        seen.append((num_valid_tokens, num_balanced_rows))
        return x_RD

    experts = mx_experts.MXFP8BWMMGroupedExperts(
        mx_experts.MXFP8BWMMGroupedExperts.Config(
            dim=8,
            hidden_dim=16,
            num_experts=8,
            token_dispatcher=LocalTokenDispatcher.Config(num_experts=8, top_k=2),
        )
    )
    monkeypatch.setattr(experts, "_experts_forward", fake_experts_forward)
    # EP 8, one expert per rank; each rank routes 10000 rows.
    metadata = SimpleNamespace(
        recv_counts_1E=torch.tensor([[3, 0, 5]], dtype=torch.int32),
        send_counts_Ee=torch.zeros(8, 1, dtype=torch.int32),
        topk_scores_experts_sorted_N=torch.zeros(10000),
    )
    monkeypatch.setattr(mx_experts, "NeuronEPDispatchMetadata", SimpleNamespace)
    x_RD = torch.randn(40960, 8)
    experts._experts_forward_with_metadata(x_RD, torch.tensor([40960]), metadata)
    experts._experts_forward_with_metadata(x_RD, torch.tensor([40960]), object())

    # [1] int32, the kernels' num_valid_tokens contract.
    torch.testing.assert_close(seen[0][0], torch.tensor([8], dtype=torch.int32))
    # A balanced expert receives 10000 * 8 / 8 rows.
    assert seen[0][1] == 10000
    assert seen[1] == (None, None)


@pytest.mark.parametrize(
    ("num_balanced_rows", "block_size"),
    [
        (8192, 4096),
        # Half the rows, rounded up to whole 128-row tile pairs.
        (6000, 3072),
        (500, 256),
        # At least one tile pair, with no upper bound.
        (100, 256),
        (20000, 10240),
    ],
)
def test_balanced_block_size_is_half_the_balanced_rows(num_balanced_rows, block_size):
    assert mx_experts._balanced_block_size(num_balanced_rows) == block_size


@pytest.mark.parametrize(
    ("rows", "num_balanced_rows", "block_size", "num_static_block"),
    [
        # A balanced load fills the two static blocks, whatever its size.
        (6144, 6000, 3072, 2),
        (40960, 20000, 10240, 2),
    ],
)
def test_experts_size_blocks_from_the_balanced_load(
    monkeypatch, rows, num_balanced_rows, block_size, num_static_block
):
    captured = {}

    def fake_fwd(x_RD, *tensors, **kernel_args):
        captured.update(kernel_args)
        return x_RD, x_RD.new_empty(0)

    monkeypatch.setattr(mx_experts, "mxfp8_moe_fwd", fake_fwd)
    num_valid_tokens = torch.tensor([rows // 2], dtype=torch.int32)
    _experts(8, 16)._experts_forward(
        torch.randn(rows, 8), torch.tensor([rows]), num_valid_tokens, num_balanced_rows
    )

    assert captured["block_size"] == block_size
    assert captured["num_static_block"] == num_static_block
    assert captured["num_valid_tokens"] is num_valid_tokens


def test_experts_reject_a_receive_buffer_off_the_balanced_blocks(monkeypatch):
    monkeypatch.setattr(mx_experts, "mxfp8_moe_fwd", None)
    num_valid_tokens = torch.tensor([1000], dtype=torch.int32)
    # 6000 balanced rows: blocks of 3072, so 7000 rows is not whole blocks.
    with pytest.raises(ValueError, match="whole 3072-row blocks"):
        _experts(8, 16)._experts_forward(
            torch.randn(7000, 8), torch.tensor([7000]), num_valid_tokens, 6000
        )


def test_receive_capacity_is_whole_blocks_of_the_balanced_load():
    experts = mx_experts.MXFP8BWMMGroupedExperts(
        mx_experts.MXFP8BWMMGroupedExperts.Config(
            dim=8,
            hidden_dim=16,
            num_experts=8,
            token_dispatcher=NeuronEPTokenDispatcher.Config(num_experts=8, top_k=2),
        )
    )

    # 2000 local tokens * top-2 over 8 experts on EP 8: a balanced expert receives
    # 4000 rows, so blocks of 2048. The 16000-row model capacity rounds up to 8 blocks.
    assert experts.token_dispatcher._packed_capacity(2000, 8, 1) == 16384


# A tuning's blocking: 384-row blocks, two of them static.
_TUNED_BLOCKING = json.dumps({"forward": {"block_size": 384, "num_static_block": 2}})


def test_receive_capacity_is_whole_tuned_blocks():
    experts = mx_experts.MXFP8BWMMGroupedExperts(
        mx_experts.MXFP8BWMMGroupedExperts.Config(
            dim=8,
            hidden_dim=16,
            num_experts=8,
            token_dispatcher=NeuronEPTokenDispatcher.Config(num_experts=8, top_k=2),
            tuning=_TUNED_BLOCKING,
        )
    )

    # The 16000-row model capacity rounds up to 42 blocks of 384, not of 2048.
    assert experts.token_dispatcher._packed_capacity(2000, 8, 1) == 42 * 384


def test_tuning_sets_the_dense_blocking(monkeypatch):
    captured = {}

    def fake_fwd(x_RD, *tensors, **kernel_args):
        captured.update(kernel_args)
        return torch.zeros_like(x_RD), x_RD.new_empty(0)

    monkeypatch.setattr(mx_experts, "mxfp8_moe_fwd", fake_fwd)
    received = torch.tensor([1000], dtype=torch.int32)
    # 1536 rows are four 384-row blocks; the 512-row balanced load alone would give
    # 256-row blocks, two static.
    for num_experts, counts in ((1, [1536]), (2, [300, 1236])):
        experts = _experts(8, 16, num_experts=num_experts, tuning=_TUNED_BLOCKING)
        experts._experts_forward(
            torch.randn(1536, 8), torch.tensor(counts), received, 512
        )
        assert (captured["block_size"], captured["num_static_block"]) == (384, 2)

    # Local dispatch runs the tuned blocks too, all static.
    experts = _experts(8, 16, tuning=_TUNED_BLOCKING)
    experts._experts_forward(torch.randn(1536, 8), torch.tensor([1536]))
    assert (captured["block_size"], captured["num_static_block"]) == (384, None)

    # Tuned blocks must tile the rows, a block per core, with or without neuron_ep.
    for counts, metadata in (([300, 724], (received, 512)), ([1024], ())):
        experts = _experts(8, 16, num_experts=len(counts), tuning=_TUNED_BLOCKING)
        with pytest.raises(ValueError, match="whole 384-row blocks"):
            experts._experts_forward(
                torch.randn(1024, 8), torch.tensor(counts), *metadata
            )


def test_tuned_blocking_reaches_both_kernels(monkeypatch):
    captured = {}

    def fake_kernel(direction):
        def kernel(x_TD, affinities, gate_up, down, *tensors, config, **kernel_args):
            captured[direction] = (kernel_args["block_size"], config.num_static_block)
            if direction == "fwd":
                return torch.zeros_like(x_TD), x_TD.new_empty(0)
            # The gradients in the backward kernel's layouts, gate/up [E, D, 2, F]
            # and down [E, F, D], from down [E, F, D] or [E, D, F].
            E, D = down.shape[0], x_TD.shape[1]
            F = down.shape[1] if down.shape[2] == D else down.shape[2]
            zeros = functools.partial(torch.zeros, dtype=torch.bfloat16)
            return (
                torch.zeros_like(x_TD),
                torch.zeros_like(affinities),
                zeros((E, D, 2, F)),
                zeros((E, F, D)),
            )

        return {mx.LNC: kernel}

    monkeypatch.setattr(mx, "wrapped_fwd", fake_kernel("fwd"))
    monkeypatch.setattr(mx, "wrapped_bwd", fake_kernel("bwd"))
    experts = _experts(8, 16, tuning=_TUNED_BLOCKING)
    x_RD = torch.randn(1536, 8, requires_grad=True)
    received = torch.tensor([1000], dtype=torch.int32)
    experts._experts_forward(x_RD, torch.tensor([1536]), received, 512).sum().backward()

    # The backward runs the forward's blocks.
    assert captured == {"fwd": (384, 2), "bwd": (384, 2)}


def test_tuning_sets_the_routed_blocking():
    tokens, top_k, num_experts = 16384, 8, 128
    tuning = json.dumps({"forward": {"block_size": 384, "num_static_block": 5}})
    for scheme in ("1x32", "wrapX"):
        assert mx.routed_block_size(tokens, top_k, num_experts, scheme, tuning) == 384
        assert (
            mx.routed_static_blocks(tokens, top_k, num_experts, 384, scheme, tuning)
            == 5
        )
    # Untuned: the blocks balanced routing fills on average.
    assert mx.routed_static_blocks(tokens, top_k, num_experts, 512, "1x32") == round(
        mx.expected_live_blocks(tokens, top_k, num_experts, 512)
    )


@pytest.mark.parametrize(
    ("forward", "match"),
    [
        pytest.param({"block_size": 200}, "positive multiple of 128", id="block_size"),
        pytest.param({"block_size": 0}, "positive multiple of 128", id="zero"),
        # The former routed-only name is gone.
        pytest.param({"routed_block_size": 512}, "unknown keys", id="former_name"),
        pytest.param({"num_static_block": 0}, "at least 1", id="num_static_block"),
    ],
)
def test_tuning_rejects_bad_blocking(forward, match):
    with pytest.raises(ValueError, match=match):
        mx.parse_tuning(json.dumps({"forward": forward}), "1x32")


def test_tuned_blocking_parses_for_the_experts_quant_scheme(monkeypatch):
    # The converter picks the scheme; the tuning is read as the kernels read it.
    schemes = []
    parse_tuning = mx.parse_tuning

    def recording_parse(text, quant_scheme):
        schemes.append(quant_scheme)
        return parse_tuning(text, quant_scheme)

    monkeypatch.setattr(mx, "parse_tuning", recording_parse)
    experts = _experts(8, 16, quant_scheme="wrapX", tuning=_TUNED_BLOCKING)
    assert (experts.block_size, experts.num_static_block) == (384, 2)
    assert schemes and set(schemes) == {"wrapX"}


def test_experts_reject_an_unknown_quant_scheme():
    with pytest.raises(ValueError, match="QuantScheme"):
        _experts(8, 16, quant_scheme="2x16")


def test_experts_reject_the_gate_up_checkpoint_recompute():
    with pytest.raises(ValueError, match="not supported yet"):
        _experts(8, 16, save_gate_up_proj_act=False)


def test_prequantization_needs_the_1x32_scheme():
    with pytest.raises(ValueError, match="quant_scheme='1x32'"):
        mx.resolve_prequant_schedule(True, "wrapX")


def test_schedules_resolve():
    assert mx.resolve_prequant_schedule(True, "1x32") == "before_gather"
    assert mx.resolve_prequant_schedule("before_gather", "1x32") == "before_gather"
    assert mx.resolve_prequant_schedule("after_optimizer", "1x32") == "after_optimizer"
    assert mx.resolve_prequant_schedule(False, "wrapX") is None


def test_an_unknown_schedule_is_rejected():
    with pytest.raises(ValueError, match="not a known schedule"):
        mx.resolve_prequant_schedule("at_init", "1x32")


def _fake_quantize_mx_nki(src, fp8_dtype, k_by_f):
    """Stand-in for the Neuron quantize kernel, implementing the layout it documents:
    ``data[k // 4, r * 4 + k % 4] = src[r, k]``, and one scale row per 32 K."""
    rows, kk = src.shape
    data = src.reshape(rows, kk // 4, 4).permute(1, 0, 2).reshape(kk // 4, rows * 4)
    scales = src.reshape(rows, kk // 32, 32)[:, :, 0].t()
    return data.contiguous(), scales.contiguous()


@pytest.mark.parametrize(("E", "F", "K"), [(3, 5, 32), (8, 192, 4096), (1, 64, 64)])
def test_quantize_experts_puts_expert_e_at_index_e(monkeypatch, E, F, K):
    """One 2D call over [E*F, K], reshaped back so E leads.

    Random bf16 values, which ``quantize_experts`` passes to the op unchanged, so a
    wrong permute shows up as misplaced data rather than merely a wrong shape -- which
    is the whole risk in folding E into the rows.
    """
    seen = {}

    def fake_quantize(src, fp8_dtype, k_by_f):
        seen["shape"] = tuple(src.shape)
        seen["k_by_f"] = k_by_f
        return _fake_quantize_mx_nki(src, fp8_dtype, k_by_f)

    monkeypatch.setattr(
        torch.ops.neuron, "quantize_mx_nki", fake_quantize, raising=False
    )
    w = torch.randn(E, F, K, dtype=torch.bfloat16)

    data, scales = mx.quantize_experts(w)

    # One call, over the folded rows, in F-by-K orientation.
    assert seen["shape"] == (E * F, K)
    assert seen["k_by_f"] is False

    # data[e, k // 4, f * 4 + k % 4] == w[e, f, k]
    want_data = w.reshape(E, F, K // 4, 4).permute(0, 2, 1, 3).reshape(E, K // 4, F * 4)
    # scales[e, k // 32, f] == w[e, f, (k // 32) * 32]
    want_scales = w.reshape(E, F, K // 32, 32)[:, :, :, 0].permute(0, 2, 1)
    assert torch.equal(data, want_data)
    assert torch.equal(scales, want_scales)


def test_quantize_experts_rejects_a_ragged_contraction_dim():
    with pytest.raises(ValueError, match="multiple of 32"):
        mx.quantize_experts(torch.zeros(2, 64, 48, dtype=torch.bfloat16))


@pytest.mark.parametrize("orientations", ["_fwd_orientations", "_bwd_orientations"])
def test_a_gate_up_half_off_the_32_grid_is_rejected(orientations):
    """DeepSeek-V3 16B at TP8: 2*F=352 clears the combined-K check, F=176 does not."""
    E, F, D = 1, 176, 64
    assert (
        2 * F
    ) % mx.MX_BLOCK == 0, "the combined K is what makes this shape sneak by"

    with pytest.raises(ValueError, match="gate/up F=176 must be a multiple of 32"):
        getattr(mx, orientations)(torch.zeros(E, F, 2, D), torch.zeros(E, D, F))


def test_both_gate_up_halves_are_checked():
    """F rides the backward's K and D the forward's, so one check cannot cover both."""
    with pytest.raises(ValueError, match="gate/up D=48 must be a multiple of 32"):
        mx._fwd_orientations(torch.zeros(1, 64, 2, 48), torch.zeros(1, 48, 64))


@pytest.fixture(scope="module")
def fsdp_mesh():
    """An (fsdp, tp) mesh over a fake process group: real DTensors, no real collectives.

    Mirrors the dense path's fixture in ``tests/test_mx_prequant_grad_layout.py``.
    """
    store = FakeStore()
    dist.init_process_group("fake", store=store, rank=0, world_size=4)
    try:
        yield init_device_mesh("cpu", (4, 1), mesh_dim_names=("fsdp", "tp"))
    finally:
        dist.destroy_process_group()


def _raw_experts(mesh, placements, local_shape, global_shape=None):
    """A raw expert parameter as the data-parallel wrapper leaves it in ``_parameters``."""
    return DTensor.from_local(
        torch.empty(local_shape),
        mesh,
        list(placements),
        run_check=False,
        shape=global_shape,
        stride=None if global_shape is None else torch.empty(global_shape).stride(),
    )


def test_expert_dp_plan_rejects_experts_that_do_not_divide_evenly(fsdp_mesh):
    raw = _raw_experts(
        fsdp_mesh, (Shard(0), Replicate()), (2, 64, 32), global_shape=(6, 64, 32)
    )

    with pytest.raises(ValueError, match="divide the expert dim evenly"):
        mx.expert_dp_plan(raw)


def test_expert_dp_plan_rejects_a_shard_on_any_other_dim(fsdp_mesh):
    with pytest.raises(ValueError, match="shard the expert dim"):
        mx.expert_dp_plan(_raw_experts(fsdp_mesh, (Shard(1), Replicate()), (8, 16, 32)))


@pytest.fixture(scope="module")
def replicate_only_mesh(fsdp_mesh):
    """A (dp_replicate, tp) mesh: pure DDP, with no DP axis to gather over."""
    return init_device_mesh("cpu", (4, 1), mesh_dim_names=("dp_replicate", "tp"))


def test_a_replicate_only_mesh_still_reduces_the_expert_gradient(replicate_only_mesh):
    plan = mx.expert_dp_plan(
        _raw_experts(replicate_only_mesh, (Replicate(), Replicate()), (8, 64, 32))
    )

    assert plan is not None
    # Degree 1: nothing is gathered, and _reduce_wgrad skips straight to the all-reduce.
    assert plan.degree == 1
    assert plan.replicate_mesh is not None


def test_the_two_orientations_contract_different_dims():
    """gate/up contracts 2*D in the forward and 2*F in the backward; down the reverse.

    A silent swap here feeds the kernel a correctly shaped encoding of the wrong
    operand, which only shows up as a wrong loss on device.
    """
    E, F, D = 3, 64, 32
    gate_up_EFGD = torch.zeros(E, F, 2, D)
    down_EDF = torch.zeros(E, D, F)

    gate_up_fwd, down_fwd = mx._fwd_orientations(gate_up_EFGD, down_EDF)
    gate_up_bwd, down_bwd = mx._bwd_orientations(gate_up_EFGD, down_EDF)

    assert gate_up_fwd.shape == (E, F, 2 * D)
    assert down_fwd.shape == (E, D, F)
    assert gate_up_bwd.shape == (E, D, 2 * F)
    assert down_bwd.shape == (E, F, D)


def test_the_operand_fields_are_in_the_order_the_refill_writes_them(monkeypatch):
    """``_refill_experts`` indexes positionally, so a reordered field silently
    overwrites one encoding with another."""
    E, F, D = 2, 64, 32
    monkeypatch.setattr(
        torch.ops.neuron, "quantize_mx_nki", _fake_quantize_mx_nki, raising=False
    )
    gate_up_EFGD = torch.randn(E, F, 2, D, dtype=torch.bfloat16)
    down_EDF = torch.randn(E, D, F, dtype=torch.bfloat16)

    encodings = mx._quantize_both_orientations(gate_up_EFGD, down_EDF)
    operands = mx._ExpertOperands(*encodings)

    assert len(encodings) == 8
    assert all(a is b for a, b in zip(operands.tensors(), encodings, strict=True))
    # Each pair's data packs x4 along its own K: 2*D and F forward, 2*F and D backward.
    assert operands.gate_up_data_fwd.shape == (E, 2 * D // mx.MX_INTERLEAVE, F * 4)
    assert operands.down_data_fwd.shape == (E, F // mx.MX_INTERLEAVE, D * 4)
    assert operands.gate_up_data_bwd.shape == (E, 2 * F // mx.MX_INTERLEAVE, D * 4)
    assert operands.down_data_bwd.shape == (E, D // mx.MX_INTERLEAVE, F * 4)


@pytest.mark.parametrize("degree", [1, 2])
def test_the_prequantized_path_routes_gradients_back_to_the_expert_shards(
    monkeypatch, degree
):
    """Autograd checks the backward's return arity and order against the forward's
    inputs, so this catches an argument added on one side only.

    At ``degree`` > 1 the kernel runs over the gathered experts, so its gradient buffers
    must be DP-whole while the parameters stay local shards.
    """
    T, E, F, D = 64, 2, 64, 32
    # Stand-ins for the DP collectives: the gather tiles the shard, the reduce keeps one.
    monkeypatch.setattr(
        mx, "_gather", lambda t, plan, dim=None: torch.cat([t] * plan.degree, dim)
    )
    monkeypatch.setattr(
        mx, "_reduce_wgrad", lambda g, plan: g.chunk(plan.degree, plan.dim)[0]
    )
    block_sizes = []
    live_rows = torch.zeros(1, dtype=torch.int32)

    def fake_tables(scores, top_k, block_size):
        block_sizes.append(block_size)
        return (
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, 1, dtype=torch.int32),
            live_rows,
        )

    monkeypatch.setattr(mx, "routed_block_tables", fake_tables)
    monkeypatch.setattr(mx, "quantize_experts", lambda w: (w.clone(), w.clone()))
    # Each kernel's (num_valid_tokens, num_static_block), the two args before tuning.
    dynamic_args = []

    def fake_fwd_prequantized(x_TD, *args):
        dynamic_args.append(args[-3:-1])
        return x_TD.clone(), x_TD.new_empty(0)

    monkeypatch.setattr(mx, "mxfp8_moe_fwd_prequantized", fake_fwd_prequantized)
    grad_outs = []

    def fake_bwd_prequantized(x_TD, affinities, *args):
        dynamic_args.append(args[-3:-1])
        grad_outs.extend(args[8:12])
        return tuple(torch.ones_like(g) for g in grad_outs)

    monkeypatch.setattr(mx, "mxfp8_moe_bwd_prequantized", fake_bwd_prequantized)
    gate_up_EFGD = torch.randn(E, F, 2, D, requires_grad=True)
    down_EDF = torch.randn(E, D, F, requires_grad=True)

    output_TD = mx.mxfp8_routed_moe_prequantized(
        torch.randn(T, D),
        torch.rand(T, E),
        gate_up_EFGD,
        down_EDF,
        dp_plan=mx._DpPlan(mesh=None, dim=0, degree=degree, local_shape=()),
        operands=None,
        top_k=2,
        quant_scheme="1x32",
        save_gate_up_proj_act=True,
    )
    output_TD.sum().backward()

    # As in mxfp8_routed_moe: blocks sized from the balanced load, and both kernels
    # run the expected live blocks statically and the rest only while they are live.
    block_size = mx.routed_block_size(T, 2, E, "1x32")
    assert block_sizes == [block_size]
    num_static_block = round(mx.expected_live_blocks(T, 2, E, block_size))
    assert len(dynamic_args) == 2
    for num_valid_tokens, static_blocks in dynamic_args:
        assert num_valid_tokens is live_rows
        assert static_blocks == num_static_block
    # Forward-natural, and in the parameters' dtype rather than the kernel's bf16.
    assert gate_up_EFGD.grad.shape == gate_up_EFGD.shape
    assert down_EDF.grad.shape == down_EDF.shape
    assert gate_up_EFGD.grad.dtype == gate_up_EFGD.dtype
    # The kernel gets zeroed gradient buffers in its own layouts, over every expert.
    assert [tuple(g.shape) for g in grad_outs] == [
        (T, D),
        (T * E, 1),
        (E * degree, D, 2, F),
        (E * degree, F, D),
    ]
    assert all(not g.any() for g in grad_outs)


def test_experts_run_several_local_experts_in_one_kernel(monkeypatch):
    captured = {}

    def fake_fwd(
        x_RD, affinities_ER1, gate_up_EFGD, down_EDF, tpti, bte, **kernel_args
    ):
        captured["offsets"] = kernel_args.pop("token_offset").tolist()
        captured["live"] = kernel_args.pop("num_valid_tokens").tolist()
        captured["kernel_args"] = kernel_args
        captured["tables"] = (tpti.shape, bte.shape)
        captured["owned_rows"] = affinities_ER1.sum(dim=(1, 2)).tolist()
        output_RD = torch.zeros_like(x_RD)
        for e in range(gate_up_EFGD.shape[0]):
            output_RD += affinities_ER1[e] * _swiglu(
                x_RD,
                gate_up_EFGD[e : e + 1, :, 0],
                gate_up_EFGD[e : e + 1, :, 1],
                down_EDF[e : e + 1],
            )
        return output_RD, x_RD.new_empty(0)

    monkeypatch.setattr(mx_experts, "mxfp8_moe_fwd", fake_fwd)
    experts = _experts(8, 16, num_experts=2, quant_scheme="wrapX")
    x_RD = torch.randn(1024, 8, dtype=torch.bfloat16)

    # 812 rows received: the last count, 724, carries the 212 rows of unused capacity.
    # A balanced load of 256 rows per expert: 256-row blocks, one static.
    output_RD = experts._experts_forward(
        x_RD,
        torch.tensor([300, 724]),
        torch.tensor([812], dtype=torch.int32),
        256,
    )

    assert captured["kernel_args"] == {
        "block_size": 256,
        "quant_scheme": "wrapX",
        "save_gate_up_proj_act": True,
        "routed": False,
        "num_static_block": 1,
        "tuning": None,
    }
    assert captured["offsets"] == [0, 300]
    assert captured["live"] == [300, 512]
    assert captured["tables"] == ((1,), (1, 1))
    assert captured["owned_rows"] == [300, 512]
    w1_EFD, w3_EFD, w2_EDF = (
        w.bfloat16() for w in (experts.w1_EFD, experts.w3_EFD, experts.w2_EDF)
    )
    expected_RD = torch.zeros_like(x_RD)
    for e, (start, end) in enumerate([(0, 300), (300, 812)]):
        expected_RD[start:end] = _swiglu(
            x_RD[start:end], w1_EFD[e : e + 1], w3_EFD[e : e + 1], w2_EDF[e : e + 1]
        )
    torch.testing.assert_close(output_RD, expected_RD)

    # Without neuron_ep's counts, e.g. under local dispatch.
    with pytest.raises(NotImplementedError, match="after neuron_ep dispatch"):
        experts._experts_forward(x_RD, torch.tensor([300, 724]))


def test_dense_ops_give_the_kernels_one_window_per_expert(monkeypatch):
    captured = {}

    def fake_kernel(direction):
        def kernel(*tensors, config, **kernel_args):
            captured[direction] = {
                "tensors": tensors,
                "config": config,
                "kernel_args": kernel_args,
            }
            if direction == "fwd":
                return tensors[0].clone(), tensors[0].new_empty(0)
            return tuple(t.clone() for t in tensors[:4])

        return {mx.LNC: kernel}

    monkeypatch.setattr(mx, "wrapped_fwd", fake_kernel("fwd"))
    monkeypatch.setattr(mx, "wrapped_bwd", fake_kernel("bwd"))
    E, R, D, F = 2, 1024, 8, 16
    x_RD, affinities_ER1 = torch.zeros(R, D), torch.ones(E, R, 1)
    gate_up_EFGD, down_EDF = torch.zeros(E, F, 2, D), torch.zeros(E, D, F)
    offsets_E = torch.tensor([0, 300], dtype=torch.int32)
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    window = {"num_static_block": 2, "token_offset": offsets_E}
    mx.mxfp8_moe_fwd(
        x_RD,
        affinities_ER1,
        gate_up_EFGD,
        down_EDF,
        *tables,
        512,
        "1x32",
        True,
        False,
        **window,
    )
    checkpoint = torch.zeros(E, R // 512, 2, 512, F)
    mx.mxfp8_moe_bwd(
        x_RD,
        affinities_ER1,
        gate_up_EFGD,
        down_EDF,
        checkpoint,
        *tables,
        x_RD,
        None,
        None,
        None,
        None,
        512,
        "1x32",
        False,
        **window,
    )

    for direction in ("fwd", "bwd"):
        call = captured[direction]
        assert call["kernel_args"]["token_offset"].tolist() == [0, 300]
        assert call["kernel_args"]["block_size"] == 512
        assert call["config"].num_static_block == 2
        assert call["config"].execution_mode.is_dense
        # [E, R, 1] ownership, not flattened, with several experts' windows.
        assert tuple(call["tensors"][1].shape) == (E, R, 1)
    assert captured["bwd"]["kernel_args"]["gate_up_proj_act_checkpoint_T"] is checkpoint


def test_routed_moe_with_biases_also_runs_the_dynamic_block_loop(monkeypatch):
    captured = {}
    live_rows = torch.zeros(1, dtype=torch.int32)
    monkeypatch.setattr(
        mx,
        "routed_block_tables",
        lambda scores, top_k, block_size: (
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, 1, dtype=torch.int32),
            live_rows,
        ),
    )

    def fake_fwd(x_TD, *args, **kernel_args):
        captured.update(kernel_args)
        return x_TD.clone(), x_TD.new_empty(0)

    monkeypatch.setattr(mx, "mxfp8_moe_fwd", fake_fwd)
    gate_up_bias_EGF = torch.zeros(4, 2, 16, dtype=torch.bfloat16)
    down_bias_ED = torch.zeros(4, 8, dtype=torch.bfloat16)
    mx.mxfp8_routed_moe(
        torch.randn(64, 8),
        torch.rand(64, 4),
        torch.zeros(4, 16, 2, 8, dtype=torch.bfloat16),
        torch.zeros(4, 8, 16, dtype=torch.bfloat16),
        top_k=2,
        quant_scheme="1x32",
        save_gate_up_proj_act=True,
        gate_up_bias_EGF=gate_up_bias_EGF,
        down_bias_ED=down_bias_ED,
    )

    assert captured["gate_up_bias_EGF"] is gate_up_bias_EGF
    assert captured["down_bias_ED"] is down_bias_ED
    assert captured["num_valid_tokens"] is live_rows
    assert captured["num_static_block"] == 4


def test_routed_moe_passes_block_tables_and_its_kernel_config(monkeypatch):
    captured = {}
    tables = (
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, 1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
    )

    def fake_block_tables(masked_scores_TE, top_k, block_size):
        captured["tables_args"] = (masked_scores_TE.requires_grad, top_k, block_size)
        return tables

    def fake_fwd(x_TD, scores_TE, gate_up_EFGD, down_EDF, tpti, bte, **kernel_args):
        captured["kernel_args"] = kernel_args
        captured["tables"] = (tpti, bte)
        captured["dtypes"] = {x_TD.dtype, scores_TE.dtype}
        return x_TD.clone(), x_TD.new_empty(0)

    monkeypatch.setattr(mx, "routed_block_tables", fake_block_tables)
    monkeypatch.setattr(mx, "mxfp8_moe_fwd", fake_fwd)
    x_TD = torch.randn(64, 8)
    masked_scores_TE = torch.rand(64, 4).requires_grad_(True)

    output_TD = mx.mxfp8_routed_moe(
        x_TD,
        masked_scores_TE,
        torch.zeros(4, 16, 2, 8, dtype=torch.bfloat16),
        torch.zeros(4, 8, 16, dtype=torch.bfloat16),
        top_k=2,
        quant_scheme="wrapX",
        save_gate_up_proj_act=True,
    )

    # 64 tokens x top-2 over 4 experts: 32 per expert balanced, so the smallest block.
    assert captured["tables_args"] == (False, 2, 256)
    assert all(a is b for a, b in zip(captured["tables"], tables[:2], strict=True))
    # The live rows bound the dynamic block loop; balanced experts fill one block
    # each, the static prefix.
    assert captured["kernel_args"].pop("num_valid_tokens") is tables[2]
    assert captured["kernel_args"].pop("num_static_block") == 4
    assert captured["kernel_args"] == {
        "block_size": 256,
        "quant_scheme": "wrapX",
        "save_gate_up_proj_act": True,
        "routed": True,
        # No biases, SiLU and no clamps unless the caller asks for them.
        "gate_up_bias_EGF": None,
        "down_bias_ED": None,
        "activation": "silu",
        "gate_clamp_upper": None,
        "up_clamp_lower": None,
        "up_clamp_upper": None,
        "tuning": None,
    }
    assert captured["dtypes"] == {torch.bfloat16}
    assert output_TD.dtype == x_TD.dtype


@pytest.mark.parametrize(
    ("tokens", "top_k", "num_experts", "block_size"),
    [
        # Half of the balanced load T * top_k / E.
        pytest.param(16384, 8, 128, 512, id="qwen3_30b_tp4"),
        pytest.param(8192, 8, 128, 256, id="half_load_256"),
        pytest.param(16384, 4, 32, 1024, id="half_load_1024"),
        # Snapped to the nearest power of two on a log scale, within 256..4096.
        pytest.param(12288, 8, 128, 512, id="half_load_384"),
        pytest.param(4096, 8, 128, 256, id="floor"),
        pytest.param(65536, 8, 16, 4096, id="cap"),
    ],
)
def test_routed_block_size_is_half_the_balanced_expert_load(
    tokens, top_k, num_experts, block_size
):
    assert mx.routed_block_size(tokens, top_k, num_experts, "1x32") == block_size


def test_expected_live_blocks_under_balanced_routing():
    # Two experts, one pick per token: n ~ Binomial(4, 1/2) tokens each. Two-row
    # blocks give one block for n <= 2 (11/16) and two for n >= 3 (5/16).
    assert mx.expected_live_blocks(4, 1, 2, 2) == pytest.approx(2 * (11 + 2 * 5) / 16)
    # Every expert gets every token.
    assert mx.expected_live_blocks(1000, 4, 4, 256) == 4 * 4
    # Qwen3-30B-A3B TP4: the balanced load of 1024 tokens sits on a block boundary,
    # so about half the experts need a third block, well above the 256 balanced ones.
    assert mx.expected_live_blocks(16384, 8, 128, 512) == pytest.approx(
        318.936, abs=1e-3
    )


@pytest.mark.parametrize(
    ("tokens", "top_k", "num_experts", "block_size"),
    [
        pytest.param(16384, 8, 128, 512, id="qwen3_30b_tp4"),
        pytest.param(8192, 4, 32, 512, id="gpt_oss_tp2"),
        # About one token per expert: the window starts at zero tokens.
        pytest.param(256, 1, 256, 256, id="sparse"),
    ],
)
def test_expected_live_blocks_matches_the_full_binomial_sum(
    tokens, top_k, num_experts, block_size
):
    # expected_live_blocks sums only the counts near the mean; this sums all of them.
    p = top_k / num_experts
    full = sum(
        math.exp(
            math.lgamma(tokens + 1)
            - math.lgamma(n + 1)
            - math.lgamma(tokens - n + 1)
            + n * math.log(p)
            + (tokens - n) * math.log1p(-p)
        )
        * max(1, -(-n // block_size))
        for n in range(tokens + 1)
    )
    assert mx.expected_live_blocks(
        tokens, top_k, num_experts, block_size
    ) == pytest.approx(num_experts * full, rel=1e-12)


@pytest.mark.parametrize(
    ("swiglu_args", "activation_type", "clamps"),
    [
        pytest.param(
            (False, "silu", None, None, None),
            mx.ActFnType.SiLU,
            (None, None, None, None),
            id="silu",
        ),
        pytest.param(
            (True, "swish", 7.0, -6.0, 8.0),
            mx.ActFnType.Swish,
            (-6.0, 8.0, None, 7.0),
            id="gpt_oss",
        ),
    ],
)
def test_kernel_configs_take_the_bias_activation_and_clamps(
    swiglu_args, activation_type, clamps
):
    fields = mx._swiglu_fields(*swiglu_args)
    for config in (
        mx._fwd_config(True, "1x32", True, fields),
        mx._bwd_config(True, "1x32", fields),
    ):
        assert config.bias is swiglu_args[0]
        assert config.activation_type == activation_type
        limits = config.clamp_limits
        assert (
            limits.linear_clamp_lower_limit,
            limits.linear_clamp_upper_limit,
            limits.non_linear_clamp_lower_limit,
            limits.non_linear_clamp_upper_limit,
        ) == clamps


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("quant_scheme", ["1x32", "wrapX"])
def test_backward_config_reads_forward_natural_weights(routed, quant_scheme):
    # With D == F the kernel's shape checks can't tell the orientations apart.
    fields = mx._swiglu_fields(False, "silu", None, None, None)
    config = mx._bwd_config(routed, quant_scheme, fields)
    for weight_td in (config.gate_up_weight_td, config.down_weight_td):
        assert weight_td.orientation == mx.TensorOrientation.K_BY_F
        assert weight_td.quant_scheme == mx.QuantScheme(quant_scheme)


def test_the_prequantized_ops_run_without_biases_or_clamps():
    """``_no_swiglu_fields`` is SiLU with no biases and no clamps, in both
    directions: the pre-quantized ops take none of them."""
    for config in (
        mx._fwd_config(True, "1x32", True, mx._no_swiglu_fields()),
        mx._bwd_config(True, "1x32", mx._no_swiglu_fields()),
    ):
        assert config.bias is False
        assert config.activation_type == mx.ActFnType.SiLU
        limits = config.clamp_limits
        assert limits.non_linear_clamp_upper_limit is None
        assert limits.linear_clamp_lower_limit is None
        assert limits.linear_clamp_upper_limit is None


@pytest.mark.parametrize("backward_natural", [False, True])
def test_backward_reads_the_weights_in_their_layout(monkeypatch, backward_natural):
    # Qwen3 and GPT-OSS pass permuted views of backward-natural parameters; DeepSeek-V3
    # and the dense experts stack forward-natural ones. Neither may be copied.
    captured = {}

    def fake_bwd(*tensors, config, **kernel_args):
        captured["weights"] = tensors[2:4]
        captured["config"] = config
        captured["kernel_args"] = kernel_args
        return tuple(torch.zeros(1) for _ in range(4))

    monkeypatch.setattr(mx, "wrapped_bwd", {mx.LNC: fake_bwd})
    if backward_natural:
        gate_up_EDGF, down_EFD = torch.zeros(2, 8, 2, 16), torch.zeros(2, 16, 8)
        gate_up_EFGD = gate_up_EDGF.permute(0, 3, 2, 1)
        down_EDF = down_EFD.transpose(1, 2)
        expected = (gate_up_EDGF, down_EFD)
        orientation = mx.TensorOrientation.F_BY_K
    else:
        gate_up_EFGD, down_EDF = torch.zeros(2, 16, 2, 8), torch.zeros(2, 8, 16)
        expected = (gate_up_EFGD, down_EDF)
        orientation = mx.TensorOrientation.K_BY_F
    x_TD = torch.zeros(512, 8)
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    grad_outs = (
        torch.zeros(512, 8),
        torch.zeros(1024, 1),
        torch.zeros(2, 8, 2, 16),
        torch.zeros(2, 16, 8),
    )
    mx.mxfp8_moe_bwd(
        x_TD,
        torch.ones(512, 1),
        gate_up_EFGD,
        down_EDF,
        x_TD,
        *tables,
        x_TD,
        *grad_outs,
        block_size=256,
        quant_scheme="1x32",
        routed=True,
    )

    for weight, original in zip(captured["weights"], expected, strict=True):
        assert weight.data_ptr() == original.data_ptr() and weight.is_contiguous()
        assert weight.shape == original.shape
    for weight_td in (
        captured["config"].gate_up_weight_td,
        captured["config"].down_weight_td,
    ):
        assert weight_td.orientation == orientation
    # The kernel writes into the caller's zeroed gradient buffers and skips its own zeroing.
    names = (
        "hidden_states",
        "expert_affinities_masked",
        "gate_up_proj_weight",
        "down_proj_weight",
    )
    passed = [captured["kernel_args"][f"{name}_grad_out"] for name in names]
    assert [g.data_ptr() for g in passed] == [g.data_ptr() for g in grad_outs]
    assert captured["config"].skip_grad_initialization


def _capture_bwd_kernel(monkeypatch, n_grads):
    captured = {}

    def fake_bwd(*tensors, config, **kernel_args):
        captured.update(config=config, kernel_args=kernel_args)
        return tuple(torch.zeros(1) for _ in range(n_grads))

    monkeypatch.setattr(mx, "wrapped_bwd", {mx.LNC: fake_bwd})
    return captured


def test_backward_hands_the_kernel_zeroed_bias_gradient_buffers(monkeypatch):
    # With biases the kernel's zeroing would cover the bias gradients too.
    captured = _capture_bwd_kernel(monkeypatch, 6)
    E, D, F = 2, 8, 16
    x_TD = torch.zeros(512, D)
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    bias_outs = (torch.zeros(E, 2, F), torch.zeros(E, D))
    mx.mxfp8_moe_bwd(
        x_TD,
        torch.ones(512, 1),
        torch.zeros(E, F, 2, D),
        torch.zeros(E, D, F),
        x_TD,
        *tables,
        x_TD,
        *mx._zeroed_grad_buffers(x_TD, torch.ones(512, 1), E, D, F),
        block_size=256,
        quant_scheme="1x32",
        routed=True,
        down_bias_ED=torch.zeros(E, D),
        grad_gate_up_bias_out_EGF=bias_outs[0],
        grad_down_bias_out_ED=bias_outs[1],
    )
    kernel_args = captured["kernel_args"]
    passed = (
        kernel_args["gate_and_up_proj_bias_grad_out"],
        kernel_args["down_proj_bias_grad_out"],
    )
    assert [g.data_ptr() for g in passed] == [g.data_ptr() for g in bias_outs]
    assert captured["config"].bias and captured["config"].skip_grad_initialization


def test_the_prequantized_backward_takes_zeroed_gradient_buffers(monkeypatch):
    captured = _capture_bwd_kernel(monkeypatch, 4)
    E, D, F = 2, 8, 16
    x_TD, affinities_TE = torch.zeros(512, D), torch.ones(512, 1)
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    grad_outs = mx._zeroed_grad_buffers(x_TD, affinities_TE, E, D, F)
    encodings = (torch.zeros(1),) * 4
    mx.mxfp8_moe_bwd_prequantized(
        x_TD,
        affinities_TE,
        *encodings,
        x_TD,
        *tables,
        x_TD,
        *grad_outs,
        256,
        "1x32",
        True,
    )
    names = (
        "hidden_states",
        "expert_affinities_masked",
        "gate_up_proj_weight",
        "down_proj_weight",
    )
    passed = [captured["kernel_args"][f"{name}_grad_out"] for name in names]
    assert [g.data_ptr() for g in passed] == [g.data_ptr() for g in grad_outs]
    assert captured["config"].skip_grad_initialization


def test_the_prequantized_ops_hand_the_kernels_the_live_rows_and_static_prefix(
    monkeypatch,
):
    captured_bwd = _capture_bwd_kernel(monkeypatch, 4)
    captured_fwd = {}

    def fake_fwd(*tensors, config, **kernel_args):
        captured_fwd.update(config=config, kernel_args=kernel_args)
        return tensors[0].clone(), tensors[0].new_empty(0)

    monkeypatch.setattr(mx, "wrapped_fwd", {mx.LNC: fake_fwd})
    E, D, F = 2, 8, 16
    x_TD, affinities_TE = torch.zeros(512, D), torch.ones(512, 1)
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    encodings = (torch.zeros(1),) * 4
    live_rows = torch.zeros(1, dtype=torch.int32)
    dynamic = {"num_valid_tokens": live_rows, "num_static_block": 3}
    mx.mxfp8_moe_fwd_prequantized(
        x_TD, affinities_TE, *encodings, *tables, 256, "1x32", True, True, **dynamic
    )
    mx.mxfp8_moe_bwd_prequantized(
        x_TD,
        affinities_TE,
        *encodings,
        x_TD,
        *tables,
        x_TD,
        *mx._zeroed_grad_buffers(x_TD, affinities_TE, E, D, F),
        256,
        "1x32",
        True,
        **dynamic,
    )
    for captured in (captured_fwd, captured_bwd):
        assert captured["kernel_args"]["num_valid_tokens"] is live_rows
        assert captured["config"].num_static_block == 3


def test_the_fused_forward_needs_the_gate_up_checkpoint():
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    with pytest.raises(AssertionError, match="gate/up checkpoint"):
        mx.mxfp8_moe_fwd(
            torch.zeros(512, 8),
            torch.ones(512, 1),
            torch.zeros(1, 16, 2, 8),
            torch.zeros(1, 8, 16),
            *tables,
            block_size=256,
            quant_scheme="1x32",
            save_gate_up_proj_act=False,
            routed=False,
        )


def _tuning(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


# gate/up is set per size, down is not.
_TUNING = _tuning(
    {
        "forward": {
            "gate_up_block_configs": {"1024": {"TILES_IN_BLOCK_M": 2}},
            "reuse_spilled_weights": False,
        },
        "backward": {
            "phase1_block_configs": {"512": {"TILES_IN_BLOCK_M": 1}},
            "pe_transpose_only": True,
            "phase3_transpose_mode": "dma",
        },
    }
)


def _fwd_tuning():
    return mx.parse_tuning(_TUNING, "wrapX")[0]


def _bwd_tuning():
    return mx.parse_tuning(_TUNING, "wrapX")[1]


@pytest.mark.parametrize(
    ("tuning_cls", "config_cls"),
    [
        (mx.MXFP8MoEFwdTuning, mx.MXFP8MOEFwdConfig),
        (mx.MXFP8MoEBwdTuning, mx.MXFP8MOEBwdConfig),
    ],
)
def test_tunings_name_only_kernel_config_fields(tuning_cls, config_cls):
    # Less the fields TorchTitan Neuron reads itself, block_size and num_static_block.
    names = {f.name for f in dataclasses.fields(tuning_cls)}
    assert names - mx._NOT_KERNEL_CONFIG_FIELDS <= {
        f.name for f in dataclasses.fields(config_cls)
    }


def test_kernel_configs_apply_the_tuning_under_the_owned_fields():
    fields = mx._swiglu_fields(False, "silu", None, None, None)
    fwd = mx._fwd_config(False, "wrapX", True, fields, 3, _fwd_tuning())
    assert fwd.gate_up_block_configs == _fwd_tuning().gate_up_block_configs
    assert fwd.reuse_spilled_weights is False
    assert fwd.num_static_block == 3
    assert fwd.execution_mode == mx.ExecutionMode.DENSE_MOE
    # An unset tuning field keeps the kernel's choice.
    assert fwd.fast_dma_transpose == mx.MXFP8MOEFwdConfig().fast_dma_transpose
    # A phase set per size gets no every-size preset; the other keeps wrapX's.
    assert fwd.gate_up_config is None
    assert fwd.down_config.quant_scheme == mx.QuantScheme.WRAPX
    untuned = mx._fwd_config(False, "wrapX", True, fields)
    assert untuned.gate_up_config.quant_scheme == mx.QuantScheme.WRAPX
    bwd = mx._bwd_config(False, "wrapX", fields, None, _bwd_tuning())
    assert bwd.phase1_block_configs == _bwd_tuning().phase1_block_configs
    assert bwd.phase1_config is None
    assert bwd.phase2_config.quant_scheme == mx.QuantScheme.WRAPX
    assert bwd.pe_transpose_only is True
    assert bwd.phase3_transpose_mode == mx.TransposeMode.DMA
    assert bwd.phase4_transpose_mode is None
    assert bwd.gate_up_weight_td.orientation == mx.TensorOrientation.K_BY_F
    # Routed experts keep weight reuse off and take the kernels' fast DGT default.
    routed = mx._fwd_config(True, "1x32", True, fields)
    assert routed.reuse_spilled_weights is False
    assert routed.fast_dma_transpose == mx.MXFP8MOEFwdConfig().fast_dma_transpose
    routed_bwd = mx._bwd_config(True, "1x32", fields)
    assert routed_bwd.fast_dma_transpose == mx.MXFP8MOEBwdConfig().fast_dma_transpose


def test_experts_pass_their_tuning_text(monkeypatch):
    captured = {}

    def fake_fwd(x_RD, *tensors, tuning, **kernel_args):
        captured["tuning"] = tuning
        return x_RD.clone(), x_RD.new_empty(0)

    monkeypatch.setattr(mx_experts, "mxfp8_moe_fwd", fake_fwd)
    experts = _experts(8, 16, quant_scheme="wrapX", tuning=_TUNING)
    experts._experts_forward(
        torch.randn(1024, 8, dtype=torch.bfloat16), torch.tensor([1024])
    )

    # The op gets the text itself: every layer passes the same argument.
    assert captured["tuning"] == _TUNING


def test_kernel_op_parses_the_tuning_text_itself(monkeypatch):
    # As in a process that never built the experts (e.g. a compile worker).
    mx.parse_tuning.cache_clear()
    monkeypatch.setattr(mx, "_REPORTED_TUNINGS", set())
    captured = {}

    def fake_kernel(*tensors, config, **kernel_args):
        captured["config"] = config
        return tensors[0].clone(), tensors[0].new_empty(0)

    monkeypatch.setattr(mx, "wrapped_fwd", {mx.LNC: fake_kernel})
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    mx.mxfp8_moe_fwd(
        torch.zeros(2048, 8),
        torch.ones(2048, 1),
        torch.zeros(1, 16, 2, 8),
        torch.zeros(1, 8, 16),
        *tables,
        block_size=1024,
        quant_scheme="wrapX",
        save_gate_up_proj_act=True,
        routed=False,
        tuning=_TUNING,
    )

    assert (
        captured["config"].gate_up_block_configs == _fwd_tuning().gate_up_block_configs
    )
    assert captured["config"].reuse_spilled_weights is False


@pytest.mark.parametrize(
    ("dynamic", "routed", "unused"),
    [
        # Static blocks all run 1024 rows.
        pytest.param(False, False, [256], id="static"),
        # A dense dynamic loop's last block may run 256 or 512 rows.
        pytest.param(True, False, [], id="dense_dynamic"),
        # Routed live rows are whole blocks, so no routed block is shortened.
        pytest.param(True, True, [256], id="routed_dynamic"),
    ],
)
def test_kernel_ops_warn_about_tuned_sizes_no_block_runs(
    monkeypatch, caplog, dynamic, routed, unused
):
    monkeypatch.setattr(mx, "_REPORTED_TUNINGS", set())
    spec = {"forward": {"gate_up_block_configs": {"1024": {}, "256": {}}}}
    fwd_tuning, _ = mx.parse_tuning(_tuning(spec), "1x32")

    with caplog.at_level("INFO"):
        mx._report_tuning("forward", fwd_tuning, 1024, dynamic, routed)
        # Each report is logged once.
        mx._report_tuning("forward", fwd_tuning, 1024, dynamic, routed)

    infos = [r for r in caplog.records if r.levelname == "INFO"]
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(infos) == 1 and "gate_up_block_configs" in infos[0].getMessage()
    assert len(warnings) == len([unused] if unused else [])
    if unused:
        assert f"no block runs {unused} rows" in warnings[0].getMessage()


@pytest.mark.parametrize(
    ("kernel_config", "match"),
    [
        pytest.param(
            {
                "routed": True,
                "tuning": _tuning({"forward": {"reuse_spilled_weights": True}}),
            },
            "dense experts only",
            id="routed_fwd_dense_only",
        ),
        pytest.param(
            {
                "routed": True,
                "tuning": _tuning({"backward": {"down_weight_swizzle_mode": "pe"}}),
            },
            "must be DGT",
            id="routed_wrapx_pe_weights",
        ),
    ],
)
def test_kernel_config_rejects_tunings_that_conflict_with_owned_fields(
    kernel_config, match
):
    with pytest.raises(ValueError, match=match):
        mx.check_kernel_config("wrapX", **kernel_config)


def test_kernel_config_accepts_allowed_tunings():
    mx.check_kernel_config("wrapX", tuning=_TUNING)
    # Routed experts tune fast DGT as dense ones do.
    mx.check_kernel_config(
        "wrapX",
        routed=True,
        tuning=_tuning(
            {
                "forward": {"fast_dma_transpose": False},
                "backward": {"fast_dma_transpose": True},
            }
        ),
    )
    mx.check_kernel_config(
        "wrapX",
        routed=True,
        tuning=_tuning(
            {"backward": {"down_weight_swizzle_mode": mx.SwizzleMode.DGT.value}}
        ),
    )


_TUNING_JSON = {
    "forward": {
        "reuse_spilled_weights": False,
        "gate_up_block_configs": {
            "2048": {"TILES_IN_BLOCK_M": 2, "block_loop_order": "nmk"},
            "1024": {"TILES_IN_BLOCK_M": 1},
        },
        "down_block_configs": {"512": {"tile_n": 256}},
    },
    "backward": {
        "phase3_transpose_mode": "dma",
        "output_grad_swizzle_mode": "pe",
        "phase1_block_configs": {
            "1024": {"tile_n": 512, "spill_reload": False, "psum_copy_in_ratio": 0}
        },
    },
}


def _tuning_file(tmp_path, spec) -> str:
    path = tmp_path / "tuning.json"
    path.write_text(json.dumps(spec, indent=2))
    return str(path)


def test_read_tuning_reads_the_tunable_fields(tmp_path):
    text = mx.read_tuning(_tuning_file(tmp_path, _TUNING_JSON), "wrapX")
    # Canonical text: key order and layout don't change it.
    assert text == _tuning(_TUNING_JSON)
    fwd, bwd = mx.parse_tuning(text, "wrapX")

    assert fwd.reuse_spilled_weights is False and fwd.fast_dma_transpose is None
    # Each phase has its own sizes.
    assert sorted(e.block_size for e in fwd.gate_up_block_configs) == [1024, 2048]
    assert [e.block_size for e in fwd.down_block_configs] == [512]
    assert fwd.down_block_configs[0].config.tile_n == 256
    phase = next(e.config for e in fwd.gate_up_block_configs if e.block_size == 2048)
    # The kernels fill the shape; the experts' scheme applies.
    assert (phase.M, phase.K, phase.N) == (0, 0, 0)
    assert phase.quant_scheme == mx.QuantScheme.WRAPX
    assert phase.TILES_IN_BLOCK_M == 2 and phase.block_loop_order == mx.LoopOrder.NMK
    # Unset fields: the kernels' default phase, tiles generated.
    assert phase.spill_reload and phase.enable_scale_packing and phase.tile_n is None
    assert bwd.phase3_transpose_mode == mx.TransposeMode.DMA
    assert bwd.output_grad_swizzle_mode == mx.SwizzleMode.PE
    assert bwd.phase2_block_configs == ()
    phase1 = bwd.phase1_block_configs[0].config
    assert phase1.tile_n == 512 and phase1.spill_reload is False
    assert phase1.psum_copy_in_ratio == 0.0
    mx.check_kernel_config("wrapX", tuning=text)


def test_read_tuning_takes_either_direction(tmp_path):
    text = mx.read_tuning(_tuning_file(tmp_path, {}), "1x32")
    assert mx.parse_tuning(text, "1x32") == (None, None)
    spec = {"backward": {"pe_transpose_only": True}}
    fwd, bwd = mx.parse_tuning(
        mx.read_tuning(_tuning_file(tmp_path, spec), "1x32"), "1x32"
    )
    assert fwd is None
    assert bwd == mx.MXFP8MoEBwdTuning(pe_transpose_only=True)


def _forward_phase(**fields):
    return {"forward": {"gate_up_block_configs": {"512": fields}}}


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        pytest.param({"fwd": {}}, r"unknown keys \['fwd'\]", id="direction"),
        pytest.param(
            {"forward": {"execution_mode": "routed_moe"}},
            r"unknown keys \['execution_mode'\]",
            id="owned_field",
        ),
        pytest.param(
            _forward_phase(quant_scheme="1x32"),
            r"unknown keys \['quant_scheme'\]",
            id="phase_quant_scheme",
        ),
        pytest.param(_forward_phase(M=512), r"unknown keys \['M'\]", id="phase_shape"),
        pytest.param(
            {"forward": {"phase1_block_configs": {"512": {}}}},
            r"unknown keys \['phase1_block_configs'\]",
            id="backward_phase_in_forward",
        ),
        pytest.param(
            {"forward": {"down_block_configs": {"B": {}}}},
            "positive integers",
            id="block_size",
        ),
        pytest.param(
            {"forward": {"down_block_configs": [{"tile_n": 256}]}},
            "down_block_configs must be a JSON object",
            id="block_list",
        ),
        pytest.param(
            _forward_phase(TILES_IN_BLOCK_M=True),
            "must be of type int",
            id="bool_tiles",
        ),
        pytest.param(
            {"backward": {"phase3_transpose_mode": "DMA"}},
            r"must be one of \['nc', 'dma'\]",
            id="enum_value",
        ),
        pytest.param(
            {"backward": {"pe_transpose_only": "yes"}},
            "must be of type bool",
            id="bool_flag",
        ),
    ],
)
def test_read_tuning_rejects_what_it_does_not_own(tmp_path, spec, match):
    with pytest.raises(ValueError, match=match):
        mx.read_tuning(_tuning_file(tmp_path, spec), "1x32")


def test_read_tuning_rejects_repeated_keys(tmp_path):
    path = tmp_path / "tuning.json"
    path.write_text(
        '{"backward": {"pe_transpose_only": true, "pe_transpose_only": false}}'
    )
    with pytest.raises(ValueError, match=r"repeats keys \['pe_transpose_only'\]"):
        mx.read_tuning(str(path), "1x32")


@pytest.mark.parametrize("routed", [True, False], ids=["routed", "dense"])
def test_backward_runs_with_the_forward_tuning(monkeypatch, routed):
    captured = {}
    x_TD, affinities_TE = torch.zeros(4, 8), torch.ones(4, 1)
    gate_up_EFGD, down_EDF = torch.zeros(1, 16, 2, 8), torch.zeros(1, 8, 16)
    tables = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32))
    # Every mxfp8_moe_fwd input, in order: tensors, kernel args, biases, SwiGLU args,
    # the dynamic loop, the tuning, then the experts' windows.
    inputs = (x_TD, affinities_TE, gate_up_EFGD, down_EDF, *tables)
    inputs += (256, "1x32", True, routed, None, None, "silu", None, None, None)
    inputs += (None, None, _TUNING, None)

    def fake_bwd(*args, token_offset=None):
        captured["tuning"] = args[-1]
        captured["token_offset"] = token_offset
        captured["grad_outs"] = args[8:12]
        grads = (x_TD, affinities_TE, torch.zeros(1, 8, 2, 16), torch.zeros(1, 16, 8))
        return (*grads, x_TD.new_empty(0), x_TD.new_empty(0))

    monkeypatch.setattr(mx, "mxfp8_moe_bwd", fake_bwd)
    ctx = SimpleNamespace(save_for_backward=lambda *t: setattr(ctx, "saved_tensors", t))
    mx._setup_context(ctx, inputs, (x_TD, torch.zeros(1)))
    grads = mx._backward(ctx, x_TD, None)

    assert captured["tuning"] == _TUNING
    assert captured["token_offset"] is None
    if routed:
        # Zeroed gradient buffers in the kernel's layouts, so it can skip its own zeroing.
        shapes = [tuple(g.shape) for g in captured["grad_outs"]]
        assert shapes == [(4, 8), (4, 1), (1, 8, 2, 16), (1, 16, 8)]
        assert all(not g.any() for g in captured["grad_outs"])
    else:
        # Dense blocks initialize every gradient, so the kernel allocates them.
        assert captured["grad_outs"] == (None,) * 4
    # One gradient slot per op input.
    schema = torch.ops.neuron_moe.mxfp8_moe_fwd.default._schema
    assert len(grads) == len(inputs) == len(schema.arguments)


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"), reason="requires a real Neuron trn3 device"
)
@pytest.mark.parametrize(
    ("rows", "valid_rows", "num_balanced_rows"),
    [
        pytest.param(10240, 5000, None, id="static"),
        # A balanced load of 4096 rows: two static 2048-row blocks, then a 1024-row
        # tail; the last two blocks never run.
        pytest.param(10240, 5000, 4096, id="dynamic"),
        # 6000 balanced rows: three 3072-row blocks, two static, then a 1536-row tail.
        pytest.param(9216, 7000, 6000, id="dynamic_b3072"),
    ],
)
@pytest.mark.parametrize("kernel_config", KERNEL_CONFIGS)
def test_mxfp8_experts_track_fp32_reference_on_trn3(
    kernel_config, rows, valid_rows, num_balanced_rows
):
    # Kernel-valid shapes: dims multiples of 128, two or more blocks of rows.
    # Padding rows are zero, as neuron_ep delivers them.
    dim, hidden_dim = 1024, 512
    torch.manual_seed(0)
    experts = _experts(dim, hidden_dim, **kernel_config)
    weights_ref = [
        w.detach().bfloat16().float().requires_grad_(True)
        for w in (experts.w1_EFD, experts.w3_EFD, experts.w2_EDF)
    ]
    experts = experts.to("neuron")
    x_RD = torch.randn(rows, dim, dtype=torch.bfloat16)
    x_RD[valid_rows:] = 0
    grad_RD = torch.randn(rows, dim, dtype=torch.bfloat16)
    grad_RD[valid_rows:] = 0

    num_valid_tokens = None
    if num_balanced_rows is not None:
        num_valid_tokens = torch.tensor([valid_rows], dtype=torch.int32).to("neuron")
    x_dev = x_RD.to("neuron").requires_grad_(True)
    output_RD = experts._experts_forward(
        x_dev, torch.tensor([rows]), num_valid_tokens, num_balanced_rows
    )
    output_RD.backward(grad_RD.to("neuron"))

    x_ref = x_RD.float().requires_grad_(True)
    output_ref = _swiglu(x_ref, *weights_ref)
    output_ref.backward(grad_RD.float())

    # With a count, the output and x.grad rows past it are undefined.
    pairs = {
        "output": (output_RD[:valid_rows], output_ref[:valid_rows]),
        "x.grad": (x_dev.grad[:valid_rows], x_ref.grad[:valid_rows]),
        "w1.grad": (experts.w1_EFD.grad, weights_ref[0].grad),
        "w3.grad": (experts.w3_EFD.grad, weights_ref[1].grad),
        "w2.grad": (experts.w2_EDF.grad, weights_ref[2].grad),
    }
    errors = {name: _rel_error(*pair) for name, pair in pairs.items()}
    assert all(error < _REL_ERROR_BAR for error in errors.values()), errors


@pytest.mark.skipif(
    not has_neuron_capability("mxfp8"), reason="requires a real Neuron trn3 device"
)
@pytest.mark.skipif(
    not _NKILIB_RUNS_EXPERT_WINDOWS,
    reason="needs an nkilib whose MXFP8 MoE kernels run several experts' windows",
)
@pytest.mark.parametrize("kernel_config", KERNEL_CONFIGS)
def test_mxfp8_two_local_experts_track_fp32_reference_on_trn3(kernel_config):
    # Two experts packed back to back, the second count carrying 348 rows of zero
    # padding past the 3748 received. A balanced load of 1024 rows per expert gives
    # 512-row blocks, two static: both experts also run dynamic blocks.
    rows, dim, hidden_dim = 4096, 1024, 512
    counts, owned_ranges = [1700, 2396], [(0, 1700), (1700, 3748)]
    num_valid_tokens = torch.tensor([owned_ranges[-1][1]], dtype=torch.int32).to(
        "neuron"
    )
    torch.manual_seed(0)
    experts = _experts(dim, hidden_dim, num_experts=2, **kernel_config)
    weights_ref = [
        w.detach().bfloat16().float().requires_grad_(True)
        for w in (experts.w1_EFD, experts.w3_EFD, experts.w2_EDF)
    ]
    experts = experts.to("neuron")
    x_RD = torch.randn(rows, dim, dtype=torch.bfloat16)
    x_RD[owned_ranges[-1][1] :] = 0
    grad_RD = torch.randn(rows, dim, dtype=torch.bfloat16)
    grad_RD[owned_ranges[-1][1] :] = 0

    x_dev = x_RD.to("neuron").requires_grad_(True)
    output_RD = experts._experts_forward(
        x_dev, torch.tensor(counts).to("neuron"), num_valid_tokens, 1024
    )
    output_RD.backward(grad_RD.to("neuron"))

    x_ref = x_RD.float().requires_grad_(True)
    output_ref = torch.zeros_like(x_ref)
    for e, (start, end) in enumerate(owned_ranges):
        output_ref[start:end] = _swiglu(
            x_ref[start:end], *(w[e : e + 1] for w in weights_ref)
        )
    output_ref.backward(grad_RD.float())

    # The output and x.grad rows past the received count are undefined.
    valid_rows = owned_ranges[-1][1]
    pairs = {
        "output": (output_RD[:valid_rows], output_ref[:valid_rows]),
        "x.grad": (x_dev.grad[:valid_rows], x_ref.grad[:valid_rows]),
        "w1.grad": (experts.w1_EFD.grad, weights_ref[0].grad),
        "w3.grad": (experts.w3_EFD.grad, weights_ref[1].grad),
        "w2.grad": (experts.w2_EDF.grad, weights_ref[2].grad),
    }
    errors = {name: _rel_error(*pair) for name, pair in pairs.items()}
    assert all(error < _REL_ERROR_BAR for error in errors.values()), errors
