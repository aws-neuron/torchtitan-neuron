# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Sharding plans for the MXFP8 pre-quantized path.

``_PrequantMM`` is handed plain LOCAL tensors and returns plain local tensors, because a
tensor subclass does not survive the boundary of an autograd.Function that
``torch.compile`` has traced. Every placement decision therefore happens outside it, in
``_build_wspec`` (the weight gradient's DP reduction) and ``_build_tpspec`` (the local
matmul's output and activation gradient). Getting either wrong is a *shape* error autograd
reports far from its cause.

The sharpest trap pinned here is ``_shard_dim``: on some PyTorch builds ``_StridedShard``
does not subclass ``Shard`` and its ``is_shard()`` returns False, so an isinstance-based
test silently treats an FSDP-sharded parameter as unsharded, skips the reduce-scatter, and
hands autograd a gradient a factor of the FSDP degree too large.

The mesh is a fake process group, so nothing here needs a device or real collectives --
but importing ``mx_prequant`` reaches core's model protocols, which import the Neuron-only
``spmd_types``, so the module is skipped where that is unavailable.
"""

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed.fake_pg import FakeStore

mx = pytest.importorskip(
    "torchtitan_neuron.components.quantization.mx_prequant",
    reason="needs the Neuron-only spmd_types import chain",
)

FSDP, TP = 16, 4

# Real Qwen3-32B (dim 5120, hidden_dim 26624) shards at TP4 x FSDP16, FSDP on dim 0.
QWEN3_LINEARS = [
    ("wqkv", (_StridedShard(0, split_factor=TP), Shard(0)), (10240, 5120), (160, 5120)),
    ("wo", (Shard(0), Shard(1)), (5120, 8192), (320, 2048)),
    ("w1", (_StridedShard(0, split_factor=TP), Shard(0)), (26624, 5120), (416, 5120)),
    ("w2", (Shard(0), Shard(1)), (5120, 26624), (320, 6656)),
    ("w3", (_StridedShard(0, split_factor=TP), Shard(0)), (26624, 5120), (416, 5120)),
]


@pytest.fixture(scope="module")
def mesh():
    """A (fsdp, tp) mesh over a fake process group: real DTensors, no real collectives."""
    store = FakeStore()
    dist.init_process_group("fake", store=store, rank=0, world_size=FSDP * TP)
    try:
        yield init_device_mesh("cpu", (FSDP, TP), mesh_dim_names=("fsdp", "tp"))
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def hsdp_mesh(mesh):
    """A (dp_replicate, fsdp, tp) mesh over the same fake pg.

    Replica degree 1 keeps the world size the pg was built with; the axis bookkeeping
    under test does not depend on the degree.
    """
    return init_device_mesh(
        "cpu", (1, FSDP, TP), mesh_dim_names=("dp_replicate", "fsdp", "tp")
    )


def _raw(mesh, placements, local_shape):
    """The raw sharded parameter, as SimpleFSDP leaves it in ``_parameters``."""
    return DTensor.from_local(
        torch.empty(local_shape), mesh, list(placements), run_check=False
    )


def _spec(mesh, dp_i=0, tp_mesh=...):
    """A ``_MeshSpec`` with only what the plan builders read."""
    if tp_mesh is ...:
        tp_mesh = mesh["tp"]
    return mx._MeshSpec(mesh=mesh, dp_axis=dp_i, fprop_pl=None, tp_mesh=tp_mesh)


class TestShardDim:
    """``_shard_dim`` must not rely on isinstance or is_shard."""

    def test_plain_shard(self):
        assert mx._shard_dim(Shard(0)) == 0
        assert mx._shard_dim(Shard(1)) == 1

    def test_strided_shard(self):
        assert mx._shard_dim(_StridedShard(0, split_factor=4)) == 0

    def test_replicate_and_partial_shard_nothing(self):
        assert mx._shard_dim(Replicate()) is None
        assert mx._shard_dim(Partial()) is None

    def test_placement_that_is_not_a_shard_subclass(self):
        """``_StridedShard`` is a pybind11 class, so it is not a ``Shard`` and
        ``is_shard()`` is False (checked on torch 2.14). Keying off ``dim`` is what
        stops the reduce-scatter being skipped, which oversizes grad_w silently.
        """

        class ForeignStridedShard:
            dim = 0
            split_factor = 4

            def is_shard(self, dim=None):
                return False

        p = ForeignStridedShard()
        assert not isinstance(p, Shard)
        assert not p.is_shard()
        assert mx._shard_dim(p) == 0
        assert mx._is_strided(p)

    def test_is_strided(self):
        assert mx._is_strided(_StridedShard(0, split_factor=4))
        assert not mx._is_strided(Shard(0))
        assert not mx._is_strided(Replicate())


class TestBuildWspec:
    def test_none_without_a_spec_or_dtensor(self, mesh):
        assert mx._build_wspec(None, _raw(mesh, (Shard(0), Shard(1)), (4, 4))) is None
        assert mx._build_wspec(_spec(mesh), torch.empty(4, 4)) is None

    def test_none_when_the_dp_axis_shards_nothing(self, mesh):
        raw = _raw(mesh, (Replicate(), Shard(1)), (5120, 2048))
        assert mx._build_wspec(_spec(mesh), raw) is None

    @pytest.mark.parametrize("name,placements,global_shape,local_shape", QWEN3_LINEARS)
    def test_qwen3_plans(self, mesh, name, placements, global_shape, local_shape):
        raw = _raw(mesh, placements, local_shape)
        assert tuple(raw.shape) == global_shape
        plan = mx._build_wspec(_spec(mesh), raw)
        # The 1D DP submesh: what _gather builds its DTensor on, and what funcol takes as
        # its group for the reduce-scatter.
        assert plan.mesh.mesh_dim_names == ("fsdp",)
        assert plan.mesh.get_group() is mesh["fsdp"].get_group()
        assert (plan.dim, plan.degree, plan.local_shape) == (0, FSDP, local_shape)

    def test_strided_dp_axis_is_accepted(self, mesh):
        """Strided DP is fine: the gradient is TP-local, so the DP pieces are contiguous."""
        raw = _raw(mesh, (_StridedShard(0, split_factor=TP), Shard(0)), (416, 5120))
        plan = mx._build_wspec(_spec(mesh), raw)
        assert (plan.dim, plan.degree, plan.local_shape) == (0, FSDP, (416, 5120))


class TestBuildTpspec:
    def test_row_parallel_output_is_partial(self, mesh):
        """Parameter shards in_features: the local output is a partial sum."""
        raw = _raw(mesh, (Shard(0), Shard(1)), (320, 2048))
        tp_mesh, out_kinds, grad_kinds = mx._build_tpspec(_spec(mesh), raw)
        assert tp_mesh.mesh_dim_names == ("tp",)
        assert out_kinds == (mx._PARTIAL,)
        # grad_x already carries the activation's own layout, so DTensor's default applies.
        assert grad_kinds is None

    def test_column_parallel_output_is_sharded_and_grad_is_partial(self, mesh):
        raw = _raw(mesh, (_StridedShard(0, split_factor=TP), Shard(0)), (160, 5120))
        _, out_kinds, grad_kinds = mx._build_tpspec(_spec(mesh), raw)
        assert out_kinds == (mx._SHARD_LAST,)
        assert grad_kinds == (mx._PARTIAL,)

    def test_tp_replicated_parameter(self, mesh):
        raw = _raw(mesh, (Shard(0), Replicate()), (320, 8192))
        _, out_kinds, grad_kinds = mx._build_tpspec(_spec(mesh), raw)
        assert out_kinds == (mx._REPLICATE,)
        assert grad_kinds is None

    def test_strided_tp_axis_is_rejected(self, mesh):
        """A strided shard off the DP axis would make this rank's slice non-contiguous."""
        raw = _raw(mesh, (Shard(0), _StridedShard(0, split_factor=2)), (160, 5120))
        with pytest.raises(RuntimeError, match="strided shard on a non-DP axis"):
            mx._build_tpspec(_spec(mesh), raw)

    def test_none_without_a_tp_axis(self, mesh):
        raw = _raw(mesh, (Shard(0), Replicate()), (320, 8192))
        assert mx._build_tpspec(_spec(mesh, tp_mesh=None), raw) is None


class TestPlacementFor:
    def test_kinds(self):
        assert mx._placement_for(mx._SHARD_LAST, 2) == Shard(2)
        assert mx._placement_for(mx._PARTIAL, 2) == Partial()
        assert mx._placement_for(mx._REPLICATE, 2) == Replicate()


class TestEncodingKFloor:
    """The gathered encoding's K floor, measured rather than inferred.

    ``_gather`` concatenates per-rank encodings along packed dim 0, so each per-rank K has
    to satisfy the quantize kernel's bound. Scales are dense (one row per 32 K, indexed by
    K offset), so the floor is 32. Measured on trn3: under
    1x32, concatenating chunks of K = 32/64/96/160/320/416 reproduces the whole-tensor
    encoding exactly (rel err 0.0376-0.0378 either way, matching the whole-tensor column).
    On the older packed-scale layout the same chunks gave 0.87/0.71/inf and **nan** for
    160/320/416 -- Qwen3-32B's out_local at TP4 x FSDP16, which turned a correct forward
    into a nan backward.
    """

    def test_floor_matches_the_quantize_kernel_bound(self):
        assert mx.MIN_K == 32

    @pytest.mark.parametrize("out_local", [160, 320, 416])
    def test_qwen3_dim0_out_local_is_accepted(self, out_local):
        """FSDP on dim 0 puts the DP split on the dgrad encoding's K, and 32 covers it.

        These three are the real dim-0 ``out_local`` values. They are multiples of 32 and
        none is a multiple of 128, so they are exactly the cases the dense scale layout
        added -- and exactly the ones that used to produce a nan backward.
        """
        assert out_local % 32 == 0 and out_local % 128 != 0
        mx._check_shard("MXFP8Linear", out_local, 5120)

    @pytest.mark.parametrize("out_local", [8, 16, 24, 40, 104])
    def test_a_shard_below_the_floor_is_rejected(self, out_local):
        """The error must name the dgrad encoding: the fprop encoding contracts
        in_features, which is TP-sharded only, so the forward would look healthy.

        Every value here is a multiple of 8, so it clears the free-dim bound and the
        failure is unambiguously the contraction dim.
        """
        assert out_local % mx.MIN_F == 0 and out_local % mx.MIN_K != 0
        with pytest.raises(
            ValueError, match=r"dgrad encoding contracts over %d" % out_local
        ):
            mx._check_shard("MXFP8Linear", out_local, 5120)

    def test_a_32_aligned_shard_is_accepted(self):
        mx._check_shard("MXFP8Linear", 640, 5120)


class TestReduceWgrad:
    def test_passthrough_without_a_plan(self):
        g = torch.empty(4, 4, device="meta")
        assert mx._reduce_wgrad(g, None) is g

    def test_passthrough_at_dp_degree_one(self):
        g = torch.empty(4, 4, device="meta")
        plan = mx._DpPlan(mesh="mesh:fsdp", dim=0, degree=1, local_shape=(4, 4))
        assert mx._reduce_wgrad(g, plan) is g

    def test_scatters_and_accepts_the_parameter_shard(self, monkeypatch):
        calls = {}

        def fake_rs(t, op, dim, group):
            calls.update(op=op, dim=dim, group=group, shape=tuple(t.shape))
            return torch.empty(
                (t.shape[0] // FSDP,) + tuple(t.shape[1:]), device="meta"
            )

        monkeypatch.setattr(mx.funcol, "reduce_scatter_tensor", fake_rs)
        grad_w = torch.empty(6656, 5120, device="meta")
        plan = mx._DpPlan(mesh="mesh:fsdp", dim=0, degree=FSDP, local_shape=(416, 5120))
        out = mx._reduce_wgrad(grad_w, plan)
        assert tuple(out.shape) == (416, 5120)
        assert calls == dict(op="sum", dim=0, group="mesh:fsdp", shape=(6656, 5120))

    def test_rejects_a_gradient_that_is_not_dp_whole(self, monkeypatch):
        """The loud failure: a gradient already DP-sharded, or TP-whole instead of sharded."""
        monkeypatch.setattr(
            mx.funcol,
            "reduce_scatter_tensor",
            lambda t, op, dim, group: torch.empty(
                (t.shape[0] // FSDP,) + tuple(t.shape[1:]), device="meta"
            ),
        )
        grad_w = torch.empty(26624, 5120, device="meta")  # TP-whole, not TP-sharded
        with pytest.raises(RuntimeError, match="must be DP-whole and TP-sharded"):
            mx._reduce_wgrad(
                grad_w,
                mx._DpPlan(
                    mesh="mesh:fsdp", dim=0, degree=FSDP, local_shape=(416, 5120)
                ),
            )

    def test_hsdp_scatters_then_all_reduces(self, monkeypatch):
        """Both DP axes are summed, scatter first so the all-reduce carries 1/degree."""
        order = []

        def fake_rs(t, op, dim, group):
            order.append(("reduce_scatter", op, dim, group, tuple(t.shape)))
            return torch.empty(
                (t.shape[0] // FSDP,) + tuple(t.shape[1:]), device="meta"
            )

        def fake_ar(t, op, group):
            order.append(("all_reduce", op, group, tuple(t.shape)))
            return t

        monkeypatch.setattr(mx.funcol, "reduce_scatter_tensor", fake_rs)
        monkeypatch.setattr(mx.funcol, "all_reduce", fake_ar)
        out = mx._reduce_wgrad(
            torch.empty(6656, 5120, device="meta"),
            mx._DpPlan(
                mesh="mesh:fsdp",
                dim=0,
                degree=FSDP,
                local_shape=(416, 5120),
                replicate_mesh="mesh:dp_replicate",
            ),
        )
        assert tuple(out.shape) == (416, 5120)
        assert order == [
            ("reduce_scatter", "sum", 0, "mesh:fsdp", (6656, 5120)),
            ("all_reduce", "sum", "mesh:dp_replicate", (416, 5120)),
        ]

    def test_reduces_in_fp32(self, monkeypatch):
        """Both collectives, so a cast placed between them is caught too."""
        seen = []

        def fake_rs(t, op, dim, group):
            seen.append(t.dtype)
            return torch.empty(
                (t.shape[0] // FSDP,) + tuple(t.shape[1:]), device="meta", dtype=t.dtype
            )

        def fake_ar(t, op, group):
            seen.append(t.dtype)
            return t

        monkeypatch.setattr(mx.funcol, "reduce_scatter_tensor", fake_rs)
        monkeypatch.setattr(mx.funcol, "all_reduce", fake_ar)
        mx._reduce_wgrad(
            torch.empty(6656, 5120, device="meta", dtype=torch.bfloat16),
            mx._DpPlan(
                mesh="mesh:fsdp",
                dim=0,
                degree=FSDP,
                local_shape=(416, 5120),
                replicate_mesh="mesh:dp_replicate",
            ),
        )
        assert seen == [torch.float32, torch.float32]

    def test_hsdp_all_reduces_at_shard_degree_one(self, monkeypatch):
        """The degree-1 fast path must not swallow the replica reduction."""
        seen = []

        def fake_ar(t, op, group):
            seen.append((op, group))
            return t

        monkeypatch.setattr(mx.funcol, "all_reduce", fake_ar)
        out = mx._reduce_wgrad(
            torch.empty(4, 4, device="meta"),
            mx._DpPlan(
                mesh="mesh:fsdp",
                dim=0,
                degree=1,
                local_shape=(4, 4),
                replicate_mesh="mesh:dp_replicate",
            ),
        )
        assert tuple(out.shape) == (4, 4)
        assert seen == [("sum", "mesh:dp_replicate")]


class TestHsdpAxes:
    """The replica axis must not be mistaken for a TP axis."""

    PL = (Replicate(), Shard(0), Shard(0))  # dp_replicate, fsdp, tp(column parallel)

    def test_spec_finds_the_replica_axis_and_excludes_it_from_tp(self, hsdp_mesh):
        spec = mx._build_spec(_raw(hsdp_mesh, self.PL, (416, 5120)))
        assert hsdp_mesh.mesh_dim_names[spec.dp_axis] == "fsdp"
        assert spec.dp_replicate_axis == 0
        assert spec.tp_mesh.mesh_dim_names == ("tp",)

    def test_wspec_carries_the_replica_submesh(self, hsdp_mesh):
        raw = _raw(hsdp_mesh, self.PL, (416, 5120))
        plan = mx._build_wspec(mx._build_spec(raw), raw)
        assert plan.replicate_mesh.mesh_dim_names == ("dp_replicate",)
        assert (plan.dim, plan.degree) == (0, FSDP)

    def test_tpspec_labels_only_the_tp_axis(self, hsdp_mesh):
        """A Replicate() on dp_replicate would add an out_kinds entry with no TP axis."""
        raw = _raw(hsdp_mesh, self.PL, (416, 5120))
        tp_mesh, out_kinds, grad_kinds = mx._build_tpspec(mx._build_spec(raw), raw)
        assert tp_mesh.ndim == len(out_kinds) == 1
        assert (out_kinds, grad_kinds) == ((mx._SHARD_LAST,), (mx._PARTIAL,))

    def test_pure_fsdp_has_no_replica_submesh(self, mesh):
        raw = _raw(mesh, (Shard(0), Shard(0)), (416, 5120))
        spec = mx._build_spec(raw)
        assert spec.dp_replicate_axis is None
        assert mx._build_wspec(spec, raw).replicate_mesh is None


class TestPrequantBackwardRouting:
    """``fused_bwd`` picks one fused kernel over two matmuls with host transposes."""

    M, O, I = 8, 64, 32

    def _run(self, monkeypatch, fused, logical=False):
        import types

        calls = []
        M, O, I = self.M, self.O, self.I

        def op(name, *shapes):
            def f(*args, **kwargs):
                calls.append((name, args, kwargs))
                outs = tuple(torch.empty(s, device="meta") for s in shapes)
                return outs[0] if len(outs) == 1 else outs

            return f

        monkeypatch.setattr(
            torch.ops,
            "neuron",
            types.SimpleNamespace(
                prequantized_mx_linear_backward_nki=op("fused", (M, I), (O, I)),
                prequantized_mx_scaled_mm_nki=op("dx", (M, I)),
                fused_quantize_mx_scaled_mm_nki=op("dw", (O, I)),
            ),
            raising=False,
        )
        x = torch.empty(M, I, device="meta")
        qd = torch.empty(O // 4, I * 4, device="meta", dtype=torch.uint8)
        sd = torch.empty(O // 32, I, device="meta", dtype=torch.uint8)
        # derive_dgrad=False: the post-optimizer schedule, where the backward is
        # handed an already-quantized pair rather than deriving it.
        ctx = types.SimpleNamespace(
            saved_tensors=(x, qd, sd),
            wspec=None,
            derive_dgrad=False,
            tuned_configs=None,
            fused_bwd=fused,
            logical=logical,
        )
        grads = mx._PrequantMM.backward(ctx, torch.empty(M, O, device="meta"))
        return calls, grads

    def test_fused_takes_natural_layouts(self, monkeypatch):
        calls, grads = self._run(monkeypatch, True)
        assert [c[0] for c in calls] == ["fused"]
        dy, w_data, w_scale, x = calls[0][1][:4]
        assert tuple(dy.shape) == (self.M, self.O) and tuple(x.shape) == (self.M, self.I)
        assert w_data.dtype == torch.uint8 and tuple(w_scale.shape) == (self.O // 32, self.I)
        assert tuple(grads[0].shape) == (self.M, self.I)
        assert tuple(grads[1].shape) == (self.O, self.I)

    def test_fused_without_the_op_fails_clearly(self, monkeypatch):
        import types

        monkeypatch.setattr(torch.ops, "neuron", types.SimpleNamespace(), raising=False)
        x = torch.empty(self.M, self.I, device="meta")
        ctx = types.SimpleNamespace(
            saved_tensors=(x, x, x),
            wspec=None,
            derive_dgrad=False,
            fused_bwd=True,
            logical=False,
        )
        with pytest.raises(RuntimeError, match="not registered"):
            mx._PrequantMM.backward(ctx, torch.empty(self.M, self.O, device="meta"))

    def test_unfused_is_the_two_op_path(self, monkeypatch):
        calls, grads = self._run(monkeypatch, False)
        assert [c[0] for c in calls] == ["dx", "dw"]
        assert tuple(grads[1].shape) == (self.O, self.I)
        # Swizzled: no layout kwargs, so older torchao schemas still match.
        assert calls[0][2] == {}

    def test_packed_ops_get_no_layout_args(self, monkeypatch):
        calls, _ = self._run(monkeypatch, True)
        assert calls[0][2] == {}

    @pytest.mark.parametrize("fused", [True, False], ids=["fused", "two_op"])
    def test_logical_layout_args(self, monkeypatch, fused):
        """Logical: the fused op takes logical_layout, the two-op dgrad also rhs_k_by_f
        (the [O, I] dgrad encoding contracts its dim 0)."""
        calls, _ = self._run(monkeypatch, fused, logical=True)
        if fused:
            assert calls[0][2] == {"logical_layout": True}
        else:
            assert calls[0][0] == "dx"
            assert calls[0][2] == {"logical_layout": True, "rhs_k_by_f": True}
            assert calls[1][0] == "dw"


# --- per-weight shard dim: a dim FSDP can keep a multiple of 32 ----------------------
# Stock Qwen3-32B (hidden_dim 25600) at TP4 x FSDP16. Default dim-0 sharding gives w1/w3
# a local contraction dim of 25600/(4*16) = 400, which the quantize kernel cannot take.
# The rule takes the dim TP left alone wherever FSDP can keep it 32-aligned, which here
# is every weight -- so nothing is strided either.
QWEN3_32B_ALIGNED = [
    # name, TP placement, global shape, local shape after TP, chosen FSDP dim
    ("wqkv", Shard(0), (10240, 5120), (2560, 5120), 1),
    ("wo", Shard(1), (5120, 8192), (5120, 2048), 0),
    ("w1", Shard(0), (25600, 5120), (6400, 5120), 1),
    ("w2", Shard(1), (5120, 25600), (5120, 6400), 0),
    ("w3", Shard(0), (25600, 5120), (6400, 5120), 1),
]

# The same weights once FSDP has taken the dim above: what the kernel actually sees.
QWEN3_32B_SHARDED = [
    ("wqkv", (Shard(1), Shard(0)), (10240, 5120), (2560, 320)),
    ("wo", (Shard(0), Shard(1)), (5120, 8192), (320, 2048)),
    ("w1", (Shard(1), Shard(0)), (25600, 5120), (6400, 320)),
    ("w2", (Shard(0), Shard(1)), (5120, 25600), (320, 6400)),
    ("w3", (Shard(1), Shard(0)), (25600, 5120), (6400, 320)),
]


@pytest.fixture(scope="module")
def make_rule():
    """``shard_aligned_dim``, skipped where SimpleFSDP is unavailable."""
    return pytest.importorskip(
        "torchtitan.experiments.graph_trainer.simple_fsdp"
    ).shard_aligned_dim


@pytest.fixture(scope="module")
def rule(make_rule):
    """The rule bound as the Qwen3-32B MXFP8 config drives it: FSDP16, 32-aligned.

    ``shard_aligned_dim`` is a plain function taking the degree and alignment as
    keyword args; binding them here keeps the call sites reading ``rule(name, param)``.
    """
    return functools.partial(make_rule, shard_degree=FSDP, multiple_of=mx.MIN_K)


def _tp_param(mesh, placement, local_shape):
    """A weight as TP leaves it, before FSDP."""
    return DTensor.from_local(
        torch.empty(local_shape, device="meta"),
        mesh["tp"],
        [placement],
        run_check=False,
    )


class TestShardAlignedDim:
    @pytest.mark.parametrize(
        "name,tp_placement,global_shape,local_shape,expected", QWEN3_32B_ALIGNED
    )
    def test_stock_qwen3_32b_choices(
        self, mesh, rule, name, tp_placement, global_shape, local_shape, expected
    ):
        w = _tp_param(mesh, tp_placement, local_shape)
        assert tuple(w.shape) == global_shape
        assert rule(name, w) == expected

    def test_tps_complement_beats_the_larger_dim(self, mesh, rule):
        """TP splits the larger dim, so only a complement preference gives dim 1.

        TP must split the LARGER dim or the two heuristics agree and this proves
        nothing.
        """
        w = _tp_param(mesh, Shard(0), (8192, 2048))
        assert all(d % (FSDP * mx.MIN_K) == 0 for d in (8192, 2048)), "both aligned"
        assert rule("wo", w) == 1, "complement preference, not size preference"

    def test_the_only_aligned_dim_wins_even_when_smaller(self, mesh, rule):
        """w1: dim 0 is larger at 6400 but 6400/16 = 400 is not a multiple of 32."""
        w = _tp_param(mesh, Shard(0), (6400, 5120))
        assert 6400 > 5120 and (6400 // FSDP) % mx.MIN_K != 0
        assert rule("w1", w) == 1

    def test_tie_goes_to_the_dim_tp_did_not_split(self, mesh, rule):
        """Equal dims: prefer the complement of TP, which leaves it unstrided."""
        assert rule("square", _tp_param(mesh, Shard(0), (4096, 4096))) == 1
        assert rule("square", _tp_param(mesh, Shard(1), (4096, 4096))) == 0

    def test_tie_break_recognises_a_strided_tp_shard(self, mesh, rule):
        """Same isinstance trap as ``_shard_dim``: read the placement's dim."""
        w = _tp_param(mesh, _StridedShard(0, split_factor=2), (4096, 4096))
        assert rule("square", w) == 1

    def test_raises_when_neither_dim_can_be_aligned(self, mesh, rule):
        w = _tp_param(mesh, Shard(0), (400, 400))
        with pytest.raises(ValueError, match="neither is"):
            rule("tiny", w)

    def test_raises_when_the_dim_left_unsharded_is_not_aligned(self, mesh, rule):
        """One dim shards fine, but the OTHER is not a multiple of the alignment.

        Distinct from the case above, where no dim can be sharded: here the rule has a
        choice and makes it, yet the layout is still unusable.
        """
        w = _tp_param(mesh, Shard(0), (512, 100))
        assert 512 % (FSDP * mx.MIN_K) == 0, "dim 0 is shardable"
        assert 100 % (FSDP * mx.MIN_K) != 0, "dim 1 is not shardable"
        assert 100 % mx.MIN_K != 0, "and dim 1 is not even aligned"
        with pytest.raises(ValueError, match="is not a multiple of"):
            rule("lopsided", w)

    def test_accepts_an_unsharded_dim_that_is_merely_aligned(self, mesh, rule):
        """The other dim does NOT have to be shardable, only aligned.

        Guards the raise above against being too strict.
        """
        w = _tp_param(mesh, Shard(0), (512, 128))
        assert 128 % (FSDP * mx.MIN_K) != 0 and 128 % mx.MIN_K == 0
        assert rule("aligned_other", w) == 0

    def test_non_2d_keeps_the_default(self, mesh, rule):
        bias = DTensor.from_local(
            torch.empty(512, device="meta"), mesh["tp"], [Shard(0)], run_check=False
        )
        assert rule("bias", bias) is None

    def test_plain_tensor_is_measured_as_is(self, make_rule):
        """No TP: the parameter is not a DTensor and its own shape is the local shape."""
        r = functools.partial(make_rule, shard_degree=FSDP, multiple_of=mx.MIN_K)
        assert r("weight", torch.empty(1024, 8192, device="meta")) == 1
        with pytest.raises(ValueError, match="neither is"):
            r("weight", torch.empty(400, 400, device="meta"))

    def test_degree_one_accepts_any_aligned_dim(self, make_rule):
        """At FSDP degree 1 the step is just the alignment."""
        r = functools.partial(make_rule, shard_degree=1, multiple_of=mx.MIN_K)
        assert r("weight", torch.empty(64, 96, device="meta")) == 1


class TestStockQwen3UnderAlignedSharding:
    """The existing single-axis plans must handle a shard dim that varies per weight."""

    @pytest.mark.parametrize(
        "name,placements,global_shape,local_shape", QWEN3_32B_SHARDED
    )
    def test_stock_32b_fits_the_kernel(
        self, mesh, name, placements, global_shape, local_shape
    ):
        raw = _raw(mesh, placements, local_shape)
        assert tuple(raw.shape) == global_shape
        assert all(d % mx.MIN_K == 0 for d in local_shape)
        mx._check_shard(name, *local_shape)

    def test_default_dim0_sharding_rejects_stock_32b(self):
        """Why the rule is needed: 25600/(TP*FSDP) = 400, and 400 % 32 = 16."""
        with pytest.raises(ValueError, match="dgrad encoding contracts over 400"):
            mx._check_shard("MXFP8Linear", 400, 5120)

    @pytest.mark.parametrize(
        "name,placements,global_shape,local_shape", QWEN3_32B_SHARDED
    )
    def test_wgrad_scatters_whichever_dim_fsdp_took(
        self, mesh, name, placements, global_shape, local_shape
    ):
        raw = _raw(mesh, placements, local_shape)
        plan = mx._build_wspec(mx._build_spec(raw), raw)
        assert plan.local_shape == local_shape
        assert plan.degree == FSDP
        assert plan.dim == mx._shard_dim(placements[0])

    @pytest.mark.parametrize(
        "name,placements,global_shape,local_shape", QWEN3_32B_SHARDED
    )
    def test_nothing_is_strided(self, name, placements, global_shape, local_shape):
        """TP and FSDP split different dims, so the split_factor trap cannot arise."""
        assert not any(mx._is_strided(p) for p in placements)


# --- how SimpleFSDP finds out it needs aligned shards --------------------------------
# Nothing configures the alignment: the pre-quantized linear declares it and
# data_parallel places that module's parameters with it, so it is active exactly when
# prequantize_weights=True put a NeuronMXFP8Linear in the model. That the requirement
# reaches only the declaring module is covered by graph_trainer's test_simple_fsdp.


class TestPrequantConverter:
    """Every GEMM of a prequant linear is 1x32, including the activation-only dW (which is
    pinned to 1x32 in _PrequantMM); the converter builds for the prequant schedule."""

    def _converter(self):
        return mx.NeuronMXFP8LinearConverter(
            mx.NeuronMXFP8LinearConverter.Config(
                fqns=["layers"],
                model_compile_enabled=True,
                prequantize_weights=True,
            )
        )

    def test_prequant_converter_builds(self):
        assert self._converter()._schedule is not None


def test_the_prequant_linear_asks_for_min_k():
    assert mx.NeuronMXFP8Linear.dp_shard_dim_multiple_of == mx.MIN_K


# --- where the dgrad encoding is gathered --------------------------------------------


class TestGatherOverTheDpSubmesh:
    """``_gather`` itself, on the fake-PG mesh, so the real DTensor path runs.

    One function serves both directions now; only ``dim`` differs. Monkeypatching the
    collective is unnecessary here -- the mesh is a fake process group, so redistribute
    reports the gathered shape without moving data.
    """

    def test_no_plan_passes_through(self):
        t = torch.empty(4, 8, dtype=torch.uint8)
        assert mx._gather(t, None) is t

    def test_degree_one_passes_through(self, mesh):
        """A size-1 DP axis means nothing to gather."""
        t = torch.empty(4, 8, dtype=torch.uint8)
        plan = mx._DpPlan(mesh=mesh["fsdp"], dim=0, degree=1, local_shape=(4, 8))
        assert mx._gather(t, plan) is t

    def test_gathers_the_plans_dim_by_default(self, mesh):
        """The backward passes no dim, so the plan's own dim has to be the one used."""
        plan = mx._DpPlan(
            mesh=mesh["fsdp"], dim=1, degree=FSDP, local_shape=(5120, 416)
        )
        out = mx._gather(torch.empty(5120, 416, dtype=torch.uint8), plan)
        assert tuple(out.shape) == (5120, 416 * FSDP)

    def test_an_explicit_dim_overrides_the_plans(self, mesh):
        """dim is the whole difference between the fprop and dgrad gathers, so a wrong one
        is correctly shaped and silently transposed."""
        plan = mx._DpPlan(
            mesh=mesh["fsdp"], dim=1, degree=FSDP, local_shape=(416, 5120)
        )
        out = mx._gather(torch.empty(416, 5120, dtype=torch.uint8), plan, 0)
        assert tuple(out.shape) == (416 * FSDP, 5120)

    def test_the_payload_crosses_as_uint8(self, mesh, monkeypatch):
        """fp8 collectives corrupt silently: the dispatcher admits only a fixed dtype set
        and casts the rest to Int. Asserting the dtype handed to DTensor, because on a fake
        process group the output dtype round-trips either way."""
        seen = {}
        real = mx.DTensor.from_local

        def spy(payload, *a, **kw):
            seen["dtype"] = payload.dtype
            return real(payload, *a, **kw)

        monkeypatch.setattr(mx.DTensor, "from_local", spy)
        t = torch.empty(416, 160, dtype=torch.float8_e8m0fnu)
        plan = mx._DpPlan(mesh=mesh["fsdp"], dim=0, degree=FSDP, local_shape=(416, 160))
        out = mx._gather(t, plan)
        assert seen["dtype"] == torch.uint8
        assert out.dtype == torch.float8_e8m0fnu


class TestForwardGathersTheFpropPair:
    """The forward's gathers, as wired in ``_prequant_forward``.

    Mirrors the backward test: ``_gather`` and the matmul are stubbed, so what is asserted
    is which pair the forward gathers and on which dim. Packed coordinates lead with the
    contraction dim, so the fprop encoding flips relative to the weight while the dgrad
    encoding does not -- a swapped dim is correctly shaped and silently transposed.
    """

    class _Linear:
        """Enough of a ``NeuronMXFP8Linear`` for ``_prequant_forward`` to run, with
        ``_TPSPEC`` None so the output stays a plain tensor."""

        bias = None

        def __init__(self, raw, spec, wspec, operands, logical=False):
            self._parameters = {"weight": raw}
            setattr(self, mx._SPEC, spec)
            setattr(self, mx._WSPEC, wspec)
            setattr(self, mx._TPSPEC, None)
            setattr(self, mx._OPERANDS, operands)
            self._fused_bwd = True
            self._logical = logical

    @staticmethod
    def _operands():
        kw = dict(dtype=torch.uint8)
        return mx._PrequantWeightOperands(
            qdata_fprop=torch.empty(8, 16, **kw),
            scale_fprop=torch.empty(1, 16, **kw),
            qdata_dgrad=torch.empty(8, 16, **kw),
            scale_dgrad=torch.empty(1, 16, **kw),
        )

    @pytest.mark.parametrize(
        "name,placements,global_shape,local_shape", QWEN3_32B_SHARDED
    )
    def test_the_fprop_pair_is_gathered_on_the_flipped_dim(
        self, mesh, monkeypatch, name, placements, global_shape, local_shape
    ):
        raw = _raw(mesh, placements, local_shape)
        spec = mx._build_spec(raw)
        wspec = mx._build_wspec(spec, raw)
        operands = self._operands()
        calls = []

        def fake_gather(t, plan, dim=None):
            calls.append((t, plan, dim))
            return t

        class _FakeMM:
            @staticmethod
            def apply(*args):
                return torch.empty(4, 7)

        monkeypatch.setattr(mx, "_gather", fake_gather)
        monkeypatch.setattr(mx, "_PrequantMM", _FakeMM)
        mod = self._Linear(raw, spec, wspec, operands)
        mx._prequant_forward(mod, torch.empty(4, 32))

        assert len(calls) == 2, "the forward gathers the fprop pair and nothing else"
        assert [c[2] for c in calls] == [1 - wspec.dim] * 2
        assert all(c[1] is wspec for c in calls)
        # The fprop pair, not the dgrad one, and data before scale.
        assert calls[0][0] is operands.qdata_fprop
        assert calls[1][0] is operands.scale_fprop

    @pytest.mark.parametrize(
        "name,placements,global_shape,local_shape", QWEN3_32B_SHARDED
    )
    def test_a_logical_fprop_pair_is_gathered_on_the_weights_dim(
        self, mesh, monkeypatch, name, placements, global_shape, local_shape
    ):
        """Logical encodings keep the weight's dims, so the fprop pair is not flipped."""
        raw = _raw(mesh, placements, local_shape)
        spec = mx._build_spec(raw)
        wspec = mx._build_wspec(spec, raw)
        calls = []

        def fake_gather(t, plan, dim=None):
            calls.append(dim)
            return t

        class _FakeMM:
            @staticmethod
            def apply(*args):
                calls.append(("logical", args[-1]))
                return torch.empty(4, 7)

        monkeypatch.setattr(mx, "_gather", fake_gather)
        monkeypatch.setattr(mx, "_PrequantMM", _FakeMM)
        mod = self._Linear(raw, spec, wspec, self._operands(), logical=True)
        mx._prequant_forward(mod, torch.empty(4, 32))

        assert calls == [None, None, ("logical", True)]


class TestBackwardGathersTheDgradPair:
    """The backward's gathers, as wired in ``_PrequantMM.backward``.

    ``mx._gather`` is stubbed rather than the collective underneath it, so the assertions
    are about the wiring -- that both encodings are gathered, in the order the matmul
    expects, deferring to the plan for the dim -- and do not depend on how the gather is
    implemented.
    """

    def _run_backward(self, monkeypatch, qdata, scale, wspec):
        calls = []

        def fake_gather(t, plan, dim=None):
            calls.append(dict(shape=tuple(t.shape), plan=plan, dim=dim))
            return t

        monkeypatch.setattr(mx, "_gather", fake_gather)
        # A namespace rather than a class so each schedule can set its own ctx fields.
        ctx = SimpleNamespace(
            saved_tensors=(torch.empty(512, 5120), qdata, scale),
            wspec=wspec,
            # The post-optimizer schedule, which hands the backward a quantized pair.
            derive_dgrad=False,
            fused_bwd=False,
            logical=False,
        )
        try:
            mx._PrequantMM.backward(ctx, torch.empty(512, 416))
        except Exception:
            # The Neuron matmul will not run on CPU; the gathers under test precede it.
            pass
        return calls

    def test_both_encodings_are_gathered_on_the_plans_dim(self, mesh):
        qdata = torch.empty(104, 1664, dtype=torch.uint8)  # packed [K/4, N*4]
        scale = torch.empty(13, 416, dtype=torch.uint8)  # dense  [K/32, N]
        plan = mx._DpPlan(
            mesh=mesh["fsdp"], dim=0, degree=FSDP, local_shape=(416, 5120)
        )
        calls = self._run_backward(pytest.MonkeyPatch(), qdata, scale, plan)
        assert len(calls) == 2, "both the data and the scale must be gathered"
        # No explicit dim: the backward must defer to the plan, which is what keeps it
        # from needing a dim of its own in ctx.
        assert [c["dim"] for c in calls] == [None, None]
        assert all(c["plan"] is plan for c in calls)
        # Order matters: qdata first, then scale. Swapping them feeds the matmul a scale
        # where it expects data, at a shape it cannot detect as wrong.
        assert calls[0]["shape"] == (104, 1664)
        assert calls[1]["shape"] == (13, 416)

    def test_no_plan_gathers_nothing_extra(self, mesh):
        """Without a DP axis the encodings are already whole; _gather's own guard applies,
        so the backward must pass the None through rather than substitute a default."""
        calls = self._run_backward(
            pytest.MonkeyPatch(),
            torch.empty(104, 1664, dtype=torch.uint8),
            torch.empty(13, 416, dtype=torch.uint8),
            None,
        )
        assert [c["plan"] for c in calls] == [None, None]

    def test_the_before_gather_schedule_gathers_what_it_derived(self, mesh):
        """``qdata_dgrad=None`` derives the pair in the backward; it still gathers.

        ``_quantize_mx`` is a Neuron op, so it is stubbed to reach the gathers.
        """
        mp = pytest.MonkeyPatch()
        plan = mx._DpPlan(
            mesh=mesh["fsdp"], dim=0, degree=FSDP, local_shape=(416, 5120)
        )
        quantize_calls = []

        def fake_quantize(t, k_by_f=False, logical=False):
            quantize_calls.append(dict(shape=tuple(t.shape), k_by_f=k_by_f))
            return (
                torch.empty(104, 1664, dtype=torch.uint8),
                torch.empty(13, 416, dtype=torch.uint8),
            )

        mp.setattr(mx, "_quantize_mx", fake_quantize)
        ctx = SimpleNamespace(
            saved_tensors=(torch.empty(512, 5120), torch.empty(416, 5120)),
            wspec=plan,
            derive_dgrad=True,
            fused_bwd=False,
            logical=False,
        )
        calls = []

        def fake_gather(t, p, dim=None):
            calls.append(dict(shape=tuple(t.shape), plan=p, dim=dim))
            return t

        mp.setattr(mx, "_gather", fake_gather)
        try:
            mx._PrequantMM.backward(ctx, torch.empty(512, 416))
        except Exception:
            pass
        assert len(calls) == 2
        assert all(c["plan"] is plan and c["dim"] is None for c in calls)
        # The dgrad encoding is quantized from the [O, I] shard read K-by-F, not from a
        # transposed copy of it.
        assert quantize_calls == [dict(shape=(416, 5120), k_by_f=True)]


class TestQuantizeScheduleConfig:
    """One knob carries both the opt-in and the schedule, so it has no invalid states."""

    def _converter(self, **kw):
        return mx.NeuronMXFP8LinearConverter(mx.NeuronMXFP8LinearConverter.Config(**kw))

    def test_rejects_quantizable_matmul_subclasses(self):
        from torchtitan.models.gpt_oss.model import ScaledBiasRowwiseLinear

        with pytest.raises(ValueError, match="quantizable_matmul"):
            self._converter(prequantize_weights="before_gather").convert(
                ScaledBiasRowwiseLinear.Config(in_features=512, out_features=512)
            )

    @pytest.mark.parametrize(
        "schedule,resolved", [("before_gather", True), ("after_optimizer", False)]
    )
    def test_the_converter_forwards_the_resolved_bit(self, schedule, resolved):
        """The converter rebuilds the linear's Config from the fields of the one it
        replaces, and this is not one of them. Dropping it leaves the schedule off
        however the recipe is set."""
        out = self._converter(prequantize_weights=schedule).convert(
            mx.MXFP8Linear.Config(in_features=512, out_features=512)
        )
        assert isinstance(out, mx.NeuronMXFP8Linear.Config)
        assert out.quantize_before_gather is resolved

    @pytest.mark.parametrize(
        "setting,schedule",
        [
            (True, "before_gather"),
            ("before_gather", "before_gather"),
            ("after_optimizer", "after_optimizer"),
        ],
    )
    def test_the_schedule_resolves(self, setting, schedule):
        """``True`` means the default schedule, which is before-gather."""
        conv = self._converter(prequantize_weights=setting)
        assert conv._resolve_schedule(conv.config.prequantize_weights) == schedule

    def test_false_leaves_the_fused_path(self):
        assert self._converter().config.prequantize_weights is False
        assert self._converter()._resolve_schedule(False) is None

    def test_an_unknown_schedule_is_rejected(self):
        with pytest.raises(ValueError, match="not a known schedule"):
            self._converter(prequantize_weights="whenever")

    @pytest.mark.parametrize("quantize_before_gather", [True, False])
    def test_the_forward_says_so_when_the_refresh_never_ran(
        self, quantize_before_gather
    ):
        """Both schedules need the plans the refresh resolves, so neither may fall through
        to an AttributeError on the spec attribute."""
        mod = mx.NeuronMXFP8Linear.Config(
            in_features=512,
            out_features=512,
            quantize_before_gather=quantize_before_gather,
        ).build()
        with pytest.raises(RuntimeError, match="refresh_weight_derived_state"):
            mod(torch.empty(4, 512))

    @pytest.mark.parametrize("fused_backward", [True, False])
    def test_the_converter_forwards_fused_backward(self, fused_backward):
        """``backend_options.nki.fused_backward`` reaches the prequant linear's Config;
        unset options mean the two-GEMM backward."""
        from torchao.prototype.mx_formats.neuron_mxfp8 import (
            NeuronMXFP8BackendOptions,
            NkiKernelOptions,
        )

        linear = mx.MXFP8Linear.Config(in_features=512, out_features=512)
        out = self._converter(
            prequantize_weights="before_gather",
            backend_options=NeuronMXFP8BackendOptions(
                nki=NkiKernelOptions(fused_backward=fused_backward)
            ),
        ).convert(linear)
        assert out.fused_backward is fused_backward
        default = self._converter(prequantize_weights="before_gather").convert(linear)
        assert default.fused_backward is False

    @pytest.mark.parametrize("case", ["wrapx", "pe_transpose", "mlir"])
    def test_prequant_rejects_unsupported_backend_options(self, case):
        """The prequant kernels are NKI 1x32 with the DMA transpose; asking for anything
        else is an error, not silently ignored."""
        from torchao.prototype.mx_formats.neuron_mxfp8 import (
            NeuronLowering,
            NeuronMXFP8BackendOptions,
            NkiKernelOptions,
            QuantScheme,
        )

        opts = {
            "wrapx": NeuronMXFP8BackendOptions(
                nki=NkiKernelOptions(quant_scheme=QuantScheme.WRAPX)
            ),
            "pe_transpose": NeuronMXFP8BackendOptions(
                nki=NkiKernelOptions(disable_dma_transpose=True)
            ),
            "mlir": NeuronMXFP8BackendOptions(lowering=NeuronLowering.MLIR),
        }[case]
        conv = self._converter(
            prequantize_weights="before_gather", backend_options=opts
        )
        with pytest.raises(ValueError, match="prequantize_weights supports only"):
            conv.convert(mx.MXFP8Linear.Config(in_features=512, out_features=512))


class TestPrequantFusedBackwardDefault:
    """Unset ``backend_options`` mean the two-GEMM backward; no trn3 needed to resolve it."""

    def test_unset_options_resolve_to_two_gemms(self):
        assert mx.NeuronMXFP8LinearConverter._prequant_fused_backward(None) is False

    def test_explicit_opt_in_is_kept(self):
        from torchao.prototype.mx_formats.neuron_mxfp8 import (
            NeuronMXFP8BackendOptions,
            NkiKernelOptions,
        )

        opts = NeuronMXFP8BackendOptions(nki=NkiKernelOptions(fused_backward=True))
        assert mx.NeuronMXFP8LinearConverter._prequant_fused_backward(opts) is True

    def test_linear_config_defaults_to_two_gemms(self):
        cfg = mx.NeuronMXFP8Linear.Config(in_features=512, out_features=512)
        assert cfg.fused_backward is False


class TestPrequantLogicalLayoutOption:
    """``backend_options.nki.logical_layout`` selects the logical weight encodings."""

    def test_unset_options_are_swizzled(self):
        assert mx.NeuronMXFP8LinearConverter._prequant_logical_layout(None) is False

    def test_explicit_opt_in_is_kept(self):
        from torchao.prototype.mx_formats.neuron_mxfp8 import (
            NeuronMXFP8BackendOptions,
            NkiKernelOptions,
        )

        opts = NeuronMXFP8BackendOptions(nki=NkiKernelOptions(logical_layout=True))
        assert mx.NeuronMXFP8LinearConverter._prequant_logical_layout(opts) is True

    def test_linear_config_defaults_to_swizzled(self):
        cfg = mx.NeuronMXFP8Linear.Config(in_features=512, out_features=512)
        assert cfg.logical_layout is False


class TestPrequantMMDerivesDgradOnlyWhenAsked:
    """``qdata_dgrad=None`` is the signal to derive the pair in the backward.

    Pinned on ``ctx`` rather than through a full forward, because the matmul is a Neuron
    op: these tests must run on CPU.
    """

    class _Ctx:
        def __init__(self):
            self.saved = None

        def save_for_backward(self, *tensors):
            self.saved = tensors

    def _run_forward(self, qdata_dgrad, scale_dgrad):
        ctx = self._Ctx()
        x = torch.empty(4, 8)
        w_local = torch.empty(8, 8)
        try:
            mx._PrequantMM.forward(
                ctx, x, w_local, object(), object(), qdata_dgrad, scale_dgrad, None
            )
        except Exception:
            # The matmul is a Neuron op and will not run here. The ctx bookkeeping under
            # test is deliberately done before it, so it is already set.
            pass
        return ctx, x, w_local

    def test_post_optimizer_quantization_passes_the_dgrad_pair_through(self):
        """Quantized after the optimizer step, so the backward receives the pair."""
        qd, sd = torch.empty(2, 2, dtype=torch.uint8), torch.empty(2, 2)
        ctx, x, _ = self._run_forward(qd, sd)
        assert ctx.derive_dgrad is False
        assert ctx.saved == (x, qd, sd)

    def test_quantize_before_gather_saves_the_shard_instead(self):
        """The shard is a leaf parameter, so saving it costs nothing extra."""
        ctx, x, w_local = self._run_forward(None, None)
        assert ctx.derive_dgrad is True
        assert ctx.saved == (x, w_local)


# --- an FSDP-only mesh: no TP axis -------------------------------------------------


class TestTheFsdpOnlyMesh:
    """The prequant path with no TP axis, which ``before_gather`` used to reject.

    A DTensor on the fixture's ``fsdp`` submesh is an FSDP-only parameter: ``_build_spec``
    finds the DP axis and has no other axis to call TP. Using the submesh keeps one fake
    process group for the module. What these pin is that only a plain tensor reaches the
    quantizer or the Function, under either schedule.
    """

    @pytest.fixture
    def raw_1d(self, mesh):
        """A weight sharded on the DP axis alone. Dims satisfy _check_shard both ways."""
        return DTensor.from_local(
            torch.empty(416, 5120), mesh["fsdp"], [Shard(0)], run_check=False
        )

    def _run_forward(self, raw, monkeypatch, *, quantize_before_gather):
        """``_prequant_forward`` on an FSDP-only module, recording what it hands out."""
        seen = {}

        def fake_quantize(t, logical=False):
            seen["quantize_arg"] = t
            return (
                torch.empty(8, 16, dtype=torch.uint8),
                torch.empty(1, 16, dtype=torch.uint8),
            )

        class _FakeMM:
            @staticmethod
            def apply(x, w_edge, *rest):
                seen["w_edge"] = w_edge
                return torch.empty(4, 7)

        monkeypatch.setattr(mx, "_quantize_mx", fake_quantize)
        monkeypatch.setattr(mx, "_gather", lambda t, plan, dim=None: t)
        monkeypatch.setattr(mx, "_PrequantMM", _FakeMM)

        spec = mx._build_spec(raw)
        mod = SimpleNamespace(
            bias=None, _parameters={"weight": raw}, _fused_bwd=True, _logical=False
        )
        setattr(mod, mx._SPEC, spec)
        setattr(mod, mx._WSPEC, mx._build_wspec(spec, raw))
        setattr(mod, mx._TPSPEC, mx._build_tpspec(spec, raw))
        setattr(mod, mx._QBG, quantize_before_gather)
        kw = dict(dtype=torch.uint8)
        setattr(
            mod,
            mx._OPERANDS,
            None
            if quantize_before_gather
            else mx._PrequantWeightOperands(
                qdata_fprop=torch.empty(8, 16, **kw),
                scale_fprop=torch.empty(1, 16, **kw),
                qdata_dgrad=torch.empty(8, 16, **kw),
                scale_dgrad=torch.empty(1, 16, **kw),
            ),
        )
        out = mx._prequant_forward(mod, torch.empty(4, 32))
        return out, seen

    def test_before_gather_quantizes_a_plain_tensor(self, raw_1d, monkeypatch):
        """The case that used to raise: the NKI quantizer cannot take a DTensor."""
        out, seen = self._run_forward(raw_1d, monkeypatch, quantize_before_gather=True)
        assert not isinstance(seen["quantize_arg"], DTensor)
        assert not isinstance(seen["w_edge"], DTensor)
        assert tuple(out.shape) == (4, 7)

    def test_after_optimizer_also_crosses_as_a_plain_tensor(self, raw_1d, monkeypatch):
        """The pre-existing schedule had the same exposure and no guard."""
        out, seen = self._run_forward(raw_1d, monkeypatch, quantize_before_gather=False)
        assert "quantize_arg" not in seen, "nothing is quantized in the forward here"
        assert not isinstance(seen["w_edge"], DTensor)
        assert tuple(out.shape) == (4, 7)

    def test_the_refresh_no_longer_rejects_before_gather(self, raw_1d):
        """It returns early under before_gather, so this reaches no Neuron op."""
        mod = mx.NeuronMXFP8Linear.Config(in_features=5120, out_features=416).build()
        mod._parameters["weight"] = raw_1d
        setattr(mod, mx._QBG, True)
        mod.refresh_weight_derived_state()
        assert getattr(mod, mx._TPSPEC) is None
        assert getattr(mod, mx._OPERANDS) is None, "before_gather caches nothing"
