# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""MXFP8 weight pre-quantization for SimpleFSDP.

The stock MXFP8 path all-gathers a bf16 weight and quantizes it inside the GEMM every
step. This path quantizes each rank's local shard instead, so the forward all-gathers
1-byte fp8 plus its e8m0 scale rather than bf16.

Opt in through the config: attach ``NeuronMXFP8LinearConverter`` with
``prequantize_weights`` set to a schedule in a recipe. The converter swaps each
``MXFP8Linear`` for a ``NeuronMXFP8Linear`` whose ``forward`` consumes pre-quantized
encodings; where those encodings come from is what the schedule decides, below. Under
``"after_optimizer"`` they are built by ``refresh_weight_derived_state``, which the
trainer calls after init_weights, after checkpoint load, and after each
optimizer step -- the analogue of ``precompute_float8_dynamic_scale_for_fsdp``.

Two encodings are needed because MX block scaling runs along the *contraction* axis,
which differs between the two GEMMs that consume the weight:

    forward  out    = x @ W.T        contracts in_features   -> blocks along in
    dgrad    grad_x = grad_out @ W   contracts out_features  -> blocks along out

so the fprop encoding comes from ``W`` read as ``[F, K]`` and the dgrad one from ``W`` read as
``[K, F]`` (the quantize kernel takes either orientation, so ``W.t()`` is never
materialized). They are separately quantized rather than derived from each other -- see
``_PrequantWeightOperands`` for why one is not the transpose of the other.

The packed layout is 1x32: a row's position depends only on its K offset, so per-rank
encodings concatenate into the whole-tensor encoding and the forward can all-gather them.

``backend_options.nki.logical_layout=True`` keeps both encodings in the logical layout instead -- the
layout ``aten::quantize_mx`` (the MLIR path) returns: data shaped like the ``[O, I]`` weight,
scales blocked along the contraction dim in place (fprop ``[O, I/32]``, dgrad ``[O/32, I]``).
Same values, rearranged, and every encoding sits on the weight's own dims, so its gather dim
is the weight's DP dim. The matmuls transpose a logical encoding into their swizzled form on
each load, so it costs kernel time the swizzled layout does not.

WHEN THE ENCODINGS ARE PRODUCED: TWO SCHEDULES
-----------------------------------------------
``prequantize_weights`` names the schedule as well as enabling the path, so there is no
way to express "on but unscheduled". Both schedules run the same two quantize calls per
linear per optimizer step and differ only in how long each encoding lives.

``"after_optimizer"`` builds both in ``refresh_weight_derived_state`` and stores them on
the module, so both stay resident: ``2 * (1 + 1/32)`` = 2.0625 bytes per weight element
per rank, for as long as the model is loaded.

``"before_gather"`` derives each from the local shard immediately before its own
all-gather, and it dies with the matmul that reads it::

    forward   quantize the shard       -> gather -> fprop matmul -> dead
    backward  quantize the shard K-by-F -> gather -> dgrad matmul -> dead

The saving is exactly that residency: both schedules produce the same encodings and move
the same bytes through the same collectives. ``"before_gather"`` additionally pays the
fprop quantize three times per linear under Full AC instead of two, which is the reason
``"after_optimizer"`` is still available.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import get_args, NamedTuple

import torch
import torch.distributed._functional_collectives as funcol
from torch._dynamo import lookup_backend
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard, Placement

from torchtitan.components.quantization.mx import (
    MXFP8Linear,
    MXFP8LinearConverter,
    MXFP8PrequantSchedule as _Schedule,
)
from torchtitan.models.common.nn_modules import Linear
from torchtitan.tools.utils import has_neuron_capability

from torchtitan_neuron.components.quantization import torchao_supports_neuron

logger = logging.getLogger(__name__)

FP8_DTYPE = torch.float8_e4m3fn

# Floor on the contraction dim of each encoding, and the K period of the dense scale
# layout: a scale row covers 32 K and its index depends only on its K offset, so
# 32-aligned per-rank encodings reassemble into a GATHERED one exactly. Below the floor
# the matmul pairs mismatched K silently. Needs the quantize kernel's K % 32 support;
# older nkilib accepts only multiples of 128.
MIN_K = 32
MIN_F = 8

__all__ = ["NeuronMXFP8Linear", "NeuronMXFP8LinearConverter"]

# Attribute name the refresh writes and the forward reads.
_OPERANDS = "_mxfp8_operands"
_QBG = "_mxfp8_quantize_before_gather"


def _logical_kwargs(logical: bool, rhs_k_by_f: bool = False) -> dict[str, bool]:
    """Op kwargs selecting the logical layout; empty when swizzled, so torchao builds that
    predate the arguments keep working."""
    if not logical:
        return {}
    return {"logical_layout": True, **({"rhs_k_by_f": True} if rhs_k_by_f else {})}


@dataclass(frozen=True, slots=True)
class _PrequantWeightOperands:
    """The MXFP8 encodings derived from one local weight shard.

    For a local shard ``[O, I]``, swizzled (contraction dim leading):

        fprop (contracts I)   qdata [I/4, O*4]   scale [I/32, O]
        dgrad (contracts O)   qdata [O/4, I*4]   scale [O/32, I]

    and logical (``NkiKernelOptions.logical_layout``, the weight's own dims):

        fprop (contracts I)   qdata [O, I]       scale [O, I/32]
        dgrad (contracts O)   qdata [O, I]       scale [O/32, I]

    Fields are distinct allocations so the refresher can refill them in place. Field order is
    the gather order in ``_prequant_forward``.
    """

    qdata_fprop: torch.Tensor
    scale_fprop: torch.Tensor
    qdata_dgrad: torch.Tensor
    scale_dgrad: torch.Tensor

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f.name) for f in fields(self))


def _quantize_mx(t: torch.Tensor, k_by_f: bool = False, logical: bool = False):
    """Quantize to packed MXFP8, contracting over ``t``'s LAST dim, or its FIRST with ``k_by_f``.

    Returns ``(data [K/4, F*4], scales [K/32, F])`` for ``t`` of shape ``[F, K]`` (or
    ``[K, F]`` with ``k_by_f``). The contraction dim leads both packed results, which is why
    the gather placements invert. Logical: data shaped like ``t``, scales with its K dim
    divided by 32.
    """
    if t.dtype not in (torch.bfloat16, torch.float16):
        t = t.to(torch.bfloat16)
    if not t.is_contiguous():
        t = t.contiguous()
    return torch.ops.neuron.quantize_mx_nki(
        t, FP8_DTYPE, k_by_f, **_logical_kwargs(logical)
    )


def _build_operands(
    shard: torch.Tensor, logical: bool = False
) -> _PrequantWeightOperands:
    """Quantize a local weight shard into both encodings.

    The dgrad encoding is quantized from the same ``[O, I]`` shard read K-by-F (contracting
    ``O``) rather than derived from the fprop one. They are differently packed, not
    transposes: the x4 interleave runs along the contraction axis, so fprop's qdata is
    ``[I/4, O*4]`` and dgrad's is ``[O/4, I*4]``. No transpose converts between those
    shapes, hence two quantize calls. In the logical layout both are ``[O, I]``, but blocked
    along different dims, so it is still two calls.
    """
    return _PrequantWeightOperands(
        *_quantize_mx(shard, logical=logical),
        *_quantize_mx(shard, k_by_f=True, logical=logical),
    )


def _check_shard(name: str, o: int, i: int) -> None:
    """Validate a local weight shard against the NKI quantize kernel's constraints.

    ``K`` must be a multiple of ``MIN_K`` and the free dim ``F`` of ``MIN_F``. Both
    encodings come from the same shard with the roles swapped, so each dim has to satisfy
    both bounds.
    """
    for dim_name, k, f in (("fprop", i, o), ("dgrad", o, i)):
        if k % MIN_K:
            raise ValueError(
                f"{name}: {dim_name} encoding contracts over {k}, which must be a "
                f"multiple of {MIN_K}; got {k % MIN_K} left over. Concatenated per-rank "
                f"encodings are otherwise read with mismatched K -- silently, as ~100% "
                f"error or nan. The two encodings contract opposite dims, so sharding "
                f"out_features puts the DP split on the dgrad encoding's K, giving an "
                f"exact forward and a nan backward. Shard the other axis, reduce the "
                f"FSDP degree, or widen the model dim."
            )
        if f % MIN_F:
            raise ValueError(
                f"{name}: {dim_name} encoding's free dim ({f}) must be a multiple of "
                f"{MIN_F}; got {f} % {MIN_F} = {f % MIN_F}."
            )


class _MeshSpec(NamedTuple):
    """Where one weight's DP axes are, and how its fprop encoding is placed.

    ``fprop_pl`` is in PACKED coordinates, contraction dim leading, so it is the weight's
    own placements with dims 0 and 1 flipped. ``dp_replicate_axis`` is the HSDP replica
    axis, or None. Built by ``_build_spec``.
    """

    mesh: DeviceMesh
    dp_axis: int
    fprop_pl: list[Placement]
    tp_mesh: DeviceMesh | None
    dp_replicate_axis: int | None = None


class _DpPlan(NamedTuple):
    """The DP collective plan shared by the weight gradient and the dgrad encoding.

    ``mesh`` is the 1D DP shard submesh -- all either collective needs, since ``_gather``
    builds a 1D DTensor on it and funcol takes a ``DeviceMesh`` as its group. ``dim`` serves
    both users because neither flips relative to the weight. ``replicate_mesh`` is the
    ``dp_replicate`` submesh under HSDP; only the weight gradient uses it, since the weight
    is replicated along that axis. Built by ``_build_wspec``.
    """

    mesh: DeviceMesh
    dim: int
    degree: int
    local_shape: tuple[int, ...]
    replicate_mesh: DeviceMesh | None = None


class _PrequantMM(torch.autograd.Function):
    """``x @ W.T`` from pre-quantized weight encodings.

    ``qdata_dgrad``/``scale_dgrad`` are ``None`` when the caller quantizes before each
    gather rather than after the optimizer step: the backward then derives the dgrad
    pair from ``w_local`` instead of receiving it. See ``quantize_before_gather``.

    ``w_local`` carries the gradient edge back to the parameter; without it ``grad_w`` is
    discarded and the linear stays frozen. It must be ``raw.to_local()``: ``mod.weight``
    would re-introduce the bf16 all-gather, and a DTensor cannot cross this boundary. It
    is read only when the dgrad pair has to be derived.
    """

    @staticmethod
    def forward(
        ctx,
        x,
        w_local,
        qdata_fprop,
        scale_fprop,
        qdata_dgrad,
        scale_dgrad,
        wspec,
        tuned_configs=None,
        fused_bwd=False,
        logical=False,
    ):
        ctx.derive_dgrad = qdata_dgrad is None
        if ctx.derive_dgrad:
            # Save the shard to quantize from.
            ctx.save_for_backward(x, w_local)
        else:
            ctx.save_for_backward(x, qdata_dgrad, scale_dgrad)
        ctx.wspec = wspec
        ctx.tuned_configs = tuned_configs
        ctx.fused_bwd = fused_bwd
        ctx.logical = logical
        return torch.ops.neuron.prequantized_mx_scaled_mm_nki(
            x,
            qdata_fprop,
            scale_fprop,
            x.dtype,
            FP8_DTYPE,
            ctx.tuned_configs,
            **_logical_kwargs(logical),
        )

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.derive_dgrad:
            x, w_local = ctx.saved_tensors
            # Quantized HERE so the encoding does not outlive the matmul that reads it.
            # No detach needed, unlike the forward: grad is off inside backward.
            qdata_dgrad, scale_dgrad = _quantize_mx(
                w_local, k_by_f=True, logical=ctx.logical
            )
        else:
            x, qdata_dgrad, scale_dgrad = ctx.saved_tensors
        grad_out = grad_out.contiguous()

        # The dgrad pair arrives as this rank's local shard, on wspec's own dim.
        qdata_dgrad = _gather(qdata_dgrad, ctx.wspec)
        scale_dgrad = _gather(scale_dgrad, ctx.wspec)

        if ctx.fused_bwd:
            # Both GEMMs in one kernel, dY and x in natural layout: no host transposes.
            if not hasattr(torch.ops.neuron, "prequantized_mx_linear_backward_nki"):
                raise RuntimeError(
                    "fused_backward needs torchao's "
                    "neuron::prequantized_mx_linear_backward_nki, which is not "
                    "registered: this torchao predates it, or its nkilib "
                    "matmul_mxfp8_backward import failed."
                )
            grad_x, grad_w = torch.ops.neuron.prequantized_mx_linear_backward_nki(
                grad_out,
                qdata_dgrad,
                scale_dgrad,
                x,
                grad_out.dtype,
                FP8_DTYPE,
                ctx.tuned_configs,
                **_logical_kwargs(ctx.logical),
            )
        else:
            # grad_x = grad_out @ W : contract out_features, so rhs is the [I, O] encoding
            # (logical: the [O, I] encoding read K-by-F).
            grad_x = torch.ops.neuron.prequantized_mx_scaled_mm_nki(
                grad_out,
                qdata_dgrad,
                scale_dgrad,
                grad_out.dtype,
                FP8_DTYPE,
                ctx.tuned_configs,
                **_logical_kwargs(ctx.logical, rhs_k_by_f=True),
            )

            # grad_W = grad_out.T @ x : both operands are activations, so the fully fused
            # op quantizes them inline. It computes lhs @ rhs.T, so rhs is x.T. Pinned to
            # 1x32 to match the 1x32 weight encodings every other GEMM here uses.
            grad_w = torch.ops.neuron.fused_quantize_mx_scaled_mm_nki(
                grad_out.t().contiguous(),
                x.t().contiguous(),
                grad_out.dtype,
                FP8_DTYPE,
                ctx.tuned_configs,
                "1x32",
            )
        # Positions: x, w_local, qdata_fprop, scale_fprop, qdata_dgrad, scale_dgrad, wspec,
        # tuned_configs, fused_bwd, logical
        return (
            grad_x,
            _reduce_wgrad(grad_w, ctx.wspec),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _reduce_wgrad(grad_w, wspec):
    """Reduce the DP-whole weight gradient into the parameter's local shard.

    ``grad_w`` is one addend of the reduction SimpleFSDP's parametrization backward would
    otherwise have done; it declares ``Partial(reduce_op="sum")`` on every DP axis. So sum
    over both: reduce-scatter along the shard axis, then all-reduce across replicas --
    scatter first so each rank all-reduces only its own slice. Plain tensors in and out,
    since a DTensor cannot cross the Function boundary.

    It also casts to ``mixed_precision_reduce`` first, which these kernels cannot inherit:
    they return ``grad_out``'s bf16. fp32 is hardcoded because that config field is
    ``Literal["float32"]``.
    """
    if wspec is None or (wspec.degree == 1 and wspec.replicate_mesh is None):
        return grad_w
    out = grad_w.to(torch.float32)
    if wspec.degree > 1:
        out = funcol.reduce_scatter_tensor(out.contiguous(), "sum", wspec.dim, wspec.mesh)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = out.wait()
    if wspec.replicate_mesh is not None:
        out = funcol.all_reduce(out.contiguous(), "sum", wspec.replicate_mesh)
        if isinstance(out, funcol.AsyncCollectiveTensor):
            out = out.wait()
    if tuple(out.shape) != tuple(wspec.local_shape):
        raise RuntimeError(
            f"prequant wgrad came out {tuple(out.shape)} but the parameter's local shard "
            f"is {tuple(wspec.local_shape)}; grad_w was {tuple(grad_w.shape)}, scattered "
            f"on dim {wspec.dim} over {wspec.degree} ranks. grad_w must be DP-whole and "
            "TP-sharded exactly as the parameter -- see _build_tpspec."
        )
    return out


_DP_MESH_NAMES = ("dp_shard_cp", "dp_shard", "fsdp", "dp")
_DP_REPLICATE_MESH_NAME = "dp_replicate"


# Attribute names the refresher writes and the forward reads: the gather plan, the weight
# gradient's DP plan, and how the TP axis labels the local output and activation gradient.
_SPEC = "_mxfp8_mesh_spec"
_WSPEC = "_mxfp8_wgrad_spec"
_TPSPEC = "_mxfp8_tp_spec"


def _retarget(p, new_dim):
    """Same placement type, moved to ``new_dim``.

    ``_StridedShard``'s ``split_factor`` must be carried over: when TP has already
    split a dim, FSDP's split of that same dim is interleaved, and reassembling it as
    a plain ``Shard`` would concatenate the pieces in the wrong order -- silently
    wrong weights rather than an error.
    """
    if isinstance(p, _StridedShard):
        return _StridedShard(new_dim, split_factor=p.split_factor)
    if isinstance(p, Shard):
        return Shard(new_dim)
    return p


def _placements(raw_placements, transposed: bool):
    out = []
    for p in raw_placements:
        d = getattr(p, "dim", None)
        if d in (0, 1) and transposed:
            out.append(_retarget(p, 1 - d))
        else:
            out.append(p)
    return list(out)


def _build_spec(raw):
    """Gather plan for one weight, from the RAW parameter.

    ``mod.weight`` runs the parametrization and returns the gathered tensor;
    ``_parameters["weight"]`` is the only place the ``fsdp`` axis is visible.

    Returns a ``_MeshSpec``, or None with no DP axis.
    """
    if not isinstance(raw, DTensor):
        return None
    # _placements only flips dims 0 and 1, so a non-matrix weight would come back
    # unflipped rather than raising.
    assert raw.ndim == 2, f"prequant expects a 2D weight, got {tuple(raw.shape)}"
    mesh = raw.device_mesh
    names = list(mesh.mesh_dim_names or [])
    dp_i = next((i for i, n in enumerate(names) if n in _DP_MESH_NAMES), None)
    if dp_i is None:
        return None
    rep_i = next((i for i, n in enumerate(names) if n == _DP_REPLICATE_MESH_NAME), None)
    tp_names = tuple(n for i, n in enumerate(names) if i not in (dp_i, rep_i))
    return _MeshSpec(
        mesh=mesh,
        dp_axis=dp_i,
        dp_replicate_axis=rep_i,
        fprop_pl=_placements(raw.placements, True),
        tp_mesh=mesh[tp_names] if tp_names else None,
    )


def _shard_dim(placement):
    """The tensor dim a placement shards, or None if it shards nothing.

    Neither ``isinstance(p, Shard)`` nor ``p.is_shard()`` works: in some builds
    ``_StridedShard`` subclasses neither and returns False, silently turning an
    FSDP-sharded parameter into an unsharded one. ``dim`` is the signal that holds.
    """
    return getattr(placement, "dim", None)


def _is_strided(placement) -> bool:
    """Whether a placement interleaves its shards, for the same build-portability reason."""
    return hasattr(placement, "split_factor")


def _build_wspec(spec, raw):
    """DP plan for the weight gradient's reduction and the dgrad encoding's gather.

    ``grad_w`` comes out DP-whole and TP-sharded as the parameter is, so this costs no more
    than the non-prequant path. Returns a ``_DpPlan``, or None when the DP shard axis shards
    nothing.
    """
    if spec is None or not isinstance(raw, DTensor):
        return None
    dp_dim = _shard_dim(raw.placements[spec.dp_axis])
    if dp_dim is None:
        return None
    names = list(spec.mesh.mesh_dim_names or [])
    rep = spec.dp_replicate_axis
    return _DpPlan(
        mesh=spec.mesh[names[spec.dp_axis]],
        dim=dp_dim,
        degree=spec.mesh.size(spec.dp_axis),
        local_shape=tuple(raw._local_tensor.shape),
        replicate_mesh=None if rep is None else spec.mesh[names[rep]],
    )


# How a TP axis labels the output and the activation gradient, given what the parameter
# shards on that axis. Resolved eagerly; the concrete dim is filled in by the forward,
# which is the only place that knows the activation's rank.
_SHARD_LAST, _PARTIAL, _REPLICATE = "shard_last", "partial", "replicate"


def _build_tpspec(spec, raw):
    """Placements for the activation boundary of the pre-quantized matmul.

    Row parallel makes the local output a partial sum and the activation gradient this rank's
    in_features shard; column parallel swaps the two. Declaring them lets DTensor issue the
    collective outside the traced Function.

    Returns (tp_mesh, out_kinds, grad_kinds), or None with no TP axis.
    """
    if spec is None or not isinstance(raw, DTensor):
        return None
    if spec.tp_mesh is None:
        return None
    out_kinds, grad_kinds = [], []
    for i in range(spec.mesh.ndim):
        if i in (spec.dp_axis, spec.dp_replicate_axis):
            continue
        p = raw.placements[i]
        d = _shard_dim(p)
        if d is not None and _is_strided(p):
            raise RuntimeError(
                f"MXFP8 prequant cannot place the weight gradient: axis "
                f"{(spec.mesh.mesh_dim_names or [])[i]!r} is {p}, and a strided shard on "
                "a non-DP axis means this rank's slice of the gradient is not contiguous. "
                "Only the DP axis may be strided."
            )
        if d == 1:
            out_kinds.append(_PARTIAL)
            grad_kinds.append(_SHARD_LAST)
        elif d == 0:
            out_kinds.append(_SHARD_LAST)
            grad_kinds.append(_PARTIAL)
        else:
            out_kinds.append(_REPLICATE)
            grad_kinds.append(_REPLICATE)
    return (
        spec.tp_mesh,
        tuple(out_kinds),
        tuple(grad_kinds) if _PARTIAL in grad_kinds else None,
    )


def _placement_for(kind: str, last_dim: int):
    if kind == _SHARD_LAST:
        return Shard(last_dim)
    if kind == _PARTIAL:
        return Partial()
    return Replicate()


def _gather(t, plan, dim=None):
    """All-gather one local encoding over the DP axis, in either direction.

    ``dim`` defaults to ``plan.dim``, which is the dgrad encoding's; the forward passes the
    fprop encoding's flipped dim.

    Plain ``Shard`` even when the parameter's DP axis is ``_StridedShard``: the striding
    describes the global FSDP-by-TP interleave, and a DP-only gather holds TP fixed, where
    the pieces are contiguous.

    Rides as ``uint8`` because fp8 collectives corrupt silently -- the dispatcher admits
    only {Float, Half, BFloat16, Int, Bool, ComplexFloat} and casts the rest to Int.
    """
    if plan is None or plan.degree == 1:
        return t
    if dim is None:
        dim = plan.dim
    elem_dtype = t.dtype
    payload = t if elem_dtype == torch.uint8 else t.view(torch.uint8)
    d = DTensor.from_local(payload, plan.mesh, (Shard(dim),), run_check=False)
    out = d.redistribute(placements=(Replicate(),)).to_local()
    if elem_dtype != torch.uint8:
        out = out.view(elem_dtype)
    return out


def _prequant_forward(self, input: torch.Tensor) -> torch.Tensor:
    """Replacement ``MXFP8Linear.forward`` that consumes pre-quantized weights.

    Everything crossing ``_PrequantMM`` is a plain local tensor: Dynamo flattens tensor
    subclasses at a traced Function boundary, so all sharding stays out here.
    """
    quantize_before_gather = getattr(self, _QBG, False)
    operands = getattr(self, _OPERANDS, None)
    # Both schedules need the plans, and only after_optimizer needs the encodings, so the
    # plans are what tells us the refresh has run at all.
    if not hasattr(self, _SPEC) or (operands is None and not quantize_before_gather):
        raise RuntimeError(
            "MXFP8 pre-quantized weights are missing. refresh_weight_derived_state() "
            "must run once after init_weights and before the first forward."
        )
    spec = getattr(self, _SPEC)
    wspec = getattr(self, _WSPEC)
    tpspec = getattr(self, _TPSPEC)
    # The RAW sharded parameter, not self.weight: reading the property would run the
    # parametrization and all-gather the bf16 weight. Passed only as a grad edge.
    raw = self._parameters.get("weight")

    if tpspec is None:
        # No TP axis: the activation and output are already plain. The weight still goes
        # through to_local() -- same edge the TP branch takes, and differentiable either
        # way -- because a DTensor cannot cross the Function boundary.
        tp_mesh, out_kinds, grad_kinds = None, None, None
        local_in, w_edge = input, raw.to_local()
    else:
        tp_mesh, out_kinds, grad_kinds = tpspec
        last = input.ndim - 1
        local_in = input.to_local(
            grad_placements=(
                None
                if grad_kinds is None
                else [_placement_for(k, last) for k in grad_kinds]
            )
        )
        w_edge = raw.to_local()

    local_shape = local_in.shape
    x = local_in.reshape(-1, local_shape[-1])

    # The encodings cross the autograd boundary as separate positional tensors, not as
    # the operands object: tensors reached through a dataclass argument are not graph
    # inputs to a traced autograd.Function, so the collectives producing them would fall
    # outside the graph. The grouping is for the module state and the quantizer.
    #
    # Only the fprop pair is gathered; the dgrad pair crosses as this rank's local shard
    # and the backward gathers it. The swizzled fprop encoding's dims flip relative to the
    # weight's, so its gather dim comes off the fprop placements rather than wspec's
    # default; a logical one keeps the weight's dims, so it takes the default.
    if quantize_before_gather:
        qdata_fprop, scale_fprop = _quantize_mx(w_edge.detach(), logical=self._logical)
        qdata_dgrad, scale_dgrad = None, None
    else:
        qdata_fprop, scale_fprop = operands.qdata_fprop, operands.scale_fprop
        qdata_dgrad, scale_dgrad = operands.qdata_dgrad, operands.scale_dgrad

    fprop_dim = (
        None
        if spec is None or self._logical
        else _shard_dim(spec.fprop_pl[spec.dp_axis])
    )
    out = _PrequantMM.apply(
        x,
        w_edge,
        _gather(qdata_fprop, wspec, fprop_dim),
        _gather(scale_fprop, wspec, fprop_dim),
        qdata_dgrad,
        scale_dgrad,
        wspec,
        getattr(self, "nki_tuned_configs", None),
        self._fused_bwd,
        self._logical,
    )
    out = out.reshape(*local_shape[:-1], out.shape[-1])
    if tp_mesh is not None:
        out = DTensor.from_local(
            out,
            tp_mesh,
            [_placement_for(k, out.ndim - 1) for k in out_kinds],
            run_check=False,
        )
    if self.bias is not None:
        out = out + self.bias.to(out.dtype)
    return out


def _neuron_backend(gm, example_inputs):
    """Resolve the Neuron backend at first compile rather than at decoration.

    ``torch.compile`` looks a *named* backend up eagerly, so ``backend="neuron"`` on a
    decorator would raise ``InvalidBackend`` at import on a host without torch-neuronx; a
    callable is stored as-is. The backend is fixed because this path calls
    ``torch.ops.neuron`` directly.
    """
    return lookup_backend("neuron")(gm, example_inputs)


@torch.compile(backend=_neuron_backend, dynamic=False)
@torch.no_grad()
def _refill(
    shard: torch.Tensor, operands: list[torch.Tensor], logical: bool = False
) -> None:
    """Quantize one shard and refill its four operands, as one compiled graph.

    A flat list rather than the dataclass so there are no Python-object arguments and the
    refresh traces as one graph. That is what makes it cheap: the compiler sees the
    quantize output and its only consumer -- the copy into a known destination -- and
    allocates the output *at* the destination, eliding the copy. Eagerly, each copy is a
    1-byte-dtype host round trip. ``operands`` is in field order.

    ``dynamic=False`` because the linears have several distinct shard shapes, and on the
    second one Dynamo would otherwise mark the dims dynamic and retrace with symbolic
    sizes, which the NKI kernel rejects outright (``NkiTensor.__init__ does not accept
    dynamic shape dims``). Specializing gives one static graph per distinct shape.
    """
    fresh = (
        *_quantize_mx(shard, logical=logical),
        *_quantize_mx(shard, k_by_f=True, logical=logical),
    )
    for i, value in enumerate(fresh):
        operands[i].copy_(value)


if MXFP8Linear is not None:
    from torchtitan_neuron.components.quantization.mx_fused import (
        _get_neuron_mxfp8_fused_linear_cls,
        NeuronMXFP8FusedLinear,
    )

    class NeuronMXFP8Linear(MXFP8Linear):
        """MXFP8Linear that pre-quantizes its weight shard once per optimizer step.

        ``forward`` consumes the packed encodings; ``refresh_weight_derived_state``
        rebuilds them from the current shard and is called by the trainer after
        init_weights, after checkpoint load, and after each optimizer step.
        """

        dp_shard_dim_multiple_of: int = MIN_K
        """Let SimpleFSDP pick this module's shard dim, keeping it a multiple of MIN_K.

        Declaring this opts out of the default dim-0 sharding: FSDP chooses per
        parameter instead (see ``shard_aligned_dim``). Not a ``Config`` field, because
        the quantize kernel fixes the value rather than a recipe choosing it.
        """

        @dataclass(kw_only=True, slots=True)
        class Config(MXFP8Linear.Config):
            quantize_before_gather: bool = False
            """Resolved by the converter from ``prequantize_weights``; see it for both
            schedules and the tradeoff between them."""
            fused_backward: bool = False
            """grad_x and grad_w in one NKI kernel that reads grad_out and x in natural
            layout, vs two matmuls with host transposes of both for grad_w. Set by the
            converter from ``backend_options.nki.fused_backward``; off by default, as in
            torchao's ``NkiKernelOptions``."""
            logical_layout: bool = False
            """Keep both weight encodings in the logical layout (``aten::quantize_mx``'s)
            rather than nkilib's swizzled one; costs the matmuls a conversion per loaded
            block. Set by the converter from ``backend_options.nki.logical_layout``."""

        def __init__(self, config: Config):
            super().__init__(config)
            setattr(self, _OPERANDS, None)
            setattr(self, _QBG, config.quantize_before_gather)
            self._fused_bwd = config.fused_backward
            self._logical = config.logical_layout

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return _prequant_forward(self, input)

        @torch.no_grad()
        def refresh_weight_derived_state(self) -> None:
            """Re-quantize this rank's weight shard (fprop + dgrad encodings).

            Reads ``_parameters["weight"]``, NOT ``self.weight``: the latter is a property
            that runs SimpleFSDP's parametrization and returns the already-gathered weight.
            We want the local shard -- quantize 1/FSDP of the weight and all-gather 1 byte
            per element instead of 2.

            Under ``quantize_before_gather`` there is nothing to refresh: the encodings are
            derived at each use. The specs are still resolved here, because that is also
            where the shard is validated against the kernel bounds.
            """
            raw = self._parameters.get("weight")
            local = raw._local_tensor if isinstance(raw, DTensor) else raw
            if local is None or local.ndim != 2:
                return
            inner = getattr(local, "_tensor", local)

            # Mesh layout is fixed for the run, so resolve the gather plans once, and
            # validate the local shard against the kernel bounds on that first pass.
            if not hasattr(self, _SPEC):
                _check_shard(type(self).__name__, local.shape[0], local.shape[1])
                spec = _build_spec(raw)
                setattr(self, _SPEC, spec)
                setattr(self, _WSPEC, _build_wspec(spec, raw))
                setattr(self, _TPSPEC, _build_tpspec(spec, raw))

            if getattr(self, _QBG, False):
                return

            # Refill IN PLACE. Rebinding would hand the module new tensor objects each
            # step while the compiled graph still holds the ones it captured on the first
            # trace, so the linears would keep reading step-0 encodings. No version-counter
            # guard is needed: refresh runs after backward has consumed them.
            operands = getattr(self, _OPERANDS)
            if operands is None:
                # Allocating, so it cannot go through the compiled refill; this also
                # fixes the shapes that refill is checked against.
                setattr(self, _OPERANDS, _build_operands(inner, self._logical))
                return
            _refill(inner, list(operands.tensors()), self._logical)

    class NeuronMXFP8LinearConverter(MXFP8LinearConverter):
        """The Neuron MXFP8 dense-linear impl, registered as ``MXFP8LinearConverter``'s
        Neuron converter (recipes name the base class). Two paths, by option on the base
        ``MXFP8LinearConverter.Config``:

        * default (``prequantize_weights=False``): the fused path -- each linear becomes a
          ``NeuronMXFP8FusedLinear`` whose forward runs the Neuron fused op;
          ``backend_options`` tunes that kernel.
        * ``prequantize_weights`` set to a schedule: the pre-quantized SimpleFSDP weight
          path (``NeuronMXFP8Linear``); see the module docstring for the schedules.
        """

        def __init__(self, config):
            super().__init__(config)
            # Both paths dispatch to the fork's neuron ops, so fail fast with a clear
            # message when the torchao Neuron build or a trn3 device is missing -- rather
            # than later on a None.Config deref or an op-not-found.
            if not torchao_supports_neuron():
                raise ImportError(
                    "NeuronMXFP8LinearConverter requires the torchao build with Neuron "
                    "MXFP8 support (the neuron:: custom ops)."
                )
            if not has_neuron_capability("mxfp8"):
                raise ValueError("Neuron MXFP8 is only supported on trn3 or later")
            # Resolved once here: this both validates the value and is what convert reads.
            self._schedule = self._resolve_schedule(config.prequantize_weights)

        @staticmethod
        def _resolve_schedule(
            prequantize_weights: bool | _Schedule,
        ) -> _Schedule | None:
            """The schedule to run, or None for the fused path. Raises on a bad value."""
            if prequantize_weights is True:
                return "before_gather"
            if prequantize_weights is False:
                return None
            if prequantize_weights not in get_args(_Schedule):
                raise ValueError(
                    f"prequantize_weights={prequantize_weights!r} is not a known "
                    f"schedule; expected one of {get_args(_Schedule)}, True for the "
                    "default schedule, or False."
                )
            return prequantize_weights

        @staticmethod
        def _prequant_fused_backward(backend_options) -> bool:
            """``backend_options.nki.fused_backward`` for the prequant path. Its kernels are
            NKI 1x32 with the DMA transpose, so any other option is rejected rather than
            ignored."""
            from torchao.prototype.mx_formats.neuron_mxfp8 import (
                NeuronLowering,
                NeuronMXFP8BackendOptions,
                QuantScheme,
            )

            opts = backend_options or NeuronMXFP8BackendOptions()
            if (
                opts.lowering is not NeuronLowering.NKI
                or opts.nki.quant_scheme is not QuantScheme.ONE_X32
                or opts.nki.disable_dma_transpose
            ):
                raise ValueError(
                    "prequantize_weights supports only NKI / 1x32 / DMA transpose; "
                    f"got backend_options={opts}. Only nki.fused_backward and "
                    "nki.logical_layout apply."
                )
            return opts.nki.fused_backward

        @staticmethod
        def _prequant_logical_layout(backend_options) -> bool:
            """``backend_options.nki.logical_layout`` (False when unset). Read on the fused path
            too, to warn that it is ignored there, so an ``NkiKernelOptions`` that predates
            the field must read as off rather than raise."""
            return backend_options is not None and getattr(
                backend_options.nki, "logical_layout", False
            )

        def convert(self, model_config):
            if self._schedule is None:
                if self._prequant_logical_layout(self.config.backend_options):
                    logger.warning(
                        "backend_options.nki.logical_layout applies only with "
                        "prequantize_weights; ignored."
                    )
                return self._convert_fused(model_config)
            return self._convert_prequant(model_config)

        def _convert_fused(self, model_config):
            """Fused module-swap path: swap each matched Linear to NeuronMXFP8FusedLinear.

            A Linear subclass that sets ``quantizable_matmul = True`` is swapped to a
            generated fused-linear subclass that keeps its own forward (e.g. the gpt-oss
            1/TP bias scale), mirroring ``MXFP8LinearConverter``'s module-swap handling.
            """
            fqns = self.config.fqns
            for fqn, cfg, parent, attr in model_config.traverse(Linear.Config):
                if fqns and not any(t in fqn for t in fqns):
                    continue
                owner = type(cfg)._owner
                if vars(owner).get("quantizable_matmul", False):
                    new_config = _get_neuron_mxfp8_fused_linear_cls(owner).Config(
                        **{f.name: getattr(cfg, f.name) for f in fields(cfg)},
                        backend_options=self.config.backend_options,
                    )
                else:
                    new_config = NeuronMXFP8FusedLinear.Config(
                        **{f.name: getattr(cfg, f.name) for f in fields(cfg)},
                        backend_options=self.config.backend_options,
                    )
                if parent is None:
                    model_config = new_config
                elif isinstance(parent, list):
                    parent[attr] = new_config
                else:
                    setattr(parent, attr, new_config)
            logger.info("Converted Linear layers to NeuronMXFP8FusedLinear (fused)")
            return model_config

        def _convert_prequant(self, model_config):
            """Pre-quantized SimpleFSDP weight path (module-swap based)."""
            fused_backward = self._prequant_fused_backward(self.config.backend_options)
            logical_layout = self._prequant_logical_layout(self.config.backend_options)
            fqns = self.config.fqns
            subclassed = [
                fqn
                for fqn, cfg, _parent, _attr in model_config.traverse(Linear.Config)
                if (not fqns or any(t in fqn for t in fqns))
                and vars(type(cfg)._owner).get("quantizable_matmul", False)
            ]
            if subclassed:
                raise ValueError(
                    "prequantize_weights does not support quantizable_matmul Linear "
                    f"subclasses (e.g. gpt-oss ScaledBiasRowwiseLinear): {subclassed}"
                )
            model_config = super().convert(model_config)
            schedule = self._schedule
            count = 0
            for _fqn, cfg, parent, attr in model_config.traverse(MXFP8Linear.Config):
                new_config = NeuronMXFP8Linear.Config(
                    **{f.name: getattr(cfg, f.name) for f in fields(cfg)},
                    quantize_before_gather=schedule == "before_gather",
                    fused_backward=fused_backward,
                    logical_layout=logical_layout,
                )
                if parent is None:
                    model_config = new_config
                elif isinstance(parent, list):
                    parent[attr] = new_config
                else:
                    setattr(parent, attr, new_config)
                count += 1
            logger.info(
                "MXFP8 pre-quantized SimpleFSDP weight path enabled on %d linears "
                "(quantize %s)",
                count,
                schedule,
            )
            return model_config

    # Recipes name the core MXFP8LinearConverter; on neuron it delegates convert() here.
    MXFP8LinearConverter.register_device_converter("neuron", NeuronMXFP8LinearConverter)

else:
    NeuronMXFP8Linear = None
    NeuronMXFP8LinearConverter = None
