# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""nkilib's MXFP8 MoE forward and backward kernels as one autograd op, their
configs and the user's kernel tunings.

Nothing here is model-specific. ``mxfp8_moe_fwd`` runs ``blockwise_mm_fwd_mxfp8`` /
``blockwise_mm_bwd_mxfp8`` on forward-natural weights in one of two modes:

- dense (``routed=False``): one expert over contiguous rows. ``MXFP8BWMMGroupedExperts``
  uses it after neuron_ep dispatch, which packs the one local expert's rows at the front
  of the receive buffer, zero padding last, and applies the router scores at combine.
  Given the received row count, the kernels run the blocks a balanced load fills, and
  past them only the blocks that hold received rows, the last one shortened.
- routed (``routed=True``): many experts, with the router scores applied in the kernel.
  ``mxfp8_routed_moe`` builds the block tables and runs it; the TP-only NKI experts
  (Qwen3, DeepSeek-V3, GPT-OSS) use it. Routed mode also takes gate/up and down
  biases, a Swish activation and gate/up clamps, for GPT-OSS.

The kernel variant is picked by:

- ``quant_scheme``: the MXFP8 layout of every GEMM operand, ``"1x32"`` or ``"wrapX"``.
- ``save_gate_up_proj_act``: save the forward's gate/up activations for the
  backward. Must be on for now: the backward kernel can't recompute them yet.
- ``tuning``: the kernel-config fields a user may tune, including per-block-size
  matmul configs, as tuning-JSON text (``read_tuning``). TorchTitan Neuron sets every other field.

Pre-quantized weights go through separate ops rather than a flag on these: the x4
K-by-F layout is part of the op contract, the same reason torchao gives for its
``_nki`` siblings. See ``quantize_experts``.

Shape suffixes: ``T`` tokens, ``R`` received rows, ``D`` hidden, ``F`` expert
intermediate, ``E`` experts, ``G`` the gate/up pair (2), ``N`` blocks, ``B`` block size.
"""

import functools
import json
import math
from dataclasses import dataclass, fields
from enum import Enum
from typing import get_args

import nki
import torch
from nki.compiler.frontend import TracerFrontend
from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices
from nkilib.core.subkernels.indexed_flatten import indexed_flatten
from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig
from nkilib.experimental.moe.bwd.moe_bwd_parameters import (
    ActFnType,
    ClampLimits,
    SkipMode,
)
from nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8 import (
    blockwise_mm_bwd_mxfp8,
)
from nkilib.experimental.moe_mxfp8.bwd.config import MXFP8MOEBwdConfig, TransposeMode
from nkilib.experimental.moe_mxfp8.config_helpers import ExecutionMode
from nkilib.experimental.moe_mxfp8.fwd.blockwise_mm_forward_mxfp8 import (
    blockwise_mm_fwd_mxfp8,
)
from nkilib.experimental.moe_mxfp8.fwd.config import MXFP8MOEFwdConfig
from nkilib.experimental.moe_mxfp8.moe_mxfp8_block_matmul_config import (
    MXFP8MOEBlockMatmulConfig,
)
from nkilib.experimental.moe_mxfp8.moe_mxfp8_checkpoint_config import (
    MXFP8MOECheckpointConfig,
)
from nkilib.experimental.mxfp_utils.mxfp8_utils._dyn_blocks import tail_sizes_for
from nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import (
    LoopOrder,
    QuantScheme,
    SwizzleMode,
    TensorDescriptor,
    TensorOrientation,
)

from torch.distributed.tensor import DTensor
from torch_neuronx import nki_op
from torch_neuronx.nki_hop import wrap_nki
from torch_neuronx.utils import get_logical_neuron_cores

from torchtitan.tools.logging import logger

from torchtitan_neuron.components.quantization.mx_prequant import (
    _DP_MESH_NAMES,
    _DP_REPLICATE_MESH_NAME,
    _DpPlan,
    _gather,
    _neuron_backend,
    _reduce_wgrad,
    _Schedule,
    _shard_dim,
)

LNC = (int(get_logical_neuron_cores()),)
# Routed block sizes TorchTitan Neuron picks from the load: powers of two that also halve into
# whole 128-row tiles across the two cores. A tuning may set any kernel block size.
ROUTED_BLOCK_SIZES = (256, 512, 1024, 2048, 4096)
# The kernels take blocks of any positive multiple of this many rows.
KERNEL_BLOCK_GRANULE = 128


def tuned_blocking(
    tuning: str | None, quant_scheme: str
) -> tuple[int | None, int | None]:
    """The forward tuning's ``block_size`` and ``num_static_block`` in
    ``read_tuning``'s text, ``None`` where unset. Both directions run them. Parsed as
    the kernels parse it, for the experts' ``quant_scheme`` (the converter's), so the
    kernels reuse this cached parse."""
    forward = parse_tuning(tuning, quant_scheme)[0] if tuning else None
    if forward is None:
        return None, None
    return forward.block_size, forward.num_static_block


@torch.compiler.assume_constant_result
def routed_block_size(
    tokens: int,
    top_k: int,
    num_experts: int,
    quant_scheme: str,
    tuning: str | None = None,
) -> int:
    """Rows per routed block: the forward tuning's ``block_size`` when ``tuning``
    (``read_tuning``'s JSON text) sets it, else half the tokens an expert gets under
    balanced routing, ``tokens * min(top_k, num_experts) / num_experts / 2``, snapped to
    the nearest of ``ROUTED_BLOCK_SIZES`` on a log scale. A balanced expert then fills
    about two blocks. A constant at trace time: dynamo cannot trace the JSON parser.
    """
    tuned = tuned_blocking(tuning, quant_scheme)[0]
    if tuned is not None:
        return tuned
    half_load = max(tokens * min(top_k, num_experts) / num_experts / 2, 1.0)
    return min(
        ROUTED_BLOCK_SIZES,
        key=lambda size: abs(math.log2(size) - math.log2(half_load)),
    )


@torch.compiler.assume_constant_result
def routed_static_blocks(
    tokens: int,
    top_k: int,
    num_experts: int,
    block_size: int,
    quant_scheme: str,
    tuning: str | None = None,
) -> int:
    """Routed blocks the kernels run statically: the forward tuning's
    ``num_static_block`` when ``tuning`` sets it, else as many as balanced routing
    fills on average. A constant at trace time, as ``routed_block_size()``."""
    tuned = tuned_blocking(tuning, quant_scheme)[1]
    if tuned is not None:
        return tuned
    return round(expected_live_blocks(tokens, top_k, num_experts, block_size))


@functools.lru_cache(maxsize=None)
def expected_live_blocks(
    tokens: int, top_k: int, num_experts: int, block_size: int
) -> float:
    """Mean live routed blocks under balanced routing, as ``routed_block_tables`` counts
    them: ``max(1, ceil(n / block_size))`` per expert for its ``n`` tokens.

    Each token picks ``min(top_k, num_experts)`` distinct experts uniformly, so an
    expert's count is Binomial(tokens, k / num_experts). With the balanced load on a
    block boundary, about half the experts need one more, partly filled block.
    """
    k = min(top_k, num_experts)
    if k == num_experts:
        return num_experts * max(1, -(-tokens // block_size))
    p = k / num_experts
    log_p, log_q = math.log(p), math.log1p(-p)
    log_tokens = math.lgamma(tokens + 1)
    # Counts more than 12 standard deviations (+ 12) from the mean carry under 1e-25 of
    # the mass, so the sum runs over O(sqrt(tokens)) counts instead of all tokens + 1.
    mean, spread = tokens * p, 12 * (math.sqrt(tokens * p * (1 - p)) + 1)
    blocks = 0.0
    for n in range(
        max(0, math.floor(mean - spread)), min(tokens, math.ceil(mean + spread)) + 1
    ):
        log_pmf = (
            log_tokens
            - math.lgamma(n + 1)
            - math.lgamma(tokens - n + 1)
            + n * log_p
            + (tokens - n) * log_q
        )
        blocks += math.exp(log_pmf) * max(1, -(-n // block_size))
    return num_experts * blocks


# The kernels' gate activations: SiLU, or Swish x * sigmoid(1.702 x).
ACTIVATIONS = {"silu": ActFnType.SiLU, "swish": ActFnType.Swish}


@dataclass(frozen=True, kw_only=True)
class MXFP8MoEFwdTuning:
    """The ``MXFP8MOEFwdConfig`` fields a user may tune; TorchTitan Neuron sets the rest from the
    model, the weight layout and the dispatch. ``None`` keeps the kernel's choice."""

    gate_up_block_configs: tuple[MXFP8MOEBlockMatmulConfig, ...] = ()
    """The gate/up matmul config per block size, the only place TorchTitan Neuron sets it. A block
    runs its entry for its rows, else the nkilib cache entry for its rows, else the
    kernel default. An entry is a whole phase config: leave M/K/N at 0 and set the
    experts' ``quant_scheme`` (``parse_tuning`` does both)."""

    down_block_configs: tuple[MXFP8MOEBlockMatmulConfig, ...] = ()
    """The down matmul config per block size, as ``gate_up_block_configs``."""

    fast_dma_transpose: bool | None = None
    """The direct-access DMA gather-transpose for wrapX operands; on by default."""

    reuse_spilled_weights: bool | None = None
    """Dense experts only."""

    block_size: int | None = None
    """Rows per block, any positive multiple of 128, for both directions: the
    backward runs the forward's blocks, so its block configs key on it too. Dense
    experts after neuron_ep dispatch size the receive buffer in whole blocks of it.
    ``None``: TorchTitan Neuron's choice from the load, ``routed_block_size()`` or half a balanced
    dense expert. Not a kernel config field."""

    num_static_block: int | None = None
    """Blocks both directions run statically before the dynamic block loop runs the
    rest, where that loop runs: routed experts, and dense experts after neuron_ep
    dispatch. ``None``: the blocks a balanced load fills. Not a kernel config field."""

    def __post_init__(self):
        size = self.block_size
        if size is not None and (size <= 0 or size % KERNEL_BLOCK_GRANULE):
            raise ValueError(
                "MXFP8 MoE tuning forward.block_size must be a positive multiple of "
                f"{KERNEL_BLOCK_GRANULE}; got {size}."
            )
        if self.num_static_block is not None and self.num_static_block < 1:
            raise ValueError(
                "MXFP8 MoE tuning forward.num_static_block must be at least 1; "
                f"got {self.num_static_block}."
            )


@dataclass(frozen=True, kw_only=True)
class MXFP8MoEBwdTuning:
    """The ``MXFP8MOEBwdConfig`` fields a user may tune; TorchTitan Neuron sets the rest from the
    model, the weight layout and the dispatch. ``None`` keeps the kernel's choice."""

    phase1_block_configs: tuple[MXFP8MOEBlockMatmulConfig, ...] = ()
    """Each phase's matmul config per block size, as ``MXFP8MoEFwdTuning``'s."""

    phase2_block_configs: tuple[MXFP8MOEBlockMatmulConfig, ...] = ()
    phase3_block_configs: tuple[MXFP8MOEBlockMatmulConfig, ...] = ()
    phase4_block_configs: tuple[MXFP8MOEBlockMatmulConfig, ...] = ()

    fast_dma_transpose: bool | None = None
    """The direct-access DMA gather-transpose for wrapX operands; on by default."""

    pe_transpose_only: bool | None = None
    phase3_transpose_mode: TransposeMode | None = None
    phase4_transpose_mode: TransposeMode | None = None
    output_grad_swizzle_mode: SwizzleMode | None = None
    down_weight_swizzle_mode: SwizzleMode | None = None
    d_gate_up_swizzle_mode: SwizzleMode | None = None
    gate_up_weight_swizzle_mode: SwizzleMode | None = None
    d_gate_up_t_swizzle_mode: SwizzleMode | None = None
    hidden_states_t_swizzle_mode: SwizzleMode | None = None
    output_grad_t_swizzle_mode: SwizzleMode | None = None
    scaled_intermediate_t_swizzle_mode: SwizzleMode | None = None


def _block_field(phase_name: str) -> str:
    """The tuning field of a phase's block configs, e.g. ``gate_up_block_configs``."""
    return phase_name[: -len("_config")] + "_block_configs"


def _block_fields(tuning) -> list[str]:
    """A tuning's (or tuning class's) per-phase block-config fields."""
    return [f.name for f in fields(tuning) if f.name.endswith("_block_configs")]


# Tuning fields TorchTitan Neuron reads itself; they are not MXFP8MOEFwdConfig/BwdConfig fields.
_NOT_KERNEL_CONFIG_FIELDS = frozenset({"block_size", "num_static_block"})


def _tuned_fields(tuning: MXFP8MoEFwdTuning | MXFP8MoEBwdTuning | None) -> dict:
    """The kernel-config fields ``tuning`` sets."""
    if tuning is None:
        return {}
    values = {f.name: getattr(tuning, f.name) for f in fields(tuning)}
    return {
        name: value
        for name, value in values.items()
        if value is not None and name not in _NOT_KERNEL_CONFIG_FIELDS
    }


# The matmul-config fields a tuning JSON may set. The rest are not the user's: M/K/N
# come from the block, quant_scheme from the experts, the rest from the kernel.
TUNABLE_MATMUL_FIELDS = {
    "tile_m": int,
    "tile_k": int,
    "tile_n": int,
    "TILES_IN_BLOCK_M": int,
    "TILES_IN_BLOCK_N": int,
    "TILES_IN_BLOCK_K": int,
    "TILES_IN_LOAD_M": int,
    "TILES_IN_LOAD_N": int,
    "TILES_IN_LOAD_K": int,
    "block_loop_order": LoopOrder,
    "tile_loop_order": LoopOrder,
    "spill_reload": bool,
    "enable_scale_packing": bool,
    "psum_copy_in_ratio": float,
    "strided_copy_swizzle_1x32_ratio": float,
}


def read_tuning(path: str, quant_scheme: str) -> str:
    """The kernel tunings in the JSON file at ``path``, as canonical JSON text.

    The file holds ``{"forward": {...}, "backward": {...}}``, either optional. Each
    takes its tuning's fields (enums by value, e.g. ``"dma"``, ``"pe"``), including
    one ``<phase>_block_configs`` per phase: block size -> ``TUNABLE_MATMUL_FIELDS``,
    e.g. ``"gate_up_block_configs": {"2048": {"TILES_IN_BLOCK_M": 2}}``. Every entry
    runs ``quant_scheme``; spill/reload and scale packing stay on unless it turns
    them off, and the kernels generate every unset tile field.

    The kernel ops take the text itself, so any process can run them, and a changed
    file changes their arguments.

    Raises:
        ValueError: on an unknown key, a repeated key, or a malformed value.
    """
    with open(path) as f:
        spec = json.load(f, object_pairs_hook=_unique_keys)
    text = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    parse_tuning(text, quant_scheme)  # raises ValueError on a malformed file
    return text


@functools.lru_cache
def parse_tuning(
    text: str, quant_scheme: str
) -> tuple[MXFP8MoEFwdTuning | None, MXFP8MoEBwdTuning | None]:
    """The (forward, backward) tunings in ``read_tuning``'s text."""
    spec = json.loads(text, object_pairs_hook=_unique_keys)
    _check_keys("tuning", spec, {"forward", "backward"})
    scheme = QuantScheme(quant_scheme)
    return (
        _parse_tuning(spec.get("forward"), "forward", MXFP8MoEFwdTuning, scheme),
        _parse_tuning(spec.get("backward"), "backward", MXFP8MoEBwdTuning, scheme),
    )


def _unique_keys(pairs: list) -> dict:
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"MXFP8 MoE tuning JSON repeats keys {repeated}.")
    return dict(pairs)


def _check_keys(where: str, spec: object, allowed) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"MXFP8 MoE tuning {where} must be a JSON object.")
    unknown = sorted(set(spec) - set(allowed))
    if unknown:
        raise ValueError(
            f"MXFP8 MoE tuning {where} has unknown keys {unknown}; "
            f"expected some of {sorted(allowed)}."
        )


def _parse_value(where: str, kind: type, value: object) -> object:
    if issubclass(kind, Enum):
        try:
            return kind(value)
        except ValueError:
            choices = [member.value for member in kind]
            raise ValueError(
                f"MXFP8 MoE tuning {where} must be one of {choices}; got {value!r}."
            ) from None
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    # bool is an int, so a flag can't pass for a tile count.
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ValueError(
            f"MXFP8 MoE tuning {where} must be of type {kind.__name__}; got {value!r}."
        )
    return value


def _parse_tuning(
    spec: object,
    where: str,
    tuning_cls: type[MXFP8MoEFwdTuning] | type[MXFP8MoEBwdTuning],
    scheme: QuantScheme,
) -> MXFP8MoEFwdTuning | MXFP8MoEBwdTuning | None:
    if spec is None:
        return None
    block_fields = _block_fields(tuning_cls)
    # Each other field's type, unwrapped from ``X | None``.
    kinds = {
        f.name: next(t for t in get_args(f.type) if t is not type(None))
        for f in fields(tuning_cls)
        if f.name not in block_fields
    }
    _check_keys(where, spec, {*block_fields, *kinds})
    values = {
        name: _parse_value(f"{where}.{name}", kinds[name], value)
        for name, value in spec.items()
        if name in kinds
    }
    for field in block_fields:
        if field in spec:
            values[field] = _parse_block_configs(
                f"{where}.{field}", spec[field], scheme
            )
    return tuning_cls(**values)


def _parse_block_configs(
    where: str, spec: object, scheme: QuantScheme
) -> tuple[MXFP8MOEBlockMatmulConfig, ...]:
    if not isinstance(spec, dict):
        raise ValueError(f"MXFP8 MoE tuning {where} must be a JSON object.")
    entries = []
    for size, phase in spec.items():
        if not size.isdigit() or int(size) == 0:
            raise ValueError(
                f"MXFP8 MoE tuning {where}.{size}: block sizes are positive integers."
            )
        config = _parse_phase(f"{where}.{size}", phase, scheme)
        entries.append(MXFP8MOEBlockMatmulConfig(int(size), config))
    return tuple(entries)


def _parse_phase(
    where: str, spec: object, scheme: QuantScheme
) -> MatmulMxfp8KernelConfig:
    _check_keys(where, spec, TUNABLE_MATMUL_FIELDS)
    # The kernels' default phase: spill/reload and scale packing on.
    values = {"spill_reload": True, "enable_scale_packing": True}
    for name, value in spec.items():
        values[name] = _parse_value(
            f"{where}.{name}", TUNABLE_MATMUL_FIELDS[name], value
        )
    return MatmulMxfp8KernelConfig(M=0, K=0, N=0, quant_scheme=scheme, **values)


wrapped_fwd = wrap_nki(nki.jit(blockwise_mm_fwd_mxfp8), _frontend_cls=TracerFrontend)
wrapped_bwd = wrap_nki(nki.jit(blockwise_mm_bwd_mxfp8), _frontend_cls=TracerFrontend)
wrapped_find_nonzero = wrap_nki(find_nonzero_indices)
wrapped_indexed_flatten = wrap_nki(indexed_flatten)


def check_kernel_config(
    quant_scheme: str,
    *,
    save_gate_up_proj_act: bool = True,
    routed: bool = False,
    tuning: str | None = None,
) -> None:
    """Raise ``ValueError`` for a kernel variant the kernels can't run."""
    scheme = QuantScheme(quant_scheme)  # raises ValueError on an unknown scheme
    # TODO: lift this once the backward kernel recomputes the gate/up activations.
    if not save_gate_up_proj_act:
        raise ValueError("save_gate_up_proj_act=False is not supported yet.")
    fwd_tuning, bwd_tuning = (
        parse_tuning(tuning, quant_scheme) if tuning else (None, None)
    )
    # Routed experts fix weight reuse off: the kernels run it dense-only.
    if (
        routed
        and fwd_tuning is not None
        and fwd_tuning.reuse_spilled_weights is not None
    ):
        raise ValueError("forward.reuse_spilled_weights is for dense experts only.")
    if routed and scheme == QuantScheme.WRAPX and bwd_tuning is not None:
        for field in ("gate_up_weight_swizzle_mode", "down_weight_swizzle_mode"):
            if getattr(bwd_tuning, field) not in (None, SwizzleMode.DGT):
                raise ValueError(
                    f"backward.{field} must be DGT for routed wrapX experts: the "
                    "wrapX PE weight loader ignores the per-expert offset."
                )


# The (direction, field, tuned sizes, run sizes) already reported, each logged once.
_REPORTED_TUNINGS: set[tuple] = set()


def _report_tuning(
    direction: str,
    tuning: MXFP8MoEFwdTuning | MXFP8MoEBwdTuning | None,
    block_size: int,
    dynamic: bool,
    routed: bool,
) -> None:
    """Log which tuned block sizes a kernel call's blocks run, and warn about the
    entries none of them can: the kernels pick an entry by a block's row count."""
    if tuning is None:
        return
    # A dense dynamic block loop may shorten the last block. Routed live rows are
    # whole blocks, so routed blocks all run block_size rows.
    sizes = tail_sizes_for(block_size) if dynamic and not routed else [block_size]
    for field in _block_fields(tuning):
        tuned = sorted(entry.block_size for entry in getattr(tuning, field))
        key = (direction, field, tuple(tuned), tuple(sizes))
        if not tuned or key in _REPORTED_TUNINGS:
            continue
        _REPORTED_TUNINGS.add(key)
        used = [size for size in tuned if size in sizes]
        unused = [size for size in tuned if size not in sizes]
        logger.info(
            f"MXFP8 MoE {direction}.{field}: blocks run {sizes} rows; "
            f"tuned entries used: {used}."
        )
        if unused:
            logger.warning(
                f"MXFP8 MoE {direction}.{field}: no block runs {unused} rows (blocks "
                f"run {sizes}), so those tuned entries are never used."
            )


def _phase_configs(
    quant_scheme: str,
    names: tuple[str, ...],
    tuning: MXFP8MoEFwdTuning | MXFP8MoEBwdTuning | None,
) -> dict:
    # Unset phases are the kernels' 1x32 defaults; wrapX copies those defaults.
    # Nothing else is preset, so the kernels' tuned-config cache can still match.
    # The kernels take a phase's configs in one place, so a phase with block configs
    # (which carry the scheme) gets no every-size preset.
    if QuantScheme(quant_scheme) == QuantScheme._1x32:
        return {}
    return {
        name: MatmulMxfp8KernelConfig(
            M=0,
            K=0,
            N=0,
            quant_scheme=QuantScheme(quant_scheme),
            spill_reload=True,
            enable_scale_packing=True,
        )
        for name in names
        if tuning is None or not getattr(tuning, _block_field(name))
    }


def _swiglu_fields(
    bias: bool,
    activation: str,
    gate_clamp_upper: float | None,
    up_clamp_lower: float | None,
    up_clamp_upper: float | None,
) -> dict:
    # Shared by both kernels: the backward masks the gradients the clamps cut off.
    return {
        "bias": bias,
        "activation_type": ACTIVATIONS[activation],
        "clamp_limits": ClampLimits(
            non_linear_clamp_upper_limit=gate_clamp_upper,
            linear_clamp_lower_limit=up_clamp_lower,
            linear_clamp_upper_limit=up_clamp_upper,
        ),
    }


def _fwd_config(
    routed: bool,
    quant_scheme: str,
    save_gate_up_proj_act: bool,
    swiglu_fields: dict,
    num_static_block: int | None = None,
    tuning: MXFP8MoEFwdTuning | None = None,
    gate_up_k_by_f: bool = False,
    down_k_by_f: bool = False,
) -> MXFP8MOEFwdConfig:
    """``gate_up_k_by_f`` / ``down_k_by_f``: that weight is passed backward-natural, which
    the forward kernel reads as K_BY_F."""
    scheme = QuantScheme(quant_scheme)
    gate_up_weight_td = (
        TensorDescriptor(orientation=TensorOrientation.K_BY_F, quant_scheme=scheme)
        if gate_up_k_by_f
        else None
    )
    down_weight_td = (
        TensorDescriptor(orientation=TensorOrientation.K_BY_F, quant_scheme=scheme)
        if down_k_by_f
        else None
    )
    routed_fields = {
        # A token's output row sums the blocks of its top-k experts.
        "is_tensor_update_accumulating": True,
        # Padding slots of token_position_to_id are -1.
        "skip_dma": SkipMode(skip_token=True),
        # Dense-only.
        "reuse_spilled_weights": False,
    }
    return MXFP8MOEFwdConfig(
        execution_mode=ExecutionMode.ROUTED_MOE if routed else ExecutionMode.DENSE_MOE,
        checkpoint_config=MXFP8MOECheckpointConfig(
            save_gate_up_proj_act=save_gate_up_proj_act
        ),
        **{**_tuned_fields(tuning), **(routed_fields if routed else {})},
        num_static_block=num_static_block,
        gate_up_weight_td=gate_up_weight_td,
        down_weight_td=down_weight_td,
        **swiglu_fields,
        **_phase_configs(quant_scheme, ("gate_up_config", "down_config"), tuning),
    )


def _bwd_config(
    routed: bool,
    quant_scheme: str,
    swiglu_fields: dict,
    num_static_block: int | None = None,
    tuning: MXFP8MoEBwdTuning | None = None,
    *,
    gate_up_orientation: TensorOrientation = TensorOrientation.K_BY_F,
    down_orientation: TensorOrientation = TensorOrientation.K_BY_F,
) -> MXFP8MOEBwdConfig:
    """``*_orientation`` is each weight's layout as the backward GEMMs read it: K_BY_F
    is forward-natural, F_BY_K backward-natural."""
    routed_fields = {}
    if routed:
        routed_fields = {
            # A token's input gradient sums the blocks of its top-k experts.
            "accumulate_hidden_states_grad": True,
            "skip_dma": SkipMode(skip_token=True),
        }
        if QuantScheme(quant_scheme) == QuantScheme.WRAPX:
            # The wrapX PE weight loader ignores the per-expert offset.
            routed_fields["gate_up_weight_swizzle_mode"] = SwizzleMode.DGT
            routed_fields["down_weight_swizzle_mode"] = SwizzleMode.DGT
    # 1x32 reads either orientation in place; wrapX transposes forward-natural weights
    # in HBM once per call.
    scheme = QuantScheme(quant_scheme)
    return MXFP8MOEBwdConfig(
        execution_mode=ExecutionMode.ROUTED_MOE if routed else ExecutionMode.DENSE_MOE,
        **{**_tuned_fields(tuning), **routed_fields},
        gate_up_weight_td=TensorDescriptor(
            orientation=gate_up_orientation, quant_scheme=scheme
        ),
        down_weight_td=TensorDescriptor(
            orientation=down_orientation, quant_scheme=scheme
        ),
        num_static_block=num_static_block,
        **swiglu_fields,
        **_phase_configs(
            quant_scheme,
            ("phase1_config", "phase2_config", "phase3_config", "phase4_config"),
            tuning,
        ),
    )


@nki_op("neuron_moe::mxfp8_moe_fwd")
def mxfp8_moe_fwd(
    x_TD: torch.Tensor,
    affinities_TE: torch.Tensor,
    gate_up_EFGD: torch.Tensor,
    down_EDF: torch.Tensor,
    token_position_to_id: torch.Tensor,
    block_to_expert: torch.Tensor,
    block_size: int,
    quant_scheme: str,
    save_gate_up_proj_act: bool,
    routed: bool,
    gate_up_bias_EGF: torch.Tensor | None = None,
    down_bias_ED: torch.Tensor | None = None,
    activation: str = "silu",
    gate_clamp_upper: float | None = None,
    up_clamp_lower: float | None = None,
    up_clamp_upper: float | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    num_static_block: int | None = None,
    tuning: str | None = None,
    token_offset: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[T, D]`` -> (output ``[T, D]``, gate/up checkpoint ``[N, 2, B, F]``).

    The weights are forward-natural: gate/up ``[E, F, 2, D]``, down ``[E, D, F]``.
    ``affinities_TE`` holds the router scores, zero for unselected experts. Routed
    mode reads the block tables ``token_position_to_id`` ``[N*B]`` (-1 for padding)
    and ``block_to_expert`` ``[N, 1]``; dense mode runs one expert over contiguous
    rows and takes ``[1]`` / ``[1, 1]`` placeholders.

    Routed mode only: the optional gate/up ``[E, 2, F]`` and down ``[E, D]`` biases
    (both or neither) are added before the clamps and to the down output, which
    the router score scales. The clamps bound the gate from above and the up from
    both sides; ``activation`` is a key of ``ACTIVATIONS``.

    ``num_valid_tokens`` ``[1]`` int32 counts the leading real rows: of ``x_TD`` in
    dense mode, of ``token_position_to_id`` (the live blocks) in routed mode. The
    kernel then runs the first ``num_static_block`` blocks statically (``None``: all
    but the last two) and the rest in a dynamic block loop, only as far as the real
    rows reach. Dense output rows and checkpoint slots past them are undefined.

    ``tuning`` is the user's kernel tunings as ``read_tuning``'s JSON text.

    Dense mode only: ``token_offset`` ``[E]`` int32 holds the start row of each of E
    experts packed back to back in ``x_TD``. The kernel runs each expert from the
    block holding its row: ``num_static_block`` blocks statically, then, with
    ``num_valid_tokens`` ``[E]`` (each expert's rows from its start row), the dynamic
    block loop as far as those rows reach. With E > 1, ``affinities_TE`` is
    ``[E, T, 1]`` (expert e's ownership of each row), each output row comes from the
    expert that owns it (zero on rows no expert owns), and the checkpoint is
    ``[E, N, 2, B, F]``.
    """
    # TODO: recompute the gate/up activations inside the backward kernel.
    assert save_gate_up_proj_act, "gate/up checkpoint recompute: not supported yet"
    fwd_tuning, _ = parse_tuning(tuning, quant_scheme) if tuning else (None, None)
    _report_tuning(
        "forward", fwd_tuning, block_size, num_valid_tokens is not None, routed
    )
    # Read each weight in the layout it already has, as mxfp8_moe_bwd does: when the op
    # got a permuted view of backward-natural parameters (Qwen3, GPT-OSS), pass the
    # parameter itself and the kernel loads it K_BY_F. Copying it forward-natural instead
    # costs a full transpose of every all-gathered expert weight per layer (and again in
    # the SAC recompute). Weights already forward-natural (DeepSeek-V3, dense experts)
    # go as before.
    gate_up_EDGF, down_EFD = gate_up_EFGD.permute(0, 3, 2, 1), down_EDF.transpose(1, 2)
    return wrapped_fwd[LNC](
        x_TD.contiguous(),
        _kernel_affinities(affinities_TE, token_offset),
        gate_up_EDGF if gate_up_EDGF.is_contiguous() else gate_up_EFGD.contiguous(),
        down_EFD if down_EFD.is_contiguous() else down_EDF.contiguous(),
        token_position_to_id,
        block_to_expert,
        block_size=block_size,
        config=_fwd_config(
            routed,
            quant_scheme,
            save_gate_up_proj_act,
            _swiglu_fields(
                gate_up_bias_EGF is not None,
                activation,
                gate_clamp_upper,
                up_clamp_lower,
                up_clamp_upper,
            ),
            num_static_block,
            fwd_tuning,
            gate_up_k_by_f=gate_up_EDGF.is_contiguous(),
            down_k_by_f=down_EFD.is_contiguous(),
        ),
        gate_and_up_proj_bias=gate_up_bias_EGF,
        down_proj_bias=down_bias_ED,
        num_valid_tokens=num_valid_tokens,
        token_offset=token_offset,
    )


def _kernel_affinities(
    affinities_TE: torch.Tensor, token_offset: torch.Tensor | None
) -> torch.Tensor:
    """The affinities in the kernels' layout: ``[T*E, 1]``, or ``[E, T, 1]`` as given
    when ``token_offset`` names several experts' windows."""
    if token_offset is not None and token_offset.numel() > 1:
        return affinities_TE.contiguous()
    return affinities_TE.reshape(-1, 1).contiguous()


def _backward_orientation(backward_natural: bool) -> TensorOrientation:
    return TensorOrientation.F_BY_K if backward_natural else TensorOrientation.K_BY_F


@nki_op(
    "neuron_moe::mxfp8_moe_bwd",
    mutates_args={
        "grad_x_out_TD",
        "grad_affinities_out_TE1",
        "grad_gate_up_out_EDGF",
        "grad_down_out_EFD",
        "grad_gate_up_bias_out_EGF",
        "grad_down_bias_out_ED",
    },
)
def mxfp8_moe_bwd(
    x_TD: torch.Tensor,
    affinities_TE: torch.Tensor,
    gate_up_EFGD: torch.Tensor,
    down_EDF: torch.Tensor,
    gate_up_proj_act_checkpoint_T: torch.Tensor,
    token_position_to_id: torch.Tensor,
    block_to_expert: torch.Tensor,
    grad_output_TD: torch.Tensor,
    grad_x_out_TD: torch.Tensor | None,
    grad_affinities_out_TE1: torch.Tensor | None,
    grad_gate_up_out_EDGF: torch.Tensor | None,
    grad_down_out_EFD: torch.Tensor | None,
    block_size: int,
    quant_scheme: str,
    routed: bool,
    down_bias_ED: torch.Tensor | None = None,
    activation: str = "silu",
    gate_clamp_upper: float | None = None,
    up_clamp_lower: float | None = None,
    up_clamp_upper: float | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    num_static_block: int | None = None,
    tuning: str | None = None,
    grad_gate_up_bias_out_EGF: torch.Tensor | None = None,
    grad_down_bias_out_ED: torch.Tensor | None = None,
    token_offset: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Gradients for ``x_TD``, ``affinities_TE`` (as ``[T*E, 1]``), gate/up ``[E, D, 2, F]``,
    down ``[E, F, D]``, and the gate/up ``[E, 2, F]`` and down ``[E, D]`` biases (empty
    without ``down_bias_ED``). ``num_valid_tokens``, ``num_static_block`` and
    ``tuning`` are the forward's; the ``x_TD`` and affinity gradients past the
    count are undefined. Routed blocks accumulate into the gradients, so a routed call
    writes them into the zeroed ``grad_*_out`` buffers (the two bias ones with
    ``down_bias_ED``), as the bf16 MoE backward does, and the kernel skips its own
    zeroing. Dense blocks initialize every gradient, so a dense call passes ``None``
    and the kernel allocates them. ``token_offset`` is the forward's; with E > 1
    entries the affinity gradient is ``[E, T, 1]``."""
    bias = down_bias_ED is not None
    _, bwd_tuning = parse_tuning(tuning, quant_scheme) if tuning else (None, None)
    _report_tuning(
        "backward", bwd_tuning, block_size, num_valid_tokens is not None, routed
    )
    # Read each weight in the layout it already has in memory, so neither torch nor the
    # kernel transposes it: backward-natural when the forward got a permuted view of
    # backward-natural parameters (Qwen3, GPT-OSS), forward-natural otherwise.
    gate_up_EDGF, down_EFD = gate_up_EFGD.permute(0, 3, 2, 1), down_EDF.transpose(1, 2)
    gate_up_natural = gate_up_EDGF.is_contiguous()
    down_natural = down_EFD.is_contiguous()
    config = _bwd_config(
        routed,
        quant_scheme,
        _swiglu_fields(
            bias, activation, gate_clamp_upper, up_clamp_lower, up_clamp_upper
        ),
        num_static_block,
        bwd_tuning,
        gate_up_orientation=_backward_orientation(gate_up_natural),
        down_orientation=_backward_orientation(down_natural),
    )
    config.skip_grad_initialization = routed
    grads = wrapped_bwd[LNC](
        x_TD.contiguous(),
        _kernel_affinities(affinities_TE, token_offset),
        gate_up_EDGF if gate_up_natural else gate_up_EFGD.contiguous(),
        down_EFD if down_natural else down_EDF.contiguous(),
        token_position_to_id,
        block_to_expert,
        grad_output_TD.contiguous(),
        block_size=block_size,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        config=config,
        down_proj_bias=down_bias_ED,
        num_valid_tokens=num_valid_tokens,
        hidden_states_grad_out=grad_x_out_TD,
        expert_affinities_masked_grad_out=grad_affinities_out_TE1,
        gate_up_proj_weight_grad_out=grad_gate_up_out_EDGF,
        down_proj_weight_grad_out=grad_down_out_EFD,
        gate_and_up_proj_bias_grad_out=grad_gate_up_bias_out_EGF,
        down_proj_bias_grad_out=grad_down_bias_out_ED,
        token_offset=token_offset,
    )
    # The kernel returns the bias gradients only with biases; keep the op's arity.
    return grads if bias else (*grads, x_TD.new_empty(0), x_TD.new_empty(0))


def _zeroed_grad_buffers(x_TD, affinities_TE, E, D, F):
    """Zeroed gradient buffers in the routed backward kernel's layouts, as the bf16 MoE
    backward passes them, so the kernel skips its own zeroing (a serial prologue of many
    small DMAs).
    """
    zeros = functools.partial(torch.zeros, device=x_TD.device)
    return (
        zeros(x_TD.shape, dtype=x_TD.dtype),
        zeros((affinities_TE.numel(), 1), dtype=affinities_TE.dtype),
        zeros((E, D, 2, F), dtype=torch.bfloat16),
        zeros((E, F, D), dtype=torch.bfloat16),
    )


def _setup_context(ctx, inputs, output):
    *tensors, block_size, quant_scheme, _, routed = inputs[:10]
    gate_up_bias_EGF, down_bias_ED, *swiglu_args = inputs[10:16]
    num_valid_tokens, num_static_block, tuning, token_offset = inputs[16:]
    ctx.save_for_backward(
        *tensors, output[1], down_bias_ED, num_valid_tokens, token_offset
    )
    ctx.kernel_args = (block_size, quant_scheme, routed)
    ctx.swiglu_args = swiglu_args
    ctx.num_static_block = num_static_block
    ctx.tuning = tuning
    ctx.bias = gate_up_bias_EGF is not None


def _backward(ctx, grad_output_TD, _grad_checkpoint):
    (
        x_TD,
        affinities_TE,
        gate_up_EFGD,
        down_EDF,
        token_position_to_id,
        block_to_expert,
        checkpoint,
        down_bias_ED,
        num_valid_tokens,
        token_offset,
    ) = ctx.saved_tensors
    E, D, F = down_EDF.shape
    routed = ctx.kernel_args[2]
    grad_outs = (
        _zeroed_grad_buffers(x_TD, affinities_TE, E, D, F) if routed else (None,) * 4
    )
    bias_grad_outs = {}
    if ctx.bias:
        zeros = functools.partial(torch.zeros, device=x_TD.device, dtype=torch.bfloat16)
        bias_grad_outs = {
            "grad_gate_up_bias_out_EGF": zeros((E, 2, F)),
            "grad_down_bias_out_ED": zeros((E, D)),
        }
    (
        grad_x_TD,
        grad_affinities,
        grad_gate_up_EDGF,
        grad_down_EFD,
        grad_gate_up_bias_EGF,
        grad_down_bias_ED,
    ) = mxfp8_moe_bwd(
        x_TD,
        affinities_TE,
        gate_up_EFGD,
        down_EDF,
        checkpoint,
        token_position_to_id,
        block_to_expert,
        grad_output_TD,
        *grad_outs,
        *ctx.kernel_args,
        down_bias_ED,
        *ctx.swiglu_args,
        num_valid_tokens,
        ctx.num_static_block,
        ctx.tuning,
        **bias_grad_outs,
        token_offset=token_offset,
    )
    # The kernel writes weight gradients backward-natural; return them
    # forward-natural, like the weights.
    return (
        grad_x_TD,
        grad_affinities.reshape(affinities_TE.shape),
        grad_gate_up_EDGF.permute(0, 3, 2, 1),
        grad_down_EFD.transpose(1, 2),
        None,
        None,
        None,
        None,
        None,
        None,
        grad_gate_up_bias_EGF if ctx.bias else None,
        grad_down_bias_ED if ctx.bias else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


mxfp8_moe_fwd.register_autograd(_backward, setup_context=_setup_context)


def routed_block_tables(
    masked_scores_TE: torch.Tensor, top_k: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Routed block tables, built as the bf16 NKI MoE paths build them.

    Returns ``token_position_to_id`` ``[N * B]`` (-1 for padding), ``block_to_expert``
    ``[N, 1]`` and the ``[1]`` int32 rows of the leading live blocks; the blocks after
    them are all padding. Each expert gets at least one block.
    """
    tokens, num_experts = masked_scores_TE.shape
    num_blocks = (
        tokens * min(top_k, num_experts) + block_size - 1
    ) // block_size + num_experts
    indices, counts = wrapped_find_nonzero[LNC](masked_scores_TE.float())
    blocks_per_expert = ((counts + block_size - 1) // block_size).clamp(min=1)
    padded_blocks_per_expert = blocks_per_expert.clone()
    padded_blocks_per_expert[-1] += num_blocks - blocks_per_expert.sum()
    row_offsets = (
        torch.cumsum(padded_blocks_per_expert, dim=0) - padded_blocks_per_expert
    )
    expert_ids = torch.arange(
        num_experts, device=masked_scores_TE.device, dtype=torch.int32
    )
    block_to_expert = torch.repeat_interleave(
        expert_ids, padded_blocks_per_expert, output_size=num_blocks
    ).unsqueeze(1)
    token_position_to_id = wrapped_indexed_flatten[LNC](
        indices, block_size, num_blocks * block_size, row_offsets, padding_val=-1
    )
    live_rows = (blocks_per_expert.sum() * block_size).to(torch.int32).reshape(1)
    return token_position_to_id, block_to_expert, live_rows


def mxfp8_routed_moe(
    x_TD: torch.Tensor,
    masked_scores_TE: torch.Tensor,
    gate_up_EFGD: torch.Tensor,
    down_EDF: torch.Tensor,
    *,
    top_k: int,
    quant_scheme: str,
    save_gate_up_proj_act: bool,
    gate_up_bias_EGF: torch.Tensor | None = None,
    down_bias_ED: torch.Tensor | None = None,
    activation: str = "silu",
    gate_clamp_upper: float | None = None,
    up_clamp_lower: float | None = None,
    up_clamp_upper: float | None = None,
    tuning: str | None = None,
) -> torch.Tensor:
    """Routed MXFP8 MoE over this rank's experts: ``[T, D]`` -> ``[T, D]``.

    ``masked_scores_TE`` holds the router scores, zero for unselected experts. The
    weights are bf16 and forward-natural: gate/up ``[E, F, 2, D]``, down ``[E, D, F]``.
    The biases (bf16), activation, clamps and tuning are as in ``mxfp8_moe_fwd``.
    Blocks hold ``routed_block_size()`` rows. The kernels run ``routed_static_blocks()``
    blocks statically and the rest only while they are live.
    """
    tokens, num_experts = (int(d) for d in masked_scores_TE.shape)
    block_size = routed_block_size(tokens, top_k, num_experts, quant_scheme, tuning)
    # The block tables carry no gradient.
    token_position_to_id, block_to_expert, live_rows = routed_block_tables(
        masked_scores_TE.detach(), top_k, block_size
    )
    # The static prefix, and the rest only as far as the live blocks reach.
    num_static_block = routed_static_blocks(
        tokens, top_k, num_experts, block_size, quant_scheme, tuning
    )
    output_TD, _ = mxfp8_moe_fwd(
        x_TD.bfloat16(),
        masked_scores_TE.bfloat16(),
        gate_up_EFGD,
        down_EDF,
        token_position_to_id,
        block_to_expert,
        block_size=block_size,
        quant_scheme=quant_scheme,
        save_gate_up_proj_act=save_gate_up_proj_act,
        routed=True,
        gate_up_bias_EGF=gate_up_bias_EGF,
        down_bias_ED=down_bias_ED,
        activation=activation,
        gate_clamp_upper=gate_clamp_upper,
        up_clamp_lower=up_clamp_lower,
        up_clamp_upper=up_clamp_upper,
        num_valid_tokens=live_rows,
        num_static_block=num_static_block,
        tuning=tuning,
    )
    return output_TD.type_as(x_TD)


# --- weight pre-quantization ---------------------------------------------------

MX_BLOCK = 32
MX_INTERLEAVE = 4
FP8_DTYPE = torch.float8_e4m3fn
_NO_PLAN_WARNED = False


def resolve_prequant_schedule(
    prequantize_weights: bool | _Schedule, quant_scheme: str
) -> _Schedule | None:
    """The schedule to run, or None for the fused path. Raises on a value it can't run.

    ``True`` means ``"before_gather"``, as in the dense path.

    1x32 only: wrapX's x4 layout depends on how ``K`` is tiled, so its encodings do not
    compose across the gate/up concatenation on ``K`` that the forward weight needs.
    """
    if prequantize_weights is False:
        return None
    schedule = "before_gather" if prequantize_weights is True else prequantize_weights
    if schedule not in get_args(_Schedule):
        raise ValueError(
            f"prequantize_weights={prequantize_weights!r} is not a known schedule; "
            f"expected one of {get_args(_Schedule)}, True, or False."
        )
    if QuantScheme(quant_scheme) != QuantScheme._1x32:
        raise ValueError(
            f"pre-quantized MXFP8 MoE weights need quant_scheme='1x32'; got "
            f"{quant_scheme!r}, whose layout depends on how K is tiled."
        )
    return schedule


def quantize_experts(w_EFK: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-quantize ``[E, F, K]`` into the kernels' 1x32 MXFP8 K-by-F encoding.

    Returns ``(data [E, K/4, F*4], scales [E, K/32, F])``. ``K`` is the GEMM's
    contraction dim, so the caller picks the orientation by which dim it passes last.

    ``data`` is the 1-byte FP8 container rather than a packed 4-byte
    ``float8_e4m3fn_x4``: the bytes are identical and the kernels accept either, but
    only an FP8 dtype records which FP8 format they hold.

    Quantizes from bf16 whatever the caller passes, so the encoding matches the fused
    path, which quantizes a weight the module has already cast. Callers pass the
    parameter's own dtype instead, so the weight gradient reduces at that precision.

    The expert axis is folded into the row axis so the 2D quantize kernel runs once
    instead of once per expert; the MX groups and the x4 packing run along ``K``, which
    the fold leaves untouched.

    1x32 only; see ``resolve_prequant_schedule``.
    """
    E, F, K = w_EFK.shape
    if K % MX_BLOCK:
        raise ValueError(
            f"the contraction dim must be a multiple of {MX_BLOCK}; got K={K} "
            f"from a weight of shape {tuple(w_EFK.shape)}."
        )
    data, scales = torch.ops.neuron.quantize_mx_nki(
        w_EFK.reshape(E * F, K).bfloat16().contiguous(), FP8_DTYPE, False
    )
    # data [K/4, E*F*4] and scales [K/32, E*F], both with E outer on the trailing axis.
    data = data.reshape(K // MX_INTERLEAVE, E, F * MX_INTERLEAVE).permute(1, 0, 2)
    scales = scales.reshape(K // MX_BLOCK, E, F).permute(1, 0, 2)
    return data.contiguous(), scales.contiguous()


def _no_swiglu_fields() -> dict:
    """The pre-quantized ops' SwiGLU fields: no biases, SiLU, no clamps.

    Spelled out rather than defaulted, so adding biases here is a visible change and
    these configs stay in step with the fused ops'.
    """
    return _swiglu_fields(False, "silu", None, None, None)


@nki_op("neuron_moe::mxfp8_moe_fwd_prequantized")
def mxfp8_moe_fwd_prequantized(
    x_TD: torch.Tensor,
    affinities_TE: torch.Tensor,
    gate_up_data: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_data: torch.Tensor,
    down_scales: torch.Tensor,
    token_position_to_id: torch.Tensor,
    block_to_expert: torch.Tensor,
    block_size: int,
    quant_scheme: str,
    save_gate_up_proj_act: bool,
    routed: bool,
    num_valid_tokens: torch.Tensor | None = None,
    num_static_block: int | None = None,
    tuning: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mxfp8_moe_fwd`` with the expert weights already quantized.

    The encodings are what ``quantize_experts`` returns for the forward orientation:

        gate_up_data   [E, 2*D/4, F*4]   from a [E, F, 2*D] weight (gate|up on K)
        gate_up_scales [E, 2*D/32, F]
        down_data      [E, F/4, D*4]     from a [E, D, F] weight
        down_scales    [E, F/32, D]

    Passing the scales is what selects the kernel's pre-quantized path.
    ``num_valid_tokens``, ``num_static_block`` and ``tuning`` are as in
    ``mxfp8_moe_fwd``.
    """
    # TODO: recompute the gate/up activations inside the backward kernel.
    assert save_gate_up_proj_act, "gate/up checkpoint recompute: not supported yet"
    fwd_tuning, _ = parse_tuning(tuning, quant_scheme) if tuning else (None, None)
    _report_tuning(
        "forward", fwd_tuning, block_size, num_valid_tokens is not None, routed
    )
    return wrapped_fwd[LNC](
        x_TD.contiguous(),
        affinities_TE.reshape(-1, 1).contiguous(),
        gate_up_data.contiguous(),
        down_data.contiguous(),
        token_position_to_id,
        block_to_expert,
        block_size=block_size,
        config=_fwd_config(
            routed,
            quant_scheme,
            save_gate_up_proj_act,
            _no_swiglu_fields(),
            num_static_block,
            fwd_tuning,
        ),
        gate_up_weight_scales=gate_up_scales.contiguous(),
        down_weight_scales=down_scales.contiguous(),
        num_valid_tokens=num_valid_tokens,
    )


@nki_op(
    "neuron_moe::mxfp8_moe_bwd_prequantized",
    mutates_args={
        "grad_x_out_TD",
        "grad_affinities_out_TE1",
        "grad_gate_up_out_EDGF",
        "grad_down_out_EFD",
    },
)
def mxfp8_moe_bwd_prequantized(
    x_TD: torch.Tensor,
    affinities_TE: torch.Tensor,
    gate_up_data: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_data: torch.Tensor,
    down_scales: torch.Tensor,
    gate_up_proj_act_checkpoint_T: torch.Tensor,
    token_position_to_id: torch.Tensor,
    block_to_expert: torch.Tensor,
    grad_output_TD: torch.Tensor,
    grad_x_out_TD: torch.Tensor,
    grad_affinities_out_TE1: torch.Tensor,
    grad_gate_up_out_EDGF: torch.Tensor,
    grad_down_out_EFD: torch.Tensor,
    block_size: int,
    quant_scheme: str,
    routed: bool,
    num_valid_tokens: torch.Tensor | None = None,
    num_static_block: int | None = None,
    tuning: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``mxfp8_moe_bwd`` with the expert weights already quantized.

    The encodings are the BACKWARD orientation, not the forward's pair transposed:

        gate_up_data   [E, 2*F/4, D*4]   from a [E, D, 2*F] weight
        gate_up_scales [E, 2*F/32, D]
        down_data      [E, D/4, F*4]     from a [E, F, D] weight
        down_scales    [E, D/32, F]

    Gradients come back backward-natural, as in ``mxfp8_moe_bwd``: gate/up
    ``[E, D, 2, F]`` and down ``[E, F, D]``, written into the zeroed ``grad_*_out``
    buffers so the kernel skips its own zeroing. ``num_valid_tokens``,
    ``num_static_block`` and ``tuning`` are as in ``mxfp8_moe_bwd``.
    """
    _, bwd_tuning = parse_tuning(tuning, quant_scheme) if tuning else (None, None)
    _report_tuning(
        "backward", bwd_tuning, block_size, num_valid_tokens is not None, routed
    )
    config = _bwd_config(
        routed, quant_scheme, _no_swiglu_fields(), num_static_block, bwd_tuning
    )
    config.skip_grad_initialization = True
    return wrapped_bwd[LNC](
        x_TD.contiguous(),
        affinities_TE.reshape(-1, 1).contiguous(),
        gate_up_data.contiguous(),
        down_data.contiguous(),
        token_position_to_id,
        block_to_expert,
        grad_output_TD.contiguous(),
        block_size=block_size,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        config=config,
        gate_up_weight_scales=gate_up_scales.contiguous(),
        down_weight_scales=down_scales.contiguous(),
        num_valid_tokens=num_valid_tokens,
        hidden_states_grad_out=grad_x_out_TD,
        expert_affinities_masked_grad_out=grad_affinities_out_TE1,
        gate_up_proj_weight_grad_out=grad_gate_up_out_EDGF,
        down_proj_weight_grad_out=grad_down_out_EFD,
    )


def _replicate_only_plan(replicate_mesh, local_shape, reason: str) -> _DpPlan | None:
    """The plan for a mesh with a replica axis but no DP shard axis to gather over.

    Pure DDP reaches this. Nothing is gathered, but the replicas still need their
    gradient all-reduce, which the pre-quantized path bypasses the parametrization
    backward for. ``mesh`` goes unread at degree 1, so the replica submesh stands in.
    """
    if replicate_mesh is None:
        _warn_no_plan(reason)
        return None
    return _DpPlan(
        mesh=replicate_mesh,
        dim=0,
        degree=1,
        local_shape=local_shape,
        replicate_mesh=replicate_mesh,
    )


def expert_dp_plan(raw: torch.Tensor) -> _DpPlan | None:
    """DP gather/reduce plan discovered from one raw expert parameter.

    Pass the RAW parameter (``_parameters[name]``). Only the mesh and degree are taken
    from it, so any one of a module's expert parameters will do; ``local_shape`` is
    specialized per encoded tensor by the caller.

    With no DP axis sharding the parameter there is nothing to gather, so the encodings
    come from an already-whole weight. A replica axis still needs its gradient
    all-reduce, so that case returns a degree-1 plan; a mesh with neither returns None.

    Rejects a DP axis that shards anything but dim 0: a split of any other dim would
    cut across MX groups.
    """
    if not isinstance(raw, DTensor):
        _warn_no_plan(f"not a DTensor, shape {tuple(raw.shape)}")
        return None
    mesh = raw.device_mesh
    names = list(mesh.mesh_dim_names or [])
    local_shape = tuple(raw._local_tensor.shape)
    rep_axis = next(
        (i for i, n in enumerate(names) if n == _DP_REPLICATE_MESH_NAME), None
    )
    replicate_mesh = None if rep_axis is None else mesh[names[rep_axis]]
    dp_axis = next((i for i, n in enumerate(names) if n in _DP_MESH_NAMES), None)
    if dp_axis is None:
        return _replicate_only_plan(
            replicate_mesh, local_shape, f"no DP axis among mesh dims {names}"
        )
    dp_dim = _shard_dim(raw.placements[dp_axis])
    if dp_dim is None:
        return _replicate_only_plan(
            replicate_mesh,
            local_shape,
            f"{names[dp_axis]!r} does not shard it (placements {raw.placements}, "
            f"local {local_shape} of {tuple(raw.shape)})",
        )
    if dp_dim != 0:
        raise ValueError(
            f"MoE weight pre-quantization needs the data-parallel axis to shard the "
            f"expert dim (0), but it shards dim {dp_dim} of a "
            f"{tuple(raw.shape)} parameter. Gathering an encoding sharded on any other "
            "dim would cut across MX groups."
        )
    degree = mesh.size(dp_axis)
    if raw.shape[dp_dim] % degree:
        raise ValueError(
            f"MoE weight pre-quantization needs {names[dp_axis]!r} to divide the "
            f"expert dim evenly, but {raw.shape[dp_dim]} experts over {degree} ranks "
            f"leaves {raw.shape[dp_dim] % degree}. The gather and the gradient "
            "reduce-scatter both assume equal shards."
        )
    return _DpPlan(
        mesh=mesh[names[dp_axis]],
        dim=0,
        degree=degree,
        local_shape=local_shape,
        replicate_mesh=replicate_mesh,
    )


def _plan_degree(plan: _DpPlan | None) -> int:
    """The DP shard degree a plan gathers over; 1 when there is nothing to gather."""
    return 1 if plan is None else plan.degree


def _for_tensor(plan: _DpPlan | None, local: torch.Tensor) -> _DpPlan | None:
    """The same mesh plan, with ``local_shape`` set for one tensor.

    ``_reduce_wgrad`` validates the reduced gradient against ``local_shape``, and the
    two weights crossing this boundary have different shapes.
    """
    return None if plan is None else plan._replace(local_shape=tuple(local.shape))


def _warn_no_plan(reason: str) -> None:
    """Warn once -- not per layer per step -- that no collective will shrink."""
    global _NO_PLAN_WARNED
    if _NO_PLAN_WARNED:
        return
    _NO_PLAN_WARNED = True
    logger.warning(
        "MXFP8 MoE pre-quantization found no data-parallel gather plan (%s), so it "
        "adds quantize work without shrinking a collective.",
        reason,
    )


def _gather_encoding(data: torch.Tensor, scales: torch.Tensor, plan: _DpPlan | None):
    """All-gather one encoding pair along the expert axis."""
    return _gather(data, plan, dim=0), _gather(scales, plan, dim=0)


def _check_gate_up_halves(gate_up_EFGD: torch.Tensor) -> None:
    """Each gate/up half needs its own 32-alignment, not just their sum.

    Both gate/up contraction dims concatenate the two halves -- ``2*D`` forward, ``2*F``
    backward -- so ``quantize_experts``' check on the combined ``K`` passes a half that
    puts an MX group across the boundary.
    """
    _, f, _, d = gate_up_EFGD.shape
    for name, half in (("F", f), ("D", d)):
        if half % MX_BLOCK:
            raise ValueError(
                f"gate/up {name}={half} must be a multiple of {MX_BLOCK}; got "
                f"{half % MX_BLOCK} left over. Both contraction dims concatenate the "
                "gate and up halves, so a half off the grid puts an MX group across "
                "the boundary and corrupts dX and dW silently."
            )


def _fwd_orientations(gate_up_EFGD: torch.Tensor, down_EDF: torch.Tensor):
    """The two forward-orientation weights, as ``quantize_experts`` wants them."""
    _check_gate_up_halves(gate_up_EFGD)
    e, f, _, d = gate_up_EFGD.shape
    return gate_up_EFGD.reshape(e, f, 2 * d).contiguous(), down_EDF.contiguous()


def _bwd_orientations(gate_up_EFGD: torch.Tensor, down_EDF: torch.Tensor):
    """The two backward-orientation weights: gate/up contracts F, down contracts D."""
    _check_gate_up_halves(gate_up_EFGD)
    e, f, _, d = gate_up_EFGD.shape
    gate_up = gate_up_EFGD.permute(0, 3, 2, 1).reshape(e, d, 2 * f).contiguous()
    return gate_up, down_EDF.transpose(1, 2).contiguous()


@dataclass(frozen=True, slots=True)
class _ExpertOperands:
    """The four MXFP8 encoding pairs derived from one module's local expert shards.

    Both orientations stay resident under ``after_optimizer``, costing
    ``2 * (1 + 1/32)`` bytes per weight element per rank.

    Fields are distinct allocations so the refresher can refill them in place, and the
    order is the order ``_refill_experts`` writes them.
    """

    gate_up_data_fwd: torch.Tensor
    gate_up_scales_fwd: torch.Tensor
    down_data_fwd: torch.Tensor
    down_scales_fwd: torch.Tensor
    gate_up_data_bwd: torch.Tensor
    gate_up_scales_bwd: torch.Tensor
    down_data_bwd: torch.Tensor
    down_scales_bwd: torch.Tensor

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f.name) for f in fields(self))


def _quantize_both_orientations(gate_up_EFGD, down_EDF) -> tuple[torch.Tensor, ...]:
    """The eight encodings, in ``_ExpertOperands`` field order."""
    gate_up_fwd, down_fwd = _fwd_orientations(gate_up_EFGD, down_EDF)
    gate_up_bwd, down_bwd = _bwd_orientations(gate_up_EFGD, down_EDF)
    return (
        *quantize_experts(gate_up_fwd),
        *quantize_experts(down_fwd),
        *quantize_experts(gate_up_bwd),
        *quantize_experts(down_bwd),
    )


@torch.compile(backend=_neuron_backend, dynamic=False)
@torch.no_grad()
def _refill_experts(gate_up_EFGD, down_EDF, operands: list[torch.Tensor]) -> None:
    """Re-quantize both orientations and refill the eight operands, as one graph.

    A flat list rather than the dataclass so the refresh traces with no Python-object
    arguments. ``dynamic=False`` because the NKI quantize kernel rejects symbolic dims;
    specializing gives one static graph per distinct expert shape.
    """
    fresh = _quantize_both_orientations(gate_up_EFGD, down_EDF)
    for i, value in enumerate(fresh):
        operands[i].copy_(value)


class _PrequantRoutedMoE(torch.autograd.Function):
    """Routed MXFP8 MoE whose expert weights are quantized before the DP all-gather.

    Everything crossing this boundary is a plain local tensor: a DTensor cannot cross a
    traced Function, so all sharding is handled here with explicit collectives.

    ``gate_up_EFGD`` / ``down_EDF`` are the raw local shards in the PARAMETER's dtype.
    They carry the gradient edge back to the parameters -- without them the experts stay
    frozen -- and the weight gradients are reduced at that dtype.

    The eight ``*_fwd`` / ``*_bwd`` encodings are the resident ones under
    ``after_optimizer``, and ``None`` under ``before_gather``, which derives each pair
    immediately before its own gather instead.
    """

    @staticmethod
    def forward(
        ctx,
        x_TD,
        affinities_TE,
        gate_up_EFGD,
        down_EDF,
        gate_up_data_fwd,
        gate_up_scales_fwd,
        down_data_fwd,
        down_scales_fwd,
        gate_up_data_bwd,
        gate_up_scales_bwd,
        down_data_bwd,
        down_scales_bwd,
        token_position_to_id,
        block_to_expert,
        gate_up_plan,
        down_plan,
        block_size,
        quant_scheme,
        save_gate_up_proj_act,
        num_valid_tokens,
        num_static_block,
        tuning,
    ):
        if gate_up_data_fwd is None:
            gate_up_fwd, down_fwd = _fwd_orientations(gate_up_EFGD, down_EDF)
            gate_up_data_fwd, gate_up_scales_fwd = quantize_experts(gate_up_fwd)
            down_data_fwd, down_scales_fwd = quantize_experts(down_fwd)
        gu_data, gu_scales = _gather_encoding(
            gate_up_data_fwd, gate_up_scales_fwd, gate_up_plan
        )
        dn_data, dn_scales = _gather_encoding(down_data_fwd, down_scales_fwd, down_plan)
        output_TD, checkpoint = mxfp8_moe_fwd_prequantized(
            x_TD,
            affinities_TE,
            gu_data,
            gu_scales,
            dn_data,
            dn_scales,
            token_position_to_id,
            block_to_expert,
            block_size,
            quant_scheme,
            save_gate_up_proj_act,
            True,
            num_valid_tokens,
            num_static_block,
            tuning,
        )
        ctx.save_for_backward(
            x_TD,
            affinities_TE,
            gate_up_EFGD,
            down_EDF,
            token_position_to_id,
            block_to_expert,
            checkpoint,
            num_valid_tokens,
        )
        ctx.bwd_operands = (
            gate_up_data_bwd,
            gate_up_scales_bwd,
            down_data_bwd,
            down_scales_bwd,
        )
        ctx.plans = (gate_up_plan, down_plan)
        ctx.kernel_args = (block_size, quant_scheme)
        ctx.num_static_block = num_static_block
        ctx.tuning = tuning
        return output_TD

    @staticmethod
    def backward(ctx, grad_output_TD):
        (
            x_TD,
            affinities_TE,
            gate_up_EFGD,
            down_EDF,
            token_position_to_id,
            block_to_expert,
            checkpoint,
            num_valid_tokens,
        ) = ctx.saved_tensors
        gate_up_plan, down_plan = ctx.plans
        gu_bwd, gu_scales_bwd, dn_bwd, dn_scales_bwd = ctx.bwd_operands

        if gu_bwd is None:
            # Quantized HERE, not saved from the forward, so an encoding never outlives
            # the kernel that reads it.
            gate_up_bwd, down_bwd = _bwd_orientations(gate_up_EFGD, down_EDF)
            gu_bwd, gu_scales_bwd = quantize_experts(gate_up_bwd)
            dn_bwd, dn_scales_bwd = quantize_experts(down_bwd)
        gu_data, gu_scales = _gather_encoding(gu_bwd, gu_scales_bwd, gate_up_plan)
        dn_data, dn_scales = _gather_encoding(dn_bwd, dn_scales_bwd, down_plan)
        _, f, _, d = gate_up_EFGD.shape
        # The kernel runs over the gathered experts, not this rank's DP shard.
        grad_outs = _zeroed_grad_buffers(x_TD, affinities_TE, gu_data.shape[0], d, f)
        (
            grad_x_TD,
            grad_affinities,
            grad_gate_up_EDGF,
            grad_down_EFD,
        ) = mxfp8_moe_bwd_prequantized(
            x_TD,
            affinities_TE,
            gu_data,
            gu_scales,
            dn_data,
            dn_scales,
            checkpoint,
            token_position_to_id,
            block_to_expert,
            grad_output_TD,
            *grad_outs,
            *ctx.kernel_args,
            True,
            num_valid_tokens,
            ctx.num_static_block,
            ctx.tuning,
        )
        return (
            grad_x_TD,
            grad_affinities.reshape(affinities_TE.shape),
            _reduce_wgrad(
                grad_gate_up_EDGF.permute(0, 3, 2, 1).to(gate_up_EFGD.dtype),
                gate_up_plan,
            ),
            _reduce_wgrad(grad_down_EFD.transpose(1, 2).to(down_EDF.dtype), down_plan),
            # the eight encodings, then token_position_to_id, block_to_expert,
            # gate_up_plan, down_plan, block_size, quant_scheme,
            # save_gate_up_proj_act, num_valid_tokens, num_static_block, tuning
            *(None,) * 18,
        )


def mxfp8_routed_moe_prequantized(
    x_TD: torch.Tensor,
    masked_scores_TE: torch.Tensor,
    gate_up_EFGD: torch.Tensor,
    down_EDF: torch.Tensor,
    *,
    dp_plan: _DpPlan | None,
    operands: "_ExpertOperands | None",
    top_k: int,
    quant_scheme: str,
    save_gate_up_proj_act: bool,
    tuning: str | None = None,
) -> torch.Tensor:
    """``mxfp8_routed_moe`` with the expert weights quantized before the DP all-gather.

    The weights arrive in the SAME forward-natural layouts the BF16 entry takes --
    gate/up ``[E, F, 2, D]``, down ``[E, D, F]`` -- but as this rank's DP-LOCAL shards,
    built from the raw parameters rather than the module attributes. Each model
    assembles them its own way, and because that assembly is differentiable, autograd
    routes the gradients this returns back to whichever parameters the model holds.

    ``dp_plan`` comes from ``expert_dp_plan`` on any one raw expert parameter.
    ``operands`` holds the resident encodings under ``after_optimizer``, and is ``None``
    under ``before_gather``.

    The weights are NOT cast to bf16 here: ``quantize_experts`` quantizes from bf16
    itself, so the encodings are unchanged, while the gradient the backward reduces
    keeps the parameter's dtype.
    """
    tokens, num_experts = (int(d) for d in masked_scores_TE.shape)
    block_size = routed_block_size(tokens, top_k, num_experts, quant_scheme, tuning)
    # The block tables carry no gradient. The static prefix and live rows are as in
    # mxfp8_routed_moe.
    token_position_to_id, block_to_expert, live_rows = routed_block_tables(
        masked_scores_TE.detach(), top_k, block_size
    )
    num_static_block = routed_static_blocks(
        tokens, top_k, num_experts, block_size, quant_scheme, tuning
    )
    output_TD = _PrequantRoutedMoE.apply(
        x_TD.bfloat16(),
        masked_scores_TE.bfloat16(),
        gate_up_EFGD,
        down_EDF,
        *(operands.tensors() if operands is not None else (None,) * 8),
        token_position_to_id,
        block_to_expert,
        _for_tensor(dp_plan, gate_up_EFGD),
        _for_tensor(dp_plan, down_EDF),
        block_size,
        quant_scheme,
        save_gate_up_proj_act,
        live_rows,
        num_static_block,
        tuning,
    )
    return output_TD.type_as(x_TD)


class PrequantRoutedExpertsMixin:
    """Schedule bookkeeping for routed MXFP8 experts that pre-quantize their weights.

    Mixed into each model's ``MXFP8NKIGroupedExperts``. A model supplies only
    ``local_expert_shards``, because the two models hold their expert weights
    differently (Qwen3 one fused ``gate_up``, DeepSeek-V3 separate ``w1``/``w3``).

    Under ``after_optimizer`` the encodings are rebuilt by
    ``refresh_weight_derived_state``, the hook the dense pre-quantized linears use.
    """

    schedule: _Schedule | None

    def local_expert_shards(self) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's ``(gate_up [E, F, 2, D], down [E, D, F])`` DP-local shards.

        Read the RAW parameters, not the module attributes: an attribute runs
        SimpleFSDP's parametrization and all-gathers the bf16 weight, which is the cost
        pre-quantization exists to avoid. Keep the parameter dtype -- the weight
        gradient is reduced at it.
        """
        raise NotImplementedError

    def raw_expert_parameter(self) -> torch.Tensor:
        """Any one raw expert parameter, for ``expert_dp_plan`` to read the mesh off."""
        raise NotImplementedError

    def _init_prequant(self) -> None:
        self._operands: _ExpertOperands | None = None
        # The DP degree the resident encodings were built from.
        self._operand_degree: int | None = None

    @torch.no_grad()
    def refresh_weight_derived_state(self) -> None:
        """Re-quantize this rank's expert shards into both orientations.

        A no-op under ``before_gather``, which derives each encoding at its point of
        use, and when pre-quantization is off.

        Refills IN PLACE once allocated: rebinding would hand the module new tensor
        objects each step while the compiled graph still holds the ones it captured on
        the first trace, so the experts would keep reading step-0 encodings.
        """
        if self.schedule != "after_optimizer":
            return
        gate_up_local, down_local = self.local_expert_shards()
        self._operand_degree = _plan_degree(expert_dp_plan(self.raw_expert_parameter()))
        if self._operands is None:
            # Allocating, so it cannot go through the compiled refill; this also fixes
            # the shapes that refill is checked against.
            self._operands = _ExpertOperands(
                *_quantize_both_orientations(gate_up_local, down_local)
            )
            return
        _refill_experts(gate_up_local, down_local, list(self._operands.tensors()))

    def prequantized_forward(
        self, hidden_states: torch.Tensor, masked_scores: torch.Tensor
    ) -> torch.Tensor:
        """Run the routed MXFP8 kernels on pre-quantized expert weights."""
        if self.schedule == "after_optimizer" and self._operands is None:
            raise RuntimeError(
                "MXFP8 MoE pre-quantized encodings are missing. "
                "refresh_weight_derived_state() must run once after init_weights and "
                "before the first forward."
            )
        dp_plan = expert_dp_plan(self.raw_expert_parameter())
        degree = _plan_degree(dp_plan)
        # Re-resolved per forward, not cached: the check below has to read the
        # parameter THIS forward got.
        if self._operands is not None and degree != self._operand_degree:
            raise RuntimeError(
                f"MXFP8 MoE pre-quantized encodings were built from a weight sharded "
                f"over {self._operand_degree} ranks, but this forward sees {degree}. "
                "FSDP2 unshards the raw parameter before the forward, so the "
                "encodings would be read as if they held every expert. SimpleFSDP "
                "only."
            )
        gate_up_local, down_local = self.local_expert_shards()
        return mxfp8_routed_moe_prequantized(
            hidden_states,
            masked_scores,
            gate_up_local,
            down_local,
            dp_plan=dp_plan,
            operands=self._operands,
            top_k=self.top_k,
            quant_scheme=self.quant_scheme,
            save_gate_up_proj_act=self.save_gate_up_proj_act,
            tuning=self.tuning,
        )
