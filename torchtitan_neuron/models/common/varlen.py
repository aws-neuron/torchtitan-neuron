# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Varlen attention metadata for Neuron: built on the host, with a static shape."""

import functools
import logging
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from torchtitan.config import CompileConfig
from torchtitan.models.common.attention import (
    AttentionMasksType,
    VarlenAttention,
    VarlenMetadata,
)

logger = logging.getLogger(__name__)

# Static sequence capacity of a varlen batch: one sequence per this many tokens.
_TOKENS_PER_SEQUENCE_SLOT = 128


def static_varlen_metadata(
    metadata: VarlenMetadata, batch: int, seq_len: int, *, max_to_seq_len: bool = True
) -> VarlenMetadata:
    """Return ``metadata`` with a shape that depends only on ``batch`` and ``seq_len``.

    The Neuron compiler takes static shapes, and the number of documents differs per rank and
    per step. So ``cu_seq`` is padded with empty sequences at the end to a fixed count. Every
    rank and every step then runs the same graph. A batch with more documents than the fixed
    count pads to the next power of two and compiles one more graph on its rank.

    With ``max_to_seq_len``, ``max_q``/``max_k`` become ``seq_len``, an upper bound, so a
    compiled graph does not specialize on them. The eager varlen kernels pick their path from
    the real ``max_q``, so eager callers keep it.
    """
    total = batch * seq_len
    count = metadata.cu_seq_q.numel() - 1
    slots = batch * -(-seq_len // _TOKENS_PER_SEQUENCE_SLOT)
    if count > slots:
        logger.warning(
            "varlen batch holds %d documents, over the %d of the static capacity: this rank "
            "compiles a graph for %d documents",
            count,
            slots,
            1 << (count - 1).bit_length(),
        )
        slots = 1 << (count - 1).bit_length()
    cu_seq = F.pad(metadata.cu_seq_q, (0, slots - count), value=total)
    if not max_to_seq_len:
        return metadata._replace(cu_seq_q=cu_seq, cu_seq_k=cu_seq)
    return VarlenMetadata(
        cu_seq_q=cu_seq, cu_seq_k=cu_seq, max_q=seq_len, max_k=seq_len
    )


def host_varlen_metadata(
    get_attention_masks: Callable[[torch.Tensor], AttentionMasksType],
    positions: torch.Tensor,
    *,
    compiled: bool,
) -> VarlenMetadata:
    """Build the static varlen metadata of ``positions`` on the host, then move ``cu_seq`` to its device.

    The metadata ops (nonzero, cat, max) have shapes that follow the document count. On the
    device each new count compiles new graphs. On the host they compile nothing, and the values
    are the same. The ``cu_seq`` padding of ``static_varlen_metadata`` also keeps the eager
    varlen kernels on one shape. ``compiled`` also sets ``max_q``/``max_k`` to ``seq_len``.
    """
    metadata = get_attention_masks(positions.cpu())
    assert isinstance(metadata, VarlenMetadata)
    metadata = static_varlen_metadata(
        metadata, *positions.shape, max_to_seq_len=compiled
    )
    cu_seq = metadata.cu_seq_q.to(positions.device)
    return metadata._replace(cu_seq_q=cu_seq, cu_seq_k=cu_seq)


def uses_varlen_attention(model: nn.Module) -> bool:
    return any(isinstance(m, VarlenAttention) for m in model.modules())


def with_host_varlen_metadata(parallelize_fn: Callable) -> Callable:
    """Wrap ``parallelize_fn`` so a varlen model builds its metadata with ``host_varlen_metadata``.

    A model that compiles on the Neuron backend also gets ``max_q``/``max_k`` of ``seq_len``:
    per-block compile takes the metadata as a graph input.
    """

    @functools.wraps(parallelize_fn)
    def parallelize(
        model: nn.Module, *, compile_config: CompileConfig, **kwargs
    ) -> nn.Module:
        model = parallelize_fn(model, compile_config=compile_config, **kwargs)
        if uses_varlen_attention(model):
            compiled = (
                compile_config.enable
                and "model" in compile_config.components
                and compile_config.backend == "neuron"
            )
            model.get_attention_masks = functools.partial(
                host_varlen_metadata, model.get_attention_masks, compiled=compiled
            )
        return model

    return parallelize
