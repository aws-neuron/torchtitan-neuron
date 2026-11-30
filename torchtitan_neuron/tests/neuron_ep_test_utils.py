# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""CPU loopback references for packed EP autograd and dispatcher tests.

These model row placement and metadata, not communication between real ranks.
"""

import torch


def packed_regroup_reference(counts, capacity):
    source_totals = counts.sum(dim=1)
    source_starts = source_totals.cumsum(dim=0) - source_totals
    input_starts = source_starts.unsqueeze(1) + counts.cumsum(dim=1) - counts
    segments = [
        torch.arange(
            int(input_starts[source, expert]),
            int(input_starts[source, expert] + counts[source, expert]),
        )
        for expert in range(counts.shape[1])
        for source in range(counts.shape[0])
    ]
    active_rows = int(counts.sum())
    segments.append(torch.arange(active_rows, capacity))
    indices = torch.cat(segments).to(torch.int32)
    padded_counts = counts.sum(dim=0).to(torch.int32)
    padded_counts[-1] += capacity - active_rows
    return indices, padded_counts


def packed_permute_reference(
    hidden, packed_source_indices_N, counts, capacity, ranks, regroup_indices_C=None
):
    rank_counts = counts.sum(dim=1)
    order = packed_source_indices_N.long()
    source_major = torch.cat(
        [hidden[order], hidden.new_zeros(capacity - order.numel(), hidden.shape[1])]
    )
    indices, padded_counts = packed_regroup_reference(counts, capacity)
    gather = indices
    if regroup_indices_C is not None and counts.shape[1] > 1:
        # A reused permutation must be the one these counts build. Like the kernel,
        # gather with it and return placeholders for the indices and padded counts.
        torch.testing.assert_close(regroup_indices_C, indices, rtol=0, atol=0)
        gather = regroup_indices_C
        indices = torch.zeros(1, dtype=torch.int32)
        padded_counts = torch.full((1,), capacity, dtype=torch.int32)
    metadata = torch.zeros(4, counts.shape[0], dtype=torch.int64)
    metadata[2] = rank_counts * hidden.shape[1]
    return (
        source_major[gather.long()],
        metadata.to(torch.uint32),
        counts.clone(),
        indices if counts.shape[1] > 1 else torch.zeros(1, dtype=torch.int32),
        padded_counts,
    )


def packed_unpermute_reference(
    output,
    packed_source_indices_N,
    rank_counts,
    recv_counts,
    ranks,
    regroup_indices_C=None,
    num_local_experts=1,
):
    source_major = output
    if num_local_experts > 1:
        source_major = output[torch.argsort(regroup_indices_C.long())]
    order = packed_source_indices_N.long()
    return source_major[: order.numel()][torch.argsort(order)]
