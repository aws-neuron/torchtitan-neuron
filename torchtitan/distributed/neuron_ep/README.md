# Neuron Expert Parallelism

This package integrates the NKI Library (`nkilib`) `permute_a2av` and
`unpermute_a2av` kernels with TorchTitan's token dispatcher and autograd.

The NKI Library kernels own the packed communication and layout operations. `permute_a2av`
returns data in local-expert-major order and internally builds the
inverse row indices and padded expert counts. `unpermute_a2av` uses those indices
to scatter expert-major input directly into its source-major communication send
buffer before the reverse all-to-all. There is no separate layout kernel launch
or PyTorch layout `index_copy` in this path.

TorchTitan builds packed source indices and `[EP, NLE]` send counts, saves the
metadata, and passes inverse indices plus `NLE` to the kernels. It owns autograd, grouped
matrix multiplication, and router-score reduction. Missing inverse indices are
rejected for `NLE > 1`. `NLE == 1` skips metadata construction and row scatter;
the dispatcher exposes `None` for the unused inverse map.

Standard and local dispatch do not add Neuron-specific
grouped-mm padding in core.

The internal `nkilib` metadata helper lives in
`nkilib.experimental.collectives.a2av_train._packed_metadata`. The integrated call runs
inside permute's LNC=2 launch, with disjoint output tiles and a barrier before
return. Unused capacity belongs to the final expert; counts are not individually
rounded to tile boundaries. Tail indices remain an identity mapping.

Forward:

```text
TorchTitan routing -> nkilib permute (expert-major data + inverse indices + counts)
                  -> grouped expert computation
                  -> nkilib unpermute (internal scatter + reverse A2AV)
                  -> TorchTitan score reduction
```

Backward:

```text
combine backward  -> nkilib permute -> expert-major output gradients
expert backward   -> expert-major input gradients
dispatch backward -> nkilib unpermute (saved indices + NLE) -> routed input gradients
```

A separate gather is unnecessary because permute directly returns expert-major
rows in both forward dispatch and combine backward. The obsolete fixed-stride
`a2av_regroup.py` implementation and its wrappers have been removed.

## Synchronization

The packed `nkilib` dispatch uses one rank-level AllToAllV for all local experts.
One AllReduce precedes the payload transfer and depends on completion of each
rank's send packing, receive-buffer zero fill, and communication metadata writes.
The existing receive core barrier orders the local expert-row gather afterward.

Final combine accumulation retains the activation dtype. Weight-gradient
buffers and casts are unchanged.
