# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Neuron-only quantization extensions kept out of core torchtitan.

Holds the MXFP8 pre-quantized SimpleFSDP weight path (``mx_prequant``), which
depends on torchao's ``neuron::`` custom ops. Opt in per recipe with
``NeuronMXFP8LinearConverter(prequantize_weights=...)``, which both enables the path
and picks when the encodings are produced: ``"after_optimizer"`` quantizes once per
step through the generic ``refresh_weight_derived_state`` hook and keeps the encodings
resident, while ``"before_gather"`` derives each one immediately before its own
all-gather instead.
"""

import importlib.util


def torchao_supports_neuron() -> bool:
    """True iff torchao is installed and exposes Neuron MXFP8 support.

    The Neuron MXFP8 path needs the torchao build that adds the ``neuron::``
    custom ops and the ``torchao.prototype.mx_formats.neuron_mxfp8`` module. Public torchao (a plain
    ``pip install torchao``) and older fork builds lack them; callers skip or raise
    rather than crash. The fork is not vended publicly yet.
    """
    if importlib.util.find_spec("torchao") is None:
        return False
    try:
        return (
            importlib.util.find_spec("torchao.prototype.mx_formats.neuron_mxfp8")
            is not None
        )
    except ModuleNotFoundError:
        return False


# Re-exported after torchao_supports_neuron is defined (these modules import it from here).
from .mx_fused import NeuronMXFP8FusedLinear  # noqa: E402,F401

__all__ = [
    "torchao_supports_neuron",
    "NeuronMXFP8FusedLinear",
]
