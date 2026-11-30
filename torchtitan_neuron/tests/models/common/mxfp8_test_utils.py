# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Assertions shared by the MXFP8 recipe tests."""


def assert_nki_wrapx(opts):
    """``opts`` pick the NKI lowering, the wrapX layout and the two-GEMM backward."""
    from torchao.prototype.mx_formats.neuron_mxfp8 import NeuronLowering, QuantScheme

    assert opts.lowering is NeuronLowering.NKI
    assert opts.nki.quant_scheme is QuantScheme.WRAPX
    assert opts.nki.fused_backward is False
