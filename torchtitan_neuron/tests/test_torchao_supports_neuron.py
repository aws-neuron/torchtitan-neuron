# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""CPU unit tests for torchao_supports_neuron with a faked torchao install."""

import importlib.machinery
import importlib.util
import unittest
from unittest import mock

from torchtitan_neuron.components.quantization import torchao_supports_neuron

_NEURON_MXFP8 = "torchao.prototype.mx_formats.neuron_mxfp8"


class TestTorchaoSupportsNeuron(unittest.TestCase):
    def _check(self, present: set[str]) -> bool:
        def find_spec(name, package=None):
            if name in present:
                return importlib.machinery.ModuleSpec(name, None)
            if name == _NEURON_MXFP8:
                raise ModuleNotFoundError(name)
            return None

        with mock.patch.object(importlib.util, "find_spec", find_spec):
            return torchao_supports_neuron()

    def test_true_with_neuron_mxfp8_module(self):
        self.assertTrue(self._check({"torchao", _NEURON_MXFP8}))

    def test_false_without_neuron_mxfp8_module(self):
        self.assertFalse(self._check({"torchao"}))

    def test_false_without_torchao(self):
        self.assertFalse(self._check(set()))


if __name__ == "__main__":
    unittest.main()
