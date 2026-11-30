# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Neuron kernels registered on the ``torchtitan::silu_and_mul`` custom ops.

``torchtitan/overrides/fused_swiglu.py`` registers Neuron kernels on its
CUDA-only ops with ``register_kernel("neuron")``. These tests check, on a Neuron
device, that the ops dispatch to them, that autograd through the op's
registered backward matches ``F.silu(gate) * up``, and that ``FusedSwiGLU``
matches the stock ``FeedForward`` with the same weights.
"""

import unittest

import torch
import torch.nn.functional as F

from torchtitan.tools.utils import device_type

# R = rows (flattened tokens), F = hidden (FFN) dim.
_R, _F = 64, 128


def _reference(gate_RF, up_RF, grad_out_RF):
    gate = gate_RF.detach().cpu().float().requires_grad_()
    up = up_RF.detach().cpu().float().requires_grad_()
    out = F.silu(gate) * up
    out.backward(grad_out_RF.detach().cpu().float())
    return out, gate.grad, up.grad


@unittest.skipUnless(device_type == "neuron", "requires a Neuron device")
class TestSiluAndMulNeuron(unittest.TestCase):
    def setUp(self):
        from torchtitan.overrides import fused_swiglu

        self.op = fused_swiglu.silu_and_mul_op
        torch.manual_seed(0)

    def _check(self, gate_RF, up_RF, offsets=None, valid_rows=_R):
        gate_RF = gate_RF.requires_grad_()
        up_RF = up_RF.requires_grad_()
        grad_out_RF = torch.randn(_R, _F, dtype=torch.bfloat16, device="neuron")
        out_RF = self.op(gate_RF, up_RF, offsets)
        out_RF.backward(grad_out_RF)
        ref_out, ref_gate, ref_up = _reference(gate_RF, up_RF, grad_out_RF)
        tol = {"atol": 2e-2, "rtol": 2e-2}
        rows = slice(0, valid_rows)
        self.assertEqual(out_RF.dtype, torch.bfloat16)
        torch.testing.assert_close(out_RF.cpu().float()[rows], ref_out[rows], **tol)
        torch.testing.assert_close(
            gate_RF.grad.cpu().float()[rows], ref_gate[rows], **tol
        )
        torch.testing.assert_close(up_RF.grad.cpu().float()[rows], ref_up[rows], **tol)

    def test_forward_backward(self):
        gate_RF, up_RF = (
            torch.randn(_R, _F, dtype=torch.bfloat16, device="neuron") for _ in range(2)
        )
        self._check(gate_RF, up_RF)

    def test_strided_inputs(self):
        # FusedGroupedExperts passes strided views from unbind(-1).
        gate_up_RF2 = torch.randn(_R, _F, 2, dtype=torch.bfloat16, device="neuron")
        gate_RF, up_RF = (t.detach() for t in gate_up_RF2.unbind(-1))
        self._check(gate_RF, up_RF)

    def test_offsets(self):
        offsets = torch.tensor([16, 48], dtype=torch.int32, device="neuron")
        gate_RF, up_RF = (
            torch.randn(_R, _F, dtype=torch.bfloat16, device="neuron") for _ in range(2)
        )
        self._check(gate_RF, up_RF, offsets, valid_rows=48)

    def test_opcheck(self):
        gate_RF, up_RF = (
            torch.randn(
                _R, _F, dtype=torch.bfloat16, device="neuron", requires_grad=True
            )
            for _ in range(2)
        )
        torch.library.opcheck(
            self.op,
            (gate_RF, up_RF),
            # test_autograd_registration is NYI for devices other than CPU/CUDA/XPU;
            # the numerics tests above cover autograd through the registered backward.
            test_utils=("test_schema", "test_faketensor"),
        )

    def test_fused_swiglu_matches_stock_feed_forward(self):
        from torchtitan.models.common.feed_forward import FeedForward
        from torchtitan.models.common.nn_modules import Linear
        from torchtitan.overrides.fused_swiglu import FusedSwiGLU

        dim, hidden = 64, _F
        linears = {
            "w1": Linear.Config(in_features=dim, out_features=hidden),
            "w2": Linear.Config(in_features=hidden, out_features=dim),
            "w3": Linear.Config(in_features=dim, out_features=hidden),
        }
        stock = FeedForward.Config(**linears).build()
        with torch.no_grad():
            for p in stock.parameters():
                p.copy_(torch.randn_like(p))
        fused = FusedSwiGLU.Config(**linears).build()
        fused.load_state_dict(stock.state_dict())
        stock, fused = stock.to("neuron"), fused.to("neuron")

        x = torch.randn(4, 16, dim, device="neuron")
        x_stock = x.clone().requires_grad_()
        x_fused = x.clone().requires_grad_()
        stock(x_stock).sum().backward()
        fused(x_fused).sum().backward()
        torch.testing.assert_close(fused(x).cpu(), stock(x).cpu(), atol=1e-4, rtol=1e-4)
        # The fused gate/up einsum and the stock w1/w3 linears accumulate in a
        # different order; on trn3 the input gradient differs by up to ~1.1e-3
        # absolute / ~3.8e-3 relative in a few elements.
        grad_tol = {"atol": 5e-3, "rtol": 1e-2}
        torch.testing.assert_close(x_fused.grad.cpu(), x_stock.grad.cpu(), **grad_tol)
        torch.testing.assert_close(
            fused.w13.grad[:, 0].cpu(), stock.w1.weight.grad.cpu(), **grad_tol
        )
        torch.testing.assert_close(
            fused.w13.grad[:, 1].cpu(), stock.w3.weight.grad.cpu(), **grad_tol
        )


if __name__ == "__main__":
    unittest.main()
