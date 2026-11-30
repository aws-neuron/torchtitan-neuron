# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Unit tests for the Neuron EP kernel wrappers and their tensor contracts."""

import unittest
import unittest.mock
from types import ModuleType

import torch

from torchtitan.distributed.neuron_ep import (
    permute_a2av_dispatch_compact,
    unpermute_a2av_combine_packed,
)


from .neuron_ep_test_utils import (
    packed_permute_reference,
    packed_unpermute_reference,
)


class TestPackedKernelBoundary(unittest.TestCase):
    def test_unpermute_forwards_layout_metadata_to_nkl(self):
        from torchtitan.distributed.neuron_ep import api

        nkl = ModuleType("nkilib.experimental.collectives.a2av_train")
        nkl.unpermute_a2av = unittest.mock.sentinel.unpermute
        nki_hop = ModuleType("torch_neuronx.nki_hop")
        nki_hop.wrap_nki = unittest.mock.MagicMock()
        collectives = ModuleType("nki.collectives")
        collectives.ReplicaGroup = unittest.mock.Mock(
            return_value=unittest.mock.sentinel.group
        )
        data = torch.randn(13, 3)
        indices = torch.arange(13, dtype=torch.int32)
        routes = torch.arange(7, dtype=torch.int32)
        counts = torch.ones(1, 8, dtype=torch.int32)
        launch = nki_hop.wrap_nki.return_value.__getitem__.return_value
        with (
            unittest.mock.patch.dict(
                "sys.modules", {m.__name__: m for m in (nkl, nki_hop, collectives)}
            ),
            unittest.mock.patch.object(api, "_LNC", 2),
            unittest.mock.patch.object(
                torch.compiler, "is_compiling", return_value=False
            ),
        ):
            result = api._packed_unpermute_a2av_kernel(
                data, routes, counts, counts, [list(range(8))], indices, 2
            )
        self.assertIs(result, launch.return_value)
        nki_hop.wrap_nki.assert_called_once_with(nkl.unpermute_a2av)
        nki_hop.wrap_nki.return_value.__getitem__.assert_called_once_with((2,))
        launch.assert_called_once_with(
            output=data,
            packed_source_indices=routes,
            send_counts=counts,
            recv_counts=counts,
            replica_group=unittest.mock.sentinel.group,
            regroup_indices=indices,
            num_local_experts=2,
            graph_owned_buffers=False,
        )

    def test_wrapped_kernels_select_buffer_mode(self):
        from torchtitan.distributed.neuron_ep import api

        nkl = ModuleType("nkilib.experimental.collectives.a2av_train")
        nkl.permute_a2av = unittest.mock.sentinel.permute
        nkl.unpermute_a2av = unittest.mock.sentinel.unpermute
        nki_hop = ModuleType("torch_neuronx.nki_hop")
        nki_hop.wrap_nki = unittest.mock.MagicMock()
        collectives = ModuleType("nki.collectives")
        collectives.ReplicaGroup = unittest.mock.Mock(
            return_value=unittest.mock.sentinel.group
        )
        data = torch.randn(16, 4)
        indices = torch.arange(16, dtype=torch.int32)
        counts = torch.ones(1, 8, dtype=torch.int32)
        launch = nki_hop.wrap_nki.return_value.__getitem__.return_value
        with (
            unittest.mock.patch.dict(
                "sys.modules", {m.__name__: m for m in (nkl, nki_hop, collectives)}
            ),
            unittest.mock.patch.object(api, "_LNC", 2),
        ):
            for compiling in (False, True):
                for local_experts in (1, 2):
                    with (
                        self.subTest(compiling=compiling, local_experts=local_experts),
                        unittest.mock.patch.object(
                            torch.compiler, "is_compiling", return_value=compiling
                        ),
                    ):
                        expert_counts = torch.ones(8, local_experts, dtype=torch.int32)
                        api._packed_permute_a2av_kernel(
                            data, indices, expert_counts, 16, [list(range(8))]
                        )
                        nki_hop.wrap_nki.assert_called_with(nkl.permute_a2av)
                        launch.assert_called_with(
                            hidden_states=data,
                            packed_source_indices=indices,
                            send_counts=expert_counts,
                            recv_capacity=16,
                            replica_group=unittest.mock.sentinel.group,
                            graph_owned_buffers=compiling,
                        )
                        api._packed_unpermute_a2av_kernel(
                            data,
                            indices,
                            counts,
                            counts,
                            [list(range(8))],
                            indices,
                            local_experts,
                        )
                        nki_hop.wrap_nki.assert_called_with(nkl.unpermute_a2av)
                        launch.assert_called_with(
                            output=data,
                            packed_source_indices=indices,
                            send_counts=counts,
                            recv_counts=counts,
                            replica_group=unittest.mock.sentinel.group,
                            regroup_indices=indices,
                            num_local_experts=local_experts,
                            graph_owned_buffers=compiling,
                        )


class TestPackedA2AVAutograd(unittest.TestCase):
    @staticmethod
    def _permute(
        hidden,
        indices,
        expert_counts,
        capacity,
        _ranks,
        **_kwargs,
    ):
        output = hidden.new_zeros(capacity, hidden.shape[1])
        output[: hidden.shape[0]] = hidden[indices.long()]
        rank_counts = expert_counts.sum(dim=1)
        metadata = torch.zeros(4, expert_counts.shape[0], dtype=torch.int64)
        metadata[2] = rank_counts * hidden.shape[1]
        row_indices, padded_counts = TestPackedA2AVAutograd._regroup_indices(
            expert_counts, capacity
        )
        return (
            output,
            metadata.to(torch.uint32),
            expert_counts.clone(),
            row_indices,
            padded_counts,
        )

    @staticmethod
    def _unpermute(
        output,
        indices,
        _send_counts,
        _recv_counts,
        _ranks,
        regroup_indices_C=None,
        num_local_experts=1,
    ):
        if num_local_experts > 1:
            source_major = torch.empty_like(output)
            source_major[regroup_indices_C.long()] = output
            output = source_major
        return output[: indices.shape[0]][torch.argsort(indices.long())]

    @staticmethod
    def _regroup_indices(expert_counts, capacity):
        padded_counts = expert_counts.sum(dim=0).to(torch.int32)
        padded_counts[-1] += capacity - int(padded_counts.sum())
        return (
            torch.arange(capacity, dtype=torch.int32),
            padded_counts,
        )

    def test_kernel_io_rows_use_routed_and_expert_bounds(self):
        local_tokens = 6
        top_k = 4
        # Use nle=2 to pin the generalized expert-buffer bound.
        local_experts = 2
        ep_size = 8
        hidden = 3
        routed_rows = local_tokens * top_k
        expert_rows = local_tokens * ep_size * min(top_k, local_experts)
        indices = torch.arange(routed_rows, dtype=torch.int32)
        counts = torch.tensor(
            [[2, 1]] * ep_size,
            dtype=torch.int32,
        )
        api_globals = permute_a2av_dispatch_compact.__globals__

        with unittest.mock.patch.dict(
            api_globals,
            {
                "_packed_permute_a2av_kernel": self._permute,
                "_packed_unpermute_a2av_kernel": self._unpermute,
            },
        ):
            routed = torch.randn(routed_rows, hidden, requires_grad=True)
            packed, recv_counts, padded_counts, regroup_indices = (
                permute_a2av_dispatch_compact(
                    routed,
                    indices,
                    counts,
                    expert_rows,
                    [list(range(ep_size))],
                )
            )
            self.assertEqual(padded_counts.shape, (local_experts,))
            self.assertIsNotNone(regroup_indices)
            self.assertEqual(packed.shape, (expert_rows, hidden))
            packed.sum().backward()
            self.assertEqual(routed.grad.shape, (routed_rows, hidden))

            expert_output = torch.randn(expert_rows, hidden, requires_grad=True)
            combined = unpermute_a2av_combine_packed(
                expert_output,
                indices,
                counts,
                recv_counts,
                [list(range(ep_size))],
                regroup_indices_C=regroup_indices,
            )
            self.assertEqual(combined.shape, (routed_rows, hidden))
            combined.sum().backward()
            self.assertEqual(expert_output.grad.shape, (expert_rows, hidden))

    def test_combine_backward_reuses_the_forward_regroup_indices(self):
        """With several local experts, the combine's backward dispatch is given the
        forward dispatch's regroup permutation instead of rebuilding it."""
        local_experts, ep_size, hidden = 2, 8, 3
        counts = torch.tensor([[2, 1]] * ep_size, dtype=torch.int32)
        routed_rows = int(counts.sum())
        expert_rows = 4 * ep_size * local_experts
        indices = torch.arange(routed_rows, dtype=torch.int32)
        calls = []

        def recording_permute(*args, **kwargs):
            calls.append(kwargs)
            return self._permute(*args, **kwargs)

        api_globals = permute_a2av_dispatch_compact.__globals__
        with unittest.mock.patch.dict(
            api_globals,
            {
                "_packed_permute_a2av_kernel": recording_permute,
                "_packed_unpermute_a2av_kernel": self._unpermute,
            },
        ):
            routed = torch.randn(routed_rows, hidden)
            _packed, recv_counts, _padded, regroup_indices = permute_a2av_dispatch_compact(
                routed, indices, counts, expert_rows, [list(range(ep_size))]
            )
            self.assertNotIn("regroup_indices_C", calls[0])
            expert_output = torch.randn(expert_rows, hidden, requires_grad=True)
            combined = unpermute_a2av_combine_packed(
                expert_output,
                indices,
                counts,
                recv_counts,
                [list(range(ep_size))],
                regroup_indices_C=regroup_indices,
            )
            combined.sum().backward()
        self.assertEqual(len(calls), 2)
        reused = calls[1]["regroup_indices_C"]
        torch.testing.assert_close(reused, regroup_indices, rtol=0, atol=0)
        self.assertEqual(reused.data_ptr(), regroup_indices.data_ptr())

    def test_packed_dispatch_and_combine_are_adjoints(self):
        n, hidden, capacity, ep_size = 8, 3, 16, 8
        indices = torch.arange(n, dtype=torch.int32)
        counts = torch.ones(ep_size, 1, dtype=torch.int32)
        api_globals = permute_a2av_dispatch_compact.__globals__
        with unittest.mock.patch.dict(
            api_globals,
            {
                "_packed_permute_a2av_kernel": self._permute,
                "_packed_unpermute_a2av_kernel": self._unpermute,
            },
        ):
            routed = torch.randn(n, hidden, requires_grad=True)
            packed, recv_counts, padded_counts, regroup_indices = (
                permute_a2av_dispatch_compact(
                    routed,
                    indices,
                    counts,
                    capacity,
                    [list(range(ep_size))],
                )
            )
            self.assertEqual(int(padded_counts[0]), capacity)
            self.assertIsNone(regroup_indices)
            self.assertEqual(packed.shape, (capacity, hidden))
            packed.sum().backward()
            torch.testing.assert_close(routed.grad, torch.ones_like(routed))

            expert_output = torch.randn(capacity, hidden, requires_grad=True)
            combined = unpermute_a2av_combine_packed(
                expert_output,
                indices,
                counts,
                recv_counts,
                [list(range(ep_size))],
            )
            combined.sum().backward()
            expected = torch.zeros_like(expert_output)
            expected[:n] = 1
            torch.testing.assert_close(expert_output.grad, expected)

    def test_multiple_experts_use_the_single_autograd_wrapper(self):
        n, hidden, capacity = 6, 3, 10
        indices = torch.arange(n, dtype=torch.int32)
        counts = torch.tensor([[2, 1], [1, 2]], dtype=torch.int32)
        expected_regroup_indices = torch.tensor(
            [0, 1, 3, 2, 4, 5, 6, 7, 8, 9],
            dtype=torch.int32,
        )

        def permute(
            hidden_states,
            _indices,
            expert_counts,
            recv_capacity,
            _ranks,
            **_kwargs,
        ):
            source_major = hidden_states.new_zeros(
                recv_capacity,
                hidden_states.shape[1],
            )
            source_major[: hidden_states.shape[0]] = hidden_states
            rank_counts = expert_counts.sum(dim=1)
            metadata = torch.zeros(4, expert_counts.shape[0], dtype=torch.int64)
            metadata[2] = rank_counts * hidden_states.shape[1]
            return (
                source_major[expected_regroup_indices.to(torch.int64)],
                metadata.to(torch.uint32),
                expert_counts.clone(),
                expected_regroup_indices,
                TestPackedA2AVAutograd._regroup_indices(expert_counts, recv_capacity)[
                    1
                ],
            )

        seen_unpermute = []

        def unpermute(*args):
            self.assertIs(args[5], expected_regroup_indices)
            self.assertEqual(args[6], 2)
            seen_unpermute.append(args)
            return self._unpermute(*args)

        api_globals = permute_a2av_dispatch_compact.__globals__
        with unittest.mock.patch.dict(
            api_globals,
            {
                "_packed_permute_a2av_kernel": permute,
                "_packed_unpermute_a2av_kernel": unpermute,
            },
        ):
            routed = torch.randn(n, hidden, requires_grad=True)
            packed, recv_counts, padded_counts, regroup_indices = (
                permute_a2av_dispatch_compact(
                    routed,
                    indices,
                    counts,
                    capacity,
                    [[0, 1]],
                )
            )
            torch.testing.assert_close(
                recv_counts,
                counts.sum(dim=1).to(torch.int32).view(1, -1),
            )
            self.assertEqual(int(padded_counts.sum()), capacity)
            torch.testing.assert_close(regroup_indices, expected_regroup_indices)

            packed_weights = torch.arange(
                capacity * hidden,
                dtype=packed.dtype,
            ).view(capacity, hidden)
            (packed * packed_weights).sum().backward()
            source_major_grad = torch.empty_like(packed_weights)
            source_major_grad[expected_regroup_indices.to(torch.int64)] = packed_weights
            torch.testing.assert_close(routed.grad, source_major_grad[:n])

            expert_output = torch.randn(capacity, hidden, requires_grad=True)
            combined = unpermute_a2av_combine_packed(
                expert_output,
                indices,
                counts,
                recv_counts,
                [[0, 1]],
                regroup_indices_C=regroup_indices,
            )
            source_major_output = torch.empty_like(expert_output)
            source_major_output[expected_regroup_indices.to(torch.int64)] = (
                expert_output.detach()
            )
            torch.testing.assert_close(combined, source_major_output[:n])

            combined_weights = torch.arange(
                n * hidden,
                dtype=combined.dtype,
            ).view(n, hidden)
            (combined * combined_weights).sum().backward()
            padded_source_grad = torch.zeros_like(expert_output)
            padded_source_grad[:n] = combined_weights
            torch.testing.assert_close(
                expert_output.grad,
                padded_source_grad[expected_regroup_indices.to(torch.int64)],
            )

        self.assertEqual(len(seen_unpermute), 2)

    def test_multiple_experts_require_inverse_indices(self):
        from torchtitan.distributed.neuron_ep import api

        with (
            unittest.mock.patch.object(api, "_packed_unpermute_a2av_kernel") as kernel,
            self.assertRaisesRegex(ValueError, "regroup_indices_C is required"),
        ):
            unpermute_a2av_combine_packed(
                torch.zeros(8, 3),
                torch.arange(4, dtype=torch.int32),
                torch.zeros(8, 2, dtype=torch.int32),
                torch.zeros(1, 8, dtype=torch.int32),
                [list(range(8))],
            )
        kernel.assert_not_called()

    def test_recv_counts_divide_before_int32_narrowing(self):
        hidden = 4096
        indices = torch.zeros(1, dtype=torch.int32)
        counts = torch.tensor(
            [[1], [0], [0], [0], [0], [0], [0], [0]], dtype=torch.int32
        )

        def permute_with_large_metadata(input_tensor, *_args):
            metadata = torch.zeros(4, 8, dtype=torch.uint32)
            metadata[2, 0] = 2**31
            return (
                input_tensor,
                metadata,
                counts.clone(),
                torch.zeros(1, dtype=torch.int32),
                counts[0],
            )

        api_globals = permute_a2av_dispatch_compact.__globals__
        with unittest.mock.patch.dict(
            api_globals,
            {"_packed_permute_a2av_kernel": permute_with_large_metadata},
        ):
            _packed, recv_counts, _padded_counts, _regroup_indices = (
                permute_a2av_dispatch_compact(
                    torch.zeros(1, hidden),
                    indices,
                    counts,
                    1,
                    [list(range(8))],
                )
            )
        self.assertEqual(int(recv_counts[0, 0]), 2**31 // hidden)

    def test_expert_major_dispatch_combine_and_adjoints(self):
        from torchtitan.distributed.neuron_ep import api

        for nle in (1, 2):
            with self.subTest(nle=nle):
                self._check_adjoints(api, nle)

    def _check_adjoints(self, api, nle):
        ep, n, hidden, capacity = 8, 7, 3, 13
        vector = torch.tensor([5, 1, 6, 4, 0, 3, 2], dtype=torch.int32)
        counts = torch.tensor(
            [[1, 1], [0, 0], [0, 1], [0, 0], [2, 1], [0, 0], [0, 0], [1, 0]],
            dtype=torch.int32,
        )
        if nle == 1:
            counts = counts.sum(1, keepdim=True).to(torch.int32)
        rank_counts = counts.sum(1).to(torch.int32).view(1, ep)
        # Independently sort source-major rows by their local expert label.
        expert_labels = torch.repeat_interleave(
            torch.arange(nle).repeat(ep), counts.reshape(-1).long()
        )
        regroup = torch.cat(
            [torch.argsort(expert_labels, stable=True), torch.arange(n, capacity)]
        ).to(torch.int32)
        routed_order = vector[regroup[:n].long()].long()
        padded_counts = counts.sum(0).to(torch.int32)
        padded_counts[-1] += capacity - n
        ranks = [list(range(ep))]
        inputs = torch.arange(n * hidden, dtype=torch.float32).view(n, hidden)
        inputs.requires_grad_()
        with (
            unittest.mock.patch.object(
                api,
                "_packed_permute_a2av_kernel",
                side_effect=packed_permute_reference,
            ) as permute,
            unittest.mock.patch.object(
                api,
                "_packed_unpermute_a2av_kernel",
                side_effect=packed_unpermute_reference,
            ) as unpermute,
        ):
            packed, recv_counts, actual_counts, actual_regroup = (
                permute_a2av_dispatch_compact(inputs, vector, counts, capacity, ranks)
            )
            expected = torch.cat(
                [inputs.detach()[routed_order], inputs.new_zeros(capacity - n, hidden)]
            )
            torch.testing.assert_close(packed, expected, rtol=0, atol=0)
            torch.testing.assert_close(recv_counts, rank_counts, rtol=0, atol=0)
            torch.testing.assert_close(actual_counts, padded_counts, rtol=0, atol=0)
            if nle == 1:
                self.assertIsNone(actual_regroup)
            else:
                torch.testing.assert_close(actual_regroup, regroup, rtol=0, atol=0)
            self.assertFalse(recv_counts.requires_grad)
            self.assertFalse(actual_counts.requires_grad)
            self.assertEqual(permute.call_count, 1)

            # The inverse must ignore dirty unused rows and accept strided gradients.
            upstream = (
                torch.arange(capacity * hidden, dtype=torch.float32)
                .view(hidden, capacity)
                .t()
            )
            upstream[n:] = float("nan")
            self.assertFalse(upstream.is_contiguous())
            packed.backward(upstream)
            torch.testing.assert_close(
                inputs.grad,
                upstream[:n][torch.argsort(routed_order)],
                rtol=0,
                atol=0,
            )
            self.assertTrue(unpermute.call_args.args[0].is_contiguous())
            self.assertEqual(unpermute.call_args.args[-1], nle)
            self.assertIs(unpermute.call_args.args[-2], actual_regroup)

            expert_output = expected.clone().requires_grad_()
            with torch.no_grad():
                expert_output[n:] = float("inf")
            combined = unpermute_a2av_combine_packed(
                expert_output,
                vector,
                counts,
                recv_counts,
                ranks,
                actual_regroup,
            )
            torch.testing.assert_close(combined, inputs.detach(), rtol=0, atol=0)
            combined_grad = (
                torch.arange(n * hidden, dtype=torch.float32).view(hidden, n).t() + 11
            )
            combined.backward(combined_grad)
            torch.testing.assert_close(
                expert_output.grad,
                torch.cat(
                    [
                        combined_grad[routed_order],
                        inputs.new_zeros(capacity - n, hidden),
                    ]
                ),
                rtol=0,
                atol=0,
            )
            self.assertTrue(permute.call_args.args[0].is_contiguous())
            torch.testing.assert_close(permute.call_args.args[2], counts)
            self.assertEqual(permute.call_count, 2)
            self.assertEqual(unpermute.call_count, 2)
            self.assertIs(permute.call_args.args[1], vector)


class TestPackedA2AVLNCContract(unittest.TestCase):
    def test_lnc2_grid(self):
        from torchtitan.distributed.neuron_ep.api import _packed_lnc2_grid

        self.assertEqual(_packed_lnc2_grid(2), (2,))

    def test_non_lnc2_fails_before_kernel_launch(self):
        from torchtitan.distributed.neuron_ep.api import _packed_lnc2_grid

        with self.assertRaisesRegex(RuntimeError, "NEURON_LOGICAL_NC_CONFIG=2"):
            _packed_lnc2_grid(1)

    def test_replica_groups_require_complete_aligned_devices(self):
        from torchtitan.distributed.neuron_ep.api import _validate_packed_ep_ranks

        _validate_packed_ep_ranks([list(range(8)), list(range(8, 16))])
        for invalid in (
            [list(range(4))],
            [list(range(10))],
            [list(range(2, 10))],
            [[0, 1, 2, 3, 5, 6, 7, 8]],
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "packed A2AV"),
            ):
                _validate_packed_ep_ranks(invalid)


class TestPackedSourceIndexAutograd(unittest.TestCase):
    def test_nonidentity_permutation_with_nonuniform_gradients(self):
        n, h, c, ep = 7, 3, 13, 8
        vector = torch.tensor([5, 1, 6, 4, 0, 3, 2], dtype=torch.int32)
        rank_counts = torch.tensor(
            [[2, 0, 1, 0, 3, 0, 0, 1]],
            dtype=torch.int32,
        )
        counts = rank_counts.T.contiguous()
        seen = []

        def permute(x, packed_source_indices_N, cnt, cap, ranks, **_kwargs):
            seen.append(packed_source_indices_N)
            torch.testing.assert_close(packed_source_indices_N, vector, rtol=0, atol=0)
            output = torch.cat(
                [x[packed_source_indices_N.long()], x.new_zeros(cap - n, h)]
            )
            metadata = torch.zeros(4, ep, dtype=torch.int64)
            metadata[2] = cnt.sum(dim=1) * h
            return (
                output,
                metadata.to(torch.uint32),
                cnt.clone(),
                torch.zeros(1, dtype=torch.int32),
                torch.tensor([cap], dtype=torch.int32),
            )

        def unpermute(
            output,
            packed_source_indices_N,
            cnt,
            recv_counts,
            ranks,
            regroup_indices_C=None,
            num_local_experts=1,
        ):
            self.assertEqual(num_local_experts, 1)
            self.assertIsNone(regroup_indices_C)
            self.assertIs(packed_source_indices_N, vector)
            order = vector.long()
            return output[:n][torch.argsort(order)]

        with unittest.mock.patch.dict(
            permute_a2av_dispatch_compact.__globals__,
            {
                "_packed_permute_a2av_kernel": permute,
                "_packed_unpermute_a2av_kernel": unpermute,
            },
        ):
            ranks = [list(range(ep))]
            routed = (
                torch.arange(n * h, dtype=torch.float32).reshape(n, h).requires_grad_()
            )
            packed, recv_counts, _padded_counts, regroup_indices = (
                permute_a2av_dispatch_compact(
                    routed,
                    vector,
                    counts,
                    c,
                    ranks,
                )
            )
            self.assertIsNone(regroup_indices)
            packed_grad = torch.arange(c * h, dtype=torch.float32).reshape(c, h) + 2
            packed.backward(packed_grad)
            torch.testing.assert_close(
                routed.grad,
                packed_grad[:n][torch.argsort(vector.long())],
                rtol=0,
                atol=0,
            )
            expert = (
                torch.arange(c * h, dtype=torch.float32).reshape(c, h).requires_grad_()
            )
            combined = unpermute_a2av_combine_packed(
                expert, vector, counts, recv_counts, ranks
            )
            combined_grad = torch.arange(n * h, dtype=torch.float32).reshape(n, h) + 11
            combined.backward(combined_grad)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(x is vector for x in seen))
        expected = torch.cat([combined_grad[vector.long()], torch.zeros(c - n, h)])
        torch.testing.assert_close(expert.grad, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
