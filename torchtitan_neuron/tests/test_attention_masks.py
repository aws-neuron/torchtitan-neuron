# Copyright (c) Amazon.com, Inc. or its affiliates
# All rights reserved.
#
# Licensed under the BSD-3-Clause license.

"""Unit tests for GPT-OSS attention mask construction (get_attention_masks).

GPT-OSS alternates full-attention and sliding-window-attention layers. Its
``GptOssModel.get_attention_masks`` builds a dict of block masks on the flex path:
always a ``basic_mask``, plus a ``sliding_window_mask`` when any layer requests a
window. This covers that branching logic and the composed mask_mods.

``create_attention_mask`` (which compiles ``create_block_mask``) is patched out so
the tests exercise GPT-OSS's own logic -- the mask_mod composition and per-mask
selection -- without depending on block-mask compilation (device/backend-specific).
The composed mask_mod is captured and evaluated directly to verify the window
restriction. ``get_attention_masks`` reads only ``self.config``, so we drive it with
the debug config rather than instantiating the full model.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import pytest

import torch

# Importing the gpt_oss model pulls torchtitan.distributed, which needs the Neuron
# stack. Gate so collection works on a host without it.
pytest.importorskip("spmd_types")

from torchtitan.models.gpt_oss import model_registry  # noqa: E402
from torchtitan.models.gpt_oss.model import GptOssModel  # noqa: E402


def _flex_debug_config():
    # attn_backend="flex" so inner_attention is FlexAttention.Config (the debug
    # model puts a sliding window on even-indexed layers).
    return model_registry("debugmodel", attn_backend="flex").model


class TestGptOssAttentionMasks(unittest.TestCase):
    S = 256

    def _build_masks(self, cfg):
        """Run get_attention_masks with create_attention_mask stubbed to record the
        composed mask_mod per named mask (returns the mask_mod itself as the mask)."""
        positions = torch.arange(self.S).unsqueeze(0)  # [B=1, S]

        def _capture(mask_mod, B, H, q_len, kv_len, **kwargs):
            return mask_mod  # stand in for the BlockMask; keep the mask_mod itself

        with mock.patch(
            "torchtitan.models.gpt_oss.model.create_attention_mask", _capture
        ):
            return GptOssModel.get_attention_masks(
                SimpleNamespace(config=cfg), positions
            )

    def test_flex_builds_basic_and_sliding_window_masks(self):
        masks = self._build_masks(_flex_debug_config())
        self.assertIsInstance(masks, dict)
        self.assertEqual(set(masks), {"basic_mask", "sliding_window_mask"})

    def test_only_basic_mask_when_no_layer_uses_sliding_window(self):
        cfg = _flex_debug_config()
        for layer in cfg.layers:
            layer.attention.sliding_window_size = None
        masks = self._build_masks(cfg)
        self.assertEqual(set(masks), {"basic_mask"})

    def test_sliding_window_mask_restricts_range(self):
        cfg = _flex_debug_config()
        # The debug model's windowed layers use sliding_window_size=128.
        window = next(
            layer.attention.sliding_window_size
            for layer in cfg.layers
            if layer.attention.sliding_window_size is not None
        )
        composed_mask_mod = self._build_masks(cfg)["sliding_window_mask"]

        def allowed(q_idx: int, kv_idx: int) -> bool:
            zero = torch.tensor(0)
            return bool(
                composed_mask_mod(zero, zero, torch.tensor(q_idx), torch.tensor(kv_idx))
            )

        # Causal + within-window (q - kv < window) -> attention allowed.
        self.assertTrue(allowed(200, 200 - (window - 1)))
        # Causal but beyond the window (q - kv >= window) -> masked out.
        self.assertFalse(allowed(200, 200 - window))
        # Future token (kv > q) -> masked by causality.
        self.assertFalse(allowed(200, 201))


class TestStaticVarlenMetadata(unittest.TestCase):
    B, S = 4, 4096

    @staticmethod
    def _positions(doc_lens_per_row):
        rows = [torch.cat([torch.arange(n) for n in lens]) for lens in doc_lens_per_row]
        return torch.stack(rows)

    def _metadata(self, positions):
        from torchtitan.models.common.attention import (
            create_varlen_metadata_for_document,
        )

        from torchtitan_neuron.models.common.varlen import static_varlen_metadata

        meta = create_varlen_metadata_for_document(positions)
        return meta, static_varlen_metadata(meta, *positions.shape)

    def test_same_shape_and_max_for_any_document_count(self):
        few = self._positions([[self.S]] * self.B)
        many = self._positions([[1000, 1000, 2000, 96]] * self.B)
        for positions in (few, many):
            meta, static = self._metadata(positions)
            self.assertEqual(static.cu_seq_q.shape, (self.B * self.S // 128 + 1,))
            self.assertIs(static.cu_seq_q, static.cu_seq_k)
            self.assertEqual((static.max_q, static.max_k), (self.S, self.S))
            count = meta.cu_seq_q.numel()
            self.assertTrue(torch.equal(static.cu_seq_q[:count], meta.cu_seq_q))
            self.assertTrue(bool((static.cu_seq_q[count:] == self.B * self.S).all()))

    def test_more_documents_than_capacity_pads_to_power_of_two(self):
        positions = self._positions([[16] * (self.S // 16)] * self.B)
        meta, static = self._metadata(positions)
        self.assertEqual(meta.cu_seq_q.numel() - 1, self.B * self.S // 16)
        self.assertEqual(static.cu_seq_q.shape, (1024 + 1,))
        self.assertTrue(torch.equal(static.cu_seq_q, meta.cu_seq_q))

    def _parallelized_masks(self, compile_config):
        from torchtitan.models.common.attention import (
            create_varlen_metadata_for_document,
            VarlenAttention,
        )

        from torchtitan_neuron.models.common.varlen import with_host_varlen_metadata

        seen_devices = []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = VarlenAttention(VarlenAttention.Config())

            def get_attention_masks(self, positions):
                seen_devices.append(positions.device)
                return create_varlen_metadata_for_document(positions)

        def parallelize(model, *, compile_config, training):
            return model

        model = with_host_varlen_metadata(parallelize)(
            Model(), compile_config=compile_config, training=None
        )
        positions = self._positions([[1000, 1000, 2000, 96]] * self.B)
        meta = create_varlen_metadata_for_document(positions)
        return meta, model.get_attention_masks(positions=positions), seen_devices

    def test_compiled_neuron_model_gets_static_host_metadata(self):
        from torchtitan.config import CompileConfig

        meta, seen, devices = self._parallelized_masks(
            CompileConfig(enable=True, backend="neuron")
        )
        self.assertEqual(devices, [torch.device("cpu")])
        self.assertEqual(seen.cu_seq_q.shape, (self.B * self.S // 128 + 1,))
        self.assertIs(seen.cu_seq_q, seen.cu_seq_k)
        self.assertEqual((seen.max_q, seen.max_k), (self.S, self.S))

    def test_uncompiled_model_gets_static_host_metadata_with_real_max(self):
        from torchtitan.config import CompileConfig

        for config in (
            CompileConfig(enable=False, backend="neuron"),
            CompileConfig(enable=True, backend="inductor"),
        ):
            meta, seen, devices = self._parallelized_masks(config)
            self.assertEqual(devices, [torch.device("cpu")])
            count = meta.cu_seq_q.numel()
            self.assertEqual(seen.cu_seq_q.shape, (self.B * self.S // 128 + 1,))
            self.assertTrue(torch.equal(seen.cu_seq_q[:count], meta.cu_seq_q))
            self.assertIs(seen.cu_seq_q, seen.cu_seq_k)
            self.assertEqual((seen.max_q, seen.max_k), (meta.max_q, meta.max_k))
            self.assertLess(seen.max_q, self.S)

    def test_model_without_varlen_attention_is_unchanged(self):
        from torchtitan.config import CompileConfig

        from torchtitan_neuron.models.common.varlen import with_host_varlen_metadata

        model = torch.nn.Linear(2, 2)
        before = model.__dict__.copy()
        out = with_host_varlen_metadata(lambda m, *, compile_config: m)(
            model, compile_config=CompileConfig(enable=True, backend="neuron")
        )
        self.assertIs(out, model)
        self.assertNotIn("get_attention_masks", out.__dict__)
        self.assertEqual(set(out.__dict__), set(before))


if __name__ == "__main__":
    unittest.main()
