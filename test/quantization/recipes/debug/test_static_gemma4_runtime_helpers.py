# Copyright (c) 2026 Samsung Electronics Co., Ltd. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for CPU helper functions in static_gemma4_runtime.

These tests exercise the pure-Python helper functions
(`_normalize_valid_token_mask`, `_validate_padding_layout`) without
requiring a real Gemma4 model or processor.
"""

import contextlib
import importlib.util
import io
import unittest
from types import SimpleNamespace
from typing import Any

import torch

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is required for runtime config")
class TestStaticGemma4RuntimeConfig(unittest.TestCase):
    def test_finalize_is_opt_in_and_config_values_are_validated(self):
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4RuntimeConfig,
        )

        self.assertFalse(StaticGemma4RuntimeConfig().last_token_only_prefill)
        self.assertTrue(
            StaticGemma4RuntimeConfig(
                last_token_only_prefill=True
            ).last_token_only_prefill
        )
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            StaticGemma4RuntimeConfig(last_token_only_prefill="false")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "directory path or null"):
            StaticGemma4RuntimeConfig(text_artifacts=123)  # type: ignore[arg-type]


@unittest.skipUnless(
    HAS_TRANSFORMERS, "transformers is required for static runtime helpers"
)
class TestNormalizeValidTokenMask(unittest.TestCase):
    """Tests for _normalize_valid_token_mask."""

    def test_with_attention_mask(self):
        """When attention_mask is provided, it should be converted to bool."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _normalize_valid_token_mask,
        )

        input_ids = torch.tensor([[1, 2, 3, 0, 0]])
        attention_mask = torch.tensor([[1, 1, 1, 0, 0]])
        result = _normalize_valid_token_mask(
            input_ids,  # type: ignore[arg-type]
            attention_mask,
            pad_token_id=0,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([[True, True, True, False, False]])
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual(result.dtype, torch.bool)

    def test_without_attention_mask_uses_pad_token_id(self):
        """When attention_mask is None, derive from pad_token_id comparison."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _normalize_valid_token_mask,
        )

        input_ids = torch.tensor([[1, 2, 3, 0, 0]])
        result = _normalize_valid_token_mask(
            input_ids,  # type: ignore[arg-type]
            None,
            pad_token_id=0,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([[True, True, True, False, False]])
        self.assertTrue(torch.equal(result, expected))

    def test_without_attention_mask_no_pad_token_id(self):
        """When both attention_mask and pad_token_id are None, all valid."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _normalize_valid_token_mask,
        )

        input_ids = torch.tensor([[1, 2, 3, 0, 0]])
        result = _normalize_valid_token_mask(
            input_ids,  # type: ignore[arg-type]
            None,
            pad_token_id=None,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([[True, True, True, True, True]])
        self.assertTrue(torch.equal(result, expected))

    def test_shape_mismatch_raises(self):
        """attention_mask with wrong shape should raise ValueError."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _normalize_valid_token_mask,
        )

        input_ids = torch.tensor([[1, 2, 3]])
        attention_mask = torch.tensor([[1, 0]])
        with self.assertRaisesRegex(ValueError, "attention_mask shape"):
            _normalize_valid_token_mask(
                input_ids,  # type: ignore[arg-type]
                attention_mask,
                pad_token_id=0,
                device=torch.device("cpu"),
            )

    def test_batched_input(self):
        """Should handle batched (2D) input correctly."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _normalize_valid_token_mask,
        )

        input_ids = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 6]])
        attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
        result = _normalize_valid_token_mask(
            input_ids,  # type: ignore[arg-type]
            attention_mask,
            pad_token_id=0,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([[True, True, False, False], [True, True, True, True]])
        self.assertTrue(torch.equal(result, expected))


@unittest.skipUnless(
    HAS_TRANSFORMERS, "transformers is required for static runtime helpers"
)
class TestValidatePaddingLayout(unittest.TestCase):
    """Tests for _validate_padding_layout."""

    def test_right_padding_valid(self):
        """Right-padded layout (valid then pad) should pass."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _validate_padding_layout,
        )

        input_ids = torch.tensor([[1, 2, 3, 0, 0]])
        valid_token_mask = torch.tensor([[True, True, True, False, False]])
        # Should not raise
        _validate_padding_layout(input_ids, valid_token_mask, padding_side="right")  # type: ignore[arg-type]

    def test_right_padding_no_padding(self):
        """Fully valid sequence (no padding) should pass for right padding."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _validate_padding_layout,
        )

        input_ids = torch.tensor([[1, 2, 3]])
        valid_token_mask = torch.tensor([[True, True, True]])
        _validate_padding_layout(input_ids, valid_token_mask, padding_side="right")  # type: ignore[arg-type]

    def test_right_padding_invalid(self):
        """Non-contiguous valid tokens should raise for right padding."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _validate_padding_layout,
        )

        input_ids = torch.tensor([[1, 0, 3, 0, 0]])
        valid_token_mask = torch.tensor([[True, False, True, False, False]])
        with self.assertRaisesRegex(ValueError, "Right padding expected"):
            _validate_padding_layout(input_ids, valid_token_mask, padding_side="right")  # type: ignore[arg-type]

    def test_unsupported_padding_side_raises(self):
        """Unsupported padding_side should raise ValueError."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _validate_padding_layout,
        )

        input_ids = torch.tensor([[1, 2, 3, 0, 0]])
        valid_token_mask = torch.tensor([[True, True, True, False, False]])
        with self.assertRaisesRegex(ValueError, "Unsupported padding_side"):
            _validate_padding_layout(input_ids, valid_token_mask, padding_side="left")  # type: ignore[arg-type]

    def test_batched_right_padding_valid(self):
        """Batched right-padded layout should pass."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _validate_padding_layout,
        )

        input_ids = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]])
        valid_token_mask = torch.tensor(
            [[True, True, False, False], [True, True, True, False]]
        )
        _validate_padding_layout(input_ids, valid_token_mask, padding_side="right")  # type: ignore[arg-type]

    def test_batched_right_padding_invalid(self):
        """Batched layout with one bad row should raise."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            _validate_padding_layout,
        )

        input_ids = torch.tensor([[1, 2, 0, 0], [3, 0, 5, 0]])
        valid_token_mask = torch.tensor(
            [[True, True, False, False], [True, False, True, False]]
        )
        with self.assertRaisesRegex(ValueError, "Right padding expected"):
            _validate_padding_layout(input_ids, valid_token_mask, padding_side="right")  # type: ignore[arg-type]


@unittest.skipUnless(
    HAS_TRANSFORMERS, "transformers is required for static runtime helpers"
)
class TestBuildStaticInputs(unittest.TestCase):
    """Tests for the fixed sequence-length processor contract."""

    def test_uses_layout_max_seq_and_rejects_override(self):
        """The processor batch should always use ``layout.max_seq``."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        class FakeProcessor:
            """Return one small image-text processor batch."""

            def __call__(self, **kwargs):
                del kwargs
                return {
                    "input_ids": torch.tensor([[7, 99, 99, 8]], dtype=torch.long),
                    "attention_mask": torch.ones(1, 4, dtype=torch.long),
                    "pixel_values": torch.zeros(1, 8, 12),
                    "image_position_ids": torch.tensor(
                        [[[0, 0], [1, 0]] + [[-1, -1]] * 6], dtype=torch.long
                    ),
                }

        from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
            Gemma4StaticVisionProfile,
        )

        runtime = object.__new__(StaticGemma4Runtime)
        runtime.rope_convention = "pre_negated_sin"
        runtime.processor = FakeProcessor()  # type: ignore[assignment]
        setattr(runtime, "text_config", SimpleNamespace(pad_token_id=0))
        runtime.device = torch.device("cpu")
        runtime.layout = SimpleNamespace(max_seq=8)  # type: ignore[assignment]
        runtime.config = SimpleNamespace(image_token_id=99)  # type: ignore[assignment]
        runtime.vision_profile = Gemma4StaticVisionProfile(
            name="tiny",
            visual_start_idx=1,
            num_visual_tokens=2,
            max_soft_tokens=8,
            patch_grid_height=1,
            patch_grid_width=2,
            patch_size=2,
            pooling_kernel_size=1,
        )

        batch = runtime.build_static_inputs("prompt", image=None)

        self.assertEqual(tuple(batch["pixel_values"].shape), (1, 2, 12))
        self.assertEqual(tuple(batch["image_position_ids"].shape), (1, 2, 2))
        self.assertEqual(tuple(batch["_raw_inputs"]["pixel_values"].shape), (1, 8, 12))
        self.assertEqual(tuple(batch["llm_input_ids"].shape), (1, 8))
        self.assertEqual(tuple(batch["attention_mask"].shape), (1, 8))
        torch.testing.assert_close(
            batch["llm_input_ids"][0, :4],
            torch.tensor([7, 0, 0, 8], dtype=torch.long),
        )
        self.assertTrue(torch.all(batch["llm_input_ids"][0, 4:] == 0))

        with self.assertRaises(TypeError):
            runtime.build_static_inputs(  # type: ignore[call-arg] # pylint: disable=unexpected-keyword-arg
                "prompt",
                image=None,
                max_seq=4,
            )


class TestAllocateEmptyCache(unittest.TestCase):
    """Tests for StaticGemma4Runtime._allocate_empty_cache.

    Verifies that per-layer-type head_dim and num_kv_heads are correctly
    selected when allocating KV caches.  Gemma4 uses different head dimensions
    for sliding vs. full-attention layers.
    """

    def test_per_layer_type_head_dim(self):
        """Sliding layers use head_dim; full-attention layers use global_head_dim."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        # Build a minimal mock runtime with just the attributes
        # _allocate_empty_cache accesses.
        text_config = SimpleNamespace(
            num_hidden_layers=4,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            head_dim=256,
            global_head_dim=512,
            num_key_value_heads=4,
            attention_k_eq_v=False,  # E2B default
        )
        layout = SimpleNamespace(max_seq=64)
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
        )

        # Call the unbound method with our mock
        caches = StaticGemma4Runtime._allocate_empty_cache(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        self.assertEqual(len(caches), 4)

        for layer_idx, cache in enumerate(caches):
            layer_type = text_config.layer_types[layer_idx]
            is_sliding = layer_type == "sliding_attention"

            if not is_sliding and text_config.global_head_dim:
                expected_head_dim = int(text_config.global_head_dim)
            else:
                expected_head_dim = int(text_config.head_dim)

            expected_num_kv_heads = int(text_config.num_key_value_heads)

            expected_shape = (
                1,
                expected_num_kv_heads,
                layout.max_seq - 1,
                expected_head_dim,
            )
            self.assertEqual(
                tuple(cache.past_k.shape),
                expected_shape,
                f"Layer {layer_idx} (type={layer_type}): "
                f"expected past_k shape {expected_shape}, "
                f"got {tuple(cache.past_k.shape)}",
            )
            self.assertEqual(tuple(cache.past_v.shape), expected_shape)

    def test_dense_variant_cache_topologies(self):
        """E2B/E4B caches retain every layer's head width and KV head count."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        for num_layers, period, kv_heads in ((35, 5, 1), (42, 6, 2)):
            with self.subTest(num_layers=num_layers):
                layer_types = [
                    "full_attention" if (i + 1) % period == 0 else "sliding_attention"
                    for i in range(num_layers)
                ]
                runtime: Any = SimpleNamespace(
                    text_config=SimpleNamespace(
                        num_hidden_layers=num_layers,
                        layer_types=layer_types,
                        head_dim=256,
                        global_head_dim=512,
                        num_key_value_heads=kv_heads,
                        num_global_key_value_heads=None,
                        attention_k_eq_v=False,
                    ),
                    layout=SimpleNamespace(max_seq=4),
                    device=torch.device("cpu"),
                )
                caches = StaticGemma4Runtime._allocate_empty_cache(
                    runtime, batch_size=1, dtype=torch.float32
                )
                self.assertEqual(len(caches), num_layers)
                for kind, cache in zip(layer_types, caches):
                    width = 512 if kind == "full_attention" else 256
                    self.assertEqual(cache.past_k.shape, (1, kv_heads, 3, width))
                    self.assertEqual(cache.past_v.shape, cache.past_k.shape)
                    self.assertEqual(torch.count_nonzero(cache.past_k).item(), 0)
                    self.assertNotEqual(
                        cache.past_k.data_ptr(), cache.past_v.data_ptr()
                    )

    def test_e4b_hf_cache_and_rope_geometry(self):
        """Real HF per-layer config supplies separate full/sliding cache and RoPE."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        try:
            from transformers import Gemma4TextConfig
            from transformers.models.gemma4.modeling_gemma4 import (
                Gemma4TextRotaryEmbedding,
            )
        except ImportError:
            self.skipTest("transformers Gemma4 config and rotary modules are required")

        config = Gemma4TextConfig.from_dict(
            {
                "hidden_size": 16,
                "intermediate_size": 32,
                "vocab_size": 8,
                "num_hidden_layers": 42,
                "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 7,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "num_kv_shared_layers": 18,
                "hidden_size_per_layer_input": 0,
                "attention_k_eq_v": False,
                "use_double_wide_mlp": False,
            }
        )
        rotary = Gemma4TextRotaryEmbedding(config)
        model = torch.nn.Module()
        model.register_parameter("probe", torch.nn.Parameter(torch.zeros(1)))
        language_model = torch.nn.Module()
        language_model.add_module("rotary_emb", rotary)
        backbone = torch.nn.Module()
        backbone.add_module("language_model", language_model)
        model.add_module("model", backbone)
        runtime: Any = SimpleNamespace(
            model=model,
            text_config=config,
            layout=SimpleNamespace(max_seq=4),
            device=torch.device("cpu"),
            rope_convention="hf",
            past_len=2,
        )
        caches = StaticGemma4Runtime._allocate_empty_cache(
            runtime, batch_size=1, dtype=torch.float32
        )
        self.assertEqual(len(caches), 42)
        for idx, cache in enumerate(caches):
            width = 512 if (idx + 1) % 6 == 0 else 256
            self.assertEqual(cache.past_k.shape, (1, 2, 3, width))
        _, prefill_rope = StaticGemma4Runtime.build_prefill_masks_and_rope(
            runtime, torch.ones(1, 4, dtype=torch.long), torch.ones(1, 4)
        )
        _, decode_rope = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime, batch_size=1, dtype=torch.float32
        )
        for kind, width in (("sliding_attention", 256), ("full_attention", 512)):
            for table in prefill_rope[kind]:
                self.assertEqual(table.shape, (1, 4, width))
            for prefill, decode in zip(prefill_rope[kind], decode_rope[kind]):
                self.assertEqual(decode.shape, (1, 1, width))
                torch.testing.assert_close(decode, prefill[:, 2:3], atol=0, rtol=0)

    def test_all_sliding_layers(self):
        """When all layers are sliding, all caches use head_dim."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        text_config = SimpleNamespace(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "sliding_attention"],
            head_dim=256,
            global_head_dim=512,
            num_key_value_heads=4,
            attention_k_eq_v=False,
        )
        layout = SimpleNamespace(max_seq=32)
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
        )

        caches = StaticGemma4Runtime._allocate_empty_cache(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        for cache in caches:
            self.assertEqual(cache.past_k.shape[-1], 256)
            self.assertEqual(cache.past_v.shape[-1], 256)

    def test_all_full_attention_layers(self):
        """When all layers are full_attention, all caches use global_head_dim."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        text_config = SimpleNamespace(
            num_hidden_layers=2,
            layer_types=["full_attention", "full_attention"],
            head_dim=256,
            global_head_dim=512,
            num_key_value_heads=4,
            attention_k_eq_v=False,
        )
        layout = SimpleNamespace(max_seq=32)
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
        )

        caches = StaticGemma4Runtime._allocate_empty_cache(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        for cache in caches:
            self.assertEqual(cache.past_k.shape[-1], 512)
            self.assertEqual(cache.past_v.shape[-1], 512)

    def test_no_global_head_dim_falls_back(self):
        """When global_head_dim is None, all layers use head_dim."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        text_config = SimpleNamespace(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            head_dim=256,
            global_head_dim=None,
            num_key_value_heads=4,
            attention_k_eq_v=False,
        )
        layout = SimpleNamespace(max_seq=32)
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
        )

        caches = StaticGemma4Runtime._allocate_empty_cache(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        for cache in caches:
            self.assertEqual(cache.past_k.shape[-1], 256)
            self.assertEqual(cache.past_v.shape[-1], 256)


@unittest.skipUnless(
    HAS_TRANSFORMERS, "transformers is required for static runtime helpers"
)
class TestAttentionMaskFillValue(unittest.TestCase):
    """Tests for the runtime/export additive-mask value contract."""

    def test_prefill_and_decode_use_configured_fill_value(self):
        """Both text paths should use the configured PTQ mask fill value."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        def mock_rotary_emb(x, position_ids, layer_type):
            del position_ids, layer_type
            shape = (x.size(0), x.size(1), 2)
            return (
                torch.ones(shape, device=x.device, dtype=x.dtype),
                torch.zeros(shape, device=x.device, dtype=x.dtype),
            )

        class FakeModel(torch.nn.Module):
            """Expose a parameter dtype and the Gemma4 rotary hierarchy."""

            def __init__(self):
                super().__init__()
                self.probe = torch.nn.Parameter(torch.zeros(1))
                self.model = SimpleNamespace(
                    language_model=SimpleNamespace(rotary_emb=mock_rotary_emb)
                )

        max_seq = 8
        fill_value = -37.5
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=SimpleNamespace(
                layer_types=["full_attention", "sliding_attention"],
                sliding_window=2,
            ),
            layout=SimpleNamespace(max_seq=max_seq),
            device=torch.device("cpu"),
            past_len=3,
            model=FakeModel(),
            attention_mask_fill_value=fill_value,
        )

        input_ids = torch.ones(1, max_seq, dtype=torch.long)
        valid = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long)
        prefill_masks, _ = StaticGemma4Runtime.build_prefill_masks_and_rope(
            runtime,  # type: ignore[arg-type]
            input_ids,
            valid,
        )
        self.assertEqual(
            prefill_masks["full_attention"][0, 0, 0, 3].item(),
            fill_value,
        )
        self.assertEqual(
            prefill_masks["sliding_attention"][0, 0, 2, 0].item(),
            fill_value,
        )

        decode_masks, _ = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime,  # type: ignore[arg-type]
            batch_size=1,
            dtype=torch.float32,
        )
        self.assertEqual(
            decode_masks["full_attention"][0, 0, 3].item(),
            fill_value,
        )
        self.assertEqual(
            decode_masks["sliding_attention"][0, 0, 0].item(),
            0.0,
        )
        self.assertEqual(
            decode_masks["full_attention"][0, 0, max_seq - 1].item(),
            0.0,
        )


class TestBuildDecodeMasksAndRope(unittest.TestCase):
    """Tests for StaticGemma4Runtime.build_decode_masks_and_rope.

    Verifies that decode masks have correct shapes, values, and sliding
    window boundaries at various decode positions.
    """

    def test_full_attention_mask_shape(self):
        """Full attention mask should have shape (batch_size, 1, max_seq)."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        text_config = SimpleNamespace(
            layer_types=["full_attention"],
            sliding_window=1024,
        )
        layout = SimpleNamespace(max_seq=64)

        def mock_rotary_emb(x, pos_ids, layer_type):
            return torch.ones(1, 1, 256), torch.zeros(1, 1, 256)

        model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(rotary_emb=mock_rotary_emb)
            ),
        )
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
            past_len=10,
            model=model,
        )

        masks, rope = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime, batch_size=2, dtype=torch.float32  # type: ignore[arg-type]
        )

        self.assertIn("full_attention", masks)
        self.assertEqual(masks["full_attention"].shape, (2, 1, 64))

    def test_full_attention_mask_values(self):
        """Full attention should allow valid past slots and the fixed current slot."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        past_len = 10
        max_seq = 64
        text_config = SimpleNamespace(
            layer_types=["full_attention"],
            sliding_window=1024,
        )
        layout = SimpleNamespace(max_seq=max_seq)

        def mock_rotary_emb(x, pos_ids, layer_type):
            return torch.ones(1, 1, 256), torch.zeros(1, 1, 256)

        model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(rotary_emb=mock_rotary_emb)
            ),
        )
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
            past_len=past_len,
            model=model,
        )

        masks, _ = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        mask = masks["full_attention"][0, 0, :]  # (max_seq,)
        mask_value = -120.0

        # Valid past-cache slots are allowed.
        self.assertTrue(torch.all(mask[:past_len] == 0.0))
        # Unused persistent-cache slots remain masked.
        self.assertTrue(torch.all(mask[past_len : max_seq - 1] == mask_value))
        # The current token is always appended at the final physical slot.
        self.assertEqual(mask[max_seq - 1].item(), 0.0)

    def test_sliding_window_mask_boundary_early_decode(self):
        """Early sliding decode should allow all valid past slots plus current."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        past_len = 5
        sliding_window = 1024
        max_seq = 64
        text_config = SimpleNamespace(
            layer_types=["sliding_attention"],
            sliding_window=sliding_window,
        )
        layout = SimpleNamespace(max_seq=max_seq)

        def mock_rotary_emb(x, pos_ids, layer_type):
            return torch.ones(1, 1, 256), torch.zeros(1, 1, 256)

        model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(rotary_emb=mock_rotary_emb)
            ),
        )
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
            past_len=past_len,
            model=model,
        )

        masks, _ = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        mask = masks["sliding_attention"][0, 0, :]  # (max_seq,)
        mask_value = -120.0

        # When past_len < sliding_window, every valid past slot is allowed.
        self.assertTrue(torch.all(mask[:past_len] == 0.0))
        self.assertTrue(torch.all(mask[past_len : max_seq - 1] == mask_value))
        self.assertEqual(mask[max_seq - 1].item(), 0.0)

    def test_sliding_window_mask_boundary_late_decode(self):
        """Late sliding decode should keep W-1 past slots plus current."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        past_len = 100
        sliding_window = 32
        max_seq = 128
        text_config = SimpleNamespace(
            layer_types=["sliding_attention"],
            sliding_window=sliding_window,
        )
        layout = SimpleNamespace(max_seq=max_seq)

        def mock_rotary_emb(x, pos_ids, layer_type):
            return torch.ones(1, 1, 256), torch.zeros(1, 1, 256)

        model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(rotary_emb=mock_rotary_emb)
            ),
        )
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
            past_len=past_len,
            model=model,
        )

        masks, _ = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        mask = masks["sliding_attention"][0, 0, :]  # (max_seq,)
        mask_value = -120.0

        # Retained W-1 past tokens occupy the beginning of the compact
        # buffer, followed immediately by current when the window is full.
        self.assertEqual(mask.shape, (sliding_window,))
        self.assertTrue(torch.all(mask == 0.0))

    def test_sliding_window_mask_first_step(self):
        """At past_len=0 only the fixed current-token slot should be allowed."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        past_len = 0
        sliding_window = 32
        max_seq = 64
        text_config = SimpleNamespace(
            layer_types=["sliding_attention"],
            sliding_window=sliding_window,
        )
        layout = SimpleNamespace(max_seq=max_seq)

        def mock_rotary_emb(x, pos_ids, layer_type):
            return torch.ones(1, 1, 256), torch.zeros(1, 1, 256)

        model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(rotary_emb=mock_rotary_emb)
            ),
        )
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
            past_len=past_len,
            model=model,
        )

        masks, _ = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        mask = masks["sliding_attention"][0, 0, :]  # (max_seq,)
        mask_value = -120.0

        # At past_len=0, only the final current-token slot is allowed.
        self.assertEqual(mask.shape, (sliding_window,))
        self.assertTrue(torch.all(mask[:-1] == mask_value))
        self.assertEqual(mask[-1].item(), 0.0)

    def test_rope_computed_at_past_len(self):
        """RoPE should be computed at position past_len."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        past_len = 42
        max_seq = 64
        text_config = SimpleNamespace(
            layer_types=["full_attention"],
            sliding_window=1024,
        )
        layout = SimpleNamespace(max_seq=max_seq)

        # Track the position_ids passed to rotary_emb
        captured_pos_ids = []

        def mock_rotary_emb(x, pos_ids, layer_type):
            captured_pos_ids.append(pos_ids.clone())
            return torch.ones(1, 1, 256), torch.zeros(1, 1, 256)

        model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(rotary_emb=mock_rotary_emb)
            ),
        )
        runtime = SimpleNamespace(
            rope_convention="pre_negated_sin",
            text_config=text_config,
            layout=layout,
            device=torch.device("cpu"),
            past_len=past_len,
            model=model,
        )

        _, _ = StaticGemma4Runtime.build_decode_masks_and_rope(
            runtime, batch_size=1, dtype=torch.float32  # type: ignore[arg-type]
        )

        self.assertEqual(len(captured_pos_ids), 1)
        pos_ids = captured_pos_ids[0]
        self.assertEqual(pos_ids.shape, (1, 1))
        self.assertEqual(pos_ids[0, 0].item(), past_len)


@unittest.skipUnless(
    HAS_TRANSFORMERS, "transformers is required for static runtime helpers"
)
class TestVerifyVisionPrefill(unittest.TestCase):
    """Tests for the pixel-values-only vision-prefill verification ABI."""

    def test_uses_pixel_values_only_for_eager_and_export_paths(self):
        """The verification helper should never pass runtime position IDs."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            verify_step_vision_prefill,
        )

        class FakeVisionPrefill(torch.nn.Module):
            """Flatten the fixed batch dimension from synthetic visual tokens."""

            def forward(self, pixel_values):
                return pixel_values.squeeze(0)

        class FakeReferenceModel:
            """Return the same output through the HF-style reference API."""

            dtype = torch.float32

            def get_image_features(
                self,
                *,
                pixel_values,
                image_position_ids,
                return_dict,
            ):
                del image_position_ids, return_dict
                self.pixel_shape = tuple(pixel_values.shape)
                return SimpleNamespace(pooler_output=pixel_values[:, :4].squeeze(0))

        class FakeWrappedModel:
            """Return the same output through the wrapped eager reference API."""

            def get_image_features(self, *, pixel_values, image_position_ids):
                del image_position_ids
                return pixel_values.squeeze(0)

        from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
            Gemma4StaticVisionProfile,
        )

        profile = Gemma4StaticVisionProfile(
            name="tiny",
            visual_start_idx=0,
            num_visual_tokens=4,
            max_soft_tokens=6,
            patch_grid_height=2,
            patch_grid_width=2,
            patch_size=1,
            pooling_kernel_size=1,
        )
        vision_prefill = FakeVisionPrefill()
        runtime = SimpleNamespace(
            vision_profile=profile,
            rope_convention="pre_negated_sin",
            device=torch.device("cpu"),
            model=FakeReferenceModel(),
            qmodel=SimpleNamespace(
                wrapped=SimpleNamespace(
                    model=SimpleNamespace(wrapped=FakeWrappedModel())
                )
            ),
            _get_or_create_vision_prefill=lambda image_position_ids: vision_prefill,
        )
        raw_pixels = torch.arange(18, dtype=torch.float32).reshape(1, 6, 3)
        batch = {
            "_raw_inputs": {
                "pixel_values": raw_pixels,
                "image_position_ids": profile.build_image_position_ids(),
            },
            "pixel_values": torch.arange(12, dtype=torch.float32).reshape(1, 4, 3),
            "image_position_ids": profile.build_image_position_ids(compact=True),
        }

        with contextlib.redirect_stdout(io.StringIO()):
            visual_embeds = verify_step_vision_prefill(runtime, batch)  # type: ignore[arg-type]

        self.assertEqual(runtime.model.pixel_shape, (1, 6, 3))
        self.assertEqual(tuple(visual_embeds.shape), (4, 3))
        torch.testing.assert_close(
            visual_embeds,
            raw_pixels[:, :4].squeeze(0),
        )
        compact_only = {
            key: value for key, value in batch.items() if key != "_raw_inputs"
        }
        with self.assertRaisesRegex(ValueError, "original padded processor output"):
            verify_step_vision_prefill(runtime, compact_only)  # type: ignore[arg-type]


class _CountingPLEStage:
    """Record inputs and outputs of a PLE stage with deterministic values."""

    def __init__(self, output_fn):
        self.output_fn = output_fn
        self.calls: list[tuple] = []
        self.outputs: list[torch.Tensor] = []

    def __call__(self, *args):
        self.calls.append(tuple(arg.detach().clone() for arg in args))
        output = self.output_fn(*args)
        self.outputs.append(output)
        return output


class _FakeRuntimeModel(torch.nn.Module):
    """Expose a parameter dtype and the Gemma4 rotary hierarchy."""

    def __init__(self, rotary_emb):
        super().__init__()
        self.probe = torch.nn.Parameter(torch.zeros(1))
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(rotary_emb=rotary_emb)
        )

    @property
    def dtype(self):
        return self.probe.dtype


class _SliceRecordingLayer:
    """Record the ``per_layer_input`` slice received by one decoder layer."""

    def __init__(self):
        self.per_layer_inputs: list[torch.Tensor] = []
        self.hidden_inputs: list[torch.Tensor] = []
        attention = SimpleNamespace(
            is_kv_shared_layer=False, store_full_length_kv=False
        )
        self.wrapped = SimpleNamespace(self_attn=SimpleNamespace(wrapped=attention))

    def __call__(self, *, hidden_states, per_layer_input=None, **kwargs):
        del kwargs
        self.hidden_inputs.append(hidden_states)
        self.per_layer_inputs.append(per_layer_input)
        return hidden_states


def _make_packed_ple(inputs_embeds, per_layer_token_inputs):
    """Return a packed PLE tensor whose layer slices are distinguishable."""
    del inputs_embeds
    layer_ids = torch.arange(
        per_layer_token_inputs.size(2), dtype=per_layer_token_inputs.dtype
    )
    return per_layer_token_inputs + 100.0 * layer_ids.view(1, 1, -1, 1)


def _make_ple_runtime(*, max_seq: int, num_layers: int, ple_dim: int):
    """Build a runtime skeleton with counting PLE stages and recording layers."""
    from tico.quantization.recipes.debug.static_gemma4_runtime import (
        StaticGemma4Runtime,
    )

    hidden_size = 4

    def rotary_emb(x, position_ids, layer_type):
        del position_ids, layer_type
        shape = (x.size(0), x.size(1), 2)
        return (
            torch.ones(shape, device=x.device, dtype=x.dtype),
            torch.zeros(shape, device=x.device, dtype=x.dtype),
        )

    def ple_lookup(input_ids):
        seq_len = input_ids.size(1)
        return (
            torch.arange(seq_len * num_layers * ple_dim, dtype=torch.float32)
            .view(1, seq_len, num_layers, ple_dim)
            .clone()
        )

    runtime = object.__new__(StaticGemma4Runtime)
    # The vision frontend is replaced by the counting tests below.
    runtime.vision_profile = SimpleNamespace(  # type: ignore[assignment]
        compact_inputs=lambda pixels, positions: (pixels, positions)
    )
    runtime.rope_convention = "pre_negated_sin"
    runtime.device = torch.device("cpu")
    runtime.layout = SimpleNamespace(max_seq=max_seq)  # type: ignore[assignment]
    setattr(
        runtime,
        "text_config",
        SimpleNamespace(
            layer_types=["full_attention"] * num_layers,
            sliding_window=4,
            final_logit_softcapping=None,
            num_hidden_layers=num_layers,
        ),
    )
    setattr(runtime, "text_model", SimpleNamespace(hidden_size_per_layer_input=ple_dim))
    runtime.model = _FakeRuntimeModel(rotary_emb)  # type: ignore[assignment]
    runtime.attention_mask_fill_value = -120.0
    runtime.token_embedding = lambda ids: torch.full(  # type: ignore[assignment]
        (ids.size(0), ids.size(1), hidden_size), 0.5, dtype=torch.float32
    )
    runtime.lm_head = lambda hidden: torch.zeros(  # type: ignore[assignment]
        hidden.size(0), hidden.size(1), 5
    )
    runtime.ple_embedding = _CountingPLEStage(ple_lookup)  # type: ignore[assignment]
    runtime.ple_projection = _CountingPLEStage(_make_packed_ple)  # type: ignore[assignment]
    runtime.prefill_layers = [_SliceRecordingLayer() for _ in range(num_layers)]  # type: ignore[assignment]
    runtime.decode_layers = [_SliceRecordingLayer() for _ in range(num_layers)]  # type: ignore[assignment]
    setattr(runtime.text_model, "layers", runtime.prefill_layers)
    runtime.shared_kv_suffix_start = num_layers
    runtime.shared_kv_producers = {}
    runtime.last_token_only_prefill = False
    runtime.layer_caches = []
    runtime.past_len = 0
    return runtime


def _assert_layer_slices(testcase, layers, packed):
    """Assert each layer got a non-copied view of its own packed slice."""
    for layer_idx, layer in enumerate(layers):
        testcase.assertEqual(len(layer.per_layer_inputs), 1)
        received = layer.per_layer_inputs[0]
        testcase.assertIsNotNone(received)
        testcase.assertTrue(torch.equal(received, packed[:, :, layer_idx, :]))
        # Slicing must not materialize a copy of the packed projection output.
        testcase.assertEqual(
            received.untyped_storage().data_ptr(),
            packed.untyped_storage().data_ptr(),
        )


class TestStaticRuntimePLEStages(unittest.TestCase):
    """The runtime must route PLE through explicit lookup/projection stages."""

    def test_build_per_layer_inputs_matches_text_model_reference(self):
        """Runtime helper output equals the authoritative text-model methods."""
        try:
            from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
            from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
        except Exception:  # pragma: no cover - environment dependent
            self.skipTest("transformers Gemma4 modules are not installed")

        from tico.quantization.config.ptq import PTQConfig
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )
        from tico.quantization.wrapq.wrappers.gemma4.export_adapters import (
            Gemma4PLEEmbeddingExportAdapter,
            Gemma4PLEProjectionExportAdapter,
        )
        from tico.quantization.wrapq.wrappers.gemma4.quant_text_model import (
            QuantGemma4TextModel,
        )

        torch.manual_seed(7)
        config_kwargs: dict[str, Any] = dict(
            vocab_size=64,
            vocab_size_per_layer_input=48,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            head_dim=4,
            global_head_dim=4,
            max_position_embeddings=32,
            sliding_window=8,
            layer_types=["full_attention", "full_attention"],
            rope_parameters={
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                }
            },
            hidden_size_per_layer_input=8,
            attention_k_eq_v=False,
            num_kv_shared_layers=0,
            enable_moe_block=False,
            use_cache=False,
        )
        cfg = Gemma4TextConfig(
            **config_kwargs
        )  # pylint: disable=unexpected-keyword-arg
        cfg._attn_implementation = "eager"
        fp_model = Gemma4TextModel(cfg).eval()
        qtext = QuantGemma4TextModel(fp_model, qcfg=PTQConfig()).eval()

        runtime = object.__new__(StaticGemma4Runtime)
        runtime.rope_convention = "pre_negated_sin"
        setattr(runtime, "text_model", qtext)
        runtime.ple_embedding = Gemma4PLEEmbeddingExportAdapter(qtext)
        runtime.ple_projection = Gemma4PLEProjectionExportAdapter(qtext)

        for seq_len in (6, 1):
            ids = torch.randint(0, cfg.vocab_size_per_layer_input, (1, seq_len))
            inputs_embeds = fp_model.embed_tokens(ids)
            with torch.no_grad():
                actual = runtime._build_per_layer_inputs(ids, inputs_embeds)
                expected = qtext.project_per_layer_inputs(
                    inputs_embeds, qtext.get_per_layer_inputs(ids, None)
                )
            self.assertIsNotNone(actual)
            assert actual is not None
            self.assertTrue(torch.equal(actual, expected))

    def test_build_per_layer_inputs_returns_none_when_ple_disabled(self):
        """PLE-disabled models skip both stages without touching them."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            StaticGemma4Runtime,
        )

        runtime = object.__new__(StaticGemma4Runtime)
        runtime.rope_convention = "pre_negated_sin"
        setattr(runtime, "text_model", SimpleNamespace(hidden_size_per_layer_input=0))
        runtime.ple_embedding = None
        runtime.ple_projection = None

        result = runtime._build_per_layer_inputs(
            torch.tensor([[1, 2]]), torch.zeros(1, 2, 4)
        )

        self.assertIsNone(result)

    def test_prefill_runs_each_stage_once_after_fusion_and_slices_per_layer(self):
        """Prefill: one lookup, one projection on fused embeds, correct slices."""
        max_seq, num_layers, ple_dim = 6, 3, 2
        runtime = _make_ple_runtime(
            max_seq=max_seq, num_layers=num_layers, ple_dim=ple_dim
        )
        fused = torch.full((1, max_seq, 4), 7.0)
        runtime._get_or_create_vision_prefill = lambda ids: (  # type: ignore[assignment]
            lambda pixel_values: torch.zeros(2, 4)
        )
        runtime.mm_fusion = lambda text, image: fused  # type: ignore[assignment]
        runtime._allocate_empty_cache = lambda batch, dtype: []  # type: ignore[assignment]

        batch = {
            "llm_input_ids": torch.arange(max_seq).view(1, max_seq),
            "pixel_values": torch.zeros(1, 2, 3),
            "image_position_ids": torch.zeros(1, 2, 2, dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.bool),
            "valid_length": torch.tensor([4]),
        }
        runtime.prefill(batch)

        lookup = runtime.ple_embedding
        projection = runtime.ple_projection
        self.assertEqual(len(lookup.calls), 1)
        self.assertEqual(len(projection.calls), 1)
        self.assertTrue(torch.equal(lookup.calls[0][0], batch["llm_input_ids"]))
        # The projection consumes the multimodal-fused decoder input, not the
        # raw token embeddings, plus the shared lookup output.
        self.assertTrue(torch.equal(projection.calls[0][0], fused))
        expected_lookup = lookup.output_fn(batch["llm_input_ids"])
        self.assertTrue(torch.equal(projection.calls[0][1], expected_lookup))

        packed = projection.outputs[0]
        self.assertTrue(torch.equal(packed, _make_packed_ple(fused, expected_lookup)))
        self.assertEqual(tuple(packed.shape), (1, max_seq, num_layers, ple_dim))
        _assert_layer_slices(self, runtime.prefill_layers, packed)
        self.assertTrue(torch.equal(runtime.prefill_layers[0].hidden_inputs[0], fused))

    def test_decode_runs_each_stage_once_after_embedding_and_slices_per_layer(self):
        """Decode: one lookup, one projection on the token embedding, slices."""
        from tico.quantization.recipes.debug.static_gemma4_runtime import LayerCache

        max_seq, num_layers, ple_dim = 6, 3, 2
        runtime = _make_ple_runtime(
            max_seq=max_seq, num_layers=num_layers, ple_dim=ple_dim
        )
        runtime.layer_caches = [
            LayerCache(
                torch.zeros(1, 1, max_seq - 1, 2), torch.zeros(1, 1, max_seq - 1, 2)
            )
            for _ in range(num_layers)
        ]
        runtime.past_len = 2
        next_token = torch.tensor([[5]], dtype=torch.long)

        runtime.decode_one(next_token)

        lookup = runtime.ple_embedding
        projection = runtime.ple_projection
        self.assertEqual(len(lookup.calls), 1)
        self.assertEqual(len(projection.calls), 1)
        self.assertTrue(torch.equal(lookup.calls[0][0], next_token))
        token_embeds = runtime.token_embedding(next_token)
        self.assertTrue(torch.equal(projection.calls[0][0], token_embeds))
        expected_lookup = lookup.output_fn(next_token)
        self.assertTrue(torch.equal(projection.calls[0][1], expected_lookup))

        packed = projection.outputs[0]
        self.assertTrue(
            torch.equal(packed, _make_packed_ple(token_embeds, expected_lookup))
        )
        self.assertEqual(tuple(packed.shape), (1, 1, num_layers, ple_dim))
        _assert_layer_slices(self, runtime.decode_layers, packed)

        # A second decode step runs each stage exactly once more.
        runtime.decode_one(torch.tensor([[6]], dtype=torch.long))
        self.assertEqual(len(lookup.calls), 2)
        self.assertEqual(len(projection.calls), 2)


class TestDecodeOneFixedCacheContract(unittest.TestCase):
    """Regression tests for the fixed-shape Gemma4 decode cache ABI."""

    def test_decode_keeps_non_shared_and_shared_kv_shapes_fixed(self):
        """Two decode steps should preserve all exported K/V input shapes."""
        from types import SimpleNamespace

        from tico.quantization.recipes.debug.static_gemma4_runtime import (
            LayerCache,
            StaticGemma4Runtime,
        )

        class FakeDecodeLayer:
            """Record decode inputs and optionally produce one-token K/V deltas."""

            def __init__(
                self,
                *,
                is_shared: bool,
                store_full_length_kv: bool,
                delta_values: list[float] | None = None,
            ) -> None:
                self.is_shared = is_shared
                self.delta_values = delta_values or []
                self.call_index = 0
                self.past_shapes: list[tuple[int, ...]] = []
                self.shared_values: list[tuple[torch.Tensor, torch.Tensor]] = []
                self.masks: list[torch.Tensor] = []
                attention = SimpleNamespace(
                    is_kv_shared_layer=is_shared,
                    store_full_length_kv=store_full_length_kv,
                )
                self.wrapped = SimpleNamespace(
                    self_attn=SimpleNamespace(wrapped=attention)
                )

            def __call__(
                self,
                *,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor,
                position_embeddings,
                past_key_value=None,
                per_layer_input=None,
                shared_key_value=None,
            ):
                del position_embeddings, per_layer_input
                self.masks.append(attention_mask.detach().clone())
                if self.is_shared:
                    if past_key_value is not None or shared_key_value is None:
                        raise AssertionError(
                            "Shared layers require only shared_key_value."
                        )
                    self.shared_values.append(
                        tuple(tensor.detach().clone() for tensor in shared_key_value)
                    )
                    return hidden_states

                if past_key_value is None:
                    raise AssertionError("Non-shared layers require past_key_value.")
                self.past_shapes.append(tuple(past_key_value[0].shape))
                value = self.delta_values[self.call_index]
                self.call_index += 1
                new_k = torch.full(
                    (hidden_states.size(0), 1, 1, 2),
                    value,
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                new_v = torch.full_like(new_k, -value)
                return hidden_states, new_k, new_v

        max_seq = 8
        owner = FakeDecodeLayer(
            is_shared=False,
            store_full_length_kv=True,
            delta_values=[9.0, 10.0],
        )
        consumer = FakeDecodeLayer(
            is_shared=True,
            store_full_length_kv=False,
        )

        def rotary_emb(x, position_ids, layer_type):
            del position_ids, layer_type
            shape = (x.size(0), 1, 2)
            return (
                torch.ones(shape, device=x.device, dtype=x.dtype),
                torch.zeros(shape, device=x.device, dtype=x.dtype),
            )

        runtime = object.__new__(StaticGemma4Runtime)
        runtime.rope_convention = "pre_negated_sin"
        runtime.device = torch.device("cpu")
        runtime.layout = SimpleNamespace(max_seq=max_seq)  # type: ignore[assignment]
        setattr(
            runtime,
            "text_config",
            SimpleNamespace(
                layer_types=["full_attention", "full_attention"],
                sliding_window=4,
                final_logit_softcapping=None,
            ),
        )
        setattr(runtime, "text_model", SimpleNamespace(hidden_size_per_layer_input=0))
        runtime.model = SimpleNamespace(  # type: ignore[assignment]
            model=SimpleNamespace(language_model=SimpleNamespace(rotary_emb=rotary_emb))
        )
        runtime.token_embedding = lambda ids: torch.zeros(  # type: ignore[assignment]
            ids.size(0), 1, 4, device=ids.device, dtype=torch.float32
        )
        runtime.lm_head = lambda hidden: torch.zeros(  # type: ignore[assignment]
            hidden.size(0), hidden.size(1), 5, device=hidden.device
        )
        runtime.decode_layers = [owner, consumer]  # type: ignore[assignment]
        runtime.shared_kv_producers = {1: 0}
        runtime.past_len = 3

        initial_k = torch.zeros(1, 1, max_seq - 1, 2)
        initial_v = torch.zeros_like(initial_k)
        for index, value in enumerate((1.0, 2.0, 3.0)):
            initial_k[:, :, index, :] = value
            initial_v[:, :, index, :] = -value
        owner_cache = LayerCache(initial_k.clone(), initial_v.clone())
        consumer_cache = LayerCache(
            torch.zeros_like(initial_k), torch.zeros_like(initial_v)
        )
        runtime.layer_caches = [owner_cache, consumer_cache]

        runtime.decode_one(torch.tensor([[1]], dtype=torch.long))
        runtime.decode_one(torch.tensor([[2]], dtype=torch.long))

        self.assertEqual(
            owner.past_shapes,
            [(1, 1, max_seq - 1, 2), (1, 1, max_seq - 1, 2)],
        )
        self.assertEqual(len(consumer.shared_values), 2)
        self.assertEqual(tuple(consumer.shared_values[0][0].shape), (1, 1, max_seq, 2))
        self.assertEqual(tuple(consumer.shared_values[1][0].shape), (1, 1, max_seq, 2))

        expected_first = (
            torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 9.0])
            .view(1, 1, max_seq, 1)
            .expand(-1, -1, -1, 2)
        )
        expected_second = (
            torch.tensor([1.0, 2.0, 3.0, 9.0, 0.0, 0.0, 0.0, 10.0])
            .view(1, 1, max_seq, 1)
            .expand(-1, -1, -1, 2)
        )
        torch.testing.assert_close(consumer.shared_values[0][0], expected_first)
        torch.testing.assert_close(consumer.shared_values[1][0], expected_second)
        torch.testing.assert_close(consumer.shared_values[0][1], -expected_first)
        torch.testing.assert_close(consumer.shared_values[1][1], -expected_second)

        self.assertTrue(torch.all(owner_cache.past_k[:, :, 3, :] == 9.0))
        self.assertTrue(torch.all(owner_cache.past_k[:, :, 4, :] == 10.0))
        self.assertEqual(runtime.past_len, 5)

        first_allowed = owner.masks[0][0, 0].eq(0.0)
        second_allowed = owner.masks[1][0, 0].eq(0.0)
        self.assertTrue(
            torch.equal(
                first_allowed,
                torch.tensor([True, True, True, False, False, False, False, True]),
            )
        )
        self.assertTrue(
            torch.equal(
                second_allowed,
                torch.tensor([True, True, True, True, False, False, False, True]),
            )
        )


if __name__ == "__main__":
    unittest.main()
