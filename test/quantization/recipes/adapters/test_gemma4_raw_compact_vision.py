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

"""Raw HF vision collection, repeated GPTQ stage calls, and pickle safety."""

import io
import unittest
from contextlib import ExitStack
from copy import deepcopy
from typing import Any
from unittest.mock import patch

import torch

from test.quantization.recipes.optional_dependency_stubs import (
    install_optional_dependency_stubs,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_for_conditional_generation import (
    _make_gemma4_config,
)

install_optional_dependency_stubs()

from tico.quantization import convert, prepare
from tico.quantization.algorithm.gemma4_gptq.quantizer import Gemma4GPTQQuantizer
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.wrapq.wrappers.gemma4.vision_compaction import (
    install_gemma4_compact_vision,
)


class TestGemma4RawCompactVision(unittest.TestCase):
    def setUp(self):
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng)
        torch.manual_seed(1193)
        config = _make_gemma4_config()
        config.vision_config.num_hidden_layers = 2
        self.model = Gemma4ForConditionalGeneration(config).eval()
        with torch.no_grad():
            self.model.model.vision_tower.std_bias.zero_()
            self.model.model.vision_tower.std_scale.fill_(1)
        self.pixels = torch.randn(2, 20, 48)
        self.positions = torch.full((2, 20, 2), -1, dtype=torch.long)
        for index, (height, width) in enumerate(((4, 4), (2, 4))):
            coords = torch.arange(height * width)
            self.positions[index, : height * width] = torch.stack(
                (coords % width, coords // width), -1
            )
        self.batch = {
            "input_ids": torch.tensor([[2] + [10] * 6 + [20, 21]]),
            "pixel_values": self.pixels,
            "image_position_ids": self.positions,
            "use_cache": False,
        }

    def _assert_compact_calls(self, model, callback):
        vision = model.model.vision_tower
        lengths = []
        masks = []

        def before_patch(_module, args):
            lengths.append(args[0].shape[1])

        def before_attention(_module, _args, kwargs):
            masks.append(kwargs.get("attention_mask"))

        with ExitStack() as stack:
            stack.enter_context(
                vision.patch_embedder.register_forward_pre_hook(before_patch)
            )
            stack.enter_context(
                vision.encoder.layers[0].self_attn.register_forward_pre_hook(
                    before_attention, with_kwargs=True
                )
            )
            outputs = callback()
        self.assertEqual(lengths, [16, 8])
        self.assertEqual(masks, [None, None])
        return outputs

    @torch.no_grad()
    def test_multiple_native_geometries_and_video_frames_match_hf(self):
        original = self.model(**self.batch).logits
        native = deepcopy(self.model)
        install_gemma4_compact_vision(self.model)
        actual = self._assert_compact_calls(
            self.model, lambda: self.model(**self.batch)
        ).logits
        torch.testing.assert_close(actual, original, atol=1e-6, rtol=1e-5)
        video = {
            "input_ids": torch.tensor([[2] + [11] * 6 + [20, 21]]),
            "pixel_values_videos": self.pixels.unsqueeze(0),
            "video_position_ids": self.positions.unsqueeze(0),
            "use_cache": False,
        }
        expected = native(**video).logits
        actual = self._assert_compact_calls(
            self.model, lambda: self.model(**video)
        ).logits
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def _request(self, images, frames):
        batch: dict[str, Any] = {"use_cache": False}
        rows: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        if images:
            batch.update(
                pixel_values=self.pixels[:images],
                image_position_ids=self.positions[:images],
            )
            rows.extend(
                (
                    self.pixels[index : index + 1],
                    self.positions[index : index + 1],
                    count,
                )
                for index, count in enumerate((16, 8)[:images])
            )
        if frames:
            values = torch.randn(1, frames, 20, 48)
            positions = torch.full((1, frames, 20, 2), -1, dtype=torch.long)
            for index, (height, width) in enumerate(((2, 2), (2, 4), (4, 4))[:frames]):
                coords = torch.arange(height * width)
                positions[0, index, : height * width] = torch.stack(
                    (coords % width, coords // width), -1
                )
                rows.append((values[:, index], positions[:, index], height * width))
            batch.update(pixel_values_videos=values, video_position_ids=positions)
        image_tokens = sum((16, 8)[:images]) // 4
        video_tokens = sum((4, 8, 16)[:frames]) // 4
        batch["input_ids"] = torch.tensor(
            [[2] + [10] * image_tokens + [11] * video_tokens + [20, 21]]
        )
        return batch, rows

    def _reference_layer_entries(self, rows):
        vision = self.model.model.vision_tower
        entries = []
        for pixels, positions, count in rows:
            positions = positions[:, :count]
            hidden = vision.patch_embedder(
                pixels[:, :count], positions, torch.zeros(1, count, dtype=torch.bool)
            )
            rope = vision.encoder.rotary_emb(hidden, positions)
            entries.append((hidden, positions, rope))
        stages = [entries]
        for layer in vision.encoder.layers:
            entries = [
                (
                    layer(
                        hidden,
                        attention_mask=None,
                        position_ids=positions,
                        position_embeddings=rope,
                    ),
                    positions,
                    rope,
                )
                for hidden, positions, rope in entries
            ]
            stages.append(entries)
        return stages

    def _assert_captured_entries(self, args, kwargs, expected):
        self.assertEqual(len(args[0]) if args else 0, len(expected))
        for index, (hidden, positions, rope) in enumerate(expected):
            torch.testing.assert_close(args[0][index], hidden, atol=0, rtol=0)
            self.assertIsNone(kwargs["attention_mask"][index])
            torch.testing.assert_close(
                kwargs["position_ids"][index], positions, atol=0, rtol=0
            )
            for actual, reference in zip(kwargs["position_embeddings"][index], rope):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)

    @torch.no_grad()
    def test_gptq_captures_every_compact_image_and_frame_in_order(self):
        install_gemma4_compact_vision(self.model)
        vision = self.model.model.vision_tower
        layer = vision.encoder.layers[0]
        language = self.model.model.language_model
        for images, frames in ((1, 0), (2, 0), (0, 3), (1, 3), (2, 3), (0, 0)):
            with self.subTest(images=images, frames=frames):
                batch, rows = self._request(images, frames)
                reference = self._reference_layer_entries(rows)
                quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig(show_progress=False))
                quantizer.prepare(self.model)
                self.model(**batch)
                self.model.forward = quantizer._orig_model_forward
                original = layer.forward
                owned_forward = "forward" in vars(layer)
                original_hooks = dict(language._forward_pre_hooks)
                with patch.object(
                    language, "forward", side_effect=AssertionError("decoder executed")
                ) as decoder:
                    args, kwargs, count = quantizer._collect_stage_entry_inputs(
                        self.model,
                        layer,
                        desc="synthetic vision",
                        vision_only=True,
                    )
                decoder.assert_not_called()
                self.assertEqual(count, images + frames)
                self.assertEqual(layer.forward, original)
                self.assertEqual("forward" in vars(layer), owned_forward)
                self.assertEqual(dict(language._forward_pre_hooks), original_hooks)
                self._assert_captured_entries(args, kwargs, reference[0])
                # Replay both actual layers, updating hidden states while
                # retaining per-image/frame coordinates and RoPE.
                for layer_index, replay_layer in enumerate(vision.encoder.layers):
                    for index in range(count):
                        output = replay_layer(
                            args[0][index],
                            **{name: values[index] for name, values in kwargs.items()},
                        )
                        torch.testing.assert_close(
                            output, reference[layer_index + 1][index][0], atol=0, rtol=0
                        )
                        args[0][index] = output

    @torch.no_grad()
    def test_mixed_capture_updates_the_progressive_vision_cache(self):
        from tico.quantization.algorithm.gemma4_gptq.utils import (
            build_module_name_map,
            resolve_gemma4_components,
        )

        install_gemma4_compact_vision(self.model)
        batch, rows = self._request(2, 3)
        reference = self._reference_layer_entries(rows)
        quantizer = Gemma4GPTQQuantizer(
            Gemma4GPTQConfig(show_progress=False, move_cache_to_cpu=True)
        )
        quantizer.prepare(self.model)
        self.model(**batch)
        self.model.forward = quantizer._orig_model_forward
        assert isinstance(quantizer.config, Gemma4GPTQConfig)
        components = resolve_gemma4_components(self.model, quantizer.config)
        visited: list[int] = []

        def check_stage(**kwargs):
            index = len(visited)
            self.assertIs(
                kwargs["stage_module"], components.vision_encoder_layers[index]
            )
            self.assertEqual(kwargs["num_batches"], 5)
            self._assert_captured_entries(
                kwargs["cached_args"], kwargs["cached_kwargs"], reference[index]
            )
            visited.append(index)

        with (
            patch.object(
                quantizer, "_quantize_stage_from_stage_cache", side_effect=check_stage
            ),
            patch.object(
                components.language_model,
                "forward",
                side_effect=AssertionError("decoder executed"),
            ) as decoder,
        ):
            quantizer._quantize_vision_blocks(
                self.model, components, build_module_name_map(self.model)
            )
        self.assertEqual(visited, [0, 1])
        decoder.assert_not_called()

    @torch.no_grad()
    def test_positional_modalities_keep_raw_cache_arguments_and_capture_all_features(
        self,
    ):
        batch, rows = self._request(2, 3)
        quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig(show_progress=False))
        quantizer.prepare(self.model)
        positional = [
            batch.pop(name)
            for name in ("input_ids", "pixel_values", "pixel_values_videos")
        ]
        with self.assertRaises(TypeError):
            self.model(
                positional[0], input_ids=positional[0], pixel_values=positional[1]
            )
        self.assertEqual(quantizer.num_batches, 0)
        self.assertEqual(quantizer._num_vision_batches, 0)
        self.assertEqual(quantizer.cache_args, [])
        self.assertEqual(quantizer.cache_kwargs, {})
        self.assertEqual(quantizer._vision_cache_args, [])
        self.assertEqual(quantizer._vision_cache_kwargs, {})
        # A valid retry starts at cache index zero after rejected binding.
        self.model(*positional, **batch)
        self.assertEqual(quantizer._num_vision_batches, 1)
        self.assertEqual(len(quantizer.cache_args), 3)
        self.assertEqual(quantizer.num_batches, 1)
        self.assertTrue(all(len(values) == 1 for values in quantizer.cache_args))
        self.assertTrue(
            all(len(values) == 1 for values in quantizer.cache_kwargs.values())
        )
        self.assertNotIn("pixel_values", quantizer.cache_kwargs)
        self.assertNotIn("pixel_values_videos", quantizer.cache_kwargs)
        for original, cached in zip(positional, quantizer.cache_args):
            torch.testing.assert_close(original, cached[0], atol=0, rtol=0)
        self.model.forward = quantizer._orig_model_forward
        reference = self._reference_layer_entries(rows)
        language = self.model.model.language_model
        with patch.object(
            language, "forward", side_effect=AssertionError("decoder executed")
        ) as decoder:
            args, kwargs, count = quantizer._collect_stage_entry_inputs(
                self.model,
                self.model.model.vision_tower.encoder.layers[0],
                desc="positional mixed vision",
                vision_only=True,
            )
        self.assertEqual(count, 5)
        self._assert_captured_entries(args, kwargs, reference[0])
        decoder.assert_not_called()

    @torch.no_grad()
    def test_vision_capture_restores_forward_and_stop_hook_after_unexpected_failure(
        self,
    ):
        batch, _ = self._request(2, 3)
        quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig(show_progress=False))
        quantizer.prepare(self.model)
        self.model(**batch)
        self.model.forward = quantizer._orig_model_forward
        layer = self.model.model.vision_tower.encoder.layers[0]
        language = self.model.model.language_model
        original = layer.forward
        owned_forward = "forward" in vars(layer)
        hooks = dict(language._forward_pre_hooks)
        target_hooks = dict(layer._forward_pre_hooks)
        failure = RuntimeError("synthetic stage capture failure")
        attention_forward = layer.self_attn.forward
        calls = []

        def fail_during_video(*args, **kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            calls.append(hidden.shape[1])
            if len(calls) == 3:
                raise failure
            return attention_forward(*args, **kwargs)

        with patch.object(layer.self_attn, "forward", side_effect=fail_during_video):
            with self.assertRaises(RuntimeError) as caught:
                quantizer._collect_stage_entry_inputs(
                    self.model, layer, desc="failure", vision_only=True
                )
        self.assertIs(caught.exception, failure)
        self.assertEqual(layer.forward, original)
        self.assertEqual("forward" in vars(layer), owned_forward)
        self.assertEqual(dict(language._forward_pre_hooks), hooks)
        self.assertEqual(dict(layer._forward_pre_hooks), target_hooks)
        self.assertEqual(calls, [16, 8, 4])
        self.assertTrue(torch.isfinite(self.model(**batch).logits).all())

    @torch.no_grad()
    def test_capture_and_replay_preserve_non_idempotent_dispatch_hooks(self):
        try:
            from accelerate.hooks import (
                add_hook_to_module,
                ModelHook,
                remove_hook_from_module,
            )
        except ImportError:
            self.skipTest("Accelerate is required for dispatch-hook integration")

        class TransformHook(ModelHook):
            def __init__(self):
                self.pre_calls = self.post_calls = 0

            def pre_forward(self, _module, *args, **kwargs):
                self.pre_calls += 1
                return (args[0] + 0.25, *args[1:]), kwargs

            def post_forward(self, _module, output):
                self.post_calls += 1
                return output * 0.875

        install_gemma4_compact_vision(self.model)
        layer = self.model.model.vision_tower.encoder.layers[0]
        language = self.model.model.language_model
        hook = TransformHook()
        add_hook_to_module(layer, hook)
        self.addCleanup(remove_hook_from_module, layer)

        def transform_input(_module, args):
            return (args[0] * 0.75, *args[1:])

        handle = layer.register_forward_pre_hook(transform_input)
        self.addCleanup(handle.remove)
        batch, rows = self._request(2, 3)
        reference = self._reference_layer_entries(rows)
        hook.pre_calls = hook.post_calls = 0
        quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig(show_progress=False))
        quantizer.prepare(self.model)
        self.model(**batch)
        self.model.forward = quantizer._orig_model_forward
        outer, computation, identity = layer.forward, layer._old_forward, layer._hf_hook
        with (
            patch.object(
                language, "forward", side_effect=AssertionError("decoder executed")
            ) as decoder,
            language.register_forward_pre_hook(
                lambda *_args: self.fail("text pre-hook executed")
            ),
        ):
            previous_hooks = dict(language._forward_pre_hooks)
            args, kwargs, count = quantizer._collect_stage_entry_inputs(
                self.model, layer, desc="hooked vision", vision_only=True
            )
            self.assertEqual(dict(language._forward_pre_hooks), previous_hooks)
        decoder.assert_not_called()
        self.assertEqual(count, 5)
        self.assertEqual((hook.pre_calls, hook.post_calls), (5, 5))
        self._assert_captured_entries(args, kwargs, reference[0])
        for index in range(count):
            output = layer(
                args[0][index],
                **{name: values[index] for name, values in kwargs.items()},
            )
            torch.testing.assert_close(output, reference[1][index][0], atol=0, rtol=0)
        self.assertEqual((hook.pre_calls, hook.post_calls), (10, 10))
        self.assertIs(layer.forward, outer)
        self.assertIs(layer._old_forward, computation)
        self.assertIs(layer._hf_hook, identity)
        target_hooks = dict(layer._forward_pre_hooks)
        text_hooks = dict(language._forward_pre_hooks)
        failure = RuntimeError("hooked video capture failure")
        attention_forward = layer.self_attn.forward
        calls: list[int] = []

        def fail_during_video(*args, **kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            calls.append(hidden.shape[1])
            if len(calls) == 3:
                raise failure
            return attention_forward(*args, **kwargs)

        with patch.object(layer.self_attn, "forward", side_effect=fail_during_video):
            with self.assertRaises(RuntimeError) as caught:
                quantizer._collect_stage_entry_inputs(
                    self.model, layer, desc="hooked capture failure", vision_only=True
                )
        self.assertIs(caught.exception, failure)
        self.assertEqual(calls, [16, 8, 4])
        self.assertIs(layer.forward, outer)
        self.assertIs(layer._old_forward, computation)
        self.assertIs(layer._hf_hook, identity)
        self.assertEqual(dict(layer._forward_pre_hooks), target_hooks)
        self.assertEqual(dict(language._forward_pre_hooks), text_hooks)
        self.assertTrue(torch.isfinite(self.model(**batch).logits).all())

    @torch.no_grad()
    def test_text_entry_capture_preserves_dispatch_and_restores_inner_computation(self):
        try:
            from accelerate.hooks import (
                add_hook_to_module,
                ModelHook,
                remove_hook_from_module,
            )
        except ImportError:
            self.skipTest("Accelerate is required for dispatch-hook integration")
        from tico.quantization.algorithm.gemma4_gptq.utils import (
            build_module_name_map,
            resolve_gemma4_components,
        )

        class InputHook(ModelHook):
            def __init__(self):
                self.pre_calls = 0

            def pre_forward(self, _module, *args, **kwargs):
                self.pre_calls += 1
                if kwargs.get("inputs_embeds") is not None:
                    kwargs["inputs_embeds"] = kwargs["inputs_embeds"] + 0.125
                return args, kwargs

        language = self.model.model.language_model
        root_hook, hook = InputHook(), InputHook()
        add_hook_to_module(self.model, root_hook)
        add_hook_to_module(language, hook)
        self.addCleanup(remove_hook_from_module, self.model)
        self.addCleanup(remove_hook_from_module, language)
        outer, computation, identity = (
            language.forward,
            language._old_forward,
            language._hf_hook,
        )
        top_outer = self.model.forward
        ids = torch.tensor([[2, 20, 21]])
        quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig(show_progress=False))
        quantizer.prepare(self.model)
        self.assertIsNone(self.model(input_ids=ids, use_cache=False))
        self.assertEqual((root_hook.pre_calls, hook.pre_calls), (0, 0))
        torch.testing.assert_close(
            quantizer.cache_kwargs["input_ids"][0], ids, atol=0, rtol=0
        )
        self.model.forward = quantizer._orig_model_forward
        self.assertIs(self.model.forward, top_outer)
        assert isinstance(quantizer.config, Gemma4GPTQConfig)
        components = resolve_gemma4_components(self.model, quantizer.config)
        expected = self.model.model.get_input_embeddings()(ids) + 0.125

        def check_stage(**kwargs):
            torch.testing.assert_close(
                kwargs["cached_kwargs"]["hidden_states"][0], expected, atol=0, rtol=0
            )

        with patch.object(
            quantizer, "_quantize_stage_from_stage_cache", side_effect=check_stage
        ):
            quantizer._quantize_text_layers(
                self.model, components, build_module_name_map(self.model)
            )
        self.assertEqual((root_hook.pre_calls, hook.pre_calls), (1, 1))
        self.assertIs(language.forward, outer)
        self.assertIs(language._old_forward, computation)
        self.assertIs(language._hf_hook, identity)
        failure = RuntimeError("text entry capture failure")
        with patch.object(language.rotary_emb, "forward", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                quantizer._quantize_text_layers(
                    self.model, components, build_module_name_map(self.model)
                )
        self.assertIs(caught.exception, failure)
        self.assertIs(language.forward, outer)
        self.assertIs(language._old_forward, computation)
        self.assertIs(language._hf_hook, identity)

    @torch.no_grad()
    def test_adapter_loaded_quant_module_round_trip_preserves_execution(self):
        adapter = Gemma4Adapter()
        ctx = RecipeContext(
            cfg={"model": {"name_or_path": "synthetic"}, "runtime": {"device": "cpu"}},
            adapter=adapter,
        )
        with (
            patch(
                "tico.quantization.recipes.adapters.gemma4.AutoProcessor.from_pretrained",
                return_value=object(),
            ),
            patch(
                "transformers.AutoModelForImageTextToText.from_pretrained",
                return_value=self.model,
            ),
        ):
            adapter.load_model(ctx)
        before = self._assert_compact_calls(
            ctx.model, lambda: ctx.model(**self.batch)
        ).logits
        serialized = io.BytesIO()
        torch.save(ctx.model, serialized)
        serialized.seek(0)
        loaded = torch.load(serialized, weights_only=False)
        after = self._assert_compact_calls(loaded, lambda: loaded(**self.batch)).logits
        torch.testing.assert_close(before, after, atol=0, rtol=0)
        quantized = prepare(loaded, PTQConfig(model_args={"text": {"max_seq": 32}}))
        quantized(**self.batch)
        convert(quantized)
        serialized = io.BytesIO()
        torch.save(quantized, serialized)
        serialized.seek(0)
        restored = torch.load(serialized, weights_only=False)
        torch.testing.assert_close(
            restored(**self.batch).logits,
            quantized(**self.batch).logits,
            atol=0,
            rtol=0,
        )

    @torch.no_grad()
    def test_full_vision_gptq_conversion_replays_compact_features(self):
        quantizer = Gemma4GPTQQuantizer(
            Gemma4GPTQConfig(
                weight_bits=4,
                quantize_text=False,
                quantize_text_layers=False,
                quantize_lm_head=False,
                show_progress=False,
                verbose=False,
                move_cache_to_cpu=True,
            )
        )
        batch, rows = self._request(2, 3)
        quantizer.prepare(self.model)
        self.model(**batch)
        lengths = []
        masks = []
        with ExitStack() as stack:
            vision = self.model.model.vision_tower
            stack.enter_context(
                vision.patch_embedder.register_forward_pre_hook(
                    lambda _module, args: lengths.append(args[0].shape[1])
                )
            )
            stack.enter_context(
                vision.encoder.layers[0].self_attn.register_forward_pre_hook(
                    lambda _module, _args, kwargs: masks.append(
                        kwargs.get("attention_mask")
                    ),
                    with_kwargs=True,
                )
            )
            quantizer.convert(self.model)
        self.assertTrue(lengths)
        expected = [row[2] for row in rows]
        self.assertEqual(lengths, expected * (len(lengths) // len(expected)))
        self.assertTrue(masks)
        self.assertTrue(all(mask is None for mask in masks))
        self.assertTrue(self.model.quantizers)
        self.assertEqual(quantizer.num_batches, 0)
        self.assertTrue(torch.isfinite(self.model(**batch).logits).all())
