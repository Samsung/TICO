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
        self.model = Gemma4ForConditionalGeneration(_make_gemma4_config()).eval()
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

    @torch.no_grad()
    def test_gptq_captures_every_compact_image_and_frame_in_order(self):
        quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig(show_progress=False))
        quantizer.prepare(self.model)
        self.model(**self.batch)
        self.model(
            input_ids=torch.tensor([[2] + [11] * 6 + [20, 21]]),
            pixel_values_videos=self.pixels.unsqueeze(0),
            video_position_ids=self.positions.unsqueeze(0),
            use_cache=False,
        )
        # Raw processor cache keeps rectangular storage; layer entries never do.
        self.assertEqual(quantizer.cache_kwargs["pixel_values"][0].shape[1], 20)
        self.model.forward = quantizer._orig_model_forward
        args, kwargs, count = quantizer._collect_stage_entry_inputs(
            self.model,
            self.model.model.vision_tower.encoder.layers[0],
            desc="synthetic vision",
            vision_only=True,
        )
        self.assertEqual(count, 4)
        self.assertEqual([value.shape[1] for value in args[0]], [16, 8, 16, 8])
        self.assertEqual(kwargs["attention_mask"], [None] * 4)
        # Stage-wise replay uses the same position-dependent inputs and lengths.
        layer = self.model.model.vision_tower.encoder.layers[0]
        for index in range(count):
            output = layer(
                args[0][index],
                **{name: values[index] for name, values in kwargs.items()},
            )
            self.assertEqual(output.shape[1], args[0][index].shape[1])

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
        quantizer.prepare(self.model)
        self.model(**self.batch)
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
        self.assertEqual(lengths, [16, 8] * (len(lengths) // 2))
        self.assertTrue(masks)
        self.assertTrue(all(mask is None for mask in masks))
        self.assertTrue(self.model.quantizers)
        self.assertEqual(quantizer.num_batches, 0)
        self.assertTrue(torch.isfinite(self.model(**self.batch).logits).all())
