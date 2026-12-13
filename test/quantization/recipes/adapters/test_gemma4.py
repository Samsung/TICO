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

try:
    from quantization.recipes.optional_dependency_stubs import (
        install_optional_dependency_stubs,
    )
except ModuleNotFoundError:
    from optional_dependency_stubs import install_optional_dependency_stubs

install_optional_dependency_stubs()

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import tico.quantization.recipes.adapters.gemma4 as gemma4_mod
import torch
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
    get_gemma4_static_vision_profile,
)

from test.quantization.wrapq.test_calibration import prepared_fixture, RuntimeWrapper


class _TestGemma4Adapter(Gemma4Adapter):
    """Concrete test double of Gemma4Adapter for testing."""

    def export(self, ctx: RecipeContext) -> None:
        pass


class TestGemma4AdapterStaticCalibration(unittest.TestCase):
    """Tests for Gemma4 static image sizing during calibration input build."""

    def test_build_calibration_inputs_forces_static_image_processor_size(self):
        """Static Gemma4 image dimensions should be applied during preprocessing."""
        adapter = _TestGemma4Adapter()
        image_processor = SimpleNamespace(
            do_resize=False,
            size={"height": 224, "width": 224},
            crop_size={"height": 224, "width": 224},
        )
        processor = SimpleNamespace(image_processor=image_processor)
        ctx = RecipeContext(
            cfg={
                "calibration": {
                    "dataset": "vqav2",
                    "split": "testdev",
                    "n_samples": 2,
                    "seq_len": 2048,
                },
                "runtime": {"seed": 123},
                "model_args": {
                    "vision": {
                        "image_height": 896,
                        "image_width": 896,
                        "num_visual_tokens": 256,
                    }
                },
            },
            adapter=adapter,
            processor=processor,
        )
        calls = []

        def fake_build_vlm_calibration_inputs(**kwargs):
            calls.append(kwargs)
            self.assertFalse(image_processor.do_resize)
            self.assertEqual(image_processor.size, {"height": 224, "width": 224})
            self.assertEqual(image_processor.crop_size, {"height": 224, "width": 224})
            from PIL import Image

            resized = kwargs["image_transform"](Image.new("RGB", (300, 200)))
            self.assertEqual(resized.size, (896, 896))
            return [{"input_ids": "sample"}]

        with patch.object(
            gemma4_mod,
            "build_vlm_calibration_inputs",
            fake_build_vlm_calibration_inputs,
        ):
            result = adapter.build_calibration_inputs(ctx)

        self.assertEqual(result, [{"input_ids": "sample"}])
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["processor"], processor)
        self.assertEqual(calls[0]["dataset"], "vqav2")
        self.assertEqual(calls[0]["split"], "testdev")
        self.assertEqual(calls[0]["n_samples"], 2)
        self.assertEqual(calls[0]["max_seq_len"], 2048)
        self.assertEqual(calls[0]["seed"], 123)
        # Unset calibration.text_format resolves to the loader default (raw).
        self.assertIsNone(calls[0]["text_format"])
        self.assertFalse(image_processor.do_resize)
        self.assertEqual(image_processor.size, {"height": 224, "width": 224})
        self.assertEqual(image_processor.crop_size, {"height": 224, "width": 224})

    def test_build_calibration_inputs_without_static_size_keeps_processor(self):
        """Omitting static image dimensions should preserve processor settings."""
        adapter = _TestGemma4Adapter()
        image_processor = SimpleNamespace(
            do_resize=False,
            size={"height": 224, "width": 224},
        )
        processor = SimpleNamespace(image_processor=image_processor)
        ctx = RecipeContext(
            cfg={
                "calibration": {"dataset": "vqav2"},
                "runtime": {},
                "model_args": {"vision": {"num_visual_tokens": 256}},
            },
            adapter=adapter,
            processor=processor,
        )

        captured = {}

        def fake_build_vlm_calibration_inputs(**kwargs):
            captured.update(kwargs)
            return []

        with patch.object(
            gemma4_mod,
            "build_vlm_calibration_inputs",
            fake_build_vlm_calibration_inputs,
        ):
            result = adapter.build_calibration_inputs(ctx)

        self.assertEqual(result, [])
        self.assertIsNone(captured["split"])
        self.assertFalse(image_processor.do_resize)
        self.assertEqual(image_processor.size, {"height": 224, "width": 224})

    def test_static_calibration_image_size_requires_height_and_width(self):
        """Partial static image size configuration should fail clearly."""
        adapter = _TestGemma4Adapter()
        ctx = RecipeContext(
            cfg={
                "model_args": {
                    "vision": {
                        "image_height": 896,
                        "num_visual_tokens": 256,
                    }
                }
            },
            adapter=adapter,
            processor=SimpleNamespace(image_processor=SimpleNamespace()),
        )

        with self.assertRaisesRegex(ValueError, "image_height"):
            adapter.build_calibration_inputs(ctx)

    def test_named_profile_retains_processor_outputs_without_changing_text(self):
        adapter = Gemma4Adapter()
        profile = get_gemma4_static_vision_profile("e2b_66x36_264")
        pixels = torch.zeros(1, profile.num_patches, profile.patch_vector_size)
        # Valid black patches must survive; pixel values never identify padding.
        pixels[:, profile.num_valid_patches :] = 1000
        sample = {
            "pixel_values": pixels,
            "image_position_ids": profile.build_image_position_ids(),
            "input_ids": torch.arange(300).unsqueeze(0),
            "attention_mask": torch.ones(1, 300),
            "num_soft_tokens_per_image": [profile.num_visual_tokens],
        }
        processor = SimpleNamespace(
            image_processor=SimpleNamespace(
                do_resize=False, size={"height": 1, "width": 1}
            )
        )
        ctx = RecipeContext(
            cfg={"model_args": {"vision": {"profile": profile.name}}},
            adapter=adapter,
            processor=processor,
        )

        def build(**kwargs):
            self.assertFalse(processor.image_processor.do_resize)
            self.assertIsNotNone(kwargs["image_transform"])
            return [sample]

        with patch.object(gemma4_mod, "build_vlm_calibration_inputs", build):
            result = adapter.build_calibration_inputs(ctx)[0]
        self.assertEqual(result["pixel_values"].shape[1], profile.num_patches)
        self.assertEqual(result["image_position_ids"].shape[1], profile.num_patches)
        for key in (
            "input_ids",
            "attention_mask",
            "num_soft_tokens_per_image",
            "pixel_values",
            "image_position_ids",
        ):
            self.assertIs(result[key], sample[key])
        self.assertEqual(pixels.shape[1], profile.num_patches)
        self.assertFalse(processor.image_processor.do_resize)
        self.assertEqual(processor.image_processor.size, {"height": 1, "width": 1})

    def test_raw_and_ptq_calibration_observe_only_valid_patches(self):
        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.statistics = RuntimeWrapper()
                self.calls = []
                prepared_fixture(self)

            def forward(self, **inputs):
                self.calls.append(inputs)
                self.statistics(inputs["pixel_values"])

        profile = Gemma4StaticVisionProfile(
            name="tiny",
            visual_start_idx=1,
            num_visual_tokens=6,
            max_soft_tokens=8,
            patch_grid_height=4,
            patch_grid_width=6,
            patch_size=2,
            pooling_kernel_size=2,
        )
        pixels = torch.full((1, profile.num_patches, profile.patch_vector_size), 0.5)
        pixels[:, profile.num_valid_patches :] = 1000
        sample = {
            "pixel_values": pixels,
            "image_position_ids": profile.build_image_position_ids(),
            "input_ids": torch.tensor([[1, 2, 3]]),
        }
        for compact in (False, True):
            for use_runner in (False, True):
                with self.subTest(compact=compact, use_runner=use_runner):
                    adapter = Gemma4Adapter()
                    model = RecordingModel()
                    batch = dict(sample)
                    if compact:
                        batch["pixel_values"], batch["image_position_ids"] = (
                            profile.compact_inputs(pixels, batch["image_position_ids"])
                        )
                    ctx = RecipeContext(
                        cfg={"runtime": {"show_progress": False}},
                        adapter=adapter,
                        model=model,
                        calibration_inputs=[batch],
                        artifacts={"gemma4_static_vision_profile": profile},
                    )
                    if use_runner:
                        adapter.calibrate_prepared_model(ctx, model, {})
                    else:
                        adapter.forward_calibration(ctx, model, [batch], desc="test")
                    self.assertEqual(model.statistics.obs.max_val.item(), 0.5)
                    self.assertEqual(model.statistics.obs.min_val.item(), 0.5)
                    self.assertTrue(model.calls)
                    for call in model.calls:
                        self.assertEqual(
                            call["pixel_values"].shape[1], profile.num_valid_patches
                        )
                        self.assertIs(call["input_ids"], sample["input_ids"])

    def test_generic_padded_and_text_only_inputs_are_preserved(self):
        adapter = Gemma4Adapter()
        ctx = RecipeContext(cfg={}, adapter=adapter)
        sample = {
            "pixel_values": torch.zeros(1, 8, 12),
            "image_position_ids": torch.zeros(1, 8, 2),
        }
        result = adapter._compact_calibration_inputs(ctx, sample)
        self.assertIs(result["pixel_values"], sample["pixel_values"])
        ctx.artifacts["gemma4_static_vision_profile"] = (
            get_gemma4_static_vision_profile("e2b_66x36_264")
        )
        text = {"input_ids": torch.tensor([[1, 2, 3]])}
        self.assertIs(
            adapter._compact_calibration_inputs(ctx, text)["input_ids"],
            text["input_ids"],
        )

    def test_calibration_rejects_geometry_before_executing_model(self):
        adapter = Gemma4Adapter()
        profile = get_gemma4_static_vision_profile("e2b_57x42_266")
        model = torch.nn.Linear(1, 1)
        ctx = RecipeContext(
            cfg={"runtime": {"show_progress": False}},
            adapter=adapter,
            model=model,
            artifacts={"gemma4_static_vision_profile": profile},
        )
        positions = profile.build_image_position_ids()
        positions[:, [0, 1]] = positions[:, [1, 0]]
        batch = {
            "pixel_values": torch.zeros(
                1, profile.num_patches, profile.patch_vector_size
            ),
            "image_position_ids": positions,
        }
        with patch.object(model, "forward") as forward:
            with self.assertRaisesRegex(ValueError, "does not match"):
                adapter.forward_calibration(ctx, model, [batch], desc="invalid")
        forward.assert_not_called()

    def test_actual_wrapper_calibration_validates_host_coordinates_once(self):
        from typing import cast

        from tico.quantization import prepare
        from tico.quantization.config.ptq import PTQConfig
        from tico.quantization.wrapq.wrappers.gemma4.quant_for_conditional_generation import (
            QuantGemma4ForConditionalGeneration,
        )
        from tico.quantization.wrapq.wrappers.gemma4.quant_model import QuantGemma4Model
        from tico.quantization.wrapq.wrappers.gemma4.quant_vision_model import (
            QuantGemma4VisionModel,
        )
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        from test.quantization.wrapq.wrappers.gemma4.test_quant_for_conditional_generation import (
            _make_gemma4_config,
        )

        rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng)
        torch.manual_seed(1134)
        profile = Gemma4StaticVisionProfile(
            name="custom",
            visual_start_idx=1,
            num_visual_tokens=4,
            max_soft_tokens=5,
            patch_grid_height=4,
            patch_grid_width=4,
            patch_size=4,
            pooling_kernel_size=2,
        )
        config = _make_gemma4_config()
        config.vision_config.default_output_length = profile.max_soft_tokens
        model = Gemma4ForConditionalGeneration(config).eval()
        with torch.no_grad():
            model.model.vision_tower.std_bias.zero_()
            model.model.vision_tower.std_scale.fill_(1)
        vision_args = profile.to_vision_model_args()
        del vision_args["profile"]
        model_args = {"vision": vision_args}
        prepared = prepare(model, PTQConfig(model_args=model_args))
        top = cast(QuantGemma4ForConditionalGeneration, prepared.wrapped)
        owner = cast(QuantGemma4Model, top.model.wrapped)
        assert owner.vision_tower is not None
        vision = cast(QuantGemma4VisionModel, owner.vision_tower.wrapped)
        lengths: list[int] = []
        handle = vision.encoder.register_forward_pre_hook(
            lambda _module, _args, kwargs: lengths.append(
                kwargs["inputs_embeds"].shape[1]
            ),
            with_kwargs=True,
        )
        self.addCleanup(handle.remove)
        batch = {
            "input_ids": torch.tensor([[2, 10, 10, 10, 10, 20, 21]]),
            "pixel_values": torch.rand(
                1, profile.num_patches, profile.patch_vector_size
            ),
            "image_position_ids": profile.build_image_position_ids(),
        }
        adapter = Gemma4Adapter()
        ctx = RecipeContext(
            cfg={"model_args": model_args, "runtime": {"show_progress": False}},
            adapter=adapter,
            model=model,
            calibration_inputs=[batch],
            artifacts={"gemma4_static_vision_profile": profile},
        )
        compact = Gemma4StaticVisionProfile.compact_inputs
        with patch.object(
            Gemma4StaticVisionProfile,
            "compact_inputs",
            autospec=True,
            side_effect=compact,
        ) as validate:
            adapter.calibrate_prepared_model(ctx, prepared, {})
        self.assertEqual(validate.call_count, 1)
        self.assertEqual(lengths, [profile.graph_num_patches])
        self.assertEqual(batch["pixel_values"].shape[1], profile.num_patches)


if __name__ == "__main__":
    unittest.main()
