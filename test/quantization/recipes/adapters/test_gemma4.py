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


class TestGemma4CalibrationPreprocessing(unittest.TestCase):
    def test_default_uses_native_processor_and_preserves_text_inputs(self):
        adapter = Gemma4Adapter()
        processor = SimpleNamespace(image_processor=SimpleNamespace(do_resize=True))
        sample = {"input_ids": torch.tensor([[1, 2, 3]])}
        ctx = RecipeContext(
            cfg={"export": {"vision": {"profile": "e2b_66x36_264"}}},
            adapter=adapter,
            processor=processor,
        )
        with patch.object(
            gemma4_mod, "build_vlm_calibration_inputs", return_value=[sample]
        ) as build:
            result = adapter.build_calibration_inputs(ctx)
        self.assertIs(build.call_args.kwargs["processor"], processor)
        self.assertIsNone(build.call_args.kwargs["image_transform"])
        self.assertIs(result[0], sample)
        self.assertTrue(processor.image_processor.do_resize)

    def test_explicit_and_previous_geometry_apply_fixed_resize(self):
        from PIL import Image

        for cfg in (
            {"calibration": {"image_height": 32, "image_width": 48}},
            {"model_args": {"vision": {"image_height": 32, "image_width": 48}}},
        ):
            with self.subTest(cfg=cfg):
                adapter = Gemma4Adapter()
                processor = SimpleNamespace(
                    image_processor=SimpleNamespace(do_resize=True)
                )
                ctx = RecipeContext(cfg=cfg, adapter=adapter, processor=processor)

                def build(**kwargs):
                    self.assertFalse(processor.image_processor.do_resize)
                    self.assertEqual(
                        kwargs["image_transform"](Image.new("RGB", (12, 19))).size,
                        (48, 32),
                    )
                    return []

                with patch.object(
                    gemma4_mod, "build_vlm_calibration_inputs", side_effect=build
                ):
                    adapter.build_calibration_inputs(ctx)
                self.assertTrue(processor.image_processor.do_resize)

    def test_invalid_geometry_and_old_profile_are_actionable(self):
        adapter = Gemma4Adapter()
        for cfg, message in (
            ({"calibration": {"image_height": 32}}, "together"),
            ({"calibration": {"image_height": -1, "image_width": 48}}, "positive"),
            (
                {"model_args": {"vision": {"profile": "e2b_66x36_264"}}},
                "export.vision.profile",
            ),
            (
                {
                    "calibration": {"image_height": 32, "image_width": 48},
                    "model_args": {"vision": {"image_height": 48, "image_width": 32}},
                },
                "Conflicting",
            ),
        ):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, message):
                adapter._calibration_image_size(cfg)


if __name__ == "__main__":
    unittest.main()
