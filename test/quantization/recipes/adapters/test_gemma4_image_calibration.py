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

"""Real Gemma4 image processing from synthetic PIL calibration datasets."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from tico.quantization.evaluation import vlm_eval_utils as vlm
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    get_gemma4_static_vision_profile,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from transformers.image_transforms import convert_to_rgb
from transformers.models.gemma4.feature_extraction_gemma4 import (
    Gemma4AudioFeatureExtractor,
)
from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
from transformers.models.gemma4.processing_gemma4 import Gemma4Processor
from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor


class _Processor:
    """Record calls around genuine HF processors and a local tokenizer."""

    def __init__(self):
        self.image_processor = Gemma4ImageProcessor(
            patch_size=16,
            pooling_kernel_size=3,
            max_soft_tokens=280,
            resample=Image.Resampling.BILINEAR,
        )
        special = {
            "image_token": "<image>",
            "boi_token": "<boi>",
            "eoi_token": "<eoi>",
            "audio_token": "<audio>",
            "boa_token": "<boa>",
            "eoa_token": "<eoa>",
        }
        vocabulary = {
            "<pad>": 0,
            "<unk>": 1,
            **{value: index + 2 for index, value in enumerate(special.values())},
        }
        backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="<pad>",
            unk_token="<unk>",
            extra_special_tokens=special,
        )
        self.delegate = Gemma4Processor(
            Gemma4AudioFeatureExtractor(),
            self.image_processor,
            self.tokenizer,
            Gemma4VideoProcessor(),
            chat_template="{{ '<image> question' }}",
        )
        self.image_token_id = self.delegate.image_token_id
        self.valid_processor_kwargs = self.delegate.valid_processor_kwargs
        self.calls: list[tuple[tuple[int, int], dict[str, Any]]] = []
        self.fail = False

    def apply_chat_template(self, messages, **kwargs):
        return self.delegate.apply_chat_template(messages, **kwargs)

    def __call__(self, *, images, **kwargs):
        self.calls.append((images.size, kwargs))
        if self.fail:
            raise RuntimeError("processor failed")
        return self.delegate(images=images, **kwargs)


class _Rows(list):
    column_names = ["image", "question", "question_id"]

    def __getitem__(self, index):
        if isinstance(index, str):
            return [row[index] for row in self]
        return super().__getitem__(index)

    def select(self, indices):
        return _Rows(self[index] for index in indices)


class TestGemma4ImageCalibration(unittest.TestCase):
    def setUp(self):
        self.adapter = Gemma4Adapter()
        self.profile = get_gemma4_static_vision_profile("e2b_66x36_264")
        self.processor = _Processor()
        self.rows = _Rows(
            {
                "image": Image.new("RGB", size, (20, 50, 70)),
                "question": "What?",
                "question_id": index,
            }
            for index, size in enumerate(((24, 24), (20, 40), (60, 30)), start=1)
        )

    def _ctx(self, calibration):
        return RecipeContext(
            cfg={
                "calibration": {
                    "image_height": self.profile.image_height,
                    "image_width": self.profile.image_width,
                    **calibration,
                },
                "export": {"vision": {"profile": self.profile.name}},
            },
            adapter=self.adapter,
            processor=self.processor,
        )

    def _load(self, *, dataset, **kwargs):
        if dataset == "wikitext2":
            return [{"text": "Synthetic training corpus."}], lambda row: row
        return self.rows, vlm.DATASETS[dataset]["adapter"]

    def _assert_profile(self, outputs, *, compact=False):
        self.profile.validate_image_position_ids(
            outputs["image_position_ids"], compact=compact
        )
        self.assertEqual(
            outputs["pixel_values"].shape,
            (
                1,
                self.profile.graph_num_patches if compact else self.profile.num_patches,
                self.profile.patch_vector_size,
            ),
        )
        if "num_soft_tokens_per_image" in outputs:
            self.assertEqual(
                int(outputs["num_soft_tokens_per_image"][0]),
                self.profile.num_visual_tokens,
            )
        self.assertEqual(
            int((outputs["input_ids"] == self.processor.image_token_id).sum()),
            self.profile.num_visual_tokens,
        )

    def test_size_attribute_does_not_control_supported_hf_resize(self):
        setattr(
            self.processor.image_processor,
            "size",
            {"height": self.profile.image_height, "width": self.profile.image_width},
        )
        outputs = self.processor.image_processor(
            self.rows[0]["image"], return_tensors="pt"
        )
        valid = (outputs["image_position_ids"][..., 0] >= 0).sum().item()
        self.assertEqual(valid, 48 * 48)
        self.assertNotEqual(valid, self.profile.num_valid_patches)

    def test_default_mixed_and_filtered_paths_prepare_geometry_before_processor(self):
        text = {"input_ids": torch.tensor([[1, 2, 3]])}
        cases: tuple[tuple[dict[str, Any], int], ...] = (
            ({"dataset": "vqav2", "n_samples": 3}, 3),
            (
                {
                    "datasets": {
                        "vqav2": {"n_samples": 3},
                        "wikitext2": {"n_samples": 1},
                    }
                },
                3,
            ),
            (
                {
                    "datasets": {
                        "vqav2": {
                            "n_samples": 3,
                            "filter": {"question_ids": [1, 3], "verbose": False},
                        }
                    }
                },
                2,
            ),
        )
        for calibration, expected_images in cases:
            with self.subTest(calibration=calibration):
                self.processor.calls.clear()
                image_processor = self.processor.image_processor
                original_size = image_processor.size
                original_resample = image_processor.resample
                with (
                    patch.object(vlm, "get_dataset", side_effect=self._load),
                    patch.object(vlm, "_build_text_calib_inputs", return_value=[text]),
                ):
                    outputs = self.adapter.build_calibration_inputs(
                        self._ctx(calibration)
                    )
                image_outputs = [batch for batch in outputs if "pixel_values" in batch]
                self.assertEqual(len(image_outputs), expected_images)
                for batch in image_outputs:
                    self._assert_profile(batch)
                self.assertTrue(image_processor.do_resize)
                self.assertIs(image_processor.size, original_size)
                self.assertEqual(image_processor.resample, original_resample)
                self.assertEqual(image_processor.max_soft_tokens, 280)
                for actual_size, kwargs in self.processor.calls:
                    self.assertEqual(
                        actual_size,
                        (self.profile.image_width, self.profile.image_height),
                    )
                    self.assertNotIn("max_soft_tokens", kwargs)
                    self.assertNotIn("default_output_length", kwargs)
                if "wikitext2" in calibration.get("datasets", {}):
                    self.assertIs(outputs[-1], text)

    def test_pixels_use_configured_pil_resampling_and_processor_restores_on_failure(
        self,
    ):
        source = Image.fromarray(
            np.arange(27 * 35 * 3, dtype=np.uint8).reshape(27, 35, 3)
        )
        image_processor = self.processor.image_processor
        size = image_processor.size
        with self.adapter._fixed_image_processor_size(
            self.processor, (self.profile.image_height, self.profile.image_width)
        ) as transform:
            assert transform is not None
            prepared = transform(source)
            actual = image_processor(prepared, return_tensors="pt")
            expected_image = source.resize(
                (self.profile.image_width, self.profile.image_height),
                resample=image_processor.resample,
            )
            expected = image_processor(expected_image, return_tensors="pt")
            torch.testing.assert_close(
                actual["pixel_values"], expected["pixel_values"], atol=0, rtol=0
            )
            self._assert_profile(
                {
                    **actual,
                    "input_ids": torch.tensor(
                        [
                            [self.processor.image_token_id]
                            * self.profile.num_visual_tokens
                        ]
                    ),
                }
            )
        self.assertTrue(image_processor.do_resize)
        self.assertIs(image_processor.size, size)
        self.processor.fail = True
        with patch.object(vlm, "get_dataset", side_effect=self._load):
            with self.assertRaisesRegex(RuntimeError, "processor failed"):
                self.adapter.build_calibration_inputs(
                    self._ctx({"dataset": "vqav2", "n_samples": 1})
                )
        self.assertTrue(image_processor.do_resize)
        self.assertIs(image_processor.size, size)
        self.assertEqual(image_processor.max_soft_tokens, 280)

    def test_generic_calibration_keeps_native_aspect_ratio_and_processor_settings(self):
        ctx = RecipeContext(
            cfg={
                "calibration": {"dataset": "vqav2"},
                "export": {"vision": {"profile": self.profile.name}},
            },
            adapter=self.adapter,
            processor=self.processor,
        )
        with patch.object(vlm, "get_dataset", side_effect=self._load):
            outputs = self.adapter.build_calibration_inputs(ctx)
        self.assertEqual(self.processor.calls[0][0], (24, 24))
        valid = (outputs[0]["image_position_ids"][..., 0] >= 0).sum().item()
        self.assertEqual(valid, 48 * 48)
        self.assertTrue(self.processor.image_processor.do_resize)

    def test_palette_and_rgba_convert_to_rgb_before_configured_resampling(self):
        indices = (np.arange(7 * 11, dtype=np.uint8).reshape(7, 11) % 3).astype(
            np.uint8
        )
        palette = Image.fromarray(indices).convert("P")
        palette.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255] + [0] * (256 * 3 - 9))
        rgba = np.zeros((7, 11, 4), dtype=np.uint8)
        rgba[..., 0] = indices * 100
        rgba[..., 1] = 255 - indices * 60
        rgba[..., 2] = 30
        rgba[..., 3] = np.arange(7 * 11, dtype=np.uint8).reshape(7, 11) * 3
        image_processor = self.processor.image_processor
        for source in (palette, Image.fromarray(rgba)):
            with self.subTest(mode=source.mode):
                with self.adapter._fixed_image_processor_size(
                    self.processor,
                    (self.profile.image_height, self.profile.image_width),
                ) as transform:
                    assert transform is not None
                    prepared = transform(source)
                    self.assertEqual(prepared.mode, "RGB")
                    expected_rgb = convert_to_rgb(source)
                    assert isinstance(expected_rgb, Image.Image)
                    expected_image = expected_rgb.resize(
                        (self.profile.image_width, self.profile.image_height),
                        resample=image_processor.resample,
                    )
                    actual = self.processor(
                        images=prepared, text="<image> question", return_tensors="pt"
                    )
                    expected = self.processor(
                        images=expected_image,
                        text="<image> question",
                        return_tensors="pt",
                    )
                    torch.testing.assert_close(
                        actual["pixel_values"], expected["pixel_values"], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        actual["input_ids"], expected["input_ids"], atol=0, rtol=0
                    )
                    self._assert_profile(actual)
                self.assertEqual(source.mode, "P" if source is palette else "RGBA")
        self.assertTrue(image_processor.do_resize)

    def test_disabled_rgb_conversion_keeps_source_mode(self):
        image_processor = Gemma4ImageProcessor(do_convert_rgb=False)
        processor = SimpleNamespace(image_processor=image_processor)
        source = Image.new("RGBA", (9, 7), (10, 20, 30, 40))
        with self.adapter._fixed_image_processor_size(processor, (12, 16)) as transform:
            assert transform is not None
            actual = transform(source)
            self.assertEqual(actual.mode, "RGBA")
            expected = source.resize((16, 12), resample=image_processor.resample)
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        self.assertTrue(image_processor.do_resize)

    def test_legacy_explicit_calibration_dimensions_are_applied(self):
        ctx = RecipeContext(
            cfg={
                "calibration": {"dataset": "vqav2", "n_samples": 1},
                "model_args": {
                    "vision": {
                        "image_height": self.profile.image_height,
                        "image_width": self.profile.image_width,
                    }
                },
            },
            adapter=self.adapter,
            processor=self.processor,
        )
        with patch.object(vlm, "get_dataset", side_effect=self._load):
            outputs = self.adapter.build_calibration_inputs(ctx)
        self._assert_profile(outputs[0])
        self.assertEqual(self.processor.calls[0][0], (1056, 576))

    def test_calibration_geometry_is_independent_of_export_profile(self):
        ctx = self._ctx(
            {
                "dataset": "vqav2",
                "n_samples": 1,
                "image_height": 384,
                "image_width": 384,
            }
        )
        with patch.object(vlm, "get_dataset", side_effect=self._load):
            outputs = self.adapter.build_calibration_inputs(ctx)
        self.assertEqual(self.processor.calls[0][0], (384, 384))
        self.assertEqual(
            int((outputs[0]["image_position_ids"][..., 0] >= 0).sum()), 24 * 24
        )
        self.assertEqual(
            int((outputs[0]["input_ids"] == self.processor.image_token_id).sum()), 64
        )

    def test_conflicting_or_partial_calibration_geometry_is_rejected(self):
        cases: tuple[tuple[dict[str, Any], str], ...] = (
            (
                {"calibration": {"image_height": 384}},
                "image_height and calibration.image_width together",
            ),
            (
                {
                    "calibration": {"image_height": 384, "image_width": 384},
                    "model_args": {
                        "vision": {"image_height": 576, "image_width": 1056}
                    },
                },
                "Conflicting calibration image geometry",
            ),
            (
                {"model_args": {"vision": {"profile": self.profile.name}}},
                "export.vision.profile",
            ),
        )
        for cfg, message in cases:
            with self.subTest(config=cfg):
                ctx = RecipeContext(
                    cfg=cfg, adapter=self.adapter, processor=self.processor
                )
                with self.assertRaisesRegex(ValueError, message):
                    self.adapter.build_calibration_inputs(ctx)


if __name__ == "__main__":
    unittest.main()
