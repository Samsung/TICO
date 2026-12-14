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

"""Actual HF processor coverage across static benchmark input builders."""

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from tico.quantization.evaluation.llava_bench_judge_eval_utils import (
    build_vlm_processor_inputs,
    LlavaBenchJudgeConfig,
)
from tico.quantization.evaluation.vlm_eval_utils import (
    build_vlm_inputs,
    generate_answer,
    generate_image_only_answer,
)
from tico.quantization.recipes.data.gemma4 import Gemma4StaticProcessor
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    get_gemma4_static_vision_profile,
)

from test.quantization.recipes.adapters.test_gemma4_image_calibration import _Processor


class _GenerationRecorder:
    def __init__(self):
        self.inputs = []

    def generate(self, **kwargs):
        self.inputs.append(kwargs)
        return torch.cat([kwargs["input_ids"], torch.tensor([[1]])], dim=1)


class TestGemma4StaticPreprocessing(unittest.TestCase):
    def setUp(self):
        self.profile = get_gemma4_static_vision_profile("e2b_66x36_264")
        self.native = _Processor().delegate
        self.native.chat_template = (
            "{% for message in messages %}{% for content in message['content'] %}"
            "{% if content['type']=='image' %}{{ '<image>' }}"
            "{% else %}{{ content['text'] }}{% endif %}{% endfor %}{% endfor %}"
        )
        self.processor = Gemma4StaticProcessor(self.native, self.profile)

    def assert_compact(self, inputs, count=1):
        self.assertEqual(tuple(inputs["pixel_values"].shape), (count, 2376, 768))
        for positions in inputs["image_position_ids"]:
            self.profile.validate_image_position_ids(
                positions.unsqueeze(0), compact=True
            )
        self.assertEqual(
            int((inputs["input_ids"] == self.native.image_token_id).sum()), count * 264
        )

    def test_shapes_same_pixels_across_calibration_benchmark_and_runtime(self):
        runtime = Gemma4StaticProcessor(self.native, self.profile, compact=False)
        for width, height in [(96, 48), (48, 96), (48, 48), (1056, 576)]:
            with self.subTest(size=(width, height)):
                pixels = (np.arange(width * height * 3) % 256).astype(np.uint8)
                image = Image.fromarray(pixels.reshape(height, width, 3))
                calibration = build_vlm_inputs(
                    self.processor, image, "What?", max_seq_len=1024
                )
                llava = build_vlm_processor_inputs(
                    processor=self.processor,
                    image=image,
                    question="What?",
                    config=LlavaBenchJudgeConfig(max_seq_len=1024, max_new_tokens=16),
                    max_length=1008,
                )
                padded = runtime(
                    images=image, text="<image> question", return_tensors="pt"
                )
                self.assert_compact(calibration)
                self.assert_compact(llava)
                self.profile.validate_image_position_ids(padded["image_position_ids"])
                torch.testing.assert_close(
                    calibration["pixel_values"], llava["pixel_values"], atol=0, rtol=0
                )
                torch.testing.assert_close(
                    calibration["pixel_values"],
                    padded["pixel_values"][:, :2376],
                    atol=0,
                    rtol=0,
                )
                expected_image = image.convert("RGB").resize(
                    (self.profile.image_width, self.profile.image_height),
                    resample=self.native.image_processor.resample,
                )
                expected = self.native.image_processor(
                    expected_image, do_resize=False, return_tensors="pt"
                )
                torch.testing.assert_close(
                    calibration["pixel_values"],
                    expected["pixel_values"][:, :2376],
                    atol=0,
                    rtol=0,
                )
        self.assertTrue(self.native.image_processor.do_resize)
        self.assertEqual(self.native.image_processor.max_soft_tokens, 280)

    def test_actual_generation_paths_use_identical_static_pixels(self):
        image = Image.new("RGB", (40, 80), (10, 20, 30))
        model = _GenerationRecorder()
        for generate in (generate_answer, generate_image_only_answer):
            generate(
                model=model,
                processor=self.processor,
                image=image,
                question="Question",
                device="cpu",
                max_new_tokens=1,
                max_seq_len=1024,
            )
        for inputs in model.inputs:
            self.assert_compact(inputs)
        torch.testing.assert_close(
            model.inputs[0]["pixel_values"],
            model.inputs[1]["pixel_values"],
            atol=0,
            rtol=0,
        )

    def test_multiple_images_preserve_order_and_dynamic_placeholders(self):
        images = [
            Image.new("RGB", (40, 80), color) for color in ((10, 20, 30), (80, 90, 100))
        ]
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Leading text with dynamic length "},
                    {"type": "image", "image": images[0]},
                    {"type": "text", "text": "Between images "},
                    {"type": "image", "image": images[1]},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            conversation, tokenize=True, return_dict=True, return_tensors="pt"
        )
        self.assert_compact(inputs, count=2)
        for index, image in enumerate(images):
            single = self.processor(images=image, text="<image>", return_tensors="pt")
            torch.testing.assert_close(
                inputs["pixel_values"][index : index + 1],
                single["pixel_values"],
                atol=0,
                rtol=0,
            )
        positions = torch.where(inputs["input_ids"][0] == self.native.image_token_id)[0]
        self.assertNotEqual(int(positions[0]), self.profile.visual_start_idx)
        self.assertGreater(int(positions[264] - positions[263]), 1)
        self.assertEqual(images[0].size, (40, 80))

    def test_conflicting_benchmark_resize_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "conflicts with.*static vision profile"
        ):
            build_vlm_processor_inputs(
                processor=self.processor,
                image=Image.new("RGB", (40, 80)),
                question="?",
                config=LlavaBenchJudgeConfig(resized_height=32, resized_width=32),
                max_length=1024,
            )

    def test_text_only_restoration_failure_and_video_rejection(self):
        inputs = self.processor(text="text only", return_tensors="pt")
        native = self.native(text="text only", return_tensors="pt")
        torch.testing.assert_close(
            inputs["input_ids"], native["input_ids"], atol=0, rtol=0
        )
        with patch.object(
            type(self.native), "__call__", side_effect=RuntimeError("processor failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "processor failed"):
                self.processor(images=Image.new("RGB", (40, 80)), text="<image>")
        self.assertTrue(self.native.image_processor.do_resize)
        with self.assertRaisesRegex(
            ValueError, "video evaluation.*70 soft tokens.*264 visual tokens"
        ):
            self.processor(
                videos=np.zeros((2, 48, 48, 3), dtype=np.uint8), text="<video>"
            )
        with self.assertRaisesRegex(ValueError, "video evaluation"):
            self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "video", "video": "file.mp4"}]}],
                tokenize=True,
            )

    def test_static_mmmu_multi_image_is_rejected_and_errors_are_not_skipped(self):
        from tico.quantization.evaluation import mmmu_eval_utils as mmmu

        sample = {
            "id": "sample",
            "image_1": Image.new("RGB", (40, 80)),
            "options": ["first", "second"],
            "answer": "A",
        }
        kwargs: dict[str, Any] = dict(
            model=None,
            processor=self.processor,
            dataset="MMMU/MMMU_Pro",
            eval_split="test",
            few_shot_split="dev",
            subject="vision",
            device="cpu",
            max_new_tokens=16,
            n_shots=0,
            verbose=False,
        )
        with patch.object(
            mmmu, "load_data", return_value=[{**sample, "image_2": sample["image_1"]}]
        ):
            with self.assertRaisesRegex(
                ValueError, "does not support multi-image sample"
            ):
                mmmu.evaluate_subject(**kwargs)
        with (
            patch.object(mmmu, "load_data", return_value=[sample]),
            patch.object(
                mmmu,
                "generate_image_only_answer",
                side_effect=RuntimeError("incompatible vision geometry"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "incompatible vision geometry"):
                mmmu.evaluate_subject(**kwargs)

    def test_static_coco_context_errors_are_not_skipped(self):
        from tico.quantization.evaluation import vlm_eval_utils as vlm

        sample = {
            "id": 1,
            "image": Image.new("RGB", (40, 80)),
            "question": "Describe the image",
            "question_id": "one",
            "file_name": "one.png",
            "answer": ["A synthetic image"],
        }
        with (
            patch.object(vlm, "_require_coco_eval_dependencies"),
            patch.object(
                vlm,
                "generate_answer",
                side_effect=ValueError("sequence length exceeds context"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "sequence length exceeds context"):
                vlm.get_coco_scores_on_dataset(
                    model=None,
                    processor=self.processor,
                    dataset_name="coco",
                    ds=[sample],
                    device="cpu",
                    metrics=[],
                    verbose=False,
                )
