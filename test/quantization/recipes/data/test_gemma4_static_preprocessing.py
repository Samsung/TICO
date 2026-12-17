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

"""Native HF image/video processing and universal host-compaction coverage."""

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


def native_gemma4_processor():
    """Real HF processor and offline tokenizer, including native video support."""
    processor = _Processor().delegate
    processor.chat_template = (
        "{% for message in messages %}{% for content in message['content'] %}"
        "{% if content['type']=='image' %}{{ '<image>' }}"
        "{% elif content['type']=='video' %}{{ '<|video|>' }}"
        "{% else %}{{ content['text'] }}{% endif %}{% endfor %}{% endfor %}"
    )
    return processor


class _GenerationRecorder:
    def __init__(self):
        self.inputs = []

    def generate(self, **kwargs):
        self.inputs.append(kwargs)
        return torch.cat([kwargs["input_ids"], torch.tensor([[1]])], dim=1)


class TestGemma4NativePreprocessing(unittest.TestCase):
    def setUp(self):
        self.profile = get_gemma4_static_vision_profile("e2b_66x36_264")
        self.processor = native_gemma4_processor()

    def compact(self, pixels, positions):
        from tico.quantization.wrapq.wrappers.gemma4.utils import (
            compact_gemma4_vision_inputs,
        )

        return compact_gemma4_vision_inputs(
            pixels,
            positions,
            patch_size=16,
            pooling_kernel_size=3,
            position_embedding_size=1024,
        )

    def assert_compaction(self, pixels, positions):
        pairs = self.compact(pixels, positions)
        self.assertEqual(len(pairs), pixels.shape[0])
        for index, (image, coordinates) in enumerate(pairs):
            valid = positions[index, :, 0] >= 0
            valid_count = int(valid.sum())
            self.assertEqual(tuple(image.shape), (1, valid_count, 768))
            self.assertEqual(tuple(coordinates.shape), (1, valid_count, 2))
            torch.testing.assert_close(image[0], pixels[index, valid], atol=0, rtol=0)
            torch.testing.assert_close(
                coordinates[0], positions[index, valid], atol=0, rtol=0
            )
        return pairs

    def test_native_shapes_pixels_and_tokens_across_image_benchmark_builders(self):
        valid_lengths = []
        for width, height in [(96, 48), (48, 96), (48, 48), (1056, 576)]:
            with self.subTest(size=(width, height)):
                pixels = (np.arange(width * height * 3) % 256).astype(np.uint8)
                image = Image.fromarray(pixels.reshape(height, width, 3))
                inputs = build_vlm_inputs(self.processor, image, "What?")
                llava = build_vlm_processor_inputs(
                    processor=self.processor,
                    image=image,
                    question="What?",
                    config=LlavaBenchJudgeConfig(),
                    max_length=None,
                )
                native = self.processor(
                    images=image, text="<image> What?", return_tensors="pt"
                )
                for actual in (inputs, llava):
                    torch.testing.assert_close(
                        actual["pixel_values"], native["pixel_values"], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        actual["image_position_ids"],
                        native["image_position_ids"],
                        atol=0,
                        rtol=0,
                    )
                    pairs = self.assert_compaction(
                        actual["pixel_values"], actual["image_position_ids"]
                    )
                    expected_tokens = pairs[0][0].shape[1] // 9
                    self.assertEqual(
                        int(
                            (actual["input_ids"] == self.processor.image_token_id).sum()
                        ),
                        expected_tokens,
                    )
                self.assertEqual(inputs["pixel_values"].shape[1], 280 * 9)
                valid_lengths.append(
                    int((inputs["image_position_ids"][..., 0] >= 0).sum())
                )
        self.assertGreater(len(set(valid_lengths)), 1)
        self.assertEqual(valid_lengths[-1], 2376)
        self.assertEqual(valid_lengths[-2], 2304)
        self.assertEqual(self.processor.image_processor.max_soft_tokens, 280)
        self.assertTrue(self.processor.image_processor.do_resize)

    def test_actual_generation_entrypoints_retain_native_processor_outputs(self):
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
        native = self.processor(images=image, text="<image>", return_tensors="pt")
        for inputs in model.inputs:
            torch.testing.assert_close(
                inputs["pixel_values"], native["pixel_values"], atol=0, rtol=0
            )
            self.assert_compaction(inputs["pixel_values"], inputs["image_position_ids"])

    def test_multiple_images_preserve_native_variable_geometry_and_placeholders(self):
        images = [
            Image.new("RGB", (48, 48), (0, 0, 0)),
            Image.new("RGB", (1056, 576), (80, 90, 100)),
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
        pairs = self.assert_compaction(
            inputs["pixel_values"], inputs["image_position_ids"]
        )
        self.assertEqual([pair[0].shape[1] for pair in pairs], [2304, 2376])
        self.assertEqual(
            int((inputs["input_ids"] == self.processor.image_token_id).sum()), 256 + 264
        )
        for index, image in enumerate(images):
            single = self.processor(images=image, text="<image>", return_tensors="pt")
            torch.testing.assert_close(
                inputs["pixel_values"][index : index + 1],
                single["pixel_values"],
                atol=0,
                rtol=0,
            )
        positions = torch.where(
            inputs["input_ids"][0] == self.processor.image_token_id
        )[0]
        self.assertNotEqual(int(positions[0]), self.profile.visual_start_idx)
        self.assertGreater(int(positions[256] - positions[255]), 1)
        self.assertTrue(bool(torch.all(pairs[0][0] == 0)))

    def test_native_video_budget_frame_order_and_placeholder_counts(self):
        frames = np.stack(
            [np.full((48, 96, 3), value, np.uint8) for value in (0, 50, 100)]
        )
        inputs = self.processor(
            videos=frames,
            text=f"Leading text {self.processor.video_token} question",
            videos_kwargs={"do_sample_frames": False, "return_metadata": True},
            return_tensors="pt",
        )
        pixels = inputs["pixel_values_videos"]
        coordinates = inputs["video_position_ids"]
        self.assertEqual(tuple(pixels.shape), (1, 3, 70 * 9, 768))
        pairs = self.assert_compaction(pixels.flatten(0, 1), coordinates.flatten(0, 1))
        frame_lengths = [pair[0].shape[1] for pair in pairs]
        expected_tokens = sum(frame_lengths) // 9
        self.assertEqual(
            int((inputs["input_ids"] == self.processor.video_token_id).sum()),
            expected_tokens,
        )
        self.assertEqual(
            int((inputs["input_ids"] == self.processor.tokenizer.boi_token_id).sum()), 3
        )
        self.assertEqual(
            int((inputs["input_ids"] == self.processor.tokenizer.eoi_token_id).sum()), 3
        )
        for frame, (image, _) in zip(frames, pairs):
            single = self.processor.video_processor(
                videos=frame[None],
                do_sample_frames=False,
                return_tensors="pt",
            )
            count = image.shape[1]
            torch.testing.assert_close(
                image[0], single["pixel_values_videos"][0, 0, :count], atol=0, rtol=0
            )
        self.assertEqual(self.processor.video_processor.max_soft_tokens, 70)
        self.assertTrue(bool(torch.all(pairs[0][0] == 0)))
        self.assertTrue(bool(torch.all(pairs[1][0] < pairs[2][0])))

    def test_explicit_deployment_preprocessing_stays_separate_and_exception_safe(self):
        deployment = Gemma4StaticProcessor(self.processor, self.profile, compact=False)
        image = Image.new("RGB", (48, 48), (10, 20, 30))
        native = self.processor(images=image, text="<image>", return_tensors="pt")
        fixed = deployment(images=image, text="<image>", return_tensors="pt")
        self.profile.validate_image_position_ids(fixed["image_position_ids"])
        self.assertEqual(
            int((fixed["input_ids"] == self.processor.image_token_id).sum()), 264
        )
        self.assertEqual(
            int((native["input_ids"] == self.processor.image_token_id).sum()), 256
        )
        with patch.object(
            type(self.processor),
            "__call__",
            side_effect=RuntimeError("processor failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "processor failed"):
                deployment(images=image, text="<image>")
        self.assertTrue(self.processor.image_processor.do_resize)
        self.assertEqual(self.processor.image_processor.max_soft_tokens, 280)

    def test_original_mmmu_multi_image_and_runtime_error_skip_policy(self):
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
        with (
            patch.object(
                mmmu,
                "load_data",
                return_value=[{**sample, "image_2": sample["image_1"]}, sample],
            ),
            patch.object(
                mmmu,
                "generate_image_only_answer",
                side_effect=RuntimeError("original runtime skip"),
            ) as generate,
        ):
            self.assertEqual(mmmu.evaluate_subject(**kwargs), (0, 0, 2))
            generate.assert_called_once()

    def test_actual_videomme_generation_path_uses_native_frame_budget(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from tico.quantization.evaluation.lmms_eval_utils import (
            _compute_gemma4_max_num_frames_for_budget,
        )
        from tico.quantization.evaluation.lmms_gemma4 import (
            patch_huggingface_wrapper_for_gemma4,
        )

        from test.quantization.evaluation.test_video_mme_gemma4 import (
            TestPatchHuggingfaceWrapperForGemma4,
        )

        frames = np.stack(
            [np.full((48, 96, 3), value, np.uint8) for value in (0, 50, 100)]
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Leading text "},
                    {"type": "video", "video": frames},
                    {"type": "text", "text": "Question"},
                ],
            }
        ]

        class ChatMessages:
            def __init__(self, messages):
                self.messages = messages

            def to_hf_messages(self):
                return self.messages

            def extract_media(self):
                return [], [frames], []

        class Huggingface:
            generate_until = None

        model = _GenerationRecorder()
        wrapper: Any = Huggingface()
        wrapper.processor = self.processor
        wrapper.tokenizer = self.processor.tokenizer
        wrapper.model = model
        wrapper.task_dict = {"videomme": {"test": [object()]}}
        wrapper.batch_size = 1
        wrapper.rank = 1
        wrapper.device = "cpu"
        wrapper.device_map = None
        wrapper.use_cache = False
        wrapper.cache_hook = Mock()
        wrapper.flatten = lambda nested: [item for items in nested for item in items]
        args = ("", lambda _: messages, {"max_new_tokens": 1}, 0, "videomme", "test")
        modules = TestPatchHuggingfaceWrapperForGemma4._make_mock_modules(Huggingface)
        modules["lmms_eval.protocol"].ChatMessages = ChatMessages
        collator = Mock()
        modules["lmms_eval.utils"].Collator = Mock(return_value=collator)
        collator.get_batched.return_value = [[args]]
        collator.get_original.side_effect = lambda values: values
        with patch.dict("sys.modules", modules):
            with patch_huggingface_wrapper_for_gemma4(max_num_frames=3):
                result = wrapper.generate_until([SimpleNamespace(args=args)])
        self.assertEqual(len(result), 1)
        inputs = model.inputs[0]
        self.assertEqual(tuple(inputs["pixel_values_videos"].shape), (1, 3, 630, 768))
        pairs = self.assert_compaction(
            inputs["pixel_values_videos"].flatten(0, 1),
            inputs["video_position_ids"].flatten(0, 1),
        )
        self.assertEqual(
            int((inputs["input_ids"] == self.processor.video_token_id).sum()),
            sum(pair[0].shape[1] for pair in pairs) // 9,
        )
        self.assertEqual(
            _compute_gemma4_max_num_frames_for_budget(
                max_position_embeddings=2048,
                max_num_frames=32,
                max_new_tokens=30,
                processor=self.processor,
            ),
            21,
        )
