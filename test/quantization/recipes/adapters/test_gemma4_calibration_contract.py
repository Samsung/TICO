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

"""Static GPTQ/PTQ input and persistent sensitivity contract regression."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from test.quantization.recipes.optional_dependency_stubs import (
    install_optional_dependency_stubs,
)

install_optional_dependency_stubs()

from tico.quantization.algorithm.gemma4_gptq.quantizer import Gemma4GPTQQuantizer
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.stages.gptq import GPTQStage
from tico.quantization.wrapq.wrappers.gemma4.static_vision_profile import (
    Gemma4StaticVisionProfile,
)


class _ReplayModel(torch.nn.Module):
    def forward(self, **kwargs):
        return kwargs.get("pixel_values")


class TestGemma4CalibrationContract(unittest.TestCase):
    def setUp(self):
        self.adapter = Gemma4Adapter()
        self.profile = Gemma4StaticVisionProfile(
            name="custom",
            visual_start_idx=1,
            num_visual_tokens=4,
            max_soft_tokens=5,
            patch_grid_height=4,
            patch_grid_width=4,
            patch_size=4,
            pooling_kernel_size=2,
        )

    def _context(self, *, static=True):
        return RecipeContext(
            cfg={
                "calibration": {"dataset": "vqav2", "n_samples": 2},
                "runtime": {"show_progress": False},
                "model": {"name_or_path": "synthetic"},
            },
            adapter=self.adapter,
            model=_ReplayModel(),
            artifacts={"gemma4_static_vision_profile": self.profile} if static else {},
        )

    def test_gptq_collector_and_raw_replay_use_compact_inputs(self):
        ctx = self._context()
        model = ctx.model
        quantizer = Gemma4GPTQQuantizer(Gemma4GPTQConfig())
        quantizer.prepare(model)
        batch = {
            "pixel_values": torch.randn(
                1, self.profile.num_patches, self.profile.patch_vector_size
            ),
            "image_position_ids": self.profile.build_image_position_ids(),
        }
        self.adapter.forward_calibration(ctx, model, [batch], desc="synthetic")
        self.assertEqual(
            quantizer.cache_kwargs["pixel_values"][0].shape[1],
            self.profile.graph_num_patches,
        )
        self.assertEqual(
            quantizer._vision_cache_kwargs["pixel_values"][0].shape[1],
            self.profile.graph_num_patches,
        )
        model.forward = quantizer._orig_model_forward
        replay = {key: values[0] for key, values in quantizer.cache_kwargs.items()}
        self.assertEqual(model(**replay).shape[1], self.profile.graph_num_patches)
        self.assertEqual(batch["pixel_values"].shape[1], self.profile.num_patches)

    def test_sensitivity_cache_requires_matching_execution_and_preprocessing(self):
        ctx = self._context()
        sensitivity = {"linear": torch.tensor([1.0])}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sensitivity.pt"
            save = {"sensitivity": {"mode": "save", "path": str(path)}}
            load = {"sensitivity": {"mode": "load", "path": str(path)}}
            with patch.object(
                GPTQStage, "_compute_sensitivity", return_value=sensitivity
            ):
                GPTQStage._resolve_sensitivity(ctx, save)
            actual = GPTQStage._resolve_sensitivity(ctx, load)
            self.assertTrue(torch.equal(actual["linear"], sensitivity["linear"]))
            with self.assertRaisesRegex(ValueError, "Recompute.*sensitivity.mode=save"):
                GPTQStage._resolve_sensitivity(self._context(static=False), load)
            ctx.cfg["runtime"]["seed"] = 123
            with self.assertRaisesRegex(ValueError, "incompatible calibration"):
                GPTQStage._resolve_sensitivity(ctx, load)

    def test_legacy_static_sensitivity_cache_is_rejected(self):
        ctx = self._context()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sensitivity.pt"
            torch.save({"linear": torch.tensor([1.0])}, path)
            with self.assertRaisesRegex(ValueError, "missing or incompatible"):
                GPTQStage._resolve_sensitivity(
                    ctx, {"sensitivity": {"mode": "cache", "path": str(path)}}
                )
