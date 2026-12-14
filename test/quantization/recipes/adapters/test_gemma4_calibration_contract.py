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

"""Compact GPTQ/PTQ input and persistent sensitivity contract regression."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from test.quantization.recipes.optional_dependency_stubs import (
    install_optional_dependency_stubs,
)

install_optional_dependency_stubs()

from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.stages.gptq import GPTQStage


class _ReplayModel(torch.nn.Module):
    def forward(self, **kwargs):
        return kwargs.get("pixel_values")


class TestGemma4CalibrationContract(unittest.TestCase):
    def setUp(self):
        self.adapter = Gemma4Adapter()

    def _context(self, *, fixed=False):
        return RecipeContext(
            cfg={
                "calibration": {
                    "dataset": "vqav2",
                    "n_samples": 2,
                    **({"image_height": 32, "image_width": 48} if fixed else {}),
                },
                "runtime": {"show_progress": False},
                "model": {"name_or_path": "synthetic"},
            },
            adapter=self.adapter,
            model=_ReplayModel(),
        )

    def test_sensitivity_cache_requires_matching_execution_and_preprocessing(self):
        from transformers.models.gemma4.image_processing_gemma4 import (
            Gemma4ImageProcessor,
        )

        ctx = self._context()
        ctx.processor = SimpleNamespace(image_processor=Gemma4ImageProcessor())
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
            ctx.cfg["export"] = {"vision": {"profile": "e2b_57x42_266"}}
            actual = GPTQStage._resolve_sensitivity(ctx, load)
            self.assertTrue(torch.equal(actual["linear"], sensitivity["linear"]))
            with self.assertRaisesRegex(ValueError, "Recompute.*sensitivity.mode=save"):
                GPTQStage._resolve_sensitivity(self._context(fixed=True), load)
            original_budget = ctx.processor.image_processor.max_soft_tokens
            ctx.processor.image_processor.max_soft_tokens = 70
            with self.assertRaisesRegex(ValueError, "incompatible calibration"):
                GPTQStage._resolve_sensitivity(ctx, load)
            ctx.processor.image_processor.max_soft_tokens = original_budget
            ctx.cfg["runtime"]["seed"] = 123
            with self.assertRaisesRegex(ValueError, "incompatible calibration"):
                GPTQStage._resolve_sensitivity(ctx, load)

    def test_sensitivity_cache_without_provenance_is_rejected(self):
        ctx = self._context()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sensitivity.pt"
            torch.save({"linear": torch.tensor([1.0])}, path)
            with self.assertRaisesRegex(ValueError, "missing or incompatible"):
                GPTQStage._resolve_sensitivity(
                    ctx, {"sensitivity": {"mode": "cache", "path": str(path)}}
                )
