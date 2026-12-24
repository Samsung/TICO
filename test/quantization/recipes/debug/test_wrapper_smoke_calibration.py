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

"""Smoke evaluation must not contribute to the frozen calibration grids."""

import unittest
from unittest.mock import patch

import torch
from tico.quantization.recipes.debug.wrapper_smoke import runner
from tico.quantization.recipes.debug.wrapper_smoke.case import (
    ForwardInput,
    WrapperSmokeCase,
)
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear
from torch import nn


class _OutlierCase(WrapperSmokeCase):
    name = "outlier"
    compare_reference_source = "prepared"

    def build(self, cfg):
        layer = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(2))
        return nn.Sequential(layer).eval(), nn.Identity()

    def calibration_inputs(self, prepared, cfg):
        return [
            ForwardInput((torch.tensor([[0.0, maximum]]),))
            for maximum in (255.0, 1020.0)
        ]

    def eval_input(self, prepared, cfg):
        return ForwardInput((torch.tensor([[0.0, 510.0]]),))

    def reference_forward(self, reference, sample):
        return 2 * reference(*sample.args)

    def convert_model(self, prepared, cfg):
        self.quantized = super().convert_model(prepared, cfg)
        return self.quantized


class TestWrapperSmokeCalibration(unittest.TestCase):
    def test_only_selected_calibration_inputs_set_the_grid(self):
        """A held-out maximum clips to 255 even when the wrapper supplies the reference."""
        for source, expected_error in (("prepared", 255.0), ("reference", 765.0)):
            with self.subTest(source=source), torch.random.fork_rng(devices=[]):
                case = _OutlierCase()
                case.compare_reference_source = source
                with patch.object(runner, "get_case", return_value=case):
                    result = runner.run_wrapper_smoke(
                        case.name, calibration_limit=1, strict=True, emit_plot=False
                    )
                assert isinstance(case.quantized, nn.Sequential)
                layer = case.quantized[0].wrapped
                assert isinstance(layer, QuantLinear)
                for observer in (layer.obs_act_in, layer.obs_act_out):
                    grid = observer.require_frozen()
                    assert grid.scale is not None and grid.zero_point is not None
                    self.assertEqual(grid.scale.item(), 1.0)
                    self.assertEqual(grid.zero_point.item(), 0)
                self.assertEqual(result.metrics["max_abs_diff"], expected_error)
                self.assertEqual(result.metrics["mean_abs_diff"], expected_error / 2)

    def test_failed_evaluation_preserves_statistics_and_resumes_collection(self):
        class FailingCase(_OutlierCase):
            def eval_input(self, prepared, cfg):
                self.prepared = prepared
                prepared(torch.tensor([[0.0, 510.0]]))
                raise ValueError("evaluation input failed")

        case = FailingCase()
        with (
            torch.random.fork_rng(devices=[]),
            patch.object(runner, "get_case", return_value=case),
            self.assertRaisesRegex(ValueError, "evaluation input failed"),
        ):
            runner.run_wrapper_smoke(case.name, calibration_limit=1, emit_plot=False)
        observer = case.prepared[0].wrapped.obs_act_in
        self.assertEqual(observer.max_val.item(), 255.0)
        case.prepared(torch.tensor([[0.0, 300.0]]))
        self.assertEqual(observer.max_val.item(), 300.0)
