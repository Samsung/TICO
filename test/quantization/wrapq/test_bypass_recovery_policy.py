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

"""Recovery cleans obsolete implicit cycles without overriding valid skip policies."""

import copy
import unittest
from unittest.mock import Mock

import torch
from tico.quantization import calibrate, convert
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from torch import nn

from test.quantization.wrapq.test_calibration import (
    GradientObserver,
    MissingSources,
    prepared_fixture,
    RuntimeWrapper,
    TwoStepObserver,
)


def fail_after_forward(model, sample):
    model(sample)
    raise ValueError("injected failure")


class SameDefaultPlanObserver(MinMaxObserver):
    """Declares an explicit plan even though it has the inherited step's name."""

    def collection_steps(self):
        return super().collection_steps()


class TestBypassRecoveryPolicy(unittest.TestCase):
    def assert_state_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for name, value in left.items():
            if isinstance(value, torch.Tensor):
                self.assertEqual(value.dtype, right[name].dtype, name)
                self.assertTrue(torch.equal(value, right[name]), name)
            elif isinstance(value, dict):
                self.assert_state_equal(value, right[name])
            else:
                self.assertEqual(value, right[name], name)

    def snapshot(self, observer):
        return (
            copy.deepcopy(observer.state_dict()),
            observer.active_collection_step,
            observer.collection_complete,
            observer.step_observations,
            observer._completed_collection_steps,
            observer._collection_plan_snapshot,
            observer._requires_recalibration,
        )

    def assert_snapshot_equal(self, before, observer):
        after = self.snapshot(observer)
        self.assert_state_equal(before[0], after[0])
        self.assertEqual(before[1:], after[1:])

    def failed_model(self, model):
        prepared = prepared_fixture(model)
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            calibrate(
                prepared,
                data_factory=lambda: [torch.tensor([-2.0, 3.0])],
                forward_fn=fail_after_forward,
            )
        self.assertTrue(getattr(prepared, "_tico_calibration_failed"))
        return prepared

    def test_later_invalid_preflight_does_not_clean_failed_bypass(self):
        for later, diagnostic in (
            (RuntimeWrapper(GradientObserver(name="gradient")), "requires_grad"),
            (MissingSources(), "source coverage"),
        ):
            with self.subTest(diagnostic=diagnostic):
                first = RuntimeWrapper()
                model = self.failed_model(nn.Sequential(first))
                first.obs.disable_fake_quant()
                before = self.snapshot(first.obs)
                later.enable_calibration()
                model.add_module("later", later)
                data_factory = Mock(
                    side_effect=AssertionError("preflight must finish first")
                )
                forward_fn = Mock(side_effect=AssertionError("no forward is allowed"))

                with self.assertRaisesRegex(RuntimeError, diagnostic):
                    calibrate(model, data_factory=data_factory, forward_fn=forward_fn)

                data_factory.assert_not_called()
                forward_fn.assert_not_called()
                self.assert_snapshot_equal(before, first.obs)
                self.assertTrue(getattr(model, "_tico_calibration_failed"))
                with self.assertRaisesRegex(RuntimeError, "failed collection"):
                    convert(model)

    def test_valid_disabled_collection_state_survives_other_bypass_recovery(self):
        retained, failed = RuntimeWrapper(), RuntimeWrapper()
        model = prepared_fixture(nn.Sequential(retained, failed))
        calibrate(
            model,
            data_factory=lambda: [torch.tensor([-2.0, 3.0])],
            forward_fn=lambda m, x: m(x),
        )
        retained.obs.enabled = False
        before = self.snapshot(retained.obs)
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            calibrate(
                model,
                data_factory=lambda: [torch.tensor([-5.0, 7.0])],
                forward_fn=fail_after_forward,
            )
        failed.obs.disable_fake_quant()
        failed.obs.enabled = False
        self.assert_snapshot_equal(before, retained.obs)
        data_factory = Mock(side_effect=AssertionError("no data is necessary"))
        forward_fn = Mock(side_effect=AssertionError("no forward is necessary"))

        report = calibrate(model, data_factory=data_factory, forward_fn=forward_fn)

        self.assertEqual(report.runtime_passes, 0)
        data_factory.assert_not_called()
        forward_fn.assert_not_called()
        self.assert_snapshot_equal(before, retained.obs)
        self.assertFalse(retained.obs.enabled)
        self.assertTrue(retained.obs.fake_quant_enabled)
        self.assertFalse(failed.obs.enabled)
        self.assertFalse(failed.obs.fake_quant_enabled)
        self.assertFalse(getattr(model, "_tico_calibration_failed"))
        convert(model)
        self.assertTrue(retained.obs.require_frozen().fake_quant_enabled)
        self.assertFalse(failed.obs.require_frozen().fake_quant_enabled)

    def test_ready_default_bypass_keeps_its_statistics_and_progress(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                model = prepared_fixture(RuntimeWrapper())
                sample = torch.tensor([-2.0, 3.0])
                if explicit:
                    calibrate(
                        model,
                        data_factory=lambda: [sample],
                        forward_fn=lambda m, x: m(x),
                    )
                else:
                    model(sample)
                model.obs.disable_fake_quant()
                model.obs.enabled = False
                self.assertEqual(model.obs.collection_complete, explicit)
                before = self.snapshot(model.obs)
                data_factory = Mock(side_effect=AssertionError("no data is necessary"))
                forward_fn = Mock(side_effect=AssertionError("no forward is necessary"))

                report = calibrate(
                    model, data_factory=data_factory, forward_fn=forward_fn
                )

                self.assertEqual(report.runtime_passes, 0)
                data_factory.assert_not_called()
                forward_fn.assert_not_called()
                self.assert_snapshot_equal(before, model.obs)
                convert(model)
                self.assertFalse(model.obs.require_frozen().fake_quant_enabled)

    def test_declared_custom_plans_are_not_silently_cleaned_as_bypass(self):
        for observer_type in (TwoStepObserver, SameDefaultPlanObserver):
            with self.subTest(observer_type=observer_type.__name__):
                ordinary = RuntimeWrapper()
                declared = RuntimeWrapper(observer_type(name="declared_custom"))
                model = self.failed_model(nn.Sequential(ordinary, declared))
                ordinary.obs.disable_fake_quant()
                declared.obs.disable_fake_quant()
                ordinary_before = self.snapshot(ordinary.obs)
                declared_before = self.snapshot(declared.obs)
                data_factory = Mock(
                    side_effect=AssertionError("custom plan is incomplete")
                )
                forward_fn = Mock(side_effect=AssertionError("no forward is allowed"))

                with self.assertRaisesRegex(RuntimeError, "declared_custom"):
                    calibrate(model, data_factory=data_factory, forward_fn=forward_fn)

                data_factory.assert_not_called()
                forward_fn.assert_not_called()
                self.assert_snapshot_equal(ordinary_before, ordinary.obs)
                self.assert_snapshot_equal(declared_before, declared.obs)
                self.assertTrue(getattr(model, "_tico_calibration_failed"))
                with self.assertRaisesRegex(RuntimeError, "failed collection"):
                    convert(model)


if __name__ == "__main__":
    unittest.main()
