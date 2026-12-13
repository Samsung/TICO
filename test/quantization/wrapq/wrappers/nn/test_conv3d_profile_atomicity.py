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

"""Failed Conv3d profile construction must leave its previous ownership intact."""

import copy
import unittest
from unittest.mock import patch

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.wrapq.dtypes import UINT8
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from torch import nn


class FailingProfileObserver(MinMaxObserver):
    fail = False

    def __init__(self, **kwargs):
        if self.fail:
            raise ValueError("injected accumulator_t3 constructor failure")
        super().__init__(**kwargs)


def _forward(model, sample):
    return model(sample)


def _snapshot(layer):
    return {
        "tree": tuple((name, id(module)) for name, module in layer.named_modules()),
        "registrations": tuple(
            (name, id(module)) for name, module in layer._modules.items()
        ),
        "observers": tuple(
            (name, id(observer)) for name, observer in layer.named_observers()
        ),
        "dictionaries": tuple(
            tuple((key, id(observer)) for key, observer in observers.items())
            for observers in (layer._input_slice_obs, layer._conv2d_obs, layer._acc_obs)
        ),
        "metadata": copy.deepcopy(layer.get_extra_state()),
        "profile": layer._dynamic_profile,
        "full_patch": layer._full_patch_profile,
        "statistics": {
            name: copy.deepcopy(observer.state_dict())
            for name, observer in layer.named_observers()
        },
    }


class TestConv3dProfileAtomicity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(93)

    @staticmethod
    def _prepare(*, stride=1):
        config = PTQConfig(
            overrides={"accumulator_t3": affine(UINT8, observer=FailingProfileObserver)}
        )
        return prepare(nn.Conv3d(1, 2, (2, 1, 1), stride=stride).eval(), config)

    def _assert_state_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self._assert_state_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(type(actual), type(expected))
            self.assertEqual(len(actual), len(expected))
            for value, reference in zip(actual, expected):
                self._assert_state_equal(value, reference)
        else:
            self.assertEqual(actual, expected)

    def _assert_snapshot(self, layer, before):
        self._assert_state_equal(_snapshot(layer), before)

    def _calibrate_convert(self, prepared, temporal_extent):
        sample = torch.randn(1, 1, temporal_extent, 2, 2)
        floating = copy.deepcopy(prepared.wrapped.module)
        report = calibrate(prepared, data_factory=lambda: [sample], forward_fn=_forward)
        self.assertEqual(report.runtime_passes, 1)
        quantized = convert(prepared)
        output = quantized(sample)
        self.assertEqual(output.shape, floating(sample).shape)
        self.assertTrue(torch.isfinite(output).all())
        # Frozen quantization must execute the same arithmetic and grids as a
        # separately calibrated clean model after a failed initialization.
        clean = prepare(floating, PTQConfig())
        clean.wrapped.initialize_observation_profile(sample.shape)
        calibrate(clean, data_factory=lambda: [sample], forward_fn=_forward)
        convert(clean)
        torch.testing.assert_close(output, clean(sample), rtol=0, atol=0)

    def test_constructor_failure_rolls_back_uninitialized_profile_and_allows_retry(
        self,
    ):
        for retry_extent in (3, 5):
            with self.subTest(retry_extent=retry_extent):
                prepared = self._prepare()
                layer = prepared.wrapped
                before = _snapshot(layer)
                with patch.object(FailingProfileObserver, "fail", True):
                    with self.assertRaisesRegex(
                        ValueError, "accumulator_t3 constructor failure"
                    ):
                        layer.initialize_observation_profile((1, 1, 5, 2, 2))
                self._assert_snapshot(layer, before)
                self.assertFalse(layer._profile_is_initialized())
                layer.initialize_observation_profile((1, 1, retry_extent, 2, 2))
                output_extent = retry_extent - 1
                self.assertEqual(layer._dynamic_profile, (2, output_extent))
                expected_names = [
                    "weight",
                    "act_in",
                    "act_out",
                    "input_slice_k0",
                    "input_slice_k1",
                    "conv2d_out_k0",
                    "conv2d_out_k1",
                    *[f"accumulator_t{t}" for t in range(output_extent)],
                ]
                self.assertEqual(
                    [name for name, _ in layer.named_observers()], expected_names
                )
                self.assertEqual(tuple(layer._input_slice_obs), (0, 1))
                self.assertEqual(tuple(layer._conv2d_obs), (0, 1))
                self.assertEqual(tuple(layer._acc_obs), tuple(range(output_extent)))
                self.assertEqual(
                    tuple(layer._modules),
                    (
                        "obs_weight",
                        "obs_act_in",
                        "obs_act_out",
                        "module",
                        *expected_names[3:],
                    ),
                )
                if output_extent == 2:
                    self.assertFalse(hasattr(layer, "accumulator_t2"))
                    self.assertFalse(hasattr(layer, "accumulator_t3"))
                self._calibrate_convert(prepared, retry_extent)

    def test_manual_first_forward_constructor_failure_preserves_statistics(self):
        prepared = self._prepare()
        layer = prepared.wrapped
        before = _snapshot(layer)
        sample = torch.randn(1, 1, 5, 2, 2)
        with patch.object(FailingProfileObserver, "fail", True):
            with self.assertRaisesRegex(
                ValueError, "accumulator_t3 constructor failure"
            ):
                prepared(sample)
        self._assert_snapshot(layer, before)
        self.assertFalse(layer._profile_is_initialized())
        prepared(sample)
        self.assertEqual(layer._dynamic_profile, (2, 4))
        convert(prepared)
        self.assertEqual(prepared(sample).shape, (1, 2, 4, 2, 2))

    def test_extra_state_constructor_failure_preserves_existing_profile(self):
        prepared = self._prepare()
        layer = prepared.wrapped
        layer.initialize_observation_profile((1, 1, 3, 2, 2))
        prepared(torch.randn(1, 1, 3, 2, 2))
        before = _snapshot(layer)
        replacement = copy.deepcopy(layer.get_extra_state())
        replacement["conv3d_profile"] = (2, 4)
        replacement["mode"] = "NO_QUANT"
        replacement["capabilities"] = ["required"]
        replacement["conditional_unavailable"] = True
        with patch.object(FailingProfileObserver, "fail", True):
            with self.assertRaisesRegex(
                ValueError, "accumulator_t3 constructor failure"
            ):
                layer.set_extra_state(replacement)
        self._assert_snapshot(layer, before)
        replacement = copy.deepcopy(before["metadata"])
        replacement["conv3d_profile"] = (2, 4)
        layer.set_extra_state(replacement)
        self.assertEqual(layer._dynamic_profile, (2, 4))
        self._calibrate_convert(prepared, 5)

    def test_failed_replacement_preserves_previous_full_patch_marker(self):
        prepared = self._prepare(stride=(2, 1, 1))
        layer = prepared.wrapped
        sample = torch.randn(1, 1, 2, 1, 1)
        layer.initialize_observation_profile(sample.shape)
        prepared(sample)
        self.assertTrue(layer._full_patch_profile)
        before = _snapshot(layer)
        replacement = copy.deepcopy(layer.get_extra_state())
        replacement["conv3d_profile"] = (2, 4)
        replacement["conv3d_full_patch"] = False
        with patch.object(FailingProfileObserver, "fail", True):
            with self.assertRaisesRegex(
                ValueError, "accumulator_t3 constructor failure"
            ):
                layer.set_extra_state(replacement)
        self._assert_snapshot(layer, before)
        layer.set_extra_state(replacement)
        self.assertFalse(layer._full_patch_profile)
        self.assertEqual(layer._dynamic_profile, (2, 4))
        self._calibrate_convert(prepared, 9)

    def test_loading_replacement_constructor_failure_preserves_profile_ownership(self):
        source = self._prepare()
        source.wrapped.initialize_observation_profile((1, 1, 5, 2, 2))
        source(torch.randn(1, 1, 5, 2, 2))
        target = self._prepare()
        layer = target.wrapped
        layer.initialize_observation_profile((1, 1, 3, 2, 2))
        before = _snapshot(layer)
        with patch.object(FailingProfileObserver, "fail", True):
            with self.assertRaisesRegex(
                ValueError, "accumulator_t3 constructor failure"
            ):
                target.load_state_dict(source.state_dict())
        # Loading is not a transaction for unrelated parameters or child state.
        # Its failed profile replacement must still preserve ownership and markers.
        after = _snapshot(layer)
        for key in (
            "tree",
            "registrations",
            "observers",
            "dictionaries",
            "profile",
            "full_patch",
        ):
            self.assertEqual(after[key], before[key], key)
        self.assertEqual(layer._dynamic_profile, (2, 2))
        target.load_state_dict(source.state_dict())
        self.assertEqual(layer._dynamic_profile, (2, 4))
        self._calibrate_convert(target, 5)

    def test_registration_failure_rolls_back_initial_and_replacement_profiles(self):
        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                prepared = self._prepare()
                layer = prepared.wrapped
                if initialized:
                    layer.initialize_observation_profile((1, 1, 3, 2, 2))
                    prepared(torch.randn(1, 1, 3, 2, 2))
                before = _snapshot(layer)
                original_add_module = layer.add_module
                attempts = []

                def fail_after_registration(name, module):
                    original_add_module(name, module)
                    attempts.append(name)
                    if name == "conv2d_out_k1":
                        raise RuntimeError("injected registration failure")

                with patch.object(
                    layer, "add_module", side_effect=fail_after_registration
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "injected registration failure"
                    ):
                        if initialized:
                            replacement = copy.deepcopy(layer.get_extra_state())
                            replacement["conv3d_profile"] = (2, 4)
                            layer.set_extra_state(replacement)
                        else:
                            layer.initialize_observation_profile((1, 1, 5, 2, 2))
                self.assertEqual(
                    attempts,
                    [
                        "input_slice_k0",
                        "input_slice_k1",
                        "conv2d_out_k0",
                        "conv2d_out_k1",
                    ],
                )
                self._assert_snapshot(layer, before)
                if initialized:
                    layer.set_extra_state(replacement)
                else:
                    layer.initialize_observation_profile((1, 1, 5, 2, 2))
                self.assertEqual(layer._dynamic_profile, (2, 4))
                self._calibrate_convert(prepared, 5)


if __name__ == "__main__":
    unittest.main()
