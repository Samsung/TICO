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

"""Conv3d profile materialization and public collection scheduling contracts."""

import copy
import unittest
from typing import Any
from unittest.mock import Mock

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.wrapq.dtypes import UINT8
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.wrappers.nn.quant_conv3d_decomposed import (
    QuantConv3dDecomposed,
)
from tico.quantization.wrapq.wrappers.quant_module_base import StaticObservationSource
from torch import nn


def _config(observer=MinMaxObserver):
    kwargs: dict[str, Any] = (
        {"num_grid": 4, "search_chunk_size": 3}
        if observer is DatasetMSEObserver
        else {}
    )
    spec = affine(UINT8, observer=observer, **kwargs)
    return PTQConfig(activation=spec, weight=spec)


def _run(model, sample):
    return model(sample)


def _inventory(wrapper):
    return tuple((name, id(observer)) for name, observer in wrapper.named_observers())


class TwoConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(2, 2, (2, 1, 1)), nn.ReLU())
        self.head = nn.Conv3d(2, 3, (3, 1, 1))

    def forward(self, x):
        return self.head(self.stem(x))


class TestConv3dCalibration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(135)

    def test_profile_initialization_does_not_execute_or_observe(self):
        model = prepare(nn.Conv3d(2, 2, (2, 1, 1)).eval(), _config())
        wrapper = model.wrapped
        forward = Mock(side_effect=AssertionError("shape initialization ran forward"))
        handle = wrapper.register_forward_pre_hook(forward)
        static_range = wrapper.obs_weight.min_val.clone()
        wrapper.initialize_observation_profile((1, 2, 4, 2, 2))
        handle.remove()
        forward.assert_not_called()
        self.assertEqual(wrapper._dynamic_profile, (2, 3))
        self.assertEqual(len(tuple(wrapper.named_observers())), 10)
        self.assertFalse(wrapper.module.training)
        torch.testing.assert_close(
            wrapper.obs_weight.min_val, static_range, rtol=0, atol=0
        )
        for name, observer in wrapper.named_observers():
            if name != "weight":
                self.assertIsNone(observer._observed_shape)
                self.assertTrue(torch.isposinf(observer.min_val).all(), name)
        inventory = _inventory(wrapper)
        wrapper.initialize_observation_profile((3, 2, 4, 5, 6))
        self.assertEqual(_inventory(wrapper), inventory)
        self.assertEqual(
            {source.observer for source in wrapper.observation_sources()},
            {observer for _, observer in wrapper.named_observers()},
        )
        for name, observer in wrapper.named_observers():
            self.assertTrue(
                any(child is observer for child in wrapper.children()), name
            )

    def test_uninitialized_runner_rejects_before_reading_samples(self):
        model = prepare(nn.Conv3d(2, 2, (2, 1, 1)), _config())
        factory, forward = Mock(), Mock()
        with self.assertRaisesRegex(RuntimeError, "initialize_observation_profile"):
            calibrate(model, data_factory=factory, forward_fn=forward)
        factory.assert_not_called()
        forward.assert_not_called()

    def test_runner_numerical_execution_for_supported_conv3d_geometry(self):
        cases: list[tuple[dict[str, Any], tuple[int, ...]]] = [
            ({}, (1, 2, 4, 3, 3)),
            ({}, (2, 4, 3, 3)),
            ({"groups": 2}, (2, 2, 4, 3, 3)),
            ({"padding": "same"}, (1, 2, 4, 3, 3)),
            ({"padding": "valid"}, (2, 4, 3, 3)),
            ({"padding": 1, "padding_mode": "reflect"}, (1, 2, 4, 3, 3)),
            ({"padding": 1, "padding_mode": "replicate"}, (2, 4, 3, 3)),
            ({"padding": 1, "padding_mode": "circular"}, (1, 2, 4, 3, 3)),
            ({"dilation": (2, 1, 1), "stride": (2, 1, 1)}, (1, 2, 5, 3, 3)),
            ({"kernel_size": (2, 2, 2), "stride": (2, 2, 2)}, (1, 2, 2, 2, 2)),
            ({"kernel_size": (2, 2, 2), "stride": (2, 2, 2)}, (2, 2, 2, 2)),
        ]
        for options, shape in cases:
            with self.subTest(options=options, shape=shape):
                options = {"kernel_size": (2, 1, 1), **options}
                floating = nn.Conv3d(2, 2, **options).eval()
                samples = [torch.randn(shape), torch.randn(shape)]
                prepared = prepare(copy.deepcopy(floating), _config())
                wrapper = prepared.wrapped
                wrapper.initialize_observation_profile(shape)
                inventory = _inventory(wrapper)
                observed_outputs = []

                def forward(model, sample):
                    observed_outputs.append(model(sample))
                    self.assertEqual(_inventory(wrapper), inventory)

                report = calibrate(
                    prepared, data_factory=lambda: iter(samples), forward_fn=forward
                )
                self.assertEqual(report.runtime_passes, 1)
                self.assertEqual([(p.items, p.calls) for p in report.passes], [(2, 2)])
                for sample, actual in zip(samples, observed_outputs):
                    torch.testing.assert_close(
                        actual, floating(sample), rtol=1e-6, atol=1e-6
                    )
                self.assertEqual(wrapper.obs_act_in._observed_shape, shape)
                self.assertEqual(
                    wrapper.obs_act_out._observed_shape,
                    tuple(floating(samples[-1]).shape),
                )
                convert(prepared)
                output = prepared(samples[0])
                self.assertEqual(output.shape, floating(samples[0]).shape)
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(_inventory(wrapper), inventory)
                for _, observer in wrapper.named_observers():
                    self.assertIsNotNone(observer.frozen_state)

    def test_multistep_delivers_every_intermediate_and_static_weight_once(self):
        prepared = prepare(
            nn.Conv3d(2, 2, (3, 1, 1)).eval(), _config(DatasetMSEObserver)
        )
        wrapper = prepared.wrapped
        samples = [torch.randn(1, 2, 4, 2, 2), torch.randn(2, 2, 4, 3, 2)]
        wrapper.initialize_observation_profile(samples[0].shape)
        inventory = _inventory(wrapper)
        factory = Mock(side_effect=lambda: iter(samples))
        calls = []

        def forward(model, sample):
            self.assertEqual(_inventory(wrapper), inventory)
            calls.append(sample)
            model(sample)
            self.assertEqual(_inventory(wrapper), inventory)

        report = calibrate(prepared, data_factory=factory, forward_fn=forward)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(len(calls), 4)
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual([(p.items, p.calls) for p in report.passes], [(2, 2), (2, 2)])
        reports = {site.observer.rsplit(".", 1)[-1]: site for site in report.sites}
        for name, observer in wrapper.named_observers():
            registration = next(
                key for key, value in wrapper.named_modules() if value is observer
            )
            site = reports[registration]
            if name == "weight":
                expected = 1
                self.assertEqual(site.sources, ("static",))
                self.assertTrue(all(step.pass_index is None for step in site.steps))
            elif name.startswith(("input_slice_", "conv2d_out_", "accumulator_")):
                expected = len(samples) * 2
            else:
                expected = len(samples)
            self.assertEqual(
                [step.name for step in site.steps], ["range", "candidate_error"]
            )
            self.assertEqual(
                [step.observations for step in site.steps], [expected, expected], name
            )
        convert(prepared)
        self.assertEqual(prepared(samples[0]).shape, (1, 2, 2, 2, 2))

    def test_full_patch_multistep_profile_has_only_boundary_and_weight_sites(self):
        prepared = prepare(
            nn.Conv3d(2, 2, (2, 2, 2), stride=(2, 2, 2)).eval(),
            _config(DatasetMSEObserver),
        )
        wrapper = prepared.wrapped
        samples = [torch.randn(2, 2, 2, 2), torch.randn(2, 2, 2, 2)]
        wrapper.initialize_observation_profile(samples[0].shape)
        inventory = _inventory(wrapper)
        self.assertEqual(
            [name for name, _ in inventory], ["weight", "act_in", "act_out"]
        )
        report = calibrate(
            prepared, data_factory=lambda: iter(samples), forward_fn=_run
        )
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual(len(report.sites), 3)
        self.assertEqual(_inventory(wrapper), inventory)
        for site in report.sites:
            count = 1 if site.sources == ("static",) else 2
            self.assertEqual([step.observations for step in site.steps], [count, count])
        convert(prepared)
        self.assertEqual(prepared(samples[0]).shape, (2, 1, 1, 1))

    def test_manual_and_runner_statistics_and_quantization_match_exactly(self):
        for observer_type in (MinMaxObserver, EMAObserver, DatasetMSEObserver):
            with self.subTest(observer=observer_type.__name__):
                floating = nn.Conv3d(2, 2, (3, 1, 1)).eval()
                samples = [torch.randn(1, 2, 4, 2, 2), torch.randn(2, 2, 4, 3, 2)]
                runner = prepare(copy.deepcopy(floating), _config(observer_type))
                manual = prepare(copy.deepcopy(floating), _config(observer_type))
                runner.wrapped.initialize_observation_profile(samples[0].shape)
                manual.wrapped.initialize_observation_profile(samples[0].shape)
                calibrate(runner, data_factory=lambda: iter(samples), forward_fn=_run)
                wrapper = manual.wrapped
                observers = list(wrapper._all_observers())
                if observer_type is DatasetMSEObserver:
                    for observer in observers:
                        observer.start_collection_cycle()
                    for index in range(2):
                        for observer in observers:
                            observer.begin_step(observer.collection_plan()[index])
                        for source in wrapper.observation_sources():
                            if isinstance(source, StaticObservationSource):
                                source.observer.observe(source.resolve())
                        for sample in samples:
                            manual(sample)
                        for observer in observers:
                            observer.end_step(observer.collection_plan()[index])
                else:
                    for sample in samples:
                        manual(sample)
                self.assertEqual(
                    [name for name, _ in runner.wrapped.named_observers()],
                    [name for name, _ in wrapper.named_observers()],
                )
                for (name, expected), (_, actual) in zip(
                    runner.wrapped.named_observers(), wrapper.named_observers()
                ):
                    self.assertEqual(
                        actual._observed_shape, expected._observed_shape, name
                    )
                    for field in ("min_val", "max_val"):
                        torch.testing.assert_close(
                            getattr(actual, field),
                            getattr(expected, field),
                            rtol=0,
                            atol=0,
                            msg=name,
                        )
                convert(runner)
                convert(manual)
                for (name, expected), (_, actual) in zip(
                    runner.wrapped.named_observers(), wrapper.named_observers()
                ):
                    torch.testing.assert_close(
                        actual.require_frozen().scale,
                        expected.require_frozen().scale,
                        rtol=0,
                        atol=0,
                        msg=name,
                    )
                    torch.testing.assert_close(
                        actual.require_frozen().zero_point,
                        expected.require_frozen().zero_point,
                        rtol=0,
                        atol=0,
                        msg=name,
                    )
                for sample in samples:
                    torch.testing.assert_close(
                        manual(sample), runner(sample), rtol=0, atol=0
                    )

    def test_multiple_nested_profiles_and_configuration_paths(self):
        floating = TwoConvModel().eval()
        config = _config()
        config.strict_wrap = False
        config.set_override(
            "stem.0.input_slice_k0", affine(UINT8, observer=EMAObserver, momentum=0.7)
        )
        prepared = prepare(copy.deepcopy(floating), config)
        wrappers = [
            module
            for module in prepared.modules()
            if isinstance(module, QuantConv3dDecomposed)
        ]
        self.assertEqual(len(wrappers), 2)
        wrappers[0].initialize_observation_profile((1, 2, 5, 2, 2))
        wrappers[1].initialize_observation_profile((1, 2, 4, 2, 2))
        self.assertEqual(
            [module._dynamic_profile for module in wrappers], [(2, 4), (3, 2)]
        )
        self.assertIsInstance(wrappers[0]._input_slice_obs[0], EMAObserver)
        self.assertEqual(wrappers[0]._input_slice_obs[0].momentum, 0.7)
        inventories = [_inventory(wrapper) for wrapper in wrappers]
        samples = [torch.randn(1, 2, 5, 2, 2), torch.randn(2, 2, 5, 3, 2)]
        outputs = []
        report = calibrate(
            prepared,
            data_factory=lambda: iter(samples),
            forward_fn=lambda model, sample: outputs.append(model(sample)),
        )
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual([_inventory(wrapper) for wrapper in wrappers], inventories)
        for sample, output in zip(samples, outputs):
            torch.testing.assert_close(output, floating(sample), rtol=1e-6, atol=1e-6)
        convert(prepared)
        self.assertTrue(all(wrapper._mode is Mode.QUANT for wrapper in wrappers))
        self.assertEqual(prepared(samples[0]).shape, (1, 3, 2, 2, 2))

    def test_legacy_manual_calibration_materializes_on_first_forward(self):
        prepared = prepare(nn.Conv3d(2, 2, (2, 1, 1)).eval(), _config())
        wrapper = prepared.wrapped
        self.assertIsNone(wrapper._dynamic_profile)
        sample = torch.randn(1, 2, 3, 2, 2)
        prepared(sample)
        self.assertEqual(wrapper._dynamic_profile, (2, 2))
        convert(prepared)
        self.assertEqual(prepared(sample).shape, (1, 2, 2, 2, 2))


if __name__ == "__main__":
    unittest.main()
