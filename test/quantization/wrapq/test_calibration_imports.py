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

"""Runner admission preserves authoritative grids and independent policy flags."""

import copy
import unittest
from typing import cast
from unittest.mock import Mock

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import (
    CollectionStep,
    Observation,
    ObserverBase,
)
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.quantizer import PTQQuantizer
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
    StaticObservationSource,
)


class UnusedGradientObserver(MinMaxObserver):
    def collection_steps(self):
        return (CollectionStep("unused_gradient", requires_grad=True),)


class ImportSites(QuantModuleBase):
    def __init__(self, *observers):
        super().__init__()
        self.sites = torch.nn.ModuleList(observers)

    def _all_observers(self) -> tuple[ObserverBase, ...]:
        return tuple(cast(ObserverBase, observer) for observer in self.sites)

    def observation_sources(self):
        return tuple(
            RuntimeObservationSource(f"delivery_{index}", observer)
            for index, observer in enumerate(self._all_observers())
        )

    def forward(self, x):
        for observer in self._all_observers():
            x = self._fq(x, observer)
        return x


class OptionalImportSites(ImportSites):
    def local_observer_groups(self):
        observers = self._all_observers()
        return {"required": (observers[0],), "optional": observers[1:]}

    def forward(self, x):
        return self._fq(x, self._all_observers()[0])


class SourceFreeImportSites(ImportSites):
    def observation_sources(self):
        return ()


class StaticImportSites(ImportSites):
    def __init__(self, observer):
        super().__init__(observer)
        self.target = torch.nn.Parameter(torch.ones(2, 3))

    def observation_sources(self):
        return (
            StaticObservationSource(
                "target", self._all_observers()[0], self.target_observation
            ),
        )

    def target_observation(self):
        return Observation(self.target, {})


def prepared_import_sites(*observers):
    model = ImportSites(*observers)
    model.enable_calibration()
    setattr(model, "tico_quantizer", PTQQuantizer(PTQConfig()))
    return model


def prepared_linear():
    module = torch.nn.Linear(2, 2).eval()
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[1.0, 2.0], [-1.0, 0.5]]))
        module.bias.zero_()
    return prepare(module, PTQConfig())


def fail_after_forward(model, sample):
    model(sample)
    raise ValueError("injected failure after forward")


class TestCalibrationImports(unittest.TestCase):
    def assert_state_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key, value in left.items():
            if isinstance(value, torch.Tensor):
                self.assertEqual(value.dtype, right[key].dtype, key)
                self.assertTrue(torch.equal(value, right[key]), key)
            elif isinstance(value, dict):
                self.assert_state_equal(value, right[key])
            else:
                self.assertEqual(value, right[key], key)

    def assert_observation_methods_restored(self, observers):
        for observer in observers:
            self.assertNotIn("observe", observer.__dict__)
            self.assertNotIn("observe_shape_only", observer.__dict__)

    def test_failed_linear_retry_with_bypassed_output(self):
        model = prepared_linear()
        x = torch.ones(1, 2)
        observers = tuple(model.wrapped._all_observers())
        handle = model.tico_quantizer
        with self.assertRaisesRegex(RuntimeError, "injected failure after forward"):
            calibrate(model, data_factory=lambda: [x], forward_fn=fail_after_forward)
        self.assert_observation_methods_restored(observers)
        self.assertTrue(model._tico_calibration_failed)

        output = model.wrapped.obs_act_out
        output.disable_fake_quant()
        flags = output.enabled, output.fake_quant_enabled
        self.assertEqual(flags, (True, False))
        report = calibrate(
            model, data_factory=lambda: [x], forward_fn=lambda m, item: m(item)
        )

        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual((output.enabled, output.fake_quant_enabled), flags)
        self.assert_observation_methods_restored(observers)
        self.assertFalse(model._tico_calibration_failed)
        self.assertIs(model.tico_quantizer, handle)
        converted = convert(model)
        self.assertFalse(
            converted.wrapped.obs_act_out.require_frozen().fake_quant_enabled
        )
        self.assertIs(converted.wrapped.obs_act_out.fake_quant(x), x)

    def test_failed_linear_retry_with_all_observers_bypassed_needs_no_data(self):
        model = prepared_linear()
        x = torch.ones(1, 2)
        observers = tuple(model.wrapped._all_observers())
        self.assertEqual(len(observers), 3)
        with self.assertRaisesRegex(RuntimeError, "injected failure after forward"):
            calibrate(model, data_factory=lambda: [x], forward_fn=fail_after_forward)
        self.assert_observation_methods_restored(observers)
        for observer in observers:
            observer.disable_fake_quant()
        # The retry must preserve a disabled collection flag as well as enabled ones.
        model.wrapped.obs_act_out.enabled = False
        flags = [
            (observer.enabled, observer.fake_quant_enabled) for observer in observers
        ]
        data_factory = Mock(side_effect=AssertionError("no data is necessary"))
        forward_fn = Mock(side_effect=AssertionError("no forward is necessary"))

        report = calibrate(model, data_factory=data_factory, forward_fn=forward_fn)

        self.assertEqual(report.runtime_passes, 0)
        data_factory.assert_not_called()
        forward_fn.assert_not_called()
        self.assertEqual([(o.enabled, o.fake_quant_enabled) for o in observers], flags)
        self.assert_observation_methods_restored(observers)
        self.assertFalse(model._tico_calibration_failed)
        converted = convert(model)
        for observer in converted.wrapped._all_observers():
            self.assertFalse(observer.require_frozen().fake_quant_enabled)

    def test_failed_linear_bypass_retry_preserves_authoritative_import(self):
        model = prepared_linear()
        x = torch.ones(1, 2)
        observers = tuple(model.wrapped._all_observers())
        imported = model.wrapped.obs_weight
        imported.disable_fake_quant()
        imported.load_qparams(
            torch.tensor([0.125, 0.25], dtype=torch.bfloat16),
            torch.tensor([3, 7], dtype=torch.int32),
            lock=True,
        )
        state = imported.require_frozen()
        self.assertTrue(state.locked)
        self.assertEqual(state.provenance, "imported")
        assert state.scale is not None
        self.assertEqual(state.scale.dtype, torch.bfloat16)
        self.assertFalse(imported.enabled)
        self.assertFalse(imported.fake_quant_enabled)
        before = copy.deepcopy(imported.state_dict())
        with self.assertRaisesRegex(RuntimeError, "injected failure after forward"):
            calibrate(model, data_factory=lambda: [x], forward_fn=fail_after_forward)
        self.assert_observation_methods_restored(observers)
        self.assert_state_equal(before, imported.state_dict())
        model.wrapped.obs_act_out.disable_fake_quant()

        report = calibrate(
            model, data_factory=lambda: [x], forward_fn=lambda m, item: m(item)
        )

        self.assertEqual(report.runtime_passes, 1)
        self.assert_state_equal(before, imported.state_dict())
        self.assert_observation_methods_restored(observers)
        self.assertFalse(model._tico_calibration_failed)
        converted = convert(model)
        self.assert_state_equal(before, converted.wrapped.obs_weight.state_dict())
        self.assertFalse(
            converted.wrapped.obs_act_out.require_frozen().fake_quant_enabled
        )

    def test_locked_per_tensor_preserves_exact_state_and_skips_unused_grad_plan(self):
        observer = UnusedGradientObserver(name="imported")
        model = prepared_import_sites(observer)
        observer.disable_fake_quant()
        observer.load_qparams(torch.tensor(0.125, dtype=torch.float64), torch.tensor(7))
        before = copy.deepcopy(observer.state_dict())
        data_factory = Mock(side_effect=AssertionError("no replay is necessary"))
        forward_fn = Mock(side_effect=AssertionError("no forward is necessary"))
        handle = model.tico_quantizer

        report = calibrate(model, data_factory=data_factory, forward_fn=forward_fn)

        self.assertEqual(report.runtime_passes, 0)
        data_factory.assert_not_called()
        forward_fn.assert_not_called()
        self.assert_state_equal(before, observer.state_dict())
        self.assertIs(model.tico_quantizer, handle)
        self.assertIs(model._mode, Mode.CALIB)
        state = observer.require_frozen()
        self.assertTrue(state.locked)
        self.assertEqual(state.provenance, "imported")
        self.assertFalse(state.fake_quant_enabled)
        assert state.scale is not None
        self.assertEqual(state.scale.dtype, torch.float64)

    def test_pending_channel_extent_replays_for_shape_without_numerical_collection(
        self,
    ):
        observer = UnusedGradientObserver(
            name="pending_channels", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = prepared_import_sites(observer)
        observer.disable_fake_quant()
        scale = torch.tensor([0.125, 0.5], dtype=torch.bfloat16)
        zp = torch.tensor([3, 9], dtype=torch.int32)
        observer.load_qparams(scale, zp)
        self.assertIsNone(observer._observed_shape)
        self.assertIsNone(observer.frozen_state)
        x = torch.empty(2, 0)
        outputs = []

        report = calibrate(
            model,
            data_factory=lambda: [x],
            forward_fn=lambda m, item: outputs.append(m(item)),
        )

        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(len(outputs), 1)
        self.assertIs(outputs[0], x)
        self.assertFalse(observer.enabled)
        self.assertFalse(observer.fake_quant_enabled)
        self.assertFalse(observer.collection_complete)
        self.assertIsNone(observer.active_collection_step)
        self.assertTrue(torch.isposinf(observer.min_val).all())
        self.assertTrue(torch.isneginf(observer.max_val).all())
        state = observer.derive_candidate()
        self.assertEqual(state.observed_shape, (2, 0))
        assert state.scale is not None and state.zero_point is not None
        self.assertEqual(state.scale.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(state.scale, scale))
        self.assertTrue(torch.equal(state.zero_point, zp))
        self.assertTrue(state.locked)
        self.assertEqual(state.provenance, "imported")
        quantized = convert(model, inplace=False)
        self.assertIs(quantized._mode, Mode.QUANT)
        self.assertIs(model._mode, Mode.CALIB)
        self.assertTrue(hasattr(model, "tico_quantizer"))

    def test_bad_pending_channel_extent_preserves_import_and_blocks_conversion(self):
        observer = MinMaxObserver(
            name="pending_channels", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = prepared_import_sites(observer)
        scale, zp = torch.tensor([0.125, 0.5]), torch.tensor([3, 9])
        observer.load_qparams(scale, zp)
        with self.assertRaisesRegex(RuntimeError, "pending_channels|delivery_0"):
            calibrate(
                model,
                data_factory=lambda: [torch.ones(3, 2)],
                forward_fn=lambda m, item: m(item),
            )
        self.assertIsNone(observer._observed_shape)
        self.assertTrue(torch.equal(observer._cached_scale, scale))
        self.assertTrue(torch.equal(observer._cached_zp, zp))
        self.assertTrue(observer._qparams_locked)
        self.assertFalse(observer.enabled)
        self.assertTrue(hasattr(model, "tico_quantizer"))
        with self.assertRaisesRegex(RuntimeError, "failed .* cycle; call calibrate"):
            convert(model)

    def test_repeated_cycles_replace_unlocked_stats_while_locked_import_is_exact(self):
        estimated, imported = MinMaxObserver(name="estimated"), MinMaxObserver(
            name="grid"
        )
        model = prepared_import_sites(estimated, imported)
        imported.disable_fake_quant()
        imported.load_qparams(torch.tensor(0.25), torch.tensor(5))
        imported_before = copy.deepcopy(imported.state_dict())
        handle = model.tico_quantizer
        first = torch.tensor([-100.0, 200.0])
        second = torch.tensor([-2.0, 3.0])
        calibrate(model, data_factory=lambda: [first], forward_fn=lambda m, x: m(x))
        self.assertEqual(estimated.min_val.item(), -100.0)
        self.assertEqual(estimated.max_val.item(), 200.0)

        report = calibrate(
            model, data_factory=lambda: [second], forward_fn=lambda m, x: m(x)
        )

        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(estimated.min_val.item(), -2.0)
        self.assertEqual(estimated.max_val.item(), 3.0)
        self.assertTrue(estimated.collection_complete)
        self.assert_state_equal(imported_before, imported.state_dict())
        self.assertIs(model.tico_quantizer, handle)
        self.assertIsNone(estimated.frozen_state)
        self.assertFalse(estimated.has_qparams)
        quantized = convert(model, inplace=False)
        self.assertTrue(estimated.collection_complete)
        self.assertIsNone(estimated.frozen_state)
        state = quantized.sites[0].require_frozen()
        self.assertTrue(torch.equal(state.scale, torch.tensor(5.0 / 255)))
        self.assertEqual(quantized.sites[1].require_frozen().provenance, "imported")

    def test_authoritative_per_channel_grid_is_unchanged_during_other_collection(self):
        estimated = MinMaxObserver(name="estimated")
        imported = MinMaxObserver(
            name="imported_channels",
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=0,
        )
        model = prepared_import_sites(estimated, imported)
        imported.observe_shape((2, 3))
        imported.load_qparams(torch.tensor([0.125, 0.5]), torch.tensor([3, 9]))
        before = copy.deepcopy(imported.state_dict())

        calibrate(
            model,
            data_factory=lambda: [torch.tensor([[-2.0, 1.0, 3.0], [4.0, -1.0, 2.0]])],
            forward_fn=lambda m, item: m(item),
        )

        self.assert_state_equal(before, imported.state_dict())
        self.assertTrue(estimated.collection_complete)
        self.assertTrue(imported.require_frozen().locked)

    def test_frozen_channel_import_rejects_runtime_channel_and_rank_changes(self):
        for shape in ((3, 3), (2, 3, 1)):
            with self.subTest(shape=shape):
                estimated = MinMaxObserver(name="estimated")
                imported = MinMaxObserver(
                    name="frozen_channels",
                    qscheme=QScheme.PER_CHANNEL_ASYMM,
                    channel_axis=0,
                )
                model = prepared_import_sites(estimated, imported)
                imported.observe_shape((2, 3))
                imported.disable_fake_quant()
                imported.load_qparams(torch.tensor([0.125, 0.5]), torch.tensor([3, 9]))
                before = copy.deepcopy(imported.state_dict())
                self.assertIsNotNone(imported.frozen_state)

                with self.assertRaisesRegex(RuntimeError, "channel|extent|shape"):
                    calibrate(
                        model,
                        data_factory=lambda: [torch.ones(shape)],
                        forward_fn=lambda m, item: m(item),
                    )

                self.assert_state_equal(before, imported.state_dict())
                self.assertIs(model._mode, Mode.CALIB)
                with self.assertRaises(RuntimeError):
                    convert(model)

    def test_frozen_channel_import_checks_replaced_live_static_parameter(self):
        imported = MinMaxObserver(
            name="frozen_parameter", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = StaticImportSites(imported)
        model.enable_calibration()
        setattr(model, "tico_quantizer", PTQQuantizer(PTQConfig()))
        imported.observe_shape((2, 3))
        imported.load_qparams(torch.tensor([0.125, 0.5]), torch.tensor([3, 9]))
        before = copy.deepcopy(imported.state_dict())
        model.target = torch.nn.Parameter(torch.ones(3, 3))
        factory, callback = Mock(), Mock()

        with self.assertRaisesRegex(
            RuntimeError, "target.*channel|channel|extent|shape"
        ):
            calibrate(model, data_factory=factory, forward_fn=callback)

        factory.assert_not_called()
        callback.assert_not_called()
        self.assert_state_equal(before, imported.state_dict())
        self.assertIsNotNone(imported.frozen_state)
        model.target = torch.nn.Parameter(torch.ones(2, 7))
        report = calibrate(model, data_factory=factory, forward_fn=callback)
        self.assertEqual(report.runtime_passes, 0)
        self.assert_state_equal(before, imported.state_dict())
        self.assertEqual(imported.require_frozen().observed_shape, (2, 3))

    def test_frozen_channel_import_accepts_non_channel_shape_without_replacing_snapshot(
        self,
    ):
        estimated = MinMaxObserver(name="estimated")
        imported = MinMaxObserver(
            name="frozen_channels", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = prepared_import_sites(estimated, imported)
        imported.observe_shape((2, 3))
        imported.load_qparams(torch.tensor([0.125, 0.5]), torch.tensor([3, 9]))
        before = copy.deepcopy(imported.state_dict())

        report = calibrate(
            model,
            data_factory=lambda: [torch.ones(2, 7)],
            forward_fn=lambda m, item: m(item),
        )

        self.assertEqual(report.runtime_passes, 1)
        self.assert_state_equal(before, imported.state_dict())
        self.assertEqual(imported.require_frozen().observed_shape, (2, 3))
        self.assertTrue(estimated.collection_complete)
        convert(model)

    def test_pending_channel_import_requires_shape_even_without_numerical_work(self):
        observer = MinMaxObserver(
            name="pending_channels", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = prepared_import_sites(observer)
        observer.load_qparams(torch.tensor([0.125, 0.5]), torch.tensor([3, 9]))
        before = copy.deepcopy(observer.state_dict())

        with self.assertRaisesRegex(
            RuntimeError, "empty|exhausted|extent|pending_channels"
        ):
            calibrate(
                model, data_factory=lambda: [], forward_fn=lambda m, item: m(item)
            )

        self.assert_state_equal(before, observer.state_dict())
        with self.assertRaisesRegex(RuntimeError, "failed .* cycle; call calibrate"):
            convert(model)

    def test_unlocked_import_participates_in_fresh_estimation(self):
        observer = MinMaxObserver(name="unlocked")
        model = prepared_import_sites(observer)
        observer.load_qparams(torch.tensor(50.0), torch.tensor(5), lock=False)
        self.assertTrue(observer.enabled)
        observer.collect(torch.tensor([-100.0, 100.0]))

        calibrate(
            model,
            data_factory=lambda: [torch.tensor([-1.0, 2.0])],
            forward_fn=lambda m, x: m(x),
        )

        self.assertEqual(observer.min_val.item(), -1.0)
        self.assertEqual(observer.max_val.item(), 2.0)
        self.assertFalse(observer.has_qparams)
        candidate = observer.derive_candidate()
        self.assertEqual(candidate.provenance, "calibrated")
        self.assertFalse(candidate.locked)
        assert candidate.scale is not None
        self.assertTrue(torch.equal(candidate.scale, torch.tensor(3.0 / 255)))

    def test_stateless_and_disabled_bypass_policies_need_no_dataset(self):
        identity = IdentityObserver(name="identity")
        mx = MXObserver(name="mx", axis=-1)
        bypass = MinMaxObserver(name="bypass")
        model = prepared_import_sites(identity, mx, bypass)
        identity.enabled = False
        bypass.enabled = False
        bypass.disable_fake_quant()
        data_factory = Mock(side_effect=AssertionError("no data is necessary"))
        forward_fn = Mock(side_effect=AssertionError("no model call is necessary"))

        report = calibrate(model, data_factory=data_factory, forward_fn=forward_fn)

        self.assertEqual(report.runtime_passes, 0)
        data_factory.assert_not_called()
        forward_fn.assert_not_called()
        self.assertFalse(identity.enabled)
        self.assertFalse(bypass.enabled)
        self.assertFalse(bypass.fake_quant_enabled)
        self.assertIsNone(identity.frozen_state)
        self.assertIsNone(mx.frozen_state)
        converted = convert(model)
        self.assertEqual(converted.sites[0].require_frozen().kind, "identity")
        self.assertEqual(converted.sites[1].require_frozen().kind, "mx")
        self.assertEqual(converted.sites[2].require_frozen().kind, "bypass")

    def test_unvisited_optional_locked_channel_import_remains_unavailable_and_exact(
        self,
    ):
        required = MinMaxObserver(name="required")
        imported = MinMaxObserver(
            name="optional_import", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = OptionalImportSites(required, imported)
        model.enable_calibration()
        setattr(model, "tico_quantizer", PTQQuantizer(PTQConfig()))
        imported.load_qparams(torch.tensor([0.125, 0.5]), torch.tensor([3, 9]))
        before = copy.deepcopy(imported.state_dict())

        report = calibrate(
            model,
            data_factory=lambda: [torch.tensor([-2.0, 3.0])],
            forward_fn=lambda m, item: m(item),
        )

        self.assertEqual(report.runtime_passes, 1)
        imported_report = next(
            site for site in report.sites if site.observer == "sites.1"
        )
        self.assertEqual(imported_report.status, "unavailable")
        self.assert_state_equal(before, imported.state_dict())
        self.assertTrue(required.collection_complete)
        converted = convert(model)
        self.assertFalse(converted.has_capability("optional"))
        self.assertIsNone(imported.frozen_state)
        self.assertTrue(imported._qparams_locked)
        self.assertTrue(torch.equal(imported._cached_scale, torch.tensor([0.125, 0.5])))
        self.assertIsNotNone(required.frozen_state)

    def test_skipped_policies_suppress_numerical_delivery_during_and_after_run(self):
        required = MinMaxObserver(name="required")
        identity = IdentityObserver(name="identity")
        mx = MXObserver(name="mx", axis=-1)
        bypass = MinMaxObserver(name="enabled_bypass")
        disabled_valid = MinMaxObserver(name="disabled_valid")
        model = prepared_import_sites(required, identity, mx, bypass, disabled_valid)
        bypass.disable_fake_quant()
        disabled_valid.collect(torch.tensor([-3.0, 4.0]))
        disabled_valid.enabled = False
        skipped = (identity, mx, bypass, disabled_valid)
        counts = [observer.step_observations for observer in skipped]
        flags = [
            (observer.enabled, observer.fake_quant_enabled) for observer in skipped
        ]
        bounds = [
            (observer.min_val.clone(), observer.max_val.clone())
            for observer in (bypass, disabled_valid)
        ]

        report = calibrate(
            model,
            data_factory=lambda: [torch.tensor([99.0, 100.0])],
            forward_fn=lambda m, x: m(x),
        )
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(
            [site.status for site in report.sites], ["complete"] + ["skipped"] * 4
        )
        self.assertEqual([observer.step_observations for observer in skipped], counts)
        for observer in skipped:
            observer.collect(torch.tensor([-1000.0, 1000.0]))
            observer.observe(Observation(torch.tensor([-2000.0, 2000.0]), {}))
            model._fq(torch.tensor([-3000.0, 3000.0]), observer)
        self.assertEqual([observer.step_observations for observer in skipped], counts)
        self.assertEqual([(o.enabled, o.fake_quant_enabled) for o in skipped], flags)
        for observer, (lower, upper) in zip((bypass, disabled_valid), bounds):
            self.assertTrue(torch.equal(observer.min_val, lower))
            self.assertTrue(torch.equal(observer.max_val, upper))
        converted = convert(model, inplace=False)
        self.assertEqual(
            [observer.require_frozen().kind for observer in converted.sites],
            ["affine", "identity", "mx", "bypass", "affine"],
        )

    def test_frozen_import_post_run_shape_checks_preserve_exact_state_and_counts(self):
        estimated = MinMaxObserver(name="estimated")
        imported = MinMaxObserver(
            name="frozen_channels", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = prepared_import_sites(estimated, imported)
        imported.observe_shape((2, 3))
        imported.disable_fake_quant()
        imported.load_qparams(torch.tensor([0.125, 0.5]), torch.tensor([3, 9]))
        before = copy.deepcopy(imported.state_dict())
        count = imported.step_observations
        calibrate(
            model,
            data_factory=lambda: [torch.ones(2, 3)],
            forward_fn=lambda m, x: m(x),
        )
        for deliver in (
            imported.collect,
            imported.observe_shape_only,
            lambda x: imported.observe(Observation(x, {})),
            lambda x: model._fq(x, imported),
        ):
            deliver(torch.empty(2, 0))
            deliver(torch.ones(2, 7))
            for shape in ((3, 0), (2, 3, 1)):
                with self.assertRaisesRegex(RuntimeError, "channel|extent|shape"):
                    deliver(torch.empty(shape))
        self.assertEqual(imported.step_observations, count)
        self.assert_state_equal(before, imported.state_dict())

    def test_fully_authoritative_extension_needs_no_source_declarations(self):
        observer = MinMaxObserver(name="source_free_import")
        model = SourceFreeImportSites(observer)
        model.enable_calibration()
        setattr(model, "tico_quantizer", PTQQuantizer(PTQConfig()))
        observer.load_qparams(torch.tensor(0.25), torch.tensor(3))
        before = copy.deepcopy(observer.state_dict())
        data_factory = Mock(side_effect=AssertionError("no replay is necessary"))
        forward_fn = Mock(side_effect=AssertionError("no forward is necessary"))

        report = calibrate(model, data_factory=data_factory, forward_fn=forward_fn)

        self.assertEqual(report.runtime_passes, 0)
        data_factory.assert_not_called()
        forward_fn.assert_not_called()
        self.assert_state_equal(before, observer.state_dict())
        self.assertEqual(report.sites[0].sources, ())
        self.assertEqual(report.sites[0].status, "skipped")
        self.assertIs(convert(model)._mode, Mode.QUANT)

    def test_forward_failure_after_import_shape_blocks_conversion_until_fresh_retry(
        self,
    ):
        observer = MinMaxObserver(
            name="pending_channels", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = prepared_import_sites(observer)
        scale, zp = torch.tensor([0.125, 0.5]), torch.tensor([3, 9])
        observer.load_qparams(scale, zp)
        handle = model.tico_quantizer
        x = torch.ones(2, 3)

        def failing_forward(prepared, item):
            prepared(item)
            raise ValueError("failure after shape collection")

        with self.assertRaisesRegex(RuntimeError, "failure after shape collection"):
            calibrate(model, data_factory=lambda: [x], forward_fn=failing_forward)

        self.assertEqual(observer._observed_shape, (2, 3))
        self.assertTrue(torch.equal(observer._cached_scale, scale))
        self.assertTrue(torch.equal(observer._cached_zp, zp))
        self.assertTrue(observer._qparams_locked)
        self.assertFalse(observer.enabled)
        self.assertIs(model.tico_quantizer, handle)
        with self.assertRaisesRegex(RuntimeError, "failed|incomplete|calibrat"):
            convert(model)
        self.assertIs(model._mode, Mode.CALIB)
        self.assertIsNone(observer.frozen_state)

        report = calibrate(
            model, data_factory=lambda: [x], forward_fn=lambda m, item: m(item)
        )

        self.assertEqual(report.runtime_passes, 0)
        converted = convert(model)
        state = converted.sites[0].require_frozen()
        self.assertTrue(torch.equal(state.scale, scale))
        self.assertTrue(torch.equal(state.zero_point, zp))
        self.assertTrue(state.locked)

    def test_frozen_bypass_is_preserved_without_requesting_data(self):
        observer = MinMaxObserver(name="frozen_bypass")
        model = prepared_import_sites(observer)
        observer.disable_fake_quant()
        observer.compute_qparams()
        before = copy.deepcopy(observer.state_dict())
        data_factory = Mock(side_effect=AssertionError("no data is necessary"))
        forward_fn = Mock(side_effect=AssertionError("no forward is necessary"))
        report = calibrate(model, data_factory=data_factory, forward_fn=forward_fn)
        self.assertEqual(report.runtime_passes, 0)
        self.assert_state_equal(before, observer.state_dict())
        data_factory.assert_not_called()
        forward_fn.assert_not_called()
        self.assertEqual(observer.require_frozen().kind, "bypass")
        converted = convert(model, inplace=False)
        self.assertEqual(converted.sites[0].require_frozen().kind, "bypass")
        self.assert_state_equal(before, observer.state_dict())

    def test_invalid_stateless_policy_is_not_hidden_as_optional_no_work(self):
        required = MinMaxObserver(name="required")
        invalid = MXObserver(name="invalid_optional", elem_format="invalid")
        model = OptionalImportSites(required, invalid)
        model.enable_calibration()
        setattr(model, "tico_quantizer", PTQQuantizer(PTQConfig()))
        required.collect(torch.tensor([-10.0, 20.0]))
        before = required.min_val.clone()
        with self.assertRaisesRegex(RuntimeError, "invalid.*MX|MX.*policy"):
            calibrate(model, data_factory=lambda: [], forward_fn=lambda m, x: m(x))
        self.assertTrue(torch.equal(required.min_val, before))
        self.assertIsNone(required.frozen_state)

    def test_disabled_unready_affine_is_not_mistaken_for_authoritative_state(self):
        observer = MinMaxObserver(name="disabled_unready")
        model = prepared_import_sites(observer)
        observer.enabled = False
        with self.assertRaisesRegex(RuntimeError, "disabled_unready|delivery_0"):
            calibrate(model, data_factory=lambda: [], forward_fn=lambda m, x: m(x))
        self.assertFalse(observer.enabled)
        self.assertIsNone(observer.frozen_state)


if __name__ == "__main__":
    unittest.main()
