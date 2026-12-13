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

"""Conv3d observation profiles keep ownership and checkpoint grids stable."""

import copy
import io
import unittest

import torch
from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, no_quant, PTQConfig
from tico.quantization.wrapq.dtypes import UINT8
from tico.quantization.wrapq.lifecycle import enable_calibration
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.nn.quant_conv3d_decomposed import (
    QuantConv3dDecomposed,
)
from torch import nn


def _forward(model, sample):
    return model(sample)


def _inventory(layer):
    return tuple((name, id(observer)) for name, observer in layer.named_observers())


class TestConv3dProfileState(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)

    @staticmethod
    def _prepare(*, temporal_kernel=2, stride=1, config=None):
        module = nn.Conv3d(1, 2, (temporal_kernel, 2, 2), stride=stride).eval()
        return prepare(module, config or PTQConfig(), inplace=False)

    @staticmethod
    def _run(prepared, samples):
        return calibrate(
            prepared, data_factory=lambda: iter(samples), forward_fn=_forward
        )

    def _assert_same_frozen(self, source, restored, sample):
        source_sites = dict(source.named_observers())
        restored_sites = dict(restored.named_observers())
        self.assertEqual(source_sites.keys(), restored_sites.keys())
        for name, observer in source_sites.items():
            before = observer.require_frozen()
            after = restored_sites[name].require_frozen()
            self.assertEqual(before.policy, after.policy)
            self.assertEqual(before.observed_shape, after.observed_shape)
            self.assertEqual(before.provenance, after.provenance)
            self.assertEqual(before.locked, after.locked)
            torch.testing.assert_close(before.scale, after.scale, rtol=0, atol=0)
            torch.testing.assert_close(
                before.zero_point, after.zero_point, rtol=0, atol=0
            )
        torch.testing.assert_close(source(sample), restored(sample), rtol=0, atol=0)

    def test_initialization_is_shape_only_and_preserves_existing_imports(self):
        prepared = self._prepare(stride=(2, 1, 1))
        layer = prepared.wrapped
        weight_minimum = layer.obs_weight.min_val.clone()
        weight_maximum = layer.obs_weight.max_val.clone()
        layer.initialize_observation_profile((1, 1, 4, 3, 3))
        inventory = _inventory(layer)
        for name, observer in layer.named_observers():
            if name != "weight":
                self.assertIsNone(observer._observed_shape)
                self.assertTrue(torch.isposinf(observer.min_val).all())
                self.assertTrue(torch.isneginf(observer.max_val).all())
        observer = layer._acc_obs[0]
        observer.load_qparams(torch.tensor(0.125), torch.tensor(7), lock=True)
        before = observer.require_frozen()
        layer.initialize_observation_profile((3, 1, 5, 4, 3))
        self.assertEqual(_inventory(layer), inventory)
        after = observer.require_frozen()
        torch.testing.assert_close(before.scale, after.scale, rtol=0, atol=0)
        torch.testing.assert_close(before.zero_point, after.zero_point, rtol=0, atol=0)
        self.assertTrue(after.locked)
        self.assertEqual(after.provenance, "imported")
        torch.testing.assert_close(
            layer.obs_weight.min_val, weight_minimum, rtol=0, atol=0
        )
        torch.testing.assert_close(
            layer.obs_weight.max_val, weight_maximum, rtol=0, atol=0
        )

    def test_invalid_initial_geometry_leaves_inventory_and_statistics_unchanged(self):
        prepared = self._prepare()
        layer = prepared.wrapped
        inventory = _inventory(layer)
        for shape, exception, message in (
            ((1, 2, 3), ValueError, "4 or 5"),
            ((1, 1, 0, 3, 3), ValueError, "positive"),
            ((1, 2, 4, 3, 3), RuntimeError, "Channels mismatch"),
            ((1, 1, 1, 3, 3), RuntimeError, "output size is too small"),
        ):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(exception, message):
                    layer.initialize_observation_profile(shape)
                self.assertEqual(_inventory(layer), inventory)
                self.assertIsNone(layer.obs_act_in._observed_shape)
                self.assertIsNone(layer.obs_act_out._observed_shape)
                self.assertIsNone(layer._dynamic_profile)

    def test_same_inventory_allows_batch_spatial_and_stride_temporal_changes(self):
        prepared = self._prepare(stride=(2, 1, 1))
        layer = prepared.wrapped
        samples = [
            torch.randn(1, 1, 4, 3, 3),
            torch.randn(2, 1, 5, 4, 3),
            torch.randn(1, 4, 3, 4),
        ]
        layer.initialize_observation_profile(samples[0].shape)
        inventory = _inventory(layer)
        self.assertEqual(layer._dynamic_profile, (2, 2))
        report = self._run(prepared, samples)
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(_inventory(layer), inventory)
        quantized = convert(prepared)
        for sample in samples:
            expected_shape = layer.module(sample).shape
            self.assertEqual(quantized(sample).shape, expected_shape)
            self.assertTrue(torch.isfinite(quantized(sample)).all())
        self.assertEqual(_inventory(layer), inventory)

    def test_unit_temporal_kernel_allows_new_output_extent(self):
        prepared = self._prepare(temporal_kernel=1)
        layer = prepared.wrapped
        samples = [torch.randn(1, 1, 3, 3, 3), torch.randn(1, 1, 5, 3, 3)]
        layer.initialize_observation_profile(samples[0].shape)
        inventory = _inventory(layer)
        self.assertEqual(layer._acc_obs, {})
        self._run(prepared, samples)
        quantized = convert(prepared)
        self.assertEqual(quantized(samples[1]).shape, (1, 2, 5, 2, 2))
        self.assertEqual(_inventory(layer), inventory)

    def test_incompatible_profile_fails_before_observing_or_creating_sites(self):
        sample = torch.randn(1, 1, 4, 3, 3)
        incompatible = torch.randn(1, 1, 5, 3, 3)
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                prepared = self._prepare()
                layer = prepared.wrapped
                layer.initialize_observation_profile(sample.shape)
                self._run(prepared, [sample])
                if frozen:
                    prepared = convert(prepared)
                inventory = _inventory(layer)
                before = {
                    name: (observer.min_val.clone(), observer.max_val.clone())
                    for name, observer in layer.named_observers()
                }
                with self.assertRaisesRegex(
                    RuntimeError, "profile.*recalibrat|recalibrat.*profile"
                ):
                    prepared(incompatible)
                self.assertEqual(_inventory(layer), inventory)
                for name, observer in layer.named_observers():
                    torch.testing.assert_close(
                        observer.min_val, before[name][0], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        observer.max_val, before[name][1], rtol=0, atol=0
                    )

    def test_general_and_full_patch_profiles_cannot_switch_execution_paths(self):
        special = torch.randn(1, 1, 2, 2, 2)
        general = torch.randn(1, 1, 2, 3, 3)
        for first, other in ((special, general), (general, special)):
            with self.subTest(first_shape=first.shape):
                prepared = self._prepare(stride=2)
                layer = prepared.wrapped
                layer.initialize_observation_profile(first.shape)
                self._run(prepared, [first])
                quantized = convert(prepared)
                inventory = _inventory(layer)
                with self.assertRaisesRegex(RuntimeError, "profile|full.patch"):
                    quantized(other)
                self.assertEqual(_inventory(layer), inventory)

    def test_explicit_reset_supports_recalibration_with_a_new_profile(self):
        prepared = self._prepare(stride=2)
        layer = prepared.wrapped
        first = torch.randn(1, 1, 4, 3, 3)
        second = torch.randn(1, 1, 2, 2, 2)
        layer.initialize_observation_profile(first.shape)
        first_inventory = _inventory(layer)
        self._run(prepared, [first])
        convert(prepared, inplace=False)
        enable_calibration(prepared)
        self.assertIs(layer._mode, Mode.CALIB)
        self.assertEqual(layer._acc_obs, {})
        layer.initialize_observation_profile(second.shape)
        self.assertNotEqual(_inventory(layer), first_inventory)
        report = self._run(prepared, [second])
        self.assertEqual(report.runtime_passes, 1)
        quantized = convert(prepared)
        self.assertEqual(quantized(second).shape, (1, 2, 1, 1, 1))
        self.assertEqual(layer._input_slice_obs, {})
        self.assertEqual(layer._conv2d_obs, {})
        self.assertEqual(layer._acc_obs, {})

    def test_imported_weight_and_intermediate_grids_remain_authoritative(self):
        prepared = self._prepare()
        layer = prepared.wrapped
        sample = torch.randn(1, 1, 4, 3, 3)
        layer.initialize_observation_profile(sample.shape)
        imports = {}
        for name, observer in layer.named_observers():
            if name in ("act_in", "act_out"):
                continue
            scale = (
                torch.tensor([0.125, 0.25]) if name == "weight" else torch.tensor(0.125)
            )
            zero_point = torch.full_like(scale, 7, dtype=torch.int)
            observer.load_qparams(scale, zero_point, lock=True)
            imports[name] = scale, zero_point
        inventory = _inventory(layer)
        report = self._run(prepared, [sample, sample * 2])
        self.assertEqual(report.runtime_passes, 1)
        statuses = {site.observer: site.status for site in report.sites}
        for name in imports:
            attribute = f"obs_{name}" if name == "weight" else name
            self.assertEqual(statuses[f"wrapped.{attribute}"], "skipped")
        quantized = convert(prepared)
        for name, observer in layer.named_observers():
            if name in imports:
                scale, zero_point = imports[name]
                frozen = observer.require_frozen()
                self.assertTrue(frozen.locked)
                self.assertEqual(frozen.provenance, "imported")
                torch.testing.assert_close(frozen.scale, scale, rtol=0, atol=0)
                torch.testing.assert_close(
                    frozen.zero_point, zero_point, rtol=0, atol=0
                )
        self.assertTrue(torch.isfinite(quantized(sample)).all())
        self.assertEqual(_inventory(layer), inventory)

    def test_state_dict_restores_profile_before_intermediate_child_state(self):
        for special in (False, True):
            with self.subTest(special=special):
                prepared = self._prepare(stride=2)
                sample = torch.randn(
                    1, 1, 2 if special else 4, 2 if special else 3, 2 if special else 3
                )
                prepared.wrapped.initialize_observation_profile(sample.shape)
                self._run(prepared, [sample])
                source = convert(prepared)
                restored = self._prepare(stride=2)
                self.assertEqual(restored.wrapped._input_slice_obs, {})
                result = restored.load_state_dict(copy.deepcopy(source.state_dict()))
                self.assertEqual(result.missing_keys, [])
                self.assertEqual(result.unexpected_keys, [])
                self.assertEqual(
                    restored.wrapped._dynamic_profile, source.wrapped._dynamic_profile
                )
                for observers in (
                    restored.wrapped._input_slice_obs,
                    restored.wrapped._conv2d_obs,
                    restored.wrapped._acc_obs,
                ):
                    for observer in observers.values():
                        self.assertIs(
                            getattr(restored.wrapped, observer.name), observer
                        )
                self._assert_same_frozen(source, restored, sample)

    def test_legacy_profile_metadata_remains_loadable(self):
        for special in (False, True):
            with self.subTest(special=special):
                prepared = self._prepare(stride=2)
                sample = torch.randn(
                    1, 1, 2 if special else 4, 2 if special else 3, 2 if special else 3
                )
                prepared.wrapped.initialize_observation_profile(sample.shape)
                self._run(prepared, [sample])
                source = convert(prepared)
                state = copy.deepcopy(source.state_dict())
                # Supported checkpoints predating profile initialization store
                # only the existing optional (kT, T_out) tuple.
                state["wrapped._extra_state"].pop("conv3d_full_patch", None)
                restored = self._prepare(stride=2)
                restored.load_state_dict(state)
                self._assert_same_frozen(source, restored, sample)

                # Whole-module checkpoints bypass constructors and set_extra_state.
                # Historical frozen full-patch objects have no marker attribute.
                del source.wrapped._full_patch_profile
                stream = io.BytesIO()
                torch.save(source, stream)
                stream.seek(0)
                whole = torch.load(stream, weights_only=False)
                self._assert_same_frozen(source, whole, sample)

    def test_legacy_manual_calibration_checkpoints_freeze_without_another_forward(self):
        for special in (False, True):
            with self.subTest(special=special):
                source = self._prepare(stride=2).wrapped
                sample = torch.randn(
                    1, 1, 2 if special else 4, 2 if special else 3, 2 if special else 3
                )
                # This is the supported legacy manual workflow, before freeze.
                source(sample)
                expected = copy.deepcopy(source)
                expected.freeze_qparams()
                state = copy.deepcopy(source.state_dict())
                state["_extra_state"].pop("conv3d_full_patch", None)
                restored = QuantConv3dDecomposed(copy.deepcopy(source.module))
                restored.load_state_dict(state)
                restored.freeze_qparams()
                self._assert_same_frozen(expected, restored, sample)

                del source._full_patch_profile
                stream = io.BytesIO()
                torch.save(source, stream)
                stream.seek(0)
                for whole in (
                    torch.load(stream, weights_only=False),
                    copy.deepcopy(source),
                ):
                    whole.freeze_qparams()
                    self._assert_same_frozen(expected, whole, sample)

    def test_full_module_serialization_and_deepcopy_preserve_profile_ownership(self):
        for special in (False, True):
            with self.subTest(special=special):
                prepared = self._prepare(stride=2)
                sample = torch.randn(
                    1, 1, 2 if special else 4, 2 if special else 3, 2 if special else 3
                )
                prepared.wrapped.initialize_observation_profile(sample.shape)
                self._run(prepared, [sample])
                source = convert(prepared)
                stream = io.BytesIO()
                torch.save(source, stream)
                stream.seek(0)
                for restored in (
                    torch.load(stream, weights_only=False),
                    copy.deepcopy(source),
                ):
                    self.assertIsNot(restored.wrapped, source.wrapped)
                    self._assert_same_frozen(source, restored, sample)
                    for observers in (
                        restored.wrapped._input_slice_obs,
                        restored.wrapped._conv2d_obs,
                        restored.wrapped._acc_obs,
                    ):
                        for observer in observers.values():
                            self.assertIs(
                                getattr(restored.wrapped, observer.name), observer
                            )

    def test_legacy_full_module_flag_is_ignored_after_serialization_and_deepcopy(self):
        for special in (False, True):
            prepared = self._prepare(stride=2)
            sample = torch.randn(
                1, 1, 2 if special else 4, 2 if special else 3, 2 if special else 3
            )
            prepared.wrapped.initialize_observation_profile(sample.shape)
            self._run(prepared, [sample])
            source = convert(prepared)
            expected_profile = source.wrapped._dynamic_profile
            expected_names = tuple(name for name, _ in source.named_observers())
            for legacy_flag in (False, True):
                with self.subTest(special=special, legacy_flag=legacy_flag):
                    # Historical whole-module checkpoints retain this obsolete
                    # field. Its value must not override the owned profile/sites.
                    source.wrapped._dynamic_obs_calibrated = legacy_flag
                    stream = io.BytesIO()
                    torch.save(source, stream)
                    stream.seek(0)
                    for restored in (
                        torch.load(stream, weights_only=False),
                        copy.deepcopy(source),
                    ):
                        self.assertEqual(
                            restored.wrapped._dynamic_obs_calibrated, legacy_flag
                        )
                        self.assertEqual(
                            restored.wrapped._dynamic_profile, expected_profile
                        )
                        self.assertEqual(
                            tuple(name for name, _ in restored.named_observers()),
                            expected_names,
                        )
                        self._assert_same_frozen(source, restored, sample)
                        for observers in (
                            restored.wrapped._input_slice_obs,
                            restored.wrapped._conv2d_obs,
                            restored.wrapped._acc_obs,
                        ):
                            for observer in observers.values():
                                self.assertIs(
                                    getattr(restored.wrapped, observer.name), observer
                                )

    def test_boundary_per_channel_axes_and_native_shapes_survive_restore(self):
        for unbatched in (False, True):
            with self.subTest(unbatched=unbatched):
                spec = affine(UINT8, qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-4)
                config = PTQConfig(overrides={"act_in": spec, "act_out": spec})
                prepared = self._prepare(config=config)
                sample = torch.randn((1, 4, 3, 3) if unbatched else (2, 1, 4, 3, 3))
                layer = prepared.wrapped
                layer.initialize_observation_profile(sample.shape)
                self._run(prepared, [sample])
                source = convert(prepared)
                self.assertEqual(layer.obs_act_in.channel_axis, -4)
                self.assertEqual(layer.obs_act_out.channel_axis, -4)
                self.assertEqual(
                    layer.obs_act_in.require_frozen().observed_shape,
                    tuple(sample.shape),
                )
                self.assertEqual(
                    layer.obs_act_out.require_frozen().observed_shape,
                    tuple(layer.module(sample).shape),
                )
                restored = self._prepare(config=config)
                restored.load_state_dict(copy.deepcopy(source.state_dict()))
                self._assert_same_frozen(source, restored, sample)

    def test_legacy_frozen_full_patch_without_boundary_geometry(self):
        config = PTQConfig(activation=no_quant(), weight=no_quant())
        source = self._prepare(stride=2, config=config)
        sample = torch.randn(1, 1, 2, 2, 2)
        source.wrapped.initialize_observation_profile(sample.shape)
        convert(source)
        self.assertIsNone(source.wrapped.obs_act_in._observed_shape)
        legacy = copy.deepcopy(source.state_dict())
        legacy["wrapped._extra_state"].pop("conv3d_full_patch")
        restored = self._prepare(stride=2, config=config)
        restored.load_state_dict(legacy)
        torch.testing.assert_close(restored(sample), source(sample), rtol=0, atol=0)
        del source.wrapped._full_patch_profile
        cloned = copy.deepcopy(source)
        torch.testing.assert_close(cloned(sample), restored(sample), rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "profile.*recalibrat"):
            restored(torch.randn(1, 1, 2, 3, 3))

    def test_legacy_manual_full_patch_profile_survives_runner_statistics_reset(self):
        sample = torch.randn(1, 1, 2, 2, 2)
        general = torch.randn(1, 1, 2, 3, 3)
        source = self._prepare(stride=2)
        source(sample)
        legacy = copy.deepcopy(source.state_dict())
        legacy["wrapped._extra_state"].pop("conv3d_full_patch")
        for explicit, incompatible in ((False, False), (True, False), (False, True)):
            with self.subTest(explicit=explicit, incompatible=incompatible):
                restored = self._prepare(stride=2)
                restored.load_state_dict(legacy)
                layer = restored.wrapped
                inventory = _inventory(layer)
                if explicit:
                    layer.initialize_observation_profile(sample.shape)
                    self.assertTrue(layer._full_patch_profile)
                if incompatible:
                    with self.assertRaisesRegex(RuntimeError, "observation profile"):
                        self._run(restored, [general])
                else:
                    report = self._run(restored, [sample])
                    self.assertEqual(report.runtime_passes, 1)
                    self.assertTrue(layer._full_patch_profile)
                    convert(restored)
                    self.assertEqual(restored(sample).shape, (1, 2, 1, 1, 1))
                self.assertEqual(_inventory(layer), inventory)


if __name__ == "__main__":
    unittest.main()
