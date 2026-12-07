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

"""Dataset MSE state through the existing public runner and conversion path."""

import copy
import io
import unittest
from unittest.mock import Mock, patch

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, no_quant, PTQConfig
from tico.quantization.wrapq.dtypes import UINT4, UINT8
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.qscheme import QScheme
from torch import nn

from test.quantization.wrapq.observers.test_dataset_mse import _reference

_CANDIDATE_FIELDS = (
    "candidate_min",
    "candidate_max",
    "candidate_scale",
    "candidate_zp",
)


def _run(model, sample):
    model(sample)


def _observer(**kwargs):
    return DatasetMSEObserver(name="dataset", num_grid=5, search_chunk_size=7, **kwargs)


def _collect(observer, samples):
    for step in observer.collection_steps():
        observer.begin_step(step)
        for sample in samples:
            observer.collect(sample)
        observer.end_step(step)


class TestDatasetMSECalibration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        self.samples = [torch.randn(2, 3), torch.randn(5, 3), torch.randn(1, 3)]

    def _model(self, *, static_only=False):
        config = PTQConfig(
            activation=no_quant() if static_only else affine(UINT8),
            weight=affine(
                UINT4, observer=DatasetMSEObserver, num_grid=5, search_chunk_size=7
            ),
        )
        if not static_only:
            config.set_override(
                "act_in",
                affine(
                    UINT8, observer=DatasetMSEObserver, num_grid=5, search_chunk_size=7
                ),
            )
        return prepare(nn.Linear(3, 2, bias=False).eval(), config)

    def test_two_runtime_passes_share_single_step_and_static_sources(self):
        model = self._model()
        activation, weight, single = (
            model.wrapped.obs_act_in,
            model.wrapped.obs_weight,
            model.wrapped.obs_act_out,
        )
        expected = [model.wrapped.module(sample).detach() for sample in self.samples]
        snapshots = []
        seen_outputs = []
        factory = Mock(side_effect=lambda: iter(self.samples))

        def forward(prepared, sample):
            step = activation.active_collection_step.name
            if step == "candidate_error":
                snapshots.append(
                    tuple(getattr(activation, key).clone() for key in _CANDIDATE_FIELDS)
                )
            seen_outputs.append(prepared(sample).detach().clone())
            self.assertIs(prepared._mode, Mode.CALIB)
            self.assertIsNone(activation.frozen_state)
            self.assertIsNone(weight.frozen_state)

        report = calibrate(model, data_factory=factory, forward_fn=forward)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual([(p.items, p.calls) for p in report.passes], [(3, 3), (3, 3)])
        for index, output in enumerate(seen_outputs):
            torch.testing.assert_close(output, expected[index % 3], rtol=0, atol=0)
        self.assertEqual(len(snapshots), 3)
        for snapshot in snapshots:
            for key, value in zip(_CANDIDATE_FIELDS, snapshot):
                torch.testing.assert_close(
                    getattr(activation, key), value, rtol=0, atol=0
                )
        self.assertEqual(activation.element_count.item(), 24)
        torch.testing.assert_close(
            weight.element_count, torch.full((2,), 3, dtype=torch.int64)
        )
        self.assertEqual(single.step_observations, 3)
        sites = {site.observer: site for site in report.sites}
        self.assertEqual(
            [step.observations for step in sites["wrapped.obs_weight"].steps], [1, 1]
        )
        self.assertEqual(
            [step.observations for step in sites["wrapped.obs_act_in"].steps], [3, 3]
        )
        settled = activation.candidate_sse.clone()
        model(torch.full((2, 3), 99.0))
        torch.testing.assert_close(activation.candidate_sse, settled, rtol=0, atol=0)
        self.assertEqual(activation.element_count.item(), 24)
        convert(model)
        self.assertTrue(activation.require_frozen().scale.numel())
        self.assertTrue(weight.require_frozen().scale.numel())
        frozen_sse = sum(
            (sample.double() - activation.fake_quant(sample).double()).square().sum()
            for sample in self.samples
        )
        torch.testing.assert_close(
            frozen_sse, activation.candidate_sse.min(), rtol=1e-12, atol=1e-12
        )

    def test_static_only_never_iterates_data_or_invokes_forward(self):
        model = self._model(static_only=True)
        factory, forward = Mock(), Mock()
        report = calibrate(model, data_factory=factory, forward_fn=forward)
        factory.assert_not_called()
        forward.assert_not_called()
        self.assertEqual(report.runtime_passes, 0)
        torch.testing.assert_close(
            model.wrapped.obs_weight.element_count,
            torch.full((2,), 3, dtype=torch.int64),
        )
        convert(model)
        self.assertIs(model._mode, Mode.QUANT)

    def test_failed_error_pass_retry_discards_partial_sse_and_candidates(self):
        model = self._model()
        calls = 0

        def fail(prepared, sample):
            nonlocal calls
            prepared(sample)
            calls += 1
            if (
                prepared.wrapped.obs_act_in.active_collection_step.name
                == "candidate_error"
            ):
                raise ValueError("injected Dataset MSE second-pass failure")

        with self.assertRaisesRegex(RuntimeError, "second-pass failure"):
            calibrate(
                model, data_factory=lambda: [torch.full((2, 3), 99.0)], forward_fn=fail
            )
        self.assertEqual(calls, 2)
        self.assertGreater(model.wrapped.obs_act_in.element_count.item(), 0)
        with self.assertRaises(RuntimeError):
            convert(model)
        report = calibrate(
            model, data_factory=lambda: iter(self.samples), forward_fn=_run
        )
        reference = self._model()
        reference.wrapped.module.load_state_dict(model.wrapped.module.state_dict())
        calibrate(reference, data_factory=lambda: iter(self.samples), forward_fn=_run)
        self.assertEqual(report.runtime_passes, 2)
        for key in _CANDIDATE_FIELDS + (
            "candidate_sse",
            "element_count",
            "clip_min_val",
            "clip_max_val",
        ):
            torch.testing.assert_close(
                getattr(model.wrapped.obs_act_in, key),
                getattr(reference.wrapped.obs_act_in, key),
                rtol=0,
                atol=0,
            )
        convert(model)

    def test_locked_imported_dataset_weights_preserve_grid_and_shape_validation(self):
        model = prepare(
            nn.Linear(3, 2, bias=False).eval(),
            PTQConfig(weight=affine(UINT4, observer=DatasetMSEObserver, num_grid=5)),
        )
        weight = model.wrapped.obs_weight
        scale, zp = torch.tensor([0.125, 0.25]), torch.tensor([3, 7], dtype=torch.int)
        weight.load_qparams(scale, zp, lock=True)
        report = calibrate(
            model, data_factory=lambda: iter(self.samples), forward_fn=_run
        )
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(weight.candidate_sse.numel(), 0)
        state = weight.derive_candidate()
        self.assertEqual(state.provenance, "imported")
        self.assertTrue(state.locked)
        torch.testing.assert_close(state.scale, scale, rtol=0, atol=0)
        torch.testing.assert_close(state.zero_point, zp, rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "extent|shape|grid"):
            weight.collect(torch.ones(3, 3))
        convert(model)
        torch.testing.assert_close(weight.require_frozen().scale, scale, rtol=0, atol=0)

    def test_noninplace_conversion_retains_live_statistics_without_checkpoint_restore(
        self,
    ):
        model = self._model()
        calibrate(model, data_factory=lambda: iter(self.samples), forward_fn=_run)
        expected = model.wrapped.obs_act_in.derive_candidate()
        handle = model.tico_quantizer
        converted = convert(model, inplace=False)
        self.assertIs(model.tico_quantizer, handle)
        self.assertIsNone(model.wrapped.obs_act_in.frozen_state)
        self.assertTrue(model.wrapped.obs_act_in.collection_complete)
        self.assertFalse(model.wrapped.obs_act_in._requires_recalibration)
        self.assertIs(model._mode, Mode.CALIB)
        self.assertIs(converted._mode, Mode.QUANT)
        state = converted.wrapped.obs_act_in.require_frozen()
        torch.testing.assert_close(state.scale, expected.scale, rtol=0, atol=0)
        torch.testing.assert_close(
            state.zero_point, expected.zero_point, rtol=0, atol=0
        )
        self.assertIsNot(
            converted.wrapped.obs_act_in.candidate_sse,
            model.wrapped.obs_act_in.candidate_sse,
        )
        self.assertFalse(hasattr(converted, "tico_quantizer"))

    def test_unfrozen_explicit_checkpoints_require_reset_frozen_checkpoints_restore(
        self,
    ):
        samples = [torch.tensor([[-2.0, 0.0, 1.0], [0.25, 0.75, 3.0]])]
        for completed in (False, True):
            for whole_module in (False, True):
                with self.subTest(completed=completed, whole_module=whole_module):
                    observer = _observer(
                        qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
                    )
                    if completed:
                        _collect(observer, samples)
                    else:
                        observer.begin_step("range")
                        observer.collect(samples[0])
                    if whole_module:
                        stream = io.BytesIO()
                        torch.save(observer, stream)
                        stream.seek(0)
                        restored = torch.load(stream, weights_only=False)
                    else:
                        restored = _observer(
                            qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
                        )
                        restored.load_state_dict(copy.deepcopy(observer.state_dict()))
                    with self.assertRaisesRegex(RuntimeError, "reset|recalibrat|fresh"):
                        restored.derive_candidate()
                    restored.reset()
                    _collect(restored, samples)
                    restored.compute_qparams()
                    self.assertIsNotNone(restored.frozen_state)
        frozen = _observer(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0)
        _collect(frozen, samples)
        frozen.compute_qparams()
        restored = _observer(qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0)
        restored.load_state_dict(copy.deepcopy(frozen.state_dict()))
        torch.testing.assert_close(
            restored.fake_quant(samples[0]),
            frozen.fake_quant(samples[0]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(
            restored.require_frozen().policy, frozen.require_frozen().policy
        )
        self.assertFalse(restored.enabled)


@unittest.skipUnless(
    torch.cuda.is_available(), "CUDA device required for collection device alignment"
)
class TestDatasetMSECUDACalibration(unittest.TestCase):
    def _assert_collection_device(self, observer, device):
        for name in ("min_val", "max_val") + observer._SEARCH_BUFFERS:
            self.assertEqual(getattr(observer, name).device, device, name)
        self.assertEqual(observer.candidate_sse.dtype, torch.float64)
        self.assertEqual(observer.element_count.dtype, torch.int64)

    def _check_public_device_calibration(self, device):
        torch.manual_seed(45)
        floating = nn.Sequential(nn.Linear(3, 2, bias=False)).eval().to(device)
        config = PTQConfig(
            activation=affine(
                UINT8, observer=DatasetMSEObserver, num_grid=4, search_chunk_size=2
            ),
            weight=affine(
                UINT4, observer=DatasetMSEObserver, num_grid=4, search_chunk_size=2
            ),
        )
        # The model is already on the requested GPU. No prepared.to() call should
        # be necessary for newly constructed observer statistics to follow it.
        prepared = prepare(floating, config)
        observers = [
            obs for obs in prepared.modules() if isinstance(obs, DatasetMSEObserver)
        ]
        self.assertEqual(len(observers), 3)
        self.assertTrue(all(obs.min_val.device.type == "cpu" for obs in observers))
        samples = [
            torch.tensor([[-2.0, 0.3, 0.9], [0.25, 0.8, 3.0]], device=device),
            torch.tensor([[-0.6, 1.3, 5.0]], device=device),
        ]
        observations: dict[int, list[torch.Tensor]] = {id(obs): [] for obs in observers}
        previous_counts = {id(obs): 0 for obs in observers}
        dtype_casts = []
        original_score = DatasetMSEObserver._accumulate_error
        original_to = torch.Tensor.to

        def dtype_only_to(tensor, *args, **kwargs):
            self.assertIsNone(kwargs.get("device"), "device transfer inside scoring")
            if args:
                self.assertIsInstance(
                    args[0], torch.dtype, "device transfer inside scoring"
                )
            result = original_to(tensor, *args, **kwargs)
            self.assertEqual(result.device, tensor.device)
            dtype_casts.append((tensor.dtype, result.dtype))
            return result

        def score(observer, values):
            self._assert_collection_device(observer, values.device)
            before_sse = observer.candidate_sse.clone()
            before_grid = tuple(
                getattr(observer, name).clone() for name in _CANDIDATE_FIELDS
            )
            self.assertTrue(
                bool((observer.element_count == previous_counts[id(observer)]).all())
            )
            observations[id(observer)].append(values.detach().clone())
            # Catch explicit device arguments even when they happen to target
            # the current GPU. Only numeric dtype casts belong in this loop.
            with patch.object(torch.Tensor, "to", new=dtype_only_to):
                original_score(observer, values)
            self._assert_collection_device(observer, values.device)
            self.assertTrue(bool((observer.candidate_sse >= before_sse).all()))
            channels = (
                values.shape[observer.channel_axis]
                if observer.channel_axis is not None
                else 1
            )
            previous_counts[id(observer)] += values.numel() // channels
            self.assertTrue(
                bool((observer.element_count == previous_counts[id(observer)]).all())
            )
            for name, expected in zip(_CANDIDATE_FIELDS, before_grid):
                torch.testing.assert_close(
                    getattr(observer, name), expected, rtol=0, atol=0
                )

        with patch.object(DatasetMSEObserver, "_accumulate_error", new=score):
            report = calibrate(
                prepared, data_factory=lambda: iter(samples), forward_fn=_run
            )
        self.assertEqual(report.runtime_passes, 2)
        self.assertTrue(dtype_casts)
        self.assertTrue(any(target == torch.float64 for _source, target in dtype_casts))
        references = {}
        for observer in observers:
            self._assert_collection_device(observer, device)
            values = torch.cat(observations[id(observer)], dim=0)
            expected = _reference(
                values, observer.dtype, observer.qscheme, observer.channel_axis, grid=4
            )
            references[id(observer)] = (values, expected)
            for name, reference in zip(
                _CANDIDATE_FIELDS + ("candidate_sse",), expected
            ):
                torch.testing.assert_close(
                    getattr(observer, name), reference, rtol=1e-6, atol=1e-12
                )
        convert(prepared)
        for observer in observers:
            values, (_lower, _upper, scales, zps, errors) = references[id(observer)]
            state = observer.require_frozen()
            assert state.scale is not None and state.zero_point is not None
            self.assertEqual(state.scale.device, device)
            self.assertEqual(state.zero_point.device, device)
            winner = errors.argmin(dim=1, keepdim=True)
            torch.testing.assert_close(
                state.scale, scales.gather(1, winner).squeeze(1), rtol=1e-6, atol=0
            )
            torch.testing.assert_close(
                state.zero_point, zps.gather(1, winner).squeeze(1), rtol=0, atol=0
            )
            residual = values.double() - observer.fake_quant(values).double()
            actual_sse = (
                residual.square().sum()
                if observer.channel_axis is None
                else residual.square().sum(dim=1)
            )
            torch.testing.assert_close(
                actual_sse.reshape(-1), errors.min(1).values, rtol=1e-6, atol=1e-12
            )
        with torch.no_grad():
            self.assertEqual(prepared(samples[0]).device, device)

    def test_public_prepare_cuda_zero_without_prepared_device_move(self):
        self._check_public_device_calibration(torch.device("cuda", 0))

    @unittest.skipUnless(
        torch.cuda.device_count() >= 2,
        "A second CUDA device is required to validate cuda:1 placement",
    )
    def test_public_prepare_nondefault_cuda_without_prepared_device_move(self):
        with torch.cuda.device(0):
            self._check_public_device_calibration(torch.device("cuda", 1))

    def test_observation_device_migration_and_reset_preserve_statistics(self):
        device = torch.device("cuda", 0)
        samples = [
            torch.tensor([[-2.0, 0.3, 0.9], [0.25, 0.8, 3.0]]),
            torch.tensor([[-0.6, 1.3, 5.0]]),
        ]
        observer = DatasetMSEObserver(
            name="migrating", dtype=UINT4, num_grid=4, search_chunk_size=2
        )
        observer.begin_step("range")
        observer.collect(samples[0])
        observer.collect(samples[1].to(device))
        self._assert_collection_device(observer, device)
        observer.end_step("range")
        fixed = tuple(
            getattr(observer, name).cpu().clone() for name in _CANDIDATE_FIELDS
        )
        observer.begin_step("candidate_error")
        observer.collect(samples[0].to(device))
        partial = observer.candidate_sse.cpu().clone()
        observer.to(device="cpu", dtype=torch.bfloat16)
        self._assert_collection_device(observer, torch.device("cpu"))
        torch.testing.assert_close(observer.candidate_sse, partial, rtol=0, atol=0)
        observer.to(device)
        observer.collect(samples[1])
        self._assert_collection_device(observer, torch.device("cpu"))
        self.assertEqual(observer.element_count.item(), 9)
        self.assertTrue(bool((observer.candidate_sse >= partial).all()))
        for name, expected in zip(_CANDIDATE_FIELDS, fixed):
            torch.testing.assert_close(
                getattr(observer, name), expected, rtol=0, atol=0
            )
        observer.end_step("candidate_error")
        _lower, _upper, _scale, _zp, expected_sse = _reference(
            torch.cat(samples), grid=4
        )
        torch.testing.assert_close(
            observer.candidate_sse, expected_sse, rtol=1e-6, atol=1e-12
        )
        names = ("min_val", "max_val", *observer._SEARCH_BUFFERS)
        completed = {name: getattr(observer, name).clone() for name in names}
        observer.to(device=device, dtype=torch.float16)
        self._assert_collection_device(observer, device)
        for name, expected in completed.items():
            torch.testing.assert_close(
                getattr(observer, name).cpu(), expected, rtol=0, atol=0
            )
        observer.reset()
        self._assert_collection_device(observer, device)
        self.assertFalse(observer.collection_complete)
        self.assertEqual(observer.min_val.ndim, 0)
        self.assertTrue(torch.isposinf(observer.min_val))
        for name in observer._SEARCH_BUFFERS:
            self.assertEqual(getattr(observer, name).numel(), 0, name)


if __name__ == "__main__":
    unittest.main()
