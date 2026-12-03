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

"""OCTAV uses the ordinary runner, transactional conversion and checkpoint contract."""

import copy
import io
import unittest
from unittest.mock import Mock

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, no_quant, PTQConfig
from tico.quantization.wrapq.dtypes import INT4, UINT4
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver
from tico.quantization.wrapq.qscheme import QScheme
from torch import nn


def _run(model, sample):
    model(sample)


def _observer(**kwargs):
    return MSEOCTAVObserver(name="octav", dtype=INT4, num_bins=32, **kwargs)


def _collect(observer, samples):
    for step in observer.collection_steps():
        observer.begin_step(step)
        for sample in samples:
            observer.collect(sample)
        observer.end_step(step)


class TestOCTAVCalibration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(82)
        self.samples = [torch.randn(2, 3), torch.randn(5, 3), torch.randn(1, 3)]

    def _model(self, *, static_only=False):
        config = PTQConfig(
            activation=no_quant() if static_only else affine(UINT4),
            weight=affine(INT4, observer=MSEOCTAVObserver, num_bins=32),
        )
        if not static_only:
            config.set_override(
                "act_in", affine(INT4, observer=MSEOCTAVObserver, num_bins=32)
            )
            config.set_override(
                "act_out", affine(UINT4, observer=DatasetMSEObserver, num_grid=4)
            )
        return prepare(nn.Linear(3, 2, bias=False).eval(), config)

    def test_mixed_observers_share_two_passes_and_static_replay(self):
        prepared = self._model()
        original = [prepared.wrapped.module(sample).detach() for sample in self.samples]
        factory = Mock(side_effect=lambda: iter(self.samples))
        outputs = []

        def forward(model, sample):
            outputs.append(model(sample).detach().clone())
            self.assertIsNone(model.wrapped.obs_act_in.frozen_state)
            self.assertIsNone(model.wrapped.obs_weight.frozen_state)

        report = calibrate(prepared, data_factory=factory, forward_fn=forward)
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual(factory.call_count, 2)
        for index, value in enumerate(outputs):
            torch.testing.assert_close(
                value, original[index % len(original)], rtol=0, atol=0
            )
        sites = {site.observer: site for site in report.sites}
        self.assertEqual(
            [step.observations for step in sites["wrapped.obs_act_in"].steps], [3, 3]
        )
        self.assertEqual(
            [step.observations for step in sites["wrapped.obs_weight"].steps], [1, 1]
        )
        activation = prepared.wrapped.obs_act_in
        self.assertEqual(activation.hist_count.sum().item(), 24)
        before = {name: value.clone() for name, value in activation.named_buffers()}
        prepared(torch.full((1, 3), 100.0))
        for name, value in activation.named_buffers():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        converted = convert(prepared, inplace=False)
        self.assertIsNone(activation.frozen_state)
        self.assertIsNot(converted.wrapped.obs_act_in.hist_sum, activation.hist_sum)
        self.assertTrue(converted.wrapped.obs_act_in.require_frozen().scale.numel())

    def test_single_step_observers_finish_without_duplicate_collection(self):
        config = PTQConfig(activation=affine(UINT4), weight=affine(INT4))
        config.set_override(
            "0.act_in", affine(INT4, observer=MSEOCTAVObserver, num_bins=32)
        )
        prepared = prepare(
            nn.Sequential(
                nn.Linear(3, 3, bias=False), nn.Linear(3, 2, bias=False)
            ).eval(),
            config,
        )
        report = calibrate(
            prepared, data_factory=lambda: iter(self.samples), forward_fn=_run
        )
        self.assertEqual(report.runtime_passes, 2)
        single = prepared[1].wrapped.obs_act_in
        self.assertEqual(single.step_observations, len(self.samples))
        self.assertEqual(single.collection_steps(), single.collection_plan())
        convert(prepared)

    def test_static_only_does_not_open_dataset(self):
        prepared = self._model(static_only=True)
        factory, forward = Mock(), Mock()
        report = calibrate(prepared, data_factory=factory, forward_fn=forward)
        factory.assert_not_called()
        forward.assert_not_called()
        self.assertEqual(report.runtime_passes, 0)
        self.assertEqual(prepared.wrapped.obs_weight.hist_count.sum().item(), 6)
        convert(prepared)

    def test_failure_retry_and_repeated_calibration_start_fresh(self):
        prepared = self._model()

        def fail(model, sample):
            model(sample)
            if model.wrapped.obs_act_in.active_collection_step.name == "histogram":
                raise ValueError("injected histogram failure")

        with self.assertRaisesRegex(RuntimeError, "injected histogram failure"):
            calibrate(
                prepared, data_factory=lambda: iter(self.samples), forward_fn=fail
            )
        with self.assertRaises(RuntimeError):
            convert(prepared)
        calibrate(prepared, data_factory=lambda: iter(self.samples), forward_fn=_run)
        first = {
            name: value.clone()
            for name, value in prepared.wrapped.obs_act_in.named_buffers()
        }
        calibrate(prepared, data_factory=lambda: iter(self.samples), forward_fn=_run)
        for name, value in prepared.wrapped.obs_act_in.named_buffers():
            torch.testing.assert_close(value, first[name], rtol=0, atol=0)
        convert(prepared)

    def test_locked_imported_weight_grid_needs_no_histogram(self):
        prepared = self._model(static_only=True)
        observer = prepared.wrapped.obs_weight
        scales = torch.tensor([0.125, 0.25])
        zps = torch.zeros(2, dtype=torch.int)
        observer.load_qparams(scales, zps, lock=True)
        factory, forward = Mock(), Mock()
        report = calibrate(prepared, data_factory=factory, forward_fn=forward)
        self.assertEqual(report.runtime_passes, 0)
        self.assertEqual(observer.hist_count.numel(), 0)
        factory.assert_not_called()
        forward.assert_not_called()
        state = observer.derive_candidate()
        self.assertTrue(state.locked)
        self.assertEqual(state.provenance, "imported")
        torch.testing.assert_close(state.scale, scales, rtol=0, atol=0)
        torch.testing.assert_close(state.zero_point, zps, rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "extent|shape|grid"):
            observer.collect(torch.ones(3, 3))
        convert(prepared)
        torch.testing.assert_close(
            observer.require_frozen().scale, scales, rtol=0, atol=0
        )

    def test_llama_recipe_selector_replays_prefill_decode_and_converts(self):
        from tico.quantization.recipes.debug.cpu_fixtures import fixture_context

        ctx = fixture_context("llama")
        stage = dict(
            ctx.cfg["pipeline"][0],
            activation={
                "kind": "affine",
                "dtype": "int8",
                "observer": "mse_octav",
                "num_bins": 64,
            },
            decode_calibration_steps=2,
        )
        config = ctx.adapter.build_ptq_config(ctx, stage)
        prepared = prepare(ctx.model, config)
        report = ctx.adapter.calibrate_prepared_model(ctx, prepared, stage)
        self.assertEqual(report.runtime_passes, 2)
        observers = [
            obs
            for obs in prepared.modules()
            if isinstance(obs, MSEOCTAVObserver) and obs.collection_complete
        ]
        self.assertTrue(observers)
        self.assertTrue(all(obs.hist_count.sum() > 0 for obs in observers))
        self.assertTrue(all(obs.frozen_state is None for obs in observers))
        convert(prepared)
        for observer in observers:
            scale = observer.require_frozen().scale
            assert scale is not None
            self.assertEqual(scale.numel(), 1)
        with torch.no_grad():
            output = prepared(input_ids=ctx.calibration_inputs[0], use_cache=True)
        self.assertTrue(torch.isfinite(output.logits).all())

    def test_checkpoint_and_deepcopy_contract(self):
        samples = [torch.tensor([[-2.0, 0.0, 1.0], [0.25, 0.75, 3.0]])]
        kwargs = dict(qscheme=QScheme.PER_CHANNEL_SYMM, channel_axis=0)
        for complete in (False, True):
            observer = _observer(**kwargs)
            if complete:
                _collect(observer, samples)
                copied = copy.deepcopy(observer)
                torch.testing.assert_close(
                    copied.derive_candidate().scale,
                    observer.derive_candidate().scale,
                    rtol=0,
                    atol=0,
                )
            else:
                observer.begin_step("range")
                observer.collect(samples[0])
            for whole_module in (False, True):
                with self.subTest(complete=complete, whole_module=whole_module):
                    if whole_module:
                        stream = io.BytesIO()
                        torch.save(observer, stream)
                        stream.seek(0)
                        restored = torch.load(stream, weights_only=False)
                    else:
                        restored = _observer(**kwargs)
                        restored.load_state_dict(copy.deepcopy(observer.state_dict()))
                    with self.assertRaisesRegex(RuntimeError, "reset|recalibrat|fresh"):
                        restored.derive_candidate()
                    restored.reset()
                    _collect(restored, samples)
                    restored.compute_qparams()
        observer = _observer(**kwargs)
        _collect(observer, samples)
        observer.compute_qparams()
        restored = _observer(**kwargs)
        restored.load_state_dict(copy.deepcopy(observer.state_dict()))
        self.assertFalse(restored.enabled)
        torch.testing.assert_close(
            restored.fake_quant(samples[0]),
            observer.fake_quant(samples[0]),
            rtol=0,
            atol=0,
        )
