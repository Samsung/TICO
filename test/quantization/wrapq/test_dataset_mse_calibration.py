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
from unittest.mock import Mock

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, no_quant, PTQConfig
from tico.quantization.wrapq.dtypes import UINT4, UINT8
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.qscheme import QScheme
from torch import nn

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


if __name__ == "__main__":
    unittest.main()
