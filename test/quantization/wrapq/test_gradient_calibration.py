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

"""Gradient runner preflight, pass scheduling, public lifecycle and loss failures."""

import copy
import unittest
from typing import Any
from unittest.mock import Mock, patch

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.wrapq import calibration
from tico.quantization.wrapq.dtypes import INT16, UINT8
from tico.quantization.wrapq.observers.base import CollectionStep
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.quant_module_base import RuntimeObservationSource
from torch import nn

from test.quantization.wrapq.test_calibration import (
    prepared_fixture,
    RuntimeWrapper,
    StaticWrapper,
    ThreeStepObserver,
)


class GradientMinMax(MinMaxObserver):
    """Use a two-pass plan without depending on OCTAV numerical implementation."""

    def reset(self):
        super().reset()
        self.gradient_mass = 0.0

    def collection_steps(self):
        return (CollectionStep("range"), CollectionStep("gradient", requires_grad=True))

    def _observe(self, observation):
        step = self.active_collection_step
        assert step is not None
        if step.requires_grad:
            self.gradient_mass += observation.gradient.abs().double().sum().item()
        self._update_stats(observation.tensor)


class GradientWrapper(RuntimeWrapper):
    def observation_sources(self):
        return (RuntimeObservationSource("input", self.obs, supports_grad=True),)

    def forward(self, x):
        return self._fq(x, self.obs, site="input") * 2


def _model():
    return prepared_fixture(GradientWrapper(GradientMinMax(name="gradient")))


class GradientCalibrationTest(unittest.TestCase):
    def test_range_no_grad_gradient_under_outer_no_grad_and_no_ordinary_loss(self):
        model = _model()
        modes, losses = [], []

        def forward(prepared, sample):
            modes.append(torch.is_grad_enabled())
            return prepared(sample)

        def loss(outputs, sample):
            losses.append(torch.is_grad_enabled())
            return outputs.sum()

        with torch.no_grad():
            report = calibrate(
                model,
                data_factory=lambda: [torch.tensor([-1.0, 2.0])],
                forward_fn=forward,
                loss_fn=loss,
            )
        self.assertEqual(modes, [False, True])
        self.assertEqual(losses, [True])
        self.assertEqual(model.obs.gradient_mass, 4.0)
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual([s.observations for s in report.sites[0].steps], [1, 1])
        ordinary = prepared_fixture(RuntimeWrapper())
        unused_loss = Mock(side_effect=AssertionError("ordinary loss called"))
        calibrate(
            ordinary,
            data_factory=lambda: [torch.ones(2)],
            forward_fn=lambda m, x: m(x),
            loss_fn=unused_loss,
        )
        unused_loss.assert_not_called()

    def test_mixed_plan_enables_grad_only_for_the_current_active_steps(self):
        class DetachedThreeStep(ThreeStepObserver):
            def _update_stats(self, x):
                if x.requires_grad or x.grad_fn is not None:
                    raise AssertionError("ordinary observer received a graph")
                super()._update_stats(x)

        ordinary = DetachedThreeStep(name="ordinary")
        weighted = GradientMinMax(name="weighted")
        model = prepared_fixture(
            nn.Sequential(RuntimeWrapper(ordinary), GradientWrapper(weighted))
        )
        modes = []
        loss = Mock(side_effect=lambda output, _: output.sum())

        def forward(prepared, sample):
            modes.append(torch.is_grad_enabled())
            return prepared(sample)

        report = calibrate(
            model,
            data_factory=lambda: [torch.tensor([-1.0, 2.0])],
            forward_fn=forward,
            loss_fn=loss,
        )
        self.assertEqual(modes, [False, True, False])
        self.assertEqual(loss.call_count, 1)
        self.assertEqual(ordinary.updates, 3)
        self.assertEqual(weighted.gradient_mass, 4)
        self.assertEqual(report.runtime_passes, 3)

    def test_missing_loss_inference_and_callbacks_fail_before_reset_or_data(self):
        for options, context, pattern in (
            ({}, torch.no_grad(), "loss_fn"),
            ({"loss_fn": 2}, torch.no_grad(), "loss_fn"),
            (
                {"loss_fn": lambda y, _: y.sum()},
                torch.inference_mode(),
                "inference_mode",
            ),
            ({"forward_fn": None}, torch.no_grad(), "callable"),
            ({"data_factory": None}, torch.no_grad(), "callable"),
        ):
            with self.subTest(options=options, pattern=pattern):
                model = _model()
                factory = Mock()
                kwargs: dict[str, Any] = dict(
                    data_factory=factory, forward_fn=lambda m, x: m(x)
                )
                kwargs.update(options)
                with patch.object(model.obs, "reset", wraps=model.obs.reset) as reset:
                    with (
                        context,
                        self.assertRaisesRegex((RuntimeError, TypeError), pattern),
                    ):
                        calibrate(model, **kwargs)
                    reset.assert_not_called()
                factory.assert_not_called()
                self.assertFalse(hasattr(model, "_tico_calibration_failed"))

    def test_static_mixed_unsupported_runtime_and_per_channel_fail_preflight(self):
        for kind in ("static", "mixed", "runtime", "channel"):
            with self.subTest(kind=kind):
                if kind in ("static", "mixed"):
                    model = prepared_fixture(StaticWrapper())
                    model.obs = GradientMinMax(name="parameter")
                    if kind == "mixed":
                        original = model.observation_sources
                        model.observation_sources = lambda: original() + (
                            RuntimeObservationSource(
                                "runtime", model.obs, supports_grad=True
                            ),
                        )
                elif kind == "runtime":
                    model = prepared_fixture(
                        RuntimeWrapper(GradientMinMax(name="unsupported"))
                    )
                else:
                    model = prepared_fixture(
                        GradientWrapper(
                            GradientMinMax(
                                name="channel",
                                qscheme=QScheme.PER_CHANNEL_ASYMM,
                                channel_axis=0,
                            )
                        )
                    )
                factory = Mock()
                with patch.object(model.obs, "reset", wraps=model.obs.reset) as reset:
                    with self.assertRaisesRegex(
                        RuntimeError, "unsupported|per-channel"
                    ):
                        calibrate(
                            model,
                            data_factory=factory,
                            forward_fn=lambda m, x: m(x),
                            loss_fn=lambda y, _: y.sum(),
                        )
                    reset.assert_not_called()
                factory.assert_not_called()

    def test_invalid_losses_invalidate_then_retry_without_session_state(self):
        losses: tuple[tuple[Any, str], ...] = (
            (lambda y, _: None, "scalar"),
            (lambda y, _: y, "scalar"),
            (lambda y, _: y.sum().long(), "floating"),
            (lambda y, _: y.sum().to(torch.complex64), "real"),
            (lambda y, _: y.sum() * float("nan"), "non-finite"),
            (lambda y, _: y.sum().detach(), "detached"),
            (lambda y, _: torch.ones((), requires_grad=True), "disconnected"),
        )
        for loss, pattern in losses:
            with self.subTest(pattern=pattern):
                model = _model()
                with self.assertRaisesRegex(RuntimeError, pattern) as caught:
                    calibrate(
                        model,
                        data_factory=lambda: [torch.ones(2)],
                        forward_fn=lambda m, x: m(x),
                        loss_fn=loss,
                    )
                self.assertIn("pass 2", str(caught.exception))
                self.assertIn("input", str(caught.exception))
                self.assertIsNone(calibration._gradient_session.get())
                self.assertFalse(model.obs.collection_complete)
                with self.assertRaises(RuntimeError):
                    convert(model)
                calibrate(
                    model,
                    data_factory=lambda: [torch.ones(2)],
                    forward_fn=lambda m, x: m(x),
                    loss_fn=lambda y, _: y.sum(),
                )
                self.assertEqual(model.obs.gradient_mass, 4.0)
                convert(model)

    def test_disabled_ready_and_authoritative_gradient_plan_needs_no_loss(self):
        model = _model()
        calibrate(
            model,
            data_factory=lambda: [torch.ones(2)],
            forward_fn=lambda m, x: m(x),
            loss_fn=lambda y, _: y.sum(),
        )
        model.obs.enabled = False
        factory, callback = Mock(), Mock()
        report = calibrate(model, data_factory=factory, forward_fn=callback)
        self.assertEqual(report.runtime_passes, 0)
        factory.assert_not_called()
        model.obs.compute_qparams()
        report = calibrate(model, data_factory=factory, forward_fn=callback)
        self.assertEqual(report.runtime_passes, 0)
        factory.assert_not_called()
        callback.assert_not_called()

    def test_zero_gradient_is_valid_and_no_grad_delivery_is_actionable(self):
        model = _model()
        calibrate(
            model,
            data_factory=lambda: [torch.ones(2)],
            forward_fn=lambda m, x: m(x),
            loss_fn=lambda y, _: (y * 0).sum(),
        )
        self.assertEqual(model.obs.gradient_mass, 0)
        model = _model()

        def no_grad_forward(prepared, sample):
            with torch.no_grad():
                return prepared(sample)

        with self.assertRaisesRegex(RuntimeError, "no-grad"):
            calibrate(
                model,
                data_factory=lambda: [torch.ones(2)],
                forward_fn=no_grad_forward,
                loss_fn=lambda y, _: y.sum(),
            )
        self.assertIsNone(calibration._gradient_session.get())


class GradientPublicLinearTest(unittest.TestCase):
    def test_gradient_activations_preserve_imported_locked_weight_grid(self):
        from tico.quantization.wrapq.observers.mse_grad_octav import (
            MSEGradOCTAVObserver,
        )

        model = prepare(
            nn.Linear(2, 2),
            PTQConfig(
                activation=affine(
                    INT16,
                    observer=MSEGradOCTAVObserver,
                    experimental=True,
                    num_bins=32,
                )
            ),
        )
        weight = model.wrapped.obs_weight
        scales = torch.tensor([0.125, 0.25], dtype=torch.float32)
        zero_points = torch.tensor([3, 7], dtype=torch.int32)
        weight.load_qparams(scales, zero_points, lock=True)
        scale_buffer, zp_buffer = weight._cached_scale, weight._cached_zp
        calls = []

        def forward(prepared, sample):
            calls.append(torch.is_grad_enabled())
            self.assertIs(weight._cached_scale, scale_buffer)
            self.assertIs(weight._cached_zp, zp_buffer)
            return prepared(sample)

        with (
            patch.object(weight, "reset", wraps=weight.reset) as reset,
            patch.object(weight, "_update_stats", wraps=weight._update_stats) as update,
        ):
            report = calibrate(
                model,
                data_factory=lambda: [torch.tensor([[-1.0, 2.0]])] * 2,
                forward_fn=forward,
                loss_fn=lambda outputs, _: outputs.square().sum(),
            )
            reset.assert_not_called()
            update.assert_not_called()
        self.assertEqual(calls, [False, False, True, True])
        self.assertTrue(any(site.status == "skipped" for site in report.sites))
        convert(model)
        state = weight.require_frozen()
        self.assertTrue(state.locked)
        self.assertEqual(state.provenance, "imported")
        torch.testing.assert_close(state.scale, scales, rtol=0, atol=0)
        torch.testing.assert_close(state.zero_point, zero_points, rtol=0, atol=0)

    def test_real_linear_lifecycle_frozen_parameters_tokens_and_checkpoint(self):
        from tico.quantization.wrapq.observers.mse_grad_octav import (
            MSEGradOCTAVObserver,
        )

        torch.manual_seed(9)
        table = torch.randn(7, 3)
        tokens = torch.tensor([[1, 2], [3, 4]])
        for dtype, qscheme in (
            (UINT8, QScheme.PER_TENSOR_ASYMM),
            (INT16, QScheme.PER_TENSOR_SYMM),
            (INT16, QScheme.PER_TENSOR_ASYMM),
        ):
            with self.subTest(dtype=dtype, qscheme=qscheme):
                activation = affine(
                    dtype,
                    observer=MSEGradOCTAVObserver,
                    experimental=True,
                    num_bins=32,
                    qscheme=qscheme,
                )
                # Explicit sites preserve an asymmetric signed grid under the
                # existing wrapper policy, whose role default prefers symmetry.
                config = PTQConfig(
                    activation=activation,
                    overrides={"act_in": activation, "act_out": activation},
                )
                linear = nn.Linear(3, 2)
                for parameter in linear.parameters():
                    parameter.requires_grad_(False)
                prepared = prepare(linear, config)
                self.assertEqual(prepared.wrapped.obs_act_in.qscheme, qscheme)
                self.assertEqual(prepared.wrapped.obs_act_out.qscheme, qscheme)
                loaded = copy.deepcopy(prepared)
                prepared.train()
                flags = [module.training for module in prepared.modules()]
                before = []
                for parameter in prepared.parameters():
                    parameter.grad = torch.full_like(parameter, 7)
                    before.append(
                        (
                            parameter,
                            parameter.detach().clone(),
                            parameter.grad,
                            parameter.grad.clone(),
                        )
                    )

                def forward(model, sample):
                    return model(torch.nn.functional.embedding(sample, table))

                report = calibrate(
                    prepared,
                    data_factory=lambda: [tokens],
                    forward_fn=forward,
                    loss_fn=lambda output, _: output.square().sum(),
                )
                self.assertEqual(report.runtime_passes, 2)
                self.assertEqual(
                    flags, [module.training for module in prepared.modules()]
                )
                for parameter, value, gradient, grad_value in before:
                    self.assertFalse(parameter.requires_grad)
                    self.assertIs(parameter.grad, gradient)
                    torch.testing.assert_close(parameter, value, rtol=0, atol=0)
                    torch.testing.assert_close(
                        parameter.grad, grad_value, rtol=0, atol=0
                    )
                self.assertFalse(tokens.requires_grad)
                self.assertIsNone(tokens.grad)
                converted = convert(prepared)
                loaded.load_state_dict(copy.deepcopy(converted.state_dict()))
                torch.testing.assert_close(
                    forward(loaded, tokens), forward(converted, tokens), rtol=0, atol=0
                )
                for observer in converted.modules():
                    if isinstance(observer, MSEGradOCTAVObserver):
                        state = observer.require_frozen()
                        assert state.scale is not None
                        assert state.zero_point is not None
                        self.assertEqual(state.scale.numel(), 1)
                        self.assertEqual(state.zero_point.numel(), 1)
                        self.assertTrue(torch.isfinite(state.scale).all())


if __name__ == "__main__":
    unittest.main()
