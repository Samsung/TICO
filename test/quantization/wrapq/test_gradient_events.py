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

"""Per-execution gradient boundaries, connectivity, and callback lifetime."""

import gc
import unittest
import weakref
from unittest.mock import Mock, patch

import torch

from tico.quantization import convert
from tico.quantization.wrapq.calibration import run_calibration
from tico.quantization.wrapq.lifecycle import enable_calibration, freeze_qparams
from tico.quantization.wrapq.observers.base import CollectionStep
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
)
from torch import nn
from torch.utils.checkpoint import checkpoint

from test.quantization.wrapq.test_calibration import prepared_fixture


class RecordingGradientObserver(MinMaxObserver):
    def collection_steps(self):
        return (CollectionStep("gradient", requires_grad=True),)

    def reset(self):
        super().reset()
        self.pairs = []

    def _observe(self, observation):
        if getattr(self, "fail_delivery", False):
            raise ValueError("injected gradient delivery failure")
        activation, gradient = observation.tensor, observation.gradient
        assert gradient is not None
        assert not activation.requires_grad and activation.grad_fn is None
        assert not gradient.requires_grad and gradient.grad_fn is None
        self.pairs.append((activation.clone(), gradient.clone()))
        self._update_stats(activation)


class _FailBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, gradient):
        raise ValueError("injected autograd failure")


class GradientSites(QuantModuleBase):
    def __init__(self, operation="single"):
        super().__init__()
        self.obs = RecordingGradientObserver(name="activation")
        self.operation = operation
        self.boundaries = []

    def _all_observers(self):
        return (self.obs,)

    def observation_sources(self):
        sites = (
            ("left", "right")
            if self.operation in ("reuse", "chain")
            else ("activation",)
        )
        return tuple(
            RuntimeObservationSource(site, self.obs, supports_grad=True)
            for site in sites
        )

    def _boundary(self, x, site="activation"):
        value = self._fq(x, self.obs, site=site)
        self.boundaries.append(weakref.ref(value))
        return value

    def forward(self, x):
        if self.operation == "reuse":
            return self._boundary(x, "left") + 3 * self._boundary(x, "right")
        if self.operation == "chain":
            a = self._boundary(x, "left")
            b = self._boundary(3 * a, "right")
            return 2 * a + 5 * b
        if self.operation == "no_grad":
            with torch.no_grad():
                return self._boundary(x)
        value = self._boundary(x)
        if self.operation == "inplace":
            with torch.no_grad():
                value.add_(7)
        if self.operation == "inplace_grad":
            value.add_(7)
        if self.operation == "autograd_failure":
            return _FailBackward.apply(value)
        return value


def _prepare_sites(operation="single"):
    model = GradientSites(operation)
    enable_calibration(model)
    return model


def _calibrate(model, samples, *, forward=None, loss=None):
    return run_calibration(
        model,
        data_factory=lambda: iter(samples),
        forward_fn=forward or (lambda prepared, sample: prepared(sample)),
        loss_fn=loss or (lambda output, sample: output.sum()),
    )


class TestGradientEvents(unittest.TestCase):
    def assert_gradients(self, observer, expected):
        self.assertEqual(len(observer.pairs), len(expected))
        for (_, gradient), value in zip(observer.pairs, expected):
            torch.testing.assert_close(
                gradient, torch.full_like(gradient, value), rtol=0, atol=0
            )

    def test_identical_tensor_reused_in_branches_gets_individual_gradients(self):
        for requires_grad in (False, True):
            with self.subTest(requires_grad=requires_grad):
                model = _prepare_sites("reuse")
                x = torch.tensor([-2.0, 0.0, 4.0], requires_grad=requires_grad)
                if requires_grad:
                    x.grad = torch.full_like(x, 9)
                original_grad = x.grad
                original = x.detach().clone()
                report = _calibrate(model, [x])
                self.assert_gradients(model.obs, [1, 3])
                self.assertEqual(report.sites[0].steps[0].observations, 2)
                for activation, _ in model.obs.pairs:
                    torch.testing.assert_close(activation, original, rtol=0, atol=0)
                self.assertIs(x.grad, original_grad)
                self.assertEqual(x.requires_grad, requires_grad)
                if original_grad is not None:
                    torch.testing.assert_close(
                        x.grad, torch.full_like(x, 9), rtol=0, atol=0
                    )
                torch.testing.assert_close(x.detach(), original, rtol=0, atol=0)

    def test_chained_sites_preserve_upstream_connectivity(self):
        model = _prepare_sites("chain")
        x = torch.tensor([1.0, -2.0], requires_grad=True)
        _calibrate(model, [x])
        self.assert_gradients(model.obs, [17, 5])
        torch.testing.assert_close(model.obs.pairs[0][0], x.detach(), rtol=0, atol=0)
        torch.testing.assert_close(
            model.obs.pairs[1][0], 3 * x.detach(), rtol=0, atol=0
        )
        self.assertIsNone(x.grad)

    def test_shared_module_and_multiple_forwards_keep_every_occurrence(self):
        model = _prepare_sites()
        x = torch.tensor([1.0, -1.0])

        def forward(prepared, sample):
            first = prepared(sample)
            second = prepared(sample)
            third = prepared(sample)
            return first + 2 * second + 7 * third

        report = _calibrate(model, [x, x], forward=forward)
        self.assert_gradients(model.obs, [1, 2, 7, 1, 2, 7])
        self.assertEqual(report.passes[0].calls, 2)
        self.assertEqual(report.sites[0].steps[0].observations, 6)

    def test_unused_occurrence_is_error_even_when_another_has_zero_gradient(self):
        model = _prepare_sites()
        sample = torch.tensor([1.0, 2.0])

        def disconnected(prepared, value):
            first = prepared(value)
            prepared(value)
            return first * 0

        with self.assertRaisesRegex(RuntimeError, "disconnected.*occurrence 2"):
            _calibrate(model, [sample], forward=disconnected)
        self.assertFalse(model.obs.collection_complete)

        def connected(prepared, value):
            return prepared(value) * 0 + prepared(value)

        _calibrate(model, [sample], forward=connected)
        self.assert_gradients(model.obs, [0, 1])

    def test_shared_module_registration_does_not_merge_branch_events(self):
        site = GradientSites()

        class SharedBranches(nn.Module):
            def __init__(self):
                super().__init__()
                self.left = site
                self.right = site

            def forward(self, x):
                return self.left(x) + 3 * self.right(x)

        model = SharedBranches()
        enable_calibration(model)
        _calibrate(model, [torch.tensor([2.0, 3.0])])
        self.assert_gradients(site.obs, [1, 3])

    def test_frozen_parameters_and_integer_inputs_reach_floating_sites(self):
        site = GradientSites()
        embedding = nn.Embedding.from_pretrained(
            torch.tensor([[1.0, 2.0], [3.0, -1.0]])
        )
        projection = nn.Linear(2, 1)
        with torch.no_grad():
            projection.weight.copy_(torch.tensor([[2.0, 3.0]]))
            projection.bias.zero_()
        model = nn.Sequential(embedding, site, projection)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = torch.full_like(parameter, 13)
        model.train()
        projection.eval()
        enable_calibration(model)
        before = []
        for parameter in model.parameters():
            gradient = parameter.grad
            assert gradient is not None
            before.append(
                (
                    parameter.detach().clone(),
                    parameter.requires_grad,
                    gradient,
                    gradient.clone(),
                )
            )
        flags = [module.training for module in model.modules()]
        tokens = torch.tensor([0, 1])
        _calibrate(model, [tokens])
        self.assertEqual(tokens.dtype, torch.int64)
        self.assertFalse(tokens.requires_grad)
        self.assertIsNone(tokens.grad)
        torch.testing.assert_close(
            site.obs.pairs[0][1], torch.tensor([[2.0, 3.0], [2.0, 3.0]]), rtol=0, atol=0
        )
        self.assertEqual([module.training for module in model.modules()], flags)
        for parameter, (value, requires_grad, gradient, gradient_value) in zip(
            model.parameters(), before
        ):
            torch.testing.assert_close(parameter, value, rtol=0, atol=0)
            self.assertEqual(parameter.requires_grad, requires_grad)
            self.assertIs(parameter.grad, gradient)
            torch.testing.assert_close(parameter.grad, gradient_value, rtol=0, atol=0)

    def test_trainable_parameters_and_preexisting_gradients_survive_failure_and_success(
        self,
    ):
        torch.manual_seed(23)
        site = GradientSites()
        model = nn.Sequential(nn.Linear(2, 2), site, nn.Linear(2, 1))
        model.train()
        model[0].eval()
        enable_calibration(model)
        x = torch.tensor([[1.0, -2.0]], requires_grad=True)
        x.grad = torch.tensor([[11.0, 12.0]])
        input_gradient = x.grad
        before = []
        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, 19)
            before.append(
                (
                    parameter.detach().clone(),
                    parameter.requires_grad,
                    parameter.grad,
                    parameter.grad.clone(),
                )
            )
        flags = [module.training for module in model.modules()]

        def fail_backward(prepared, sample):
            return _FailBackward.apply(prepared(sample))

        with self.assertRaisesRegex(RuntimeError, "injected autograd failure"):
            _calibrate(model, [x], forward=fail_backward)
        for retry in (False, True):
            if retry:
                _calibrate(model, [x])
            self.assertEqual([module.training for module in model.modules()], flags)
            self.assertIs(x.grad, input_gradient)
            self.assertTrue(x.requires_grad)
            torch.testing.assert_close(
                x.grad, torch.tensor([[11.0, 12.0]]), rtol=0, atol=0
            )
            for parameter, (value, requires_grad, gradient, grad_value) in zip(
                model.parameters(), before
            ):
                torch.testing.assert_close(parameter, value, rtol=0, atol=0)
                self.assertEqual(parameter.requires_grad, requires_grad)
                self.assertIs(parameter.grad, gradient)
                torch.testing.assert_close(parameter.grad, grad_value, rtol=0, atol=0)
        torch.testing.assert_close(
            site.obs.pairs[0][1], model[2].weight, rtol=0, atol=0
        )

    def test_observed_boundary_survives_mutation_of_original_tensor(self):
        model = _prepare_sites()
        sample = torch.tensor([-2.0, 3.0])

        def forward(prepared, value):
            intermediate = value + 0
            output = prepared(intermediate)
            intermediate.add_(100)
            return 2 * output

        _calibrate(model, [sample], forward=forward)
        torch.testing.assert_close(model.obs.pairs[0][0], sample, rtol=0, atol=0)
        self.assert_gradients(model.obs, [2])

    def test_callback_graphs_released_before_next_sample(self):
        model = _prepare_sites()
        losses: list[weakref.ReferenceType[torch.Tensor]] = []

        def forward(prepared, sample):
            gc.collect()
            self.assertTrue(
                all(reference() is None for reference in prepared.boundaries)
            )
            self.assertTrue(all(reference() is None for reference in losses))
            return prepared(sample)

        def loss(output, sample):
            value = output.square().sum()
            losses.append(weakref.ref(value))
            return value

        _calibrate(
            model,
            [torch.tensor([float(index)]) for index in range(12)],
            forward=forward,
            loss=loss,
        )
        gc.collect()
        self.assertTrue(all(reference() is None for reference in model.boundaries))
        self.assertTrue(all(reference() is None for reference in losses))
        self.assert_gradients(model.obs, [2 * index for index in range(12)])

    def test_inplace_mutation_is_rejected_and_retry_is_fresh(self):
        for requires_grad in (False, True):
            for mutation_grad_enabled in (False, True):
                with self.subTest(
                    requires_grad=requires_grad,
                    mutation_grad_enabled=mutation_grad_enabled,
                ):
                    model = prepared_fixture(
                        GradientSites(
                            "inplace_grad" if mutation_grad_enabled else "inplace"
                        )
                    )
                    x = torch.tensor([-2.0, 1.0], requires_grad=requires_grad)
                    original = x.detach().clone()
                    if requires_grad:
                        x.grad = torch.tensor([9.0, 10.0])
                    original_grad = x.grad
                    grad_values = None if x.grad is None else x.grad.clone()

                    def assert_input_unchanged():
                        torch.testing.assert_close(x.detach(), original, rtol=0, atol=0)
                        self.assertEqual(x.requires_grad, requires_grad)
                        self.assertIs(x.grad, original_grad)
                        if grad_values is not None:
                            torch.testing.assert_close(
                                x.grad, grad_values, rtol=0, atol=0
                            )

                    native_leaf_error = mutation_grad_enabled and not requires_grad
                    pattern = (
                        r"(?i)leaf.*in.?place"
                        if native_leaf_error
                        else "in-place mutation of gradient observation boundary"
                    )
                    # The runner enables gradients for the callback. A fresh leaf
                    # rejects add_ natively; the connected non-leaf reaches TICO's guard.
                    with self.assertRaisesRegex(RuntimeError, pattern) as caught:
                        _calibrate(model, [x])
                    message = str(caught.exception)
                    self.assertIn("Calibration runtime pass 1", message)
                    self.assertIn("site activation", message)
                    self.assertIn("step 'gradient'", message)
                    if native_leaf_error:
                        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
                        self.assertRegex(str(caught.exception.__cause__), pattern)
                    self.assertEqual(model.obs.pairs, [])
                    self.assertFalse(model.obs.collection_complete)
                    for finalize in (freeze_qparams, convert):
                        with self.assertRaisesRegex(RuntimeError, "failed collection"):
                            finalize(model)
                    assert_input_unchanged()

                    model.operation = "single"
                    _calibrate(model, [x])
                    self.assertTrue(model.obs.collection_complete)
                    self.assert_gradients(model.obs, [1])
                    torch.testing.assert_close(
                        model.obs.pairs[0][0], original, rtol=0, atol=0
                    )
                    freeze_qparams(model)
                    convert(model)
                    assert_input_unchanged()

    def test_backward_boundary_mutation_is_rejected_before_delivery_and_retry_is_fresh(
        self,
    ):
        for requires_grad in (False, True):
            with self.subTest(requires_grad=requires_grad):
                model = prepared_fixture(GradientSites())
                sample = torch.tensor([-2.0, 1.0], requires_grad=requires_grad)
                hooks, hook_calls = [], []

                def forward(prepared, value):
                    boundary = prepared(value)
                    reference = weakref.ref(boundary)

                    def mutate_boundary(gradient):
                        hook_calls.append(True)
                        target = reference()
                        assert target is not None
                        with torch.no_grad():
                            target.add_(7)
                        return gradient

                    hooks.append(boundary.register_hook(mutate_boundary))
                    # A linear loss avoids an unrelated saved-tensor version error.
                    return (2 * boundary).sum()

                try:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "in-place mutation of gradient observation boundary.*activation",
                    ):
                        _calibrate(model, [sample], forward=forward)
                finally:
                    # Differentiation happens after forward() returns.
                    for hook in hooks:
                        hook.remove()

                self.assertEqual(hook_calls, [True])
                self.assertEqual(model.obs.pairs, [])
                self.assertFalse(model.obs.collection_complete)
                for finalize in (freeze_qparams, convert):
                    with self.assertRaisesRegex(RuntimeError, "failed collection"):
                        finalize(model)
                torch.testing.assert_close(
                    sample.detach(), torch.tensor([-2.0, 1.0]), rtol=0, atol=0
                )
                self.assertEqual(sample.requires_grad, requires_grad)
                self.assertIsNone(sample.grad)

                _calibrate(model, [sample])
                self.assertTrue(model.obs.collection_complete)
                self.assert_gradients(model.obs, [1])
                torch.testing.assert_close(
                    model.obs.pairs[0][0], sample.detach(), rtol=0, atol=0
                )
                freeze_qparams(model)
                convert(model)

    def test_earlier_delivery_mutating_later_boundary_is_rejected(self):
        model = _prepare_sites("reuse")
        sample = torch.tensor([-2.0, 1.0])
        observe = model.obs._observe

        def mutate_later_boundary(observation):
            observe(observation)
            if len(model.obs.pairs) == 1:
                boundary = model.boundaries[-1]()
                assert boundary is not None
                with torch.no_grad():
                    boundary.add_(7)

        with patch.object(model.obs, "_observe", side_effect=mutate_later_boundary):
            with self.assertRaisesRegex(
                RuntimeError,
                "in-place mutation of gradient observation boundary.*right",
            ):
                _calibrate(model, [sample])
        self.assert_gradients(model.obs, [1])
        self.assertFalse(model.obs.collection_complete)
        with self.assertRaisesRegex(RuntimeError, "failed collection"):
            freeze_qparams(model)
        _calibrate(model, [sample])
        self.assert_gradients(model.obs, [1, 3])

    def test_forward_autograd_and_delivery_failures_release_session(self):
        for failure in ("forward", "autograd", "delivery"):
            with self.subTest(failure=failure):
                model = _prepare_sites(
                    "autograd_failure" if failure == "autograd" else "single"
                )
                model.obs.fail_delivery = failure == "delivery"
                x = torch.tensor([1.0, -2.0], requires_grad=True)
                x.grad = torch.tensor([8.0, 9.0])
                gradient = x.grad
                flags = [module.training for module in model.modules()]
                hooks = [
                    (len(module._forward_hooks), len(module._forward_pre_hooks))
                    for module in model.modules()
                ]

                def forward(prepared, sample):
                    output = prepared(sample)
                    if failure == "forward":
                        raise ValueError("injected forward failure")
                    return output

                with self.assertRaisesRegex(
                    RuntimeError,
                    f"injected {failure if failure != 'delivery' else 'gradient delivery'} failure",
                ):
                    _calibrate(model, [x], forward=forward)
                self.assertIs(x.grad, gradient)
                torch.testing.assert_close(
                    x.grad, torch.tensor([8.0, 9.0]), rtol=0, atol=0
                )
                self.assertTrue(x.requires_grad)
                self.assertEqual([module.training for module in model.modules()], flags)
                self.assertEqual(
                    [
                        (len(module._forward_hooks), len(module._forward_pre_hooks))
                        for module in model.modules()
                    ],
                    hooks,
                )
                self.assertFalse(model.obs.collection_complete)
                with self.assertRaises(RuntimeError):
                    freeze_qparams(model)
                model.operation = "single"
                model.obs.fail_delivery = False
                _calibrate(model, [x])
                self.assert_gradients(model.obs, [1])

    def test_checkpoint_recomputation_is_explicitly_unsupported_and_retry_succeeds(
        self,
    ):
        model = _prepare_sites()
        sample = torch.tensor([1.0, -2.0], requires_grad=True)

        def forward(prepared, value):
            return checkpoint(lambda x: prepared(x).sin(), value, use_reentrant=False)

        with self.assertRaisesRegex(RuntimeError, "checkpoint recomputation"):
            _calibrate(model, [sample], forward=forward)
        self.assertFalse(model.obs.collection_complete)
        self.assertEqual(model.obs.pairs, [])
        _calibrate(model, [sample])
        self.assert_gradients(model.obs, [1])

    def test_retained_disconnected_exception_does_not_retain_runner_graphs(self):
        model = _prepare_sites()
        losses: list[weakref.ReferenceType[torch.Tensor]] = []

        def loss(output, sample):
            disconnected = torch.ones((), requires_grad=True)
            losses.append(weakref.ref(disconnected))
            return disconnected

        failure = None
        try:
            _calibrate(model, [torch.ones(2)], loss=loss)
        except RuntimeError as exc:
            failure = exc
        self.assertIsNotNone(failure)
        assert failure is not None
        self.assertIn("disconnected", str(failure))
        self.assertIsNotNone(failure.__traceback__)
        gc.collect()
        self.assertTrue(all(reference() is None for reference in model.boundaries))
        self.assertTrue(all(reference() is None for reference in losses))
        _calibrate(model, [torch.ones(2)])
        self.assert_gradients(model.obs, [1])

    def test_no_grad_delivery_path_cannot_silently_collect(self):
        model = _prepare_sites("no_grad")
        with self.assertRaisesRegex(RuntimeError, "grad|differentiab"):
            _calibrate(model, [torch.ones(2)])
        self.assertEqual(model.obs.pairs, [])
        model.operation = "single"
        _calibrate(model, [torch.ones(2)])
        self.assert_gradients(model.obs, [1])

    def test_empty_required_gradient_site_has_no_event_or_loss_and_rejects_missing_data(
        self,
    ):
        for operation in ("single", "no_grad"):
            with self.subTest(operation=operation):
                model = _prepare_sites(operation)
                loss = Mock(side_effect=AssertionError("empty site requested loss"))
                with self.assertRaisesRegex(RuntimeError, "no usable observations"):
                    _calibrate(model, [torch.empty(0)], loss=loss)
                loss.assert_not_called()
                self.assertEqual(model.obs.pairs, [])
                self.assertEqual(model.obs.step_observations, 0)
                self.assertFalse(model.obs.collection_complete)
                with self.assertRaises(RuntimeError):
                    freeze_qparams(model)

    def test_empty_optional_gradient_site_is_unavailable_without_loss(self):
        class OptionalEmptySite(QuantModuleBase):
            def __init__(self):
                super().__init__()
                self.required_obs = MinMaxObserver(name="required")
                self.optional_obs = RecordingGradientObserver(name="optional")

            def _all_observers(self):
                return self.required_obs, self.optional_obs

            def local_observer_groups(self):
                return {"required": (self.required_obs,), "extra": (self.optional_obs,)}

            def observation_sources(self):
                return (
                    RuntimeObservationSource("required", self.required_obs),
                    RuntimeObservationSource(
                        "optional", self.optional_obs, supports_grad=True
                    ),
                )

            def forward(self, x):
                output = self._fq(x, self.required_obs)
                with torch.no_grad():
                    self._fq(x[:0], self.optional_obs, site="optional")
                return output

        model = OptionalEmptySite()
        enable_calibration(model)
        loss = Mock(side_effect=AssertionError("empty optional site requested loss"))
        report = _calibrate(model, [torch.tensor([-2.0, 3.0])], loss=loss)
        loss.assert_not_called()
        sites = {site.observer: site for site in report.sites}
        self.assertEqual(sites["required_obs"].status, "complete")
        self.assertEqual(sites["required_obs"].steps[0].observations, 1)
        self.assertEqual(sites["optional_obs"].status, "unavailable")
        self.assertEqual(sites["optional_obs"].steps[0].observations, 0)
        self.assertEqual(model.optional_obs.pairs, [])
        self.assertFalse(model.optional_obs.collection_complete)
        torch.testing.assert_close(
            model.required_obs.min_val, torch.tensor(-2.0), rtol=0, atol=0
        )
        torch.testing.assert_close(
            model.required_obs.max_val, torch.tensor(3.0), rtol=0, atol=0
        )
        freeze_qparams(model)
        self.assertTrue(model.has_capability("required"))
        self.assertFalse(model.has_capability("extra"))

    def test_gradient_site_outside_runner_is_rejected(self):
        model = _prepare_sites()
        model.obs.begin_step("gradient")
        for x in (torch.ones(2), torch.empty(0)):
            with self.assertRaisesRegex(RuntimeError, "session|runner|calibrat"):
                model(x)
        self.assertEqual(model.obs.pairs, [])


if __name__ == "__main__":
    unittest.main()
