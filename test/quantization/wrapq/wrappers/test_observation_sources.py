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

import copy
import unittest
from unittest.mock import patch

import torch

from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import (
    CollectionStep,
    Observation,
    ObserverNotReadyError,
)
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.wrappers.nn.quant_layernorm import QuantLayerNorm
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
    StaticObservationSource,
)


class ContextObserver(MinMaxObserver):
    def collection_steps(self):
        return (CollectionStep("weighted_range", required_context=frozenset({"gain"})),)

    def _observe(self, observation):
        self.seen_context = observation.context
        self.seen_requires_grad = observation.tensor.requires_grad
        self._update_stats(observation.tensor * observation.context["gain"])


class StaticWeightObserver(MinMaxObserver):
    def collection_steps(self):
        return (
            CollectionStep("range"),
            CollectionStep("refine", required_context=frozenset({"activation"})),
        )


class CountingObserver(MinMaxObserver):
    def _update_stats(self, x):
        self.update_count = getattr(self, "update_count", 0) + 1
        super()._update_stats(x)


class SourceWrapper(QuantModuleBase):
    def __init__(self):
        super().__init__()
        self.module = torch.nn.Linear(2, 2, bias=False)
        self.obs_weight = StaticWeightObserver(name="weight")
        self.obs_act = ContextObserver(name="act")

    def _all_observers(self):
        return (self.obs_weight, self.obs_act)

    def observation_sources(self):
        return (
            StaticObservationSource(
                "weight", self.obs_weight, self._weight_observation
            ),
            RuntimeObservationSource("act", self.obs_act),
        )

    def _weight_observation(self):
        return Observation(self.module.weight, {})

    def forward(self, x, *, context):
        return self._fq(x, self.obs_act, context=context)


class ChannelWrapper(QuantModuleBase):
    def __init__(self):
        super().__init__()
        self.obs_act = MinMaxObserver(
            name="act", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )

    def _all_observers(self):
        return (self.obs_act,)

    def forward(self, x, *, context=None):
        return self._fq(x, self.obs_act, context=context)


class ContextGateWrapper(QuantModuleBase):
    """Two local sites: one context-requiring observer and one plain observer."""

    def __init__(self):
        super().__init__()
        self.obs_ctx = ContextObserver(name="ctx")
        self.obs_plain = CountingObserver(name="plain")

    def _all_observers(self):
        return (self.obs_ctx, self.obs_plain)

    def observation_sources(self):
        return self._runtime_observation_sources(
            contexts={self.obs_ctx: frozenset({"gain"})}
        )


class TestContextSourceDeclaration(unittest.TestCase):
    def test_contexts_are_advertised_only_for_the_declared_observer(self):
        wrapper = ContextGateWrapper()

        sources = {source.site: source for source in wrapper.observation_sources()}

        self.assertEqual(sources["ctx"].available_context, frozenset({"gain"}))
        self.assertEqual(sources["plain"].available_context, frozenset())

    def test_declaration_without_contexts_keeps_the_empty_default(self):
        wrapper = ContextGateWrapper()

        sources = wrapper._runtime_observation_sources()

        self.assertEqual([source.site for source in sources], ["ctx", "plain"])
        self.assertTrue(
            all(source.available_context == frozenset() for source in sources)
        )

    def test_context_gate_defers_only_the_context_requiring_observer(self):
        wrapper = ContextGateWrapper()
        wrapper.enable_calibration()
        wrapper.obs_ctx.begin_step("weighted_range")
        values = torch.tensor([-2.0, 3.0], requires_grad=True)

        self.assertIs(
            wrapper._fq_context_gated(values, wrapper.obs_ctx, "gain"), values
        )
        self.assertFalse(hasattr(wrapper.obs_ctx, "seen_context"))

        self.assertIs(
            wrapper._fq_context_gated(values, wrapper.obs_plain, "gain"), values
        )
        self.assertEqual(wrapper.obs_plain.update_count, 1)

        context = {"gain": torch.tensor(2.0)}
        self.assertIs(wrapper._fq(values, wrapper.obs_ctx, context=context), values)

        self.assertIs(wrapper.obs_ctx.seen_context, context)
        self.assertEqual(wrapper.obs_plain.update_count, 1)


class TestObservationSources(unittest.TestCase):
    def _completed_channel_wrapper(self):
        wrapper = ChannelWrapper()
        wrapper.enable_calibration()
        wrapper.obs_act.begin_step("statistics")
        wrapper(torch.tensor([[-2.0, 3.0], [-4.0, 1.0]]))
        wrapper.obs_act.end_step("statistics")
        return wrapper

    def test_completed_channel_observer_validates_later_shapes_without_context(self):
        wrapper = self._completed_channel_wrapper()
        observer = wrapper.obs_act
        minimum = observer.min_val.clone()
        maximum = observer.max_val.clone()
        later = torch.full((2, 3), 100.0, requires_grad=True)

        self.assertIs(wrapper(later, context={}), later)

        self.assertEqual(observer.derive_candidate().observed_shape, (2, 3))
        torch.testing.assert_close(observer.min_val, minimum, rtol=0, atol=0)
        torch.testing.assert_close(observer.max_val, maximum, rtol=0, atol=0)
        self.assertIs(wrapper._mode, Mode.CALIB)
        self.assertTrue(observer.enabled)
        self.assertTrue(observer.collection_complete)
        self.assertIsNone(observer.frozen_state)
        self.assertFalse(observer.has_qparams)

    def test_completed_channel_observer_rejects_later_channel_or_rank_change(self):
        for shape in ((3, 2), (2, 2, 1)):
            with self.subTest(shape=shape):
                wrapper = self._completed_channel_wrapper()
                observer = wrapper.obs_act
                minimum = observer.min_val.clone()
                maximum = observer.max_val.clone()

                with self.assertRaisesRegex(RuntimeError, "act.*channel extent"):
                    wrapper(torch.zeros(shape), context={})

                self.assertEqual(observer.derive_candidate().observed_shape, (2, 2))
                torch.testing.assert_close(observer.min_val, minimum, rtol=0, atol=0)
                torch.testing.assert_close(observer.max_val, maximum, rtol=0, atol=0)
                self.assertTrue(observer.collection_complete)
                self.assertIs(wrapper._mode, Mode.CALIB)
                self.assertIsNone(observer.frozen_state)

    def test_completed_shape_delivery_preserves_empty_gate(self):
        wrapper = self._completed_channel_wrapper()
        observer = wrapper.obs_act
        empty = torch.empty(3, 0)

        self.assertIs(wrapper(empty, context={}), empty)
        self.assertEqual(observer.derive_candidate().observed_shape, (2, 2))

    def test_frozen_shape_delivery_validates_without_changing_state(self):
        wrapper = self._completed_channel_wrapper()
        observer = wrapper.obs_act
        observer.compute_qparams()
        before = copy.deepcopy(observer.state_dict())
        count = observer.step_observations

        # Compatible non-channel dimensions may change, including to empty,
        # without replacing the frozen shape or collecting numerical data.
        for shape in ((2, 3), (2, 0)):
            with self.subTest(shape=shape):
                compatible = torch.full(shape, 100.0)
                self.assertIs(wrapper(compatible, context={}), compatible)
        # Authoritative per-channel delivery validates rank and channel extent
        # before the frozen/empty early return.
        for incompatible_shape in ((3, 2), (2, 2, 1), (3, 0), (2, 0, 1)):
            with self.subTest(shape=incompatible_shape):
                with self.assertRaisesRegex(RuntimeError, "act.*channel extent"):
                    wrapper(torch.zeros(incompatible_shape), context={})

        self.assertEqual(observer.step_observations, count)
        self.assertTrue(observer.collection_complete)
        self.assertIsNone(observer.active_collection_step)
        self.assertIs(wrapper._mode, Mode.CALIB)
        after = observer.state_dict()
        before_metadata = before.pop("_extra_state")
        after_metadata = after.pop("_extra_state")
        torch.testing.assert_close(
            after_metadata.pop("clipping_bounds"),
            before_metadata.pop("clipping_bounds"),
            rtol=0,
            atol=0,
        )
        self.assertEqual(after_metadata, before_metadata)
        self.assertEqual(after.keys(), before.keys())
        for name, value in before.items():
            self.assertEqual(after[name].dtype, value.dtype, name)
            self.assertTrue(torch.equal(after[name], value), name)

    def test_declaration_resolves_live_parameter_without_registration_or_collection(
        self,
    ):
        wrapper = SourceWrapper()
        parameter_names = tuple(wrapper.named_parameters(remove_duplicate=False))
        state_keys = tuple(wrapper.state_dict())

        static, runtime = wrapper.observation_sources()

        self.assertIsInstance(static, StaticObservationSource)
        self.assertIsInstance(runtime, RuntimeObservationSource)
        self.assertEqual(static.site, "weight")
        self.assertIs(static.observer, wrapper.obs_weight)
        self.assertIs(runtime.observer, wrapper.obs_act)
        self.assertIs(static.resolve().tensor, wrapper.module.weight)
        self.assertEqual(
            tuple(wrapper.named_parameters(remove_duplicate=False)), parameter_names
        )
        self.assertEqual(tuple(wrapper.state_dict()), state_keys)
        self.assertIs(wrapper._mode, Mode.NO_QUANT)
        self.assertTrue(torch.isposinf(wrapper.obs_weight.min_val).all())
        with self.assertRaisesRegex(ObserverNotReadyError, "weight.*range"):
            wrapper.obs_weight.validate_collection_ready()

        replacement = torch.nn.Parameter(torch.full((2, 2), 3.0))
        wrapper.module.weight = replacement
        observation = static.resolve()
        self.assertIs(observation.tensor, replacement)
        self.assertEqual(observation.context, {})
        self.assertTrue(torch.isposinf(wrapper.obs_weight.min_val).all())
        with self.assertRaisesRegex(ObserverNotReadyError, "weight.*range"):
            wrapper.obs_weight.validate_collection_ready()

    def test_wrapper_forwards_context_and_preserves_computation_and_detachment(self):
        wrapper = SourceWrapper()
        wrapper.enable_calibration()
        wrapper.obs_act.begin_step("weighted_range")
        x = torch.tensor([-2.0, 3.0], requires_grad=True)
        context = {"gain": torch.tensor(2.0)}

        result = wrapper(x, context=context)

        self.assertIs(result, x)
        self.assertTrue(result.requires_grad)
        self.assertIs(wrapper.obs_act.seen_context, context)
        self.assertFalse(wrapper.obs_act.seen_requires_grad)
        torch.testing.assert_close(
            wrapper.obs_act.min_val, torch.tensor(-4.0), rtol=0, atol=0
        )
        torch.testing.assert_close(
            wrapper.obs_act.max_val, torch.tensor(6.0), rtol=0, atol=0
        )
        wrapper.obs_act.end_step("weighted_range")
        self.assertIs(wrapper._mode, Mode.CALIB)
        self.assertIsNone(wrapper.obs_act.frozen_state)
        self.assertFalse(wrapper.obs_act.has_qparams)

        # Other sites may keep collecting after this local plan completes.
        later = torch.tensor([-100.0, 200.0], requires_grad=True)
        self.assertIs(wrapper(later, context={}), later)
        self.assertIs(wrapper._mode, Mode.CALIB)
        self.assertIsNone(wrapper.obs_act.frozen_state)
        torch.testing.assert_close(
            wrapper.obs_act.min_val, torch.tensor(-4.0), rtol=0, atol=0
        )
        torch.testing.assert_close(
            wrapper.obs_act.max_val, torch.tensor(6.0), rtol=0, atol=0
        )

    def test_existing_linear_preparation_still_collects_parameter_range(self):
        linear = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            linear.weight.copy_(torch.tensor([[-2.0, 3.0], [-4.0, 1.0]]))
        wrapper = QuantLinear(linear)

        wrapper.enable_calibration()

        torch.testing.assert_close(
            wrapper.obs_weight.min_val, torch.tensor([-2.0, -4.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            wrapper.obs_weight.max_val, torch.tensor([3.0, 1.0]), rtol=0, atol=0
        )
        self.assertIs(wrapper.module.weight, linear.weight)
        self.assertFalse(wrapper.obs_weight.has_qparams)
        sources = tuple(wrapper.observation_sources())
        self.assertEqual(len(sources), 3)
        self.assertIsInstance(sources[0], StaticObservationSource)
        self.assertIs(sources[0].resolve().tensor, linear.weight)
        self.assertTrue(
            all(isinstance(source, RuntimeObservationSource) for source in sources[1:])
        )

    def test_layernorm_bias_is_static_but_epsilon_follows_runtime_dtype(self):
        wrapper = QuantLayerNorm(torch.nn.LayerNorm(2).double())
        wrapper.enable_calibration()
        sources = tuple(wrapper.observation_sources())
        static = {
            source.site: source
            for source in sources
            if isinstance(source, StaticObservationSource)
        }
        runtime = {
            source.observer
            for source in sources
            if isinstance(source, RuntimeObservationSource)
        }
        self.assertEqual(set(static), {"weight", "bias"})
        self.assertIs(static["weight"].resolve().tensor, wrapper.module.weight)
        self.assertIs(static["bias"].resolve().tensor, wrapper.module.bias)
        self.assertIn(wrapper.obs_eps, runtime)
        replacement = torch.nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float64))
        wrapper.module.bias = replacement
        self.assertIs(static["bias"].resolve().tensor, replacement)
        seen = []
        original = wrapper.obs_eps._observe

        def record(observation):
            seen.append((observation.tensor.dtype, observation.tensor.device))
            original(observation)

        with patch.object(wrapper.obs_eps, "_observe", record):
            wrapper(torch.tensor([[1.0, 2.0]], dtype=torch.float64))
        self.assertEqual(seen, [(torch.float64, torch.device("cpu"))])

    def test_unmigrated_extension_default_has_no_inferred_coverage(self):
        wrapper = ChannelWrapper()
        self.assertEqual(tuple(wrapper.observation_sources()), ())

    def test_legacy_wrapper_path_and_context_adapter_each_collect_once(self):
        wrapper = SourceWrapper()
        observer = CountingObserver(name="legacy_act")
        wrapper.enable_calibration()

        first = torch.tensor([-2.0, 3.0], requires_grad=True)
        second = torch.tensor([-4.0, 1.0], requires_grad=True)
        self.assertIs(wrapper._fq(first, observer), first)
        self.assertIs(
            wrapper._fq(second, observer, context={"unused": object()}), second
        )

        self.assertEqual(observer.update_count, 2)
        torch.testing.assert_close(observer.min_val, torch.tensor(-4.0), rtol=0, atol=0)
        torch.testing.assert_close(observer.max_val, torch.tensor(3.0), rtol=0, atol=0)

    def test_completed_plan_keeps_shape_delivery_for_pending_import(self):
        wrapper = SourceWrapper()
        wrapper.enable_calibration()
        observer = StaticWeightObserver(
            name="pending_weight",
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=0,
        )
        for step in observer.collection_steps():
            observer.begin_step(step)
            observer.end_step(step)
        scale = torch.tensor([0.5, 0.25])
        zero_point = torch.tensor([1, 2], dtype=torch.int)
        observer.load_qparams(scale, zero_point, lock=True)
        self.assertTrue(observer.collection_complete)
        self.assertFalse(observer.enabled)

        tensor = torch.tensor([[-2.0, 1.0], [3.0, 4.0]])
        self.assertIs(wrapper._fq(tensor, observer), tensor)

        candidate = observer.derive_candidate()
        self.assertEqual(candidate.observed_shape, (2, 2))
        torch.testing.assert_close(candidate.scale, scale, rtol=0, atol=0)
        torch.testing.assert_close(candidate.zero_point, zero_point, rtol=0, atol=0)
        self.assertTrue(candidate.locked)
        self.assertTrue(torch.isposinf(observer.min_val).all())
        with self.assertRaisesRegex(RuntimeError, "channel|shape"):
            wrapper._fq(torch.zeros(3, 2), observer)

    def test_completed_plan_keeps_empty_shape_delivery_for_pending_import(self):
        wrapper = SourceWrapper()
        wrapper.enable_calibration()
        observer = StaticWeightObserver(
            name="pending_weight",
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=0,
        )
        for step in observer.collection_steps():
            observer.begin_step(step)
            observer.end_step(step)
        scale = torch.tensor([0.5, 0.25])
        zero_point = torch.tensor([1, 2], dtype=torch.int)
        observer.load_qparams(scale, zero_point, lock=True)

        tensor = torch.empty(2, 0)
        self.assertIs(wrapper._fq(tensor, observer), tensor)

        candidate = observer.derive_candidate()
        self.assertEqual(candidate.observed_shape, (2, 0))
        torch.testing.assert_close(candidate.scale, scale, rtol=0, atol=0)
        torch.testing.assert_close(candidate.zero_point, zero_point, rtol=0, atol=0)
        self.assertTrue(candidate.locked)
        self.assertTrue(torch.isposinf(observer.min_val).all())
        with self.assertRaisesRegex(RuntimeError, "channel|shape"):
            wrapper._fq(torch.empty(3, 0), observer)
