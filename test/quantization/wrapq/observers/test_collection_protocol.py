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

"""Deterministic regressions for ordered and legacy observer collection."""

import copy
import io
import unittest
from unittest.mock import patch

import torch

from tico.quantization.wrapq.observers.base import (
    CollectionStep,
    FrozenObserverState,
    Observation,
    ObserverNotReadyError,
)
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse import MSEObserver
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.observers.percentile import PercentileObserver
from tico.quantization.wrapq.qscheme import QScheme


class PlannedObserver(MinMaxObserver):
    def __init__(self, steps):
        self.steps = steps
        super().__init__(name="planned")

    def collection_steps(self):
        return self.steps

    def reset(self):
        super().reset()
        self.events = []
        self.fail_begin = False
        self.fail_observe = False
        self.fail_end = False

    def _begin_step(self, step):
        if self.fail_begin:
            raise RuntimeError("begin hook failed")
        self.events.append(("begin", step.name))

    def _observe(self, observation):
        if self.fail_observe:
            raise RuntimeError("observe hook failed")
        active = self.active_collection_step
        assert active is not None
        self.events.append(("observe", active.name))
        super()._observe(observation)

    def _end_step(self, step):
        if self.fail_end:
            raise RuntimeError("end hook failed")
        self.events.append(("end", step.name))


class ContextObserver(PlannedObserver):
    def _observe(self, observation):
        self.seen_tensor = observation.tensor
        self.seen_context = observation.context
        self._update_stats(observation.tensor * observation.context["gain"])


class InstallingHookObserver(PlannedObserver):
    def _end_step(self, step):
        self.install_candidate(
            FrozenObserverState(
                "bypass", self.policy_signature(), "bypassed", fake_quant_enabled=False
            )
        )


class ImportingHookObserver(PlannedObserver):
    def _begin_step(self, step):
        self.load_qparams(torch.tensor(0.25), torch.tensor(0))


def finish_step(observer, step, values):
    observer.begin_step(step)
    observer.observe(Observation(values, {}))
    observer.end_step(step)


class TestCollectionProtocol(unittest.TestCase):
    def test_one_two_and_three_steps_collect_in_declared_order(self):
        for names in (
            ("range",),
            ("range", "refine"),
            ("range", "histogram", "refine"),
        ):
            with self.subTest(names=names):
                observer = PlannedObserver(
                    tuple(CollectionStep(name) for name in names)
                )
                expected_events: list[tuple[str, str]] = []
                for index, step in enumerate(observer.collection_steps()):
                    with self.assertRaisesRegex(ObserverNotReadyError, step.name):
                        observer.validate_collection_ready()
                    # Both named and descriptor boundary forms are supported.
                    observer.begin_step(step if index % 2 else step.name)
                    observer.collect(
                        torch.tensor([-float(index + 1), float(index + 2)])
                    )
                    observer.end_step(step)
                    expected_events.extend(
                        (kind, step.name) for kind in ("begin", "observe", "end")
                    )
                observer.validate_collection_ready()
                self.assertEqual(observer.events, expected_events)
                self.assertEqual(observer.min_val.item(), -float(len(names)))
                self.assertEqual(observer.max_val.item(), float(len(names) + 1))
                self.assertFalse(observer.has_qparams)
                self.assertIsNone(observer.frozen_state)
                observer.compute_qparams()
                self.assertIsNotNone(observer.frozen_state)

    def test_invalid_transitions_and_observations_report_local_step(self):
        observer = PlannedObserver((CollectionStep("range"), CollectionStep("refine")))
        values = torch.tensor([-1.0, 2.0])
        with self.assertRaisesRegex(RuntimeError, "planned.*active.*begin_step"):
            observer.observe(Observation(values, {}))
        with self.assertRaisesRegex(RuntimeError, "unknown.*absent"):
            observer.begin_step("absent")
        with self.assertRaisesRegex(RuntimeError, "expected step 'range'.*refine"):
            observer.begin_step("refine")
        with self.assertRaisesRegex(RuntimeError, "cannot end step 'range'"):
            observer.end_step("range")
        observer.begin_step("range")
        with self.assertRaisesRegex(RuntimeError, "range.*already active"):
            observer.begin_step("range")
        with self.assertRaisesRegex(RuntimeError, "cannot end step 'refine'.*range"):
            observer.end_step("refine")
        observer.collect(values)
        observer.end_step("range")
        with self.assertRaisesRegex(RuntimeError, "expected step 'refine'.*range"):
            observer.begin_step("range")
        with self.assertRaisesRegex(RuntimeError, "cannot end step 'range'"):
            observer.end_step("range")
        finish_step(observer, "refine", values)
        with self.assertRaisesRegex(RuntimeError, "complete.*reset"):
            observer.begin_step("range")
        with self.assertRaisesRegex(RuntimeError, "active collection step"):
            observer.collect(values)

    def test_reset_clears_progress_and_statistics_without_changing_flags(self):
        observer = PlannedObserver((CollectionStep("range"), CollectionStep("refine")))
        finish_step(observer, "range", torch.tensor([-4.0, 8.0]))
        observer.disable_fake_quant()
        observer.enabled = False
        observer.reset()
        self.assertFalse(observer.enabled)
        self.assertFalse(observer.fake_quant_enabled)
        self.assertIsNone(observer.active_collection_step)
        with self.assertRaisesRegex(ObserverNotReadyError, "range.*refine"):
            observer.validate_collection_ready()
        observer.enabled = True
        for step in observer.collection_steps():
            finish_step(observer, step, torch.tensor([-1.0, 2.0]))
        observer.validate_collection_ready()
        self.assertEqual(observer.min_val.item(), -1.0)
        self.assertEqual(observer.max_val.item(), 2.0)

    def test_failed_default_step_hook_cannot_fall_back_to_legacy_readiness(self):
        observer = MinMaxObserver(name="legacy")
        observer.collect(torch.tensor([-1.0, 2.0]))
        with patch.object(observer, "_begin_step", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                observer.begin_step("statistics")
        self.assertIsNone(observer.active_collection_step)
        self.assertFalse(observer.collection_complete)
        with self.assertRaisesRegex(ObserverNotReadyError, "legacy.*statistics"):
            observer.derive_candidate()
        observer.begin_step("statistics")
        observer.collect(torch.tensor([-3.0, 4.0]))
        observer.end_step("statistics")
        observer.validate_collection_ready()
        self.assertEqual(observer.max_val.item(), 4.0)

    def test_failed_hooks_leave_step_incomplete_and_retryable(self):
        observer = PlannedObserver((CollectionStep("range"),))
        observer.fail_begin = True
        with self.assertRaisesRegex(RuntimeError, "begin hook failed"):
            observer.begin_step("range")
        self.assertIsNone(observer.active_collection_step)
        with self.assertRaisesRegex(ObserverNotReadyError, "range"):
            observer.validate_collection_ready()
        observer.fail_begin = False
        observer.begin_step("range")
        observer.fail_observe = True
        with self.assertRaisesRegex(RuntimeError, "observe hook failed"):
            observer.collect(torch.tensor([-1.0, 2.0]))
        self.assertTrue(torch.isposinf(observer.min_val))
        observer.fail_observe = False
        observer.collect(torch.tensor([-1.0, 2.0]))
        observer.fail_end = True
        with self.assertRaisesRegex(RuntimeError, "end hook failed"):
            observer.end_step("range")
        active = observer.active_collection_step
        assert active is not None
        self.assertEqual(active.name, "range")
        with self.assertRaisesRegex(ObserverNotReadyError, "range.*active"):
            observer.derive_candidate()
        observer.fail_end = False
        observer.end_step("range")
        observer.validate_collection_ready()
        self.assertIsNone(observer.frozen_state)

    def test_failed_end_without_observations_cannot_manufacture_statistics(self):
        observer = PlannedObserver((CollectionStep("range"),))
        observer.begin_step("range")
        observer.fail_end = True
        with self.assertRaisesRegex(RuntimeError, "end hook failed"):
            observer.end_step("range")
        self.assertFalse(observer.collection_complete)
        with self.assertRaisesRegex(ObserverNotReadyError, "range.*active"):
            observer.derive_candidate()
        observer.fail_end = False
        observer.end_step("range")
        self.assertTrue(observer.collection_complete)
        observer.validate_collection_ready()
        with self.assertRaisesRegex(
            ObserverNotReadyError, "missing or invalid calibration"
        ):
            observer.derive_candidate()
        self.assertTrue(torch.isposinf(observer.min_val))
        self.assertTrue(torch.isneginf(observer.max_val))
        self.assertFalse(observer.has_qparams)
        self.assertIsNone(observer.frozen_state)

    def test_collection_hooks_cannot_install_or_import_final_qparams(self):
        observer = InstallingHookObserver((CollectionStep("range"),))
        observer.begin_step("range")
        observer.collect(torch.tensor([-1.0, 2.0]))
        with self.assertRaisesRegex(
            RuntimeError, "collection hooks cannot freeze/install"
        ):
            observer.end_step("range")
        self.assertIsNone(observer.frozen_state)
        self.assertFalse(observer.has_qparams)
        active = observer.active_collection_step
        assert active is not None
        self.assertEqual(active.name, "range")
        imported = ImportingHookObserver((CollectionStep("range"),))
        with self.assertRaisesRegex(
            RuntimeError, "collection hooks cannot freeze/install"
        ):
            imported.begin_step("range")
        self.assertIsNone(imported.active_collection_step)
        self.assertFalse(imported.has_qparams)
        self.assertTrue(imported.enabled)

    def test_required_context_reaches_hook_by_identity_and_missing_keys_diagnose(self):
        observer = ContextObserver(
            (CollectionStep("weighted", required_context=frozenset({"gain", "tag"})),)
        )
        observer.begin_step("weighted")
        values = torch.tensor([-1.0, 3.0], requires_grad=True)
        with self.assertRaisesRegex(
            RuntimeError, "planned.*weighted.*missing required context keys: gain, tag"
        ):
            observer.observe(Observation(values, {}))
        self.assertTrue(torch.isposinf(observer.min_val))
        context = {"gain": torch.tensor(2.0), "tag": object(), "extra": object()}
        observer.observe(Observation(values, context))
        self.assertIs(observer.seen_tensor, values)
        self.assertIs(observer.seen_context, context)
        self.assertEqual(observer.min_val.item(), -2.0)
        self.assertEqual(observer.max_val.item(), 6.0)
        observer.end_step("weighted")
        observer.validate_collection_ready()

    def test_tensor_adapter_rejects_required_context_it_cannot_consume(self):
        observer = PlannedObserver(
            (CollectionStep("weighted", required_context=frozenset({"gain"})),)
        )
        observer.begin_step("weighted")
        with self.assertRaisesRegex(
            RuntimeError, "planned.*weighted.*context-aware _observe"
        ):
            observer.observe(Observation(torch.ones(2), {"gain": torch.tensor(2.0)}))
        self.assertTrue(torch.isposinf(observer.min_val))
        self.assertIsNone(observer.frozen_state)

    def test_gradient_requirement_cannot_be_satisfied_by_tensor_only_collection(self):
        observer = PlannedObserver((CollectionStep("gradient", requires_grad=True),))
        with torch.no_grad():
            observer.begin_step("gradient")
        active = observer.active_collection_step
        assert active is not None
        self.assertEqual(active.name, "gradient")
        with self.assertRaisesRegex(RuntimeError, "runner|session"):
            observer.collect(torch.ones(2))
        with self.assertRaisesRegex(ObserverNotReadyError, "gradient.*runner"):
            observer.end_step("gradient")
        with self.assertRaisesRegex(ObserverNotReadyError, "gradient"):
            observer.validate_collection_ready()
        self.assertTrue(torch.isposinf(observer.min_val))

    def test_declared_names_remain_unique_and_stable(self):
        duplicate = PlannedObserver((CollectionStep("range"), CollectionStep("range")))
        with self.assertRaisesRegex(RuntimeError, "planned.*unique"):
            duplicate.begin_step("range")
        observer = PlannedObserver((CollectionStep("range"), CollectionStep("refine")))
        finish_step(observer, "range", torch.ones(2))
        observer.steps = (CollectionStep("range"), CollectionStep("changed"))
        with self.assertRaisesRegex(RuntimeError, "planned.*changed.*reset"):
            observer.validate_collection_ready()


class TestCollectionCheckpoint(unittest.TestCase):
    def _restore(self, observer, storage):
        if storage == "state_dict":
            restored = type(observer)(name=observer.name)
            restored.load_state_dict(copy.deepcopy(observer.state_dict()))
            return restored
        checkpoint = io.BytesIO()
        torch.save(observer, checkpoint)
        checkpoint.seek(0)
        return torch.load(checkpoint, weights_only=False)

    def test_inherited_default_explicit_plan_requires_reset_after_restore(self):
        for completed in (False, True):
            for storage in ("state_dict", "module"):
                with self.subTest(completed=completed, storage=storage):
                    observer = MinMaxObserver(name="activation")
                    observer.begin_step("statistics")
                    observer.collect(torch.tensor([-1.0, 2.0]))
                    if completed:
                        observer.end_step("statistics")
                    restored = self._restore(observer, storage)
                    # Saving borrows metadata without changing the live cycle.
                    self.assertEqual(observer.collection_complete, completed)
                    self.assertEqual(
                        observer.active_collection_step is not None, not completed
                    )
                    if completed:
                        self.assertEqual(
                            observer.derive_candidate().provenance, "calibrated"
                        )
                    else:
                        with self.assertRaisesRegex(
                            ObserverNotReadyError, "statistics.*active"
                        ):
                            observer.derive_candidate()
                    self.assertFalse(restored.collection_complete)
                    self.assertIsNone(restored.active_collection_step)
                    with self.assertRaisesRegex(
                        ObserverNotReadyError, "activation.*reset and recalibrate"
                    ):
                        restored.derive_candidate()
                    with self.assertRaisesRegex(
                        ObserverNotReadyError, "reset and recalibrate"
                    ):
                        restored.collect(torch.ones(2))
                    restored.reset()
                    finish_step(restored, "statistics", torch.tensor([-1.0, 2.0]))
                    self.assertEqual(
                        restored.derive_candidate().provenance, "calibrated"
                    )

    def test_explicit_stateless_default_plan_requires_reset_after_restore(self):
        for observer_type in (IdentityObserver, MXObserver):
            for completed in (False, True):
                for storage in ("state_dict", "module"):
                    with self.subTest(
                        observer=observer_type.__name__,
                        completed=completed,
                        storage=storage,
                    ):
                        observer = observer_type(name="stateless")
                        observer.begin_step("statistics")
                        if completed:
                            observer.end_step("statistics")
                        restored = self._restore(observer, storage)
                        with self.assertRaisesRegex(
                            ObserverNotReadyError, "stateless.*reset and recalibrate"
                        ):
                            restored.derive_candidate()
                        restored.reset()
                        self.assertEqual(
                            restored.derive_candidate().provenance, "stateless"
                        )

    def test_implicit_legacy_collection_keeps_checkpoint_readiness(self):
        for observer_type in (MinMaxObserver, IdentityObserver, MXObserver):
            for storage in ("state_dict", "module"):
                with self.subTest(observer=observer_type.__name__, storage=storage):
                    observer = observer_type(name="legacy")
                    observer.collect(torch.tensor([-1.0, 2.0]))
                    restored = self._restore(observer, storage)
                    self.assertEqual(
                        restored.derive_candidate().provenance,
                        (
                            "calibrated"
                            if observer_type is MinMaxObserver
                            else "stateless"
                        ),
                    )
                    restored.collect(torch.tensor([-3.0, 4.0]))
                    if observer_type is MinMaxObserver:
                        self.assertEqual(restored.min_val.item(), -3.0)
                        self.assertEqual(restored.max_val.item(), 4.0)

    def test_default_explicit_frozen_and_imported_grids_keep_checkpoint_readiness(self):
        for imported in (False, True):
            for storage in ("state_dict", "module"):
                with self.subTest(imported=imported, storage=storage):
                    observer = MinMaxObserver(name="frozen")
                    observer.begin_step("statistics")
                    observer.collect(torch.tensor([-1.0, 2.0]))
                    if imported:
                        observer.load_qparams(torch.tensor(0.25), torch.tensor(3))
                    else:
                        observer.end_step("statistics")
                        observer.compute_qparams()
                    restored = self._restore(observer, storage)
                    expected = observer.require_frozen()
                    candidate = restored.derive_candidate()
                    assert expected.scale is not None and candidate.scale is not None
                    assert expected.zero_point is not None
                    assert candidate.zero_point is not None
                    self.assertEqual(candidate.provenance, expected.provenance)
                    self.assertEqual(candidate.locked, expected.locked)
                    self.assertTrue(torch.equal(candidate.scale, expected.scale))
                    self.assertTrue(
                        torch.equal(candidate.zero_point, expected.zero_point)
                    )

    def test_default_explicit_pending_import_needs_shape_instead_of_reset(self):
        scale = torch.tensor([0.25, 0.5])
        zero_point = torch.tensor([2, 3], dtype=torch.int)
        for storage in ("state_dict", "module"):
            with self.subTest(storage=storage):
                observer = MinMaxObserver(
                    name="weight", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
                )
                observer.begin_step("statistics")
                observer.load_qparams(scale, zero_point, lock=True)
                self.assertIsNone(observer.frozen_state)
                if storage == "state_dict":
                    restored = MinMaxObserver(
                        name="weight", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
                    )
                    restored.load_state_dict(copy.deepcopy(observer.state_dict()))
                else:
                    restored = self._restore(observer, storage)

                restored.validate_collection_ready()
                with self.assertRaisesRegex(ObserverNotReadyError, "extent is unknown"):
                    restored.derive_candidate()
                with self.assertRaisesRegex(RuntimeError, "channel extent"):
                    restored.collect(torch.ones(3, 2))
                # Empty storage establishes extent without collecting statistics.
                restored.collect(torch.empty(2, 0))
                candidate = restored.derive_candidate()
                assert candidate.scale is not None and candidate.zero_point is not None
                self.assertTrue(torch.equal(candidate.scale, scale))
                self.assertTrue(torch.equal(candidate.zero_point, zero_point))
                self.assertEqual(candidate.provenance, "imported")
                self.assertTrue(candidate.locked)
                self.assertFalse(restored.enabled)
                self.assertTrue(torch.isposinf(restored.min_val).all())
                self.assertIsNone(restored.active_collection_step)
                self.assertIsNotNone(observer.active_collection_step)

    def test_deepcopy_preserves_live_default_explicit_collection(self):
        for completed in (False, True):
            with self.subTest(completed=completed):
                observer = MinMaxObserver(name="live")
                observer.begin_step("statistics")
                observer.collect(torch.tensor([-1.0, 2.0]))
                if completed:
                    observer.end_step("statistics")
                copied = copy.deepcopy(observer)
                self.assertEqual(copied.collection_complete, completed)
                if completed:
                    self.assertEqual(copied.derive_candidate().provenance, "calibrated")
                else:
                    with self.assertRaisesRegex(
                        ObserverNotReadyError, "statistics.*active"
                    ):
                        copied.derive_candidate()
                    copied.end_step("statistics")
                    self.assertEqual(copied.derive_candidate().provenance, "calibrated")
                    self.assertIsNotNone(observer.active_collection_step)

    def test_missing_explicit_checkpoint_marker_keeps_legacy_compatibility(self):
        for observer_type in (MinMaxObserver, IdentityObserver, MXObserver):
            with self.subTest(observer=observer_type.__name__):
                observer = observer_type(name="legacy")
                observer.collect(torch.tensor([-1.0, 2.0]))
                state = copy.deepcopy(observer.state_dict())
                state["_extra_state"].pop("explicit_collection", None)
                restored = observer_type(name="legacy")
                restored.load_state_dict(state)
                self.assertEqual(
                    restored.derive_candidate().provenance,
                    "calibrated" if observer_type is MinMaxObserver else "stateless",
                )

    def test_corrupt_explicit_checkpoint_marker_rejects_non_strict_load(self):
        observer = MinMaxObserver(name="activation")
        observer.collect(torch.tensor([-1.0, 2.0]))
        state = copy.deepcopy(observer.state_dict())
        state["_extra_state"]["explicit_collection"] = "true"
        with self.assertRaisesRegex(RuntimeError, "explicit_collection"):
            MinMaxObserver(name="activation").load_state_dict(state, strict=False)

    def test_checkpoint_marker_cannot_disable_a_declared_explicit_plan(self):
        observer = PlannedObserver((CollectionStep("range"),))
        finish_step(observer, "range", torch.tensor([-1.0, 2.0]))
        state = copy.deepcopy(observer.state_dict())
        state["_extra_state"]["explicit_collection"] = False
        restored = PlannedObserver(observer.collection_steps())
        restored.load_state_dict(state)
        with self.assertRaisesRegex(ObserverNotReadyError, "reset and recalibrate"):
            restored.derive_candidate()


class TestCollectionSettlement(unittest.TestCase):
    def test_complete_requires_real_progress_and_statistics(self):
        observer = MinMaxObserver(name="settled")
        with self.assertRaisesRegex(ObserverNotReadyError, "not completed"):
            observer.settle_collection("complete")
        observer.begin_step("statistics")
        with self.assertRaisesRegex(ObserverNotReadyError, "not completed"):
            observer.settle_collection("complete")
        observer.end_step("statistics")
        with self.assertRaisesRegex(ObserverNotReadyError, "calibration statistics"):
            observer.settle_collection("complete")
        self.assertTrue(observer.collection_complete)
        with self.assertRaisesRegex(RuntimeError, "active collection step"):
            observer.collect(torch.ones(2))

    def test_runner_settlement_allows_shape_delivery_but_manual_completion_rejects(
        self,
    ):
        manual = MinMaxObserver(name="manual")
        finish_step(manual, "statistics", torch.tensor([-1.0, 2.0]))
        with self.assertRaisesRegex(RuntimeError, "active collection step"):
            manual.observe(Observation(torch.tensor([-100.0, 100.0]), {}))
        settled = copy.deepcopy(manual)
        settled.settle_collection("complete")
        for deliver in (
            settled.collect,
            lambda x: settled.observe(Observation(x, {})),
            settled.observe_shape_only,
        ):
            deliver(torch.tensor([[-100.0, 100.0]]))
        self.assertEqual(settled.min_val.item(), -1.0)
        self.assertEqual(settled.max_val.item(), 2.0)
        self.assertEqual(settled.step_observations, 1)
        self.assertEqual(settled._observed_shape, (1, 2))
        with self.assertRaisesRegex(RuntimeError, "reset.*collection cycle"):
            settled.begin_step("statistics")

    def test_unavailable_abandons_without_success_and_remains_unready(self):
        observer = PlannedObserver((CollectionStep("range"), CollectionStep("refine")))
        finish_step(observer, "range", torch.tensor([-1.0, 2.0]))
        observer.begin_step("refine")
        before = list(observer.events)
        observer.settle_collection("unavailable")
        self.assertIsNone(observer.active_collection_step)
        self.assertEqual(observer._completed_collection_steps, 1)
        self.assertFalse(observer.collection_complete)
        self.assertEqual(observer.events, before)
        observer.collect(torch.tensor([-100.0, 100.0]))
        observer.observe(Observation(torch.tensor([[-300.0, 300.0]]), {}))
        self.assertEqual(observer.events, before)
        self.assertEqual(observer.min_val.item(), -1.0)
        self.assertEqual(observer.max_val.item(), 2.0)
        self.assertEqual(observer.step_observations, 0)
        self.assertEqual(observer._observed_shape, (1, 2))
        with self.assertRaisesRegex(ObserverNotReadyError, "unavailable"):
            observer.derive_candidate()
        with self.assertRaisesRegex(RuntimeError, "reset.*collection cycle"):
            observer.begin_step("refine")

    def test_invalidation_precedes_settled_shape_delivery_and_reset_clears_it(self):
        for outcome in ("complete", "unavailable", "skipped"):
            with self.subTest(outcome=outcome):
                observer = MinMaxObserver(name="failed")
                if outcome == "complete":
                    finish_step(observer, "statistics", torch.tensor([-1.0, 2.0]))
                elif outcome == "skipped":
                    observer.disable_fake_quant()
                observer.settle_collection(outcome)
                observer.invalidate_collection()
                for deliver in (
                    observer.collect,
                    lambda x: observer.observe(Observation(x, {})),
                    observer.observe_shape_only,
                ):
                    with self.assertRaisesRegex(
                        ObserverNotReadyError, "reset and recalibrate"
                    ):
                        deliver(torch.ones(2))
                with self.assertRaisesRegex(
                    ObserverNotReadyError, "reset and recalibrate"
                ):
                    observer.derive_candidate()
                observer.reset()
                self.assertTrue(observer.enabled)
                self.assertEqual(observer.fake_quant_enabled, outcome != "skipped")
                observer.collect(torch.tensor([-3.0, 4.0]))
                self.assertEqual(observer.step_observations, 1)
                self.assertEqual(observer.max_val.item(), 4.0)

    def test_skipped_policies_suppress_enabled_collection_and_preserve_valid_state(
        self,
    ):
        bypass = MinMaxObserver(name="bypass")
        bypass.disable_fake_quant()
        disabled = MinMaxObserver(name="disabled")
        disabled.collect(torch.tensor([-1.0, 2.0]))
        disabled.enabled = False
        for observer in (
            bypass,
            disabled,
            IdentityObserver(name="identity"),
            MXObserver(name="mx"),
        ):
            with self.subTest(observer=observer.name):
                # Stateless MX and bypass remain collection-enabled.
                before_count = observer.step_observations
                observer.settle_collection("skipped")
                observer.collect(torch.tensor([-100.0, 100.0]))
                self.assertEqual(observer.step_observations, before_count)
                self.assertEqual(observer._observed_shape, (2,))
                observer.validate_collection_ready()
                observer.derive_candidate()
        self.assertTrue(torch.isposinf(bypass.min_val))
        self.assertEqual(disabled.min_val.item(), -1.0)
        self.assertEqual(disabled.max_val.item(), 2.0)
        invalid = MinMaxObserver(name="invalid")
        invalid.collect(torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, "enabled numerical collection"):
            invalid.settle_collection("skipped")
        invalid.reset()
        invalid.enabled = False
        with self.assertRaisesRegex(ObserverNotReadyError, "calibration statistics"):
            invalid.settle_collection("skipped")

    def test_abandoning_failed_completed_work_preserves_failure_until_reset(self):
        observer = MinMaxObserver(name="failed_complete")
        finish_step(observer, "statistics", torch.tensor([-1.0, 2.0]))
        observer.settle_collection("complete")
        observer.invalidate_collection()
        observer.enabled = False
        observer.settle_collection("unavailable")
        self.assertFalse(observer.collection_complete)
        self.assertEqual(observer._completed_collection_steps, 1)
        self.assertEqual(observer.step_observations, 1)
        with self.assertRaisesRegex(ObserverNotReadyError, "reset and recalibrate"):
            observer.collect(torch.ones(2))
        with self.assertRaisesRegex(ObserverNotReadyError, "reset and recalibrate"):
            observer.derive_candidate()
        observer.disable_fake_quant()
        self.assertTrue(observer.needs_no_data_collection_reset)
        observer.reset_no_data_collection()
        observer.settle_collection("skipped")
        self.assertFalse(observer.enabled)
        self.assertFalse(observer.fake_quant_enabled)
        self.assertEqual(observer.derive_candidate().kind, "bypass")

    def test_default_unavailable_without_snapshot_can_recover_as_bypass(self):
        observer = MinMaxObserver(name="unvisited_disabled")
        observer.enabled = False
        observer.settle_collection("unavailable")
        self.assertIsNone(observer._collection_plan_snapshot)
        with self.assertRaisesRegex(ObserverNotReadyError, "unavailable"):
            observer.derive_candidate()
        observer.disable_fake_quant()
        self.assertTrue(observer.needs_no_data_collection_reset)
        observer.reset_no_data_collection()
        self.assertFalse(observer.needs_no_data_collection_reset)
        self.assertFalse(observer.enabled)
        self.assertFalse(observer.fake_quant_enabled)
        observer.settle_collection("skipped")
        observer.collect(torch.ones(2))
        self.assertEqual(observer.step_observations, 0)
        self.assertEqual(observer.derive_candidate().kind, "bypass")

    def test_unavailable_checkpoint_requires_reset_and_deepcopy_preserves_settlement(
        self,
    ):
        observer = MinMaxObserver(name="unavailable")
        observer.settle_collection("unavailable")
        copied = copy.deepcopy(observer)
        copied.collect(torch.tensor([-100.0, 100.0]))
        self.assertIsNone(observer._observed_shape)
        self.assertEqual(copied._observed_shape, (2,))
        self.assertEqual(copied.step_observations, 0)
        state_dict_copy = MinMaxObserver(name="unavailable")
        state_dict_copy.load_state_dict(copy.deepcopy(observer.state_dict()))
        stream = io.BytesIO()
        torch.save(observer, stream)
        stream.seek(0)
        module_copy = torch.load(stream, weights_only=False)
        for restored in (state_dict_copy, module_copy):
            with self.assertRaisesRegex(ObserverNotReadyError, "reset and recalibrate"):
                restored.collect(torch.ones(2))
            with self.assertRaisesRegex(ObserverNotReadyError, "reset and recalibrate"):
                restored.derive_candidate()
            restored.reset()
            restored.collect(torch.tensor([-1.0, 2.0]))
            self.assertEqual(restored.step_observations, 1)


class TestLegacyCollectionAdapter(unittest.TestCase):
    def test_collect_and_observe_each_update_statistics_once(self):
        observer = EMAObserver(name="activation", momentum=0.5)
        with patch.object(
            observer, "_update_stats", wraps=observer._update_stats
        ) as update:
            observer.collect(torch.tensor([-2.0, 4.0]))
            self.assertEqual(update.call_count, 1)
            observer.observe(
                Observation(torch.tensor([-6.0, 8.0]), {"extra": object()})
            )
            self.assertEqual(update.call_count, 2)
        # A duplicate update on either path changes this exact EMA value.
        self.assertEqual(observer.min_val.item(), -4.0)
        self.assertEqual(observer.max_val.item(), 6.0)
        observer.validate_collection_ready()
        self.assertIsNone(observer.frozen_state)

    def test_legacy_and_observation_paths_match_multiple_batches_and_qparams(self):
        batches = (
            torch.tensor([-1.0, 2.0]),
            torch.tensor([-4.0, 8.0]),
            torch.tensor([-2.0, 3.0]),
        )
        for observer_type in (
            MinMaxObserver,
            EMAObserver,
            MSEObserver,
            PercentileObserver,
        ):
            with self.subTest(observer=observer_type.__name__):
                legacy = observer_type(name="activation")
                adapted = observer_type(name="activation")
                for values in batches:
                    legacy.collect(values)
                    adapted.observe(Observation(values, {"unused": object()}))
                    self.assertTrue(torch.equal(legacy.min_val, adapted.min_val))
                    self.assertTrue(torch.equal(legacy.max_val, adapted.max_val))
                expected_scale, expected_zp = legacy.compute_qparams()
                actual_scale, actual_zp = adapted.compute_qparams()
                self.assertTrue(torch.equal(expected_scale, actual_scale))
                self.assertTrue(torch.equal(expected_zp, actual_zp))
                self.assertTrue(
                    torch.equal(
                        legacy.fake_quant(batches[-1]), adapted.fake_quant(batches[-1])
                    )
                )
        self.assertEqual(legacy.min_val.item(), -4.0)
        self.assertEqual(legacy.max_val.item(), 8.0)

    def test_explicit_default_step_requires_end_but_never_freezes_on_observation(self):
        observer = MinMaxObserver(name="activation")
        observer.begin_step("statistics")
        observer.collect(torch.tensor([-1.0, 2.0]))
        observer.collect(torch.tensor([-4.0, 8.0]))
        with self.assertRaisesRegex(ObserverNotReadyError, "statistics.*active"):
            observer.compute_qparams()
        self.assertFalse(observer.has_qparams)
        observer.end_step("statistics")
        observer.validate_collection_ready()
        self.assertIsNone(observer.frozen_state)
        candidate = observer.derive_candidate()
        self.assertEqual(candidate.provenance, "calibrated")
        self.assertEqual(observer.min_val.item(), -4.0)
        self.assertEqual(observer.max_val.item(), 8.0)
        with self.assertRaisesRegex(RuntimeError, "active collection step"):
            observer.collect(torch.tensor([-100.0, 100.0]))
        observer.reset()
        self.assertFalse(observer.collection_complete)
        observer.collect(torch.tensor([-2.0, 3.0]))
        observer.collect(torch.tensor([-3.0, 4.0]))
        self.assertEqual(observer.min_val.item(), -3.0)
        self.assertEqual(observer.max_val.item(), 4.0)
        observer.compute_qparams()
        self.assertIsNotNone(observer.frozen_state)

    def test_empty_disabled_and_frozen_collection_keep_existing_gates(self):
        observer = MinMaxObserver(name="activation")
        observer.collect(torch.empty(0))
        with self.assertRaisesRegex(
            ObserverNotReadyError, "missing or invalid calibration"
        ):
            observer.derive_candidate()
        observer.enabled = False
        observer.observe(
            Observation(torch.tensor([-100.0, 100.0]), {"extra": object()})
        )
        self.assertTrue(torch.isposinf(observer.min_val))
        observer.enabled = True
        observer.collect(torch.tensor([-1.0, 2.0]))
        observer.compute_qparams()
        snapshot = observer.require_frozen()
        observer.observe(Observation(torch.tensor([-100.0, 100.0]), {}))
        self.assertEqual(observer.min_val.item(), -1.0)
        self.assertEqual(observer.max_val.item(), 2.0)
        current = observer.require_frozen()
        assert current.scale is not None and snapshot.scale is not None
        self.assertTrue(torch.equal(current.scale, snapshot.scale))

    def test_legacy_stateless_restoration_keeps_candidate_and_collection_rules(self):
        for observer_type in (IdentityObserver, MXObserver):
            with self.subTest(observer=observer_type.__name__):
                original = observer_type(name="stateless")
                state = original.state_dict()
                state.pop("_extra_state")
                restored = observer_type(name="stateless")
                restored.load_state_dict(state)
                candidate = restored.derive_candidate()
                self.assertEqual(candidate.provenance, "stateless")
                self.assertEqual(
                    candidate.kind,
                    "identity" if observer_type is IdentityObserver else "mx",
                )
                self.assertIsNone(restored.frozen_state)
                with self.assertRaisesRegex(
                    ObserverNotReadyError, "reset and recalibrate"
                ):
                    restored.collect(torch.ones(2))
                restored.reset()
                restored.collect(torch.ones(2))
                self.assertIsNone(restored.compute_qparams())
                self.assertEqual(restored.require_frozen().provenance, "stateless")

    def test_stateless_and_bypass_policies_do_not_require_samples(self):
        for observer in (IdentityObserver(name="float"), MXObserver(name="mx")):
            with self.subTest(observer=type(observer).__name__):
                observer.validate_collection_ready()
                self.assertIsNone(observer.compute_qparams())
                self.assertIsNotNone(observer.frozen_state)
        bypass = MinMaxObserver(name="bypass")
        bypass.disable_fake_quant()
        bypass.validate_collection_ready()
        state = bypass.derive_candidate()
        self.assertEqual(state.kind, "bypass")
        bypass.install_candidate(state)
        values = torch.tensor([1.0, 2.0])
        self.assertIs(bypass.fake_quant(values), values)
