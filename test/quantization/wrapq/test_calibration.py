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

"""Model-agnostic collection through the public PTQ API and wrapper delivery."""

import copy
import dataclasses
import json
import unittest
from unittest.mock import Mock, patch

import torch

from tico.quantization import calibrate, CalibrationReport, convert, prepare
from tico.quantization.config import affine, no_quant, PTQConfig
from tico.quantization.wrapq import calibration
from tico.quantization.wrapq.dtypes import UINT8
from tico.quantization.wrapq.lifecycle import enable_calibration
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import (
    CollectionStep,
    Observation,
    ObserverNotReadyError,
)
from tico.quantization.wrapq.observers.ema import EMAObserver
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.quantizer import PTQQuantizer
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
    StaticObservationSource,
)
from torch import nn


class CountingObserver(MinMaxObserver):
    failure: str | None = None

    def reset(self):
        super().reset()
        self.updates = 0
        self.events = []

    def _begin_step(self, step):
        self.events.append(("begin", step.name))
        if getattr(self, "failure", None) == "begin":
            raise ValueError("injected begin")

    def _update_stats(self, x):
        self.updates += 1
        if getattr(self, "failure", None) == "observe":
            raise ValueError("injected observe")
        super()._update_stats(x)

    def _end_step(self, step):
        if getattr(self, "failure", None) == "end":
            raise ValueError("injected end")
        self.events.append(("end", step.name))


class TwoStepObserver(CountingObserver):
    def collection_steps(self):
        return (CollectionStep("range"), CollectionStep("refine"))


class ThreeStepObserver(CountingObserver):
    def collection_steps(self):
        return (
            CollectionStep("survey"),
            CollectionStep("histogram"),
            CollectionStep("score"),
        )


class GradientObserver(CountingObserver):
    def collection_steps(self):
        return (CollectionStep("range"), CollectionStep("gradient", requires_grad=True))


class ContextObserver(TwoStepObserver):
    def collection_steps(self):
        return (CollectionStep("range", required_context=frozenset({"gain"})),)

    def _observe(self, observation):
        self._update_stats(observation.tensor * observation.context["gain"])


class FinalReadinessObserver(CountingObserver):
    """An extension with an additional readiness check after collection settles."""

    def validate_statistics_ready(self, *, require_extent=True):
        super().validate_statistics_ready(require_extent=require_extent)
        if self._collection_settlement == "complete":
            raise ObserverNotReadyError("final readiness rejected")


class PendingExtentObserver(CountingObserver):
    """External extent stays unavailable until the final readiness validation."""

    extent_checks = 0

    def validate_statistics_ready(self, *, require_extent=True):
        if require_extent and self.authoritative_collection:
            self.extent_checks += 1
            # Preflight, pending-shape discovery, and post-pass validation fail.
            # Final validation succeeds, retaining the pending-shape reason.
            if self.extent_checks > 3:
                require_extent = False
        super().validate_statistics_ready(require_extent=require_extent)


class NoStepFailureObserver(IdentityObserver):
    """A no-data extension has no executable work to describe on failure."""

    def collection_plan(self):
        return ()

    def validate_statistics_ready(self, *, require_extent=True):
        raise ObserverNotReadyError("no-data policy is not ready")


class RuntimeWrapper(QuantModuleBase):
    def __init__(self, observer=None):
        super().__init__()
        self.obs = observer if observer is not None else CountingObserver(name="input")

    def _all_observers(self):
        return (self.obs,)

    def observation_sources(self):
        return (RuntimeObservationSource("input", self.obs),)

    def forward(self, x):
        return self._fq(x, self.obs) * 2


class ContextWrapper(RuntimeWrapper):
    def observation_sources(self):
        return (RuntimeObservationSource("contextual", self.obs, frozenset({"gain"})),)

    def forward(self, x):
        return self._fq(x, self.obs, context={"gain": 3.0})


class PairWrapper(RuntimeWrapper):
    """Two deliveries share lifecycle ownership, without losing either update."""

    def observation_sources(self):
        return (
            RuntimeObservationSource("left", self.obs),
            RuntimeObservationSource("right", self.obs),
        )

    def forward(self, x):
        return self._fq(x, self.obs) + self._fq(x + 1, self.obs)


class OptionalWrapper(RuntimeWrapper):
    def __init__(self):
        super().__init__()
        self.optional: MinMaxObserver = TwoStepObserver(name="optional")

    def _all_observers(self):
        return self.obs, self.optional

    def local_observer_groups(self):
        return {"required": (self.obs,), "extra": (self.optional,)}

    def observation_sources(self):
        return super().observation_sources() + (
            RuntimeObservationSource("optional", self.optional),
        )


class StaticWrapper(RuntimeWrapper):
    def __init__(self):
        super().__init__(TwoStepObserver(name="parameter"))
        self.first = nn.Parameter(torch.tensor([-1.0, 2.0]))
        self.second = nn.Parameter(torch.tensor([-3.0, 4.0]))

    def observation_sources(self):
        return (
            StaticObservationSource("first", self.obs, self.first_observation),
            StaticObservationSource("second", self.obs, self.second_observation),
        )

    def first_observation(self):
        return Observation(self.first, {})

    def second_observation(self):
        return Observation(self.second, {})


class GrowingWrapper(RuntimeWrapper):
    def _all_observers(self):
        return (self.obs, self.late) if hasattr(self, "late") else (self.obs,)

    def observation_sources(self):
        sources = super().observation_sources()
        if hasattr(self, "late"):
            sources += (RuntimeObservationSource("late", self.late),)
        return sources

    def forward(self, x):
        if not hasattr(self, "late"):
            self.late = CountingObserver(name="late")
        return super().forward(x)


class MissingSources(RuntimeWrapper):
    def observation_sources(self):
        return ()


class MutableDeclarationsWrapper(RuntimeWrapper):
    """Change declarations independently of registered module identities."""

    site = "input"
    context: frozenset[str] = frozenset()
    static = False
    optional = False

    def local_observer_groups(self):
        return {"extra" if self.optional else "required": (self.obs,)}

    def observation_sources(self):
        if self.static:
            return (
                StaticObservationSource(
                    self.site, self.obs, lambda: Observation(torch.ones(1), {})
                ),
            )
        return (RuntimeObservationSource(self.site, self.obs, self.context),)


class ConditionalRoot(QuantModuleBase):
    def __init__(self):
        super().__init__()
        self.main = RuntimeWrapper()
        self.branch = RuntimeWrapper(TwoStepObserver(name="conditional"))

    def _all_observers(self):
        return ()

    def _conditional_quant_subtrees(self):
        return {"extra": ("branch",)}

    def forward(self, x):
        return self.main(x)


def prepared_fixture(model):
    """Use the same real prepared-state construction as PR1 lifecycle tests."""
    enable_calibration(model)
    setattr(model, "tico_quantizer", PTQQuantizer(PTQConfig()))
    return model


def run_sample(model, sample):
    model(sample)


def hook_counts(model):
    return [
        (
            len(module._forward_hooks),
            len(module._forward_pre_hooks),
            "observe" in module.__dict__,
            "observe_shape_only" in module.__dict__,
        )
        for module in model.modules()
    ]


class TestCalibration(unittest.TestCase):
    def test_bound_failure_keeps_runtime_sites_step_pass_and_original_error(self):
        observer = TwoStepObserver(name="query_in")
        observer.config_path = "layers.0.self_attn.query_in"
        model = prepared_fixture(nn.ModuleDict({"wrapped": PairWrapper(observer)}))
        observer.failure = "observe"
        with self.assertRaises(RuntimeError) as raised:
            calibrate(
                model,
                data_factory=lambda: [torch.tensor([1.0])],
                forward_fn=lambda prepared, sample: prepared.get_submodule("wrapped")(
                    sample
                ),
            )
        message = str(raised.exception)
        self.assertIn("site wrapped.left, wrapped.right", message)
        self.assertIn("(override address: 'layers.0.self_attn.query_in')", message)
        self.assertIn("step 'range', pass 1", message)
        self.assertIn("injected observe", message)
        self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_unknown_and_legacy_ancestry_does_not_advertise_override_address(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                observer = CountingObserver(name="local_input")
                if legacy:
                    del observer.config_path
                model = prepared_fixture(RuntimeWrapper(observer))
                observer.failure = "observe"
                with self.assertRaises(RuntimeError) as raised:
                    calibrate(
                        model,
                        data_factory=lambda: [torch.tensor([1.0])],
                        forward_fn=run_sample,
                    )
                self.assertIn("site input", str(raised.exception))
                self.assertIn("injected observe", str(raised.exception))
                self.assertEqual(observer.diagnostic_name, "local_input")
                self.assertNotIn("override address", str(raised.exception))

    def test_optional_readiness_failures_report_known_override_address(self):
        for phase in ("initial", "pending_shape", "final", "unvisited"):
            with self.subTest(phase=phase):
                model = OptionalWrapper()
                if phase == "initial":
                    model.optional = CountingObserver(name="optional")
                    original_failure = "collection is unavailable"
                elif phase == "pending_shape":
                    model.optional = PendingExtentObserver(
                        name="optional",
                        qscheme=QScheme.PER_CHANNEL_ASYMM,
                        channel_axis=0,
                    )
                    original_failure = "extent"
                elif phase == "final":
                    model.optional = FinalReadinessObserver(name="optional")
                    original_failure = "final readiness rejected"
                else:
                    original_failure = "collection is unavailable"
                prepared_fixture(model)
                observer = model.optional
                observer.config_path = "branch.optional"
                if phase == "initial":
                    observer.enabled = False
                    # Inspect the real preflight result before final readiness runs.
                    work = calibration._preflight(model)
                    reason = next(w.reason for w in work if w.observer is observer)
                    self.assertIn("missing or invalid calibration statistics", reason)
                    self.assertIn("(override address: 'branch.optional')", reason)
                elif phase == "pending_shape":
                    observer.load_qparams(torch.ones(2), torch.zeros(2))

                def callback(prepared, sample):
                    prepared(sample)
                    if phase == "final":
                        prepared._fq(sample, prepared.optional)

                report = calibrate(
                    model,
                    data_factory=lambda: [torch.tensor([1.0, 2.0])],
                    forward_fn=callback,
                )
                site = next(s for s in report.sites if s.observer == "optional")
                self.assertEqual(site.status, "unavailable")
                self.assertEqual(site.sites, ("optional",))
                self.assertEqual(site.sources, ("runtime",))
                self.assertIn(original_failure, site.reason)
                self.assertIn("(override address: 'branch.optional')", site.reason)
                self.assertEqual(site.reason.count("override address"), 1)
                if phase == "pending_shape":
                    assert isinstance(observer, PendingExtentObserver)
                    self.assertEqual(observer.extent_checks, 4)

    def test_static_preflight_failure_does_not_repeat_enriched_context(self):
        class InvalidStaticWrapper(StaticWrapper):
            def first_observation(self):
                raise ValueError("invalid static data")

        model = prepared_fixture(InvalidStaticWrapper())
        model.obs.config_path = "projection.weight"
        with self.assertRaises(RuntimeError) as raised:
            calibrate(model, data_factory=list, forward_fn=run_sample)
        message = str(raised.exception)
        self.assertIn("site first, second", message)
        self.assertIn("step 'range', pass static", message)
        self.assertIn("static resolver failed: invalid static data", message)
        self.assertEqual(message.count("override address: 'projection.weight'"), 1)
        cause = raised.exception.__cause__
        assert isinstance(cause, RuntimeError)
        self.assertIsInstance(cause.__cause__, ValueError)

    def test_no_step_no_data_failure_preserves_original_error(self):
        model = prepared_fixture(RuntimeWrapper(NoStepFailureObserver(name="input")))
        model.obs.config_path = "branch.input"
        with self.assertRaises(ObserverNotReadyError) as raised:
            calibrate(model, data_factory=list, forward_fn=run_sample)
        message = str(raised.exception)
        self.assertIn("no-data policy is not ready", message)
        self.assertIn("site input (override address: 'branch.input')", message)
        self.assertNotIn("step ", message)

    def test_fatal_optional_preflight_readiness_keeps_context_and_cause(self):
        for fatal_policy in ("enabled", "authoritative"):
            for ancestry in ("bound", "unbound", "legacy"):
                with self.subTest(fatal_policy=fatal_policy, ancestry=ancestry):
                    observer = NoStepFailureObserver(name="local_optional")
                    model = OptionalWrapper()
                    model.add_module("optional", observer)
                    prepared_fixture(model)
                    if ancestry == "bound":
                        observer.config_path = "branch.optional"
                    elif ancestry == "legacy":
                        del observer.config_path
                    if fatal_policy == "enabled":
                        observer.enabled = True
                        self.assertFalse(observer.authoritative_collection)
                    else:
                        observer.compute_qparams()
                        self.assertTrue(observer.authoritative_collection)
                        self.assertFalse(observer.enabled)
                    self.assertEqual(observer.collection_plan(), ())
                    factory, callback = Mock(), Mock()
                    with self.assertRaises(ObserverNotReadyError) as raised:
                        calibrate(model, data_factory=factory, forward_fn=callback)
                    address = (
                        " (override address: 'branch.optional')"
                        if ancestry == "bound"
                        else ""
                    )
                    self.assertEqual(
                        str(raised.exception),
                        f"Calibration site optional{address}, pass static: "
                        "no-data policy is not ready",
                    )
                    self.assertNotIn("step ", str(raised.exception))
                    cause = raised.exception.__cause__
                    self.assertIsInstance(cause, ObserverNotReadyError)
                    self.assertEqual(str(cause), "no-data policy is not ready")
                    factory.assert_not_called()
                    callback.assert_not_called()

    def test_success_and_skipped_reasons_and_report_schema_are_unchanged(self):
        model = prepare(nn.Linear(2, 2, bias=False), PTQConfig(activation=no_quant()))
        report = calibrate(model, data_factory=list, forward_fn=run_sample)
        self.assertEqual(
            {site.reason for site in report.sites},
            {"", "policy requires no numerical collection"},
        )
        for site in report.sites:
            self.assertEqual(
                tuple(dataclasses.asdict(site)),
                ("observer", "sites", "sources", "steps", "status", "reason"),
            )

    def test_public_api_rejects_unprepared_converted_and_unsupported(self):
        with self.assertRaisesRegex(RuntimeError, "prepare"):
            calibrate(nn.Linear(2, 2), data_factory=list, forward_fn=run_sample)
        model = prepare(nn.Linear(2, 2), PTQConfig())
        calibrate(model, data_factory=lambda: [torch.ones(1, 2)], forward_fn=run_sample)
        converted = convert(model)
        with self.assertRaisesRegex(RuntimeError, "prepare"):
            calibrate(converted, data_factory=list, forward_fn=run_sample)
        unsupported = nn.Identity()
        setattr(unsupported, "tico_quantizer", object())
        with self.assertRaisesRegex(TypeError, "PTQ|WrapQ|backend|unsupported"):
            calibrate(unsupported, data_factory=list, forward_fn=run_sample)

    def test_mixed_local_steps_share_three_runtime_passes(self):
        observers = (
            CountingObserver(name="one"),
            TwoStepObserver(name="two"),
            ThreeStepObserver(name="three"),
        )
        model = prepared_fixture(nn.Sequential(*(RuntimeWrapper(o) for o in observers)))
        model.train()
        model[1].eval()
        flags = [m.training for m in model.modules()]
        handle = model.tico_quantizer
        factory = Mock(
            side_effect=lambda: iter(
                (torch.tensor([-1.0, 2.0]), torch.tensor([-3.0, 4.0]))
            )
        )
        outputs = []

        def callback(prepared, sample):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(
                all(
                    m._mode is Mode.CALIB
                    for m in prepared
                    if isinstance(m, QuantModuleBase)
                )
            )
            self.assertTrue(
                all(o.frozen_state is None and not o.has_qparams for o in observers)
            )
            outputs.append(prepared(sample))
            return object()

        report = calibrate(model, data_factory=factory, forward_fn=callback)
        self.assertIsInstance(report, CalibrationReport)
        self.assertEqual(report.runtime_passes, 3)
        self.assertEqual([(p.items, p.calls) for p in report.passes], [(2, 2)] * 3)
        self.assertEqual(factory.call_count, 3)
        self.assertEqual([o.updates for o in observers], [2, 4, 6])
        for observer in observers:
            self.assertEqual(
                observer.events,
                [
                    (boundary, step.name)
                    for step in observer.collection_steps()
                    for boundary in ("begin", "end")
                ],
            )
            self.assertTrue(observer.collection_complete)
        self.assertEqual(flags, [m.training for m in model.modules()])
        self.assertIs(model.tico_quantizer, handle)
        for index in range(2):
            self.assertTrue(torch.equal(outputs[index], outputs[index + 2]))
            self.assertTrue(torch.equal(outputs[index], outputs[index + 4]))

    def test_callback_invocations_are_distinct_from_model_forwards(self):
        model = prepared_fixture(RuntimeWrapper(TwoStepObserver(name="twice")))
        samples = [{"opaque": torch.tensor([1.0])}, {"opaque": torch.tensor([3.0])}]

        def callback(prepared, sample):
            prepared(sample["opaque"])
            prepared(sample["opaque"] + 1)

        report = calibrate(model, data_factory=lambda: samples, forward_fn=callback)
        self.assertEqual([(p.items, p.calls) for p in report.passes], [(2, 2), (2, 2)])
        self.assertEqual(model.obs.updates, 8)

    def test_shared_observer_lifecycle_once_and_deliveries_preserved(self):
        model = prepared_fixture(PairWrapper(TwoStepObserver(name="shared")))
        model.alias = model.obs
        report = calibrate(
            model, data_factory=lambda: [torch.tensor([1.0])], forward_fn=run_sample
        )
        self.assertEqual(report.sites[0].observer, "obs")
        self.assertEqual(report.sites[0].sites, ("left", "right"))
        self.assertEqual(model.obs.updates, 4)
        self.assertEqual(len(model.obs.events), 4)
        self.assertIs(model.alias, model.obs)

    def test_arbitrary_containers_and_wrapper_aliases_keep_once_only_boundaries(self):
        root = nn.Module()
        child = RuntimeWrapper(TwoStepObserver(name="aliased"))
        root.sites = nn.ModuleDict({"main": child})
        root.alias = child
        prepared_fixture(root)

        def callback(prepared, sample):
            prepared.sites["main"](sample)
            prepared.alias(sample + 1)

        calibrate(root, data_factory=lambda: [torch.tensor([1.0])], forward_fn=callback)
        self.assertEqual(child.obs.updates, 4)
        self.assertEqual(len(child.obs.events), 4)
        self.assertIs(root.sites["main"], root.alias)
        convert(root)
        self.assertIsNotNone(child.obs.frozen_state)

    def test_observer_inventory_changes_during_forward_are_rejected(self):
        model = prepared_fixture(GrowingWrapper())
        with self.assertRaisesRegex(
            RuntimeError, "structure changed|inventory changed"
        ):
            calibrate(
                model, data_factory=lambda: [torch.tensor([1.0])], forward_fn=run_sample
            )
        self.assertFalse(model.obs.collection_complete)
        with self.assertRaises(RuntimeError):
            convert(model)
        self.assertTrue(hasattr(model, "tico_quantizer"))

    def test_runner_validation_once_per_distinct_wrapper_per_invocation(self):
        first = RuntimeWrapper(ThreeStepObserver(name="first"))
        second = RuntimeWrapper(TwoStepObserver(name="second"))
        root = prepared_fixture(nn.ModuleDict({"first": first, "second": second}))
        root.alias = first
        first.alias = first.obs

        def callback(prepared, sample):
            prepared["first"](sample)
            prepared["second"](sample)
            prepared.alias(sample)

        with (
            patch.object(
                first,
                "validate_calibration_runner",
                wraps=first.validate_calibration_runner,
            ) as validate_first,
            patch.object(
                second,
                "validate_calibration_runner",
                wraps=second.validate_calibration_runner,
            ) as validate_second,
        ):
            for invocation in (1, 2):
                report = calibrate(
                    root,
                    data_factory=lambda: [torch.tensor([-1.0, 2.0])] * 3,
                    forward_fn=callback,
                )
                self.assertEqual(report.runtime_passes, 3)
                self.assertEqual(validate_first.call_count, invocation)
                self.assertEqual(validate_second.call_count, invocation)
        self.assertEqual(first.obs.updates, 18)
        self.assertEqual(second.obs.updates, 6)
        convert(root)

    def test_rejecting_runner_validation_preserves_existing_statistics(self):
        model = prepared_fixture(RuntimeWrapper())
        model.obs.collect(torch.tensor([-9.0, 10.0]))
        before = hook_counts(model)
        factory, callback = Mock(), Mock()
        with (
            patch.object(
                model,
                "validate_calibration_runner",
                side_effect=RuntimeError("unsupported runner wrapper"),
            ) as validate,
            patch.object(model.obs, "reset", wraps=model.obs.reset) as reset,
        ):
            with self.assertRaisesRegex(RuntimeError, "unsupported runner wrapper"):
                calibrate(model, data_factory=factory, forward_fn=callback)
            validate.assert_called_once_with()
            reset.assert_not_called()
        factory.assert_not_called()
        callback.assert_not_called()
        self.assertEqual(model.obs.updates, 1)
        self.assertEqual(model.obs.min_val.item(), -9.0)
        self.assertEqual(model.obs.max_val.item(), 10.0)
        self.assertEqual(hook_counts(model), before)

    def test_full_inventory_inspection_scales_with_passes_not_samples(self):
        for observer_type, passes in ((CountingObserver, 1), (ThreeStepObserver, 3)):
            counts = []
            for samples in (1, 5):
                with self.subTest(passes=passes, samples=samples):
                    model = prepared_fixture(
                        RuntimeWrapper(observer_type(name="count"))
                    )
                    with (
                        patch.object(
                            calibration, "_inventory", wraps=calibration._inventory
                        ) as inventory,
                        patch.object(
                            calibration, "_sources", wraps=calibration._sources
                        ) as sources,
                    ):
                        report = calibrate(
                            model,
                            data_factory=lambda: [torch.tensor([-1.0, 2.0])] * samples,
                            forward_fn=run_sample,
                        )
                    self.assertEqual(report.runtime_passes, passes)
                    self.assertEqual(model.obs.updates, passes * samples)
                    self.assertGreaterEqual(inventory.call_count, passes + 1)
                    self.assertGreaterEqual(sources.call_count, passes + 1)
                    counts.append((inventory.call_count, sources.call_count))
            self.assertEqual(counts[0], counts[1])

    def test_registered_identity_changes_fail_before_the_next_callback(self):
        for kind in ("observer", "wrapper"):
            for operation in ("add", "remove", "replace"):
                with self.subTest(kind=kind, operation=operation):
                    original = RuntimeWrapper(TwoStepObserver(name="original"))
                    root = prepared_fixture(nn.ModuleDict({"main": original}))
                    observer = original.obs
                    before = hook_counts(root)
                    callbacks = 0

                    def callback(prepared, sample):
                        nonlocal callbacks
                        callbacks += 1
                        prepared["main"](sample)
                        target, name = (
                            (original, "obs")
                            if kind == "observer"
                            else (prepared, "main")
                        )
                        replacement_observer = type(observer)(name=observer.name)
                        replacement = (
                            replacement_observer
                            if kind == "observer"
                            else RuntimeWrapper(replacement_observer)
                        )
                        if operation == "add":
                            # This observer is registered but absent from ownership declarations.
                            target.add_module("new_site", replacement)
                        elif operation == "remove":
                            delattr(target, name)
                        else:
                            setattr(target, name, replacement)

                    with self.assertRaisesRegex(
                        RuntimeError, "runtime pass 1.*structure changed"
                    ):
                        calibrate(
                            root,
                            data_factory=lambda: [torch.tensor([1.0])] * 3,
                            forward_fn=callback,
                        )
                    self.assertEqual(callbacks, 1)
                    self.assertEqual(observer.updates, 1)
                    self.assertFalse(observer.collection_complete)
                    self.assertEqual(observer.events, [("begin", "range")])
                    self.assertTrue(root._tico_calibration_failed)
                    self.assertNotIn("observe", observer.__dict__)
                    self.assertNotIn("observe_shape_only", observer.__dict__)
                    with self.assertRaisesRegex(RuntimeError, "failed|calibrat"):
                        convert(root)
                    if operation == "add":
                        delattr(original if kind == "observer" else root, "new_site")
                    elif kind == "observer":
                        original.obs = observer
                    else:
                        root.main = original
                    self.assertEqual(hook_counts(root), before)

                    def retry_callback(prepared, sample):
                        prepared["main"](sample)

                    report = calibrate(
                        root,
                        data_factory=lambda: [torch.tensor([-2.0, 3.0])],
                        forward_fn=retry_callback,
                    )
                    self.assertEqual(report.runtime_passes, 2)
                    self.assertTrue(observer.collection_complete)
                    convert(root)

    def test_declaration_changes_fail_at_pass_boundary_before_step_completion(self):
        for declaration, changed in (
            ("site", "renamed"),
            ("context", frozenset({"gain"})),
            ("static", True),
            ("optional", True),
        ):
            for mutation_pass in (1, 2):
                with self.subTest(declaration=declaration, pass_index=mutation_pass):
                    model = prepared_fixture(
                        MutableDeclarationsWrapper(TwoStepObserver(name="declaration"))
                    )
                    initial = getattr(model, declaration)
                    identities = tuple(model.modules())
                    before = hook_counts(model)
                    callbacks = 0

                    def callback(prepared, sample):
                        nonlocal callbacks
                        callbacks += 1
                        prepared(sample)
                        if callbacks > 2 * (mutation_pass - 1):
                            setattr(prepared, declaration, changed)

                    with patch.object(
                        model.obs, "end_step", wraps=model.obs.end_step
                    ) as end:
                        with self.assertRaisesRegex(
                            RuntimeError,
                            f"runtime pass {mutation_pass}.*inventory changed during calibration",
                        ):
                            calibrate(
                                model,
                                data_factory=lambda: [
                                    torch.tensor([1.0]),
                                    torch.tensor([2.0]),
                                ],
                                forward_fn=callback,
                            )
                        self.assertEqual(end.call_count, mutation_pass - 1)
                    self.assertEqual(callbacks, 2 * mutation_pass)
                    self.assertEqual(tuple(model.modules()), identities)
                    expected_events = [("begin", "range")]
                    if mutation_pass == 2:
                        expected_events += [("end", "range"), ("begin", "refine")]
                    self.assertEqual(model.obs.events, expected_events)
                    self.assertEqual(
                        model.obs.active_collection_step.name,
                        "range" if mutation_pass == 1 else "refine",
                    )
                    self.assertFalse(model.obs.collection_complete)
                    self.assertTrue(model._tico_calibration_failed)
                    self.assertEqual(hook_counts(model), before)
                    with self.assertRaisesRegex(RuntimeError, "failed|calibrat"):
                        convert(model)
                    setattr(model, declaration, initial)
                    report = calibrate(
                        model,
                        data_factory=lambda: [torch.tensor([-2.0, 3.0])],
                        forward_fn=run_sample,
                    )
                    self.assertEqual(report.runtime_passes, 2)
                    self.assertEqual(model.obs.updates, 2)
                    self.assertTrue(model.obs.collection_complete)
                    self.assertEqual(hook_counts(model), before)
                    convert(model)

    def test_empty_optional_pass_still_checks_declarations(self):
        model = MutableDeclarationsWrapper(TwoStepObserver(name="empty_optional"))
        model.optional = True
        prepared_fixture(model)
        callback = Mock()

        def factory():
            model.site = "changed"
            return iter(())

        with patch.object(model.obs, "end_step", wraps=model.obs.end_step) as end:
            with self.assertRaisesRegex(
                RuntimeError, "runtime pass 1.*inventory changed during calibration"
            ):
                calibrate(model, data_factory=factory, forward_fn=callback)
            end.assert_not_called()
        callback.assert_not_called()
        self.assertFalse(model.obs.collection_complete)
        self.assertTrue(model._tico_calibration_failed)
        with self.assertRaisesRegex(RuntimeError, "failed|calibrat"):
            convert(model)

    def test_lazy_decomposed_conv3d_rejects_runner_but_preserves_manual_path(self):
        original = nn.Conv3d(1, 1, 3, bias=False).eval()
        with torch.no_grad():
            original.weight.fill_(0.25)
        model = prepare(copy.deepcopy(original), PTQConfig())
        factory = Mock()
        with self.assertRaisesRegex(RuntimeError, "lazy|dynamic|Conv3|inventory"):
            calibrate(model, data_factory=factory, forward_fn=run_sample)
        factory.assert_not_called()
        x = torch.ones(1, 1, 3, 3, 3)
        # Temporal slice accumulation changes FP32 summation order.
        torch.testing.assert_close(model(x), original(x), atol=1e-6, rtol=1e-6)
        convert(model)

    def test_public_runner_matches_manual_minmax_and_ema(self):
        for observer in (MinMaxObserver, EMAObserver):
            with self.subTest(observer=observer.__name__):
                config = PTQConfig(activation=affine(UINT8, observer=observer))
                original = nn.Linear(2, 1, bias=False).eval()
                with torch.no_grad():
                    original.weight.copy_(torch.tensor([[1.0, 2.0]]))
                manual = prepare(copy.deepcopy(original), config)
                automatic = prepare(copy.deepcopy(original), config)
                batches = [torch.tensor([[-2.0, 1.0]]), torch.tensor([[-5.0, 4.0]])]
                for batch in batches:
                    manual(batch)
                calibrate(
                    automatic, data_factory=lambda: batches, forward_fn=run_sample
                )
                for left, right in zip(
                    manual.wrapped._all_observers(), automatic.wrapped._all_observers()
                ):
                    self.assertTrue(torch.equal(left.min_val, right.min_val))
                    self.assertTrue(torch.equal(left.max_val, right.max_val))
                convert(manual)
                convert(automatic)
                for left, right in zip(
                    manual.wrapped._all_observers(), automatic.wrapped._all_observers()
                ):
                    self.assertTrue(
                        torch.equal(
                            left.require_frozen().scale, right.require_frozen().scale
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            left.require_frozen().zero_point,
                            right.require_frozen().zero_point,
                        )
                    )

    def test_public_prepare_defers_explicit_static_steps_and_reads_live_weight(self):
        config = PTQConfig(
            activation=no_quant(), weight=affine(UINT8, observer=TwoStepObserver)
        )
        model = prepare(nn.Linear(2, 2, bias=False), config)
        weight = model.wrapped.obs_weight
        self.assertEqual(weight.updates, 0)
        model.wrapped.module.weight = nn.Parameter(
            torch.tensor([[-8.0, 2.0], [-3.0, 7.0]])
        )
        factory, callback = Mock(), Mock()
        report = calibrate(model, data_factory=factory, forward_fn=callback)
        self.assertEqual(report.runtime_passes, 0)
        factory.assert_not_called()
        callback.assert_not_called()
        self.assertEqual(weight.updates, 2)
        self.assertTrue(torch.equal(weight.min_val, torch.tensor([-8.0, -3.0])))
        self.assertTrue(torch.equal(weight.max_val, torch.tensor([2.0, 7.0])))
        convert(model)

    def test_static_multiplicity_is_once_per_source_per_local_step(self):
        model = prepared_fixture(StaticWrapper())
        factory, callback = Mock(), Mock()
        report = calibrate(model, data_factory=factory, forward_fn=callback)
        self.assertEqual(report.runtime_passes, 0)
        self.assertEqual(model.obs.updates, 4)
        self.assertEqual(len(model.obs.events), 4)
        factory.assert_not_called()
        callback.assert_not_called()

    def test_legacy_preparation_is_not_counted_again_in_runner_cycle(self):
        model = prepare(
            nn.Linear(2, 2, bias=False),
            PTQConfig(
                activation=no_quant(), weight=affine(UINT8, observer=CountingObserver)
            ),
        )
        self.assertEqual(model.wrapped.obs_weight.updates, 1)
        calibrate(model, data_factory=Mock(), forward_fn=Mock())
        self.assertEqual(model.wrapped.obs_weight.updates, 1)

    def test_exhausted_one_shot_and_empty_replay_fail(self):
        for factory_kind in ("same_iterator", "empty"):
            with self.subTest(factory_kind=factory_kind):
                model = prepared_fixture(RuntimeWrapper(TwoStepObserver(name="replay")))
                iterator = iter([torch.tensor([1.0])])
                factory = (
                    (lambda: iterator) if factory_kind == "same_iterator" else list
                )
                with self.assertRaisesRegex(
                    RuntimeError, "empty|exhaust|iterator|replay"
                ):
                    calibrate(model, data_factory=factory, forward_fn=run_sample)
                self.assertFalse(model.obs.collection_complete)
                with self.assertRaises(RuntimeError):
                    convert(model)

    def test_changed_replay_count_fails(self):
        model = prepared_fixture(RuntimeWrapper(TwoStepObserver(name="replay")))
        factory = Mock(
            side_effect=[
                [torch.tensor([1.0]), torch.tensor([2.0])],
                [torch.tensor([1.0])],
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "count|replay|items"):
            calibrate(model, data_factory=factory, forward_fn=run_sample)
        self.assertFalse(model.obs.collection_complete)

    def test_callback_resets_its_sample_local_execution_state(self):
        model = prepared_fixture(RuntimeWrapper(TwoStepObserver(name="cache")))
        cache: list[float] = []
        outputs = []

        def callback(prepared, sample):
            cache.clear()
            for token in sample:
                cache.append(token)
                outputs.append(prepared(torch.tensor([sum(cache)])))

        report = calibrate(
            model, data_factory=lambda: [[1.0, 2.0], [4.0]], forward_fn=callback
        )
        self.assertEqual(report.runtime_passes, 2)
        self.assertEqual([x.item() for x in outputs], [2.0, 6.0, 8.0] * 2)
        self.assertEqual(model.obs.updates, 6)

    def test_required_unvisited_and_all_empty_observations_fail(self):
        for no_visit in (False, True):
            with self.subTest(no_visit=no_visit):
                model = prepared_fixture(RuntimeWrapper())
                callback = (lambda model, sample: None) if no_visit else run_sample
                with self.assertRaisesRegex(
                    RuntimeError, "input|observation|statistic|visit|empty"
                ):
                    calibrate(
                        model,
                        data_factory=lambda: [torch.empty(0)],
                        forward_fn=callback,
                    )
                self.assertFalse(model.obs.collection_complete)
                with self.assertRaises(RuntimeError):
                    convert(model)

    def test_optional_only_empty_iterable_reports_unavailable_work(self):
        model = RuntimeWrapper(TwoStepObserver(name="optional_only"))
        with patch.object(
            model, "local_observer_groups", return_value={"extra": (model.obs,)}
        ):
            prepared_fixture(model)
            callback = Mock()
            report = calibrate(model, data_factory=list, forward_fn=callback)
            self.assertEqual(report.runtime_passes, 1)
            self.assertEqual([(p.items, p.calls) for p in report.passes], [(0, 0)])
            callback.assert_not_called()
            self.assertFalse(model.obs.collection_complete)
            self.assertEqual(model.obs.updates, 0)
            self.assertEqual(report.sites[0].status, "unavailable")
            self.assertTrue(report.sites[0].reason)
            convert(model)
            self.assertFalse(model.has_capability("extra"))
            self.assertIsNone(model.obs.frozen_state)

    def test_optional_unvisited_work_remains_incomplete_and_unavailable(self):
        model = prepared_fixture(OptionalWrapper())
        report = calibrate(
            model, data_factory=lambda: [torch.tensor([1.0])], forward_fn=run_sample
        )
        self.assertEqual(report.runtime_passes, 1)
        self.assertFalse(model.optional.collection_complete)
        self.assertEqual(model.optional.updates, 0)
        convert(model)
        self.assertFalse(model.has_capability("extra"))
        self.assertIsNone(model.optional.frozen_state)

    def test_unavailable_optional_delivery_stays_shape_only_during_and_after_run(self):
        model = OptionalWrapper()
        model.obs = TwoStepObserver(name="required")
        model.optional = TwoStepObserver(
            name="optional_channels",
            qscheme=QScheme.PER_CHANNEL_ASYMM,
            channel_axis=0,
        )
        prepared_fixture(model)
        calls = 0

        def callback(prepared, sample):
            nonlocal calls
            calls += 1
            prepared(sample)
            if calls == 2:
                prepared._fq(torch.full((2, 1), 99.0), prepared.optional)
                self.assertEqual(prepared.optional.step_observations, 0)
                self.assertIsNone(prepared.optional.active_collection_step)

        report = calibrate(
            model, data_factory=lambda: [torch.ones(2, 1)], forward_fn=callback
        )
        optional = model.optional
        self.assertEqual(report.runtime_passes, 2)
        site = next(site for site in report.sites if site.observer == "optional")
        self.assertEqual(site.status, "unavailable")
        self.assertEqual([step.observations for step in site.steps], [0, 0])
        self.assertEqual(optional.events, [("begin", "range")])
        self.assertFalse(optional.collection_complete)
        self.assertEqual(optional._completed_collection_steps, 0)
        self.assertEqual(optional.updates, 0)
        for deliver in (
            optional.collect,
            lambda x: optional.observe(Observation(x, {})),
            lambda x: model._fq(x, optional),
        ):
            deliver(torch.full((2, 3), -1000.0))
            with self.assertRaisesRegex(RuntimeError, "channel|extent|shape"):
                deliver(torch.ones(3, 1))
        self.assertEqual(optional.updates, 0)
        self.assertEqual(optional.step_observations, 0)
        self.assertTrue(torch.isposinf(optional.min_val).all())
        self.assertTrue(torch.isneginf(optional.max_val).all())
        with self.assertRaisesRegex(RuntimeError, "unfinished|unavailable|incomplete"):
            optional.validate_collection_ready()
        with self.assertRaises(RuntimeError):
            optional.validate_statistics_ready()
        convert(model)
        self.assertFalse(model.has_capability("extra"))
        self.assertIsNone(optional.frozen_state)

    def test_runner_completion_allows_shape_only_delivery_without_manual_shortcut(self):
        first = CountingObserver(name="first")
        later = TwoStepObserver(name="later")
        model = prepared_fixture(
            nn.Sequential(RuntimeWrapper(first), RuntimeWrapper(later))
        )
        factory = Mock(side_effect=[[torch.tensor([1.0])], [torch.tensor([100.0])]])
        report = calibrate(model, data_factory=factory, forward_fn=run_sample)
        for deliver in (
            first.collect,
            lambda x: first.observe(Observation(x, {})),
            lambda x: model[0](x),
        ):
            deliver(torch.tensor([-1000.0]))
        self.assertEqual(first.updates, 1)
        self.assertEqual(first.step_observations, 1)
        self.assertEqual(first.min_val.item(), 1.0)
        self.assertEqual(first.max_val.item(), 1.0)
        self.assertEqual(later.updates, 2)
        self.assertEqual(later.max_val.item(), 200.0)
        self.assertEqual(report.sites[0].steps[0].observations, 1)

        manual = CountingObserver(name="manual")
        manual.begin_step("statistics")
        manual.collect(torch.tensor([1.0]))
        manual.end_step("statistics")
        with self.assertRaisesRegex(RuntimeError, "active collection step|begin_step"):
            manual.collect(torch.tensor([100.0]))

    def test_deepcopy_inside_callback_retains_independent_live_collection(self):
        model = prepared_fixture(RuntimeWrapper(TwoStepObserver(name="copied_live")))
        copies: list[RuntimeWrapper] = []

        def callback(prepared, sample):
            prepared(sample)
            if copies:
                return
            copied = copy.deepcopy(prepared)
            copies.append(copied)
            self.assertIsNot(copied.obs, prepared.obs)
            self.assertEqual(copied.obs.active_collection_step.name, "range")
            self.assertEqual(copied.obs.step_observations, 1)
            self.assertEqual(copied.obs.events, prepared.obs.events)
            for observer in (prepared.obs, copied.obs):
                self.assertNotIn("observe", observer.__dict__)
                self.assertNotIn("observe_shape_only", observer.__dict__)
            copied(torch.tensor([1000.0]))
            self.assertEqual(copied.obs.updates, 2)
            self.assertEqual(copied.obs.step_observations, 2)
            self.assertEqual(copied.obs.max_val.item(), 1000.0)
            self.assertEqual(prepared.obs.updates, 1)
            self.assertEqual(prepared.obs.step_observations, 1)
            self.assertEqual(prepared.obs.max_val.item(), 2.0)
            # A copy has no ownership or diagnostic binding to the outer run.
            copy_report = calibrate(
                copied,
                data_factory=lambda: [torch.tensor([500.0])],
                forward_fn=run_sample,
            )
            self.assertEqual(copy_report.runtime_passes, 2)
            self.assertEqual(copied.obs.min_val.item(), 500.0)
            self.assertEqual(prepared.obs.max_val.item(), 2.0)

        report = calibrate(
            model,
            data_factory=lambda: [torch.tensor([-1.0, 2.0])],
            forward_fn=callback,
        )
        self.assertEqual(model.obs.updates, 2)
        self.assertEqual(model.obs.step_observations, 1)
        self.assertEqual(model.obs.max_val.item(), 2.0)
        self.assertEqual([s.observations for s in report.sites[0].steps], [1, 1])
        self.assertEqual(copies[0].obs.max_val.item(), 500.0)
        for prepared in (model, copies[0]):
            self.assertNotIn("observe", prepared.obs.__dict__)
            self.assertNotIn("observe_shape_only", prepared.obs.__dict__)
            quantized = convert(prepared, inplace=False)
            self.assertIsNone(prepared.obs.frozen_state)
            self.assertIsNotNone(quantized.obs.frozen_state)

    def test_overlapping_runs_reject_before_mutation_and_release_ownership(self):
        for distinct_root in (False, True):
            with self.subTest(distinct_root=distinct_root):
                shared = RuntimeWrapper(TwoStepObserver(name="shared_owner"))
                outer = prepared_fixture(nn.Sequential(shared))
                inner = (
                    prepared_fixture(nn.Sequential(shared)) if distinct_root else outer
                )
                rejected = []

                def callback(prepared, sample):
                    prepared(sample)
                    observer = shared.obs
                    before = (
                        observer.min_val.clone(),
                        observer.max_val.clone(),
                        observer.step_observations,
                        observer.active_collection_step,
                        list(observer.events),
                        getattr(inner, "_tico_calibration_failed", None),
                        observer._requires_recalibration,
                    )
                    with self.assertRaisesRegex(
                        RuntimeError, "overlap|active.*run|already.*calibrat"
                    ):
                        calibrate(inner, data_factory=list, forward_fn=run_sample)
                    rejected.append(True)
                    self.assertTrue(torch.equal(observer.min_val, before[0]))
                    self.assertTrue(torch.equal(observer.max_val, before[1]))
                    self.assertEqual(observer.step_observations, before[2])
                    self.assertEqual(observer.active_collection_step, before[3])
                    self.assertEqual(observer.events, before[4])
                    self.assertEqual(
                        getattr(inner, "_tico_calibration_failed", None), before[5]
                    )
                    self.assertEqual(observer._requires_recalibration, before[6])

                report = calibrate(
                    outer,
                    data_factory=lambda: [torch.tensor([-1.0, 2.0])],
                    forward_fn=callback,
                )
                self.assertEqual(len(rejected), 2)
                self.assertEqual(report.runtime_passes, 2)
                self.assertEqual(shared.obs.updates, 2)
                self.assertTrue(shared.obs.collection_complete)
                self.assertFalse(outer._tico_calibration_failed)
                # A fresh run through either root succeeds after the outer exit.
                calibrate(
                    inner,
                    data_factory=lambda: [torch.tensor([7.0])],
                    forward_fn=run_sample,
                )
                self.assertEqual(shared.obs.updates, 2)
                self.assertEqual(shared.obs.min_val.item(), 7.0)

    def test_conditional_unvisited_subtree_is_unavailable(self):
        model = prepared_fixture(ConditionalRoot())
        calibrate(
            model, data_factory=lambda: [torch.tensor([1.0])], forward_fn=run_sample
        )
        self.assertFalse(model.branch.obs.collection_complete)
        convert(model)
        self.assertFalse(model.has_capability("extra"))
        self.assertIsNone(model.branch.obs.frozen_state)

    def test_optional_errors_are_not_swallowed(self):
        model = prepared_fixture(OptionalWrapper())
        model.optional.failure = "observe"

        def callback(prepared, sample):
            prepared._fq(sample, prepared.optional)
            prepared(sample)

        with self.assertRaisesRegex(RuntimeError, "optional|injected observe"):
            calibrate(
                model, data_factory=lambda: [torch.tensor([1.0])], forward_fn=callback
            )

    def test_missing_source_coverage_is_rejected_before_reset(self):
        model = prepared_fixture(MissingSources())
        model.obs.collect(torch.tensor([-9.0, 10.0]))
        with self.assertRaisesRegex(RuntimeError, "source|coverage"):
            calibrate(model, data_factory=list, forward_fn=run_sample)
        self.assertEqual(model.obs.updates, 1)
        self.assertEqual(model.obs.min_val.item(), -9.0)

    def test_later_gradient_requirement_fails_preflight_without_mutation(self):
        model = prepared_fixture(RuntimeWrapper(GradientObserver(name="gradient")))
        before = model.obs.min_val.clone()
        factory = Mock()
        with self.assertRaisesRegex(RuntimeError, "gradient|requires_grad"):
            calibrate(model, data_factory=factory, forward_fn=run_sample)
        factory.assert_not_called()
        self.assertEqual(model.obs.events, [])
        self.assertTrue(torch.equal(model.obs.min_val, before))

    def test_static_missing_context_diagnoses_site_and_local_step(self):
        model = prepared_fixture(StaticWrapper())
        model.obs = ContextObserver(name="parameter")
        factory = Mock()
        with self.assertRaisesRegex(
            RuntimeError, "first.*range.*gain|range.*gain|gain.*range"
        ):
            calibrate(model, data_factory=factory, forward_fn=run_sample)
        self.assertEqual(model.obs.updates, 0)
        factory.assert_not_called()

    def test_runtime_context_delivery_is_declared_and_consumed(self):
        model = prepared_fixture(ContextWrapper(ContextObserver(name="contextual")))
        report = calibrate(
            model,
            data_factory=lambda: [torch.tensor([-2.0, 4.0])],
            forward_fn=run_sample,
        )
        self.assertEqual(report.runtime_passes, 1)
        self.assertEqual(model.obs.min_val.item(), -6.0)
        self.assertEqual(model.obs.max_val.item(), 12.0)

    def test_runtime_missing_context_fails_before_any_collection(self):
        model = prepared_fixture(RuntimeWrapper(ContextObserver(name="contextual")))
        factory = Mock()
        with self.assertRaisesRegex(
            RuntimeError, "contextual.*range.*gain|range.*gain"
        ):
            calibrate(model, data_factory=factory, forward_fn=run_sample)
        self.assertEqual(model.obs.updates, 0)
        self.assertEqual(model.obs.events, [])
        factory.assert_not_called()

    def test_invalid_source_declarations_are_rejected_without_reset(self):
        for sources in ("conflict", "foreign"):
            with self.subTest(sources=sources):
                model = prepared_fixture(RuntimeWrapper())
                model.obs.collect(torch.tensor([-9.0, 10.0]))
                declared = (
                    (
                        RuntimeObservationSource("same", model.obs),
                        StaticObservationSource(
                            "same", model.obs, lambda: Observation(torch.ones(1), {})
                        ),
                    )
                    if sources == "conflict"
                    else (
                        RuntimeObservationSource(
                            "foreign", MinMaxObserver(name="unowned")
                        ),
                    )
                )
                with patch.object(model, "observation_sources", return_value=declared):
                    with self.assertRaisesRegex(
                        RuntimeError, "source|conflict|owner|registered"
                    ):
                        calibrate(model, data_factory=list, forward_fn=run_sample)
                self.assertEqual(model.obs.updates, 1)
                self.assertEqual(model.obs.min_val.item(), -9.0)

    def test_report_is_tensor_free_metadata_with_local_steps_and_source_kinds(self):
        model = prepared_fixture(StaticWrapper())
        report = calibrate(model, data_factory=Mock(), forward_fn=Mock())
        payload = dataclasses.asdict(report)
        json.dumps(payload)
        site = next(site for site in report.sites if "static" in site.sources)
        self.assertEqual(tuple(step.name for step in site.steps), ("range", "refine"))
        self.assertEqual(tuple(step.observations for step in site.steps), (2, 2))
        self.assertTrue(any(name.endswith("first") for name in site.sites))
        self.assertTrue(any(name.endswith("second") for name in site.sites))

    def test_completed_per_channel_observer_keeps_shape_validation(self):
        first = CountingObserver(
            name="channel", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model = prepared_fixture(
            nn.Sequential(
                RuntimeWrapper(first), RuntimeWrapper(TwoStepObserver(name="later"))
            )
        )
        factory = Mock(side_effect=[[torch.ones(2, 1)], [torch.ones(3, 1)]])
        with self.assertRaisesRegex(RuntimeError, "channel|extent|shape"):
            calibrate(model, data_factory=factory, forward_fn=run_sample)
        self.assertEqual(first.updates, 1)

    def test_failures_cleanup_block_conversion_and_retry_from_fresh_statistics(self):
        for failure in ("factory", "iteration", "forward", "begin", "observe", "end"):
            with self.subTest(failure=failure):
                model = prepared_fixture(
                    RuntimeWrapper(TwoStepObserver(name="failing"))
                )
                hooks_before = hook_counts(model)
                handle = model.tico_quantizer
                if failure in {"begin", "observe", "end"}:
                    model.obs.failure = failure

                def factory():
                    if failure == "factory":
                        raise ValueError("injected factory")
                    yield torch.tensor([99.0])
                    if failure == "iteration":
                        raise ValueError("injected iteration")

                def callback(prepared, sample):
                    prepared(sample)
                    if failure == "forward":
                        raise ValueError("injected forward")

                with self.assertRaisesRegex(
                    RuntimeError, "injected|failing|pass"
                ) as caught:
                    calibrate(model, data_factory=factory, forward_fn=callback)
                self.assertIsNotNone(caught.exception.__cause__)
                self.assertEqual(hook_counts(model), hooks_before)
                self.assertIs(model.tico_quantizer, handle)
                self.assertIs(model._mode, Mode.CALIB)
                self.assertTrue(model.obs.enabled)
                self.assertTrue(model.obs.fake_quant_enabled)
                self.assertFalse(model.obs.collection_complete)
                with self.assertRaises(RuntimeError):
                    convert(model)
                self.assertIsNone(model.obs.frozen_state)
                model.obs.failure = None
                report = calibrate(
                    model,
                    data_factory=lambda: [torch.tensor([-2.0, 3.0])],
                    forward_fn=run_sample,
                )
                self.assertEqual(report.runtime_passes, 2)
                self.assertEqual(model.obs.updates, 2)
                self.assertEqual(model.obs.min_val.item(), -2.0)
                self.assertEqual(model.obs.max_val.item(), 3.0)
                self.assertEqual(hook_counts(model), hooks_before)
                convert(model)

    def test_static_resolver_failure_is_qualified_and_retry_restarts_cycle(self):
        model = prepared_fixture(StaticWrapper())
        resolve = model.first_observation
        hooks_before = hook_counts(model)

        def failing_resolver():
            if model.obs.active_collection_step is not None:
                raise ValueError("injected live resolver")
            return resolve()

        with patch.object(model, "first_observation", side_effect=failing_resolver):
            with self.assertRaisesRegex(
                RuntimeError, "first.*range|range.*first"
            ) as caught:
                calibrate(model, data_factory=Mock(), forward_fn=Mock())
        self.assertIsNotNone(caught.exception.__cause__)
        self.assertFalse(model.obs.collection_complete)
        self.assertEqual(hook_counts(model), hooks_before)
        with self.assertRaises(RuntimeError):
            convert(model)
        calibrate(model, data_factory=Mock(), forward_fn=Mock())
        self.assertEqual(model.obs.updates, 4)
        self.assertTrue(model.obs.collection_complete)

    def test_borrowed_dependency_readiness_is_checked_before_reset(self):
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                dependency = MinMaxObserver(name="borrowed")
                if frozen:
                    dependency.collect(torch.tensor([-1.0, 2.0]))
                    dependency.compute_qparams()

                class BorrowingWrapper(RuntimeWrapper):
                    def _freeze_dependencies(self):
                        return (dependency,)

                model = prepared_fixture(BorrowingWrapper())
                model.obs.collect(torch.tensor([-9.0, 10.0]))
                if not frozen:
                    factory = Mock()
                    with self.assertRaisesRegex(
                        RuntimeError, "borrowed|frozen|dependenc"
                    ):
                        calibrate(model, data_factory=factory, forward_fn=run_sample)
                    factory.assert_not_called()
                    self.assertEqual(model.obs.updates, 1)
                    self.assertEqual(model.obs.min_val.item(), -9.0)
                else:
                    calibrate(
                        model,
                        data_factory=lambda: [torch.tensor([3.0])],
                        forward_fn=run_sample,
                    )
                    self.assertEqual(model.obs.updates, 1)
                    self.assertEqual(model.obs.min_val.item(), 3.0)
                    self.assertIsNotNone(dependency.frozen_state)
                    convert(model)

    def test_failed_runner_can_restart_through_explicit_manual_calibration(self):
        model = prepared_fixture(RuntimeWrapper(TwoStepObserver(name="manual_retry")))

        def failing_callback(prepared, sample):
            prepared(sample)
            raise ValueError("injected callback failure")

        with self.assertRaises(RuntimeError):
            calibrate(
                model,
                data_factory=lambda: [torch.tensor([99.0])],
                forward_fn=failing_callback,
            )
        with self.assertRaises(RuntimeError):
            convert(model)
        model.enable_calibration()
        for step in model.obs.collection_steps():
            model.obs.begin_step(step)
            model(torch.tensor([-2.0, 3.0]))
            model.obs.end_step(step)
        self.assertEqual(model.obs.updates, 2)
        self.assertEqual(model.obs.min_val.item(), -2.0)
        self.assertEqual(model.obs.max_val.item(), 3.0)
        convert(model)
        self.assertIs(model._mode, Mode.QUANT)
        self.assertFalse(hasattr(model, "tico_quantizer"))

    def test_incomplete_run_cannot_partially_freeze_other_sites(self):
        model = prepared_fixture(
            nn.Sequential(
                RuntimeWrapper(), RuntimeWrapper(TwoStepObserver(name="later"))
            )
        )
        count = 0

        def callback(prepared, sample):
            nonlocal count
            count += 1
            if count == 2:
                raise ValueError("second pass")
            prepared(sample)

        with self.assertRaises(RuntimeError):
            calibrate(
                model, data_factory=lambda: [torch.tensor([1.0])], forward_fn=callback
            )
        self.assertTrue(model[0].obs.collection_complete)
        self.assertFalse(model[1].obs.collection_complete)
        with self.assertRaises(RuntimeError):
            convert(model)
        self.assertIsNone(model[0].obs.frozen_state)
        self.assertIsNone(model[1].obs.frozen_state)

    def test_successful_copy_conversion_keeps_prepared_progress_and_handle(self):
        model = prepared_fixture(RuntimeWrapper(TwoStepObserver(name="copy")))
        calibrate(
            model,
            data_factory=lambda: [torch.tensor([-1.0, 2.0])],
            forward_fn=run_sample,
        )
        handle = model.tico_quantizer
        quantized = convert(model, inplace=False)
        self.assertIs(model.tico_quantizer, handle)
        self.assertTrue(model.obs.collection_complete)
        self.assertIsNone(model.obs.frozen_state)
        self.assertIs(model._mode, Mode.CALIB)
        self.assertIs(quantized._mode, Mode.QUANT)
        self.assertFalse(hasattr(quantized, "tico_quantizer"))

    def test_failure_after_completion_overrides_settlement_until_reset(self):
        for recovery in ("runner", "manual"):
            with self.subTest(recovery=recovery):
                first = CountingObserver(name="already_complete")
                later = TwoStepObserver(name="later_failure")
                model = prepared_fixture(
                    nn.Sequential(RuntimeWrapper(first), RuntimeWrapper(later))
                )
                calls = 0

                def fail_second_pass(prepared, sample):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        self.assertTrue(first.collection_complete)
                        raise ValueError("failure after another observer completed")
                    prepared(sample)

                with self.assertRaisesRegex(RuntimeError, "another observer completed"):
                    calibrate(
                        model,
                        data_factory=lambda: [torch.tensor([99.0])],
                        forward_fn=fail_second_pass,
                    )
                for deliver in (
                    first.collect,
                    first.observe_shape_only,
                    lambda x: first.observe(Observation(x, {})),
                    lambda x: model[0](x),
                ):
                    with self.assertRaisesRegex(RuntimeError, "fresh|reset|recalibrat"):
                        deliver(torch.tensor([-1000.0]))
                self.assertEqual(first.updates, 1)
                self.assertEqual(first.step_observations, 1)
                self.assertEqual(first.min_val.item(), 99.0)
                with self.assertRaises(RuntimeError):
                    convert(model)
                if recovery == "runner":
                    calibrate(
                        model,
                        data_factory=lambda: [torch.tensor([-2.0, 3.0])],
                        forward_fn=run_sample,
                    )
                    first.collect(torch.tensor([1000.0]))
                else:
                    enable_calibration(model)
                    for wrapper in model:
                        for step in wrapper.obs.collection_steps():
                            wrapper.obs.begin_step(step)
                            wrapper(torch.tensor([-2.0, 3.0]))
                            wrapper.obs.end_step(step)
                    # Reset removed runner settlement; manual completion still
                    # rejects direct numerical delivery without a new step.
                    with self.assertRaisesRegex(
                        RuntimeError, "active collection step|begin_step"
                    ):
                        first.collect(torch.tensor([1000.0]))
                self.assertEqual(first.updates, 1)
                self.assertEqual(first.min_val.item(), -2.0)
                self.assertEqual(first.max_val.item(), 3.0)
                self.assertEqual(later.updates, 2)
                converted = convert(model, inplace=False)
                self.assertIsNone(first.frozen_state)
                self.assertIsNotNone(converted[0].obs.frozen_state)


if __name__ == "__main__":
    unittest.main()
