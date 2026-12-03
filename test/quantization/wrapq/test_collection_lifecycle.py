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

"""Collection readiness participates in the existing freeze transaction."""

import copy
import io
import unittest
from unittest.mock import patch

import torch

from tico.quantization import convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.base import (
    CollectionStep,
    Observation,
    ObserverNotReadyError,
)
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.quantizer import PTQQuantizer
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase


class TwoStepObserver(MinMaxObserver):
    def collection_steps(self):
        return (CollectionStep("range"), CollectionStep("refine"))


class CollectionPair(QuantModuleBase):
    def __init__(self):
        super().__init__()
        self.first = MinMaxObserver(name="first")
        self.last = TwoStepObserver(name="last")

    def _all_observers(self):
        return self.first, self.last

    def forward(self, x):
        return self._fq(self._fq(x, self.first), self.last)


class OptionalCollection(CollectionPair):
    def local_observer_groups(self):
        return {"required": (self.first,), "extra": (self.last,)}


class ConditionalCollection(QuantModuleBase):
    def __init__(self):
        super().__init__()
        self.first = MinMaxObserver(name="first")
        self.branch = CollectionPair()

    def _all_observers(self):
        return (self.first,)

    def _conditional_quant_subtrees(self):
        return {"branch": ("branch",)}


def collect_step(observer, name, x):
    observer.begin_step(name)
    observer.observe(Observation(x, {}))
    observer.end_step(name)


class TestCollectionConversion(unittest.TestCase):
    def assert_state_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key, value in left.items():
            if isinstance(value, torch.Tensor):
                self.assertTrue(torch.equal(value, right[key]), key)
            elif isinstance(value, dict):
                self.assert_state_equal(value, right[key])
            else:
                self.assertEqual(value, right[key], key)

    def test_legacy_public_manual_calibration_uses_every_batch(self):
        model = torch.nn.Linear(2, 1, bias=False).eval()
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, 2.0]]))
        prepared = prepare(model, PTQConfig(), inplace=False)
        wrapper = prepared.wrapped
        self.assertTrue(torch.equal(wrapper.obs_weight.min_val, torch.tensor([1.0])))
        self.assertTrue(torch.equal(wrapper.obs_weight.max_val, torch.tensor([2.0])))
        batches = (
            torch.tensor([[-2.0, 1.0], [1.0, 3.0]]),
            torch.tensor([[-5.0, -1.0], [2.0, 4.0]]),
        )
        for batch in batches:
            self.assertTrue(torch.equal(prepared(batch), model(batch)))
        self.assertTrue(torch.equal(wrapper.obs_act_in.min_val, torch.tensor(-5.0)))
        self.assertTrue(torch.equal(wrapper.obs_act_in.max_val, torch.tensor(4.0)))
        self.assertTrue(torch.equal(wrapper.obs_act_out.min_val, torch.tensor(-7.0)))
        self.assertTrue(torch.equal(wrapper.obs_act_out.max_val, torch.tensor(10.0)))
        quantized = convert(prepared)
        self.assertIs(quantized._mode, Mode.QUANT)
        for observer, expected_scale, expected_zp in (
            (wrapper.obs_weight, torch.tensor([2.0 / 255]), torch.tensor([0])),
            (wrapper.obs_act_in, torch.tensor(9.0 / 255), torch.tensor(142)),
            (wrapper.obs_act_out, torch.tensor(17.0 / 255), torch.tensor(105)),
        ):
            state = observer.require_frozen()
            self.assertIsNotNone(state.scale)
            self.assertIsNotNone(state.zero_point)
            assert state.scale is not None and state.zero_point is not None
            self.assertEqual(state.scale.dtype, torch.float32)
            self.assertEqual(state.zero_point.dtype, torch.int32)
            self.assertTrue(torch.equal(state.scale, expected_scale))
            self.assertTrue(torch.equal(state.zero_point, expected_zp))

    def test_incomplete_required_plan_rejects_without_mutation_and_can_continue(self):
        for active in (False, True):
            with self.subTest(active=active):
                model = CollectionPair()
                model.enable_calibration()
                x = torch.tensor([-1.0, 2.0])
                model.first.collect(x)
                collect_step(model.last, "range", x)
                if active:
                    model.last.begin_step("refine")
                    model.last.observe(Observation(x, {}))
                before = copy.deepcopy(model.state_dict())
                with self.assertRaisesRegex(ObserverNotReadyError, "last.*refine"):
                    PTQQuantizer(PTQConfig()).convert(model)
                self.assert_state_equal(before, model.state_dict())
                self.assertIs(model._mode, Mode.CALIB)
                self.assertFalse(model.first.has_qparams)
                self.assertIsNone(model.last.frozen_state)
                self.assertFalse(model.last.collection_complete)
                self.assertEqual(
                    (
                        model.last.active_collection_step.name
                        if model.last.active_collection_step is not None
                        else None
                    ),
                    "refine" if active else None,
                )
                if active:
                    model.last.end_step("refine")
                else:
                    collect_step(model.last, "refine", x)
                PTQQuantizer(PTQConfig()).convert(model)
                self.assertIs(model._mode, Mode.QUANT)
                self.assertIsNotNone(model.first.frozen_state)
                self.assertIsNotNone(model.last.frozen_state)

    def test_completed_collection_preserves_float_execution_until_convert(self):
        model = CollectionPair()
        model.enable_calibration()
        x = torch.tensor([-1.25, 2.5])
        for name in ("range", "refine"):
            collect_step(model.last, name, x)
        self.assertIsNone(model.last.frozen_state)
        self.assertFalse(model.last.has_qparams)
        self.assertIs(model._mode, Mode.CALIB)
        # The first observer can continue gathering while the last is complete.
        later_batch = torch.tensor([-4.0, 7.0])
        self.assertTrue(torch.equal(model(later_batch), later_batch))
        torch.testing.assert_close(model.last.min_val, torch.tensor(-1.25))
        torch.testing.assert_close(model.last.max_val, torch.tensor(2.5))
        with (
            patch.object(
                model.last, "derive_candidate", wraps=model.last.derive_candidate
            ) as derive,
            patch.object(
                model.last, "install_candidate", wraps=model.last.install_candidate
            ) as install,
        ):
            model.freeze_qparams()
        self.assertEqual(derive.call_count, 1)
        self.assertEqual(install.call_count, 1)
        torch.testing.assert_close(model.first.min_val, torch.tensor(-4.0))
        torch.testing.assert_close(model.first.max_val, torch.tensor(7.0))

    def test_failed_install_preserves_completed_collection_for_retry(self):
        model = CollectionPair()
        model.enable_calibration()
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        for step in model.last.collection_steps():
            collect_step(model.last, step.name, x)
        before = copy.deepcopy(model.state_dict())
        install = model.last.install_candidate

        def fail_after_install(state):
            install(state)
            raise RuntimeError("synthetic install failure")

        with patch.object(
            model.last, "install_candidate", side_effect=fail_after_install
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic install failure"):
                model.freeze_qparams()
        self.assert_state_equal(before, model.state_dict())
        self.assertTrue(model.last.collection_complete)
        self.assertIsNone(model.last.active_collection_step)
        self.assertIs(model._mode, Mode.CALIB)
        self.assertFalse(model.first.has_qparams)
        self.assertIsNone(model.last.frozen_state)
        model.freeze_qparams()
        self.assertIs(model._mode, Mode.QUANT)

    def test_incomplete_optional_group_remains_unavailable_without_partial_grid(self):
        model = OptionalCollection()
        model.enable_calibration()
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        collect_step(model.last, "range", x)
        model.freeze_qparams()
        self.assertTrue(model.has_capability("required"))
        self.assertFalse(model.has_capability("extra"))
        self.assertIsNotNone(model.first.frozen_state)
        self.assertIsNone(model.last.frozen_state)
        with self.assertRaisesRegex(RuntimeError, "capability 'extra'"):
            model.require_capability("extra")

    def test_incomplete_conditional_subtree_is_unavailable_as_a_whole(self):
        model = ConditionalCollection()
        model.enable_calibration()
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        model.branch.first.collect(x)
        collect_step(model.branch.last, "range", x)
        model.freeze_qparams()
        self.assertFalse(model.has_capability("branch"))
        self.assertIsNone(model.branch.first.frozen_state)
        self.assertIsNone(model.branch.last.frozen_state)
        with self.assertRaisesRegex(RuntimeError, "conditional subtree is unavailable"):
            model.branch(x)

    def test_shared_observer_checks_and_freezes_once_by_identity(self):
        model = CollectionPair()
        model.alias = model.last
        model.enable_calibration()
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        for step in model.last.collection_steps():
            collect_step(model.last, step.name, x)
        with (
            patch.object(
                model.last,
                "derive_candidate",
                wraps=model.last.derive_candidate,
            ) as derive,
            patch.object(
                model.last, "install_candidate", wraps=model.last.install_candidate
            ) as install,
        ):
            model.freeze_qparams()
        self.assertEqual(derive.call_count, 1)
        self.assertEqual(install.call_count, 1)
        self.assertIs(model.alias, model.last)

    def test_locked_import_does_not_require_recollection_of_an_explicit_plan(self):
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                model = CollectionPair()
                if per_channel:
                    model.last = TwoStepObserver(
                        name="last",
                        qscheme=QScheme.PER_CHANNEL_ASYMM,
                        channel_axis=0,
                    )
                model.enable_calibration()
                scale = torch.tensor([0.25, 0.5]) if per_channel else torch.tensor(0.25)
                zp = torch.zeros_like(scale, dtype=torch.int)
                model.last.load_qparams(scale, zp, lock=True)
                x = torch.tensor([[-1.0, 2.0], [-2.0, 3.0]])
                model.first.collect(x)
                # Shape discovery must remain possible for a pending imported grid.
                model.last.collect(x)
                model.freeze_qparams()
                state = model.last.require_frozen()
                self.assertTrue(state.locked)
                self.assertEqual(state.provenance, "imported")
                assert state.scale is not None and state.zero_point is not None
                self.assertTrue(torch.equal(state.scale, scale))
                self.assertTrue(torch.equal(state.zero_point, zp))

    def test_locked_import_still_validates_channel_extent(self):
        model = CollectionPair()
        model.last = TwoStepObserver(
            name="last", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=0
        )
        model.enable_calibration()
        model.last.load_qparams(torch.tensor([0.25, 0.5]), torch.tensor([0, 0]))
        with self.assertRaisesRegex(RuntimeError, "channel extent"):
            model.last.collect(torch.ones(3, 2))
        self.assertIsNone(model.last.frozen_state)
        with self.assertRaisesRegex(ObserverNotReadyError, "extent is unknown"):
            model.last.derive_candidate()

    def test_restored_statistics_do_not_prove_explicit_completion(self):
        model = CollectionPair()
        model.enable_calibration()
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        for step in model.last.collection_steps():
            collect_step(model.last, step.name, x)
        restored = CollectionPair()
        restored.load_state_dict(copy.deepcopy(model.state_dict()))
        with self.assertRaisesRegex(ObserverNotReadyError, "last.*reset"):
            restored.freeze_qparams()
        self.assertIs(restored._mode, Mode.CALIB)
        self.assertIsNone(restored.first.frozen_state)
        restored.enable_calibration()
        restored.first.collect(x)
        for step in restored.last.collection_steps():
            collect_step(restored.last, step.name, x)
        restored.freeze_qparams()
        self.assertIs(restored._mode, Mode.QUANT)

    def test_frozen_explicit_collection_restores_exact_execution(self):
        model = CollectionPair()
        model.enable_calibration()
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        for step in model.last.collection_steps():
            collect_step(model.last, step.name, x)
        model.freeze_qparams()
        restored = CollectionPair()
        restored.load_state_dict(copy.deepcopy(model.state_dict()))
        self.assertIs(restored._mode, Mode.QUANT)
        self.assertTrue(torch.equal(restored(x), model(x)))
        before = copy.deepcopy(restored.state_dict())
        restored.freeze_qparams()
        self.assert_state_equal(before, restored.state_dict())

    def test_public_copy_conversion_preserves_live_collection_progress(self):
        model = CollectionPair()
        model.alias = model.last
        model.enable_calibration()
        setattr(model, "tico_quantizer", PTQQuantizer(PTQConfig()))
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        for step in model.last.collection_steps():
            collect_step(model.last, step.name, x)
        quantized = convert(model, inplace=False)
        self.assertIsNot(quantized, model)
        self.assertIs(quantized.alias, quantized.last)
        self.assertIsNot(quantized.last, model.last)
        self.assertIs(quantized._mode, Mode.QUANT)
        self.assertFalse(hasattr(quantized, "tico_quantizer"))
        self.assertIs(model._mode, Mode.CALIB)
        self.assertTrue(hasattr(model, "tico_quantizer"))
        self.assertTrue(model.last.collection_complete)
        self.assertIsNone(model.first.frozen_state)
        self.assertIsNone(model.last.frozen_state)
        converted_original = convert(model)
        self.assertTrue(torch.equal(quantized(x), converted_original(x)))

    def test_whole_module_checkpoint_does_not_resume_explicit_collection(self):
        model = CollectionPair()
        model.enable_calibration()
        x = torch.tensor([-1.0, 2.0])
        model.first.collect(x)
        for step in model.last.collection_steps():
            collect_step(model.last, step.name, x)
        checkpoint = io.BytesIO()
        torch.save(model, checkpoint)
        checkpoint.seek(0)
        restored = torch.load(checkpoint, weights_only=False)
        self.assertFalse(restored.last.collection_complete)
        with self.assertRaisesRegex(ObserverNotReadyError, "last.*reset"):
            restored.freeze_qparams()
        self.assertTrue(model.last.collection_complete)


if __name__ == "__main__":
    unittest.main()
