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

"""Two-stage calibration protocol: ``prepare_stage2`` propagation and no-ops."""

import unittest

import torch

from tico.quantization.config.ptq import PTQConfig
from tico.quantization.wrapq.lifecycle import (
    enable_calibration,
    freeze_qparams,
    prepare_stage2,
)
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.quantizer import PTQQuantizer
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase
from torch import nn


class ContextRecorder(MinMaxObserver):
    """MinMax observer recording collection context and stage-2 notifications."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.contexts = []
        self.stage2_calls = 0

    def _update_stats(self, x: torch.Tensor, **kwargs) -> None:
        super()._update_stats(x)
        self.contexts.append(kwargs)

    def prepare_stage2(self) -> None:
        self.stage2_calls += 1


class Pair(QuantModuleBase):
    """Leaf wrapper forwarding optional collection context through ``_fq``."""

    def __init__(self):
        super().__init__()
        self.first = ContextRecorder(name="first")
        self.last = ContextRecorder(name="last")
        self.stage2_calls = 0

    def _all_observers(self):
        return self.first, self.last

    def _prepare_stage2(self):
        self.stage2_calls += 1

    def forward(self, x, context=None):
        if context is None:
            context = {}
        return self._fq(self._fq(x, self.first, **context), self.last)


class PlainWrapper(QuantModuleBase):
    """Wrapper relying on the default no-op ``_prepare_stage2`` hook."""

    def __init__(self):
        super().__init__()
        self.gate = ContextRecorder(name="gate")

    def _all_observers(self):
        return (self.gate,)

    def forward(self, x):
        return self._fq(x, self.gate)


class Block(QuantModuleBase):
    """Composite wrapper with one nested ``Pair`` and one local observer."""

    def __init__(self):
        super().__init__()
        self.inner = Pair()
        self.plain = PlainWrapper()
        self.stage2_calls = 0

    def _all_observers(self):
        return ()

    def _prepare_stage2(self):
        self.stage2_calls += 1

    def forward(self, x, context=None):
        return self.plain(self.inner(x, context))


def _snapshot(observer):
    """Capture the mutable numerical and lifecycle state of an observer."""
    return {
        "buffers": {
            name: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for name, value in observer._buffers.items()
        },
        "attrs": {
            name: getattr(observer, name)
            for name in (
                "enabled",
                "fake_quant_enabled",
                "_frozen",
                "_provenance",
                "_observed_shape",
            )
        },
    }


def _assert_snapshot_equal(test, before, after):
    test.assertEqual(set(before["buffers"]), set(after["buffers"]))
    for name, value in before["buffers"].items():
        updated = after["buffers"][name]
        if isinstance(value, torch.Tensor):
            test.assertTrue(torch.equal(value, updated), f"buffer {name!r} changed")
        else:
            test.assertEqual(value, updated)
    test.assertEqual(before["attrs"], after["attrs"])


class TestFQContext(unittest.TestCase):
    def test_fq_forwards_context_in_calib_mode(self):
        model = Pair()
        enable_calibration(model)
        weight = torch.randn(2)
        model(torch.tensor([-1.0, 2.0]), {"weight": weight})
        self.assertEqual(len(model.first.contexts), 1)
        self.assertIs(model.first.contexts[0]["weight"], weight)
        # The second site is collected without context and still works.
        self.assertEqual(model.last.contexts, [{}])

    def test_fq_ignores_context_in_quant_mode(self):
        model = Pair()
        enable_calibration(model)
        model(torch.tensor([-1.0, 2.0]))
        freeze_qparams(model)
        self.assertIs(model._mode, Mode.QUANT)
        sentinel = object()
        x = torch.tensor([1.0, -2.0])
        quantized = model._fq(x, model.first, weight=sentinel)
        self.assertTrue(torch.equal(quantized, model.first.fake_quant(x)))
        # QUANT mode never reaches collection.
        self.assertEqual(len(model.first.contexts), 1)

    def test_fq_ignores_context_in_no_quant_mode(self):
        model = Pair()
        x = torch.tensor([1.0, -2.0])
        sentinel = object()
        self.assertIs(model._fq(x, model.first, weight=sentinel), x)
        self.assertEqual(model.first.contexts, [])


class TestPrepareStage2Propagation(unittest.TestCase):
    def _tree(self):
        root = nn.Module()
        root.block = Block()
        root.plain = nn.Module()
        root.plain.pair = Pair()
        return root

    def test_reaches_every_wrapper_and_observer(self):
        root = self._tree()
        enable_calibration(root)
        x = torch.tensor([-1.0, 2.0])
        root.block(x)
        root.plain.pair(x)

        prepare_stage2(root)
        prepare_stage2(root)

        wrappers = [m for m in root.modules() if isinstance(m, QuantModuleBase)]
        self.assertEqual(len(wrappers), 4)  # block, inner, plain, pair
        counted = [m for m in wrappers if m is not root.block.plain]
        self.assertEqual([m.stage2_calls for m in counted], [2, 2, 2])
        # The default hook stays the untouched no-op implementation.
        self.assertIs(
            type(root.block.plain)._prepare_stage2, QuantModuleBase._prepare_stage2
        )
        self.assertIsNone(root.block.plain._prepare_stage2())

        # Same inventory as the freeze walk: every owned observer is notified.
        observers = [m for m in root.modules() if isinstance(m, ContextRecorder)]
        self.assertEqual(len(observers), 5)
        self.assertEqual([obs.stage2_calls for obs in observers], [2] * 5)

        # Notification only: modes, collection and frozen state stay untouched.
        for module in wrappers:
            self.assertIs(module._mode, Mode.CALIB)
        for observer in observers:
            self.assertFalse(observer._frozen)
            self.assertIsNone(observer.frozen_state)
            self.assertTrue(observer.enabled)

    def test_default_noop_before_any_calibration(self):
        model = Pair()
        model.prepare_stage2()
        model.prepare_stage2()
        self.assertIs(model._mode, Mode.NO_QUANT)
        self.assertEqual(model.stage2_calls, 2)
        for observer in (model.first, model.last):
            self.assertFalse(observer._frozen)
            self.assertIsNone(observer.frozen_state)
            self.assertTrue(torch.isinf(observer.min_val))

    def test_preserves_statistics_and_freeze_result(self):
        inputs = [torch.tensor([-1.0, 2.0]), torch.tensor([0.5, -3.0])]
        model_a, model_b = Pair(), Pair()
        enable_calibration(model_a)
        enable_calibration(model_b)
        for x in inputs:
            model_a(x)
            model_b(x)

        before = {
            name: _snapshot(observer) for name, observer in model_b.named_observers()
        }
        model_b.prepare_stage2()
        model_b.prepare_stage2()
        after = {
            name: _snapshot(observer) for name, observer in model_b.named_observers()
        }
        for name in before:
            _assert_snapshot_equal(self, before[name], after[name])
        self.assertIs(model_b._mode, Mode.CALIB)

        # Stage 2 changed nothing: both twins freeze to identical grids.
        model_a.freeze_qparams()
        model_b.freeze_qparams()
        for (name_a, obs_a), (name_b, obs_b) in zip(
            model_a.named_observers(), model_b.named_observers()
        ):
            self.assertEqual(name_a, name_b)
            state_a, state_b = obs_a.require_frozen(), obs_b.require_frozen()
            scale_a, scale_b = state_a.scale, state_b.scale
            zero_point_a, zero_point_b = state_a.zero_point, state_b.zero_point
            assert scale_a is not None and scale_b is not None
            assert zero_point_a is not None and zero_point_b is not None
            self.assertTrue(torch.equal(scale_a, scale_b))
            self.assertTrue(torch.equal(zero_point_a, zero_point_b))

    def test_override_of_entrypoint_is_rejected(self):
        class Old(Pair):
            def prepare_stage2(self):
                super().prepare_stage2()

        with self.assertRaisesRegex(RuntimeError, "migrate lifecycle overrides"):
            prepare_stage2(Old())


class TestQuantizerStage2(unittest.TestCase):
    def test_quantizer_hook_triggers_propagation(self):
        torch.manual_seed(0)
        model = Pair()
        quantizer = PTQQuantizer(PTQConfig())
        enable_calibration(model)
        model(torch.randn(4))

        self.assertIs(quantizer.prepare_stage2(model), model)
        self.assertEqual(model.stage2_calls, 1)
        self.assertEqual(model.first.stage2_calls, 1)
        self.assertEqual(model.last.stage2_calls, 1)
        self.assertIs(model._mode, Mode.CALIB)

    def test_quantizer_hook_on_prepared_wrapped_model(self):
        torch.manual_seed(0)
        quantizer = PTQQuantizer(PTQConfig())
        model = quantizer.prepare(nn.Linear(3, 2))
        model(torch.randn(1, 3))
        self.assertIs(quantizer.prepare_stage2(model), model)
        # The default no-op path leaves the prepared model calibratable.
        model = quantizer.convert(model)
        self.assertIs(model._mode, Mode.QUANT)


if __name__ == "__main__":
    unittest.main()
