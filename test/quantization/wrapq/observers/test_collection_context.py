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

"""Keyword-argument plumbing from ``collect()`` to ``_update_stats()``."""

import unittest

import torch

from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.minmax import MinMaxObserver


class _ContextObserver(ObserverBase):
    """Minimal concrete observer whose statistics hook declares ``**kwargs``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.contexts = []

    def reset(self) -> None:
        self.contexts = []

    def _update_stats(self, x: torch.Tensor, **kwargs) -> None:
        self.contexts.append(kwargs)

    def compute_qparams(self):
        return None

    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _PlainObserver(ObserverBase):
    """Observer keeping the traditional one-argument statistics override."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.updates = 0

    def reset(self) -> None:
        self.updates = 0

    def _update_stats(self, x: torch.Tensor) -> None:
        self.updates += 1

    def compute_qparams(self):
        return None

    def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
        return x


class TestCollectionContext(unittest.TestCase):
    def test_context_observer_receives_kwargs(self):
        obs = _ContextObserver(name="ctx")
        weight = torch.randn(4)
        obs.collect(torch.randn(2, 4), weight=weight, step=3)
        self.assertEqual(len(obs.contexts), 1)
        self.assertIs(obs.contexts[0]["weight"], weight)
        self.assertEqual(obs.contexts[0]["step"], 3)

    def test_context_observer_without_kwargs(self):
        obs = _ContextObserver(name="ctx")
        obs.collect(torch.randn(3))
        self.assertEqual(obs.contexts, [{}])

    def test_minmax_observer_works_with_and_without_kwargs(self):
        data = torch.tensor([-2.0, 5.0, 0.5])
        plain = MinMaxObserver(name="plain")
        with_context = MinMaxObserver(name="with_context")
        plain.collect(data)
        with_context.collect(data, weight=torch.randn(2), note="ignored")
        self.assertTrue(torch.equal(with_context.min_val, plain.min_val))
        self.assertTrue(torch.equal(with_context.max_val, plain.max_val))
        self.assertTrue(torch.equal(plain.min_val, torch.tensor(-2.0)))
        self.assertTrue(torch.equal(plain.max_val, torch.tensor(5.0)))

    def test_plain_override_drops_context_kwargs(self):
        obs = _PlainObserver(name="plain")
        obs.collect(torch.randn(3))
        self.assertEqual(obs.updates, 1)
        # A context kwarg must not raise and must still reach the hook.
        obs.collect(torch.randn(3), weight=torch.randn(2))
        self.assertEqual(obs.updates, 2)

    def test_disabled_collection_skips_stats_even_with_kwargs(self):
        obs = _ContextObserver(name="ctx")
        obs.enabled = False
        obs.collect(torch.randn(2, 3), weight=torch.randn(2))
        self.assertEqual(obs.contexts, [])
        # Shape observation still happened, matching the existing gate contract.
        self.assertEqual(obs._observed_shape, (2, 3))

    def test_frozen_observer_ignores_context_kwargs(self):
        obs = _ContextObserver(name="ctx")
        obs._frozen = True
        obs.collect(torch.randn(3), weight=torch.randn(2))
        self.assertEqual(obs.contexts, [])


if __name__ == "__main__":
    unittest.main()
