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

"""Tests for the best-layer selection heuristic."""

import unittest

import torch

from tico.quantization.algorithm.compression.best_layer import (
    select_best_layer,
)


def _separated(n_per_blob: int = 15, dim: int = 6, spread: float = 10.0):
    generator = torch.Generator().manual_seed(0)
    centers = torch.eye(dim)[:3] * spread
    labels = torch.randint(0, 3, (3 * n_per_blob,), generator=generator)
    return centers[labels] + 0.05 * torch.randn(
        3 * n_per_blob, dim, generator=generator
    )


def _overlapping(n_per_blob: int = 15, dim: int = 6):
    """Same three groups, but drowned in noise: poor cluster separation."""
    generator = torch.Generator().manual_seed(1)
    centers = torch.eye(dim)[:3] * 0.1
    labels = torch.randint(0, 3, (3 * n_per_blob,), generator=generator)
    return centers[labels] + 5.0 * torch.randn(3 * n_per_blob, dim, generator=generator)


class TestSelectBestLayer(unittest.TestCase):
    def test_prefers_the_separating_layer(self):
        good = _separated()
        bad = _overlapping()
        features = {"layer.bad": bad, "layer.good": good}

        result = select_best_layer(features, k=3, seed=0)
        self.assertEqual(result.chosen_layer, "layer.good")
        self.assertGreater(result.scores["layer.good"], result.scores["layer.bad"])
        # The score ordering is deterministic.
        again = select_best_layer(features, k=3, seed=0)
        self.assertEqual(again.scores, result.scores)
        self.assertEqual(again.chosen_layer, result.chosen_layer)

    def test_selections_are_reusable(self):
        good = _separated()
        features = {"only": good}
        result = select_best_layer(features, k=3, seed=4)
        selection = result.selections["only"]
        self.assertEqual(selection.selected_indices.numel(), 3)
        self.assertEqual(selection.weights.sum().item(), 45.0)
        # Reusing the selection matches a direct call with the same seed.
        direct = select_best_layer(features, k=3, seed=4)
        self.assertTrue(
            torch.equal(
                selection.selected_indices,
                direct.selections["only"].selected_indices,
            )
        )

    def test_rejects_empty_features(self):
        with self.assertRaisesRegex(ValueError, "at least one layer"):
            select_best_layer({}, k=3, seed=0)

    def test_rejects_k_below_two(self):
        with self.assertRaisesRegex(ValueError, "k >= 2"):
            select_best_layer({"a": _separated()}, k=1, seed=0)

    def test_rejects_k_ge_n(self):
        with self.assertRaisesRegex(ValueError, "k < N"):
            select_best_layer({"a": _separated()}, k=50, seed=0)


if __name__ == "__main__":
    unittest.main()
