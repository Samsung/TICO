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
from unittest import mock

import torch
from tico.quantization.algorithm.compression.best_layer import (
    _silhouette_score,
    select_best_layer,
)
from tico.quantization.algorithm.compression.selection import (
    _cluster_and_select,
    _project,
    select_representatives,
)


def _naive_silhouette(X: torch.Tensor, labels: torch.Tensor) -> float:
    """Straightforward per-sample reference implementation of the criterion."""
    n = X.shape[0]
    dist = torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist")
    unique = torch.unique(labels)
    if unique.numel() < 2:
        return 0.0
    scores = torch.zeros(n, dtype=X.dtype)
    masks = {int(c): labels == c for c in unique.tolist()}
    for i in range(n):
        own = int(labels[i].item())
        own_mask = masks[own]
        if int(own_mask.sum().item()) == 1:
            continue
        a = float(dist[i, own_mask].sum().item()) / (own_mask.sum().item() - 1)
        b = min(
            float(dist[i, mask].mean().item()) for c, mask in masks.items() if c != own
        )
        denom = max(a, b)
        scores[i] = 0.0 if denom <= 0.0 else (b - a) / denom
    return float(scores.mean().item())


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
    def test_silhouette_matches_naive_reference(self):
        generator = torch.Generator().manual_seed(0)
        # float64 keeps the two summation orders within 1e-12.
        X = torch.randn(40, 5, generator=generator).double()
        labels = torch.randint(0, 4, (40,), generator=generator)
        # Include a singleton cluster to exercise the s=0 branch.
        labels[0] = 9
        self.assertAlmostEqual(
            _silhouette_score(X, labels),
            _naive_silhouette(X, labels),
            places=12,
        )
        # Degenerate: a single cluster scores 0.
        self.assertEqual(_silhouette_score(X, torch.zeros(40, dtype=torch.long)), 0.0)

    def test_translation_invariance_of_silhouette_and_best_layer(self):
        """A common offset must not change silhouette scores or the choice.

        ``torch.cdist`` switches to a matrix-multiplication distance
        expansion once either point set has more than 25 rows; that
        expansion loses precision under a large common offset and scored the
        perfectly separated layer 0.0 after a ``+1e9`` translation, which
        flipped the best-layer choice to the worse layer (reviewer
        regression; N=32 crosses the 25-row threshold).
        """
        good = torch.tensor([[0.0]] * 16 + [[1.0]] * 16, dtype=torch.float64)
        other = torch.arange(32, dtype=torch.float64).reshape(-1, 1)
        labels = torch.tensor([0] * 16 + [1] * 16)

        base = _silhouette_score(good, labels)
        shifted = _silhouette_score(good + 1e9, labels)
        self.assertAlmostEqual(base, 1.0, places=9)
        self.assertAlmostEqual(shifted, base, places=9)

        features = {"layer.good": good + 1e9, "layer.other": other}
        result = select_best_layer(features, k=2, seed=0)
        self.assertEqual(result.chosen_layer, "layer.good")
        self.assertAlmostEqual(result.scores["layer.good"], 1.0, places=9)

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

    def test_rejects_invalid_inputs_like_select_representatives(self):
        """Best-layer validation must match select_representatives.

        Delegating to ``_cluster_and_select`` bypassed the public kernel's
        checks: integer/complex features, NaNs, 3-D matrices, and
        ``max_iter=0`` / ``n_init=0`` were accepted (or crashed with
        unrelated errors) instead of raising ValueError; ``max_iter=0``
        silently returned a selection without any Lloyd iteration (reviewer
        regression).
        """
        good = _separated()
        with self.assertRaisesRegex(ValueError, "floating-point dtype"):
            select_best_layer({"a": good.to(torch.int64)}, k=3, seed=0)
        with self.assertRaisesRegex(ValueError, "floating-point dtype"):
            select_best_layer({"a": good.to(torch.complex128)}, k=3, seed=0)
        with self.assertRaisesRegex(ValueError, "2-D"):
            select_best_layer({"a": good.unsqueeze(0)}, k=3, seed=0)
        with_nan = good.clone()
        with_nan[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            select_best_layer({"a": with_nan}, k=3, seed=0)
        with self.assertRaisesRegex(ValueError, "max_iter must be >= 1"):
            select_best_layer({"a": good}, k=3, seed=0, max_iter=0)
        with self.assertRaisesRegex(ValueError, "n_init must be >= 1"):
            select_best_layer({"a": good}, k=3, seed=0, n_init=0)
        # Validation runs before the projection: no SVD for invalid input.
        with mock.patch("torch.linalg.svd", side_effect=torch.linalg.svd) as spy:
            with self.assertRaisesRegex(ValueError, "max_iter must be >= 1"):
                select_best_layer(
                    {"a": good}, k=3, seed=0, max_iter=0, projection="pca"
                )
        self.assertEqual(spy.call_count, 0)

    def test_rejects_inconsistent_row_counts(self):
        """All layers describe the same calibration set: rows must agree.

        Feature matrices with differing row counts would make the silhouette
        scores non-comparable across layers, and the chosen layer's
        cluster-size weights (which sum to its N) would silently define a
        different total sample count than the other layers represent.
        """
        good = _separated()
        mismatched = torch.randn(good.shape[0] + 7, 5)
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            select_best_layer({"a": good, "b": mismatched}, k=3, seed=0)
        # The mismatch is detected regardless of iteration order.
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            select_best_layer({"a": mismatched, "b": good}, k=3, seed=0)

    def test_stored_selections_carry_their_layer_key(self):
        """SelectionResult.chosen_layer documents per-layer provenance.

        The stored selections must be self-describing: the field documented as
        "the layer key that produced the feature matrix when the multi-layer
        best-layer helper was used" was never populated and stayed ``None``.
        """
        good = _separated()
        features = {"layer.bad": _overlapping(), "layer.good": good}
        best = select_best_layer(features, k=3, seed=0)
        for name, selection in best.selections.items():
            self.assertEqual(
                selection.chosen_layer,
                name,
                "stored selection does not name its producing layer",
            )
        self.assertEqual(
            best.selections[best.chosen_layer].chosen_layer, best.chosen_layer
        )

    def test_pca_projection_computed_once_per_layer(self):
        """Clustering and silhouette must reuse one projection per layer.

        With ``projection=pca`` the projection (an SVD) used to run twice per
        layer -- once inside the selection, once for silhouette scoring --
        which doubles the dominant cost when evaluating many high-dimensional
        layers.
        """
        features = {"layer.bad": _overlapping(), "layer.good": _separated()}
        with mock.patch("torch.linalg.svd", side_effect=torch.linalg.svd) as spy:
            select_best_layer(features, k=3, seed=0, projection="pca")
        self.assertEqual(
            spy.call_count,
            len(features),
            "projection ran more than once per layer",
        )

    def test_pca_scores_match_single_projection_reference(self):
        """Scores equal a reference that projects once and reuses the tensor.

        The projection is deterministic, so the previous double projection was
        numerically equivalent; this pins the single-projection behavior and
        that silhouette scoring happens in the clustering space.
        """
        features = {"layer.bad": _overlapping(), "layer.good": _separated()}
        best = select_best_layer(
            features, k=3, seed=0, projection="pca", representative="centroid"
        )
        for name, X in features.items():
            projected = _project(X.detach().to(torch.float64), "pca", 64)
            ref = _cluster_and_select(
                projected,
                3,
                seed=0,
                representative="centroid",
                max_iter=300,
                n_init=10,
            )
            self.assertEqual(
                best.selections[name].selected_indices.tolist(),
                ref.selected_indices.tolist(),
                f"layer {name}: selection differs from single-projection ref",
            )
            self.assertAlmostEqual(
                best.scores[name],
                _silhouette_score(projected, ref.assignments),
                places=12,
                msg=f"layer {name}: score differs from single-projection ref",
            )

    def test_selections_are_reusable(self):
        good = _separated()
        features = {"only": good}
        result = select_best_layer(features, k=3, seed=4)
        selection = result.selections["only"]
        self.assertEqual(selection.selected_indices.numel(), 3)
        self.assertEqual(selection.weights.sum().item(), 45.0)
        # Reusing the selection matches a direct select_representatives
        # call with the same seed and options.
        direct = select_representatives(good, k=3, seed=4)
        self.assertTrue(
            torch.equal(selection.selected_indices, direct.selected_indices)
        )
        # On an input where the medoid and centroid rules disagree (medoid
        # picks value 2, centroid picks value 3), both public APIs must still
        # agree: their default representative modes are shared. This catches a
        # future default drift between select_representatives and
        # select_best_layer.
        divergent = torch.tensor([[0.0], [1.0], [2.0], [3.0], [14.0], [100.0]])
        best_div = select_best_layer({"a": divergent}, k=2, seed=0)
        direct_div = select_representatives(divergent, k=2, seed=0)
        self.assertEqual(
            best_div.selections["a"].selected_indices.tolist(),
            direct_div.selected_indices.tolist(),
        )
        # The shared default is the centroid rule: index 3, not the medoid 2.
        self.assertEqual(direct_div.selected_indices.tolist(), [3, 5])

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
