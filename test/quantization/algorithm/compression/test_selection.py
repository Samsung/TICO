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

"""Tests for the deterministic calibration-set selection kernel."""

import unittest
from unittest import mock

import tico.quantization.algorithm.compression.selection as selection_module
import torch
from tico.quantization.algorithm.compression.selection import (
    select_representatives,
    SelectionResult,
)


def _blob_features():
    """Three well-separated Gaussian blobs with distinct sizes (fixed seed)."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(20, 8, generator=generator) + 10.0
    b = torch.randn(30, 8, generator=generator) - 10.0
    c = torch.randn(10, 8, generator=generator)
    return torch.cat([a, b, c], dim=0)


class TestSelectRepresentatives(unittest.TestCase):
    def test_recovers_separated_blobs(self):
        X = _blob_features()
        result = select_representatives(X, 3, seed=42)

        self.assertIsInstance(result, SelectionResult)
        self.assertEqual(result.selected_indices.dtype, torch.int64)
        self.assertEqual(result.selected_indices.numel(), 3)
        # Every cluster gets exactly one selected index and the weights are
        # the blob sizes.
        self.assertEqual(sorted(result.cluster_sizes.tolist()), [10, 20, 30])
        self.assertEqual(result.weights.sum().item(), 60.0)
        # Selected indices live inside the set and are distinct.
        indices = result.selected_indices.tolist()
        self.assertEqual(len(set(indices)), 3)
        self.assertTrue(all(0 <= i < 60 for i in indices))
        # Assignments partition the set consistently with the cluster sizes.
        counts = torch.bincount(result.assignments, minlength=3)
        self.assertEqual(counts.tolist(), result.cluster_sizes.tolist())
        self.assertEqual(result.chosen_layer, None)

    def test_weights_are_cluster_sizes(self):
        X = _blob_features()
        result = select_representatives(X, 3, seed=0)
        self.assertTrue(
            torch.equal(result.weights, result.cluster_sizes.to(torch.float64))
        )
        self.assertTrue(torch.is_floating_point(result.weights))
        self.assertEqual(result.weights.sum().item(), float(X.shape[0]))

    def test_determinism_same_seed(self):
        X = _blob_features()
        first = select_representatives(X, 4, seed=123)
        second = select_representatives(X, 4, seed=123)
        self.assertTrue(torch.equal(first.selected_indices, second.selected_indices))
        self.assertTrue(torch.equal(first.assignments, second.assignments))
        self.assertTrue(torch.equal(first.weights, second.weights))
        self.assertEqual(first.inertia, second.inertia)

    def test_seed_changes_the_run(self):
        X = _blob_features()
        first = select_representatives(X, 4, seed=1, n_init=1)
        second = select_representatives(X, 4, seed=2, n_init=1)
        self.assertFalse(torch.equal(first.selected_indices, second.selected_indices))

    def test_k_ge_n_returns_all_samples_with_unit_weights(self):
        X = _blob_features()[:6]
        result = select_representatives(X, 6, seed=0)
        self.assertTrue(torch.equal(result.selected_indices, torch.arange(6)))
        self.assertTrue(torch.equal(result.weights, torch.ones(6)))
        self.assertEqual(result.inertia, 0.0)
        result_more = select_representatives(X, 10, seed=0)
        self.assertEqual(result_more.selected_indices.numel(), 6)

    def test_identical_rows(self):
        X = torch.ones(10, 4)
        result = select_representatives(X, 3, seed=0)
        # Every cluster must be non-empty and own one representative.
        self.assertTrue(bool((result.cluster_sizes > 0).all()))
        self.assertEqual(result.cluster_sizes.sum().item(), 10)
        self.assertEqual(len(set(result.selected_indices.tolist())), 3)

    def test_single_cluster(self):
        X = _blob_features()
        result = select_representatives(X, 1, seed=0)
        self.assertEqual(result.selected_indices.numel(), 1)
        self.assertEqual(result.cluster_sizes.tolist(), [60])
        self.assertEqual(len(set(result.assignments.tolist())), 1)

    def test_rejects_non_finite_input(self):
        X = _blob_features()
        with_nan = X.clone()
        with_nan[3, 2] = float("nan")
        with self.assertRaisesRegex(ValueError, "X contains NaN or infinity"):
            select_representatives(with_nan, 3, seed=0)

        with_inf = X.clone()
        with_inf[0, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "X contains NaN or infinity"):
            select_representatives(with_inf, 3, seed=0)

    def test_rejects_non_positive_k(self):
        X = _blob_features()
        for k in (0, -1):
            with self.assertRaisesRegex(ValueError, "k must be a positive integer"):
                select_representatives(X, k, seed=0)

    def test_rejects_bad_matrix(self):
        with self.assertRaisesRegex(ValueError, "2-D"):
            select_representatives(torch.randn(2, 3, 4), 1, seed=0)
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            select_representatives(torch.zeros(0, 4), 1, seed=0)
        with self.assertRaisesRegex(ValueError, "floating-point dtype"):
            select_representatives(torch.zeros(4, 4, dtype=torch.int64), 1, seed=0)
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            select_representatives([[1.0, 2.0]], 1, seed=0)  # type: ignore[arg-type]

    def test_default_representative_is_centroid(self):
        """The default rule matches the reference draft: nearest-to-centroid.

        Regression for the reviewer's example: in a single cluster containing
        ``[0, 1, 2, 3, 14]`` the medoid rule picks ``2`` (smallest total
        intra-cluster distance) while the nearest-to-centroid rule picks
        ``3``. The default must be the centroid rule, which follows the
        reference draft (#782) and the k-means objective.
        """
        X = torch.tensor([[0.0], [1.0], [2.0], [3.0], [14.0]])
        default = select_representatives(X, 1, n_init=1)
        explicit = select_representatives(X, 1, n_init=1, representative="centroid")
        self.assertEqual(
            default.selected_indices.tolist(), explicit.selected_indices.tolist()
        )
        # The chosen representative is the value 3 (nearest to the mean 4),
        # not the medoid 2.
        self.assertEqual(default.selected_indices.tolist(), [3])

    def test_medoid_vs_centroid(self):
        X = _blob_features()
        medoid = select_representatives(X, 3, seed=7, representative="medoid")
        centroid = select_representatives(X, 3, seed=7, representative="centroid")
        # Both rules recover the same well-separated blobs here; the option
        # must be honored without changing the weighting contract.
        self.assertEqual(
            sorted(medoid.cluster_sizes.tolist()),
            sorted(centroid.cluster_sizes.tolist()),
        )
        self.assertEqual(medoid.weights.sum().item(), 60.0)
        self.assertEqual(centroid.weights.sum().item(), 60.0)
        with self.assertRaisesRegex(ValueError, "representative mode"):
            select_representatives(
                X, 3, seed=7, representative="bogus"  # type: ignore[arg-type]
            )

    def test_centroid_representative_is_nearest_to_final_cluster_mean(self):
        """The centroid rule measures distance to the *final* cluster mean."""
        generator = torch.Generator().manual_seed(5)
        X = torch.randn(60, 4, generator=generator) * 3.0
        result = select_representatives(
            X, 8, seed=3, representative="centroid", n_init=3
        )
        for c in range(8):
            members = (result.assignments == c).nonzero(as_tuple=True)[0]
            self.assertGreater(members.numel(), 0)
            chosen = int(
                (result.selected_indices[c] == members).nonzero(as_tuple=True)[0].item()
            )
            if members.numel() == 2:
                # 2-member clusters take the explicit lowest-index tie-break
                # (see _select_in_cluster); the fp argmin is not reliable on
                # them because the computed mean is not the exact midpoint.
                self.assertEqual(chosen, 0, f"cluster {c}: tie-break not lowest-index")
                continue
            member_x = X[members].to(torch.float64)
            mean = member_x.mean(dim=0)
            dists = (member_x - mean).norm(dim=1)
            # The selected representative must be the member nearest to the
            # final assignment's cluster mean (argmin first-index tie-break).
            self.assertEqual(
                chosen,
                int(dists.argmin().item()),
                f"cluster {c}: centroid rep not nearest to final mean",
            )

    def test_translation_invariance_of_clustering(self):
        """A common offset must not change the clustering result.

        The expanded squared-distance form ``x^2 + c^2 - 2xc`` subtracts two
        large nearly-equal quantities and flipped the clustering of
        ``[0, 0, 1, 1]`` shifted by ``1e9`` (sizes ``[3, 1]``, inertia
        ``0.667`` instead of ``[2, 2]`` and ``0``); the direct form is
        translation-invariant up to rounding.
        """
        X = torch.tensor([[0.0], [0.0], [1.0], [1.0]], dtype=torch.float64)
        a = select_representatives(X, 2)
        b = select_representatives(X + 1e9, 2)
        self.assertEqual(a.cluster_sizes.tolist(), [2, 2])
        self.assertEqual(b.cluster_sizes.tolist(), a.cluster_sizes.tolist())
        self.assertAlmostEqual(a.inertia, 0.0, places=6)
        self.assertAlmostEqual(b.inertia, a.inertia, places=6)
        self.assertEqual(b.selected_indices.tolist(), a.selected_indices.tolist())

    def test_medoid_translation_invariance_above_cdist_mm_threshold(self):
        """Medoid selection must be translation-invariant for N > 25.

        ``torch.cdist`` switches to a matrix-multiplication distance
        expansion once either point set has more than 25 rows, and that
        expansion loses precision under a large common offset: a medoid scan
        over a tight far-from-origin cluster returned a different member
        depending on the offset and could select the single outlier
        (reviewer regression). The direct distance formula is
        translation-invariant up to rounding.
        """
        # 25 evenly spaced samples (spacing 1e-4) around a 1e10 offset plus
        # one genuinely distinct outlier (last row, 1e-2 below the blob
        # center, far beyond the blob spacing); the true medoid is a
        # central blob member.
        offset = 1e10
        X = torch.zeros(26, 1, dtype=torch.float64)
        X[:25, 0] = offset + (torch.arange(25, dtype=torch.float64) - 12.0) * 1e-4
        X[25, 0] = offset - 1e-2

        a = select_representatives(X, 1, seed=0, representative="medoid")
        b = select_representatives(X + 123.0, 1, seed=0, representative="medoid")
        self.assertNotIn(
            25, a.selected_indices.tolist(), "medoid selected the lone outlier"
        )
        self.assertEqual(
            b.selected_indices.tolist(),
            a.selected_indices.tolist(),
            "medoid selection is not translation-invariant",
        )

    def test_medoid_selects_blob_over_lone_outlier(self):
        """Regression (reviewer): a lone outlier must never be the medoid.

        25 identical samples plus one distinct sample: the medoid is a blob
        member (bit-identical distance totals; the lowest-index tie-break
        picks index 1), never the outlier. The expansion-form distance used
        to pick the outlier because noise-level distance totals rounded
        lowest.
        """
        X = torch.tensor([[1000.0, 0.0]] + [[1000.0, 1e-6]] * 25)
        result = select_representatives(X, 1, seed=0, representative="medoid")
        self.assertEqual(result.selected_indices.tolist(), [1])

    def test_lloyd_terminates_early_on_identical_rows(self):
        """Regression: prev_labels aliasing defeated the convergence check.

        ``_rescue_empty_clusters`` mutates ``labels`` in place at the top of
        each iteration, so an aliased ``prev_labels`` was modified before the
        equality check and an all-identical input ran the full ``max_iter``
        iterations (301 ``_assign`` calls) instead of converging once the
        assignment stabilized (3 calls). Output was unaffected (zero inertia
        either way) but the wasted iterations are quadratic in ``k``.
        """
        X = torch.ones(128, 64)
        original_assign = selection_module._assign
        with mock.patch.object(
            selection_module, "_assign", side_effect=original_assign
        ) as spy:
            result = select_representatives(X, k=32, n_init=1, max_iter=300)
        self.assertLessEqual(
            spy.call_count,
            5,
            "assignment-stopping rule did not terminate early",
        )
        self.assertEqual(result.inertia, 0.0)
        self.assertEqual(int(result.weights.sum().item()), 128)
        self.assertEqual(int(result.cluster_sizes.sum().item()), 128)

    def test_centroid_tie_breaks_towards_lowest_index(self):
        """2-member clusters are tied by definition: the lowest index must win.

        Both members of a 2-member cluster are mathematically equidistant from
        the cluster mean, but the computed mean is generally not the exact fp
        midpoint (e.g. fl(0.1 + 0.2) = 0.15000000000000002), so no distance
        formula — direct or expansion — is guaranteed to round the two
        distances identically; the kernel therefore short-circuits 2-member
        clusters to the lowest index. The reference below is structural (the
        lowest member index), not a re-evaluation of the same fp expression,
        which would inherit the kernel's rounding bias. Sweep seeds so the
        scan is guaranteed to hit 2-member clusters (the assertion below
        fails if none occur, keeping the test from passing vacuously).
        """
        generator = torch.Generator().manual_seed(11)
        X = torch.randn(40, 4, generator=generator) * 3.0
        saw_two_member_cluster = False
        for seed in range(20):
            result = select_representatives(
                X, 8, seed=seed, representative="centroid", n_init=2
            )
            for c in range(8):
                members = (result.assignments == c).nonzero(as_tuple=True)[0]
                if members.numel() == 2:
                    saw_two_member_cluster = True
                    # members is ascending: position 0 is the lowest index.
                    chosen = int(
                        (result.selected_indices[c] == members)
                        .nonzero(as_tuple=True)[0]
                        .item()
                    )
                    self.assertEqual(
                        chosen,
                        0,
                        f"seed {seed}, cluster {c}: tie-break not lowest-index",
                    )
        self.assertTrue(
            saw_two_member_cluster,
            "scan produced no 2-member cluster; tie path not exercised",
        )

    def test_two_member_centroid_tie_reviewer_example(self):
        """Regression (reviewer report): [0.1, 0.2] must select index 0.

        fl(0.1 + 0.2) / 2 = 0.15000000000000002, so the two direct-form
        distances round to different values and ``argmin`` returned index 1
        despite the mathematical tie; the explicit 2-member branch restores
        the documented lowest-index tie-break.
        """
        X = torch.tensor([[0.1], [0.2]], dtype=torch.float64)
        result = select_representatives(X, 1, representative="centroid", n_init=1)
        self.assertEqual(result.selected_indices.tolist(), [0])

    def test_projection_none_is_noop_and_pca_preserves_separability(self):
        X = _blob_features()  # D=8, so PCA keeps all components.
        none_result = select_representatives(X, 3, seed=42, projection="none")
        pca_result = select_representatives(X, 3, seed=42, projection="pca")
        # Full-rank PCA only rotates the space: same clustering quality.
        self.assertEqual(
            none_result.selected_indices.tolist(),
            pca_result.selected_indices.tolist(),
        )
        self.assertAlmostEqual(none_result.inertia, pca_result.inertia, places=6)
        # pca also recovers the blob structure.
        self.assertEqual(sorted(pca_result.cluster_sizes.tolist()), [10, 20, 30])
        with self.assertRaisesRegex(ValueError, "projection mode"):
            select_representatives(
                X, 3, seed=0, projection="sparse_random"  # type: ignore[arg-type]
            )

    def test_pca_reduces_dimensions(self):
        generator = torch.Generator().manual_seed(3)
        # 64-dim features that live on a 2-D plane of three clusters.
        centers = torch.tensor([[10.0, 0.0], [-10.0, 0.0], [0.0, 10.0]])
        labels = torch.randint(0, 3, (90,), generator=generator)
        X = centers[labels] + 0.1 * torch.randn(90, 2, generator=generator)
        X = torch.cat([X, torch.randn(90, 62, generator=generator) * 1e-3], dim=1)
        result = select_representatives(X, 3, seed=5, projection="pca", n_components=2)
        self.assertEqual(result.selected_indices.numel(), 3)
        self.assertEqual(result.weights.sum().item(), 90.0)

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA is required for the device-parity check"
    )
    def test_device_parity(self):
        X = _blob_features()
        cpu = select_representatives(X, 3, seed=42, device=torch.device("cpu"))
        cuda = select_representatives(X, 3, seed=42, device=torch.device("cuda"))
        # Well-separated blobs: identical selection; weights are exact.
        self.assertEqual(cpu.selected_indices.tolist(), cuda.selected_indices.tolist())
        self.assertTrue(torch.equal(cpu.weights, cuda.weights))
        self.assertTrue(torch.equal(cpu.cluster_sizes, cuda.cluster_sizes))
        # The input stays caller-owned (unmodified, original device).
        self.assertEqual(X.device, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
