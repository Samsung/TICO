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

"""Best-layer selection for calibration-set compression.

Given per-layer feature matrices, pick the layer whose clustering best
represents the whole calibration set. The criterion is the mean silhouette
score of the k-means clustering of that layer's features (the heuristic used
by the reference draft): the layer whose samples sit closest to their own
clusters relative to the other clusters wins, meaning the compressed set built
from it separates calibration inputs most cleanly. Scores are computed in the
same (optionally projected) space the clustering ran in, so they measure the
metric the representatives were actually chosen with. Ties break towards the
lexicographically smallest layer name. The silhouette implementation uses
plain torch ops (no sklearn), so the module stays dependency-free.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import torch

from tico.quantization.algorithm.compression.selection import (
    _cluster_and_select,
    _project,
    _validate_selection_inputs,
    ProjectionMode,
    RepresentativeMode,
    SelectionResult,
)


@dataclasses.dataclass(frozen=True)
class BestLayerSelection:
    """Output of the multi-layer best-layer heuristic.

    Attributes:
        chosen_layer: Layer key whose clustering scored highest.
        scores: ``{layer: mean silhouette score}`` for every scored layer.
        selections: ``{layer: SelectionResult}`` for every scored layer, so
            the caller can reuse the chosen layer's clustering without
            recomputation.
    """

    chosen_layer: str
    scores: dict[str, float]
    selections: dict[str, SelectionResult]


def _silhouette_score(X: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean silhouette score (vectorized torch), O(N^2) memory.

    For a sample ``i`` with ``a(i)`` the mean distance to the other members of
    its cluster and ``b(i)`` the smallest mean distance to another cluster,
    ``s(i) = (b(i) - a(i)) / max(a(i), b(i))``; singleton clusters score 0.
    Distances use the direct formula (see the ``cdist`` call below): the
    default matmul expansion is not translation-invariant under a large
    common offset.
    The pairwise-distance matrix dominates memory: ``N^2 * 8`` bytes in
    float64 (about 0.5 GB at N=8000); chunk or subsample before calling for
    very large ``N``.
    """
    n = X.shape[0]
    unique = torch.unique(labels)
    if unique.numel() < 2:
        return 0.0
    n_clusters = int(unique.numel())

    # Direct distance computation: with the default compute mode,
    # ``torch.cdist`` switches to a matrix-multiplication distance expansion
    # once either point set has more than 25 rows, which is susceptible to
    # catastrophic cancellation under a large common offset (it scored a
    # perfectly separated clustering 0.0 after a +1e9 translation and
    # flipped the best-layer choice to a worse layer).
    dist = torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist")
    # Map label values to dense cluster ids 0..k-1 (unique is sorted).
    ids = torch.searchsorted(unique, labels)
    membership = torch.zeros((n, n_clusters), dtype=X.dtype, device=X.device)
    membership[torch.arange(n, device=X.device), ids] = 1.0

    sizes = membership.sum(dim=0)  # (k,), each >= 1 by construction
    sum_d = dist @ membership  # (N, k): distance sums from i to cluster c
    mean_d = sum_d / sizes.clamp_min(1).unsqueeze(0)

    rows = torch.arange(n, device=X.device)
    own_sizes = sizes[ids]
    # a(i): mean distance to the other members of the own cluster.
    a = sum_d[rows, ids] / (own_sizes - 1).clamp_min(1)
    # b(i): smallest mean distance to a *different* cluster.
    mean_d_excl = mean_d.clone()
    mean_d_excl[rows, ids] = float("inf")
    b = mean_d_excl.min(dim=1).values

    denom = torch.maximum(a, b)
    scores = torch.where(
        (own_sizes > 1) & (denom > 0.0),
        (b - a) / denom.clamp_min(1e-300),
        torch.zeros_like(denom),
    )
    return float(scores.mean().item())


def select_best_layer(
    features: Mapping[str, torch.Tensor],
    k: int,
    *,
    seed: int = 0,
    projection: ProjectionMode = "none",
    n_components: int = 64,
    representative: RepresentativeMode = "centroid",
    device: torch.device | None = None,
    max_iter: int = 300,
    n_init: int = 10,
) -> BestLayerSelection:
    """Cluster every layer's features and pick the most representative layer.

    Each layer's ``(N, D)`` feature matrix is clustered independently with
    :func:`select_representatives` (same options and seed), scored by the mean
    silhouette coefficient of the resulting assignment, and the highest-
    scoring layer is chosen. The silhouette is computed in the same
    (optionally projected) space the clustering ran in, so the score measures
    the metric the representatives were actually chosen with. Layers are
    processed in sorted-name order, so results are deterministic and ties
    resolve to the lexicographically smallest name.

    Note: silhouette computation materializes an ``N x N`` pairwise-distance
    matrix per layer (about ``N^2 * 8`` bytes in float64); chunk or subsample
    the feature matrices for very large calibration sets.

    Args:
        features: ``{layer_fqn: (N, D) feature matrix}`` as produced by
            :func:`tico.quantization.algorithm.compression.collector.
            collect_activation_features`.
        k: Number of representatives; must satisfy ``2 <= k < N`` for the
            silhouette criterion to be defined.
        seed: Seed forwarded to every per-layer clustering.
        projection: Forwarded to :func:`select_representatives`.
        n_components: Forwarded to :func:`select_representatives`.
        representative: Forwarded to :func:`select_representatives`.
        device: Forwarded to :func:`select_representatives`.
        max_iter: Forwarded to :func:`select_representatives`.
        n_init: Forwarded to :func:`select_representatives`.

    Returns:
        A frozen :class:`BestLayerSelection` with per-layer scores and
        selections.

    Raises:
        ValueError: If ``features`` is empty, ``k`` is outside ``[2, N)``, the
            layer feature matrices disagree on the number of rows, or any
            layer fails the shared validation applied by
            :func:`select_representatives` (2-D finite floating-point
            features, ``n_init >= 1``, ``max_iter >= 1``).
    """
    if not features:
        raise ValueError("features must contain at least one layer")
    if k < 2:
        raise ValueError(
            "Best-layer selection requires k >= 2 (silhouette criterion), " f"got {k}"
        )

    # Every layer's row i is calibration sample i (the collector already
    # enforces this); matrices with differing row counts would make the
    # silhouette scores non-comparable across layers and let the chosen
    # layer's cluster-size weights silently define a different total sample
    # count. Reject them up front, as concatenate_layer_features does.
    names = sorted(features)
    n_rows = features[names[0]].shape[0]
    for name in names:
        if features[name].shape[0] != n_rows:
            raise ValueError(
                "All layer feature matrices must have the same number of "
                f"rows: {names[0]} has {n_rows}, {name} has "
                f"{features[name].shape[0]}"
            )

    scores: dict[str, float] = {}
    selections: dict[str, SelectionResult] = {}
    for name in names:
        X = features[name]
        # The direct _cluster_and_select call bypasses select_representatives,
        # so enforce its input and parameter validation here, before the
        # projection, with the same messages and ordering.
        _validate_selection_inputs(X, k, n_init=n_init, max_iter=max_iter)
        if k >= X.shape[0]:
            raise ValueError(
                f"Best-layer selection requires k < N; layer {name!r} has "
                f"N={X.shape[0]} rows"
            )
        # Project once per layer: the silhouette must score the exact tensor
        # the clustering ran on, and PCA's SVD must not run twice per layer.
        projected = _project(
            X.detach().to(dtype=torch.float64, device=device),
            projection,
            n_components,
        )
        result = _cluster_and_select(
            projected,
            k,
            seed=seed,
            representative=representative,
            max_iter=max_iter,
            n_init=n_init,
        )
        # Stamp the documented provenance: the stored SelectionResult must
        # carry the layer key that produced it (the standalone selection
        # kernel cannot know it). dataclasses.replace shallow-copies; tensors
        # are shared.
        selections[name] = dataclasses.replace(result, chosen_layer=name)
        scores[name] = _silhouette_score(projected, result.assignments)

    chosen = max(sorted(scores), key=lambda name: scores[name])
    return BestLayerSelection(
        chosen_layer=chosen,
        scores=scores,
        selections=selections,
    )
